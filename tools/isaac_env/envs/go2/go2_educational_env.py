"""
Go2教学环境类

统一的教学环境类，根据配置中的task字段动态适配不同任务行为
"""

import torch
import numpy as np
from typing import Dict, Any, Optional

from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.utils.isaacgym_utils import get_euler_xyz as get_euler_xyz_in_tensor
from .scoring import TerrainWalkScorer, Monitor, BaseScorer

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil


class GO2EducationalEnv(LeggedRobot):
    """Go2教学环境类，支持复杂地形行走和前进任务"""

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless, logger):
        """初始化教学环境

        Args:
            cfg: 配置对象，必须包含 env.task 字段
            sim_params: 仿真参数
            physics_engine: 物理引擎
            sim_device: 仿真设备
            headless: 是否无头模式
            logger: 日志句柄
        """
        self.logger = logger
        # 初始化自定义模块
        self._init_custom_module(cfg)

        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

        # Feature flag: evaluation mode. Read BEFORE enable_state_colors so the latter can
        # default-off on the training path (colors are purely a visual aid for eval videos
        # and introduce per-step CPU<->GPU sync + per-body set_rigid_body_color calls that
        # noticeably slow down training).
        # 评估模式标志：必须在 enable_state_colors 之前求值，
        # 训练路径默认关闭颜色更新（颜色仅用于评估录像，开启会引入每帧的 CPU<->GPU 同步
        # 和逐 body 的 set_rigid_body_color 调用，显著拖慢训练 step）。
        self.is_eval = bool(getattr(getattr(cfg, "terrain", None), "is_eval", False))

        # Whether the current run will actually record an mp4. base_env already forces
        # save_mp4=False when num_envs>10, so by the time update_config propagates
        # usr_conf["env"] onto cfg.env, this attribute reflects the final decision.
        # 当前 run 是否真的会录 mp4。base_env 在 num_envs>10 时已把 save_mp4 强制改为 False，
        # 经 update_config 同步到 cfg.env 后，这里读到的就是最终值。
        _will_save_mp4 = bool(getattr(cfg.env, "save_mp4", False))

        # State-color / failure-logging flags.
        # - enable_state_colors: only useful when an mp4 is actually recorded (the badge
        #   overlay reads env_states). When num_envs>10 save_mp4 is False -> no frames are
        #   captured -> badge will never show -> maintaining env_states is pure overhead
        #   (per-step GPU->CPU sync of reset/timeout/completed buffers). Default it off.
        # - enable_failure_logging: pure log side-effect, keep decoupled from save_mp4 so
        #   large-scale evals still get per-env FAILED/TIMEOUT/COMPLETED events.
        # User can still explicitly override either flag via cfg.env.
        # 状态颜色开关：仅当实际录像时才有可见效果（徽标绘制依赖 env_states）。
        #   num_envs>10 时 save_mp4 被关，帧根本不会被抓取，徽标永远不显示，继续
        #   维护 env_states 只会每步浪费一次 GPU->CPU 同步，因此默认关闭。
        # 失败日志开关：纯日志副作用，与 save_mp4 解耦，大规模评估仍保留失败事件。
        # 用户可通过 cfg.env 显式覆盖。

        self.enable_state_colors = bool(getattr(cfg.env, "enable_state_colors", self.is_eval and _will_save_mp4))
        self.enable_failure_logging = bool(getattr(cfg.env, "enable_failure_logging", self.is_eval))

        # 注：历史上这里曾维护一份 {state -> gymapi.Vec3} 字典供 gym.set_rigid_body_color 使用，
        # 但 Go2 URDF 自带贴图材质会覆盖 per-body color，视觉上完全看不出效果。
        # 当前视频里的失败/超时/完成反馈已改由 base_env._draw_state_badge_on_image 在 BGR 帧上
        # 叠加彩色徽标（仅读下方的 self.env_states），mesh 染色路径已彻底废弃，
        # 因此该字典被移除以避免误导。若将来换成非贴图 URDF 想复活 mesh 染色，直接在
        # _set_env_state_color 里按需构造 gymapi.Vec3 即可。

        # 状态跟踪
        self.env_states = ["normal"] * self.num_envs
        self.failure_frame_counters = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        # 「本帧走穿」缓冲区：由 check_termination 在 reset_idx 之前写入，
        # 供 _update_state_colors 在 reset_idx 之后仍能准确判定“完成”状态。
        # 不能在 _update_state_colors 内部重新计算 dx，
        # 因为那时 root_states.x / episode_start_pos_x 已被 reset 清掉。
        self.completed_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # 失败原因缓冲：每个 env 在 check_termination 里实时写入真实触发源，
        # 供 _log_failure_event 打印具体是 base_contact / joint_contact / orientation_fail / unknown 哪一路。
        # 值约定："base_contact" | "joint_contact" | "orientation_fail" | "unknown"。
        self.last_fail_reason = ["unknown"] * self.num_envs
        # 失败 body 名称缓冲：记录本帧「实际超过力阈值」的 body 名（逗号分隔字符串），
        # 例如 "FR_thigh,RL_calf"，方便日志里直接看到具体是哪块骨骼撞地/刮到。
        # 延迟初始化：body_names 在 _build_contact_indices 里才能拿到，这里先给个空字符串占位。
        self.last_fail_bodies = [""] * self.num_envs
        # cache 所有 body 名（在 _build_contact_indices 里赋值），供 check_termination 反查使用
        self._body_names_cache: list = []

        # 验证和获取任务类型
        self.task_type = self._validate_and_get_task_type(cfg)

        # Feature flags
        # 评估模式下必须启用评分：否则 episode 结束后在 reset 之后取数会导致得分为 0/异常
        # 注意：self.is_eval 已在上方（enable_state_colors 之前）提前求值，此处不再重复赋值
        self.enable_scoring = bool(getattr(cfg.env, "enable_scoring", False) or self.is_eval)
        self.enable_monitoring = bool(getattr(cfg.env, "enable_monitoring", False))

        # 确保地形课程学习相关的属性被正确初始化（必须在父类构造函数之后调用）
        self._ensure_terrain_curriculum_attributes_initialized()

        # 初始化评分器
        self.scorer: Optional[BaseScorer] = None
        if self.enable_scoring:
            self._initialize_scorer(cfg)

        # 初始化监控器
        self.monitor: Optional[Monitor] = None
        if self.enable_monitoring:
            self._initialize_monitor(cfg)

        # 评分相关的缓冲区
        if self.enable_scoring:
            self._initialize_scoring_buffers()

        # 初始化任务完成判定参数
        self._initialize_completion_criteria()

        # 初始化终止条件系统
        self._initialize_termination_system()

        # 初始化自定义处理器
        self._init_custom_processors()

        # 预计算每个 env 的 terrain_type，避免 _collect_episode_data 每次重复计算
        self._terrain_type_cache: list = []
        self._init_terrain_type_cache()

        self.logger.info(f"GO2EducationalEnv initialized for task: {self.task_type}")
        self.logger.info(f"Scoring enabled: {self.enable_scoring}, Monitoring enabled: {self.enable_monitoring}")
        self.logger.info(
            f"State colors enabled: {self.enable_state_colors}, Failure logging enabled: {self.enable_failure_logging}"
        )

    def _ensure_terrain_curriculum_attributes_initialized(self) -> None:
        """确保地形课程学习相关的属性被正确初始化，防止 AttributeError"""
        # 无论是否启用课程学习，都要确保这些属性存在
        # 因为 _update_terrain_difficulty_curriculum 方法可能会被调用

        # 确保 _move_up_threshold 属性被初始化
        if not hasattr(self, "_move_up_threshold"):
            self._move_up_threshold = getattr(self.cfg.terrain, "move_up_threshold", 0.8)
            self.logger.info(f"Initialized _move_up_threshold: {self._move_up_threshold}")

        # 确保其他地形课程学习相关的属性也被初始化
        if not hasattr(self, "_terrain_difficulty_levels"):
            max_init_level = getattr(self.cfg.terrain, "max_init_terrain_level", 5)
            num_rows = getattr(self.cfg.terrain, "num_rows", 10)

            self._terrain_difficulty_levels = torch.randint(0, max_init_level + 1, (self.num_envs,), device=self.device)
            self._move_down_threshold = getattr(self.cfg.terrain, "move_down_threshold", 0.2)
            self._max_terrain_level = num_rows - 1

            self.logger.info(
                f"Initialized terrain curriculum attributes: max_level={self._max_terrain_level}, "
                f"move_up_threshold={self._move_up_threshold}, move_down_threshold={self._move_down_threshold}"
            )

    def _init_terrain_type_cache(self) -> None:
        """预计算每个 env_id 对应的 terrain_type，初始化时执行一次，后续直接查表

        - plane / none 模式：所有 env 都在同一张平地上，统一标记为 "plane"，
          避免按 terrain_proportions 虚拟分桶产生误导性的地形监控标签。
        - trimesh 模式：按 terrain_proportions 的累积比例将 env 分桶到具体地形类型。
        """
        from tools.utils import terrain_name_map, get_terrain_index, get_cumulative_proportions

        mesh_type = getattr(self.cfg.terrain, "mesh_type", "plane")

        # plane / none 模式下所有 env 都在平地上，统一标签
        if mesh_type in ("plane", "none"):
            self._terrain_type_cache = ["plane"] * self.num_envs
            if self.logger is not None:
                self.logger.info(
                    f"[terrain_type_cache] mesh_type='{mesh_type}', all {self.num_envs} envs labeled as 'plane'"
                )
            return

        # trimesh 模式下按 terrain_proportions 分桶
        # 必须与 legged_robot._get_env_origins 中的真实分配保持一致：
        #   terrain_types[env_id] = env_id // envs_per_col   其中 envs_per_col = num_envs / num_cols
        #   choice                = col / num_cols + 0.001
        # 并用 cumulative_proportions 映射 choice -> terrain_idx
        num_cols = max(int(getattr(self.cfg.terrain, "num_cols", 20)), 1)
        terrain_proportions = getattr(self.cfg.terrain, "terrain_proportions", [1.0])
        cumulative_proportions = get_cumulative_proportions(terrain_proportions)

        envs_per_col = max(self.num_envs / num_cols, 1.0)
        self._terrain_type_cache = []
        for env_id in range(self.num_envs):
            # 与 legged_robot._get_env_origins 的 torch.div(..., envs_per_col, rounding_mode='floor') 对齐
            col = int(env_id // envs_per_col)
            # 夹取到合法列范围，防止除法导致的边界越界
            col = max(0, min(col, num_cols - 1))
            choice = col / num_cols + 0.001
            terrain_idx = get_terrain_index(cumulative_proportions, choice)
            self._terrain_type_cache.append(terrain_name_map.get(terrain_idx, "plane"))

        if self.logger is not None:
            # 统计每种 terrain_type 的 env 数，便于训练启动时快速核对分桶是否正确
            from collections import Counter

            dist = dict(Counter(self._terrain_type_cache))
            self.logger.info(
                f"[terrain_type_cache] mesh_type='{mesh_type}', num_envs={self.num_envs}, "
                f"num_cols={num_cols}, envs_per_col={envs_per_col:.2f}, distribution={dist}"
            )

    def _set_env_state_color(self, env_id: int, state: str) -> None:
        """为指定环境登记当前状态（供后处理叠加徽标使用）。

        历史背景
        --------
        早期实现会调用 ``gym.set_rigid_body_color(..., MESH_VISUAL_AND_COLLISION, color)``
        给整只 Go2 的每个刚体刷颜色（一只狗约 13 个刚体）。但 Go2 URDF 自带 dae/texture
        贴图材质，会在 viewer / camera 渲染时覆盖掉 per-body color，最终画面依旧是
        原始银灰色——也就是说这条 mesh 染色路径**实际上看不出效果**，却带来了显著开销：
          * 每 step × num_envs × ~13 次 set_rigid_body_color 调用
          * _update_state_colors 内部对 completed_buf / time_out_buf / reset_buf 做的
            CPU 访问，引入 GPU→CPU 同步

        当前方案
        --------
        视频里失败/成功/超时的视觉反馈已改由 ``base_env._draw_state_badge_on_image``
        在 BGR 帧上叠加左上角彩色徽标完成（见 base_env.py 中的 _overlay_state_badge 与
        _pad_video_tail_with_failure_frame），该路径完全依赖 ``self.env_states`` 这份
        Python list，而不依赖 set_rigid_body_color 的实际渲染效果。

        因此这里只需要继续维护 ``self.env_states[env_id] = state``（徽标绘制要读它），
        set_rigid_body_color 的循环可以彻底跳过。``enable_state_colors`` 开关保留，
        作为未来换成非贴图 URDF、想重新启用 mesh 染色时的总开关（届时在本函数内
        按需构造 gymapi.Vec3 颜色并调用 set_rigid_body_color 即可）。

        Args:
            env_id: 环境ID
            state: 状态类型 ("normal", "failed", "timeout", "completed")
        """
        if not self.enable_state_colors:
            return

        # 仅登记逻辑状态；不再调用 gym.set_rigid_body_color。
        # 这样 _overlay_state_badge 能正确读到最新状态并在 BGR 帧上画出徽标，
        # 同时避免每 step 的 num_envs × num_bodies 次渲染 API 调用与 CPU/GPU 同步。
        self.env_states[env_id] = state

    def _update_state_colors(self) -> None:
        """在 done 当帧触发失败/超时/完成日志；并同步维护 env_states（供
        _overlay_state_badge 兜底读取，当前对最终 mp4 无可见贡献，开销极小）。

        Historical note / 历史背景
        --------------------------
        早期实现同时承担"按 150 帧倒计时维护 env_states、刷新 mesh 颜色、触发
        失败日志"三件事。但：
          1. mesh 染色路径（gym.set_rigid_body_color）早已因 URDF 贴图覆盖而失效
             并被 _set_env_state_color 内部彻底跳过；
          2. env_states 驱动的实时抓帧徽标（_overlay_state_badge）只可能在
             frame_no > done_frame 的帧上读到非 normal 状态，而
             _pad_video_tail_with_failure_frame 会把这些帧全部删除，最终 mp4
             里的徽标全部由后处理阶段从 scorer 快照（episode_end_reason）重画，
             与 env_states 无关；
          3. 每帧对 num_envs 做 3 次 .item() GPU→CPU 同步（completed_buf/
             time_out_buf/reset_buf），在大 num_envs 下显著拖慢 step。

        本次改造
        --------
        只保留对最终输出真正有贡献的两件事：
          * 触发 _log_failure_event（唯一有用副作用，事件日志业务）；
          * env_states 只在 done 帧登记一次（不做 150 帧倒计时 / 不 reset 回
            normal；env_states 实质上已"只写不被最终 mp4 读"，但保留赋值是为了
            让 _overlay_state_badge 的兜底读取仍能拿到正确值，且赋值本身是
            Python list 常数时间操作，零可测开销）。

        热路径优化
        ----------
          * 3 个标志一次性 to("cpu").tolist()，把原先 num_envs × 3 次逐元素
            .item() 同步降为 3 次批量同步；
          * 没有任何 env done 时，内层循环立刻 continue，不做任何 gym/tensor
            操作。
        """
        if not self.enable_state_colors and not self.enable_failure_logging:
            return

        # Batch-pull the three termination flags to CPU in one shot.
        # 一次性把三个终止标志批量搬到 CPU，避免 num_envs × 3 次逐元素 .item() 同步。
        try:
            reset_cpu = self.reset_buf.to(device="cpu", dtype=torch.bool).tolist()
            timeout_cpu = self.time_out_buf.to(device="cpu", dtype=torch.bool).tolist()
            completed_cpu = self.completed_buf.to(device="cpu", dtype=torch.bool).tolist()
        except Exception as e:
            # 任何异常都不应中断主流程；退回"啥也不做"。
            self.logger.debug(f"_update_state_colors: failed to pull termination flags to cpu: {e}")
            return

        # Fast exit when no env is done this step (the common case).
        # 大多数 step 都没有 env done，直接短路返回。
        if not any(reset_cpu):
            return

        for env_id in range(self.num_envs):
            if not reset_cpu[env_id]:
                continue

            # 优先级：completed > timeout > failed（与原实现一致）。
            if completed_cpu[env_id]:
                event = "completed"
            elif timeout_cpu[env_id]:
                event = "timeout"
            else:
                event = "failed"

            # 保留 env_states 登记（供 _overlay_state_badge 兜底路径使用；
            # 赋值本身是 O(1)，没有 gym / tensor 调用）。
            if self.enable_state_colors:
                self._set_env_state_color(env_id, event)

            # 触发失败/超时/完成日志（_log_failure_event 内部自己判断
            # enable_failure_logging 开关）。
            self._log_failure_event(env_id, event)

    def _log_failure_event(self, env_id: int, event_type: str) -> None:
        """记录失败/完成事件到日志

        Args:
            env_id: 环境ID
            event_type: 事件类型 ("failed", "timeout", "completed")
        """
        if not self.enable_failure_logging:
            return

        try:
            # 获取地形信息
            terrain_type, terrain_level = self._get_env_terrain_info(env_id)

            # 获取当前姿态信息
            roll = float(self.rpy[env_id, 0].item())
            pitch = float(self.rpy[env_id, 1].item())
            height = float(self.base_pos[env_id, 2].item())
            velocity = float(self.base_lin_vel[env_id, 0].item())

            # 格式化日志消息
            if event_type == "failed":
                reason = "unknown"
                bodies = ""
                if 0 <= env_id < len(self.last_fail_reason):
                    reason = self.last_fail_reason[env_id]
                if 0 <= env_id < len(self.last_fail_bodies):
                    bodies = self.last_fail_bodies[env_id]
                bodies_str = f" bodies=[{bodies}]" if bodies else ""
                message = f"[env_{env_id:03d}] FAILED on {terrain_type}_level{terrain_level} reason={reason}{bodies_str} (roll={roll:.2f}rad, pitch={pitch:.2f}rad, height={height:.2f}m, vel={velocity:.2f}m/s)"
            elif event_type == "timeout":
                message = f"[env_{env_id:03d}] TIMEOUT on {terrain_type}_level{terrain_level} (roll={roll:.2f}rad, pitch={pitch:.2f}rad, height={height:.2f}m, vel={velocity:.2f}m/s)"
            else:  # completed
                message = f"[env_{env_id:03d}] COMPLETED on {terrain_type}_level{terrain_level} (roll={roll:.2f}rad, pitch={pitch:.2f}rad, height={height:.2f}m, vel={velocity:.2f}m/s)"

            self.logger.info(message)

        except RuntimeError as e:
            self.logger.warning(f"Failed to log failure event for env {env_id}: {e}")

    def _validate_and_get_task_type(self, cfg) -> str:
        """验证并获取任务类型"""
        if not hasattr(cfg.env, "task"):
            raise ValueError("Missing required field: cfg.env.task")

        task_type = cfg.env.task
        if task_type not in ("terrain_walk", "sim2real"):
            raise ValueError(f"Unsupported task type: {task_type}. Supported: 'terrain_walk', 'sim2real'.")

        return task_type

    def _initialize_scorer(self, cfg) -> None:
        """初始化评分器"""
        try:

            self.scorer = TerrainWalkScorer(cfg, logger=self.logger)
            # self.scorer = ScorerFactory.create_scorer(self.task_type, cfg)
            self.logger.info(f"Scorer initialized for task: {self.task_type}")
        except Exception as e:
            self.logger.error(f"Failed to create scorer for task {self.task_type}: {e}")
            self.enable_scoring = False
            raise

    def _initialize_monitor(self, cfg) -> None:
        """初始化监控器"""
        try:
            self.monitor = Monitor(self.task_type, task_cfg=cfg, logger=self.logger)
            self.logger.info(f"Monitor initialized for task: {self.task_type}")
        except Exception as e:
            self.logger.error(f"Failed to create monitor for task {self.task_type}: {e}")
            self.enable_monitoring = False
            raise

    def _initialize_scoring_buffers(self) -> None:
        """初始化评分相关的缓冲区"""
        # 创建评分结果缓冲区
        self.episode_scores = {}

        # 缓存每个环境最后一次episode结束时的评分数据
        self.last_episode_scores: Dict[int, Dict[str, Any]] = {}

        # 基础评分字段（total / distance / time / energy / pose 参与总分；velocity 作为附加指标保留）
        score_fields = [
            "total_score",
            "distance_score",
            "time_score",
            "energy_score",
            "pose_score",
            "velocity_score",
        ]

        # 初始化缓冲区
        for field in score_fields:
            self.episode_scores[field] = torch.zeros(
                self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
            )

        # 累积姿态偏差缓冲区（规则：|roll| + |pitch|，不含高度项）
        self.cumulative_posture_deviation = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )

        # 累积速度偏差缓冲区（保留，供 velocity_score 与监控字段使用）
        self.cumulative_velocity_deviation = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )

        # 累积前进距离缓冲区（仅累加 x 方向正向位移）
        self.cumulative_forward_distance = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )

        # 累积单步机械功率缓冲区（能耗分数）
        # E_t = sum_j(|qvel_{t,j}| × |torque_{t,j}|)，按 step 累加，最终除以 Step_alive 得平均机械功率
        self.cumulative_mechanical_power = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )

        # 上一步的 x 位置（用于计算 delta_x）
        # 注意：首次 reset 前需要有合理初值，直接克隆当前 base_pos[:, 0]
        # （此时基类已完成 create_sim + refresh_actor_root_state_tensor，base_pos 是真实值）
        self.last_base_pos_x = self.base_pos[:, 0].clone().detach()

        # 注：episode_start_pos_x（任务完成判定用的 x_init）由 _initialize_completion_criteria
        # 无条件创建，不受 enable_scoring 控制——因为 check_termination 中会无条件使用它。

        # 从配置 lin_vel_x 取中值作为评分目标速度
        lin_vel_x = self.cfg.commands.ranges.lin_vel_x
        self.scoring_target_velocity = (lin_vel_x[0] + lin_vel_x[1]) / 2.0
        self.logger.info(
            f"Scoring target velocity: {self.scoring_target_velocity:.3f} (from lin_vel_x={list(lin_vel_x)})"
        )

    def _initialize_completion_criteria(self) -> None:
        """初始化任务完成判定参数"""
        scoring_cfg = getattr(self.cfg, "scoring", None)

        self.completion_roll_threshold = getattr(scoring_cfg, "completion_roll_threshold", 0.20)
        self.completion_pitch_threshold = getattr(scoring_cfg, "completion_pitch_threshold", 0.20)
        self.completion_height_threshold = getattr(scoring_cfg, "completion_height_threshold", 0.08)
        self.completion_velocity_deviation_threshold = getattr(
            scoring_cfg, "completion_velocity_deviation_threshold", 0.15
        )
        self.completion_pose_score_threshold = getattr(scoring_cfg, "completion_pose_score_threshold", 55.0)

        # §4：episode 初始时刻的 x 位置（x_init）
        # 用于精确计算"净位移 = x_current - x_init"，避免使用 env_origins（地形块几何中心）
        # 导致的 ±1m 偏差（来自 _reset_root_states 的 U(-1, 1) 随机扰动）
        # 每次 reset_idx 在 super().reset_idx() 之后刷新为当前 base_pos[:, 0]
        # 初值取当前 base_pos[:, 0]，防止首次调用相关函数时读到脏 0 值
        # 注：无条件创建（不受 enable_scoring 控制），因为 check_termination / 任务完成判定
        #    在任何配置下都会使用该张量。
        self.episode_start_pos_x = self.base_pos[:, 0].clone().detach()

    def _is_episode_completed(self, env_data: Dict[str, Any], scores: Dict[str, Any]) -> bool:
        """判断 episode 是否满足任务完成条件"""
        if env_data["episode_length"] < env_data["max_episode_length"]:
            return False

        roll_ok = abs(scores.get("actual_roll", 0.0)) <= self.completion_roll_threshold
        pitch_ok = abs(scores.get("actual_pitch", 0.0)) <= self.completion_pitch_threshold
        height_ok = (
            abs(scores.get("actual_height", 0.0) - scores.get("target_height", 0.0)) <= self.completion_height_threshold
        )
        velocity_ok = scores.get("velocity_deviation", float("inf")) <= self.completion_velocity_deviation_threshold
        pose_score_ok = scores.get("pose_score", 0.0) >= self.completion_pose_score_threshold
        return bool(roll_ok and pitch_ok and height_ok and velocity_ok and pose_score_ok)

    def _update_cumulative_deviations(self) -> None:
        """批量更新所有环境的累积偏差（向量化操作）

        在每个 step 调用，累加当前帧的偏差到缓冲区
        """
        # 1. 批量计算姿态偏差（向量化）
        # 规则：每个 step 的偏移量 = |roll| + |pitch|（理想值均为 0）
        current_posture_deviation = torch.abs(self.rpy[:, 0]) + torch.abs(self.rpy[:, 1])  # |roll|  # |pitch|
        self.cumulative_posture_deviation += current_posture_deviation

        # 2. 批量计算速度偏差（向量化，保留作为附加指标）
        # 每个 step 偏移 = |v_x_actual - v_cmd|
        actual_velocity = self.base_lin_vel[:, 0]  # x方向速度
        target_velocity = self.scoring_target_velocity
        current_velocity_deviation = torch.abs(actual_velocity - target_velocity)
        self.cumulative_velocity_deviation += current_velocity_deviation

        # 3. 批量计算前进距离（向量化）
        # d_forward = 累积 x 方向正向位移（后退、横移不计入）
        current_x = self.base_pos[:, 0]
        delta_x = current_x - self.last_base_pos_x
        positive_delta_x = torch.clamp(delta_x, min=0.0)  # 只累加正向位移
        self.cumulative_forward_distance += positive_delta_x
        self.last_base_pos_x[:] = current_x

        # 4. 批量累加单步机械功率（用于能耗分数）
        # E_t = sum_j(|qvel_{t,j}| × |torque_{t,j}|)，反映每步所有关节的机械功率之和
        # 最终 energy_score = 100 × exp(-k_energy × 平均 E_t)，k_energy 默认 0.01
        if (
            hasattr(self, "torques")
            and self.torques is not None
            and hasattr(self, "dof_vel")
            and self.dof_vel is not None
        ):
            self.cumulative_mechanical_power += torch.sum(torch.abs(self.dof_vel) * torch.abs(self.torques), dim=1)

    def _compute_educational_scores(self) -> None:
        """计算教学评分 - 批量向量化版本"""
        try:
            # 批量计算评分（向量化操作）
            scores = self._compute_scores_batch()

            # 批量更新评分缓冲区
            for key, value_tensor in scores.items():
                if key in self.episode_scores:
                    self.episode_scores[key][:] = value_tensor

        except Exception as e:
            self.logger.warning(f"Batch scoring failed: {e}")
            # 设置默认分数
            for key in self.episode_scores:
                self.episode_scores[key][:] = 0.0

    def _compute_scores_batch(self) -> Dict[str, torch.Tensor]:
        """批量计算所有环境的评分（向量化操作）

        评分规则：
            总分 = 距离分数 × 0.4 + 时间分数 × 0.2 + 能耗分数 × 0.2 + 姿态分数 × 0.2
            （移除外层完成系数；任务判定从"跑满 1000 步"改为"走穿地形块"）

        - 距离分数: min(d_forward / L_terrain, 1) × 100
        - 时间分数: 走穿地形块时按 Step_alive 换算（越早走穿分数越高），未走穿得 0 分
        - 能耗分数: 100 × exp(-k_energy × 平均 E_t)，E_t = sum_j(|qvel_j| × |torque_j|)，k_energy 默认 0.01
        - 姿态分数: 100 × exp(-k_posture × (sum(|roll|+|pitch|) / Step_alive))

        Returns:
            Dict[str, torch.Tensor]: 评分结果，每个值都是形状为 [num_envs] 的 Tensor
        """
        # 防止除零
        episode_length_safe = torch.clamp(self.episode_length_buf.float(), min=1.0)

        # 1. 前进距离分数（§5）：
        #    distance_score = min(d_forward / (L_terrain / 2), 1.0) × 100
        #    d_forward = 累加 X 方向正向位移（cumulative_forward_distance）
        #    L_terrain / 2 = 当前地形块 X 方向半块长度（与走穿阈值一致，对齐 ETH 开源 legged_gym 原版）
        #    注：距离分使用"累加正向位移"（不惩罚合理回退）
        terrain_length = getattr(getattr(self, "terrain", None), "env_length", None)
        if terrain_length is None or terrain_length <= 0:
            terrain_length = float(getattr(self.cfg.terrain, "terrain_length", 8.0))
        terrain_length = float(terrain_length)
        # 走穿/距离判定半块长度（与 ETH 开源 legged_gym 原版一致）
        walk_through_distance = terrain_length / 2
        if walk_through_distance > 0:
            distance_ratio = torch.clamp(self.cumulative_forward_distance / walk_through_distance, max=1.0)
        else:
            distance_ratio = torch.zeros_like(self.cumulative_forward_distance)
        distance_score = distance_ratio * 100.0

        # 2. 时间分数（§5）：仅走穿地形块时给分
        #    触发条件：x_current - x_init >= L_terrain / 2（"净位移" >= 半块长度，与完成判定一致）
        #    time_score = max(0, 1 - Step_alive / Step_max) × 100
        #    注：距离分用累加正向位移、时间分用净位移，两者解耦（明确要求）
        #    x_init 用 episode_start_pos_x（实际起始位置），而非 env_origins（地形块中心）
        net_displacement = self.root_states[:, 0] - self.episode_start_pos_x
        walk_through_mask = (net_displacement >= walk_through_distance).float()
        step_ratio = torch.clamp(self.episode_length_buf.float() / self.max_episode_length, max=1.0)
        time_min_score = getattr(self.cfg.scoring, "time_min_score", 0.0)
        time_raw = 100.0 * (1.0 - step_ratio)
        time_score = walk_through_mask * torch.clamp(time_raw, min=time_min_score)

        # 3. 姿态分数 = 100 × exp(-k × 平均偏移量)，其中偏移量 = |roll| + |pitch|
        posture_k = getattr(self.cfg.scoring, "posture_k", 5.0)
        avg_posture_deviation = self.cumulative_posture_deviation / episode_length_safe
        posture_score = 100.0 * torch.exp(-posture_k * avg_posture_deviation)

        # 4. 能耗分数（基于每步机械功率和的平均值）
        # E_t = sum_j(|qvel_j| × |torque_j|)；energy_score = 100 × exp(-k_energy × 平均 E_t)
        energy_k = getattr(self.cfg.scoring, "energy_k", 0.01)
        mechanical_power_avg = self.cumulative_mechanical_power / episode_length_safe
        energy_score = 100.0 * torch.exp(-energy_k * mechanical_power_avg)

        # 5. 速度跟踪分数（保留作为附加监控指标，不参与总分）
        tracking_sigma = getattr(self.cfg.scoring, "tracking_sigma", 0.25)
        avg_velocity_deviation = self.cumulative_velocity_deviation / episode_length_safe
        velocity_score = 100.0 * torch.exp(-(avg_velocity_deviation**2) / (tracking_sigma**2))

        # 6. 总分 = distance × 0.4 + time × 0.2 + energy × 0.2 + posture × 0.2（移除外层完成系数）
        distance_weight = getattr(self.cfg.scoring, "distance_weight", 0.4)
        time_weight = getattr(self.cfg.scoring, "time_weight", 0.2)
        energy_weight = getattr(self.cfg.scoring, "energy_weight", 0.2)
        posture_weight = getattr(self.cfg.scoring, "posture_weight", 0.2)

        total_score = (
            distance_score * distance_weight
            + time_score * time_weight
            + energy_score * energy_weight
            + posture_score * posture_weight
        )

        scores = {
            "total_score": torch.clamp(total_score, min=0.0),
            "distance_score": distance_score,
            "time_score": time_score,
            "energy_score": energy_score,
            "pose_score": posture_score,
            "velocity_score": velocity_score,
        }

        return scores

    def _get_env_data(self, env_id: int) -> Dict[str, Any]:
        """获取单个环境的数据用于评分

        Args:
            env_id: 环境ID

        Returns:
            Dict: 环境数据字典
        """
        # 当前地形块 X 方向长度（用于距离分数）；plane 模式下回退到 cfg.terrain.terrain_length
        terrain_length = getattr(getattr(self, "terrain", None), "env_length", None)
        if terrain_length is None or terrain_length <= 0:
            terrain_length = float(getattr(self.cfg.terrain, "terrain_length", 8.0))

        # §5：净位移 = x_current - x_init（用于"走穿"判定）
        # 距离分用累加正向位移、时间分/走穿判定用净位移，两者解耦
        # x_init 用 episode_start_pos_x（实际起始位置），而非 env_origins（地形块中心）
        net_displacement = float((self.root_states[env_id, 0] - self.episode_start_pos_x[env_id]).item())

        env_data = {
            "episode_length": int(self.episode_length_buf[env_id].item()),
            "max_episode_length": int(self.max_episode_length),
            "base_pos": self.base_pos[env_id],
            "rpy": self.rpy[env_id],
            "base_lin_vel": self.base_lin_vel[env_id],
            "commands": self.commands[env_id],
            "reset_buf": self.reset_buf[env_id],
            "cumulative_posture_deviation": float(self.cumulative_posture_deviation[env_id].item()),
            "cumulative_velocity_deviation": float(self.cumulative_velocity_deviation[env_id].item()),
            "cumulative_forward_distance": float(self.cumulative_forward_distance[env_id].item()),
            "cumulative_mechanical_power": float(self.cumulative_mechanical_power[env_id].item()),
            "terrain_length": float(terrain_length),
            "net_displacement": net_displacement,
            "target_velocity": self.scoring_target_velocity,
            "actual_velocity": float(self.base_lin_vel[env_id, 0].item()),
        }

        return env_data

    def reset_idx(self, env_ids):
        """重置环境，包含评分数据采集和状态颜色初始化"""
        # 在重置前采集评分数据（episode_length_buf 还未被 super().reset_idx() 清零）
        # 注意：即使未启用 monitoring，也需要缓存 last_episode_scores，供 base_env 评估流程复用
        if self.enable_scoring and len(env_ids) > 0:
            self._collect_episode_data(env_ids)

        # 调用父类重置
        super().reset_idx(env_ids)

        # §4：记录 episode 初始时刻实际 x（而非 env_origins.x，避免 ±1m 起始扰动）
        # 该刷新不受 enable_scoring 控制——completion / walk-through / check_termination
        # 的正确性依赖它始终被维护。
        if len(env_ids) > 0:
            self.episode_start_pos_x[env_ids] = self.base_pos[env_ids, 0]

        # 重置评分缓冲区
        if self.enable_scoring and hasattr(self, "episode_scores"):
            for key in self.episode_scores:
                self.episode_scores[key][env_ids] = 0.0
            # 重置累积偏差缓冲区
            self.cumulative_posture_deviation[env_ids] = 0.0
            self.cumulative_velocity_deviation[env_ids] = 0.0
            self.cumulative_forward_distance[env_ids] = 0.0
            self.cumulative_mechanical_power[env_ids] = 0.0
            self.last_base_pos_x[env_ids] = self.base_pos[env_ids, 0]

        # 注意：这里故意不重置 env_states / failure_frame_counters / 颜色。
        # 失败态的红色、超时态的黄色、完成态的蓝色都由 _update_state_colors
        # 在 post_physics_step 末尾统一点亮并倒计时恢复 normal。
        # 若此处立刻刷回 normal，会把刚检测到的失败颜色瞬间抹掉，
        # 导致用户在录像里根本看不到失败标识。

    def _collect_episode_data(self, env_ids: torch.Tensor) -> None:
        """采集episode结束时的数据（批量向量化版本，避免逐环境 .item() 导致的 GPU→CPU 同步开销）"""
        if not self.enable_scoring or not hasattr(self, "episode_scores"):
            return

        try:
            n = len(env_ids)
            if n == 0:
                return

            # ---- 一次性批量从 GPU 拷贝到 CPU，只触发一次同步 ----
            total_scores_cpu = self.episode_scores["total_score"][env_ids].cpu().numpy()
            distance_scores_cpu = self.episode_scores["distance_score"][env_ids].cpu().numpy()
            time_scores_cpu = self.episode_scores["time_score"][env_ids].cpu().numpy()
            energy_scores_cpu = self.episode_scores["energy_score"][env_ids].cpu().numpy()
            velocity_scores_cpu = self.episode_scores["velocity_score"][env_ids].cpu().numpy()
            posture_scores_cpu = self.episode_scores["pose_score"][env_ids].cpu().numpy()
            survival_steps_cpu = self.episode_length_buf[env_ids].cpu().numpy()
            roll_cpu = self.rpy[env_ids, 0].cpu().numpy()
            pitch_cpu = self.rpy[env_ids, 1].cpu().numpy()
            height_cpu = self.base_pos[env_ids, 2].cpu().numpy()
            velocity_cpu = self.base_lin_vel[env_ids, 0].cpu().numpy()
            timeout_cpu = self.time_out_buf[env_ids].cpu().numpy()
            reset_cpu = self.reset_buf[env_ids].cpu().numpy()
            env_ids_cpu = env_ids.cpu().numpy()

            # §7 任务评估数据：净位移 x_final - x_init 与平均单步能耗
            # x_init 用 episode_start_pos_x（实际起始位置），而非 env_origins（地形块中心）
            net_displacement_cpu = (self.root_states[env_ids, 0] - self.episode_start_pos_x[env_ids]).cpu().numpy()
            cum_mech_power_cpu = self.cumulative_mechanical_power[env_ids].cpu().numpy()

            # 批量计算 completed 标志（向量化）
            completed_flags = self._check_episode_completed_batch(env_ids)

            # 常量，只取一次
            target_height = float(getattr(self.cfg.rewards, "base_height_target", 0.35))
            max_steps = int(self.max_episode_length)

            # 批量查地形缓存
            has_difficulty = hasattr(self, "_terrain_difficulty_levels")
            if has_difficulty:
                terrain_levels_cpu = self._terrain_difficulty_levels[env_ids].cpu().numpy()

            # ---- 在 CPU 端组装字典，无 GPU 同步开销 ----
            all_scores = []
            for i in range(n):
                env_id_int = int(env_ids_cpu[i])
                is_timeout = bool(timeout_cpu[i])
                # §4：completed 由"净位移 x_current - x_init >= L_terrain"判定（优先级最高）
                # 其次若是 timeout 则算超时，否则算 failed
                is_completed = bool(completed_flags[i])
                is_timeout_only = is_timeout and not is_completed
                is_failed = bool(reset_cpu[i]) and not is_timeout and not is_completed

                # 平均单步能耗 = 累积机械功率 / 存活步数
                survival_steps_i = int(survival_steps_cpu[i])
                avg_mech_power_i = float(cum_mech_power_cpu[i]) / survival_steps_i if survival_steps_i > 0 else 0.0
                # 任务结束方式：用单一字段表达（completed / failed / timeout）
                if is_completed:
                    episode_end_reason = "completed"
                elif is_timeout_only:
                    episode_end_reason = "timeout"
                elif is_failed:
                    episode_end_reason = "failed"
                else:
                    episode_end_reason = "running"

                scores = {
                    "total_score": float(total_scores_cpu[i]),
                    "distance_score": float(distance_scores_cpu[i]),
                    "time_score": float(time_scores_cpu[i]),
                    "energy_score": float(energy_scores_cpu[i]),
                    "pose_score": float(posture_scores_cpu[i]),
                    "velocity_score": float(velocity_scores_cpu[i]),
                    "survival_steps": survival_steps_i,
                    "max_steps": max_steps,
                    "actual_roll": float(roll_cpu[i]),
                    "actual_pitch": float(pitch_cpu[i]),
                    "actual_height": float(height_cpu[i]),
                    "target_height": target_height,
                    "actual_velocity": float(velocity_cpu[i]),
                    "target_velocity": self.scoring_target_velocity,
                    # § 7 任务评估数据：净位移、平均单步能耗、任务结束方式
                    "net_displacement": float(net_displacement_cpu[i]),
                    "mechanical_power": avg_mech_power_i,
                    "episode_end_reason": episode_end_reason,
                    "completed_task_count": int(is_completed),
                    "failed_task_count": int(is_failed),
                    "timeout_task_count": int(is_timeout_only),
                }

                # 查缓存获取地形信息（O(1)，纯 CPU 操作）
                scores["terrain_type"] = self._terrain_type_cache[env_id_int] if self._terrain_type_cache else "plane"
                scores["terrain_level"] = int(terrain_levels_cpu[i]) if has_difficulty else 0

                self.last_episode_scores[env_id_int] = scores
                all_scores.append((env_id_int, scores))

            # 监控采集：批量处理完后统一调用
            if self.enable_monitoring and hasattr(self, "monitor") and all_scores:
                for env_id_int, scores in all_scores:
                    self.monitor.collect_episode_data(torch.tensor([env_id_int]), scores)

        except Exception as e:
            self.logger.error(f"Failed to collect episode data: {e}")

    def _get_completion_distance_threshold(self) -> float:
        """获取 completed 判定的距离阈值（§4：L_terrain，整块地形长度）

        条款说明：在多地形 + 域随机化条件下走穿当前地形块，
            即 x_current - x_init >= L_terrain 时判定为任务完成，提前结束 episode。

        说明：
          - 基类 legged_robot.check_termination 的距离 reset 阈值亦对齐到 L_terrain，
            保证"走穿整块地形"物理可达。
          - GO2EducationalEnv.check_termination 在失败/超时基础上，额外加入
            "净位移 >= L_terrain → 提前 reset"分支（对应 §4："提前结束 episode"）。
          - L_terrain 来自 Terrain.env_length（trimesh 模式下由 cfg.terrain.terrain_length
            决定），plane 模式下直接 fallback 到 cfg.terrain.terrain_length。
        """
        env_length = getattr(getattr(self, "terrain", None), "env_length", None)
        if env_length is None:
            # plane 模式 fallback 到 cfg.terrain.terrain_length
            env_length = float(getattr(self.cfg.terrain, "terrain_length", 8.0))
        # §4：完成判定阈值 = L_terrain / 2（半块长度，对齐 ETH 开源 legged_gym 原版）
        # 起点在地形块中心，走 L/2 即到达本块 X 边界，避免跨入相邻地形块
        return float(env_length) / 2

    def _check_episode_completed_batch(self, env_ids: torch.Tensor) -> list:
        """批量判断 episode 是否完成（§4，向量化版本）

        判定规则：
            x_current - x_init >= L_terrain   →  任务完成

        注意 §5 明确说明：
          - 距离分数使用"累加正向位移" cumulative_forward_distance（不惩罚合理回退）
          - 任务完成判定使用"净位移" x_current - x_init（确保真正走出地形）
          - 两者解耦

        Args:
            env_ids: 需要检查的环境ID张量

        Returns:
            list[bool]: 每个环境是否完成的标志列表
        """
        n = len(env_ids)
        if n == 0:
            return []

        distance_threshold = self._get_completion_distance_threshold()

        # §4/§5：完成判定用净位移 dx = x_current - x_init
        # x_init 用 episode_start_pos_x（实际起始位置），而非 env_origins（地形块中心）
        # 避免 _reset_root_states 中 U(-1, 1) 随机扰动带来的 ±1m 判定误差
        dx = self.root_states[env_ids, 0] - self.episode_start_pos_x[env_ids]

        completed_mask = dx >= distance_threshold

        return completed_mask.cpu().tolist()

    def _check_episode_completed_from_buffers(self, env_id_int: int) -> bool:
        """从缓冲区判断 episode 是否完成（单环境版本，保留向后兼容）

        当 X 方向净位移 >= L_terrain 时判定为任务完成。
        x_init 用 episode_start_pos_x（实际起始位置），而非 env_origins（地形块中心），
        避免 _reset_root_states 中 U(-1, 1) 随机扰动带来的 ±1m 判定误差。
        """
        distance_threshold = self._get_completion_distance_threshold()

        dx = float((self.root_states[env_id_int, 0] - self.episode_start_pos_x[env_id_int]).item())

        return dx >= distance_threshold

    def _get_env_terrain_info(self, env_id: int):
        """获取环境的地形类型和难度级别（查预计算缓存，O(1)）"""
        terrain_type = self._terrain_type_cache[env_id] if self._terrain_type_cache else "plane"
        terrain_level = (
            int(self._terrain_difficulty_levels[env_id].item()) if hasattr(self, "_terrain_difficulty_levels") else 0
        )
        return terrain_type, terrain_level

    def export_training_data(self, filepath: str, format: str = "json") -> None:
        """导出训练数据

        Args:
            filepath: 导出文件路径
            format: 导出格式 ("json" | "csv")
        """
        if not self.enable_monitoring or not hasattr(self, "monitor"):
            self.logger.warning("Monitoring not enabled, cannot export data")
            return

        try:
            self.monitor.export_data(filepath, format)
            self.logger.info(f"Training data exported to: {filepath}")
        except Exception as e:
            self.logger.error(f"Failed to export training data: {e}")

    def get_task_info(self) -> Dict[str, Any]:
        """获取任务信息"""
        info = {
            "task_type": self.task_type,
            "num_envs": self.num_envs,
            "max_episode_length": int(self.max_episode_length),
            "episode_length_s": self.cfg.env.episode_length_s,
            "enable_scoring": self.enable_scoring,
            "enable_monitoring": self.enable_monitoring,
        }

        # 添加任务特定信息
        if hasattr(self.cfg, "scoring"):
            info.update(
                {
                    "distance_weight": getattr(self.cfg.scoring, "distance_weight", 0.4),
                    "time_weight": getattr(self.cfg.scoring, "time_weight", 0.2),
                    "energy_weight": getattr(self.cfg.scoring, "energy_weight", 0.2),
                    "posture_weight": getattr(self.cfg.scoring, "posture_weight", 0.2),
                    "tracking_sigma": getattr(self.cfg.scoring, "tracking_sigma", 0.25),
                    "posture_k": getattr(self.cfg.scoring, "posture_k", 5.0),
                    "energy_k": getattr(self.cfg.scoring, "energy_k", 0.01),
                    "target_height": getattr(self.cfg.scoring, "target_height", 0.35),
                }
            )

        return info

    def validate_config(self) -> bool:
        """验证配置的有效性"""
        try:
            # 检查基础配置
            if not hasattr(self.cfg.env, "task"):
                raise ValueError("Missing cfg.env.task")

            # 检查评分配置
            if not hasattr(self.cfg, "scoring"):
                self.logger.warning("Missing scoring config")
            else:
                required_params = [
                    "distance_weight",
                    "time_weight",
                    "energy_weight",
                    "posture_weight",
                    "posture_k",
                ]
                for param in required_params:
                    if not hasattr(self.cfg.scoring, param):
                        self.logger.warning(f"Missing scoring parameter: {param}")

            # 检查速度范围
            if hasattr(self.cfg.commands.ranges, "lin_vel_x"):
                lin_vel_range = self.cfg.commands.ranges.lin_vel_x
                if lin_vel_range[0] >= lin_vel_range[1]:
                    raise ValueError("Invalid lin_vel_x range")

            return True

        except Exception as e:
            self.logger.error(f"Config validation failed: {e}")
            return False

    # ============================================================================
    # 终止条件相关方法
    # ============================================================================

    def _initialize_termination_system(self) -> None:
        """初始化终止条件系统"""
        try:
            # 构建不同类型的接触索引
            self._build_contact_indices()

            # 获取终止配置参数
            self._load_termination_config()

            self.logger.info(f"Termination system initialized for task: {self.task_type}")

        except Exception as e:
            self.logger.error(f"Failed to initialize termination system: {e}")
            raise

    def _build_contact_indices(self) -> None:
        """构建不同类型的接触索引"""
        # 获取所有刚体名称
        body_names = self.gym.get_actor_rigid_body_names(self.envs[0], self.actor_handles[0])
        # 缓存给 check_termination 反查 body 名使用（例如日志里显示 "FR_thigh"）
        self._body_names_cache = list(body_names)

        # 构建主体接触索引
        base_bodies = getattr(self.cfg.termination, "base_contact_bodies", ["base"])
        self.base_contact_indices = self._build_body_indices(body_names, base_bodies)

        # 构建关节接触索引
        if hasattr(self.cfg.termination, "joint_contact_bodies"):
            joint_bodies = self.cfg.termination.joint_contact_bodies
            self.joint_contact_indices = self._build_body_indices(body_names, joint_bodies)
        else:
            self.joint_contact_indices = torch.tensor([], dtype=torch.long, device=self.device)

        # 构建足部接触索引（允许的接触）
        foot_bodies = getattr(self.cfg.termination, "foot_contact_bodies", ["foot"])
        self.foot_contact_indices = self._build_body_indices(body_names, foot_bodies)

        self.logger.debug(
            f"Contact indices built - Base: {len(self.base_contact_indices)}, "
            f"Joint: {len(self.joint_contact_indices)}, Foot: {len(self.foot_contact_indices)}"
        )

    def _build_body_indices(self, body_names, target_bodies):
        """构建指定身体部位的接触索引"""
        indices = []
        for target in target_bodies:
            matching_bodies = [name for name in body_names if target in name]
            for body_name in matching_bodies:
                try:
                    idx = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], body_name)
                    indices.append(idx)
                except:
                    self.logger.warning(f"Could not find body: {body_name}")

        return torch.tensor(indices, dtype=torch.long, device=self.device)

    def _load_termination_config(self) -> None:
        """加载终止条件配置参数"""
        # 默认配置
        self.termination_config = {
            "base_contact_threshold": 1.0,
            "joint_contact_threshold": 0.5,
            "max_roll": 0.6,
            "max_pitch": 0.8,
            "enable_joint_termination": True,
            "log_termination_reasons": False,
        }

        # 从配置文件加载（如果存在）
        if hasattr(self.cfg, "termination"):
            term_cfg = self.cfg.termination
            self.termination_config.update(
                {
                    "base_contact_threshold": getattr(term_cfg, "base_contact_threshold", 1.0),
                    "joint_contact_threshold": getattr(term_cfg, "joint_contact_threshold", 0.5),
                    "max_roll": getattr(term_cfg, "max_roll_stand", 0.6),
                    "max_pitch": getattr(term_cfg, "max_pitch_stand", 0.8),
                    "enable_joint_termination": getattr(term_cfg, "enable_joint_termination", True),
                }
            )

    def set_camera_location(self, camera_handle, env_handle, position, lookat):
        """Set camera position and direction, adapted specifally for kaiwu"""
        camera_position = gymapi.Vec3(position[0], position[1], position[2])
        camera_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.set_camera_location(camera_handle, env_handle, camera_position, camera_target)

    def check_termination(self):
        """终止条件检查（§4）：
        - 任务完成：走穿当前地形块（净位移 x_current - x_init >= L_terrain）→ 提前结束 episode
        - 任务失败：主体或关节接触地面 / 姿态超限
        - 任务超时：达到 max_step 仍未走穿
        """
        try:
            # 1. 主体接触检测（最高优先级）
            base_contact = self._check_body_contact(
                body_indices=self.base_contact_indices,
                force_threshold=self.termination_config["base_contact_threshold"],
            )

            # 2. 关节接触检测
            joint_contact = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            if self.termination_config["enable_joint_termination"] and len(self.joint_contact_indices) > 0:
                joint_contact = self._check_body_contact(
                    body_indices=self.joint_contact_indices,
                    force_threshold=self.termination_config["joint_contact_threshold"],
                )

            # 3. 姿态角度检测
            orientation_fail = self._check_orientation_limits(
                max_roll=self.termination_config["max_roll"], max_pitch=self.termination_config["max_pitch"]
            )

            # 4. 综合终止条件（失败类）
            self.reset_buf = base_contact | joint_contact | orientation_fail

            # 4.1 记录每个 env 的真实失败触发源（仅对本帧新失败的 env 写入）。
            #     优先级：base_contact > joint_contact > orientation_fail，
            #     与 reset_buf 组合顺序一致；若 env 未失败则保持原值，
            #     供下一次 _log_failure_event 打印出 reason 字段。
            #     同时根据 per-body 接触力反查出具体哪一块骨骼超阈值，
            #     写入 last_fail_bodies，供日志里显示 "bodies=FR_thigh,RL_calf" 之类。
            # Performance guard: this diagnostic path triggers 4 GPU->CPU syncs per step
            # (base/joint/orient masks + full contact_forces norm) plus a Python per-env
            # loop. It is only needed for eval-side failure logging; gated on
            # enable_failure_logging so the training path (default-off) stays fast.
            # 性能保护：该诊断路径每步 4 次 GPU->CPU 同步 + 全 env Python 循环，
            # 仅评估侧失败日志需要，用 enable_failure_logging 守护，训练路径默认关闭。
            if self.enable_failure_logging:
                try:
                    fail_mask = (base_contact | joint_contact | orientation_fail).detach().cpu().numpy()
                    if fail_mask.any():
                        base_np = base_contact.detach().cpu().numpy()
                        joint_np = joint_contact.detach().cpu().numpy()
                        orient_np = orientation_fail.detach().cpu().numpy()

                        # per-body 力反查：一次拷到 CPU，避免循环里反复 GPU->CPU 同步
                        # contact_forces 形状 (num_envs, num_bodies, 3)
                        base_thr = float(self.termination_config["base_contact_threshold"])
                        joint_thr = float(self.termination_config["joint_contact_threshold"])
                        base_idx_list = (
                            self.base_contact_indices.detach().cpu().tolist()
                            if hasattr(self.base_contact_indices, "detach")
                            else list(self.base_contact_indices)
                        )
                        joint_idx_list = (
                            self.joint_contact_indices.detach().cpu().tolist()
                            if hasattr(self.joint_contact_indices, "detach")
                            else list(self.joint_contact_indices)
                        )
                        force_mag_cpu = None
                        if len(base_idx_list) + len(joint_idx_list) > 0:
                            force_mag_cpu = torch.norm(self.contact_forces, dim=-1).detach().cpu().numpy()

                        for i in range(self.num_envs):
                            if not fail_mask[i]:
                                continue
                            if base_np[i]:
                                self.last_fail_reason[i] = "base_contact"
                            elif joint_np[i]:
                                self.last_fail_reason[i] = "joint_contact"
                            elif orient_np[i]:
                                self.last_fail_reason[i] = "orientation_fail"

                            # 反查具体超阈值 body（仅接触类失败需要；姿态超限不涉及 body）
                            names_hit: list = []
                            if force_mag_cpu is not None and (base_np[i] or joint_np[i]):
                                if base_np[i]:
                                    for bidx in base_idx_list:
                                        if 0 <= bidx < force_mag_cpu.shape[1] and force_mag_cpu[i, bidx] > base_thr:
                                            if 0 <= bidx < len(self._body_names_cache):
                                                names_hit.append(self._body_names_cache[bidx])
                                if joint_np[i]:
                                    for bidx in joint_idx_list:
                                        if 0 <= bidx < force_mag_cpu.shape[1] and force_mag_cpu[i, bidx] > joint_thr:
                                            if 0 <= bidx < len(self._body_names_cache):
                                                names_hit.append(self._body_names_cache[bidx])
                            self.last_fail_bodies[i] = ",".join(names_hit)
                except Exception as _e:
                    # 记录 reason 属诊断功能，任何异常不应影响主流程。
                    self.logger.debug(f"record fail reason skipped: {_e}")

            # 5. 任务完成检测（§4）：
            #    走穿当前地形块：x_current - x_init >= L_terrain / 2 → 提前结束 episode
            #    （半块长度，对齐 ETH 开源 legged_gym 原版，避免跨入相邻地形块导致评估污染）
            #    x_init 用 episode_start_pos_x（实际起始位置），而非 env_origins（地形块中心）
            terrain_length = getattr(getattr(self, "terrain", None), "env_length", None)
            if terrain_length is None or terrain_length <= 0:
                terrain_length = float(getattr(self.cfg.terrain, "terrain_length", 8.0))
            terrain_length = float(terrain_length)
            if terrain_length > 0:
                net_displacement = self.root_states[:, 0] - self.episode_start_pos_x
                completed_buf = net_displacement >= (terrain_length / 2)
                self.reset_buf |= completed_buf
                # 持久化本帧走穿标志，供 _update_state_colors 在 reset_idx 之后使用。
                self.completed_buf = completed_buf
            else:
                # 没有有效 terrain_length（异常配置），本帧没有任何 env 走穿。
                self.completed_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

            # 6. 超时检测
            self.time_out_buf = self.episode_length_buf >= self.max_episode_length
            self.reset_buf |= self.time_out_buf

        except Exception as e:
            self.logger.error(f"Termination check failed: {e}")
            super().check_termination()
            # 异常 fallback 下必须清零 completed_buf，避免残留上一帧的走穿标志
            # 污染下一帧 _update_state_colors 的判定（否则新 episode 第一帧会被误判成 completed）。
            self.completed_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _check_body_contact(self, body_indices, force_threshold):
        """检测指定身体部位的接触"""
        if len(body_indices) == 0:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # 计算接触力
        contact_forces = self.contact_forces[:, body_indices, :]
        contact_magnitudes = torch.norm(contact_forces, dim=-1)

        # 检测是否超过阈值
        contact_exceeded = contact_magnitudes > force_threshold

        # 任何一个部位接触都算失败
        any_contact = torch.any(contact_exceeded, dim=1)

        return any_contact

    def _check_orientation_limits(self, max_roll, max_pitch):
        """检测姿态角度限制"""
        roll_exceeded = torch.abs(self.rpy[:, 0]) > max_roll
        pitch_exceeded = torch.abs(self.rpy[:, 1]) > max_pitch

        orientation_fail = roll_exceeded | pitch_exceeded

        return orientation_fail

    def _init_custom_module(self, cfg):
        """
        引入用户自定义模块、加载处理器类

        注意：此方法在父类 super().__init__() 之前调用，仅加载类定义
        实例化在父类初始化之后的 _init_custom_processors() 中进行
        """

        # 初始化模块引用
        self.reward_process_list = []  # 记录被 RewardMgr 重写的奖励函数名
        self.reward_mgr = None
        self.observation_mgr = None

        # 检查配置
        if not hasattr(cfg.env, "algo"):
            return

        algo = cfg.env.algo

        if algo == "ppo":
            # 加载处理器类
            try:
                from agent_ppo.feature.reward_process import RewardProcess

                self._reward_process_class = RewardProcess
                self.logger.info("Loaded RewardProcess from agent_ppo.feature")
            except ImportError as e:
                self._reward_process_class = None
                self.logger.error(f"Failed to load RewardProcess from agent_ppo: {e}")

            try:
                from agent_ppo.feature.observation_process import ObservationProcess

                self._observation_process_class = ObservationProcess
                self.logger.info("Loaded ObservationProcess from agent_ppo.feature")
            except ImportError as e:
                self._observation_process_class = None
                self.logger.error(f"Failed to load ObservationProcess from agent_ppo: {e}")

        else:
            # 加载 DIY 处理器类
            try:
                from agent_diy.feature.reward_process import RewardProcess

                self._reward_process_class = RewardProcess
                self.logger.info("Loaded RewardProcess from agent_diy.feature")
            except ImportError as e:
                self._reward_process_class = None
                self.logger.error(f"Failed to load RewardProcess from agent_diy: {e}")

            try:
                from agent_diy.feature.observation_process import ObservationProcess

                self._observation_process_class = ObservationProcess
                self.logger.info("Loaded ObservationProcess from agent_diy.feature")
            except ImportError as e:
                self._observation_process_class = None
                self.logger.error(f"Failed to load ObservationProcess from agent_diy: {e}")

    def _init_custom_processors(self):
        """
        实例化处理器并绑定奖励函数
        """
        import inspect

        # 实例化奖励处理器
        if hasattr(self, "_reward_process_class") and self._reward_process_class is not None:
            try:
                self.reward_process = self._reward_process_class(self)
                self.logger.info(f"Initialized RewardProcess: {self._reward_process_class}")

                # 绑定奖励函数到环境
                for name, method in inspect.getmembers(self.reward_process, inspect.ismethod):
                    if name.startswith("_reward_"):
                        # 直接绑定方法，method 保留对 reward_process 的引用
                        setattr(self, name, method)
                        # 添加到 reward_process_list，标记为已重写
                        self.reward_process_list.append(name)
                        self.logger.info(f"Bound manager reward function: {name}")

                # 更新 reward_functions 列表中的 None 占位符
                self._update_reward_function_list()

            except Exception as e:
                self.logger.error(f"Failed to initialize RewardProcess: {e}")
                self.reward_process = None

        # 实例化观测处理器
        if hasattr(self, "_observation_process_class") and self._observation_process_class is not None:
            try:
                self.observation_process = self._observation_process_class(self)
                self.logger.info(f"Initialized ObservationProcess: {self._observation_process_class}")
            except Exception as e:
                self.logger.error(f"Failed to initialize ObservationProcess: {e}")
                self.observation_process = None

    def _update_reward_function_list(self):
        """
        更新 reward_functions 列表，将 None 占位符替换为实际函数

        在 RewardProcess 初始化并绑定后调用
        """
        for i, (name, func) in enumerate(zip(self.reward_names, self.reward_functions)):
            if func is None:
                func_name = f"_reward_{name}"
                if hasattr(self, func_name):
                    # 从 RewardProcess 成功绑定了函数
                    self.reward_functions[i] = getattr(self, func_name)
                    self.logger.info(f"Updated reward_functions[{i}] with {func_name} from RewardProcess")
                else:
                    # 仍然找不到函数，记录警告但不抛出异常
                    # 这样可以让环境继续运行，只是跳过这个奖励项
                    self.logger.warning(
                        f"Reward function '{func_name}' not found in environment or RewardProcess. "
                        f"Scale: {self.reward_scales.get(name, 0.0)} will be skipped. "
                        f"Please define it in RewardProcess if needed."
                    )
                    # 保持为 None，在 compute_reward 中会被跳过
                    self.reward_functions[i] = None

    def _prepare_reward_function(self):
        """
        重写父类方法，支持从 RewardProcess 查找自定义奖励函数

        关键改进：
        1. 使用 hasattr 检查函数是否存在，避免直接 getattr 报错
        2. 延迟处理：先初始化 RewardProcess，再调用此方法
        3. 自动从 RewardProcess 查找缺失的奖励函数
        """
        # 移除零权重的奖励项，并缩放非零权重
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt

        # 准备奖励函数列表
        self.reward_functions = []
        self.reward_names = []

        for name, scale in self.reward_scales.items():
            if name == "termination":
                continue

            self.reward_names.append(name)
            func_name = f"_reward_{name}"

            # 使用 hasattr 安全检查
            if hasattr(self, func_name):
                # 函数存在，直接获取
                self.reward_functions.append(getattr(self, func_name))
            else:
                # 函数不存在，暂时添加 None 占位
                # 稍后在 _init_custom_processors 中会尝试从 RewardProcess 绑定
                self.reward_functions.append(None)
                self.logger.warning(
                    f"⚠️  Reward function '{func_name}' not found in environment. "
                    f"Will try to bind from RewardProcess later. Scale: {scale}"
                )

        # 初始化 episode_sums
        self.episode_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            for name in self.reward_scales.keys()
        }

    def compute_reward(self):
        """
        计算奖励

        优先级：
        1. RewardProcess.process()（如果定义）
        2. _default_compute_reward()（默认实现）

        - 训练模式: 如果用户定义了process, 则完全使用用户版本; 否则使用默认机制
        - 评估模式: 始终使用默认的分项reward机制
        """

        # 优先级 1: 检查是否有 RewardProcess 且定义了 process
        if not self.cfg.terrain.is_eval and self.reward_process is not None and hasattr(self.reward_process, "process"):
            # 调用处理器的 process 方法
            self.reward_process.process()

        # 优先级 2: 使用默认实现
        else:
            self._default_compute_reward()

        # 计算教学评分（如果启用）
        if self.enable_scoring and hasattr(self, "scorer"):
            try:
                # 先批量更新累积偏差（向量化操作，高效）
                self._update_cumulative_deviations()
                # 再批量计算评分（向量化操作，高效）
                self._compute_educational_scores()
            except Exception as e:
                self.logger.error(f"Educational scoring failed for task {self.task_type}: {e}")
                # 继续训练，不中断

    def _default_compute_reward(self):
        """
        默认的reward计算实现

        关键特性：
        - 优先使用 RewardMgr 重写的 _reward_xxx 方法
        - reward_process_list 记录了被重写的奖励函数名
        - 如果函数名在 reward_process_list 中，说明已经被管理器或模块绑定，直接调用
        - 否则调用基类的默认实现
        """
        self.rew_buf[:] = 0.0

        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]

            # 检查奖励函数是否为 None，如果是则跳过
            if self.reward_functions[i] is None:
                self.logger.warning(f"Reward function for '{name}' is None, skipping")
                continue

            # 训练场景
            if not self.cfg.terrain.is_eval:
                func_name = f"_reward_{name}"

                # 检查是否被管理器或模块重写
                if func_name in self.reward_process_list:
                    # 使用绑定的方法（管理器方法或函数式方法）
                    func = getattr(self, func_name, None)
                    if func is not None:
                        rew = func() * self.reward_scales[name]
                    else:
                        # 如果获取不到，使用 reward_functions 中的引用
                        rew = self.reward_functions[i]() * self.reward_scales[name]
                else:
                    # 使用基类默认实现
                    rew = self.reward_functions[i]() * self.reward_scales[name]

            # 评估场景
            else:
                rew = self.reward_functions[i]() * self.reward_scales[name]

            self.rew_buf += rew
            self.episode_sums[name] += rew

        # 正奖励限制
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.0)

        # 终止奖励
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def compute_observations(self):
        """
        计算观测值

        优先级：
        1. ObservationProcess.process()
        2. _default_compute_observations()
        """

        # 优先级 1: 检查是否有 ObservationProcess
        if (
            not self.cfg.terrain.is_eval
            and self.observation_process is not None
            and hasattr(self.observation_process, "process")
        ):
            # 调用处理器的 process 方法
            self.observation_process.process()

        # 优先级 2: 使用默认实现
        else:
            self._default_compute_observations()

    def _default_compute_observations(self):
        """默认的observation计算实现 - 直接调用父类LeggedRobot的compute_observations()方法"""
        super().compute_observations()

    # ============================================================================
    # Rigid Body State Support
    # ============================================================================

    def _init_buffers(self):
        """扩展基类的buffer初始化，添加rigid_body_state支持"""
        # 先调用基类初始化
        super()._init_buffers()

        # 获取 rigid_body_state tensor（参考基类实现）
        rigid_body_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)

        # 刷新状态
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # 创建 rigid_body_states（会在 post_physics_step 中每帧覆盖）
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state_tensor).view(self.num_envs, -1, 13)

        # 从 rigid_body_states 提取足部状态（会在 post_physics_step 中每帧更新）
        self.feet_pos = self.rigid_body_states[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_body_states[:, self.feet_indices, 7:10]

        # 初始化 last_contacts（唯一需要独立缓冲区的）
        self.last_contacts = torch.zeros(
            self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False
        )

        self.logger.info("Rigid body state buffers initialized for foot_slide and clearance rewards")

    def post_physics_step(self):
        """
        扩展基类的post_physics_step，添加rigid_body_state刷新和足部接触计算

        注意：rigid_body_states 在 _init_buffers 中一次性 acquire + wrap，
        这里只需 refresh 即可自动更新底层数据
        """
        # Step 1: 刷新基础状态张量
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)  # rigid_body_states 自动更新

        self.episode_length_buf += 1
        self.common_step_counter += 1

        # Step 2: 准备基础数据（base quantities）
        self.base_pos[:] = self.root_states[:, 0:3]
        self.base_quat[:] = self.root_states[:, 3:7]
        self.rpy[:] = get_euler_xyz_in_tensor(self.base_quat[:])
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        # Step 3: 提取足部状态（rigid_body_states 已通过 refresh 自动更新）
        # 注意：feet_pos 和 feet_vel 是 view，会自动反映 rigid_body_states 的更新
        self.feet_pos = self.rigid_body_states[:, self.feet_indices, 0:3]
        self.feet_vel = self.rigid_body_states[:, self.feet_indices, 7:10]

        contact = self.contact_forces[:, self.feet_indices, 2] > 1.0
        self.contact_filt = torch.logical_or(contact, self.last_contacts)

        # Step 4: 通用回调
        self._post_physics_step_callback()

        # Step 5: 计算终止条件、奖励、观测
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)

        if self.cfg.domain_rand.push_robots:
            self._push_robots()

        self.compute_observations()

        # Step 6: 更新历史缓冲区
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]
        self.last_contacts = contact

        # Step 7: 更新状态颜色
        # Fast-path: skip the whole call entirely when neither colors nor failure
        # logging is requested. The inner function handles both responsibilities
        # (state registration for overlay badge + done-frame failure/timeout/
        # completed log). On the default training path, both flags are False and
        # this branch short-circuits with zero per-step overhead.
        # 快速路径：当颜色标记与失败日志均关闭时（训练路径的默认情况），
        # 直接跳过整次调用；否则进入合并后的 _update_state_colors，
        # 内部再次校验开关，且只在 done 帧有 env 时才做实际工作。
        if self.enable_state_colors or self.enable_failure_logging:
            self._update_state_colors()

    def update_command_curriculum(self, env_ids):
        """Implements a curriculum of increasing commands

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # If the tracking reward is above 80% of the maximum, increase the range of commands
        if (
            torch.mean(self.episode_sums["tracking_lin_vel"][env_ids]) / self.max_episode_length
            > 0.8 * self.reward_scales["tracking_lin_vel"]
        ):
            self.command_ranges["lin_vel_x"][0] = np.clip(
                self.command_ranges["lin_vel_x"][0] - 0.05, -self.cfg.commands.max_lin_vel_x_curriculum, 0.0
            )
            self.command_ranges["lin_vel_x"][1] = np.clip(
                self.command_ranges["lin_vel_x"][1] + 0.05, 0.0, self.cfg.commands.max_lin_vel_x_curriculum
            )
