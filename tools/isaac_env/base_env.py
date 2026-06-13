#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

import time
from isaacgym import gymutil, gymapi

# Explicitly set parameters at the beginning of the file to avoid issues where calling other library functions doesn't take effect
# 明确的在文件开始就设置下参数, 规避调用了其他库的函数从而不生效问题
import torch
import numpy as np

from tools.isaac_env.envs.go2.go2_educational_env import GO2EducationalEnv
from legged_gym.envs.go2.go2_terrain_walk_config import GO2TerrainWalkCfg

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
np.random.seed(0)

import multiprocessing as mp
from legged_gym.envs.base.legged_robot import LeggedRobot
from legged_gym.envs.go2.go2_config import GO2RoughCfg, GO2RoughCfgPPO
from legged_gym.utils.helpers import class_to_dict, get_args, parse_sim_params, set_seed
from tools.train_env_conf_validate import read_usr_conf, check_usr_conf, update_config, update_sim_config
import cv2
import os
import sys
import json
import shutil
import re
from tools.utils import (
    img2mp4,
    ensure_empty_directory,
    get_cumulative_proportions,
    get_terrain_index,
)
from arena_proto.arena2plat_pb2 import GameData, CampInfo, GameStatus
import datetime
from common_python.logging.kaiwu_logger import KaiwuLogger
from google.protobuf.timestamp_pb2 import Timestamp
from common_python.config.config_control import CONFIG
from arena_proto.legged_robot_sim2real_exp.custom_pb2 import EndInfo, ScoreDetail
from google.protobuf.json_format import MessageToJson
from common_python.utils.common_func import python_exec_shell


class LeggedRobotLocomotionControl:
    def __init__(self):
        self.frame_no = 0
        # Add camera handle
        # 添加相机句柄
        self.camera_handle = None

        # Set Headless rendering environment variables
        # 设置Headless渲染环境变量
        os.environ["DISPLAY"] = ":0"
        os.environ["PYOPENGL_PLATFORM"] = "egl"
        os.environ["__NV_PRIME_RENDER_OFFLOAD"] = "1"
        os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
        os.environ["EGL_PLATFORM"] = "surfaceless"

        # Record status of each terrain during evaluation
        # 评估时每个地形的情况
        self.record_env_ids = []
        # O(1) membership lookup companion for self.record_env_ids.
        # Evaluated every step for every done env; a list-based `in` check is O(n)
        # and becomes O(n^2) when num_envs is large (e.g. 1024), wasting seconds
        # per evaluation run. The set mirrors the list on every append.
        # 与 record_env_ids 同步维护的 set；step 每帧都要对 done env 做成员检查,
        # 用 list 的 `in` 是 O(n)，在 num_envs 较大时每步退化为 O(n^2)，累计能耗
        # 秒级时间。set 提供 O(1) 查询。
        self._record_env_ids_set: set = set()
        self.record_env_scores = {}
        self.eval_write_json_file = False

        # Mapping: env_id -> last frame_no (inclusive) to keep capturing after the env is done.
        # After the env terminates (done=True) we still record a few extra frames so the
        # final-failure pose stays visible in the video. mp4 is synthesized only once the
        # current frame exceeds the recorded end-frame.
        # env_id -> 录制截止帧号。env done 之后还要再录若干帧，让用户能在视频里看清
        # 失败定格姿态；只有当前帧超过截止帧后才生成 mp4。
        self.record_env_end_frames: dict = {}
        self.record_env_mp4_done: set = set()

        # env_id -> the frame_no at which this env first reached done (failure / timeout).
        # Used later when synthesizing mp4 to:
        #   1. locate the last captured png whose frame_no <= done_frame, which is the
        #      real "failure freeze-frame" (dog still in the fallen pose, not yet reset),
        #   2. delete post-done pngs (which show the newly-reset dog walking again),
        #   3. duplicate the freeze-frame N times at the tail so the video ends with a
        #      clearly visible "frozen failure pose" instead of a confusing running dog.
        # env_id -> 该 env 首次 done（失败/超时）发生时的 frame_no。
        # 用途：mp4 合成阶段据此
        #   1) 找到最后一张 frame_no <= done_frame 的截图（真正"失败瞬间"的定格图，
        #      狗还保持摔倒姿态、尚未被 reset）；
        #   2) 删掉 done 之后的截图（那些是 reset 后的新 episode、新狗在走路，会误导用户）；
        #   3) 把定格图在末尾复制 N 份，让视频结尾明显停留在"失败定格"画面，
        #      用户一眼就能看出这只狗失败了。
        self.record_env_done_frames: dict = {}

        # Frame interval for capturing images during evaluation.
        # Bumping from 5 -> 10 halves the number of PNG writes and camera renders
        # per episode. The mp4 output fps is derived from this interval so that
        # playback runs at 1× real-time (see realtime_fps computation around the
        # img2mp4 call site). Changing capture_interval here automatically
        # re-derives a matching fps, no code change needed in img2mp4 callers.
        # 评估时抓取图片的帧间隔。从 5 调到 10 可让 PNG 写入和相机渲染次数减半。
        # mp4 输出 fps 会根据此间隔反推（见 img2mp4 调用处的 realtime_fps），
        # 保证视频以 1× 真实速度回放；调整本值时 fps 自动跟随，无需改其它代码。
        self.capture_interval = 10

        # Extra simulation steps to keep recording after an env has failed/timed-out,
        # so the user can clearly see the final pose in the saved mp4.
        # Lowered from 100 -> 30 steps (~0.6s) to cut post-failure PNG writes while
        # still giving the user a clear freeze-frame view.
        # 失败/超时后继续录制的额外模拟步数，用于在视频中展示失败定格姿态。
        # 从 100 步降到 30 步（≈0.6 秒），减少失败后的 PNG 写盘，同时仍能看清定格画面。
        self.failure_end_delay_steps = 30

        # Whether to save mp4 video during evaluation
        # 评估时是否保存mp4视频
        self.is_need_save_mp4 = True

        # Whether it's evaluation mode
        # 是否是评估
        self.is_eval = False
        self.env = None

        self.logger = KaiwuLogger()
        self.current_pid = os.getpid()

        self.task = None

        self.logger.set_logger_format(
            f"{CONFIG.log_dir}/{CONFIG.svr_name}/base_env_process_pid{self.current_pid}_log_"
            f"{datetime.datetime.now().strftime('%Y-%m-%d-%H')}.log",
        )

    def get_legged_robot_object(self):
        return self.env.max_episode_length

    def _build_eval_terrain_assignments(self):
        terrain_section = self.usr_conf["terrain"]
        configured_num_envs = self.usr_conf["env"]["num_envs"]
        # 评估路径：num_rows = len(terrain_levels)，每个物理行对应一个绝对难度，无冗余。
        # 地形生成器按 terrain_levels[i] / TERRAIN_LEVEL_SCALE 计算第 i 行的难度系数。
        if "num_rows" in terrain_section:
            num_rows = terrain_section["num_rows"]
        else:
            levels = terrain_section.get("terrain_levels")
            if isinstance(levels, (list, tuple)) and len(levels) > 0:
                try:
                    num_rows = max(1, len([int(lv) for lv in levels]))
                except (TypeError, ValueError):
                    num_rows = 10
            else:
                num_rows = 10
        num_cols = terrain_section.get("num_cols", 6)
        max_init_level = terrain_section.get("max_init_terrain_level", 0)
        max_init_level = max(0, min(max_init_level, num_rows - 1))

        # 评估路径新语义：terrain_proportions 不再是必填字段，列分布由 terrain_types
        # （字符串列表）直接决定，并在 reset() 中注入 _terrain_type_indices 供主分支使用。
        # 若用户/base 里有残留的 terrain_proportions，则仅作为旧列索引 fallback 路径的兜底使用。
        terrain_proportions = terrain_section.get("terrain_proportions", [])

        # 优先使用用户在 toml 中显式配置的 terrain_types / terrain_levels 列表
        # 新语义：terrain_types 是"地形名字符串列表"（如 ["ripples","stairs_up","plane"]），
        # 在 reset() 中已被解析为 _terrain_type_indices（列索引序列，0~num_cols-1）。
        # terrain_levels 的语义是"地形难度行索引" (0 ~ num_rows-1)，
        # 两者笛卡尔积生成 (level, type) 组合，循环填充到 num_envs 个。
        # 这与 tools/isaac_env/envs/base/legged_robot.py 的 is_eval 分支保持一致，
        # 保证列索引能精确指向楼梯等具体地形，不再被动态算法跳过。
        user_terrain_types = terrain_section.get("_terrain_type_indices", None)
        if user_terrain_types is None:
            # 向后兼容：若未经过字符串解析注入，回退读取原始 terrain_types（可能是旧列索引列表）
            raw = terrain_section.get("terrain_types", None)
            if isinstance(raw, (list, tuple)) and raw and all(isinstance(x, int) for x in raw):
                user_terrain_types = list(raw)
        user_terrain_levels = terrain_section.get("terrain_levels", None)
        if user_terrain_types and user_terrain_levels:
            terrain_levels = []
            terrain_types = []
            # 评估路径：物理行号 = 用户列表的位置下标（0..len-1），与 Terrain.env_origins 的
            # 行维度一一对应；绝对难度值通过 terrain_section["terrain_levels"] 传递给地形生成器。
            # 例如 user_terrain_levels=[1,2,3,4,9] → 物理行号=[0,1,2,3,4]，
            # 第 4 行的地形难度 = 9/TERRAIN_LEVEL_SCALE = 1.0（真实难度 9）。
            clamped_levels = list(range(len(user_terrain_levels)))
            clamped_levels = [max(0, min(int(l), num_rows - 1)) for l in clamped_levels]
            clamped_types = [max(0, min(int(t), num_cols - 1)) for t in user_terrain_types]
            combined = []
            for level in clamped_levels:
                for t in clamped_types:
                    combined.append((level, t))
            if len(combined) == 0:
                combined = [(0, 0)]
            # 循环填充到 configured_num_envs 个
            while len(combined) < configured_num_envs:
                combined.extend(combined)
            combined = combined[:configured_num_envs]
            terrain_levels = [x[0] for x in combined]
            terrain_types = [x[1] for x in combined]
            unique_pairs = len(set(zip(terrain_levels, terrain_types)))
            self.usr_conf["env"]["num_envs"] = configured_num_envs
            self.logger.info(
                f"[eval_terrain] Using user-specified terrain_type={clamped_types}, "
                f"absolute_difficulty_levels={list(user_terrain_levels)}, "
                f"physical_row_indices={clamped_levels}, num_envs={configured_num_envs}, "
                f"unique_pairs={unique_pairs}"
            )
            return terrain_levels, terrain_types

        # ---- Legacy fallback 分支：主路径（_terrain_type_indices + terrain_levels）未触发时使用 ----
        # 评估新流程下用户提供合法 terrain_types + terrain_levels 即会走主路径并 return，
        # 走到这里通常意味着未配置 terrain_types 的旧式随机分配。此时若 terrain_proportions
        # 为空，则给一个安全的均分默认值，避免 get_cumulative_proportions 返回空列表
        # 导致后续 total_terrain_types == 0 除零崩溃。
        if not terrain_proportions:
            terrain_proportions = [0.2, 0.2, 0.2, 0.2, 0.2]
            self.logger.warning(
                "[eval_terrain] terrain_proportions missing for legacy fallback allocation; "
                "using uniform [0.2, 0.2, 0.2, 0.2, 0.2]"
            )

        cumulative_proportions = get_cumulative_proportions(terrain_proportions)
        terrain_levels = []
        terrain_types = []

        # 优化地形分配算法：确保地形类型和难度级别的组合真正多样化
        total_terrain_types = len(cumulative_proportions)  # 不包括平地，平地由terrain_proportions控制

        for env_id in range(configured_num_envs):
            # 智能难度级别分配：循环使用所有可用难度级别
            terrain_level = env_id % (max_init_level + 1)

            # 智能地形类型分配：确保地形类型分布均匀且随机
            # 使用更复杂且真正随机的算法确保地形-难度组合的多样性
            if configured_num_envs <= total_terrain_types:
                # 环境数量少于地形类型数量：确保每个环境分配到不同的地形类型
                terrain_type = env_id % total_terrain_types
            else:
                # 环境数量较多：使用更智能的分配策略
                # 结合环境ID、难度级别和质数乘法来生成真正随机的选择
                seed = (env_id * 47 + terrain_level * 31 + env_id // total_terrain_types * 23) % num_cols
                choice = seed / num_cols + 0.001
                terrain_type = get_terrain_index(cumulative_proportions, choice)

                # 确保前几个环境覆盖所有地形类型
                if env_id < total_terrain_types:
                    terrain_type = env_id % total_terrain_types

            # 严格避免重复的地形-难度组合
            current_pair = (terrain_level, terrain_type)
            existing_pairs = list(zip(terrain_levels, terrain_types))

            # 如果组合重复，使用更智能的重新分配策略
            attempts = 0
            max_attempts = 20  # 增加最大尝试次数

            while current_pair in existing_pairs and attempts < max_attempts:
                # 使用不同的随机策略来避免重复
                if attempts < 5:
                    # 方法1：基于地形类型循环移位
                    terrain_type = (terrain_type + attempts * 3 + 1) % total_terrain_types
                elif attempts < 10:
                    # 方法2：使用更复杂的质数乘法
                    seed = (env_id * 59 + terrain_level * 41 + attempts * 11) % num_cols
                    choice = seed / num_cols + 0.001
                    terrain_type = get_terrain_index(cumulative_proportions, choice)
                else:
                    # 方法3：强制选择最少使用的地形类型
                    # 统计当前已使用的地形类型频率
                    terrain_counts = [0] * total_terrain_types
                    for t in terrain_types:
                        terrain_counts[t] += 1
                    # 选择使用次数最少的地形类型
                    min_count = min(terrain_counts)
                    least_used_terrains = [i for i, count in enumerate(terrain_counts) if count == min_count]
                    if least_used_terrains:
                        terrain_type = least_used_terrains[(env_id + attempts) % len(least_used_terrains)]
                    else:
                        terrain_type = (terrain_type + 1) % total_terrain_types

                current_pair = (terrain_level, terrain_type)
                attempts += 1

            # 如果仍然重复，使用最后的手段：强制分配一个未使用的组合
            if current_pair in existing_pairs:
                # 找出所有可能的地形-难度组合
                all_possible_pairs = [(lvl, t) for lvl in range(max_init_level + 1) for t in range(total_terrain_types)]
                unused_pairs = [pair for pair in all_possible_pairs if pair not in existing_pairs]

                if unused_pairs:
                    # 从未使用的组合中选择一个
                    terrain_level, terrain_type = unused_pairs[env_id % len(unused_pairs)]
                else:
                    # 所有组合都已使用，使用简单的递增策略
                    terrain_type = (terrain_type + 1) % total_terrain_types

            # 将最终确定的地形-难度组合加入结果列表（循环每轮都必须 append）
            terrain_levels.append(terrain_level)
            terrain_types.append(terrain_type)

        unique_pairs = len(set(zip(terrain_levels, terrain_types)))

        self.usr_conf["env"]["num_envs"] = configured_num_envs

        return terrain_levels, terrain_types

    def _apply_eval_terrain_assignments(self, terrain_levels, terrain_types):
        if self.env is None or not hasattr(self.env, "terrain") or self.env.terrain is None:
            return
        if not hasattr(self.env.terrain, "env_origins"):
            return

        terrain_origins = torch.from_numpy(self.env.terrain.env_origins).to(self.env.device).to(torch.float)
        max_level_count = terrain_origins.shape[0]
        max_type_count = terrain_origins.shape[1]

        invalid_levels = sorted({level for level in terrain_levels if level < 0 or level >= max_level_count})
        invalid_types = sorted(
            {terrain_type for terrain_type in terrain_types if terrain_type < 0 or terrain_type >= max_type_count}
        )
        if invalid_levels or invalid_types:
            raise ValueError(
                "Eval terrain assignment is out of bounds: "
                f"levels={terrain_levels}, terrain_types={terrain_types}, "
                f"terrain_origins_shape={tuple(terrain_origins.shape)}, "
                f"invalid_levels={invalid_levels}, invalid_types={invalid_types}"
            )

        terrain_levels_tensor = torch.tensor(terrain_levels, device=self.env.device, dtype=torch.long)
        terrain_types_tensor = torch.tensor(terrain_types, device=self.env.device, dtype=torch.long)

        self.env.terrain_levels = terrain_levels_tensor
        self.env.terrain_types = terrain_types_tensor
        self.env.env_origins = terrain_origins[terrain_levels_tensor, terrain_types_tensor]

        # _terrain_difficulty_levels 语义是"绝对难度等级"(训练课程用)，评估路径下我们把
        # 物理行号再映射回用户配置的 terrain_levels[row]（绝对难度），保证下游监控/评分
        # 看到的是 toml 里真实配置的难度值（如 [1,2,3,4,9]），而非物理行号 [0..4]。
        abs_levels_cfg = list(self.usr_conf.get("terrain", {}).get("terrain_levels", []))
        if abs_levels_cfg:
            abs_lookup = torch.tensor([int(lv) for lv in abs_levels_cfg], device=self.env.device, dtype=torch.long)
            max_row = terrain_levels_tensor.clamp(max=abs_lookup.shape[0] - 1)
            absolute_difficulty_tensor = abs_lookup[max_row]
        else:
            absolute_difficulty_tensor = terrain_levels_tensor.clone()
        self.env._terrain_difficulty_levels = absolute_difficulty_tensor.clone()

        if hasattr(self.env, "_terrain_type_cache"):
            from tools.utils import terrain_name_map

            # 评估模式下 terrain_types 存放的是"地形块的列索引 (0 ~ num_cols-1)"，
            # 必须与 terrain.curriculum()/randomized_terrain() 中的
            # choice = col/num_cols + 0.001 保持一致，再根据 cumulative_proportions
            # 反查真实地形名，否则会出现"列 5 被标注为 plane 但实际是楼梯"这类错位。
            terrain_section = self.usr_conf.get("terrain", {})
            # 新语义优先：用户 terrain_types 字符串列表已在 reset() 中存为 _terrain_type_names，
            # 每列地形名可直接从该列表按列索引查到，无需反查累积比例，精度最高。
            name_list = terrain_section.get("_terrain_type_names", None)
            num_cols_eff = max(int(terrain_section.get("num_cols", 1)), 1)
            if isinstance(name_list, (list, tuple)) and len(name_list) == num_cols_eff:
                cache = []
                for terrain_type in terrain_types:
                    col = max(0, min(int(terrain_type), num_cols_eff - 1))
                    cache.append(str(name_list[col]))
                self.env._terrain_type_cache = cache
            else:
                # 向后兼容：回退到原来的累积比例反查路径
                num_cols = num_cols_eff
                terrain_proportions = terrain_section.get("terrain_proportions", [])
                if terrain_proportions:
                    cumulative_proportions = get_cumulative_proportions(terrain_proportions)
                    cache = []
                    for terrain_type in terrain_types:
                        col = max(0, min(int(terrain_type), num_cols - 1))
                        choice = col / num_cols + 0.001
                        name_idx = get_terrain_index(cumulative_proportions, choice)
                        cache.append(terrain_name_map.get(name_idx, "plane"))
                    self.env._terrain_type_cache = cache
                else:
                    self.env._terrain_type_cache = [
                        terrain_name_map.get(int(terrain_type), "plane") for terrain_type in terrain_types
                    ]

    def _normalize_env_flags(self, flags, flag_name, device):
        if flags is None:
            return torch.zeros(self.env_nums, device=device, dtype=torch.bool)

        if not torch.is_tensor(flags):
            flags = torch.as_tensor(flags, device=device)
        else:
            flags = flags.to(device=device)

        if flags.dtype != torch.bool:
            flags = flags.bool()

        if flags.ndim == 0:
            flags = flags.repeat(self.env_nums)
        elif flags.ndim > 1:
            flags = flags.reshape(flags.shape[0], -1)
            if flags.shape[1] > 0:
                flags = flags[:, 0]
            else:
                flags = torch.zeros(flags.shape[0], device=device, dtype=torch.bool)

        if flags.ndim != 1 or flags.shape[0] != self.env_nums:
            raise ValueError(f"{flag_name} shape {tuple(flags.shape)} does not match env count {self.env_nums}")

        return flags

    def _create_env(self, args):
        """Independent environment initialization
        独立环境初始化"""

        env_cfg = GO2TerrainWalkCfg()

        self.logger.info(f"LeggedRobot task is {self.task}")

        update_config(env_cfg, self.usr_conf)

        # 规范化特权观测开关：toml 不支持 None，约定用 0 表示关闭
        # 0 -> None，使 base_task 跳过 privileged_obs_buf 分配与拼接
        if getattr(env_cfg.env, "num_privileged_obs", None) == 0:
            env_cfg.env.num_privileged_obs = None

        env_cfg_dict = class_to_dict(env_cfg)
        for key, value in env_cfg_dict.items():
            self.logger.info(f"LeggedRobot env_cfg {key} is {value}")
        self.logger.info(f"LeggedRobot physics_engine is {args.physics_engine}")

        # Force enable Headless mode
        # 强制启用Headless模式
        args.headless = True

        # Update physics parameters
        # 更新物理参数
        update_sim_config(args, self.usr_conf.get("custom_parameters", {}))
        sim_params = {"sim": class_to_dict(env_cfg.sim)}
        sim_params = parse_sim_params(args, sim_params)
        sim_params.use_gpu_pipeline = True
        sim_params.physx.use_gpu = True

        # Seed propagation for fair evaluation (scheme A):
        # eval_workflow sets torch.manual_seed(seed) before env.reset(), but IsaacGym's
        # C++ physics engine uses its own independent RNG (sim_params.seed) and domain
        # randomization samples (np.random / torch_rand_float) are drawn at env __init__.
        # Without re-seeding here, the physics trajectory and DR params are frozen to the
        # default seed, so different eval seeds only perturb _reset_dofs/_reset_root_states
        # tiny noise — episodes that fall early (before noise amplifies) get identical
        # scores. Re-seed python RNGs right before env construction AND pass seed to
        # sim_params so the physics engine, DR sampling and reset noise all follow.
        # 评估公平性 seed 透传（方案A）：
        # eval_workflow 在调用 env.reset() 前设了 torch.manual_seed(seed)，但 IsaacGym
        # 的 C++ 物理引擎使用自己独立的 RNG（sim_params.seed），而 domain randomization
        # 采样（np.random / torch_rand_float）在 env __init__ 时一次性抽取。如果不在此
        # 处重新 seed，物理轨迹与 DR 参数将被固化为默认 seed，不同评估 seed 只能扰动
        # _reset_dofs/_reset_root_states 的微小噪声——开局就摔倒的局（噪声还没累积）
        # 得分完全一致。在 env 构造前重设 python RNG，并把 seed 传给 sim_params，
        # 让物理引擎、DR 采样和 reset 噪声三路都跟随 seed。
        eval_seed = 0
        try:
            eval_seed = int(self.usr_conf.get("env", {}).get("seed", 0) or 0)
        except (TypeError, ValueError):
            eval_seed = 0
        if self.is_eval and eval_seed > 0:
            try:
                # set_seed covers Python-side RNGs: random / np / torch / torch.cuda
                # (single + all) / PYTHONHASHSEED. It does NOT cover the IsaacGym
                # C++ physics engine RNG — that one lives in sim_params.seed and
                # must be set separately (see below).
                # set_seed 覆盖的是 Python 层 RNG：random / np / torch /
                # torch.cuda(单卡+多卡) / PYTHONHASHSEED。它不覆盖 IsaacGym 的 C++
                # 物理引擎 RNG——那个 RNG 只认 sim_params.seed，必须单独设置（见下）。
                set_seed(eval_seed)
                # Propagate seed to IsaacGym C++ PhysX engine. This is a DIFFERENT
                # RNG from the Python ones above — set_seed cannot reach it, so
                # this line is mandatory (not a duplicate). Without it, physics
                # trajectory and PhysX contact resolution remain frozen across
                # eval rounds, causing "fell-early" episodes to produce identical
                # scores regardless of eval_seed.
                # Some isaacgym versions may not expose .seed attribute.
                # 把 seed 透传给 IsaacGym C++ PhysX 物理引擎。这是一个与上面 Python
                # 层完全独立的 RNG——set_seed 触及不到它，所以这一行必须保留（不是
                # 重复调用）。没有它，多轮评估间物理轨迹和 PhysX 碰撞求解都会被冻结，
                # 导致"开局就摔倒"的局无论 eval_seed 怎么变都得到相同分数。
                # 部分 isaacgym 版本可能没有 .seed 属性，忽略异常即可。
                try:
                    sim_params.seed = eval_seed
                except AttributeError:
                    pass
                self.logger.info(
                    f"[seed] fair-eval seed propagated: eval_seed={eval_seed}, "
                    f"sim_params.seed={getattr(sim_params, 'seed', 'N/A')}"
                )
            except Exception as _e:
                self.logger.warning(f"[seed] failed to propagate eval_seed={eval_seed}: {_e}")

        if self.env is None:
            self.env = GO2EducationalEnv(
                cfg=env_cfg,
                sim_params=sim_params,
                physics_engine=args.physics_engine,
                sim_device=args.sim_device,
                headless=args.headless,
                logger=self.logger,
            )

        if self.is_eval:
            # If mp4 recording is needed
            # 如果需要保存mp4录像
            if self.is_need_save_mp4:
                try:
                    # Initialize camera, note that the parameters below are adjusted and need to be modified according to actual situation
                    # 初始化相机, 注意下面的参数是调整后的, 需要按照实际情况调整
                    camera_props = gymapi.CameraProperties()
                    camera_props.width = 1920
                    camera_props.height = 1080
                    camera_props.horizontal_fov = 75.0
                    camera_props.enable_tensors = True
                    camera_props.use_collision_geometry = False

                    # Environment IDs that need cameras installed, each terrain corresponds to one robot
                    # 需要安装摄像头的环境ID, 每个地形的相机对应一个狗
                    self.camera_handles = []
                    self.env_handles = []
                    for i in range(self.usr_conf["env"]["num_envs"]):
                        env_handle = self.env.envs[i]
                        camera_handle = self.env.gym.create_camera_sensor(env_handle, camera_props)
                        self.camera_handles.append(camera_handle)
                        self.env_handles.append(env_handle)

                    for camera_handle in self.camera_handles:
                        if camera_handle == -1:
                            raise RuntimeError(
                                "Camera creation failed, please check environment handle and permissions"
                            )

                    # Set camera position
                    # 设置相机位置
                    for env_id in range(self.usr_conf["env"]["num_envs"]):
                        cam_target = self.env.root_states[env_id, :3].detach().cpu().numpy() + 0.2
                        camera_position = cam_target + [0, -1, 0]
                        camera_position = gymapi.Vec3(camera_position[0], camera_position[1], camera_position[2])
                        cam_target = gymapi.Vec3(cam_target[0], cam_target[1], cam_target[2])
                        self.env.gym.set_camera_location(
                            self.camera_handles[env_id], self.env.envs[env_id], camera_position, cam_target
                        )
                except Exception as e:
                    self.logger.warning(f"Failed to initialize mp4 cameras, disable mp4 capture for this run: {e}")
                    self.camera_handles = None
                    self.env_handles = None
                    self.is_need_save_mp4 = False

        self.sim_device = args.sim_device
        self.frame_no = 1
        self.env_nums = self.usr_conf["env"]["num_envs"]
        self.num_actions = self.usr_conf["env"]["num_actions"]

    def reset(self, usr_conf):
        self.game_id = usr_conf["game_id"]
        self.is_eval = usr_conf["is_eval"]

        # Need to return error code and error string
        # 需要返回错误码和错误字符串
        try:
            self.usr_conf = usr_conf
            self.record_env_ids = []
            # Keep the O(1)-lookup set in sync with the list on every reset.
            # 每次 reset 都同步重置配套的 set，保证两者视图一致。
            self._record_env_ids_set = set()
            self.record_env_scores = {}
            self.eval_write_json_file = False

            # Evaluation path: num_rows == len(terrain_levels), each physical row corresponds
            # to one absolute difficulty entry (no filler rows). Terrain generator reads
            # terrain_section["terrain_levels"] to compute difficulty = level / TERRAIN_LEVEL_SCALE.
            # 评估路径：num_rows = len(terrain_levels)，物理行数与用户配置难度数一一对应，
            # 不再多生成冗余行；地形生成器通过 terrain_section["terrain_levels"]（绝对难度列表）
            # 直接计算 difficulty = level / TERRAIN_LEVEL_SCALE，保证 [1,2,3,4,9] 配置下每行难度正确。
            if self.is_eval:
                terrain_section = self.usr_conf.setdefault("terrain", {})
                levels = terrain_section.get("terrain_levels")
                if isinstance(levels, (list, tuple)) and len(levels) > 0:
                    try:
                        derived_num_rows = len([int(lv) for lv in levels])
                        terrain_section["num_rows"] = max(1, derived_num_rows)
                        self.logger.info(
                            f"[eval_terrain] Derived num_rows={terrain_section['num_rows']} "
                            f"from len(terrain_levels)={derived_num_rows}, levels={list(levels)}"
                        )
                    except (TypeError, ValueError):
                        terrain_section["num_rows"] = 10
                        self.logger.warning("[eval_terrain] Invalid terrain_levels, fallback num_rows=10")
                else:
                    terrain_section["num_rows"] = 10
                    self.logger.warning("[eval_terrain] terrain_levels missing, fallback num_rows=10")

                # Evaluation path: parse string-typed terrain_types and auto-derive num_cols.
                # 评估路径：解析字符串形式的 terrain_types（如 ["ripples","stairs_up","plane"]），
                # 反查 terrain_name_map 得到类型索引，推导 num_cols = len(terrain_types)。
                #
                # ⚠️ 关键约束：terrain.py 的 make_terrain 用 choice=j/num_cols+0.001 分桶，
                #    地形顺序永远是 ripples→slope→stairs_down→stairs_up→obstacles→plane（按
                #    cumulative_proportions 累积段决定）。因此无论用户原始顺序如何，评估实际
                #    生成的列顺序必然按此索引升序排列。为保证监控 cache 标签与物理地形严格一致，
                #    这里把用户列表按地形索引升序稳定排序（支持重复元素）作为真正的列顺序。
                raw_types = terrain_section.get("terrain_types")
                if (
                    isinstance(raw_types, (list, tuple))
                    and len(raw_types) > 0
                    and all(isinstance(t, str) for t in raw_types)
                ):
                    from tools.utils import terrain_name_map

                    name_to_idx = {v: k for k, v in terrain_name_map.items()}
                    valid_names = set(name_to_idx.keys())
                    invalid = [t for t in raw_types if t not in valid_names]
                    if invalid:
                        self.logger.error(
                            f"[eval_terrain] Invalid terrain_types entries {invalid}; "
                            f"valid values are {sorted(valid_names)}"
                        )
                        return None

                    # 按 terrain_name_map 索引稳定升序排列，得到真正的列顺序
                    sorted_names = sorted(list(raw_types), key=lambda n: name_to_idx[n])
                    sorted_indices = [name_to_idx[n] for n in sorted_names]
                    if list(raw_types) != sorted_names:
                        self.logger.warning(
                            f"[eval_terrain] terrain_types reordered by terrain index "
                            f"(ripples<slope<stairs_down<stairs_up<obstacles<plane): "
                            f"user={list(raw_types)} -> effective={sorted_names}. "
                            f"This is required so that the physical columns match monitor labels."
                        )

                    derived_num_cols = len(sorted_names)
                    terrain_section["num_cols"] = derived_num_cols
                    # 按排序后的列顺序存储，保证下游 cache 与 terrain.py 的物理地形一一对应
                    terrain_section["_terrain_type_names"] = sorted_names
                    terrain_section["_terrain_type_indices"] = sorted_indices

                    # 改写评估用 terrain_proportions：按每类地形的列数归一化到前 5 维
                    # （ripples/slope/stairs_down/stairs_up/obstacles），plane 走 else 分支。
                    # 由于已按索引升序排列，choice = j/num_cols + 0.001 会严格命中每列对应
                    # cumulative_proportions 段，即列 j 的物理地形恰为 sorted_names[j]。
                    per_type_counts = [0] * 5  # 0..4: 五种非 plane 地形
                    plane_count = 0
                    for idx in sorted_indices:
                        if 0 <= idx <= 4:
                            per_type_counts[idx] += 1
                        else:
                            plane_count += 1
                    proportions_override = [cnt / derived_num_cols for cnt in per_type_counts]
                    terrain_section["terrain_proportions"] = proportions_override
                    self.logger.info(
                        f"[eval_terrain] effective terrain_types={sorted_names}, "
                        f"num_cols={derived_num_cols}, plane_count={plane_count}, "
                        f"rewritten terrain_proportions={proportions_override}"
                    )
                elif "num_cols" not in terrain_section:
                    # terrain_types 不是字符串列表（可能是旧列索引格式或缺失），保留原 num_cols 语义
                    terrain_section["num_cols"] = 1
                    terrain_section.setdefault("terrain_proportions", [0.0, 0.0, 0.0, 0.0, 0.0])
                    self.logger.warning(
                        "[eval_terrain] terrain_types missing or not a string list, fallback num_cols=1"
                    )

            # Check if the passed configuration is correct and return early if it's wrong
            # 针对传入的配置项判断, 如果是错误的及早返回
            valid, message = check_usr_conf(self.usr_conf, self.is_eval, self.logger)
            if not valid:
                self.logger.error(f"check_usr_conf return False, error message is {message}, please check")
                return None

            """
            Force set certain fields in evaluation mode
            Simplified version: only supports trimesh terrain, environment count is directly specified by configuration
            评估模式下强制设置部分字段
            简化版本：仅支持 trimesh 地形，环境数量由配置直接指定
            """

            # Select configuration class based on the task field in usr_conf
            # 根据usr_conf中的task字段选择配置类
            self.task = self.usr_conf.get("env", {}).get(
                "task", "terrain_walk"
            )  # Default to terrain_walk task / 默认为terrain_walk任务
            if self.is_eval:
                terrain_levels, terrain_types = self._build_eval_terrain_assignments()

                # Only disable mp4 recording if the calculated environment count exceeds 10
                # 仅当计算出的环境数量超过10时才禁用mp4录制
                if self.usr_conf["env"]["num_envs"] > 10:
                    self.usr_conf["env"]["save_mp4"] = False
                    self.logger.info(
                        f"Calculated environment count {self.usr_conf['env']['num_envs']} > 10, so set save_mp4 to False"
                    )

                self.is_need_save_mp4 = self.usr_conf["env"].get("save_mp4", False)
                # terrain_levels 返回的是"物理行号"（0..num_rows-1），下游记录需要用"绝对难度"
                # 以便监控/评分报告展示的就是用户在 toml 里配置的 terrain_levels 值。
                abs_levels = list(self.usr_conf["terrain"].get("terrain_levels", []))
                self.record_env_id_to_terrain_type_levels = {}
                for env_id, (phys_row, terrain_type) in enumerate(zip(terrain_levels, terrain_types)):
                    if 0 <= phys_row < len(abs_levels):
                        abs_level = int(abs_levels[phys_row])
                    else:
                        abs_level = int(phys_row)
                    self.record_env_id_to_terrain_type_levels[env_id] = {
                        "terrain_level": abs_level,
                        "terrain_type": terrain_type,
                    }

            # Pass specific running algorithm parameters
            # 传递具体的运行的算法参数
            self.usr_conf["env"]["algo"] = CONFIG.algo
            # Set evaluation flag for terrain generation
            # 设置下评估的标志位, 便于生成地形
            self.usr_conf["terrain"]["is_eval"] = self.is_eval

            # Force enable scoring in evaluation mode (avoid score being 0/abnormal due to data collection after episode reset)
            # Note: env may be reused (self.env != None), so do "runtime reinforcement" here as well
            # 评估模式下强制开启评分（避免 episode reset 后取数导致得分为0/异常）
            # 注意：env 可能被复用（self.env != None），因此这里同时做"运行时补强"
            if self.is_eval:
                self.usr_conf.setdefault("env", {})
                self.usr_conf["env"]["enable_scoring"] = True

            if self.is_eval:
                # Prepare battle directory before environment/camera initialization.
                # 在环境/相机初始化前准备 battle_dir，避免_create_env中访问未定义属性。
                self.battle_dir = f"/workspace/battle/{self.game_id}"
                os.makedirs(self.battle_dir, exist_ok=True)

            # Process-isolated initialization
            # 进程隔离的初始化
            args = get_args()
            if args.headless:
                os.environ["DISPLAY"] = ":0"
                os.environ["PYOPENGL_PLATFORM"] = "egl"
                os.environ["__NV_PRIME_RENDER_OFFLOAD"] = "1"
                os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"
                os.environ["EGL_PLATFORM"] = "surfaceless"
            else:
                os.environ.pop("PYOPENGL_PLATFORM", None)
                os.environ.pop("EGL_PLATFORM", None)
            self._create_env(args)

            if self.is_eval:
                self._apply_eval_terrain_assignments(terrain_levels, terrain_types)

            # If environment is reused and scoring was not enabled before, complete scoring initialization for evaluation scenario here
            # 如果环境被复用且之前未启用评分，这里在评估场景下补齐评分初始化
            if self.is_eval and self.env is not None:
                try:
                    if not getattr(self.env, "enable_scoring", False):
                        self.env.enable_scoring = True
                    if not hasattr(self.env, "last_episode_scores"):
                        self.env.last_episode_scores = {}
                    if not hasattr(self.env, "scorer") or self.env.scorer is None:
                        self.env._initialize_scorer(self.env.cfg)
                    if not hasattr(self.env, "episode_scores"):
                        self.env._initialize_scoring_buffers()
                except Exception as e:
                    self.logger.error(f"Failed to ensure scoring enabled for eval: {e}")
                    raise

            if self.is_eval:
                # Ensure the directory /workspace/battle/game_id exists
                # 确保/workspace/battle/game_id所在的目录是存在的
                self.battle_dir = f"/workspace/battle/{self.game_id}"
                if not os.path.exists(self.battle_dir):
                    os.makedirs(self.battle_dir)

                # Clear evaluation directory to avoid pollution
                # 清空评估目录, 避免污染
                ensure_empty_directory(self.battle_dir)

                if self.is_need_save_mp4:

                    # Image directories for each terrain, need to be cleared each time
                    # 各个地形的图片目录, 每次需要清空
                    dirs = [
                        f"{self.battle_dir}/image",
                        f"{self.battle_dir}/mp4",
                    ]
                    for env_id in range(self.usr_conf["env"]["num_envs"]):
                        dirs.append(f"{self.battle_dir}/image/{env_id}")

                    for dir in dirs:
                        if not os.path.exists(dir):
                            os.makedirs(dir)
                        ensure_empty_directory(dir)

            # Get current UTC time
            # 获取当前的UTC时间
            now = datetime.datetime.utcnow()
            self.start_timestamp = Timestamp()
            self.start_timestamp.FromDatetime(now)

            obs, priv_obs = self.env.reset()
            self.frame_no += 1
            return (obs, priv_obs)
        except Exception as e:
            self.logger.exception(f"reset error")
            return None

    def step(self, actions):

        # Need to return error code and error string
        # 需要返回错误码和错误字符串
        try:
            self.frame_no += 1
            if self.is_eval:
                if self.is_need_save_mp4:
                    # Capture images every few frames to reduce performance overhead during evaluation
                    # 按照多少帧抓取图片, 减少评估时的性能损耗
                    if self.frame_no % self.capture_interval == 0 or self.frame_no <= 3:

                        # Batch GPU->CPU copy once for all env positions, instead of
                        # doing .detach().cpu().numpy() per env_id (which forces a CUDA
                        # stream sync every call). 10 envs -> 10 syncs collapses to 1.
                        # 一次性把所有 env 的 root 位置从 GPU 拷到 CPU，避免 for 循环内
                        # 每个 env_id 都做 .cpu().numpy() 触发 CUDA 同步。
                        num_envs_cur = self.usr_conf["env"]["num_envs"]
                        lootat_all_np = self.env.root_states[:num_envs_cur, :3].detach().cpu().numpy()
                        offset_np = np.array([0.0, -1.0, 0.0], dtype=lootat_all_np.dtype)
                        camera_positions_np = lootat_all_np + offset_np

                        # Need to adjust camera position based on robot position.
                        # Skip envs that have already passed their post-failure recording
                        # window -- they will also be skipped by the capture loop below,
                        # so moving their cameras every frame is pure waste.
                        # 根据机器人的位置调整相机位置。已经过了录制截止帧的 env 下面
                        # 的采图循环会跳过它们，这里同样跳过，避免每帧无谓地移动相机。
                        for env_id in range(num_envs_cur):
                            end_frame = self.record_env_end_frames.get(env_id)
                            if end_frame is not None and self.frame_no > end_frame:
                                continue
                            self.env.set_camera_location(
                                self.camera_handles[env_id],
                                self.env_handles[env_id],
                                camera_positions_np[env_id],
                                lootat_all_np[env_id],
                            )

                        # simulate + fetch_results MUST be called here before
                        # rendering. self.env.step(actions) below advances physics AFTER
                        # this capture block, so without a simulate call here the render
                        # pipeline would only see stale/uninitialized actor root states
                        # (especially on the first few frames right after reset), causing
                        # the robot to be invisible in the captured frames while the static
                        # terrain mesh is still drawn. step_graphics alone does NOT push
                        # the actor root tensor to the render buffers.
                        # 此处必须先执行 simulate + fetch_results 再渲染。下面的
                        # self.env.step(actions) 是在抓图之后才推进物理，若这里不推进，
                        # 渲染管线只能拿到陈旧/未初始化的 actor root 状态（reset 后的前
                        # 几帧尤其明显），会出现「地形可见、机器人不见」的 bug。单独的
                        # step_graphics 并不会把 actor root tensor 同步到渲染缓冲。
                        self.env.gym.simulate(self.env.sim)
                        self.env.gym.fetch_results(self.env.sim, True)
                        self.env.gym.step_graphics(self.env.sim)

                        self.env.gym.render_all_camera_sensors(self.env.sim)
                        self.env.gym.start_access_image_tensors(self.env.sim)

                        # Get camera data and save
                        # 获取相机数据并保存
                        try:
                            # Reuse num_envs_cur captured above so both loops stay in
                            # sync and we avoid re-reading self.usr_conf each frame.
                            # 复用上面的 num_envs_cur：两个循环语义一致，并且省掉每帧
                            # 对 self.usr_conf 字典的重复查找。
                            for env_id in range(num_envs_cur):
                                # Keep capturing as long as the env hasn't reached its end-frame:
                                # - For envs still running: record_env_end_frames has no entry, keep recording.
                                # - For envs already done but still within the post-failure delay window:
                                #   current frame_no <= recorded end-frame, keep recording.
                                # - For envs that have finished the delay window: stop recording.
                                # 只要未到录制截止帧就继续截图：
                                #  · 未 done 的 env：字典里没有记录，继续录；
                                #  · 已 done 但延迟窗口内：frame_no <= 截止帧，继续录；
                                #  · 已超过延迟窗口：跳过。
                                end_frame = self.record_env_end_frames.get(env_id)
                                if end_frame is not None and self.frame_no > end_frame:
                                    continue
                                rgb_image = self.env.gym.get_camera_image(
                                    self.env.sim,
                                    self.env_handles[env_id],
                                    self.camera_handles[env_id],
                                    gymapi.IMAGE_COLOR,
                                )
                                # Add data validation
                                # 添加数据校验
                                if rgb_image.size == 0:
                                    raise ValueError("Empty image data")

                                # Convert color format and save
                                # 转换颜色格式并保存
                                cv_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGRA2BGR)
                                # Overlay the env state badge (failed/timeout/completed) onto the frame.
                                # This bypasses Isaac Gym's per-body color being hidden by the Go2 URDF
                                # texture, so the state is ALWAYS visible in the final MP4.
                                # 在帧上叠加状态徽标。Isaac Gym 的 per-body color 会被 Go2 URDF 自带
                                # 贴图覆盖，导致画面看不出颜色；这里直接在像素帧上叠加色块+文字，
                                # 保证最终 MP4 能 100% 看到 failed/timeout/completed 状态。
                                self._overlay_state_badge(cv_image, env_id)
                                # Use PNG (lossless) to preserve full image fidelity for the
                                # recorded preview videos. We keep compression level = 1 to
                                # minimize CPU encode time (level 1 is ~2-3x faster than the
                                # default level 3, at the cost of slightly larger files) while
                                # avoiding the visible JPEG artifacts on high-frequency edges
                                # (robot joints, terrain texture, overlay text).
                                # 评估录制使用 PNG（无损）保留完整画质：JPEG 即便 quality=90
                                # 也会在机器人关节/地形纹理/字幕叠加等高频边缘出现可见压缩
                                # 伪影。压缩等级保留为 1 以维持编码速度（约为默认 level 3 的
                                # 2-3 倍快），仅以略大文件体积为代价。
                                cv2.imwrite(
                                    self.battle_dir + f"/image/{env_id}/frame_{self.frame_no:04d}.png",
                                    cv_image,
                                    [cv2.IMWRITE_PNG_COMPRESSION, 1],
                                )
                        finally:
                            self.env.gym.end_access_image_tensors(self.env.sim)

            obs, privileged_obs, rewards, terminated, infos = self.env.step(actions)

            # flag_device = terminated.device if torch.is_tensor(terminated) else self.sim_device
            # terminated = self._normalize_env_flags(terminated, "terminated", flag_device)
            # truncated = self._normalize_env_flags(infos.get("time_outs"), "time_outs", flag_device)
            # done = torch.logical_or(terminated, truncated)
            truncated = infos.get("time_outs", torch.zeros(self.env_nums, self.num_actions, device=self.sim_device))
            # Ensure truncated has the same shape as terminated (num_envs,)
            # 确保truncated与terminated形状一致(num_envs,)
            if truncated.ndim > 1:
                truncated = truncated.any(dim=1)  # Reduce to (num_envs,) shape
            done = terminated | truncated

            # Process each terrain separately in evaluation mode
            # 评估情况下针对每个地形处理
            if self.is_eval:
                # -------- Stage 1: freshly-done envs --------
                # For env that just reached done this step, mark its recording end-frame
                # (= current frame_no + failure_end_delay_steps) so we keep capturing
                # post-failure frames to give the user time to see the final pose.
                # 刚 done 的 env：打上"录制截止帧"，仍然继续录制若干帧展示失败定格。
                # Perf: use `.tolist()` to trigger ONE GPU->CPU sync for the full
                # batch instead of calling `.item()` twice per element (which each
                # fires a CUDA sync). Also use a set for O(1) membership lookup —
                # a list-based `in` check is O(n) and grows to O(n^2) per step when
                # num_envs is large (e.g. 1024).
                # 性能优化：用 .tolist() 一次性同步全部 done 索引，避免原来每个元素
                # 两次 .item() 触发的 CUDA 同步；用 set 做 O(1) 成员检查，替换
                # list 的 O(n) 查询（num_envs=1024 时原来的 O(n^2) 开销非常可观）。
                done_ids = done.nonzero(as_tuple=False).flatten().tolist()
                reset_env_ids = [i for i in done_ids if i not in self._record_env_ids_set]

                if len(reset_env_ids) > 0:
                    self.record_env_ids += reset_env_ids
                    self._record_env_ids_set.update(reset_env_ids)
                    for reset_env_id in reset_env_ids:
                        # Record post-failure end-frame for this env
                        # 为该 env 登记录制截止帧（保留失败定格画面）
                        self.record_env_end_frames[reset_env_id] = self.frame_no + self.failure_end_delay_steps
                        # Also record the frame_no at which this env just went done.
                        # This is the boundary used later to split "pre-failure" pngs
                        # (real failure pose) vs "post-failure" pngs (already reset to
                        # a new episode, visually misleading).
                        # 同时记录 done 发生时的 frame_no；后续合成 mp4 时据此区分
                        # "失败前/失败后"的截图（失败后的图其实是 reset 后新 episode 的狗）。
                        self.record_env_done_frames[reset_env_id] = self.frame_no
                        if self.logger:
                            self.logger.info(
                                f"env {reset_env_id} done at frame {self.frame_no}, "
                                f"will keep recording until frame "
                                f"{self.record_env_end_frames[reset_env_id]} "
                                f"(extra {self.failure_end_delay_steps} steps for post-failure view)"
                            )

                        # Collect scorer scoring data
                        # 采集 scorer 评分数据（此时 episode_length_buf 等还未重置，数据准确，立即采集）
                        try:
                            scorer_data = self._collect_scorer_data(reset_env_id)
                            self.record_env_scores[reset_env_id] = scorer_data
                        except Exception as e:
                            self.logger.error(f"Failed to collect scorer data for env {reset_env_id}: {e}")
                            raise  # Re-raise exception to interrupt evaluation flow / 重新抛出异常，中断评估流程

                        if self.logger:
                            self.logger.info(f"eval result info is {self.record_env_scores}")
                        else:
                            print(f"eval result info is {self.record_env_scores}")

                # -------- Stage 2: envs whose post-failure window has ended --------
                # For each env that already passed its recording end-frame and hasn't
                # produced mp4 yet, synthesize mp4 now (delayed so failure pose is captured).
                # mp4 filename includes game_id / task_type / terrain name / level / env_id
                # so the user can tell which robot/terrain/difficulty the video belongs to.
                # 延迟窗口已到期的 env：此时再合成 mp4，保证视频末尾能看到失败定格。
                # mp4 文件名包含 game_id / task_type / 地形名 / 难度 / env_id，
                # 便于用户一眼看出视频对应哪只狗、哪种地形、哪个难度。
                if self.is_need_save_mp4:
                    for reset_env_id in list(self.record_env_end_frames.keys()):
                        if reset_env_id in self.record_env_mp4_done:
                            continue
                        if self.frame_no < self.record_env_end_frames[reset_env_id]:
                            continue

                        # Build mp4 filename with task_type / terrain_name / level.
                        # terrain_name: use _terrain_type_cache[env_id] (string, already correctly
                        #   resolved from column-index to real terrain name in _apply_eval_terrain_assignments).
                        #   DO NOT use terrain_name_map.get(terrain_type_int) directly, because
                        #   terrain_type in record_env_id_to_terrain_type_levels is a column index
                        #   (0~num_cols-1), NOT a terrain_name_map key.
                        # level: from record_env_id_to_terrain_type_levels (synced with
                        #   _terrain_difficulty_levels in _apply_eval_terrain_assignments, stable).
                        # 组装 mp4 文件名（包含 task_type / terrain_name / level）。
                        # terrain_name：直接用 _terrain_type_cache[env_id]（字符串），
                        #   该缓存在 _apply_eval_terrain_assignments 中已将列索引正确转换为真实地形名。
                        #   不能直接用 terrain_name_map.get(terrain_type_int)，因为
                        #   record_env_id_to_terrain_type_levels 里的 terrain_type 是列索引
                        #   (0~num_cols-1)，与 terrain_name_map 的 key 含义不同。
                        # level：从 record_env_id_to_terrain_type_levels 取（已与
                        #   _terrain_difficulty_levels 同步，数值稳定）。
                        task_type = self.task
                        terrain_info = self.record_env_id_to_terrain_type_levels.get(reset_env_id, {})
                        level = int(terrain_info.get("terrain_level", 0))
                        if hasattr(self.env, "_terrain_type_cache") and self.env._terrain_type_cache:
                            terrain_name = self.env._terrain_type_cache[reset_env_id]
                        else:
                            from tools.utils import terrain_name_map

                            terrain_type = int(terrain_info.get("terrain_type", 0))
                            terrain_name = terrain_name_map.get(terrain_type, f"terrain{terrain_type}")

                        mp4_file = (
                            f"{self.battle_dir}/mp4/{self.game_id}_task_{task_type}"
                            f"_{terrain_name}_level{level}_env{reset_env_id}.mp4"
                        )

                        # Before synthesizing mp4: pad the tail of the image folder with
                        # duplicated "failure freeze-frame" pngs so the video clearly ends
                        # with the fallen pose instead of a confusing new-episode dog.
                        # 合成 mp4 前：把"失败瞬间那张图"在图片目录末尾多复制几份，
                        # 让视频明确地以"摔倒定格"画面结束，而不是被 reset 后继续跑动的
                        # 新 episode 画面（后者会让用户误以为狗没失败）。
                        self._pad_video_tail_with_failure_frame(reset_env_id)

                        # 视频回放速度严格对齐仿真物理时间（1× real-time）：
                        #   policy_dt = sim.dt * decimation = 0.005 * 4 = 0.02 s/step
                        #   每帧物理间隔 = capture_interval * policy_dt = 10 * 0.02 = 0.2 s
                        #   ⇒ 真实速度 fps = 1 / 0.2 = 5
                        # 历史值 fps=30 会让画面快进 6×，看起来像狗在狂奔；改为 5fps 后
                        # 视频里的步频与机器人实际步频完全一致。视频体积主要由"总帧数 ×
                        # 单帧大小"决定，与 fps 无关，所以降低 fps 不会显著增大文件。
                        # Playback speed strictly matches sim wall-clock (1× real-time):
                        #   policy_dt = sim.dt * decimation = 0.005 * 4 = 0.02 s
                        #   per-frame interval = capture_interval * policy_dt = 0.2 s
                        #   ⇒ real-time fps = 1 / 0.2 = 5
                        # The historical fps=30 caused 6× fast-forward playback. File size is
                        # dominated by total_frames * frame_bytes and is roughly independent
                        # of fps, so lowering fps does not materially inflate the mp4.
                        sim_dt = 0.005
                        decimation = 4
                        capture_interval = max(1, int(self.capture_interval))
                        realtime_fps = max(1, int(round(1.0 / (capture_interval * sim_dt * decimation))))

                        if img2mp4(f"{self.battle_dir}/image/{reset_env_id}", mp4_file, fps=realtime_fps):
                            if self.logger:
                                self.logger.info(f"mp4 file {mp4_file} create success")
                            else:
                                print(f"mp4 file {mp4_file} create success")
                        else:
                            self.logger.error(f"Failed to create mp4 file for env {reset_env_id}")
                        self.record_env_mp4_done.add(reset_env_id)

                # When all envs are finished AND all mp4 synthesized, write json/done exactly once
                # and notify outer workflow to exit. mp4_all_done guarantees we don't exit while
                # the post-failure recording window is still open.
                # 所有 env 结束且所有 mp4 合成完成后写一次 json/done，并通知外层 workflow 收尾退出。
                # mp4_all_done 保证失败延迟窗口未结束时不会提前退出。
                mp4_all_done = (not self.is_need_save_mp4) or len(self.record_env_mp4_done) == self.usr_conf["env"][
                    "num_envs"
                ]
                if len(self.record_env_ids) == self.usr_conf["env"]["num_envs"] and mp4_all_done:
                    if not self.eval_write_json_file:
                        self.make_json_and_done_file()
                        self.eval_write_json_file = True
                    infos["all_done"] = True

            return (self.frame_no, obs, rewards, terminated, truncated, (infos, privileged_obs))

        except Exception as e:
            self.logger.exception(f"step error")
            return None

    def _overlay_state_badge(self, cv_image, env_id: int) -> None:
        """Draw a status badge (colored rectangle + text) directly onto the BGR frame.

        Why this exists
        ---------------
        Isaac Gym's `set_rigid_body_color` is silently overridden by the Go2 URDF's
        built-in dae / material textures, so even though the env sets colors on every
        rigid body, the rendered camera image still shows the original silver-grey robot.
        To guarantee the state is visible in the final MP4, we bypass the renderer
        entirely and stamp a badge onto the saved pixel buffer.

        The badge is drawn in the top-left corner (small enough not to hide the robot):
          - failed    -> RED    label "FAILED"
          - timeout   -> YELLOW label "TIMEOUT"
          - completed -> GREEN  label "COMPLETED"
          - normal    -> no overlay (keep the frame untouched)

        Args:
            cv_image: numpy BGR image (will be modified in-place).
            env_id:   the env this frame belongs to.
        """
        # 状态获取，任何异常都直接静默返回，不能影响主录制流程。
        try:
            env_states = getattr(self.env, "env_states", None)
            if env_states is None:
                return
            if env_id < 0 or env_id >= len(env_states):
                return
            state = env_states[env_id]
        except Exception:
            return

        if state == "normal" or state is None:
            return

        self._draw_state_badge_on_image(cv_image, state, log_context=f"env {env_id}")

    # BGR color palette for status badges (OpenCV uses BGR).
    # 状态徽标 BGR 颜色表（OpenCV 使用 BGR 顺序）。
    _STATE_BADGE_PALETTE = {
        "failed": ((0, 0, 220), "FAILED"),  # red
        "timeout": ((0, 220, 220), "TIMEOUT"),  # yellow
        "completed": ((0, 200, 0), "COMPLETED"),  # green
    }

    def _draw_state_badge_on_image(self, cv_image, state: str, log_context: str = "") -> bool:
        """Render a colored status badge directly onto a BGR frame (in place).
        Args:
            cv_image: numpy BGR image, modified in-place.
            state: one of ``failed`` / ``timeout`` / ``completed``. Other values -> no-op.
            log_context: optional human-readable tag used in warning logs.

        Returns:
            True if a badge was drawn, False otherwise (unknown state / exception).
        """
        palette_entry = self._STATE_BADGE_PALETTE.get(state)
        if palette_entry is None:
            return False
        color, label = palette_entry

        try:
            h, w = cv_image.shape[:2]
            # Badge geometry: top-left corner, ~18% width, ~10% height, min 100x36 px.
            # 徽标几何：左上角，约占宽 18%、高 10%，最小 100x36 像素。
            bw = max(100, int(w * 0.18))
            bh = max(36, int(h * 0.10))
            x0, y0 = 8, 8
            x1, y1 = x0 + bw, y0 + bh

            # Filled colored rectangle + black border for contrast.
            # 填充色块 + 黑色描边，保证在任意背景下都可辨识。
            cv2.rectangle(cv_image, (x0, y0), (x1, y1), color, thickness=-1)
            cv2.rectangle(cv_image, (x0, y0), (x1, y1), (0, 0, 0), thickness=2)

            # White text with black outline for readability.
            # 白字+黑描边，保证任意背景下可读。
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.5, bh / 60.0)
            thickness = max(1, int(font_scale * 2))
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
            tx = x0 + max(4, (bw - tw) // 2)
            ty = y0 + (bh + th) // 2
            cv2.putText(cv_image, label, (tx, ty), font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.putText(cv_image, label, (tx, ty), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
            return True
        except Exception as e:
            # Never let overlay failure break frame capture / mp4 synthesis.
            # 叠加失败绝不允许影响主录制/合成流程。
            if self.logger:
                tag = f" ({log_context})" if log_context else ""
                self.logger.warning(f"draw state badge failed{tag}: {e}")
            return False

    def _pad_video_tail_with_failure_frame(self, env_id: int) -> None:
        """
        Here we post-process the per-env image folder so that the mp4 ends with a
        clearly visible "freeze-frame" of the actual fallen pose:
          1. Locate the png whose frame_no is the largest value that is still <= done_frame.
          2. Delete every frame whose frame_no > done_frame.
          3. Copy the freeze-frame many times with filenames that sort *after* the last
             remaining frame, so img2mp4 (which reads frames in filename order) ends with
             the frozen failure frame.

        本方法在合成 mp4 前对该 env 的图片目录做后处理，让视频末尾明确定格在
        真正的摔倒画面：
          1) 找到 frame_no 小于等于 done_frame 的最大那张图,
          2) 删除所有 frame_no > done_frame 的图,
          3) 用大于当前最大帧号的文件名把定格图复制多份，img2mp4 按文件名排序读入，
             视频自然就以"摔倒定格"结尾。

        Args:
            env_id: 目标 env 的 id
        """
        image_dir = f"{self.battle_dir}/image/{env_id}"
        if not os.path.isdir(image_dir):
            return

        done_frame = self.record_env_done_frames.get(env_id)
        if done_frame is None:
            # This env never hit done (e.g. never failed); nothing to pad.
            # 该 env 从未 done，不需要做任何处理。
            return

        # Extract frame_no from filename "frame_XXXX.jpg" (also accept legacy .png).
        # 从文件名 "frame_XXXX.jpg" 中解析 frame_no（同时兼容历史 .png 文件）。
        frame_pattern = re.compile(r"^frame_(\d+)\.(jpg|png)$")

        frame_entries: list = []  # (frame_no, filename, ext)
        for fname in os.listdir(image_dir):
            m = frame_pattern.match(fname)
            if m:
                frame_entries.append((int(m.group(1)), fname, m.group(2)))

        if not frame_entries:
            return

        frame_entries.sort(key=lambda x: x[0])

        # 1) Remove post-done frames (they show the reset dog running).
        # 1) 删除 done 之后的截图（这些是 reset 后的新 episode 画面）。
        removed_cnt = 0
        for frame_no, fname, _ext in frame_entries:
            if frame_no > done_frame:
                try:
                    os.remove(os.path.join(image_dir, fname))
                    removed_cnt += 1
                except OSError as e:
                    if self.logger:
                        self.logger.warning(f"Failed to remove post-done frame {fname} for env {env_id}: {e}")

        # 2) Find the freeze-frame: the frame with the largest frame_no <= done_frame.
        # 2) 找到真正的"失败定格图"：frame_no <= done_frame 中最大的那张。
        freeze_candidates = [(f_no, fname, ext) for f_no, fname, ext in frame_entries if f_no <= done_frame]
        if not freeze_candidates:
            if self.logger:
                self.logger.warning(
                    f"env {env_id}: no pre-done frame found (done_frame={done_frame}); skip tail padding"
                )
            return

        freeze_frame_no, freeze_fname, freeze_ext = freeze_candidates[-1]
        freeze_src_path = os.path.join(image_dir, freeze_fname)

        # --------------------------------------------------------------
        # Determine the authoritative end-reason for THIS env from the
        # scorer snapshot (captured by _collect_scorer_data right at done,
        # before reset wiped env_states). This is the *only* reliable source
        # at post-processing time: self.env.env_states may have already been
        # overwritten by subsequent frames or cleared on reset.
        # 从 scorer 快照里拿到这个 env 真实的 episode_end_reason。该快照是在
        # done 当帧、reset 发生之前由 _collect_scorer_data 采集并缓存的，
        # 是后处理阶段唯一可信的终结原因来源；这里不能再读 self.env.env_states，
        # 因为它已经被后续帧/下一个 episode 覆盖或清除。
        # --------------------------------------------------------------
        end_reason = None
        try:
            score_entry = self.record_env_scores.get(env_id)
            if isinstance(score_entry, dict):
                end_reason = score_entry.get("episode_end_reason")
        except Exception:
            end_reason = None

        # Only failed/timeout/completed have a colored badge; anything else -> no badge.
        # 只有 failed/timeout/completed 三种需要画徽标；其他（如 running）不画。
        badge_state = end_reason if end_reason in self._STATE_BADGE_PALETTE else None

        # Load the freeze-frame once and stamp the authoritative badge on it.
        # This guarantees every duplicated tail frame shows the correct color,
        # because the live capture path may have saved this png *before*
        # _update_state_colors flipped env_states to 'failed'/'timeout'/'completed'
        # for this step, i.e. freeze-frame png on disk is almost always un-badged.
        # Once the original png is overwritten with the badged version, the
        # subsequent shutil.copy2 calls naturally propagate the badge to every
        # duplicated tail frame -- no further in-memory handling needed.
        # 读入 freeze-frame 并叠加权威徽标：实时抓帧时这张 png 几乎总是在
        # _update_state_colors 把状态切到 failed/timeout/completed 之前就已落盘，
        # 所以磁盘上的原图通常是无徽标的；此处必须手动补画。覆写原图后，后面的
        # shutil.copy2 会自然把带徽标的像素复制给每一份定格副本，无需额外内存处理。
        if badge_state is not None:
            try:
                freeze_img = cv2.imread(freeze_src_path)
                if freeze_img is None:
                    raise IOError(f"cv2.imread returned None for {freeze_src_path}")
                self._draw_state_badge_on_image(freeze_img, badge_state, log_context=f"env {env_id} freeze-frame")
                # Overwrite the freeze-frame itself so that (a) it is visible
                # at the exact done boundary of the video, and (b) the copies below
                # can simply reuse it as a byte-identical source. Preserve the
                # source extension and use matching encoder params. Live capture now
                # writes PNG (lossless) so the .jpg branch is retained only for
                # backward compatibility with older eval output directories.
                # 覆写原始 freeze-frame：让 done 分界处那一帧本身就带徽标，
                # 同时使得后面的副本可直接按字节复制。按原扩展名选择编码参数：
                # 实时抓帧已改回 PNG（无损），.jpg 分支仅为兼容历史目录保留。
                if freeze_ext == "jpg":
                    cv2.imwrite(freeze_src_path, freeze_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                else:
                    cv2.imwrite(freeze_src_path, freeze_img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            except Exception as e:
                if self.logger:
                    self.logger.warning(
                        f"env {env_id}: failed to stamp badge on freeze-frame "
                        f"({freeze_fname}, reason={end_reason}): {e}; "
                        f"falling back to raw copy (no color)."
                    )

        # 3) Duplicate the freeze-frame many times with monotonically increasing names,
        # ensuring it sorts strictly after all remaining frames so img2mp4 concludes the
        # video with the frozen failure pose.
        # Number of duplicates roughly matches failure_end_delay_steps / capture_interval,
        # which is the count of "bad frames" we just removed -- so total video length
        # is preserved while its tail now clearly shows the failure.
        # 3) 用严格大于当前最大帧号的文件名把定格图复制多份，img2mp4 按文件名排序
        #    读入时，视频结尾就是这些定格帧。
        # 复制份数 ~= failure_end_delay_steps / capture_interval，也就是我们刚刚
        # 删掉的"坏帧"数量，保证总视频长度不变、只是末段替换为失败定格画面。
        capture_interval = max(1, int(self.capture_interval))
        num_duplicates = max(1, int(self.failure_end_delay_steps) // capture_interval)

        # Make sure the duplicated frames' frame_no > every remaining frame's frame_no.
        # 保证复制帧的 frame_no 大于所有保留下来的帧的 frame_no。
        start_frame_no = max(done_frame, freeze_frame_no) + 1

        dup_written = 0
        for i in range(num_duplicates):
            dup_frame_no = start_frame_no + i
            # Keep the duplicated file's extension identical to the source, so
            # shutil.copy2 performs a pure byte-copy (no re-encode).
            # 保持副本扩展名与源文件一致，shutil.copy2 做纯字节复制、无需重编码。
            dup_fname = f"frame_{dup_frame_no:04d}.{freeze_ext}"
            dup_path = os.path.join(image_dir, dup_fname)
            try:
                shutil.copy2(freeze_src_path, dup_path)
                dup_written += 1
            except OSError as e:
                if self.logger:
                    self.logger.warning(f"Failed to copy freeze-frame to {dup_fname} for env {env_id}: {e}")
                break

        if self.logger:
            self.logger.info(
                f"env {env_id}: padded video tail with freeze-frame "
                f"(done_frame={done_frame}, freeze_src={freeze_fname}, "
                f"removed_post_done={removed_cnt}, duplicated={dup_written}, "
                f"end_reason={end_reason}, badge={badge_state})"
            )

    def _collect_scorer_data(self, env_id: int):
        """Collect scoring data from scorer
        从 scorer 采集评分数据

        Args:
            env_id: Environment ID / 环境ID

        Returns:
            Dict: Scoring data dictionary containing total_score, survival_score, posture_score, etc.
            Dict: 评分数据字典，包含 total_score, survival_score, posture_score 等字段

        Note:
            Prioritize using GO2EducationalEnv's cached scoring data (last_episode_scores) collected before reset_idx,
            because episode_length_buf is reset to 0 after reset_idx, causing incorrect survival_score calculation.
            If cache doesn't exist, fall back to recalculation (may result in survival_score being 0).
            优先使用 GO2EducationalEnv 在 reset_idx 前缓存的评分数据（last_episode_scores），
            因为 reset_idx 后 episode_length_buf 会被重置为 0，导致 survival_score 计算错误。
            如果缓存不存在，则回退到重新计算（可能导致 survival_score 为 0）。
        """
        # Prioritize using cached scoring data (collected before reset_idx, data is accurate)
        # 优先使用缓存的评分数据（在 reset_idx 前采集，数据准确）
        if hasattr(self.env, "last_episode_scores") and env_id in self.env.last_episode_scores:
            return self.env.last_episode_scores[env_id]

        # Fallback: recalculate scoring (note: episode_length_buf may have been reset at this point)
        # 回退：重新计算评分（注意：此时 episode_length_buf 可能已被重置）
        self.logger.warning(f"No cached scorer data for env {env_id}, recalculating (survival_score may be incorrect)")
        env_data = self.env._get_env_data(env_id)
        scores = self.env.scorer.compute_score(env_data)
        return scores

    def make_end_info(self):
        """
        Assemble EndInfo with new protobuf structure
        组装 EndInfo 信息（任务评估数据）

        New EndInfo structure:
        message EndInfo {
            float total_score_avg = 1;              // 平均总分
            float distance_score_avg = 2;           // 平均前进距离分数
            float time_score_avg = 3;               // 平均时间分数
            float energy_score_avg = 4;             // 平均能耗分数
            float posture_score_avg = 5;            // 平均姿态分数
            repeated ScoreDetail score_detail = 6;  // 单个环境的详细得分
            // 以下为向后兼容保留字段（已废弃）
            float survival_score_avg = 100;
            float velocity_score_avg = 101;
        }

        ScoreDetail 包含任务评估所需的 11 个字段：
          episode_end_reason / terrain_type / terrain_level /
          total_score / distance_score / time_score / energy_score / posture_score /
          survival_steps / net_displacement / avg_mechanical_power

        Note:
            数据来源于 record_env_scores，这些记录由 _collect_scorer_data() 从
            GO2EducationalEnv.last_episode_scores 缓存中获取（在 reset_idx 前采集）。
        """

        # Initialize global statistics (four sub-scores + total score)
        # 初始化全局统计（四大分项 + 总分）
        total_score = 0.0
        total_distance_score = 0.0
        total_time_score = 0.0
        total_energy_score = 0.0
        total_posture_score = 0.0
        # 向后兼容（已废弃）
        total_survival_score = 0.0
        total_velocity_score = 0.0

        # List to store per-environment score details
        # Each item is (terrain_type_int, level, score_detail).
        # We'll sort by (terrain_name_map order, level ascending) AFTER the loop.
        # 存储每个环境的详细得分
        # 每一项为 (terrain_type_int, level, score_detail)，
        # 循环结束后按 (terrain_name_map 顺序, level 升序) 排序。
        score_detail_items = []

        # Pre-build terrain order dict for sorting (align with terrain_name_map keys)
        # 预构建地形顺序字典，用于排序（与 terrain_name_map 的 key 对齐）
        from tools.utils import terrain_name_map

        terrain_order = {t: idx for idx, t in enumerate(terrain_name_map.keys())}

        # Traverse all environment IDs and aggregate data
        # 遍历所有环境ID，聚合数据
        for env_id, env_data in self.record_env_scores.items():
            # ---- 四大分项 ----
            env_total_score = env_data.get("total_score", 0.0)
            env_distance_score = env_data.get("distance_score", 0.0)
            env_time_score = env_data.get("time_score", 0.0)
            env_energy_score = env_data.get("energy_score", 0.0)
            # 兼容新旧 key：优先 pose_score（当前），回退 posture_score（历史）
            env_posture_score = env_data.get("pose_score", env_data.get("posture_score", 0.0))

            # ---- 其余任务评估数据 ----
            env_episode_end_reason = env_data.get("episode_end_reason", "running")
            env_terrain_type = env_data.get("terrain_type", "plane")
            env_terrain_level = int(env_data.get("terrain_level", 0))
            env_survival_steps = int(env_data.get("survival_steps", 0))
            env_net_displacement = float(env_data.get("net_displacement", 0.0))
            env_avg_mech_power = float(env_data.get("mechanical_power", 0.0))

            # ---- 向后兼容保留字段（已废弃，不参与总分） ----
            env_survival_score = env_data.get("survival_score", 0.0)
            env_velocity_score = env_data.get("velocity_score", 0.0)

            # Accumulate global scores (only average the four sub-scores + total score)
            # 累加全局分数（仅对四大分项 + 总分求平均）
            total_score += env_total_score
            total_distance_score += env_distance_score
            total_time_score += env_time_score
            total_energy_score += env_energy_score
            total_posture_score += env_posture_score
            total_survival_score += env_survival_score
            total_velocity_score += env_velocity_score

            # Create ScoreDetail for this environment (full 11 fields)
            # 创建此环境的 ScoreDetail（全量 11 字段）
            score_detail = ScoreDetail(
                episode_end_reason=env_episode_end_reason,
                terrain_type=env_terrain_type,
                terrain_level=env_terrain_level,
                total_score=round(env_total_score, 2),
                distance_score=round(env_distance_score, 2),
                time_score=round(env_time_score, 2),
                energy_score=round(env_energy_score, 2),
                posture_score=round(env_posture_score, 2),
                survival_steps=env_survival_steps,
                net_displacement=round(env_net_displacement, 4),
                avg_mechanical_power=round(env_avg_mech_power, 4),
                # 向后兼容
                survival_score=round(env_survival_score, 2),
                velocity_score=round(env_velocity_score, 2),
            )
            # Resolve integer terrain order for sorting.
            # IMPORTANT: must align with the terrain_name STRING shown in ScoreDetail
            # (env_terrain_type, from _terrain_type_cache), NOT with the raw column-index
            # stored in record_env_id_to_terrain_type_levels["terrain_type"].
            # Reason: _build_eval_terrain_assignments allocates COLUMN indices (0 ~ num_cols-1),
            # and multiple column indices may map to the same terrain_name after
            # cumulative_proportions resolution (e.g. col 0 and col 1 may both be "ripples").
            # If we sort by raw column index, rows with the same displayed terrain_name
            # will be split into different groups and interleave, breaking level ascending.
            # 获取用于排序的地形顺序整数。
            # 关键：必须与 ScoreDetail 展示用的地形名字符串（env_terrain_type，来自
            # _terrain_type_cache）对齐，而不能直接用 record_env_id_to_terrain_type_levels
            # 里的原始列索引。
            # 原因：_build_eval_terrain_assignments 分配的是"地形块的列索引"
            # (0 ~ num_cols-1)，而多个列索引经 cumulative_proportions 反查后
            # 可能映射到同一个地形名（例如 col 0 和 col 1 都是 "ripples"）。
            # 若按原始列索引排序，展示为同一地形的多行会被分到不同组、交替出现，
            # 导致同一地形内的 level 看起来不升序。
            terrain_type_int = next(
                (k for k, v in terrain_name_map.items() if v == env_terrain_type),
                len(terrain_name_map),  # 未知地形排最后
            )
            score_detail_items.append((terrain_type_int, env_terrain_level, score_detail))

        # Sort score details: first by terrain_name_map order, then by level ascending within same terrain.
        # 排序：先按 terrain_name_map 的地形顺序，同一地形内再按难度(level)升序。
        score_detail_items.sort(key=lambda x: (terrain_order.get(x[0], float("inf")), x[1]))
        score_details = [item[2] for item in score_detail_items]

        # Calculate average values
        # 计算平均值
        total_envs = len(self.record_env_scores)
        if total_envs > 0:
            avg_total_score = round(total_score / total_envs, 2)
            avg_distance_score = round(total_distance_score / total_envs, 2)
            avg_time_score = round(total_time_score / total_envs, 2)
            avg_energy_score = round(total_energy_score / total_envs, 2)
            avg_posture_score = round(total_posture_score / total_envs, 2)
            avg_survival_score = round(total_survival_score / total_envs, 2)
            avg_velocity_score = round(total_velocity_score / total_envs, 2)
        else:
            avg_total_score = 0.0
            avg_distance_score = 0.0
            avg_time_score = 0.0
            avg_energy_score = 0.0
            avg_posture_score = 0.0
            avg_survival_score = 0.0
            avg_velocity_score = 0.0

        # Fill EndInfo message (average of four sub-scores + average total + detail list)
        # 填充 EndInfo 消息（四大分项平均 + 总分平均 + 明细列表）
        end_info = EndInfo(
            total_score_avg=avg_total_score,
            distance_score_avg=avg_distance_score,
            time_score_avg=avg_time_score,
            energy_score_avg=avg_energy_score,
            posture_score_avg=avg_posture_score,
            score_detail=score_details,
            # 向后兼容
            survival_score_avg=avg_survival_score,
            velocity_score_avg=avg_velocity_score,
        )

        return end_info

    def make_json_and_done_file_if_needed(self):
        """Idempotent fallback for the outer eval workflow.

        Why this exists
        ---------------
        The normal path that triggers json/done file writing is inside `step()`:
        when every env finishes (record_env_ids filled) AND every required mp4
        has been synthesized, we call `make_json_and_done_file()` exactly once.

        However, in a legitimate configuration such as `num_envs = 1` on an easy
        terrain (e.g. ripples at level 0), the robot may never fall and never
        trigger `done` within `episode_nums_per_terrain * max_episode_length`
        steps. In that case `record_env_ids` stays empty and the json/done file
        is never written, which makes the evaluation platform declare a timeout.

        This helper lets the outer workflow force a single final write after the
        step loop terminates normally. It is intentionally idempotent: if the
        json/done file has already been written by the normal path, calling this
        is a no-op. `env_states` is reported as-is, faithfully reflecting
        whichever envs actually completed vs. are still running.
        兜底写 json/done 文件：供外层 workflow 在 step 循环自然走完但 all_done
        未触发时调用（例如 num_envs=1 跑在简单地形上狗始终没摔）。幂等——已写过
        则直接跳过；env_states 原样上报，不改写任何 env 的状态。
        """
        if getattr(self, "eval_write_json_file", False):
            return False
        self.make_json_and_done_file()
        self.eval_write_json_file = True
        if self.logger:
            self.logger.info(
                "[eval] make_json_and_done_file_if_needed: fallback write succeeded "
                f"(record_env_ids={len(self.record_env_ids)}/{self.usr_conf['env']['num_envs']})"
            )
        return True

    def make_json_and_done_file(self):
        """Generate json file content
        生产json文件内容"""

        # Assemble EndInfo
        # 组建EndInfo信息
        end_info = self.make_end_info()

        # Assemble json file
        # 组装json文件
        start_info = "{}"
        camp = CampInfo(
            camp_type="blue",
            camp_code="A",
            start_info=start_info,
            end_info=MessageToJson(
                end_info,
                including_default_value_fields=True,
                preserving_proto_field_name=True,
                use_integers_for_enums=True,
            ),
        )
        json_messages = "{}"

        """
        Game status
        1. success is 1, success status 1
        2. success is 0, failure status 2
        if success:
            self.game_status = 1
        else:
            self.game_status = 2
        游戏状态
        1. success为1, 即成功状态1
        2. success为0, 即失败状态2
        """
        self.game_status = 1

        # Get current UTC time
        # 获取当前的UTC时间
        now = datetime.datetime.utcnow()
        # Convert current time to protobuf Timestamp type
        # 将当前时间转换为protobuf的Timestamp类型
        end_timestamp = Timestamp()
        end_timestamp.FromDatetime(now)

        output = GameData(
            name=self.game_id,
            project_code="legged_robot_sim2real_exp",
            status=self.game_status,
            camps=[camp],
            frames=json_messages,
            start_time=self.start_timestamp,
            end_time=end_timestamp,
        )

        # Compress multiple mp4 videos into mp4.zip package
        # 压缩多个mp4录像成为mp4.zip包
        shell_content = (
            f'cd {self.battle_dir}/mp4/; zip -j "{self.battle_dir}/mp4/{self.game_id}.mp4.zip" *.mp4*; cd --'
        )
        python_exec_shell(shell_content)

        # Finally write json file to avoid partial copying issues when json file is discovered
        # Write bak file first, then start_eval.sh will check
        # 最后写json文件, 规避由于发现json文件后部分拷贝的问题
        # 先写bak文件最后start_eval.sh 检查
        json_file = f"{self.battle_dir}/tmp/{self.game_id}.bak.json"
        ## Get the directory path where the file is located (i.e., self.battle_dir/tmp)
        ## 获取文件所在的目录路径（即 self.battle_dir/tmp）
        file_dir = os.path.dirname(json_file)

        ## Recursively create directory (if it doesn't exist), exist_ok=True means no error if directory already exists
        ## 递归创建目录（如果不存在），exist_ok=True 表示目录已存在也不报错
        os.makedirs(file_dir, exist_ok=True)

        with open(json_file, "w") as outfile:
            out_data = MessageToJson(
                output,
                including_default_value_fields=True,
                preserving_proto_field_name=True,
                use_integers_for_enums=True,
            )
            json.dump(json.loads(out_data), outfile, indent=4)

        # After writing json file, write a done file with the same filename prefix
        # 在写完json文件后再写一个done文件，前面的文件名保持一致
        done_file = json_file.replace("bak", "done")
        with open(done_file, "w") as done:
            done.writelines("done")

        if self.logger:
            self.logger.info(f"json_file {json_file} create success, done_file {done_file} create success")
        else:
            print(f"json_file {json_file} create success, done_file {done_file} create success")

    def close(self):
        """
        Operations to perform during close:
        1. Reclaim GPU memory resources
        下面是close时需要执行的操作:
        1. 回收显存资源
        """
        if self.is_eval:
            # Explicitly destroy camera resources
            # 显式销毁相机资源
            if hasattr(self, "camera_handles"):
                if self.camera_handles is not None and self.env is not None and hasattr(self.env, "gym"):
                    for env_id in range(min(len(self.camera_handles), len(self.env_handles))):
                        try:
                            self.env.gym.destroy_camera_sensor(
                                self.env.sim, self.env_handles[env_id], self.camera_handles[env_id]
                            )
                        except Exception as e:
                            self.logger.warning(f"Failed to destroy camera sensor for env {env_id}: {e}")
                    self.camera_handles = None
                    self.env_handles = None

        # Add environment instance destruction logic
        # 新增环境实例销毁逻辑
        if self.env is not None:
            # Trigger Python garbage collection
            # 触发Python垃圾回收
            if hasattr(self.env, "sim"):
                del self.env.sim
            if hasattr(self.env, "gym"):
                del self.env.gym

        # Release GPU memory
        # 释放显存
        if torch.cuda.is_available():
            for _ in range(3):
                torch.cuda.ipc_collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()


if __name__ == "__main__":

    if len(sys.argv) < 2 or sys.argv[1] not in ["train", "eval"]:
        print("ERROR: Must specify running mode (train/eval)")
        print("Correct usage: python base_env.py [train|eval]")
        sys.exit(1)

    # Extract mode parameter and protect other parameters
    # 提取模式参数并保护其他参数
    valid_modes = ["train", "eval"]
    mode = None
    new_argv = [sys.argv[0]]  # Keep script name / 保留脚本名

    # Traverse parameters to extract mode
    # 遍历参数提取模式
    for arg in sys.argv[1:]:
        if arg in valid_modes:
            if mode is None:  # Only allow one mode parameter / 只允许一个模式参数
                mode = arg
                continue
        new_argv.append(arg)  # Keep other parameters / 保留其他参数

    # Parameter validation
    # 参数校验
    if not mode:
        print("ERROR: Must specify running mode (train/eval)")
        print("Correct usage: python base_env.py [train|eval] [other parameters]")
        sys.exit(1)

    # Rewrite system parameters, hide mode parameter
    # 重写系统参数，隐藏模式参数
    sys.argv = new_argv
    game_id = "1"

    # Parse aisrv process configuration, needs separate parsing as it's an independent process
    # 解析aisrv进程的配置, 因为是独立的进程需要单独的解析下
    configure_file = f"kaiwudrl/conf/kaiwudrl/aisrv.toml"
    CONFIG.set_configure_file(configure_file)

    _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_project_default_file = os.environ.get(
        "project_default_file", os.path.join(_PROJECT_ROOT, "tools/conf/project_default.toml")
    )
    local_project_configurable_check_file = os.environ.get(
        "project_configurable_check_file", os.path.join(_PROJECT_ROOT, "tools/conf/project_configurable.toml")
    )
    if os.path.exists(local_project_default_file):
        CONFIG.project_default_file = local_project_default_file
    if os.path.exists(local_project_configurable_check_file):
        CONFIG.project_configurable_check_file = local_project_configurable_check_file

    CONFIG.parse_aisrv_configure()
    logger = KaiwuLogger()
    current_pid = os.getpid()
    logger.set_logger_format(
        f"{CONFIG.log_dir}/{CONFIG.svr_name}/base_env_pid{current_pid}_log_"
        f"{datetime.datetime.now().strftime('%Y-%m-%d-%H')}.log",
    )

    result = []
    size = 0
    if mode == "eval":
        usr_conf = read_usr_conf("tools/eval/conf/eval_env_conf.toml", logger, True)
        usr_conf["game_id"] = game_id
        usr_conf["is_eval"] = True
    else:
        usr_conf = read_usr_conf("agent_ppo/conf/train_env_conf.toml", logger)
        usr_conf["game_id"] = game_id
        usr_conf["is_eval"] = False

    configured_num_envs = usr_conf["env"]["num_envs"]
    num_actions = usr_conf["env"]["num_actions"]
    logger.info(f"Environment config: num_envs={configured_num_envs}, num_actions={num_actions}")

    env = LeggedRobotLocomotionControl()
    try:
        data = env.reset(usr_conf)
        if data is None:
            logger.info(f"Reset failed")
        else:
            obs, priv_obs = data
            runtime_num_envs = env.env.num_envs
            runtime_num_actions = env.env.num_actions
            logger.info(
                f"Reset obs shape: {obs.shape}, runtime_num_envs={runtime_num_envs}, runtime_num_actions={runtime_num_actions}"
            )

            # Due to an extra 2 steps for statistics, simulator simulation time is 0.02 seconds per round, i.e., 50 steps per second, so 20s * 50 = 1000 steps, plus 2 steps = 1002 steps
            # 由于额外统计2步, 仿真器模拟时间0.02秒一轮即1秒为50步, 故是20s * 50 = 1000步, 再加上2步为1002步
            for step_idx in range(1002):
                # Generate random actions with runtime shape: (actual environment count, actual action count)
                # 按运行时真实维度生成随机动作：(实际环境数量, 实际动作维度)
                actions = torch.randn(runtime_num_envs, runtime_num_actions, device=env.env.device)
                time.sleep(1)
                data = env.step(actions)
                if data is None:
                    logger.info(f"Step {step_idx} failed")
                else:
                    logger.info(f"Step {step_idx} rewards: {data[1].mean().item()}")

    finally:
        env.close()
