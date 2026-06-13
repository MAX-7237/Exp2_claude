"""
复杂地形行走任务评分器

评分公式：
总分 = 距离分数 × 0.4 + 时间分数 × 0.2 + 能耗分数 × 0.2 + 姿态分数 × 0.2
（移除外层完成/存活系数；任务判定从"跑满 1000 步"改为"走穿地形块"）

走穿阈值说明：起点在地形块中心，走穿距离 = L_terrain / 2（半块长度），
与 ETH 开源 legged_gym 原版一致，避免跨入相邻地形块导致评估污染。

- 距离分数: min(d_forward / (L_terrain / 2), 1.0) × 100
    d_forward = 累积 x 方向正向位移（后退不计入）
    L_terrain / 2 = 当前地形块 X 方向半块长度

- 时间分数: 仅"走穿地形块"时给分（净位移 x_current - x_init >= L_terrain / 2 才算走穿）
    time_score = 100 × (1 - Step_alive / Step_max)，未走穿记 0 分
    允许通过 cfg.scoring.time_min_score 给"刚好走穿但耗时接近上限"一个保底分

- 能耗分数: 100 × exp(-k_energy × 平均 E_t)
    E_t = sum_j(|qvel_{t,j}| × |torque_{t,j}|)
    k_energy 默认 0.01

- 姿态分数: 100 × exp(-k × 平均偏移量)
    每个 step 偏移量 = |roll| + |pitch|（不含高度项）
    k 默认 5.0

- 速度跟踪分数: 仅作为监控指标，不参与总分
"""

from typing import Dict, Any
import numpy as np
from .base_scorer import BaseScorer


class TerrainWalkScorer(BaseScorer):
    """复杂地形行走任务评分器"""

    def __init__(self, cfg, logger=None):
        """初始化评分器

        Args:
            cfg: 配置对象，必须包含 scoring 配置节
            logger: 日志记录器
        """
        super().__init__(cfg, logger)

        # 验证配置
        self._validate_config()

        # 获取评分权重（默认 0.4/0.2/0.2/0.2）
        self.distance_weight = getattr(self.scoring_cfg, "distance_weight", 0.4)
        self.time_weight = getattr(self.scoring_cfg, "time_weight", 0.2)
        self.energy_weight = getattr(self.scoring_cfg, "energy_weight", 0.2)
        self.posture_weight = getattr(self.scoring_cfg, "posture_weight", 0.2)

        # 验证权重和为 1
        total_weight = self.distance_weight + self.time_weight + self.energy_weight + self.posture_weight
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError(
                f"Scoring weights must sum to 1.0, got {total_weight} "
                f"(distance: {self.distance_weight}, time: {self.time_weight}, "
                f"energy: {self.energy_weight}, posture: {self.posture_weight})"
            )

    def compute_score(self, env_data: Dict[str, Any]) -> Dict[str, float]:
        """计算复杂地形行走任务评分

        Args:
            env_data: 环境数据字典

        Returns:
            Dict[str, float]: 评分结果
        """
        # 验证输入数据
        self.validate_env_data(env_data)

        episode_length = env_data["episode_length"]
        max_episode_length = env_data["max_episode_length"]

        # 1. 前进距离分数（§5：累加正向位移 / L_terrain）
        distance_score, distance_ratio = self._compute_distance_score(env_data)

        # §5：走穿判定用"净位移 >= L_terrain / 2"（半块长度，对齐 ETH 开源 legged_gym 原版），与任务完成判定一致；
        # 距离分与走穿判定解耦（距离分用累加正向位移，不惩罚合理回退）
        net_displacement = float(env_data.get("net_displacement", 0.0))
        terrain_length = float(env_data.get("terrain_length", 0.0))
        walk_through = bool(terrain_length > 0 and net_displacement >= terrain_length / 2)

        # 2. 时间分数（仅在"走穿地形块"时给分；走穿判定同完成判定）
        time_score = self._compute_time_score(episode_length, max_episode_length, walk_through)

        # 3. 能耗分数
        energy_score = self._compute_energy_score(env_data)

        # 4. 姿态分数
        posture_score = self._compute_posture_score(env_data)

        # 5. 速度跟踪分数（监控指标，不参与总分）
        velocity_score = self._compute_velocity_score(env_data)

        # 6. 总分 = distance×0.4 + time×0.2 + energy×0.2 + posture×0.2
        total_score = (
            distance_score * self.distance_weight
            + time_score * self.time_weight
            + energy_score * self.energy_weight
            + posture_score * self.posture_weight
        )
        total_score = max(0.0, total_score)

        # 提取详细指标
        rpy = env_data["rpy"]
        base_pos = env_data["base_pos"]
        target_height = getattr(self.scoring_cfg, "target_height", 0.35)

        # 计算姿态偏差（仅 |roll| + |pitch|）
        roll_deviation = abs(float(rpy[0]))
        pitch_deviation = abs(float(rpy[1]))
        total_posture_deviation = roll_deviation + pitch_deviation

        # 获取地形难度系数
        terrain_difficulty = env_data.get("terrain_difficulty", 0.0)

        # 更新难度等级
        difficulty_adjustment = self.update_difficulty_level(total_score, terrain_difficulty)
        difficulty_metrics = self.get_difficulty_metrics()

        return {
            "total_score": float(total_score),
            "distance_score": float(distance_score),
            "time_score": float(time_score),
            "energy_score": float(energy_score),
            "pose_score": float(posture_score),
            "velocity_score": float(velocity_score),
            "task_type": "terrain_walk",
            # 详细指标
            "survival_steps": int(episode_length),
            "max_steps": int(max_episode_length),
            "actual_roll": float(rpy[0]),
            "actual_pitch": float(rpy[1]),
            "actual_height": float(base_pos[2]),
            "target_height": float(target_height),
            "posture_deviation": float(total_posture_deviation),
            # 速度指标
            "actual_velocity": float(env_data.get("actual_velocity", 0.0)),
            "target_velocity": float(env_data.get("target_velocity", 0.0)),
            "velocity_deviation": float(env_data.get("cumulative_velocity_deviation", 0.0) / max(episode_length, 1)),
            # 距离指标
            "forward_distance": float(env_data.get("cumulative_forward_distance", 0.0)),
            "terrain_length": float(env_data.get("terrain_length", 0.0)),
            "distance_ratio": float(distance_ratio),
            "walk_through": walk_through,
            "net_displacement": float(net_displacement),
            # 权重信息
            "distance_weight": float(self.distance_weight),
            "time_weight": float(self.time_weight),
            "energy_weight": float(self.energy_weight),
            "posture_weight": float(self.posture_weight),
            # 难度管理指标
            "difficulty_adjustment": difficulty_adjustment,
            "difficulty_metrics": difficulty_metrics,
            "current_difficulty_level": difficulty_metrics.get("current_difficulty_level", 0.0),
            "terrain_difficulty_level": difficulty_metrics.get("terrain_difficulty_level", 0.0),
            "terrain_difficulty_promotions": difficulty_metrics.get("terrain_difficulty_promotions", 0),
            "terrain_difficulty_demotions": difficulty_metrics.get("terrain_difficulty_demotions", 0),
        }

    def _compute_distance_score(self, env_data: Dict[str, Any]):
        """计算前进距离分数（§5）

        前进距离分数 = min(d_forward / (L_terrain / 2), 1.0) × 100
            d_forward = 累加 x 方向正向位移（cumulative_forward_distance，后退不计入）
            L_terrain / 2 = 当前地形块 X 方向半块长度（与走穿阈值一致）

        注：§5 明确要求距离分与完成判定解耦——
          - 距离分使用"累加正向位移"（不惩罚合理回退）
          - 任务完成/走穿判定使用"净位移" x_current - x_init（确保真正走出地形）

        Returns:
            Tuple[float, float]: (distance_score, distance_ratio)
        """
        cumulative_forward_distance = env_data.get("cumulative_forward_distance", 0.0)
        # 使用当前地形块 X 方向半块长度 L_terrain / 2 作为距离分母（与走穿阈值一致，对齐 ETH 开源 legged_gym 原版）
        terrain_length = env_data.get("terrain_length", 0.0)

        if terrain_length <= 0:
            return 0.0, 0.0

        walk_through_distance = terrain_length / 2
        distance_ratio = min(cumulative_forward_distance / walk_through_distance, 1.0)
        return float(distance_ratio * 100.0), float(distance_ratio)

    def _compute_time_score(self, episode_length: int, max_episode_length: int, walk_through: bool) -> float:
        """计算时间分数（§5）

        仅"走穿地形块"（净位移 x_current - x_init >= L_terrain / 2）时给分；未走穿记 0 分。
        time_score = max(time_min_score, 100 × (1 - Step_alive / Step_max))
        """
        if not walk_through or max_episode_length <= 0:
            return 0.0

        step_ratio = min(episode_length / max_episode_length, 1.0)
        time_min_score = getattr(self.scoring_cfg, "time_min_score", 0.0)
        time_raw = 100.0 * (1.0 - step_ratio)
        return float(max(time_min_score, time_raw))

    def _compute_energy_score(self, env_data: Dict[str, Any]) -> float:
        """计算能耗分数

        energy_score = 100 × exp(-k_energy × 平均 E_t)
            E_t = sum_j(|qvel_j| × |torque_j|)，逐 step 累加
        """
        episode_length = env_data["episode_length"]
        cumulative_mechanical_power = env_data.get("cumulative_mechanical_power", 0.0)
        # 兼容旧字段名：若未提供 mechanical_power，则不给能耗分数做降级（返回满分不合适，返回 0 更安全）
        if "cumulative_mechanical_power" not in env_data:
            return 0.0

        energy_k = getattr(self.scoring_cfg, "energy_k", 0.01)

        if episode_length <= 0:
            return 0.0

        mechanical_power_avg = cumulative_mechanical_power / episode_length
        energy_score = 100.0 * np.exp(-energy_k * mechanical_power_avg)
        return float(energy_score)

    def _compute_velocity_score(self, env_data: Dict[str, Any]) -> float:
        """计算速度跟踪分数（覆盖基类方法，保留作为监控指标，不参与总分）

        速度跟踪分数 = 100 × exp(-平均偏移量² / σ²)
        """
        episode_length = env_data["episode_length"]
        cumulative_velocity_deviation = env_data.get("cumulative_velocity_deviation", 0.0)

        tracking_sigma = getattr(self.scoring_cfg, "tracking_sigma", 0.25)

        if episode_length <= 0:
            return 0.0

        avg_velocity_deviation = cumulative_velocity_deviation / episode_length
        velocity_score = np.exp(-(avg_velocity_deviation**2) / (tracking_sigma**2)) * 100.0

        return float(velocity_score)

    def _compute_posture_score(self, env_data: Dict[str, Any]) -> float:
        """计算姿态分数（覆盖基类方法）

        姿态分数 = 100 × exp(-k × 平均偏移量)
            偏移量 = |roll| + |pitch|（不含高度项）
        """
        episode_length = env_data["episode_length"]
        cumulative_deviation = env_data.get("cumulative_posture_deviation", 0.0)

        posture_k = getattr(self.scoring_cfg, "posture_k", 5.0)

        if episode_length <= 0:
            return 0.0

        avg_deviation = cumulative_deviation / episode_length
        posture_score = 100.0 * np.exp(-posture_k * avg_deviation)

        return float(posture_score)

    def _validate_config(self) -> None:
        """验证评分配置参数"""
        required_params = [
            "distance_weight",
            "time_weight",
            "energy_weight",
            "posture_weight",
            "posture_k",
        ]

        for param in required_params:
            if not hasattr(self.scoring_cfg, param):
                raise ValueError(f"Missing required scoring parameter: {param}")

        posture_k = getattr(self.scoring_cfg, "posture_k")
        if posture_k <= 0:
            raise ValueError(f"posture_k must be positive, got {posture_k}")

        # target_height 为可选参数（仅用于输出指标，不再参与姿态分计算）
        target_height = getattr(self.scoring_cfg, "target_height", 0.35)
        if target_height <= 0:
            raise ValueError(f"target_height must be positive, got {target_height}")

    def get_score_breakdown(self, env_data: Dict[str, Any]) -> Dict[str, Any]:
        """获取评分详细分解（用于调试和分析）"""
        scores = self.compute_score(env_data)

        return {
            "task_type": "terrain_walk",
            "formula": "total = distance×0.4 + time×0.2 + energy×0.2 + posture×0.2",
            "components": {
                "distance": {
                    "score": scores["distance_score"],
                    "weight": scores["distance_weight"],
                    "contribution": scores["distance_score"] * scores["distance_weight"],
                },
                "time": {
                    "score": scores["time_score"],
                    "weight": scores["time_weight"],
                    "contribution": scores["time_score"] * scores["time_weight"],
                },
                "energy": {
                    "score": scores["energy_score"],
                    "weight": scores["energy_weight"],
                    "contribution": scores["energy_score"] * scores["energy_weight"],
                },
                "posture": {
                    "score": scores["pose_score"],
                    "weight": scores["posture_weight"],
                    "contribution": scores["pose_score"] * scores["posture_weight"],
                },
            },
            "total_score": scores["total_score"],
            "details": {
                "survival_steps": scores["survival_steps"],
                "max_steps": scores["max_steps"],
                "forward_distance": scores["forward_distance"],
                "terrain_length": scores["terrain_length"],
                "distance_ratio": scores["distance_ratio"],
                "walk_through": scores["walk_through"],
                "posture_deviation": scores["posture_deviation"],
                "actual_pose": {
                    "roll": scores["actual_roll"],
                    "pitch": scores["actual_pitch"],
                    "height": scores["actual_height"],
                },
                "target_pose": {"roll": 0.0, "pitch": 0.0, "height": scores["target_height"]},
            },
        }
