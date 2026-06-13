"""
基础评分器抽象类

定义所有评分器的通用接口和基础功能
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List
import torch
import numpy as np
from .difficulty_manager import DifficultyManager


class BaseScorer(ABC):
    """评分器基类，定义评分接口规范"""

    def __init__(self, cfg, logger=None):
        """初始化评分器

        Args:
            cfg: 配置对象，包含任务相关的评分参数
            logger: 日志记录器
        """
        self.cfg = cfg
        self.task_type = cfg.env.task
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = logger

        # 从配置中获取评分参数
        self.scoring_cfg = getattr(cfg, "scoring", None)
        if self.scoring_cfg is None:
            raise ValueError(f"Missing scoring configuration for task: {self.task_type}")
        self.reward_cfg = getattr(cfg, "rewards", None)
        if self.reward_cfg is None:
            raise ValueError(f"Missing reward configuration for task: {self.task_type}")

        # 初始化难度管理器
        self.difficulty_manager = DifficultyManager(
            num_rows=6,
            num_cols=6,
            promotion_threshold=getattr(self.scoring_cfg, "promotion_threshold", 0.8),
            demotion_threshold=getattr(self.scoring_cfg, "demotion_threshold", 0.3),
            performance_window=getattr(self.scoring_cfg, "performance_window", 10),
            logger=logger,
        )

    @abstractmethod
    def compute_score(self, env_data: Dict[str, Any]) -> Dict[str, float]:
        """计算任务评分

        Args:
            env_data: 环境数据字典，包含：
                - episode_length: int, 当前episode步数
                - max_episode_length: int, 最大episode步数
                - base_pos: torch.Tensor, 机器人位置 [x, y, z]
                - rpy: torch.Tensor, 欧拉角 [roll, pitch, yaw]
                - base_lin_vel: torch.Tensor, 线速度
                - commands: torch.Tensor, 速度命令
                - reset_buf: torch.Tensor, 重置标志
                - terrain_difficulty: float, 地形难度系数 (0-1)

        Returns:
            Dict[str, float]: 评分结果，根据task_type返回不同字段
                - total_score: 总分 (0-100)
                - survival_score: 存活分数
                - task_type: 任务类型
                - difficulty_metrics: 难度统计指标
                其他字段根据具体任务类型而定
        """
        raise NotImplementedError("Subclasses must implement compute_score method")

    def _compute_survival_score(self, env_data: Dict[str, Any]) -> float:
        """计算存活分数

        存活分数 = min(存活步数/最大步数, 1.0) * 100

        Args:
            env_data: 环境数据字典

        Returns:
            float: 存活分数 (0-100)
        """
        episode_length = env_data["episode_length"]
        max_episode_length = env_data["max_episode_length"]

        # 计算存活比例
        survival_ratio = min(episode_length / max_episode_length, 1.0)
        survival_score = survival_ratio * 100.0

        return float(survival_score)

    def _compute_posture_score(self, env_data: Dict[str, Any]) -> float:
        """计算姿态分数

        姿态分数 = 100 x exp(-k x 平均偏移量)
        平均偏移量 = 累积偏移量 / episode_length
        累积偏移量 = 从第一个step到当前step的所有(|roll| + |pitch| + |height - target|)之和

        Args:
            env_data: 环境数据字典，需包含 cumulative_posture_deviation 字段

        Returns:
            float: 姿态分数 (0-100)
        """
        episode_length = env_data["episode_length"]
        cumulative_deviation = env_data.get("cumulative_posture_deviation", 0.0)

        # 获取配置参数
        posture_k = getattr(self.scoring_cfg, "posture_k", 10.0)

        # 防止除零
        if episode_length <= 0:
            return 0.0

        # 计算平均偏差
        avg_deviation = cumulative_deviation / episode_length

        # 计算姿态分数
        posture_score = 100.0 * np.exp(-posture_k * avg_deviation)

        return float(posture_score)

    def _compute_velocity_score(self, env_data: Dict[str, Any]) -> float:
        """计算速度分数（仅前进任务使用）

        速度分数 = exp(-平均速度偏移量²/(2*σ²)) * 100
        平均速度偏移量 = 累积速度偏移量 / episode_length
        累积速度偏移量 = 从第一个step到当前step的所有|actual_vel - target_vel|之和

        Args:
            env_data: 环境数据字典，需包含 cumulative_velocity_deviation 字段

        Returns:
            float: 速度分数 (0-100)
        """
        episode_length = env_data["episode_length"]
        cumulative_velocity_deviation = env_data.get("cumulative_velocity_deviation", 0.0)

        # 获取配置参数
        tracking_sigma = getattr(self.scoring_cfg, "tracking_sigma", 0.25)

        # 防止除零
        if episode_length <= 0:
            return 0.0

        # 计算平均速度偏差
        avg_velocity_deviation = cumulative_velocity_deviation / episode_length

        # 使用高斯函数计算速度分数
        velocity_score = np.exp(-(avg_velocity_deviation**2) / (2 * tracking_sigma**2)) * 100.0

        return float(velocity_score)

    def validate_env_data(self, env_data: Dict[str, Any]) -> bool:
        """验证环境数据的有效性

        Args:
            env_data: 环境数据字典

        Returns:
            bool: 数据是否有效

        Raises:
            ValueError: 数据无效时抛出异常
        """
        required_keys = [
            "episode_length",
            "max_episode_length",
            "base_pos",
            "rpy",
            "base_lin_vel",
            "commands",
            "reset_buf",
        ]

        for key in required_keys:
            if key not in env_data:
                raise ValueError(f"Missing required key in env_data: {key}")

        # 数值范围校验
        if env_data["episode_length"] < 0:
            raise ValueError("Episode length must be non-negative")

        if env_data["max_episode_length"] <= 0:
            raise ValueError("Max episode length must be positive")

        return True

    def update_difficulty_level(self, episode_score: float, terrain_difficulty: float) -> Dict[str, Any]:
        """更新难度等级并返回调整结果

        Args:
            episode_score: 当前episode得分 (0-100)
            terrain_difficulty: 地形难度系数 (0-1)

        Returns:
            Dict[str, Any]: 难度调整结果
        """
        return self.difficulty_manager.update_performance(episode_score, terrain_difficulty)

    def get_current_difficulty(self) -> Dict[str, Any]:
        """获取当前难度设置

        Returns:
            Dict[str, Any]: 当前难度信息
        """
        return self.difficulty_manager.get_current_difficulty()

    def get_difficulty_metrics(self) -> Dict[str, Any]:
        """获取难度统计指标

        Returns:
            Dict[str, Any]: 难度统计指标
        """
        return self.difficulty_manager.get_difficulty_metrics()

    def get_performance_summary(self) -> Dict[str, Any]:
        """获取性能摘要

        Returns:
            Dict[str, Any]: 性能摘要
        """
        return self.difficulty_manager.get_performance_summary()

    def set_difficulty(self, difficulty_level: int, terrain_type: int) -> None:
        """手动设置难度等级和地形类型

        Args:
            difficulty_level: 难度等级 (0-5)
            terrain_type: 地形类型 (0-5)
        """
        self.difficulty_manager.set_difficulty(difficulty_level, terrain_type)

    def reset_difficulty(self) -> None:
        """重置难度管理器状态"""
        self.difficulty_manager.reset()

    def get_difficulty_adjustment_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """获取难度调整历史

        Args:
            limit: 返回的历史记录数量限制

        Returns:
            List[Dict[str, Any]]: 调整历史记录
        """
        return self.difficulty_manager.get_adjustment_history(limit)
