"""
地形难度管理器

实现地形难度晋级/降级逻辑和统计指标跟踪
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import numpy as np
from collections import deque
import toml
import os


@dataclass
class DifficultyMetrics:
    """难度统计指标"""

    terrain_difficulty_level: float = 0.0  # 平均难度等级 (0-1)
    terrain_difficulty_promotions: int = 0  # 晋级次数
    terrain_difficulty_demotions: int = 0  # 降级次数
    current_difficulty_level: float = 0.0  # 当前难度等级
    promotion_threshold: float = 0.8  # 晋级阈值
    demotion_threshold: float = 0.3  # 降级阈值
    performance_history: List[float] = field(default_factory=list)  # 性能历史记录

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "terrain_difficulty_level": self.terrain_difficulty_level,
            "terrain_difficulty_promotions": self.terrain_difficulty_promotions,
            "terrain_difficulty_demotions": self.terrain_difficulty_demotions,
            "current_difficulty_level": self.current_difficulty_level,
            "promotion_threshold": self.promotion_threshold,
            "demotion_threshold": self.demotion_threshold,
            "performance_history": self.performance_history,
        }


class DifficultyManager:
    """地形难度管理器

    实现6x6难度矩阵的晋级/降级逻辑和统计指标跟踪
    """

    def __init__(
        self,
        num_rows: int = 6,
        num_cols: int = 6,
        promotion_threshold: float = 0.8,
        demotion_threshold: float = 0.3,
        performance_window: int = 10,
        logger=None,
        config_path: Optional[str] = None,
    ):
        """初始化难度管理器

        Args:
            num_rows: 难度等级数量 (默认6级)
            num_cols: 地形类型数量 (默认6种)
            promotion_threshold: 晋级阈值 (0-1)
            demotion_threshold: 降级阈值 (0-1)
            performance_window: 性能评估窗口大小
            logger: 日志记录器
            config_path: 配置文件路径
        """
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.logger = logger

        # 加载配置文件
        self.config = self._load_config(config_path)

        # 使用配置值或默认值
        self.promotion_threshold = self.config.get("promotion_threshold", promotion_threshold)
        self.demotion_threshold = self.config.get("demotion_threshold", demotion_threshold)
        self.performance_window = self.config.get("performance_window", performance_window)

        # 难度状态
        self.current_difficulty_level = 0  # 当前难度等级 (0-5)
        self.current_terrain_type = 0  # 当前地形类型 (0-5)

        # 统计指标
        self.metrics = DifficultyMetrics(
            current_difficulty_level=0.0,
            promotion_threshold=self.promotion_threshold,
            demotion_threshold=self.demotion_threshold,
        )

        # 性能历史记录
        self.performance_history = deque(maxlen=self.performance_window)

        # 难度晋级/降级历史
        self.difficulty_history = deque(maxlen=100)

        self.logger.info(f"DifficultyManager initialized: {num_rows}x{num_cols} matrix")
        self.logger.info(
            f"Promotion threshold: {self.promotion_threshold}, Demotion threshold: {self.demotion_threshold}"
        )
        self.logger.info(f"Performance window: {self.performance_window}")

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """加载配置文件

        Args:
            config_path: 配置文件路径

        Returns:
            Dict[str, Any]: 配置字典
        """
        default_config = {
            "promotion_threshold": 0.8,
            "demotion_threshold": 0.3,
            "performance_window": 10,
            "promotion_stability": 3,
            "demotion_stability": 2,
            "min_episodes_between_adjustments": 3,
        }

        if config_path is None:
            # 尝试查找默认配置文件
            current_dir = os.path.dirname(os.path.abspath(__file__))
            default_config_path = os.path.join(current_dir, "difficulty_config.toml")
            if os.path.exists(default_config_path):
                config_path = default_config_path
            else:
                self.logger.info("使用默认配置")
                return default_config

        try:
            if os.path.exists(config_path):
                config = toml.load(config_path)

                # 提取难度阈值配置
                thresholds = config.get("difficulty_thresholds", {})
                adjustment_params = config.get("adjustment_parameters", {})

                merged_config = default_config.copy()

                # 合并配置
                if "promotion_threshold" in thresholds:
                    merged_config["promotion_threshold"] = thresholds["promotion_threshold"]
                if "demotion_threshold" in thresholds:
                    merged_config["demotion_threshold"] = thresholds["demotion_threshold"]
                if "promotion_stability" in thresholds:
                    merged_config["promotion_stability"] = thresholds["promotion_stability"]
                if "demotion_stability" in thresholds:
                    merged_config["demotion_stability"] = thresholds["demotion_stability"]
                if "performance_window" in config.get("performance_analysis", {}):
                    merged_config["performance_window"] = config["performance_analysis"]["performance_window"]
                if "min_episodes_between_adjustments" in adjustment_params:
                    merged_config["min_episodes_between_adjustments"] = adjustment_params[
                        "min_episodes_between_adjustments"
                    ]

                self.logger.info(f"配置文件加载成功: {config_path}")
                return merged_config
            else:
                self.logger.warning(f"配置文件不存在: {config_path}，使用默认配置")
                return default_config

        except Exception as e:
            self.logger.error(f"配置文件加载失败: {e}，使用默认配置")
            return default_config

    def update_performance(self, episode_score: float, terrain_difficulty: float) -> Dict[str, Any]:
        """更新性能数据并评估难度调整

        Args:
            episode_score: 当前episode得分 (0-100)
            terrain_difficulty: 当前地形难度系数 (0-1)

        Returns:
            Dict[str, Any]: 难度调整结果
        """
        # 更新性能历史
        self.performance_history.append(episode_score)

        # 更新难度统计
        self._update_difficulty_metrics(terrain_difficulty)

        # 评估是否需要调整难度
        adjustment_result = self._evaluate_difficulty_adjustment()

        # 记录调整历史
        if adjustment_result["adjustment_type"] != "none":
            self.difficulty_history.append(
                {
                    "timestamp": adjustment_result["timestamp"],
                    "adjustment_type": adjustment_result["adjustment_type"],
                    "from_level": adjustment_result["from_level"],
                    "to_level": adjustment_result["to_level"],
                    "average_score": adjustment_result["average_score"],
                }
            )

        return adjustment_result

    def _update_difficulty_metrics(self, terrain_difficulty: float) -> None:
        """更新难度统计指标"""
        # 更新平均难度等级
        if len(self.performance_history) > 0:
            self.metrics.terrain_difficulty_level = terrain_difficulty
            self.metrics.current_difficulty_level = self.current_difficulty_level / (self.num_rows - 1)
            self.metrics.performance_history = list(self.performance_history)

    def _evaluate_difficulty_adjustment(self) -> Dict[str, Any]:
        """评估是否需要调整难度等级

        Returns:
            Dict[str, Any]: 调整结果
        """
        import time

        if len(self.performance_history) < self.performance_window:
            return {
                "adjustment_type": "none",
                "reason": "insufficient_data",
                "timestamp": time.time(),
                "from_level": self.current_difficulty_level,
                "to_level": self.current_difficulty_level,
                "average_score": np.mean(self.performance_history) if self.performance_history else 0.0,
            }

        # 计算窗口内平均得分
        avg_score = np.mean(list(self.performance_history))

        # 晋级条件：平均得分高于晋级阈值且当前不是最高难度
        if avg_score >= self.promotion_threshold * 100 and self.current_difficulty_level < self.num_rows - 1:
            old_level = self.current_difficulty_level
            self.current_difficulty_level += 1
            self.metrics.terrain_difficulty_promotions += 1

            self.logger.info(f"Difficulty promotion: Level {old_level} -> {self.current_difficulty_level}")

            return {
                "adjustment_type": "promotion",
                "reason": f"average_score_{avg_score:.1f}_above_threshold_{self.promotion_threshold*100:.1f}",
                "timestamp": time.time(),
                "from_level": old_level,
                "to_level": self.current_difficulty_level,
                "average_score": avg_score,
            }

        # 降级条件：平均得分低于降级阈值且当前不是最低难度
        elif avg_score <= self.demotion_threshold * 100 and self.current_difficulty_level > 0:
            old_level = self.current_difficulty_level
            self.current_difficulty_level -= 1
            self.metrics.terrain_difficulty_demotions += 1

            self.logger.info(f"Difficulty demotion: Level {old_level} -> {self.current_difficulty_level}")

            return {
                "adjustment_type": "demotion",
                "reason": f"average_score_{avg_score:.1f}_below_threshold_{self.demotion_threshold*100:.1f}",
                "timestamp": time.time(),
                "from_level": old_level,
                "to_level": self.current_difficulty_level,
                "average_score": avg_score,
            }

        # 无需调整
        return {
            "adjustment_type": "none",
            "reason": "score_within_normal_range",
            "timestamp": time.time(),
            "from_level": self.current_difficulty_level,
            "to_level": self.current_difficulty_level,
            "average_score": avg_score,
        }

    def get_current_difficulty(self) -> Dict[str, Any]:
        """获取当前难度设置

        Returns:
            Dict[str, Any]: 当前难度信息
        """
        return {
            "difficulty_level": self.current_difficulty_level,
            "terrain_type": self.current_terrain_type,
            "difficulty_coefficient": self.current_difficulty_level / (self.num_rows - 1),
            "terrain_coefficient": self.current_terrain_type / (self.num_cols - 1),
        }

    def set_difficulty(self, difficulty_level: int, terrain_type: int) -> None:
        """手动设置难度等级和地形类型

        Args:
            difficulty_level: 难度等级 (0-5)
            terrain_type: 地形类型 (0-5)
        """
        if not (0 <= difficulty_level < self.num_rows):
            raise ValueError(f"Difficulty level must be between 0 and {self.num_rows-1}")
        if not (0 <= terrain_type < self.num_cols):
            raise ValueError(f"Terrain type must be between 0 and {self.num_cols-1}")

        old_level = self.current_difficulty_level
        self.current_difficulty_level = difficulty_level
        self.current_terrain_type = terrain_type

        self.logger.info(f"Difficulty manually set: Level {old_level} -> {difficulty_level}, Terrain {terrain_type}")

    def get_difficulty_metrics(self) -> Dict[str, Any]:
        """获取难度统计指标

        Returns:
            Dict[str, Any]: 难度统计指标
        """
        return self.metrics.to_dict()

    def get_performance_summary(self) -> Dict[str, Any]:
        """获取性能摘要

        Returns:
            Dict[str, Any]: 性能摘要
        """
        if not self.performance_history:
            return {"average_score": 0.0, "score_std": 0.0, "min_score": 0.0, "max_score": 0.0}

        scores = list(self.performance_history)
        return {
            "average_score": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
            "min_score": float(np.min(scores)),
            "max_score": float(np.max(scores)),
            "window_size": len(scores),
        }

    def reset(self) -> None:
        """重置难度管理器状态"""
        self.current_difficulty_level = 0
        self.current_terrain_type = 0
        self.performance_history.clear()
        self.difficulty_history.clear()
        self.metrics = DifficultyMetrics(
            current_difficulty_level=0.0,
            promotion_threshold=self.promotion_threshold,
            demotion_threshold=self.demotion_threshold,
        )

        self.logger.info("DifficultyManager reset to initial state")

    def get_adjustment_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """获取难度调整历史

        Args:
            limit: 返回的历史记录数量限制

        Returns:
            List[Dict[str, Any]]: 调整历史记录
        """
        return list(self.difficulty_history)[-limit:]

    def get_configuration(self) -> Dict[str, Any]:
        """获取当前配置信息

        Returns:
            Dict[str, Any]: 配置信息
        """
        return {
            "promotion_threshold": self.promotion_threshold,
            "demotion_threshold": self.demotion_threshold,
            "performance_window": self.performance_window,
            "promotion_stability": self.config.get("promotion_stability", 3),
            "demotion_stability": self.config.get("demotion_stability", 2),
            "min_episodes_between_adjustments": self.config.get("min_episodes_between_adjustments", 3),
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
        }


# 地形难度映射函数
def map_difficulty_to_terrain_params(difficulty_coefficient: float, terrain_type: int) -> Dict[str, float]:
    """将难度系数映射到地形参数

    Args:
        difficulty_coefficient: 难度系数 (0-1)
        terrain_type: 地形类型索引 (0-5)

    Returns:
        Dict[str, float]: 地形参数映射
    """
    # 地形参数映射公式（与terrain.py中的make_terrain方法一致）
    amplitude = 0.1 + 0.2 * difficulty_coefficient  # 波纹振幅
    slope = difficulty_coefficient * 0.4  # 斜坡坡度
    step_height = 0.05 + 0.18 * difficulty_coefficient  # 台阶高度
    discrete_obstacles_height = 0.05 + difficulty_coefficient * 0.2  # 障碍物高度
    stepping_stones_size = 1.5 * (1.05 - difficulty_coefficient)  # 踏脚石尺寸
    gap_size = 1.0 * difficulty_coefficient  # 沟壑宽度
    pit_depth = 0.0  # 坑洞深度

    return {
        "amplitude": amplitude,
        "slope": slope,
        "step_height": step_height,
        "discrete_obstacles_height": discrete_obstacles_height,
        "stepping_stones_size": stepping_stones_size,
        "gap_size": gap_size,
        "pit_depth": pit_depth,
    }
