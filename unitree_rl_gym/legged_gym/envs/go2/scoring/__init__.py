"""
Go2机器人复杂地形行走任务评分系统

该模块提供基于 terrain_walk 任务的评分功能，支持：
- 复杂地形行走任务评分 (task="terrain_walk")
- 监控数据采集和统计
- 任务配置驱动的监控上报（推荐）
- TOML 配置驱动的上报字段控制（兼容）
"""

from .base_scorer import BaseScorer
from .terrain_walk_scorer import TerrainWalkScorer
from .monitor import Monitor, MonitorConfig, ConfigLoader, EpisodeScore, MinuteReportConfig, MonitoringConfig
from .minute_reporter import MinuteReporter

__all__ = [
    "BaseScorer",
    "TerrainWalkScorer",
    "Monitor",
    "MonitorConfig",
    "ConfigLoader",
    "EpisodeScore",
    "MinuteReporter",
    "MinuteReportConfig",
    "MonitoringConfig",
]
