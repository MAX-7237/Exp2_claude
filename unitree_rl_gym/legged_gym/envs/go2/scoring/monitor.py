"""
监控数据采集器

支持不同任务类型的数据采集和统计分析
支持通过任务配置或TOML配置文件控制上报字段
"""

from typing import Dict, List, Any, Optional, Set, Callable
import time
import torch
import numpy as np
from collections import deque
from dataclasses import dataclass, asdict, field
import json
import os

# TOML 库兼容性处理
try:
    import tomllib  # Python 3.11+
except ImportError:
    try:
        import toml as tomllib  # fallback to toml package
    except ImportError:
        tomllib = None


@dataclass
class MonitoringConfig:
    """任务监控配置（从task_cfg.monitoring读取）"""

    enabled: bool = True
    interval_seconds: int = 60
    enabled_fields: List[str] = field(default_factory=list)

    @classmethod
    def from_task_cfg(cls, task_cfg) -> "MonitoringConfig":
        """从任务配置对象构建

        Args:
            task_cfg: 任务配置对象（如GO2TerrainWalkCfg）

        Returns:
            MonitoringConfig: 监控配置实例
        """
        if not hasattr(task_cfg, "monitoring"):
            return cls.default()

        monitoring = task_cfg.monitoring
        return cls(
            enabled=getattr(monitoring, "enabled", True),
            interval_seconds=getattr(monitoring, "interval_seconds", 60),
            enabled_fields=list(getattr(monitoring, "enabled_fields", [])),
        )

    @classmethod
    def default(cls) -> "MonitoringConfig":
        """返回默认配置"""
        return cls(
            enabled=True,
            interval_seconds=60,
            enabled_fields=[
                "episode_cnt",
                "total_cost_time",
                "total_score_avg",
                "survival_score_avg",
                "pose_score_avg",
            ],
        )


@dataclass
class MinuteReportConfig:
    """每分钟上报配置（TOML配置兼容）"""

    enabled: bool = False
    interval_seconds: int = 60
    only_finished_episodes: bool = True
    aggregation_method: str = "avg"  # avg, sum, count

    @classmethod
    def default(cls) -> "MinuteReportConfig":
        """返回默认配置"""
        return cls()


@dataclass
class EpisodeScore:
    """Episode评分数据结构"""

    episode_id: int
    task_type: str  # "terrain_walk"
    total_score: float
    survival_score: float
    pose_score: float
    survival_steps: int
    max_steps: int
    timestamp: float

    # Task outcome counters for the finished episode
    completed_task_count: int = 0
    failed_task_count: int = 0
    timeout_task_count: int = 0

    # 详细指标
    actual_roll: float = 0.0
    actual_pitch: float = 0.0
    actual_height: float = 0.35
    target_height: float = 0.35
    posture_deviation: float = 0.0

    # 前进/距离指标
    distance_score: Optional[float] = None
    time_score: Optional[float] = None
    energy_score: Optional[float] = None
    velocity_score: Optional[float] = None
    actual_velocity: Optional[float] = None
    target_velocity: Optional[float] = None
    velocity_deviation: Optional[float] = None

    # § 7 任务评估数据：净位移、平均单步能耗、episode 结束方式
    net_displacement: Optional[float] = None
    mechanical_power: Optional[float] = None
    episode_end_reason: Optional[str] = None  # completed / failed / timeout / running

    # 地形信息（用于按地形拆分统计）
    terrain_type: str = ""  # ripples/slope/stairs_up/stairs_down/obstacles/plane
    terrain_level: int = 0  # 0-9 难度级别

    # 难度晋级/降级指标
    terrain_difficulty_level: float = 0.0
    terrain_difficulty_promotions: int = 0
    terrain_difficulty_demotions: int = 0
    current_difficulty_level: float = 0.0
    promotion_threshold: float = 0.8
    demotion_threshold: float = 0.3
    performance_history: Optional[List[float]] = None


@dataclass
class MonitorConfig:
    """监控配置数据类"""

    # 通用字段配置
    enabled_fields: List[str] = field(default_factory=list)

    # 任务特定字段配置
    terrain_walk_fields: List[str] = field(default_factory=list)

    # 可选配置
    include_metadata: bool = True
    include_grade_distribution: bool = True

    # 每分钟上报配置
    minute_report: MinuteReportConfig = field(default_factory=MinuteReportConfig.default)

    @classmethod
    def default(cls) -> "MonitorConfig":
        """返回默认配置（所有字段启用）"""
        return cls(
            enabled_fields=[],  # 空列表表示启用所有字段
            terrain_walk_fields=[],
            include_metadata=True,
            include_grade_distribution=True,
            minute_report=MinuteReportConfig.default(),
        )

    def get_enabled_fields(self, task_type: str) -> Set[str]:
        """获取指定任务类型的启用字段集合"""
        fields = set(self.enabled_fields)
        fields.update(self.terrain_walk_fields)
        return fields

    def is_field_enabled(self, field_name: str, task_type: str) -> bool:
        """检查字段是否启用"""
        enabled = self.get_enabled_fields(task_type)
        # 空集合表示启用所有字段
        if not enabled:
            return True
        return field_name in enabled


# 从minute_reporter模块导入MinuteReporter（避免循环导入）
def _get_minute_reporter():
    from .minute_reporter import MinuteReporter

    return MinuteReporter


class ConfigLoader:
    """配置加载工具类"""

    # 所有有效的统计字段
    VALID_FIELDS: Set[str] = {
        # 元数据字段
        "task_type",
        "window_minutes",
        "timestamp",
        # 计数字段
        "episode_count",
        "total_episodes",
        "completed_task_count",
        "failed_task_count",
        "timeout_task_count",
        # 总分统计
        "total_score_avg",
        "total_score_std",
        "total_score_min",
        "total_score_max",
        # 存活分数统计
        "survival_score_avg",
        "survival_score_std",
        # 姿态分数统计
        "pose_score_avg",
        "pose_score_std",
        # 时间分数统计
        "time_score_avg",
        "time_score_std",
        # 能耗分数统计
        "energy_score_avg",
        "energy_score_std",
        # 存活步数统计
        "survival_steps_avg",
        "survival_steps_std",
        "survival_steps_min",
        "survival_steps_max",
        # 姿态统计
        "actual_roll_avg",
        "actual_pitch_avg",
        "actual_height_avg",
        "target_height",
        "posture_deviation_avg",
        # 能耗统计（平均单步机械功率）
        "mechanical_power_avg",
        # 等级分布
        "grade_distribution",
        # 前进任务速度统计
        "velocity_score_avg",
        "velocity_score_std",
        "actual_velocity_avg",
        "actual_velocity_std",
        "target_velocity_avg",
        "velocity_deviation_avg",
        # 难度晋级/降级统计字段
        "terrain_difficulty_level",
        "terrain_difficulty_promotions",
        "terrain_difficulty_demotions",
        "current_difficulty_level",
        "promotion_threshold",
        "demotion_threshold",
        "performance_history",
    }

    @classmethod
    def get_default_config_path(cls) -> str:
        """获取默认配置文件路径"""
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(current_dir, "monitor_config.toml")

    @classmethod
    def load_monitor_config(cls, config_path: Optional[str] = None, logger=None) -> MonitorConfig:
        """加载监控配置

        Args:
            config_path: 配置文件路径，None 时使用默认路径

        Returns:
            MonitorConfig: 配置对象
        """
        if config_path is None:
            config_path = cls.get_default_config_path()

        # 检查配置文件是否存在
        if not os.path.exists(config_path):
            logger.info(f"Config file not found: {config_path}, using default config")
            return MonitorConfig.default()

        # 检查 TOML 库是否可用
        if tomllib is None:
            logger.warning("TOML library not available, using default config")
            return MonitorConfig.default()

        try:
            return cls._parse_config_file(config_path, logger)
        except Exception as e:
            logger.error(f"Failed to load config from {config_path}: {e}")
            return MonitorConfig.default()

    @classmethod
    def _parse_config_file(cls, config_path: str, logger) -> MonitorConfig:
        """解析配置文件"""
        # tomllib (Python 3.11+) 需要二进制模式，toml 库需要文本模式
        if hasattr(tomllib, "__version__"):  # toml 库有 __version__ 属性
            with open(config_path, "r", encoding="utf-8") as f:
                raw_config = tomllib.load(f)
        else:  # tomllib 标准库
            with open(config_path, "rb") as f:
                raw_config = tomllib.load(f)

        # 解析 general 配置
        general = raw_config.get("general", {})
        include_metadata = general.get("include_metadata", True)
        include_grade_distribution = general.get("include_grade_distribution", True)

        # 解析 fields 配置
        fields = raw_config.get("fields", {})
        enabled_fields = fields.get("enabled", [])
        terrain_walk_fields = fields.get("terrain_walk", {}).get("enabled", [])

        # 解析 minute_report 配置
        minute_report_config = raw_config.get("minute_report", {})
        minute_report = MinuteReportConfig(
            enabled=minute_report_config.get("enabled", False),
            interval_seconds=minute_report_config.get("interval_seconds", 60),
            only_finished_episodes=minute_report_config.get("only_finished_episodes", True),
            aggregation_method=minute_report_config.get("aggregation_method", "avg"),
        )

        # 验证字段有效性
        cls._validate_fields(enabled_fields, "enabled", logger)
        cls._validate_fields(terrain_walk_fields, "terrain_walk", logger)

        return MonitorConfig(
            enabled_fields=enabled_fields,
            terrain_walk_fields=terrain_walk_fields,
            include_metadata=include_metadata,
            include_grade_distribution=include_grade_distribution,
            minute_report=minute_report,
        )

    @classmethod
    def _validate_fields(cls, fields: List[str], section: str, logger) -> None:
        """验证字段名有效性"""
        for field_name in fields:
            if field_name not in cls.VALID_FIELDS:
                logger.warning(f"Unknown field '{field_name}' in [{section}] config")


class Monitor:
    """监控数据采集器，支持不同任务类型的数据采集和统计"""

    def __init__(
        self,
        task_type: str,
        max_history: int = 10000,
        task_cfg: Optional[Any] = None,
        config_path: Optional[str] = None,
        report_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        logger=None,
    ):
        """初始化监控器

        Args:
            task_type: 任务类型 ("terrain_walk")
            max_history: 最大历史记录数量
            task_cfg: 任务配置对象（如GO2TerrainWalkCfg），优先从此读取监控配置
            config_path: 配置文件路径，None 时使用默认配置（备选）
            report_callback: 自定义上报回调函数，None时使用get_monitor_proxy().put_data
        """
        self.task_type = task_type
        self.max_history = max_history
        self.task_cfg = task_cfg
        self.logger = logger

        # 加载配置（优先级：task_cfg > config_path > 默认配置）
        self.config = ConfigLoader.load_monitor_config(config_path, self.logger)
        self.monitoring_config = self._load_monitoring_config(task_cfg)

        # 数据存储
        self.episode_data: deque = deque(maxlen=max_history)
        self.statistics_cache: Dict[str, Any] = {}
        self.last_statistics_time = 0.0
        self.cache_duration = 60.0  # 缓存1分钟

        # 计数器
        self.episode_counter = 0
        self.total_episodes = 0

        # 验证任务类型
        if task_type not in ("terrain_walk", "sim2real"):
            raise ValueError(f"Unsupported task type: {task_type}. Supported: 'terrain_walk', 'sim2real'.")

        # 初始化每分钟上报器（延迟导入避免循环依赖）
        MinuteReporter = _get_minute_reporter()
        self.minute_reporter = MinuteReporter(
            monitor=self,
            config=self.config.minute_report,
            monitoring_config=self.monitoring_config,
            report_callback=report_callback,
            logger=self.logger,
        )

        # 启动上报器
        self.minute_reporter.start()

        self.logger.info(f"Monitor initialized for task: {task_type}")
        if self.monitoring_config.enabled:
            self.logger.info(
                f"Minute reporting enabled with interval: "
                f"{self.monitoring_config.interval_seconds}s, "
                f"fields: {len(self.monitoring_config.enabled_fields)}"
            )

    def _load_monitoring_config(self, task_cfg: Optional[Any]) -> MonitoringConfig:
        """加载监控配置

        优先级：task_cfg.monitoring > TOML配置 > 默认配置

        Args:
            task_cfg: 任务配置对象

        Returns:
            MonitoringConfig: 监控配置
        """
        # 优先从task_cfg读取
        if task_cfg and hasattr(task_cfg, "monitoring"):
            config = MonitoringConfig.from_task_cfg(task_cfg)
            self.logger.info("Monitoring config loaded from task_cfg")
            return config

        # 备选：从TOML配置构建
        if self.config.minute_report.enabled:
            config = MonitoringConfig(
                enabled=self.config.minute_report.enabled,
                interval_seconds=self.config.minute_report.interval_seconds,
                enabled_fields=list(self.config.enabled_fields),
            )
            self.logger.info("Monitoring config loaded from TOML")
            return config

        # 默认配置
        self.logger.info("Using default monitoring config")
        return MonitoringConfig.default()

    def __del__(self):
        """析构函数，确保资源清理"""
        if hasattr(self, "minute_reporter"):
            self.minute_reporter.stop()

    def shutdown(self) -> None:
        """手动关闭监控器"""
        if hasattr(self, "minute_reporter"):
            self.minute_reporter.stop()
        self.logger.info("Monitor shutdown completed")

    def collect_episode_data(self, env_ids: torch.Tensor, scores: Dict[str, Any]) -> None:
        """采集episode结束数据

        Args:
            env_ids: 结束的环境ID张量
            scores: 评分结果字典
        """
        current_time = time.time()

        # 处理每个结束的环境
        for env_id in env_ids:

            # 创建EpisodeScore对象
            episode_score = EpisodeScore(
                episode_id=self.episode_counter,
                task_type=self.task_type,
                total_score=scores.get("total_score", 0.0),
                survival_score=scores.get("survival_score", 0.0),
                pose_score=scores.get("pose_score", 0.0),
                survival_steps=scores.get("survival_steps", 0),
                max_steps=scores.get("max_steps", 500),
                timestamp=current_time,
                completed_task_count=int(scores.get("completed_task_count", 0)),
                failed_task_count=int(scores.get("failed_task_count", 0)),
                timeout_task_count=int(scores.get("timeout_task_count", 0)),
                actual_roll=scores.get("actual_roll", 0.0),
                actual_pitch=scores.get("actual_pitch", 0.0),
                actual_height=scores.get("actual_height", 0.35),
                target_height=scores.get("target_height", 0.35),
                posture_deviation=scores.get("posture_deviation", 0.0),
                # 难度晋级/降级指标
                terrain_difficulty_level=scores.get("terrain_difficulty_level", 0.0),
                terrain_difficulty_promotions=scores.get("terrain_difficulty_promotions", 0),
                terrain_difficulty_demotions=scores.get("terrain_difficulty_demotions", 0),
                current_difficulty_level=scores.get("current_difficulty_level", 0.0),
                promotion_threshold=scores.get("promotion_threshold", 0.8),
                demotion_threshold=scores.get("demotion_threshold", 0.3),
                performance_history=scores.get("performance_history", []),
            )

            # terrain_walk 任务的速度和距离数据
            episode_score.distance_score = scores.get("distance_score", 0.0)
            episode_score.time_score = scores.get("time_score", 0.0)
            episode_score.energy_score = scores.get("energy_score", 0.0)
            episode_score.velocity_score = scores.get("velocity_score", 0.0)
            episode_score.actual_velocity = scores.get("actual_velocity", 0.0)
            episode_score.target_velocity = scores.get("target_velocity", 0.0)
            episode_score.velocity_deviation = scores.get("velocity_deviation", 0.0)

            # 地形信息
            episode_score.terrain_type = scores.get("terrain_type", "")
            episode_score.terrain_level = scores.get("terrain_level", 0)

            # § 7 任务评估数据：净位移、平均单步能耗、episode 结束方式
            episode_score.net_displacement = scores.get("net_displacement", 0.0)
            episode_score.mechanical_power = scores.get("mechanical_power", 0.0)
            episode_score.episode_end_reason = scores.get("episode_end_reason", "running")

            # 添加到历史记录
            self.episode_data.append(episode_score)
            self.episode_counter += 1
            self.total_episodes += 1

        # 清除缓存（批量处理完所有 env_id 后统一清一次）
        self._clear_cache()

    def _compute_grade_distribution(self, scores: List[float]) -> Dict[str, int]:
        """计算等级分布"""
        grades = {"A": 0, "B": 0, "C": 0, "D": 0}

        for score in scores:
            if score >= 90:
                grades["A"] += 1
            elif score >= 75:
                grades["B"] += 1
            elif score >= 60:
                grades["C"] += 1
            else:
                grades["D"] += 1

        return grades

    def _get_empty_statistics(self) -> Dict[str, Any]:
        """获取空统计数据"""
        return {
            "task_type": self.task_type,
            "window_minutes": 0,
            "episode_count": 0,
            "total_episodes": self.total_episodes,
            "message": "No data available in the specified time window",
        }

    def _clear_cache(self) -> None:
        """清除统计缓存"""
        self.statistics_cache.clear()
        self.last_statistics_time = 0.0

    def reload_config(self, config_path: Optional[str] = None) -> None:
        """重新加载配置文件

        Args:
            config_path: 配置文件路径，None 时使用默认路径
        """
        self.config = ConfigLoader.load_monitor_config(config_path, self.logger)
        self._clear_cache()
        self.logger.info("Monitor config reloaded")

    def export_data(self, filepath: str, format: str = "json") -> None:
        """导出数据到文件

        Args:
            filepath: 导出文件路径
            format: 导出格式 ("json" | "csv")
        """
        if format == "json":
            data = [asdict(episode) for episode in self.episode_data]
            with open(filepath, "w") as f:
                json.dump(data, f, indent=2)
        elif format == "csv":
            import csv

            if not self.episode_data:
                return

            fieldnames = list(asdict(self.episode_data[0]).keys())
            with open(filepath, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for episode in self.episode_data:
                    writer.writerow(asdict(episode))
        else:
            raise ValueError(f"Unsupported export format: {format}")

    def clear_data(self) -> None:
        """清除所有数据"""
        self.episode_data.clear()
        self.statistics_cache.clear()
        self.episode_counter = 0
        self.total_episodes = 0
        self.last_statistics_time = 0.0

    def get_recent_episodes(self, count: int = 10) -> List[EpisodeScore]:
        """获取最近的episode数据

        Args:
            count: 获取的数量

        Returns:
            List[EpisodeScore]: 最近的episode列表
        """
        return list(self.episode_data)[-count:] if self.episode_data else []

    def trigger_minute_report(self) -> None:
        """手动触发一次分钟级上报"""
        if hasattr(self, "minute_reporter"):
            self.minute_reporter.report_now()

    def set_report_callback(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """设置自定义上报回调函数

        Args:
            callback: 上报回调函数
        """
        if hasattr(self, "minute_reporter"):
            self.minute_reporter.report_callback = callback
            self.logger.info("Report callback updated")

    def get_minute_report_status(self) -> Dict[str, Any]:
        """获取分钟级上报状态

        Returns:
            Dict: 上报状态信息
        """
        if not hasattr(self, "minute_reporter"):
            return {"enabled": False, "status": "not_initialized"}

        return {
            "enabled": self.monitoring_config.enabled,
            "running": self.minute_reporter.is_running,
            "interval_seconds": self.monitoring_config.interval_seconds,
            "session_id": self.minute_reporter.session_id,
            "last_report_time": self.minute_reporter.last_report_time,
            "enabled_fields": self.monitoring_config.enabled_fields,
            "config_source": "task_cfg" if self.task_cfg else "toml",
        }
