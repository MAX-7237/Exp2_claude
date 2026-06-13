"""
每分钟数据上报器

支持两种配置模式：
1. MonitoringConfig（从task_cfg读取，推荐）
2. MinuteReportConfig（从TOML读取，兼容）
"""

import os
from typing import Dict, List, Any, Optional, Callable, TYPE_CHECKING
import time
import numpy as np
import json
import threading
import uuid
from common_python.monitor.monitor_manager import get_monitor_proxy
from tools.utils import load_env_keys_from_monitor_config


if TYPE_CHECKING:
    from .monitor import Monitor


class MinuteReporter:
    """每分钟数据上报器

    支持两种配置模式：
    1. MonitoringConfig（从task_cfg读取，推荐）
    2. MinuteReportConfig（从TOML读取，兼容）
    """

    def __init__(
        self,
        monitor: "Monitor",
        config: Optional[Any] = None,
        monitoring_config: Optional[Any] = None,
        report_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        logger=None,
    ):
        """初始化上报器

        Args:
            monitor: Monitor实例
            config: TOML上报配置（兼容模式）
            monitoring_config: 任务监控配置（推荐）
            report_callback: 上报回调函数，默认调用get_monitor_proxy().put_data
            logger: 日志句柄
        """
        from .monitor import MinuteReportConfig, MonitoringConfig

        self.monitor = monitor
        self.logger = logger
        self.config = config or MinuteReportConfig.default()
        self.monitoring_config = monitoring_config or MonitoringConfig.default()
        self.report_callback = report_callback or self._default_report_callback
        self.timer: Optional[threading.Timer] = None
        self.session_id = str(uuid.uuid4())
        self.last_report_time = time.time()
        self.is_running = False

        self.logger.info(f"MinuteReporter initialized with session_id: {self.session_id}")

    def _get_enabled(self) -> bool:
        """获取是否启用上报"""
        if self.monitoring_config:
            return self.monitoring_config.enabled
        return self.config.enabled

    def _get_interval(self) -> int:
        """获取上报间隔（秒）"""
        if self.monitoring_config:
            return self.monitoring_config.interval_seconds
        return self.config.interval_seconds

    def _get_enabled_fields(self) -> List[str]:
        """获取启用的上报字段

        加载优先级：
          1. 从 yaml（tools/conf/monitor_default.yaml）读取 env / terrain_* 组的 metrics_name
             —— 远端容器的常规路径，全量驱动所有面板上报
          2. yaml 为空或加载失败时，回退到 monitoring_config.enabled_fields（来自 task_cfg）
          3. 都为空返回空 list，_add_terrain_split_fields 会按"全部上报"语义工作，
             而 _add_fields_from_episodes 会早 return 跳过 per-field 均值上报

        这样做保证监控配置失效时的最大韧性，避免 learner 正常但看板全空。
        """
        try:
            keys = load_env_keys_from_monitor_config()
        except Exception as e:
            if self.logger is not None:
                self.logger.warning(
                    f"[MinuteReporter] load_env_keys_from_monitor_config failed: {e}, "
                    f"fallback to monitoring_config.enabled_fields"
                )
            keys = []

        if not keys and self.monitoring_config is not None:
            keys = list(getattr(self.monitoring_config, "enabled_fields", []) or [])

        return keys

    def start(self) -> None:
        """启动定时上报"""
        if not self._get_enabled():
            self.logger.info("MinuteReporter disabled in config")
            return

        if self.is_running:
            self.logger.warning("MinuteReporter already running")
            return

        self.is_running = True
        self.last_report_time = time.time()
        self._schedule_next_report()
        self.logger.info(f"MinuteReporter started with interval: {self._get_interval()}s")

    def stop(self) -> None:
        """停止定时上报"""
        self.is_running = False
        if self.timer:
            self.timer.cancel()
            self.timer = None
        self.logger.info("MinuteReporter stopped")

    def report_now(self) -> None:
        """立即执行一次上报"""
        try:
            current_time = time.time()
            window_seconds = current_time - self.last_report_time

            monitor_data = self._build_monitor_data(window_seconds)

            if monitor_data:
                self.report_callback(monitor_data)
                episode_cnt = monitor_data.get("episode_cnt", 0)
                self.logger.info(f"Minute report sent: episode_cnt={episode_cnt}")
            else:
                self.logger.debug("No data to report in current window")

            self.last_report_time = current_time

        except Exception as e:
            self.logger.error(f"Error in minute report: {e}")

    def _schedule_next_report(self) -> None:
        """调度下一次上报"""
        if not self.is_running:
            return

        self.timer = threading.Timer(self._get_interval(), self._report_task)
        self.timer.daemon = True
        self.timer.start()

    def _report_task(self) -> None:
        """上报任务"""
        try:
            self.report_now()
        finally:
            self._schedule_next_report()

    def _build_monitor_data(self, window_seconds: float) -> Optional[Dict[str, Any]]:
        """构建扁平化监控上报数据

        Args:
            window_seconds: 统计时间窗口（秒）

        Returns:
            Dict: 扁平化的监控数据，字段由配置驱动
        """
        if not self.monitor.episode_data:
            return None

        current_time = time.time()
        cutoff_time = current_time - window_seconds

        episodes = [episode for episode in self.monitor.episode_data if episode.timestamp >= cutoff_time]

        if not episodes:
            return None

        enabled_fields = self._get_enabled_fields()
        monitor_data: Dict[str, Any] = {}

        # 基础统计字段：无条件写入，不受 enabled_fields 控制
        # episode_cnt: 累计训练 episode 总数（单调递增）
        # episode_cnt_window: 本分钟窗口内的 episode 数
        monitor_data["episode_cnt"] = self.monitor.total_episodes
        monitor_data["episode_cnt_window"] = len(episodes)
        monitor_data["total_cost_time"] = window_seconds

        # 根据 enabled_fields 从 episodes 中提取字段
        self._add_fields_from_episodes(episodes, enabled_fields, monitor_data)

        # 按地形拆分统计
        self._add_terrain_split_fields(episodes, enabled_fields, monitor_data)

        return monitor_data

    def _add_fields_from_episodes(self, episodes: List, enabled_fields: List[str], data: Dict[str, Any]) -> None:
        """根据 enabled_fields 直接从 episodes 中获取字段值并计算平均值"""
        if not enabled_fields:
            return

        for field_name in enabled_fields:
            # 跳过已处理的基础字段
            if field_name in ("episode_cnt", "total_cost_time"):
                continue

            if field_name == "episode_count":
                data[field_name] = len(episodes)
                continue

            if field_name == "total_episodes":
                data[field_name] = self.monitor.total_episodes
                continue

            # 处理等级分布字段（需要特殊计算）
            if field_name in ("grade_a_cnt", "grade_b_cnt", "grade_c_cnt", "grade_d_cnt"):
                self._add_grade_field(episodes, field_name, data)
                continue

            if field_name.endswith("_count"):
                values = [getattr(ep, field_name, None) for ep in episodes]
                values = [v for v in values if v is not None]
                if values:
                    data[field_name] = int(np.sum(values))
                continue

            # 对于 _avg 后缀的字段，去掉后缀获取属性名
            if field_name.endswith("_avg"):
                attr_name = field_name[:-4]  # 移除 "_avg"
            else:
                attr_name = field_name

            # 从 episodes 中获取属性值
            values = [getattr(ep, attr_name, None) for ep in episodes]
            values = [v for v in values if v is not None]
            if values:
                # 特殊处理难度相关字段
                if field_name in [
                    "terrain_difficulty_level",
                    "current_difficulty_level",
                    "promotion_threshold",
                    "demotion_threshold",
                ]:
                    data[field_name] = float(np.mean(values))
                elif field_name in ["terrain_difficulty_promotions", "terrain_difficulty_demotions"]:
                    data[field_name] = int(np.sum(values))
                elif field_name == "performance_history":
                    # 合并所有性能历史记录并计算统计信息
                    all_performances = []
                    for history in values:
                        if isinstance(history, list):
                            all_performances.extend(history)

                    if all_performances:
                        data["performance_history_avg"] = float(np.mean(all_performances))
                        data["performance_history_std"] = float(np.std(all_performances))
                        data["performance_history_min"] = float(np.min(all_performances))
                        data["performance_history_max"] = float(np.max(all_performances))
                        data["performance_history_count"] = len(all_performances)
                else:
                    data[field_name] = float(np.mean(values))

    def _add_grade_field(self, episodes: List, field_name: str, data: Dict[str, Any]) -> None:
        """添加单个等级分布字段"""
        grade_map = {"grade_a_cnt": 90, "grade_b_cnt": 75, "grade_c_cnt": 60, "grade_d_cnt": 0}
        thresholds = {
            "grade_a_cnt": (90, float("inf")),
            "grade_b_cnt": (75, 90),
            "grade_c_cnt": (60, 75),
            "grade_d_cnt": (0, 60),
        }

        if field_name not in thresholds:
            return

        low, high = thresholds[field_name]
        count = sum(1 for ep in episodes if low <= ep.total_score < high)
        data[field_name] = count

    def _default_report_callback(self, data: Dict[str, Any]) -> None:
        """默认上报回调函数 - 调用 get_monitor_proxy().put_data()

        注意：在 spawn 模式的子进程中，需要传递配置文件路径
        """
        try:
            # spawn 模式下需要传递配置信息给 MonitorProxy
            # In spawn mode, MonitorProxy needs config info
            config_file = "kaiwudrl/conf/kaiwudrl/aisrv.toml"
            monitor_proxy = get_monitor_proxy(file_path=config_file, section="aisrv")
            monitor_proxy.put_data({os.getpid(): data})
            self.logger.info(f"Monitor data reported: episode_cnt={data.get('episode_cnt', 0)}")
        except ImportError:
            self.logger.warning("common_python.monitor not available, skipping report")
            self.logger.debug(f"Mock report data: {json.dumps(data, indent=2)}")
        except Exception as e:
            self.logger.error(f"Failed to report monitor data: {e}")

    def _add_terrain_split_fields(self, episodes: List, enabled_fields: List[str], data: Dict[str, Any]) -> None:
        """按地形类型和难度级别聚合统计指标

        生成的 key 格式：
            completed_count_{terrain}_level{N}
            abnormal_count_{terrain}_level{N}
            timeout_count_{terrain}_level{N}
            total_score_{terrain}_level{N}
            distance_score_{terrain}_level{N}
            time_score_{terrain}_level{N}
            energy_score_{terrain}_level{N}
            pose_score_{terrain}_level{N}
            step_{terrain}_level{N}
        """
        from collections import defaultdict

        # 按 (terrain_type, terrain_level) 分组
        groups = defaultdict(list)
        for ep in episodes:
            if ep.terrain_type:
                groups[(ep.terrain_type, ep.terrain_level)].append(ep)

        for (terrain, level), eps in groups.items():
            suffix = f"{terrain}_level{level}"

            # 完成/失败/超时数量（求和）
            key = f"completed_count_{suffix}"
            if not enabled_fields or key in enabled_fields:
                data[key] = sum(ep.completed_task_count for ep in eps)

            key = f"abnormal_count_{suffix}"
            if not enabled_fields or key in enabled_fields:
                data[key] = sum(ep.failed_task_count for ep in eps)

            key = f"timeout_count_{suffix}"
            if not enabled_fields or key in enabled_fields:
                data[key] = sum(ep.timeout_task_count for ep in eps)

            # 总分（均值）
            key = f"total_score_{suffix}"
            if not enabled_fields or key in enabled_fields:
                data[key] = float(np.mean([ep.total_score for ep in eps]))

            # 前进距离分数（均值）
            key = f"distance_score_{suffix}"
            if not enabled_fields or key in enabled_fields:
                vals = [ep.distance_score for ep in eps if ep.distance_score is not None]
                data[key] = float(np.mean(vals)) if vals else 0.0

            # 速度跟踪分数（均值）
            key = f"velocity_score_{suffix}"
            if not enabled_fields or key in enabled_fields:
                vals = [ep.velocity_score for ep in eps if ep.velocity_score is not None]
                data[key] = float(np.mean(vals)) if vals else 0.0

            # 时间分数（均值）
            key = f"time_score_{suffix}"
            if not enabled_fields or key in enabled_fields:
                vals = [ep.time_score for ep in eps if ep.time_score is not None]
                data[key] = float(np.mean(vals)) if vals else 0.0

            # 能耗分数（均值）
            key = f"energy_score_{suffix}"
            if not enabled_fields or key in enabled_fields:
                vals = [ep.energy_score for ep in eps if ep.energy_score is not None]
                data[key] = float(np.mean(vals)) if vals else 0.0

            # 姿态分数（均值）
            key = f"pose_score_{suffix}"
            if not enabled_fields or key in enabled_fields:
                data[key] = float(np.mean([ep.pose_score for ep in eps]))

            # 完成步数（均值）
            key = f"step_{suffix}"
            if not enabled_fields or key in enabled_fields:
                data[key] = float(np.mean([ep.survival_steps for ep in eps]))
