"""
配置验证工具

提供Go2复杂地形行走任务配置的验证功能
"""

from typing import List, Tuple


class ConfigValidator:
    """Go2复杂地形行走任务配置验证器"""

    @staticmethod
    def validate_task_config(cfg) -> Tuple[bool, List[str]]:
        """验证任务配置的完整性和有效性

        Args:
            cfg: 配置对象

        Returns:
            Tuple[bool, List[str]]: (是否有效, 错误信息列表)
        """
        errors = []

        try:
            # 1. 检查基础必需字段
            if not hasattr(cfg.env, "task"):
                errors.append("Missing required field: cfg.env.task")
                return False, errors

            task_type = cfg.env.task

            # 2. 检查任务类型有效性
            # 'sim2real' 为主任务标识；保留 'terrain_walk' 兼容旧配置
            if task_type not in ("terrain_walk", "sim2real"):
                errors.append(f"Unsupported task type: {task_type}. Supported: 'terrain_walk', 'sim2real'.")
                return False, errors

            # 3. 检查环境配置
            env_errors = ConfigValidator._validate_env_config(cfg.env)
            errors.extend(env_errors)

            # 4. 检查地形配置
            terrain_errors = ConfigValidator._validate_terrain_config(cfg.terrain)
            errors.extend(terrain_errors)

            # 5. 检查命令配置
            commands_errors = ConfigValidator._validate_commands_config(cfg.commands)
            errors.extend(commands_errors)

            # 6. 检查评分配置
            if hasattr(cfg, "scoring"):
                scoring_errors = ConfigValidator._validate_scoring_config(cfg.scoring)
                errors.extend(scoring_errors)
            else:
                errors.append("Missing scoring configuration")

            # 7. 检查奖励配置
            rewards_errors = ConfigValidator._validate_rewards_config(cfg.rewards)
            errors.extend(rewards_errors)

            return len(errors) == 0, errors

        except Exception as e:
            errors.append(f"Configuration validation failed with exception: {str(e)}")
            return False, errors

    @staticmethod
    def _validate_env_config(env_cfg) -> List[str]:
        """验证环境配置"""
        errors = []

        # 检查必需字段
        required_fields = ["num_envs", "episode_length_s", "task"]
        for field in required_fields:
            if not hasattr(env_cfg, field):
                errors.append(f"Missing env config field: {field}")

        # 检查数值范围
        if hasattr(env_cfg, "num_envs"):
            if env_cfg.num_envs <= 0:
                errors.append("num_envs must be positive")

        if hasattr(env_cfg, "episode_length_s"):
            if env_cfg.episode_length_s <= 0:
                errors.append("episode_length_s must be positive")

        if hasattr(env_cfg, "max_step"):
            value = env_cfg.max_step
            if not isinstance(value, int) or value <= 0:
                errors.append(f"max_step must be positive integer, got {value}")

        # 评分 / 监控开关类型校验
        for flag in ("enable_scoring", "enable_monitoring"):
            if hasattr(env_cfg, flag):
                value = getattr(env_cfg, flag)
                if not isinstance(value, bool):
                    errors.append(f"{flag} must be boolean, got {type(value).__name__}")

        return errors

    @staticmethod
    def _validate_terrain_config(terrain_cfg) -> List[str]:
        """验证地形配置"""
        errors = []

        if hasattr(terrain_cfg, "mesh_type"):
            if terrain_cfg.mesh_type not in ["trimesh", "plane", "none"]:
                errors.append(
                    f"Unsupported mesh_type: {terrain_cfg.mesh_type}. " "Supported: 'trimesh', 'plane', 'none'."
                )

        if hasattr(terrain_cfg, "static_friction"):
            if terrain_cfg.static_friction <= 0:
                errors.append("static_friction must be positive")

        if hasattr(terrain_cfg, "dynamic_friction"):
            if terrain_cfg.dynamic_friction <= 0:
                errors.append("dynamic_friction must be positive")

        # terrain_proportions 必须是长度 5 的数组
        # [ripples, slope, stairs_down, stairs_up, obstacles]；剩余 (1 - sum) 归 plane
        if hasattr(terrain_cfg, "terrain_proportions"):
            proportions = terrain_cfg.terrain_proportions
            if not isinstance(proportions, (list, tuple)):
                errors.append("terrain_proportions must be a list")
            elif len(proportions) != 5:
                errors.append(
                    f"terrain_proportions must be array of length 5 "
                    f"[ripples, slope, stairs_down, stairs_up, obstacles]; "
                    f"got length {len(proportions)}. Remainder (1 - sum) falls into plane terrain."
                )
            else:
                for p in proportions:
                    if not isinstance(p, (int, float)):
                        errors.append(f"terrain_proportions element {p} must be numeric")
                    elif not (0.0 <= p <= 1.0):
                        errors.append(f"terrain_proportions value {p} out of range [0.0, 1.0]")
                try:
                    total = sum(float(p) for p in proportions)
                    if total - 1.0 > 1e-6:
                        errors.append(f"terrain_proportions sum {total:.4f} must be <= 1.0 (remainder is plane)")
                except (TypeError, ValueError):
                    pass

        # Curriculum 晋级/降级阈值校验（默认 0.8 / 0.2）
        for thr_name in ("move_up_threshold", "move_down_threshold"):
            if hasattr(terrain_cfg, thr_name):
                value = getattr(terrain_cfg, thr_name)
                if not isinstance(value, (int, float)):
                    errors.append(f"{thr_name} must be numeric, got {type(value).__name__}")
                elif not (0.0 <= value <= 1.0):
                    errors.append(f"{thr_name} must be in [0, 1], got {value}")

        # terrain_length 取值范围校验（支持默认 4~8 m）
        # 硬下限 2.0 m：terrain.py add_terrain_to_map 里硬编码
        #   env_length/2 ± 1 采样 env_origin_z；length<2 切片会空崩溃。
        # 软下限 4.0 m：trimesh platform_size=3.0；length<3.5 会冲突。
        # 软上限 8.0 m：默认值；更大仅占更多 heightfield 内存，不影响功能。
        # 为保持向后兼容，软警告不阻止运行，只通过 errors 列表上报。
        if hasattr(terrain_cfg, "terrain_length"):
            value = terrain_cfg.terrain_length
            if not isinstance(value, (int, float)):
                t_name = type(value).__name__
                errors.append(f"terrain_length must be numeric, got {t_name}")
            elif value < 2.0:
                # 硬下限：会直接导致 terrain.py 切片/np.max 报错
                errors.append(
                    f"terrain_length {value} < 2.0 (hard lower bound); "
                    f"terrain.py samples env_origin_z in "
                    f"env_length/2 ± 1m window and will raise. "
                    f"Supported range: [4.0, 8.0]."
                )
            elif not (4.0 <= value <= 8.0):
                # 软范围：默认支持 4~8 m，越界仅给出警告
                errors.append(
                    f"terrain_length {value} outside supported "
                    f"default range [4.0, 8.0]; trimesh "
                    f"platform_size=3.0 may conflict when "
                    f"length < 3.5. Proceed with caution."
                )

        # terrain_width 取值范围校验（与 terrain_length 同步支持 4~8 m）
        if hasattr(terrain_cfg, "terrain_width"):
            value = terrain_cfg.terrain_width
            if not isinstance(value, (int, float)):
                t_name = type(value).__name__
                errors.append(f"terrain_width must be numeric, got {t_name}")
            elif value < 2.0:
                errors.append(
                    f"terrain_width {value} < 2.0 (hard lower bound); "
                    f"terrain.py samples env_origin_z in "
                    f"env_width/2 ± 1m window and will raise. "
                    f"Supported range: [4.0, 8.0]."
                )
            elif not (4.0 <= value <= 8.0):
                errors.append(
                    f"terrain_width {value} outside supported "
                    f"default range [4.0, 8.0]; trimesh "
                    f"platform_size=3.0 may conflict when "
                    f"width < 3.5. Proceed with caution."
                )

        # ⚠️ 硬约束：terrain_length 必须等于 terrain_width
        # 原因：isaac_env/terrain.py 里 SubTerrain 创建时 width 和 length 均
        #       使用 self.width_per_env_pixels（legged_gym 上游遗留问题），
        #       即子地形始终生成为正方形；但 add_terrain_to_map 的切片槽位
        #       使用 length_per_env_pixels × width_per_env_pixels。
        #       若两者不等，height_field_raw[start_x:end_x, start_y:end_y]
        #       = terrain.height_field_raw 会 shape mismatch 直接崩溃。
        if hasattr(terrain_cfg, "terrain_length") and hasattr(terrain_cfg, "terrain_width"):
            t_len = terrain_cfg.terrain_length
            t_wid = terrain_cfg.terrain_width
            if isinstance(t_len, (int, float)) and isinstance(t_wid, (int, float)):
                if abs(float(t_len) - float(t_wid)) > 1e-6:
                    errors.append(
                        f"terrain_length ({t_len}) must equal terrain_width ({t_wid}); "
                        f"isaac_env/terrain.py creates SubTerrain as square using "
                        f"width_per_env_pixels for both dims, so length != width will "
                        f"cause add_terrain_to_map slice shape mismatch. "
                        f"Please keep terrain_length == terrain_width."
                    )

        return errors

    @staticmethod
    def _validate_commands_config(commands_cfg) -> List[str]:
        """验证命令配置"""
        errors = []

        if not hasattr(commands_cfg, "ranges"):
            errors.append("Missing commands.ranges configuration")
            return errors

        ranges = commands_cfg.ranges

        # 检查速度范围配置
        if not hasattr(ranges, "lin_vel_x"):
            errors.append("Missing lin_vel_x range in commands")
        else:
            lin_vel_x = ranges.lin_vel_x
            if len(lin_vel_x) != 2:
                errors.append("lin_vel_x range must have exactly 2 values [min, max]")
            elif lin_vel_x[0] > lin_vel_x[1]:
                errors.append("lin_vel_x range: min must be <= max")

        return errors

    @staticmethod
    def _validate_scoring_config(scoring_cfg) -> List[str]:
        """验证评分配置

        总分 = 前进距离分数 × 0.4 + 时间分数 × 0.2 + 能耗分数 × 0.2 + 姿态分数 × 0.2
        - 前进距离分数：基于累积正向位移与 L_terrain
        - 时间分数：仅走穿地形时给分
        - 能耗分数：100 × exp(-energy_k × 平均单步机械功率)
        - 姿态分数：100 × exp(-posture_k × 平均 |roll|+|pitch|)
        """
        errors = []

        # 通用评分参数
        common_params = ["target_height", "posture_k", "energy_k"]
        for param in common_params:
            if not hasattr(scoring_cfg, param):
                errors.append(f"Missing scoring parameter: {param}")
            else:
                value = getattr(scoring_cfg, param)
                if not isinstance(value, (int, float)):
                    errors.append(f"Scoring parameter {param} must be numeric, got {type(value).__name__}")
                elif value <= 0:
                    errors.append(f"Scoring parameter {param} must be positive, got {value}")

        # 四项评分权重
        weight_params = ["distance_weight", "time_weight", "energy_weight", "posture_weight"]
        for param in weight_params:
            if not hasattr(scoring_cfg, param):
                errors.append(f"Missing scoring parameter: {param}")
            else:
                value = getattr(scoring_cfg, param)
                if not isinstance(value, (int, float)):
                    errors.append(f"Weight {param} must be numeric, got {type(value).__name__}")
                elif not (0.0 <= value <= 1.0):
                    errors.append(f"Weight {param} must be in [0, 1], got {value}")

        # 检查权重和：distance + time + energy + posture == 1.0
        if all(hasattr(scoring_cfg, p) for p in weight_params):
            try:
                total_weight = sum(float(getattr(scoring_cfg, p)) for p in weight_params)
                if abs(total_weight - 1.0) > 1e-6:
                    errors.append(
                        f"Scoring weights (distance+time+energy+posture) must sum to 1.0, got {total_weight:.4f}"
                    )
            except (TypeError, ValueError):
                # 已在上面的单项校验中报告了类型错误
                pass

        # tracking_sigma 为可选字段（总分不再包含 velocity_score；
        # 但 _get_env_data 仍会导出该值以便兼容旧评分器/诊断用途）
        if hasattr(scoring_cfg, "tracking_sigma"):
            value = getattr(scoring_cfg, "tracking_sigma")
            if not isinstance(value, (int, float)) or value <= 0:
                errors.append(f"tracking_sigma must be positive when provided, got {value}")

        return errors

    @staticmethod
    def _validate_rewards_config(rewards_cfg) -> List[str]:
        """验证奖励配置（Go2 站立高度约 0.35m）"""
        errors = []

        if hasattr(rewards_cfg, "base_height_target"):
            value = rewards_cfg.base_height_target
            if not isinstance(value, (int, float)):
                errors.append(f"base_height_target must be numeric, got {type(value).__name__}")
            elif value <= 0:
                errors.append("base_height_target must be positive")
            elif not (0.2 <= value <= 0.5):
                # Go2 standing height ~0.35m; warn if far outside sensible range
                errors.append(
                    f"base_height_target {value} out of reasonable range [0.2, 0.5] for Go2 (standing height ~0.35m)"
                )

        return errors

    @staticmethod
    def print_validation_report(cfg, verbose: bool = True) -> bool:
        """打印配置验证报告

        Args:
            cfg: 配置对象
            verbose: 是否显示详细信息

        Returns:
            bool: 配置是否有效
        """
        is_valid, errors = ConfigValidator.validate_task_config(cfg)

        task_type = getattr(cfg.env, "task", "unknown")

        if verbose:
            print(f"\n=== Go2 Task Config Validation (task={task_type}) ===")
            print(f"Status: {'VALID' if is_valid else 'INVALID'}")

            if errors:
                print(f"\nIssues Found ({len(errors)}):")
                for i, error in enumerate(errors, 1):
                    print(f"  {i}. {error}")
            else:
                print("\nNo issues found!")

        return is_valid
