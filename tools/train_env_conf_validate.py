#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

import os
import toml


# 递归更新配置项
def update_config(target, source):
    """支持动态扩展的配置合并工具"""
    for key, value in source.items():
        # 处理字典类型嵌套配置
        if isinstance(value, dict):
            # 动态创建不存在的子配置对象
            if not hasattr(target, key):
                setattr(target, key, type("DynamicConfig", (), {})())

            # 获取子配置对象并递归处理
            sub_target = getattr(target, key)
            update_config(sub_target, value)
        # 处理普通配置项
        else:
            # 直接设置属性（覆盖已有或新增）
            setattr(target, key, value)


def update_sim_config(target, source):
    """更新模拟器配置
    Args:
        target: 需要更新的配置
        source: 新的配置字典
    """
    for key, value in source.items():
        if hasattr(target, key):  # 安全校验，防止设置不存在的属性
            setattr(target, key, value)


def deep_merge(default_dict, user_dict):
    """
    深度合并两个字典，用户配置覆盖默认配置
    :param default_dict: 默认配置字典
    :param user_dict: 用户配置字典
    :return: 合并后的新字典
    """
    merged = default_dict.copy()
    for key, user_value in user_dict.items():
        default_value = merged.get(key)

        # 处理嵌套字典的递归合并
        if isinstance(user_value, dict) and isinstance(default_value, dict):
            merged[key] = deep_merge(default_value, user_value)
        else:
            merged[key] = user_value
    return merged


def read_usr_conf(usr_conf_file, logger, eval=False):
    """
    Two-layer config loading + validation

    Config priority (from low to high):
    1. Base config (complete default config, tools/conf/base/)
    2. User config (business config, agent_xxx/conf/, overrides base)

    Args:
        usr_conf_file: User config file path (agent_ppo/conf/train_env_conf.toml)
        logger: Logger object
        eval: Whether in eval mode (True=eval, False=train)

    Returns:
        merged_config: Final merged config dictionary
    """
    # Determine mode
    mode = "eval" if eval else "train"

    # 1. Load Base config (global default)
    base_file = f"tools/conf/base/{mode}_env_base.toml"
    if not os.path.exists(base_file):
        logger.error(f"Base config file not found: {base_file}")
        return None

    try:
        with open(base_file, "r", encoding="utf-8") as f:
            config = toml.load(f)
        logger.info(f"[1/2] Loaded Base config: {base_file}")
    except Exception as e:
        logger.error(f"Cannot load Base config file: {base_file}. Error: {e}")
        return None

    # 2. Load and merge user config (user config overrides base)
    if usr_conf_file and os.path.exists(usr_conf_file):
        try:
            with open(usr_conf_file, "r", encoding="utf-8") as f:
                user_config = toml.load(f)

            config = deep_merge(config, user_config)
            logger.info(f"[2/2] Merged User config: {usr_conf_file}")
        except Exception as e:
            logger.error(f"Cannot load user config file: {usr_conf_file}. Error: {e}")
            return None
    elif usr_conf_file:
        logger.warning(f"[2/2] User config file not found, using Base config only: {usr_conf_file}")

    logger.info("Config loading completed! Priority: Base < User")

    return config


def _validate_env_params(conf, is_eval=False):
    """校验 [env] section（合并后完整配置）"""
    env = conf.get("env", {})
    for key in ["num_envs", "max_step", "task"]:
        if key not in env:
            return False, f"[env] Missing required parameter: {key}"

    num_envs = env["num_envs"]
    if type(num_envs) != int:
        return False, "[env] num_envs must be integer type"
    if not (1 <= num_envs <= 4096):
        return False, f"[env] num_envs {num_envs} out of range (1-4096)"

    max_step = env["max_step"]
    if type(max_step) != int:
        return False, "[env] max_step must be integer type"
    if max_step <= 0:
        return False, f"[env] max_step must be greater than 0, current: {max_step}"

    task = env["task"]
    if task not in ("terrain_walk"):
        return False, f"[env] task must be 'terrain_walk', current: '{task}'"

    if is_eval:
        if "save_mp4" not in env:
            return False, "[env] Missing required parameter: save_mp4"
        if not isinstance(env["save_mp4"], bool):
            return False, "[env] save_mp4 must be boolean type (True/False)"

    return True, "OK"


def _validate_terrain_params(conf, is_eval=False):
    """校验 [terrain] section（合并后完整配置）

    训练路径：num_rows / num_cols / terrain_proportions 为必填
    评估路径：num_rows / num_cols 由 terrain_levels / terrain_types 自动推导，
             不再强制；terrain_proportions 也不再使用（列分布由 terrain_types 直接确定）。
             terrain_types 必须为非空的字符串列表，且元素必须是合法地形名
             （ripples / slope / stairs_down / stairs_up / obstacles / plane）。
    """
    t = conf.get("terrain", {})
    # 必填键：训练与评估路径要求不同
    if is_eval:
        required_keys = ["mesh_type", "curriculum", "max_init_terrain_level"]
    else:
        required_keys = [
            "mesh_type",
            "curriculum",
            "max_init_terrain_level",
            "num_rows",
            "num_cols",
            "terrain_proportions",
        ]
    for key in required_keys:
        if key not in t:
            return False, f"[terrain] Missing required parameter: {key}"

    if t["mesh_type"] not in ["trimesh", "plane"]:
        return False, f"[terrain] mesh_type must be 'trimesh' or 'plane', current: '{t['mesh_type']}'"

    if not isinstance(t["curriculum"], bool):
        return False, "[terrain] curriculum must be boolean type (True/False)"

    v = t["max_init_terrain_level"]
    if type(v) != int or not (0 <= v <= 9):
        return False, f"[terrain] max_init_terrain_level must be integer in [0-9], current: {v}"

    # 训练路径：num_rows / num_cols 为正整数
    if not is_eval:
        for key in ["num_rows", "num_cols"]:
            if type(t[key]) != int or t[key] <= 0:
                return False, f"[terrain] {key} must be positive integer"

    # 评估路径：terrain_types 必须为非空字符串列表，元素必须是合法地形名
    if is_eval:
        valid_terrain_names = {"ripples", "slope", "stairs_down", "stairs_up", "obstacles", "plane"}
        tt = t.get("terrain_types")
        if not isinstance(tt, list) or len(tt) == 0:
            return (
                False,
                "[terrain] terrain_types must be a non-empty list of terrain names "
                f"(valid: {sorted(valid_terrain_names)})",
            )
        for name in tt:
            if not isinstance(name, str):
                return False, f"[terrain] terrain_types element {name!r} must be string"
            if name not in valid_terrain_names:
                return (
                    False,
                    f"[terrain] terrain_types element '{name}' is not valid; "
                    f"must be one of {sorted(valid_terrain_names)}",
                )
        # 评估路径不再校验 terrain_proportions（若用户误传则忽略）
        return True, "OK"

    # 训练路径：terrain_proportions 必须为长度 5 的数值数组，sum ≤ 1.0
    proportions = t["terrain_proportions"]
    if not isinstance(proportions, list) or len(proportions) != 5:
        return (
            False,
            "[terrain] terrain_proportions must be array of length 5 "
            "[ripples, slope, stairs_down, stairs_up, obstacles]; "
            "the unspecified remainder (1 - sum) falls into plane terrain",
        )
    for p in proportions:
        if type(p) != int and type(p) != float:
            return False, f"[terrain] terrain_proportions element {p} must be numeric"
        if not (0.0 <= p <= 1.0):
            return False, f"[terrain] terrain_proportions value {p} out of range [0.0, 1.0]"

    total = sum(proportions)
    # length-5 array; unspecified remainder falls into plane terrain (else branch)
    if total - 1.0 > 1e-6:
        return False, f"[terrain] terrain_proportions sum {total:.4f} must be <= 1.0 (remainder is plane)"

    return True, "OK"


def _validate_noise_params(conf):
    """校验 [noise] section（合并后完整配置）"""
    noise = conf.get("noise", {})
    for key in [
        "add_noise",
        "noise_level",
        "dof_pos",
        "dof_vel",
        "lin_vel",
        "ang_vel",
        "gravity",
        "height_measurements",
    ]:
        if key not in noise:
            return False, f"[noise] Missing required parameter: {key}"

    if not isinstance(noise["add_noise"], bool):
        return False, "[noise] add_noise must be boolean type (True/False)"

    for key in ["noise_level", "dof_pos", "dof_vel", "lin_vel", "ang_vel", "gravity", "height_measurements"]:
        if type(noise[key]) != int and type(noise[key]) != float:
            return False, f"[noise] {key} must be numeric type"

    return True, "OK"


def _validate_commands_params(conf):
    """校验 [commands] section（合并后完整配置）"""
    cmd = conf.get("commands", {})
    for key in [
        "curriculum",
        "resampling_time",
        "num_commands",
        "heading_command",
        "max_lin_vel_x_curriculum",
        "ranges",
    ]:
        if key not in cmd:
            return False, f"[commands] Missing required parameter: {key}"

    if not isinstance(cmd["curriculum"], bool):
        return False, "[commands] curriculum must be boolean type (True/False)"
    if not isinstance(cmd["heading_command"], bool):
        return False, "[commands] heading_command must be boolean type (True/False)"

    for key in ["resampling_time", "num_commands", "max_lin_vel_x_curriculum"]:
        if type(cmd[key]) != int and type(cmd[key]) != float:
            return False, f"[commands] {key} must be numeric type"

    ranges = cmd["ranges"]
    for key in ["lin_vel_x", "lin_vel_y", "ang_vel_yaw", "heading"]:
        if key not in ranges:
            return False, f"[commands.ranges] Missing required parameter: {key}"
        v = ranges[key]
        if not isinstance(v, list) or len(v) != 2:
            return False, f"[commands.ranges] {key} must be array of length 2"
        if not isinstance(v[0], (int, float)) or not isinstance(v[1], (int, float)):
            return False, f"[commands.ranges] {key} elements must be numeric type"
        if v[0] > v[1]:
            return False, f"[commands.ranges] {key}: min {v[0]} must be <= max {v[1]}"

    lin_vel_x = ranges["lin_vel_x"]
    if lin_vel_x[0] < -1.8 or lin_vel_x[1] > 1.8:
        return False, f"[commands.ranges] lin_vel_x valid range is [-1.8, 1.8], current: {lin_vel_x}"

    return True, "OK"


def _validate_domain_rand_params(conf):
    """校验 [domain_rand] section（合并后完整配置）"""
    dr = conf.get("domain_rand", {})
    bool_required = [
        "randomize_restitution",
        "randomize_com_pos",
        "randomize_friction",
        "randomize_base_mass",
        "randomize_link_mass",
        "push_robots",
        "randomize_gains",
        "randomize_motor_strength",
        "randomize_action_latency",
    ]
    for key in bool_required:
        if key not in dr:
            return False, f"[domain_rand] Missing required parameter: {key}"
        if not isinstance(dr[key], bool):
            return False, f"[domain_rand] {key} must be boolean type (True/False)"

    for key in ["push_interval_s", "max_push_vel_xy"]:
        if key not in dr:
            return False, f"[domain_rand] Missing required parameter: {key}"
        if type(dr[key]) != int and type(dr[key]) != float:
            return False, f"[domain_rand] {key} must be numeric type"
    if dr["push_interval_s"] < 0:
        return False, f"[domain_rand] push_interval_s must be >= 0"

    array_required = [
        "friction_range",
        "restitution_range",
        "added_mass_range",
        "link_mass_range",
        "com_pos_range",
        "stiffness_multiplier_range",
        "damping_multiplier_range",
        "motor_strength_range",
        "latency_range",
        "resample_commands_range",
    ]
    for key in array_required:
        if key not in dr:
            return False, f"[domain_rand] Missing required parameter: {key}"
        v = dr[key]
        if not isinstance(v, list) or len(v) != 2:
            return False, f"[domain_rand] {key} must be array of length 2"
        for elem in v:
            if type(elem) != int and type(elem) != float:
                return False, f"[domain_rand] {key} elements must be numeric type"
        if v[0] > v[1]:
            return False, f"[domain_rand] {key}: min {v[0]} must be <= max {v[1]}"

    return True, "OK"


def _validate_rewards_params(conf):
    """校验 [rewards] section（合并后完整配置）"""
    r = conf.get("rewards", {})
    if not r:
        return False, "Missing required config section: [rewards]"

    for key in ["tracking_sigma", "max_contact_force"]:
        if key not in r:
            return False, f"[rewards] Missing required parameter: {key}"
        if type(r[key]) != int and type(r[key]) != float:
            return False, f"[rewards] {key} must be numeric type"

    scales = r.get("scales", {})
    if not scales:
        return False, "[rewards] Missing required sub-section: [rewards.scales]"
    required_scales = [
        "termination",
        "tracking_lin_vel",
        "tracking_ang_vel",
        "stand_still",
        "feet_air_time",
        "collision",
        "action_rate",
        "dof_acc",
        "dof_vel",
        "torques",
        "base_height",
        "orientation",
        "ang_vel_xy",
        "lin_vel_z",
    ]
    for key in required_scales:
        if key not in scales:
            return False, f"[rewards.scales] Missing required parameter: {key}"
        if type(scales[key]) != int and type(scales[key]) != float:
            return False, f"[rewards.scales] {key} must be numeric type"

    return True, "OK"


def _validate_init_state_params(conf):
    """校验 [init_state] section（合并后完整配置）"""
    init = conf.get("init_state", {})
    if "pos" not in init:
        return False, "[init_state] Missing required parameter: pos"

    pos = init["pos"]
    if not isinstance(pos, list) or len(pos) != 3:
        return False, "[init_state] pos must be array of length 3 (x, y, z)"
    for v in pos:
        if type(v) != int and type(v) != float:
            return False, "[init_state] pos elements must be numeric type"

    z = pos[2]
    if not (0.30 <= z <= 0.60):
        return False, f"[init_state] pos[2] (z height) {z}m out of valid range [0.30, 0.60]m, recommended: 0.35m"

    return True, "OK"


def check_train_usr_conf(usr_conf):
    """验证训练模式完整配置（base + user 合并后）"""
    if not usr_conf:
        return False, "usr_conf is None"

    for fn in [
        lambda c: _validate_env_params(c, is_eval=False),
        lambda c: _validate_terrain_params(c, is_eval=False),
        _validate_noise_params,
        _validate_commands_params,
        _validate_domain_rand_params,
        _validate_rewards_params,
        _validate_init_state_params,
    ]:
        valid, msg = fn(usr_conf)
        if not valid:
            return False, msg

    return True, "OK"


def check_eval_usr_conf(usr_conf):
    """验证评估模式完整配置（base + user 合并后）"""
    if not usr_conf:
        return False, "usr_conf is None"

    for fn in [
        lambda c: _validate_env_params(c, is_eval=True),
        lambda c: _validate_terrain_params(c, is_eval=True),
        _validate_noise_params,
        _validate_commands_params,
        _validate_domain_rand_params,
        _validate_rewards_params,
        _validate_init_state_params,
    ]:
        valid, msg = fn(usr_conf)
        if not valid:
            return False, msg

    return True, "OK"


def check_usr_conf(usr_conf, is_eval, logger):
    """配置验证统一入口（对 base+user 合并后的完整配置进行校验）"""
    if is_eval:
        return check_eval_usr_conf(usr_conf)
    else:
        return check_train_usr_conf(usr_conf)


# ============================================================================
# Internal helper function: Validate user config (kept for backward compat)
# ============================================================================
def validate_user_config(user_config, global_config, logger):
    """Kept for backward compatibility with tests."""
    return True, ""
