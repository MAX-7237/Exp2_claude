#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

import os
import shutil
import cv2
import math
from collections import defaultdict
import yaml
import re


def load_env_keys_from_monitor_config(monitor_config_path="/root/tools/conf/monitor_default.yaml"):
    """
    从monitor配置文件中读取env_keys
    从env组和所有terrain_开头的地形组中提取所有metrics_name，去掉kaiwu_前缀和{}后缀

    Args:
        monitor_config_path (str): monitor配置文件路径，默认为 "/root/tools/conf/monitor_default.yaml"

    Returns:
        list: envkeys列表，例如 ["completed_task_count", "total_score_avg", "completed_count_ripples_level0", ...]

    Example:
        >>> env_keys = load_env_keys_from_monitor_config()
        >>> print(env_keys[:3])
        ['completed_task_count', 'failed_task_count', 'timeout_task_count']
    """
    env_keys = []
    try:
        with open(monitor_config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        if config and "groups" in config:
            for group in config["groups"]:
                group_name_en = group.get("group_name_en", "")
                # 匹配 env 组和所有 terrain_ 开头的地形组
                if group_name_en == "env" or group_name_en.startswith("terrain_"):
                    panels = group.get("panels", [])
                    for panel in panels:
                        metrics = panel.get("metrics", [])
                        for metric in metrics:
                            metrics_name = metric.get("metrics_name", "")
                            if metrics_name:
                                # 从expr中提取metrics名称（去掉kaiwu_前缀和{}）
                                expr = metric.get("expr", "")
                                # 使用正则提取kaiwu_xxx{}中的xxx部分
                                match = re.search(r"kaiwu_(\w+)\{", expr)
                                if match:
                                    key = match.group(1)
                                    if key not in env_keys:
                                        env_keys.append(key)
    except Exception as e:
        print(f"Failed to load env_keys from {monitor_config_path}: {e}")

    return env_keys


def load_reward_keys_from_monitor_config(monitor_config_path="/root/tools/conf/monitor_default.yaml"):
    """
    从monitor配置文件中读取reward_keys
    从env_reward组中提取所有metrics_name，去掉kaiwu_前缀和{}后缀

    Args:
        monitor_config_path (str): monitor配置文件路径，默认为 "/root/tools/conf/monitor_default.yaml"

    Returns:
        list: reward_keys列表，例如 ["rew_base_height", "rew_orientation", ...]

    Example:
        >>> reward_keys = load_reward_keys_from_monitor_config()
        >>> print(reward_keys)
        ['rew_base_height', 'rew_orientation', 'rew_lin_vel_z', 'rew_ang_vel_xy', 'rew_torques', 'rew_action_rate']
    """
    reward_keys = []
    try:
        with open(monitor_config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        if config and "groups" in config:
            for group in config["groups"]:
                # 查找env_reward组
                if group.get("group_name_en") == "reward":
                    panels = group.get("panels", [])
                    for panel in panels:
                        metrics = panel.get("metrics", [])
                        for metric in metrics:
                            metrics_name = metric.get("metrics_name", "")
                            if metrics_name and metrics_name != "episode_reward":
                                # 从expr中提取metrics名称（去掉kaiwu_前缀和{}）
                                expr = metric.get("expr", "")
                                # 使用正则提取kaiwu_xxx{}中的xxx部分
                                match = re.search(r"kaiwu_(\w+)\{", expr)
                                if match:
                                    key = match.group(1)
                                    if key not in reward_keys:
                                        reward_keys.append(key)
                    break
    except Exception as e:
        print(f"Failed to load reward_keys from {monitor_config_path}: {e}")

    return reward_keys


def img2mp4(input_folder, output_file, fps=5):
    """保存视频文件
    Args:
        input_folder: 图片存放目录
        output_file: 输出视频文件名
        fps: 帧率，默认 5。该默认值对应 base_env 当前抓帧配置下的 1× 真实速度：
             policy_dt = sim.dt(0.005) * decimation(4) = 0.02 s
             frame_dt  = capture_interval(10) * policy_dt = 0.2 s
             fps       = 1 / frame_dt = 5
             调用方 (base_env.py) 会基于实际配置反推 fps 并显式传入；
             这里的默认值仅作为脱离调用方时的兜底值。
    """

    # 获取排序后的图片文件列表（确保文件名按顺序排列）
    img_files = sorted([f for f in os.listdir(input_folder) if f.endswith((".png", ".jpg"))])
    if len(img_files) == 0:
        return False

    # 使用固定 fps（由调用方按 capture_interval/policy_dt 反推为真实速度），
    # 保证视频播放速度恒等于仿真物理速度（1× real-time），不随图片数量变化。
    # 图片数量只影响视频总时长，机器狗在画面中的步频与真实仿真完全一致。
    # 历史 bug 1：曾按 fps = total_image_files_count / video_duration 反推帧率，
    #   导致"训练成功（图片多）→ 视频快进""训练失败（图片少）→ 视频慢放"，
    #   给评估者造成"图多快、图少慢"的错觉，已修复。
    # 历史 bug 2：曾使用固定 fps=30，与抓帧间隔（每 0.2s 仿真才抓一帧）严重不匹配，
    #   导致视频以 6× 倍速快进，机器狗看起来在狂奔，已修复为真实速度 fps=5。
    # Fixed fps (computed by caller from capture_interval & policy_dt) keeps playback
    # at 1× real-time regardless of frame count. Two historical bugs fixed:
    #   1) deriving fps from frame_count/duration → quality-dependent speed illusion;
    #   2) hard-coded fps=30 mismatched the 0.2s-per-frame capture cadence and made
    #      every video look 6× fast-forwarded. Now fps == 1 / (capture_interval * policy_dt).

    # 视频最长时长上限（秒）：作为"文件体积 / 评审耐心"的安全网兜底。
    # 1× 真实速度下，跑满 max_step=1000 的成功回合：
    #   总帧数 = 1000 / capture_interval(10) = 100 帧；时长 = 100 / 5fps = 20 秒
    # 故 MAX_DURATION=30s 留有余量，正常评估不会触发下采样路径；
    # 仅当未来 max_step / capture_interval / fps 被调到使图片数超过 MAX_DURATION*fps
    # 时，才通过均匀下采样把帧数降下来，保证时长 ≤ MAX_DURATION，文件体积可控。
    # 均匀下采样在各视频里引入的"速度偏差"只取决于"超出多少"，而不是"训练好坏"，
    # 因此不会回退到历史 bug 的"图多快、图少慢"现象。
    # Hard cap on video duration (seconds) as a size/attention-span safety net.
    # At 1× real-time, a full 1000-step success episode yields 100 frames / 20s,
    # well below MAX_DURATION=30s, so the downsample branch stays inert in practice.
    # It only activates if future configs push frame counts above MAX_DURATION*fps,
    # and the uniform downsample keeps playback speed independent of train quality.
    MAX_DURATION = 30
    max_frames = int(MAX_DURATION * fps)
    if len(img_files) > max_frames:
        # 均匀下采样：等距抽取 max_frames 张图，保持动作的整体节奏与首尾完整性。
        # Uniformly downsample to max_frames to preserve overall motion rhythm.
        step = len(img_files) / max_frames
        img_files = [img_files[int(i * step)] for i in range(max_frames)]

    # 输出分辨率固定为 1920×1080，与 base_env.py 中 camera_props.width/height 对齐。
    # 历史教训：曾尝试"从首帧探测尺寸并跳过 cv2.resize"作为性能优化，但该路径下若首帧
    # 通道数/尺寸与 VideoWriter 初始化期望不一致，会导致 write() 静默失败，产物是几 KB
    # 的坏 mp4。这里保留硬编码尺寸以保证鲁棒性，同时仅在尺寸不一致时才走 resize 分支，
    # 兼顾性能与稳定性（抓帧相机输出已是 1920×1080，正常路径下零 resize 开销）。
    output_size = (1920, 1080)

    # 通用兼容性写法：优先尝试 H.264，如果没有则使用 mp4v；由于切到 H.264 需要重新编译
    # OpenCV，故本次暂时按 mp4v 处理。
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(output_file, fourcc, fps, output_size)

    # 逐帧处理图片
    for img_name in img_files:
        img_path = os.path.join(input_folder, img_name)

        # 读取图片（cv2.imread 默认返回 BGR 3 通道，自动丢弃 PNG 的 alpha 通道）
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"警告：无法读取图片 {img_path}")
            continue

        # 仅当尺寸不一致时才 resize（兼容历史 run 或未来相机分辨率变更）
        if frame.shape[1] != output_size[0] or frame.shape[0] != output_size[1]:
            frame = cv2.resize(frame, output_size)

        # 写入视频帧
        video_writer.write(frame)

    # 释放资源
    video_writer.release()

    return True


def ensure_empty_directory(path):
    """
    创建目录
    """

    # 检查路径是否存在
    if os.path.exists(path):
        # 确认是否为目录
        if not os.path.isdir(path):
            raise NotADirectoryError(f"路径 {path} 是文件而非目录")
        # 清空目录内容
        for entry in os.listdir(path):
            entry_path = os.path.join(path, entry)
            if os.path.isfile(entry_path) or os.path.islink(entry_path):
                os.remove(entry_path)  # 删除文件或符号链接
            else:
                shutil.rmtree(entry_path)  # 删除子目录
    else:
        # 创建目录（包括父目录）
        os.makedirs(path, exist_ok=True)


# 常量定义
SUCCESS_WEIGHT = 500
SPEED_WEIGHT = 300
STABILITY_WEIGHT = 200

# 地形ID和类型的映射（与 terrain.py make_terrain 的 6 种地形对应）
# terrain_proportions 数组索引 0-4 对应前5种地形，超出 proportions[4] 的全部为 plane（原为 pit，已强制 depth=0 视为平地）
# index 2 对应 stairs_up（step_height 取负 → pyramid_stairs_terrain 生成"倒金字塔/碗形"，
#   机器狗起点位于碗底，向四周走是上台阶 → stairs_up）
# index 3 对应 stairs_down（step_height 取正 → pyramid_stairs_terrain 生成"金字塔/塔形"，
#   机器狗起点位于塔顶，向四周走是下台阶 → stairs_down）
# 命名与 legged_robot_locomotion_control / ETH 开源 legged_gym 保持一致
terrain_name_map = {
    0: "ripples",
    1: "slope",
    2: "stairs_up",
    3: "stairs_down",
    4: "obstacles",
    5: "plane",
}


def sigmoid(x):
    return 2 / (1 + math.exp(-x)) - 1


def calculate_scores(success, velocity, stability, count):
    """
    计算分数
    """

    # 增加 NaN 和 Inf 的安全处理
    if (
        count == 0
        or any(math.isnan(x) for x in [success, velocity, stability, count])
        or any(math.isinf(x) for x in [success, velocity, stability, count])
    ):
        return (0.0, 0.0, 0.0, 0.0)

    # 总得分 = 终点 * 500 + sigmoid(速度) * 300 + exp(稳定性*1000) * 200
    success_score = (success / count) * SUCCESS_WEIGHT

    # 注意特别处理下0的情况
    avg_velocity = velocity / count
    speed_score = sigmoid(avg_velocity) * SPEED_WEIGHT
    avg_stability = stability / count
    if avg_stability == 0:
        stability_score = 0
    else:
        stability_score = math.exp(avg_stability * 1000) * STABILITY_WEIGHT

    return (
        round(success_score + speed_score + stability_score, 2),
        round(success_score, 2),
        round(speed_score, 2),
        round(stability_score, 2),
    )


def safe_divide(numerator, denominator):
    if denominator == 0 or math.isinf(numerator) or math.isinf(denominator):
        return 0.0
    if math.isnan(numerator) or math.isnan(denominator):
        return 0.0
    return numerator / denominator


def get_terrain_index(cumulative_proportions, choice):
    """
    Find the first index where cumulative proportion exceeds the choice value.

    Semantics: cumulative_proportions may not end at 1.0; the
    remainder (1 - last_cumulative) represents plane terrain. When `choice`
    exceeds all cumulative values, we return len(cumulative_proportions),
    which maps to "plane" in terrain_name_map.

    Args:
        cumulative_proportions (list): Sorted list of cumulative values
        choice (float): Random value between 0 and 1
    Returns:
        int: Index of terrain type; equals len(cumulative_proportions) for plane.
    Example:
        Input: [0.4, 0.7, 1.0, 1.0, 1.0], choice=0.05
        Output: 0 (ripples)

        Input: [0.2, 0.4, 0.6, 0.6, 0.6], choice=0.8
        Output: 5 (plane, since 0.8 exceeds all cumulative values)
    """
    for i, p in enumerate(cumulative_proportions):
        if choice < p:
            return i

    # Fallback: choice exceeds all cumulative values -> plane terrain
    # 如果 choice 超过所有累积值，落入 plane（剩余比例 = 1 - sum）
    return len(cumulative_proportions)


def get_cumulative_proportions(terrain_proportions):
    """
    Calculate cumulative proportions with ceiling at 1.0.

    Semantics: terrain_proportions is a length-5 array representing
    [ripples, slope, stairs_down, stairs_up, obstacles]. The unspecified
    remainder (1 - sum) falls into plane terrain (handled by get_terrain_index's
    fallback branch when `choice` exceeds all cumulative values).

    Therefore we MUST NOT force the last element to 1.0, otherwise the plane
    remainder would be wrongly assigned to the last explicit terrain type.

    Args:
        terrain_proportions (list): List of terrain proportions, sum <= 1.0
    Returns:
        list: Cumulative proportions (length == len(terrain_proportions))

    Example:
        Input:  [0.4, 0.3, 0.3, 0.0, 0.0]  (sum == 1.0)
        Output: [0.4, 0.7, 1.0, 1.0, 1.0]

        Input:  [0.2, 0.2, 0.2, 0.0, 0.0]  (sum == 0.6, 40% -> plane)
        Output: [0.2, 0.4, 0.6, 0.6, 0.6]
    """
    cumulative_proportions = []
    total = 0.0

    for p in terrain_proportions:
        total += p
        if total > 1.0:
            total = 1.0
        cumulative_proportions.append(total)

    return cumulative_proportions


def calculate_terrain_stats(
    episode_stability,
    episode_success,
    episode_velocity,
    terrain_level,
    terrain_types,
    usr_conf,
):
    """
    Multi-metric Terrain Statistics Function (Enhanced Version)
    New features:

    Difficulty-level terrain score statistics
    Global total score statistics
    Global average metrics statistics

    多指标地形统计函数（增强版）
    新增功能：
    1. 各难度等级地形得分统计
    2. 全局总得分统计
    3. 全局平均指标统计
    """
    num_cols = usr_conf["terrain"]["num_cols"]
    terrain_proportions = usr_conf["terrain"]["terrain_proportions"]

    stability_np = episode_stability.cpu().numpy()
    success_np = episode_success.cpu().numpy()
    velocity_np = episode_velocity.cpu().numpy()
    level_np = terrain_level.cpu().numpy()
    type_np = terrain_types.cpu().numpy()

    stats = defaultdict(lambda: defaultdict(lambda: {"stability": [0.0, 0], "success": [0.0, 0], "velocity": [0.0, 0]}))

    # 总的环境计算变量
    total_stability = 0.0
    total_success = 0.0
    total_velocity = 0.0
    total_count = 0

    # 单个环境计算变量
    single_stability = 0.0
    single_success = 0.0
    single_velocity = 0.0
    single_count = 0

    for s_stab, s_succ, s_vel, lv, tp in zip(stability_np, success_np, velocity_np, level_np, type_np):
        t_code = int(tp)
        level = int(lv)

        # Total Score = Termination * 500 + sigmoid(Velocity) * 300 + exp(Stability * 1000) * 200
        # 总得分 = 终点 * 500 + sigmoid(速度) * 300 + exp(稳定性*1000) * 200
        count = 1
        single_score, single_success, single_velocity, single_stability = calculate_scores(s_succ, s_vel, s_stab, count)

        stats[t_code][level]["stability"][0] += single_stability
        stats[t_code][level]["stability"][1] += 1

        stats[t_code][level]["success"][0] += single_success
        stats[t_code][level]["success"][1] += 1

        stats[t_code][level]["velocity"][0] += single_velocity
        stats[t_code][level]["velocity"][1] += 1

        total_success += single_success
        total_velocity += single_velocity
        total_stability += single_stability

        total_count += 1

    result = {}
    cumulative_proportions = get_cumulative_proportions(terrain_proportions)
    for t_code, levels in stats.items():
        choice = t_code / num_cols + 0.001
        terrain_name = terrain_name_map.get(get_terrain_index(cumulative_proportions, choice))

        for level in range(10):
            level_data = levels.get(level, {"stability": [0.0, 0], "success": [0.0, 0], "velocity": [0.0, 0]})

            stab_avg = safe_divide(level_data["stability"][0], level_data["stability"][1])
            succ_avg = safe_divide(level_data["success"][0], level_data["success"][1])
            vel_avg = safe_divide(level_data["velocity"][0], level_data["velocity"][1])

            # 三个参数相加
            single_score = stab_avg + succ_avg + vel_avg
            result[f"{terrain_name}_score_level{level}"] = single_score
            result[f"{terrain_name}_avg_episode_stability_level{level}"] = stab_avg
            result[f"{terrain_name}_avg_episode_success_level{level}"] = succ_avg
            result[f"{terrain_name}_avg_episode_velocity_level{level}"] = vel_avg

    if total_count > 0:
        result["avg_episode_success"] = round(total_success / total_count, 2)
        result["avg_episode_velocity"] = round(total_velocity / total_count, 2)
        result["avg_episode_stability"] = round(total_stability / total_count, 2)

        total_score = result["avg_episode_stability"] + result["avg_episode_success"] + result["avg_episode_velocity"]

        result["total_score"] = round(total_score, 2)
    else:
        result["total_score"] = 0.0
        result["avg_episode_success"] = 0.0
        result["avg_episode_velocity"] = 0.0
        result["avg_episode_stability"] = 0.0

    return result


def sort_by_terrain_map_order(data_items, is_aggregated=False):
    """
    按 terrain_name_map 的顺序排序
    :param data_items: 可迭代对象，元素格式为 (key, stats)
    :param is_aggregated: 是否为聚合数据（key 是地形类型编号）
    :return: 排序后的列表
    """
    # 构建地形类型优先级字典 {0:0, 1:1, 2:2, 3:3, 7:4}
    terrain_order = {t: idx for idx, t in enumerate(terrain_name_map.keys())}

    def get_sort_key(item):
        # 解析地形类型
        if is_aggregated:
            terrain_type = item[0]  # 聚合数据的 key 是地形类型编号
        else:
            terrain_type = item[0][0]  # 详细数据的 key 是 (terrain_type, level)

        # 获取地形顺序，不在映射表中的排最后（返回无穷大）
        order = terrain_order.get(terrain_type, float("inf"))

        # 详细数据需要添加难度级别排序
        if not is_aggregated:
            level = item[0][1]
            return (order, level)  # 先按地形顺序，再按难度升序
        return (order,)

    return sorted(data_items, key=get_sort_key)
