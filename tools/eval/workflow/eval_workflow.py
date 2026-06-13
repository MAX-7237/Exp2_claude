#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

import torch
import os
import re
import sys
import json
import time
import random
import numpy as np
from tools.train_env_conf_validate import read_usr_conf
from common_python.utils.workflow_disaster_recovery import handle_disaster_recovery


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    env = envs[0]

    # 评估开始
    logger.info(".......... Evaluation Start ..........")

    run_episodes(env, agents, logger, monitor)

    # 评估结束
    logger.info(".......... Evaluation End ..........")


def run_episodes(env, agents, logger, monitor):

    # Read and validate configuration file
    # 配置文件读取和校验
    eval_conf_file = "tools/eval/conf/eval_env_conf.toml"
    usr_conf = read_usr_conf(eval_conf_file, logger, eval=True)
    if usr_conf is None:
        logger.error(f"usr_conf is None, please check {eval_conf_file}")
        return

    # Set random seed for reproducible evaluation
    # 设置随机种子确保测评公平性（同 base_seed 保证评估基准一致，
    # 叠加小幅偏移使多进程评估分数有合理波动但分差可控）
    # NOTE: 不要在函数内写 `import torch, numpy as np, random`,
    # 否则函数内所有对 torch/np 的引用 (例如下方 torch.inference_mode())
    # 都会被 Python 视为局部变量, 当 seed is None / import 分支未执行时,
    # 会抛 UnboundLocalError: local variable 'torch' referenced before assignment。
    # 这些模块已在文件顶部全局导入。
    base_seed = usr_conf["env"].get("seed", 12345)
    if base_seed is not None:
        # 读取 RANDOM_SEED 环境变量作为偏移源（由评估平台注入不同值以产生多轮差异）；
        # 若未设置则回退为进程时间戳扰动。偏移范围限制在 0-99，保证分差不会太大。
        env_random_seed = os.environ.get("RANDOM_SEED")
        if env_random_seed is not None and env_random_seed.strip() != "":
            try:
                offset = int(env_random_seed) % 100
            except ValueError:
                offset = int(time.time_ns()) % 100
        else:
            offset = int(time.time_ns()) % 100

        seed = int(base_seed) + offset
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        # 回写实际生效的 seed 到 usr_conf，保证底层 legged_robot.reset_idx 也用同一值
        usr_conf["env"]["seed"] = seed
        logger.info(
            f"[eval] fair evaluation seed: base={base_seed}, offset={offset}, actual={seed} "
            f"(RANDOM_SEED env={env_random_seed!r})"
        )

    agent = agents[0]

    # Number of episodes to test per terrain
    # 每个terrain测试的episode数目
    episode_nums_per_terrain = usr_conf["custom_parameters"]["episode_nums_per_terrain"]
    episode_cnt = 0
    try:
        data = env.reset(usr_conf)
        if data is None:
            error_message = f"episode {episode_cnt}, reset failed, please check"
            logger.error(error_message)
            raise Exception(error_message)

        obs, critic_obs = data

        # Record the cumulative rewards of the agent in the environment
        # 记录对局中智能体的累积回报，用于上报监控
        logger.info(f"episode {episode_cnt} start, usr_conf is {usr_conf}")
        # 需要从legged_robot对象里获取
        max_episode_length = env.apply_function("get_legged_robot_object")

        # 保证跑完episode_nums_per_terrain个完整episode
        max_step = usr_conf["env"]["max_step"]
        # Reserve extra frames after the last episode so that envs which end via
        # timeout (done at frame == max_episode_length) still have enough steps
        # for base_env's post-failure recording window (failure_end_delay_steps
        # = 30) to expire and trigger img2mp4 synthesis. Without this, a 1-env
        # timeout run exits the loop at frame_no=1001 while the end_frame is
        # 1030, so the mp4 is never written.
        # 预留额外帧数给 base_env 的失败延迟窗口（failure_end_delay_steps=30），
        # 确保 timeout 结束的 env 能跑到 end_frame 触发 img2mp4 合成；否则
        # num_envs=1 且跑到 max_step 的场景会导致循环提前退出、视频丢失。
        extra_frames_for_mp4_synthesis = 60
        total_steps = episode_nums_per_terrain * int(max_episode_length) + 1 + extra_frames_for_mp4_synthesis
        for episode_step in range(total_steps):
            episode_cnt += 1
            with torch.inference_mode():
                # 只提供obs 防止特权信息被使用
                act_data = agent.exploit((obs))
                actions = act_data[0].action

                step_data = env.step(actions)
                if step_data is None:
                    error_message = f"episode {episode_cnt}, failed, please check"
                    logger.error(error_message)
                    raise Exception(error_message)
                frame_no, obs, rewards, terminated, truncated, state = step_data

                # 如果环境里面所有的都完成后即结束
                infos, privileged_obs = state
                if "all_done" in infos and infos["all_done"]:
                    logger.info(f"all done is OK, so return")
                    break

    except Exception as e:
        logger.exception(e)
        raise
    finally:
        # Idempotent fallback: ensure json/done file is written even if the
        # step loop exits without reaching `all_done` (e.g. the robot never
        # falls on an easy terrain, or extra_frames_for_mp4_synthesis is not
        # enough for some edge case). `make_json_and_done_file_if_needed` is
        # a no-op when the normal success path has already written the file.
        # 幂等兜底：即便循环未能命中 all_done，也保证写一次 json/done 文件。
        # 正常成功路径已写过时本次调用为空操作。
        try:
            env.apply_function("make_json_and_done_file_if_needed")
        except Exception:
            if logger:
                logger.exception("[eval] fallback make_json_and_done_file_if_needed failed")
        env.close()
