#!/bin/bash
set -e

# 覆盖需要的代码
legged_robot_file_src=/data/projects/legged_robot_sim2real_exp/tools/isaac_env/envs/base/legged_robot.py
legged_robot_file_dest=unitree_rl_gym/legged_gym/envs/base/legged_robot.py
cp $legged_robot_file_src $legged_robot_file_dest

terrain_file_src=/data/projects/legged_robot_sim2real_exp/tools/isaac_env/terrain.py
terrain_file_dest=unitree_rl_gym/legged_gym/utils/terrain.py
cp $terrain_file_src $terrain_file_dest

echo -e "已将 $legged_robot_file_src 覆盖到 $legged_robot_file_dest"
echo -e "已将 $terrain_file_src 覆盖到 $terrain_file_dest"
