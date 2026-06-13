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

# 本项目差异化：在文件树中展示 isaac_env 目录（其他项目保持隐藏）
# 镜像里 code-server 的 User 级 settings.json 默认把 isaac_env 设为 true(隐藏)，
# 这里在 IDE 启动时把它改为 false，使本项目可见。
SETTINGS_FILE="/root/.local/share/code-server/User/settings.json"
if [ -f "$SETTINGS_FILE" ]; then
    python3 - <<'PYEOF'
import json
p = "/root/.local/share/code-server/User/settings.json"
with open(p, "r", encoding="utf-8") as f:
    cfg = json.load(f)
fe = cfg.get("files.exclude", {})
if "isaac_env" in fe:
    fe["isaac_env"] = False
cfg["files.exclude"] = fe
with open(p, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=4, ensure_ascii=False)
print("已将 files.exclude.isaac_env 设为 false (在文件树中可见)")
PYEOF
else
    echo "未找到 $SETTINGS_FILE，跳过 isaac_env 可见性设置"
fi
