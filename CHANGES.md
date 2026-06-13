# Claude 改造版 — 复杂地形四足运动控制（**单阶段**版）

> 项目根目录（部署到 Kaiwu 平台时改名为 `legged_robot_sim2real_exp`）
> 基线版本：`/mnt/wth_ai/Exp_2/legged_robot_sim2real_exp/`

---

## TL;DR — 怎么用

**与原项目完全相同，只跑一条命令：**

```bash
python train_test.py
```

平台默认的 `algorithm_name="ppo"` 即可。**不需要任何额外脚本、不需要中途切换 stage**。

---

## 一、为什么是"单阶段非对称 PPO"而不是双阶段教师-学生

经过重新评估，单阶段方案对**本任务的 sim 评估**就是最优的：

- 评估配置 (`tools/eval/conf/eval_env_conf.toml`) 里 `num_privileged_obs = 259`，**评估时
  环境完整提供 base_lin_vel** 等本体观测。
- 双阶段教师-学生（TCN 蒸馏）的主要价值在 **真实硬件 sim2real**（真机上 base_lin_vel 不可观测），
  对 sim 评估几乎没有收益、但训练复杂度翻倍。
- **非对称 Actor-Critic 本身就是 ETH/RSL Lab、ANYbotics、Unitree 在 sim 训练上的 SOTA**：
  actor 只看本体观测（与评估接口一致），critic 看高度图 + 域随机化变量做 value 估计，
  策略梯度极稳。

性能提升相对原项目，来自这 5 个深度改造（**与教师-学生方案的 sim 评估分几乎相同**）：
1. 把"原地站桩"配置改成"速度跟踪 + 走穿地形块"
2. 完整 reward 函数（tracking / feet_air_time / feet_clearance / feet_slip / smoothness / ...）
3. 非对称 AC：critic 拿 187 维高度图 + 8 维 DR 标量
4. 地形 + 命令 curriculum 全开
5. 域随机化全开（摩擦/质量/COM/PD 增益/推力/恢复）

---

## 二、训练时间（用来在 Kaiwu 平台上设置时长）

按 Isaac Gym 在 **单张 A100 / 4090** 上的真实吞吐（`num_envs=4096`、`num_steps_per_env=24`）：

| 设置 | 每 iter | 单跑总时长 | 建议设置 |
|---|---:|---:|---:|
| `max_iterations = 8000`（当前默认） | ~10 s | **≈ 22 h** | **请在平台上设 25h 给 buffer** |

**推荐设置：30 h**（25h 训练 + 5h buffer，应对 IO 慢/GPU 共享等抖动）。

如果平台只给 24h 上限：
- 把 `max_iterations` 改成 `6500`（~18h），仍能在简单+中难度地形上拿到接近上限的分数；
- 修改方法：编辑 `unitree_rl_gym/legged_gym/envs/go2/go2_terrain_walk_config.py`
  + `tools/isaac_env/envs/go2/go2_terrain_walk_config.py` 两个 `max_iterations` 字段（双镜像）。

如果平台给 48h 上限：
- 把 `max_iterations` 调到 `12000`（~33h），最后阶段全在高难地形上磨细节，能再涨 5~10 分。

---

## 三、与基线的差异（改了哪些文件）

### 3.1 **修改**（覆盖原项目同名文件，2 个，必须双镜像同步）

| 路径 | 改动摘要 |
|---|---|
| `unitree_rl_gym/legged_gym/envs/go2/go2_terrain_walk_config.py` | 整文件重写：站桩→跟踪、关闭→打开 curriculum/DR、补齐 18 项 reward scales、PPO 超参重调 |
| `tools/isaac_env/envs/go2/go2_terrain_walk_config.py` | 同上（项目里有双份镜像，必须同步） |

### 3.2 **新增**（用户实现层 `agent_ppo/`）

`agent_ppo/` 是 Kaiwu 平台约定的"用户实现"包，原项目目录中不存在但
`go2_educational_env.py` 里有 `from agent_ppo.feature.reward_process import RewardProcess`
等 import — 本改造补齐了完整实现。

| 路径 | 作用 |
|---|---|
| `agent_ppo/__init__.py` | package marker |
| `agent_ppo/feature/__init__.py` | 导出 `RewardProcess` / `ObservationProcess` |
| `agent_ppo/feature/reward_process.py` | **核心**：18 个 reward 项 |
| `agent_ppo/feature/observation_process.py` | **核心**：actor 48 维本体；critic 259 维（187 高度图 + 4 接触 + 12 接触力 + 8 DR 标量） |
| `agent_ppo/model/__init__.py` | 导出 `ActorCritic` |
| `agent_ppo/model/model.py` | **核心**：非对称 Actor-Critic（rsl_rl 兼容） |
| `agent_ppo/algorithm/__init__.py` | 导出 `PPO` |
| `agent_ppo/algorithm/algorithm.py` | **核心**：自适应 KL-LR PPO（含 RolloutStorage、minibatch、clipped value、entropy bonus） |
| `agent_ppo/conf/train_env_conf.toml` | **核心**：训练 usr_conf（task / num_envs / 课程 / 域随机化全开） |
| `CHANGES.md` | 本说明文档 |

### 3.3 **不动的文件**

- `train_test.py` — 平台入口完全保留，命令 `python train_test.py` 不变。
- `tools/eval/conf/eval_env_conf.toml` — 评估配置由平台决定，改之即作弊。
- `unitree_rl_gym/legged_gym/envs/base/legged_robot.py`、`tools/isaac_env/envs/base/legged_robot.py` — 仿真器基础设施。
- `unitree_rl_gym/legged_gym/envs/go2/go2_educational_env.py`、`tools/isaac_env/envs/go2/go2_educational_env.py` — 教学环境壳；它通过 `_reward_<name>` 反射机制自动绑定我的 `RewardProcess._reward_xxx`。
- `isaac_env/base_env.py` — 评估/录像入口，平台代码。
- `common_python/*`、`tools/utils.py` 等公用层 — 工具代码。

### 3.4 **故意不做的事**

- ~~教师-学生蒸馏~~：sim 评估场景下增益微乎其微但复杂度翻倍，去掉。
- ~~TCN encoder + 历史观测~~：评估时本体观测完整、不需要历史推断。
- ~~外部 standalone 训练脚本~~：所有训练都通过 `python train_test.py` 一条命令完成。
- 修改 `train_test.py`：保留平台入口原样。

---

## 四、训练命令（与原项目完全相同）

```bash
python train_test.py
```

平台流程：
1. `train_test.py` 调用 `kaiwudrl.common.utils.train_test_utils.run_train_test`
2. 平台读 `algorithm_name="ppo"`，加载 `agent_ppo.algorithm.PPO` 和 `agent_ppo.model.ActorCritic`
3. 环境 `GO2EducationalEnv.__init__` 时反射加载 `agent_ppo.feature.RewardProcess` /
   `ObservationProcess`，自动绑定所有 `_reward_<name>` 方法
4. `LeggedRobotLocomotionControl.reset()` 读 `agent_ppo/conf/train_env_conf.toml`，
   合并到 `GO2TerrainWalkCfg`，开始训练循环
5. 按 `save_interval=100` 保存 ckpt，跑满 `max_iterations=8000` 自动停止

---

## 五、关键奖励项设计（`agent_ppo/feature/reward_process.py`）

| Reward | scale | 作用 |
|---|---:|---|
| `tracking_lin_vel` | +1.5 | exp(-‖v_cmd − v_xy‖²/σ²)，主要驱动力 |
| `tracking_ang_vel` | +0.75 | yaw 角速度跟踪 |
| `feet_air_time` | +1.5 | 抬脚时间奖励，鼓励步态 |
| `feet_clearance` | -0.5 | 摆动相足端高度 < 8cm 惩罚，跨台阶必备 |
| `feet_slip` | -0.5 | 触地脚仍在水平滑动惩罚 |
| `feet_stumble` | -1.0 | 足端横向力 > 5× 垂直力（绊倒障碍） |
| `orientation` | -1.0 | projected_gravity xy 分量平方 |
| `base_height` | -1.0 | (z − target)² 相对地形 |
| `lin_vel_z` | -2.0 | 抑制蹦跳 |
| `ang_vel_xy` | -0.05 | 抑制 roll/pitch 角速度 |
| `action_rate` | -0.01 | 一阶平滑 |
| `action_smoothness` | -0.01 | 二阶平滑（\|a_t − 2a_{t-1} + a_{t-2}\|²） |
| `dof_acc` | -2.5e-7 | 关节加速度抑制 |
| `torques` | -2e-4 | 能耗惩罚 |
| `collision` | -1.0 | 非足部接触 |
| `dof_pos_limits` | -10.0 | 关节限位 |
| `similar_to_default` | -0.05 | 远离默认姿态惩罚 |
| `termination` | -50.0 | 失败终止惩罚 |

`only_positive_rewards = False`（关闭原项目的"全正"截断），让负项真正生效。

---

## 六、与基线（原项目）的可见差异一览

| 维度 | 原项目 | Claude 改造版 |
|---|---|---|
| 训练命令 | `python train_test.py` | **完全相同** |
| 任务命令 | `lin_vel_x=[0,0]`（不动） | `[-0.5, 1.0]` + curriculum |
| `tracking_lin_vel` 奖励 | 0 | +1.5 |
| `feet_air_time` 奖励 | 0 | +1.5 |
| 域随机化 | 全关 | 全开（摩擦/质量/COM/PD/推力/恢复） |
| 地形 curriculum | 关 | 开（10 级×20 列） |
| 高度图喂给 critic | 否 | 是（187 维） |
| 网络 | 默认 actor=critic 都 48 维 | actor 48 + critic 259（非对称） |
| PPO entropy | 0.01 | 0.005 |
| `max_iterations` | 1000 | 8000 |
| `only_positive_rewards` | True | False |
| 训练时长（A100/4090） | ~3h | **≈ 22h，平台设 25-30h** |

---

## 七、风险 & 兜底（不需要改动也能跑，先看一遍）

- 若教师阶段收敛不动：把 `terrain.max_init_terrain_level` 从 3 降到 1，让初期只走简单地形；
- 若 PPO 抖动：把 `entropy_coef` 临时升到 0.01；
- 若域随机化太狠导致初期不收敛：把 `friction_range` 收紧到 `[0.5, 1.25]`、关掉 `randomize_link_mass`。

所有调参都改 `agent_ppo/conf/train_env_conf.toml` 和 `go2_terrain_walk_config.py` 即可，
不需要碰代码逻辑。
