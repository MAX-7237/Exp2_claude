"""
agent_ppo/feature/reward_process.py — Claude 改造版

实现复杂地形四足行走任务的全部自定义奖励项。命名约定：
  * 任何 `_reward_<name>` 方法会被 GO2EducationalEnv 自动绑定到环境对象上，
    并按 cfg.rewards.scales[<name>] 的权重累加进总 reward。

新增 / 重写的奖励项：
  1. _reward_action_smoothness  : -|a_t - 2*a_{t-1} + a_{t-2}|²，二阶差分平滑
  2. _reward_feet_clearance     : 摆动阶段足端高度过低惩罚（地形上方）
  3. _reward_feet_slip          : 触地脚仍在水平滑动惩罚（防滑步）
  4. _reward_feet_stumble       : 足端横向接触力过大惩罚（绊倒障碍）
  5. _reward_similar_to_default : 关节远离默认姿态惩罚
  6. _reward_feet_air_time      : 经典 ETH 抬脚时间奖励（重写以兼容 contact_filt）
  7. _reward_orientation        : 基座倾斜惩罚（projected_gravity 水平分量）
  8. _reward_base_height        : 基座高度跟踪（相对于地形）
  9. _reward_tracking_lin_vel   : exp(-err²/σ²) 速度跟踪
  10._reward_tracking_ang_vel   : 角速度跟踪
  11._reward_collision          : 惩罚关节身体接触
  12._reward_torques            : 力矩平方惩罚
  13._reward_dof_acc            : 关节加速度平方惩罚

并未实现 `process()`：表示我们走"逐项 _reward_xxx 累加"的标准路径，
让 GO2EducationalEnv._default_compute_reward 自动求和。这样配置 cfg.rewards.scales
里随便加减项即可，不需要改算法代码。
"""

from __future__ import annotations

import torch


class RewardProcess:
    """复杂地形 Go2 自定义 reward 集合。

    所有方法签名都是 (self) -> Tensor of shape [num_envs]，
    每帧调用一次，最终 env.rew_buf += scale * reward。
    """

    def __init__(self, env):
        # env 是 GO2EducationalEnv 实例；这里只缓存引用，不要持有重型 buffer。
        self.env = env

    # ------------------------------------------------------------------ #
    # Tracking rewards
    # ------------------------------------------------------------------ #
    def _reward_tracking_lin_vel(self):
        """跟踪 xy 平面命令速度。reward = exp(-||v_cmd - v_actual||² / σ²)。"""
        env = self.env
        lin_vel_error = torch.sum(
            torch.square(env.commands[:, :2] - env.base_lin_vel[:, :2]), dim=1
        )
        return torch.exp(-lin_vel_error / env.cfg.rewards.tracking_sigma)

    def _reward_tracking_ang_vel(self):
        """跟踪 yaw 角速度命令。"""
        env = self.env
        ang_vel_error = torch.square(env.commands[:, 2] - env.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error / env.cfg.rewards.tracking_sigma)

    # ------------------------------------------------------------------ #
    # Stability rewards
    # ------------------------------------------------------------------ #
    def _reward_lin_vel_z(self):
        """惩罚 z 方向线速度（上下蹦跳）。"""
        return torch.square(self.env.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self):
        """惩罚 roll / pitch 方向角速度。"""
        return torch.sum(torch.square(self.env.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self):
        """惩罚基座倾斜：用 projected_gravity 在 xy 平面的分量平方。"""
        return torch.sum(torch.square(self.env.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self):
        """基座高度跟踪到 target。复杂地形下用相对于"测量地形高度"的差值更稳。"""
        env = self.env
        if env.cfg.terrain.measure_heights and hasattr(env, "measured_heights"):
            # 取机器人正下方测点的平均高度
            mid_height = torch.mean(env.measured_heights, dim=1)
            base_height = env.root_states[:, 2] - mid_height
        else:
            base_height = env.root_states[:, 2]
        return torch.square(base_height - env.cfg.rewards.base_height_target)

    # ------------------------------------------------------------------ #
    # Energy / smoothness rewards
    # ------------------------------------------------------------------ #
    def _reward_torques(self):
        return torch.sum(torch.square(self.env.torques), dim=1)

    def _reward_dof_vel(self):
        return torch.sum(torch.square(self.env.dof_vel), dim=1)

    def _reward_dof_acc(self):
        return torch.sum(
            torch.square((self.env.last_dof_vel - self.env.dof_vel) / self.env.dt),
            dim=1,
        )

    def _reward_action_rate(self):
        return torch.sum(
            torch.square(self.env.last_actions - self.env.actions), dim=1
        )

    def _reward_action_smoothness(self):
        """二阶差分平滑：|a_t - 2*a_{t-1} + a_{t-2}|²。

        - env.last_actions / env.last_last_actions 由基类维护；若没有则退化为一阶差分。
        """
        env = self.env
        if hasattr(env, "last_last_actions"):
            second_diff = env.actions - 2.0 * env.last_actions + env.last_last_actions
            return torch.sum(torch.square(second_diff), dim=1)
        # 兜底：退化为一阶差分（与 action_rate 重复但不影响逻辑正确性）
        return torch.sum(torch.square(env.actions - env.last_actions), dim=1)

    # ------------------------------------------------------------------ #
    # Foot rewards
    # ------------------------------------------------------------------ #
    def _reward_feet_air_time(self):
        """鼓励摆动相足端腾空时间（ETH 经典）。

        feet_air_time 累计：每个足端从抬起到下次触地之间的时间。落地瞬间结算一次，
        奖励 = (air_time - 0.5)；命令速度过小时不给奖励（防止站立摆动）。
        """
        env = self.env
        contact = env.contact_forces[:, env.feet_indices, 2] > 1.0
        contact_filt = torch.logical_or(contact, env.last_contacts)
        env.last_contacts = contact

        first_contact = (env.feet_air_time > 0.0) * contact_filt
        env.feet_air_time += env.dt
        rew = torch.sum((env.feet_air_time - 0.5) * first_contact.float(), dim=1)
        # 仅在命令速度 > 0.1 时奖励
        rew *= torch.norm(env.commands[:, :2], dim=1) > 0.1
        env.feet_air_time *= ~contact_filt
        return rew

    def _reward_feet_clearance(self):
        """摆动相足端高度过低惩罚：(z_target - z_foot)² × 是否摆动。

        z_target = 0.08m（约 8cm 抬脚高度）。
        在复杂地形上鼓励足端抬得够高，跨越台阶/障碍。
        """
        env = self.env
        if not hasattr(env, "feet_pos"):
            return torch.zeros(env.num_envs, device=env.device)

        # 仅惩罚摆动相足（不接触地面的足）
        contact = env.contact_forces[:, env.feet_indices, 2] > 1.0
        swing = ~contact  # [num_envs, n_feet]

        # 测量足端相对地形的高度
        if env.cfg.terrain.measure_heights and hasattr(env, "measured_heights"):
            terrain_height = torch.mean(env.measured_heights, dim=1, keepdim=True)
        else:
            terrain_height = torch.zeros(env.num_envs, 1, device=env.device)

        foot_z = env.feet_pos[..., 2] - terrain_height  # [num_envs, n_feet]
        z_target = 0.08
        err = torch.square(foot_z - z_target) * swing.float()
        return torch.sum(err, dim=1)

    def _reward_feet_slip(self):
        """触地脚仍在水平滑动惩罚：v_xy² × 接触标志。"""
        env = self.env
        if not hasattr(env, "feet_vel"):
            return torch.zeros(env.num_envs, device=env.device)
        contact = env.contact_forces[:, env.feet_indices, 2] > 1.0
        foot_vel_xy = env.feet_vel[..., :2]
        slip = torch.sum(torch.square(foot_vel_xy), dim=-1) * contact.float()
        return torch.sum(slip, dim=1)

    def _reward_feet_stumble(self):
        """足端横向接触力过大惩罚（绊倒台阶/障碍）。

        若 |F_xy| > 5 × |F_z|，认为是绊倒。
        """
        env = self.env
        f = env.contact_forces[:, env.feet_indices, :]
        stumble = torch.norm(f[..., :2], dim=-1) > 5.0 * torch.abs(f[..., 2])
        return torch.sum(stumble.float(), dim=1)

    def _reward_feet_contact_forces(self):
        """触地力过大惩罚（超过 max_contact_force 部分）。"""
        env = self.env
        max_f = env.cfg.rewards.max_contact_force
        f = torch.norm(env.contact_forces[:, env.feet_indices, :], dim=-1)
        return torch.sum(torch.clip(f - max_f, min=0.0), dim=1)

    # ------------------------------------------------------------------ #
    # Collision / posture
    # ------------------------------------------------------------------ #
    def _reward_collision(self):
        """关节/身体接触地面惩罚。"""
        env = self.env
        if not hasattr(env, "penalised_contact_indices") or len(env.penalised_contact_indices) == 0:
            return torch.zeros(env.num_envs, device=env.device)
        f = torch.norm(
            env.contact_forces[:, env.penalised_contact_indices, :], dim=-1
        )
        return torch.sum((f > 0.1).float(), dim=1)

    def _reward_similar_to_default(self):
        """关节远离默认姿态惩罚（防止张牙舞爪、提升 sim2real 可部署性）。"""
        env = self.env
        diff = env.dof_pos - env.default_dof_pos
        return torch.sum(torch.square(diff), dim=1)

    def _reward_stand_still(self):
        """命令速度 ~0 时鼓励静止（防原地踏步）。"""
        env = self.env
        diff = torch.sum(torch.abs(env.dof_pos - env.default_dof_pos), dim=1)
        is_stand = torch.norm(env.commands[:, :2], dim=1) < 0.1
        return diff * is_stand.float()

    # ------------------------------------------------------------------ #
    # Limits / termination
    # ------------------------------------------------------------------ #
    def _reward_dof_pos_limits(self):
        env = self.env
        soft_lo = env.dof_pos_limits[:, 0]
        soft_hi = env.dof_pos_limits[:, 1]
        out_of_lim = -(env.dof_pos - soft_lo).clip(max=0.0) + (env.dof_pos - soft_hi).clip(min=0.0)
        return torch.sum(out_of_lim, dim=1)

    def _reward_dof_vel_limits(self):
        env = self.env
        limit = env.dof_vel_limits * env.cfg.rewards.soft_dof_vel_limit
        return torch.sum(
            (torch.abs(env.dof_vel) - limit).clip(min=0.0), dim=1
        )

    def _reward_torque_limits(self):
        env = self.env
        limit = env.torque_limits * env.cfg.rewards.soft_torque_limit
        return torch.sum(
            (torch.abs(env.torques) - limit).clip(min=0.0), dim=1
        )

    def _reward_termination(self):
        """终止惩罚（仅非超时 reset）。"""
        env = self.env
        return (env.reset_buf & ~env.time_out_buf).float()
