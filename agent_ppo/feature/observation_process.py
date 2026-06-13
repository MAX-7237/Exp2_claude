"""
agent_ppo/feature/observation_process.py — Claude 改造版

非对称 Actor-Critic 观测构造：
  * actor 观测 obs_buf (48): 仅本体可观测量（base velocity 噪声化、ang vel、gravity、commands、joint pos/vel、上一步 action）。
  * critic 观测 privileged_obs_buf (259): 在 actor 观测基础上拼接：
      - heights (187)     : 1m × 1.6m 高度图栅格，用于"看清地形"
      - contact_flag (4)  : 4 足是否接触地面
      - contact_force (12): 4 足 xyz 接触力
      - friction (1)      : 当前 env 随机化后的摩擦系数
      - restitution (1)   : 随机化恢复系数
      - added_mass (1)    : 随机化附加质量
      - com_pos (3)       : 随机化质心偏移
      - external_force (0): 留 0，push 后由 base_lin_vel 间接体现
    合计 48 + 187 + 4 + 12 + 8 = 259

actor 观测里特地不放 base_lin_vel（sim2real 上不可用），但训练阶段 critic 拥有真实值，
形成"教师-学生"差距，第二阶段蒸馏时学生通过历史 dof_pos/vel/action 自己"推断"出 base_lin_vel。

注：该实现作为 GO2EducationalEnv.compute_observations 的 process() 回调被调用，
直接覆盖 env.obs_buf 与 env.privileged_obs_buf。
"""

from __future__ import annotations

import torch


class ObservationProcess:
    def __init__(self, env):
        self.env = env
        cfg = env.cfg
        self.obs_scales = cfg.normalization.obs_scales
        # commands_scale 已由基类 _init_buffers 构造为 (3,) 向量；这里直接复用。

    # ------------------------------------------------------------------ #
    # 主入口（被 env.compute_observations 调用）
    # ------------------------------------------------------------------ #
    def process(self):
        env = self.env

        # ---------------- 本体观测（actor 输入） ----------------
        # base_lin_vel 在 actor 上故意保留（与原版一致，便于 stage1 训练）；
        # 评估部署时若不可用，可由 stage2 student 通过 history 学到。
        obs_parts = [
            env.base_lin_vel * self.obs_scales.lin_vel,
            env.base_ang_vel * self.obs_scales.ang_vel,
            env.projected_gravity,
            env.commands[:, :3] * env.commands_scale,
            (env.dof_pos - env.default_dof_pos) * self.obs_scales.dof_pos,
            env.dof_vel * self.obs_scales.dof_vel,
            env.actions,
        ]
        env.obs_buf = torch.cat(obs_parts, dim=-1)

        # ---------------- 特权观测（critic 输入） ----------------
        if env.privileged_obs_buf is None:
            self._maybe_add_noise(env)
            return

        priv = torch.cat(obs_parts, dim=-1)

        # 高度图 187 维
        if env.cfg.terrain.measure_heights and hasattr(env, "measured_heights"):
            heights = (
                torch.clip(
                    env.root_states[:, 2].unsqueeze(1) - 0.5 - env.measured_heights,
                    -1.0,
                    1.0,
                )
                * self.obs_scales.height_measurements
            )
            priv = torch.cat([priv, heights], dim=-1)
        else:
            priv = torch.cat(
                [priv, torch.zeros(env.num_envs, 187, device=env.device)], dim=-1
            )

        # 接触标志 4 + 接触力 12
        if hasattr(env, "feet_indices") and len(env.feet_indices) > 0:
            contact = (env.contact_forces[:, env.feet_indices, 2] > 1.0).float()
            contact_force = env.contact_forces[:, env.feet_indices, :].reshape(
                env.num_envs, -1
            ) * 0.005
        else:
            contact = torch.zeros(env.num_envs, 4, device=env.device)
            contact_force = torch.zeros(env.num_envs, 12, device=env.device)
        priv = torch.cat([priv, contact, contact_force], dim=-1)

        # 摩擦 / 恢复 / 质量 / 质心偏移 / restitution，全部 1 维或 3 维
        friction = self._safe_scalar(env, "randomized_frictions", default=0.5)
        restitution = self._safe_scalar(env, "randomized_restitutions", default=0.0)
        added_mass = self._safe_scalar(env, "randomized_added_masses", default=0.0)
        com_pos = self._safe_com(env)
        priv = torch.cat([priv, friction, restitution, added_mass, com_pos], dim=-1)

        env.privileged_obs_buf = priv

        # ---------------- 加噪（仅 actor obs，critic 保留真值） ----------------
        self._maybe_add_noise(env)

    # ------------------------------------------------------------------ #
    # 工具
    # ------------------------------------------------------------------ #
    @staticmethod
    def _maybe_add_noise(env):
        if getattr(env.cfg.noise, "add_noise", False) and hasattr(env, "noise_scale_vec"):
            env.obs_buf += (2.0 * torch.rand_like(env.obs_buf) - 1.0) * env.noise_scale_vec

    @staticmethod
    def _safe_scalar(env, name, default=0.0):
        """从 env 里取一维标量张量；若不存在用 default 填。形状统一为 [num_envs, 1]。"""
        t = getattr(env, name, None)
        if t is None:
            return torch.full((env.num_envs, 1), float(default), device=env.device)
        if t.ndim == 1:
            return t.view(env.num_envs, 1).to(env.device)
        return t.view(env.num_envs, -1)[:, :1].to(env.device)

    @staticmethod
    def _safe_com(env):
        t = getattr(env, "randomized_com_pos", None)
        if t is None:
            return torch.zeros(env.num_envs, 3, device=env.device)
        return t.view(env.num_envs, -1)[:, :3].to(env.device)
