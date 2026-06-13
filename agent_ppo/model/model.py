"""
agent_ppo/model/model.py — 单阶段非对称 Actor-Critic（rsl_rl-compatible）

actor 看 cfg.env.num_observations 维本体观测；critic 看 cfg.env.num_privileged_obs
维特权观测（含 187 维高度图 + 接触 / 接触力 / 随机化标量）。

非对称 AC 在 sim 评估场景里是 SOTA：critic 能完整看到地形和域随机化变量，
价值估计精度高 → 策略梯度更稳；actor 只看本体观测，与评估时的 obs 形状一致，
不会有任何接口不匹配。
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
from torch.distributions import Normal


def _activation(name: str) -> nn.Module:
    name = name.lower()
    return {
        "elu": nn.ELU(),
        "relu": nn.ReLU(),
        "selu": nn.SELU(),
        "lrelu": nn.LeakyReLU(),
        "tanh": nn.Tanh(),
        "sigmoid": nn.Sigmoid(),
        "crelu": nn.ReLU(),
    }.get(name, nn.ELU())


def _mlp(in_dim: int, hidden: List[int], out_dim: int, activation: str) -> nn.Sequential:
    layers: List[nn.Module] = []
    last = in_dim
    for h in hidden:
        layers.append(nn.Linear(last, h))
        layers.append(_activation(activation))
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """非对称 Actor-Critic（rsl_rl 兼容接口）。"""

    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        actor_hidden_dims: List[int] = [512, 256, 128],
        critic_hidden_dims: List[int] = [512, 256, 128],
        activation: str = "elu",
        init_noise_std: float = 0.8,
        **kwargs,
    ):
        super().__init__()
        self.actor = _mlp(num_actor_obs, actor_hidden_dims, num_actions, activation)
        self.critic = _mlp(num_critic_obs, critic_hidden_dims, 1, activation)
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        Normal.set_default_validate_args = False
        self.distribution: Normal | None = None

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations: torch.Tensor) -> None:
        mean = self.actor(observations)
        self.distribution = Normal(mean, mean * 0.0 + self.std)

    def act(self, observations: torch.Tensor, **kwargs) -> torch.Tensor:
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        return self.actor(observations)

    def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.critic(critic_observations)
