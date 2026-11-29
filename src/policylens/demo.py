"""A small, CPU-friendly demo setup: CartPole-v1 and a tiny MLP policy.

Everything PolicyLens does works on any PyTorch policy; this module only exists
so the quickstart runs in seconds without downloading anything. A pretrained
checkpoint ships with the package (``policylens/assets/cartpole_mlp.pt``) and
can be reproduced with :func:`train_demo_policy`.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import nn

ENV_ID = "CartPole-v1"
STATE_NAMES = ("cart_position", "cart_velocity", "pole_angle", "pole_angular_velocity")
_ASSET = "cartpole_mlp.pt"


class DemoPolicy(nn.Module):
    """Two-hidden-layer MLP mapping a CartPole observation to 2 action logits."""

    def __init__(self, obs_dim: int = 4, hidden: int = 64, n_actions: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def make_env(**kwargs: Any) -> gym.Env:
    """Create the demo environment (CartPole-v1)."""
    return gym.make(ENV_ID, **kwargs)


def cartpole_state(env: gym.Env, obs: np.ndarray, info: dict[str, Any]) -> dict[str, float]:
    """State function for :func:`policylens.record_rollouts` on CartPole.

    CartPole's observation *is* its physical state, so we simply name the four
    components. Other environments would read richer variables from ``env``
    or ``info`` here (e.g. distance to the nearest car in a driving task).
    """
    return {name: float(v) for name, v in zip(STATE_NAMES, obs, strict=True)}


def train_demo_policy(
    episodes: int = 1000,
    seed: int = 0,
    lr: float = 3e-3,
    gamma: float = 0.99,
    target_return: float = 475.0,
    verbose: bool = False,
) -> tuple[DemoPolicy, list[float]]:
    """Train :class:`DemoPolicy` on CartPole with REINFORCE (return-normalised).

    REINFORCE was chosen over PPO/DQN because it is ~40 lines, has no extra
    dependencies and reliably solves CartPole on a CPU in under a minute.
    Training stops early once the mean of the last 20 returns reaches
    ``target_return``.

    Returns:
        The trained policy and the list of per-episode training returns.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = make_env()
    policy = DemoPolicy()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    history: list[float] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        log_probs: list[torch.Tensor] = []
        rewards: list[float] = []
        done = False
        while not done:
            logits = policy(torch.as_tensor(obs, dtype=torch.float32))
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
            obs, r, term, trunc, _ = env.step(int(action))
            rewards.append(float(r))
            done = term or trunc

        returns, g = [], 0.0
        for r in reversed(rewards):
            g = r + gamma * g
            returns.append(g)
        ret = torch.tensor(returns[::-1])
        ret = (ret - ret.mean()) / (ret.std() + 1e-8)
        loss = -(torch.stack(log_probs) * ret).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

        history.append(sum(rewards))
        if verbose and ep % 20 == 0:
            print(f"episode {ep:4d}  return {history[-1]:6.1f}  "
                  f"mean20 {np.mean(history[-20:]):6.1f}")
        if len(history) >= 20 and np.mean(history[-20:]) >= target_return:
            break
    env.close()
    return policy, history


def load_demo_policy(path: str | Path | None = None) -> DemoPolicy:
    """Load the pretrained demo policy (or a checkpoint at ``path``)."""
    policy = DemoPolicy()
    if path is None:
        with resources.as_file(resources.files("policylens") / "assets" / _ASSET) as p:
            state = torch.load(p, map_location="cpu", weights_only=True)
    else:
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
    policy.load_state_dict(state)
    policy.eval()
    return policy
