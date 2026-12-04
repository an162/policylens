"""Driving demo: a DQN policy on highway-env, explained with PolicyLens.

The agent drives on a multi-lane highway (``highway-fast-v0``) and chooses one
of five meta-actions every second: change lane left, idle, change lane right,
faster or slower. Its observation is the standard Kinematics matrix (the ego
vehicle and the four nearest vehicles: presence, x, y, vx, vy).

This module needs the optional ``highway`` extra::

    pip install "policylens[highway]"

A pretrained policy ships with the package
(``policylens/assets/highway_dqn.pt``); :func:`train_highway_policy`
reproduces it with Stable-Baselines3 DQN.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import nn

ENV_ID = "highway-fast-v0"
ACTION_NAMES = {0: "lane left", 1: "idle", 2: "lane right", 3: "faster", 4: "slower"}
OBS_SHAPE = (5, 5)
HIDDEN = 256
GAP_CAP = 100.0
"""Distances above this (metres) are reported as this value: "nothing ahead"."""
SIDE_FRONT_GAP = 15.0
SIDE_REAR_GAP = 10.0
_ASSET = "highway_dqn.pt"


def _require_highway() -> None:
    try:
        import highway_env  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            'The driving demo needs highway-env: pip install "policylens[highway]"'
        ) from exc


class DrivingPolicy(nn.Module):
    """MLP Q-network: flattened 5x5 Kinematics observation to 5 action values."""

    def __init__(self, hidden: int = HIDDEN, n_actions: int = 5) -> None:
        super().__init__()
        obs_dim = OBS_SHAPE[0] * OBS_SHAPE[1]
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # Accept one (5, 5) observation, a (B, 5, 5) batch or flattened (B, 25) rows.
        return self.net(obs.reshape(-1, OBS_SHAPE[0] * OBS_SHAPE[1]))


def make_env(**kwargs: Any) -> gym.Env:
    """Create the driving environment (``highway-fast-v0``)."""
    _require_highway()
    return gym.make(ENV_ID, **kwargs)


def _gap_and_closing(ego: Any, other: Any | None) -> tuple[float, float]:
    """Longitudinal gap (m) to ``other`` and closing speed (m/s, >0 = approaching)."""
    if other is None:
        return GAP_CAP, 0.0
    gap = float(ego.lane_distance_to(other))
    return min(abs(gap), GAP_CAP), float(ego.speed - other.speed)


def _lane_free(road: Any, ego: Any, lane_index: Any) -> bool:
    """True if ``lane_index`` exists and has room beside the ego vehicle."""
    front, rear = road.neighbour_vehicles(ego, lane_index)
    front_gap = abs(ego.lane_distance_to(front)) if front is not None else GAP_CAP
    rear_gap = abs(ego.lane_distance_to(rear)) if rear is not None else GAP_CAP
    return front_gap > SIDE_FRONT_GAP and rear_gap > SIDE_REAR_GAP


def highway_state(env: gym.Env, obs: np.ndarray, info: dict[str, Any]) -> dict[str, float]:
    """Driving-state variables used to name the policy's concepts.

    Returns:
        ``ego_speed`` (m/s), ``lane_index`` (0 = leftmost), ``gap_ahead`` and
        ``closing_speed_ahead`` for the car ahead in the ego lane (gap capped
        at 100 m when the lane is clear), ``left_lane_free`` /
        ``right_lane_free`` (1.0 if the lane exists and has room) and
        ``crashed``.
    """
    base = env.unwrapped
    road, ego = base.road, base.vehicle
    front, _ = road.neighbour_vehicles(ego, ego.lane_index)
    gap, closing = _gap_and_closing(ego, front)
    side = road.network.side_lanes(ego.lane_index)
    lane_id = ego.lane_index[2]
    left = [li for li in side if li[2] < lane_id]
    right = [li for li in side if li[2] > lane_id]
    return {
        "ego_speed": float(ego.speed),
        "lane_index": float(lane_id),
        "gap_ahead": gap,
        "closing_speed_ahead": closing,
        "left_lane_free": float(bool(left) and _lane_free(road, ego, left[0])),
        "right_lane_free": float(bool(right) and _lane_free(road, ego, right[0])),
        "crashed": float(bool(ego.crashed)),
    }


def policy_from_sb3(model: Any) -> DrivingPolicy:
    """Copy a Stable-Baselines3 DQN ``MlpPolicy`` Q-network into :class:`DrivingPolicy`."""
    q_layers = [m for m in model.q_net.q_net if isinstance(m, nn.Linear)]
    hidden = q_layers[0].out_features
    policy = DrivingPolicy(hidden=hidden)
    ours = [m for m in policy.net if isinstance(m, nn.Linear)]
    for dst, src in zip(ours, q_layers, strict=True):
        dst.load_state_dict(src.state_dict())
    policy.eval()
    return policy


def train_highway_policy(
    total_timesteps: int = 20_000, seed: int = 0, verbose: int = 0
) -> DrivingPolicy:
    """Train the demo policy with Stable-Baselines3 DQN (about 8 min on a laptop CPU).

    Hyperparameters follow the Stable-Baselines3 DQN example from the highway-env documentation.
    Needs ``pip install "policylens[highway,sb3]"``.
    """
    from stable_baselines3 import DQN

    env = make_env()
    model = DQN(
        "MlpPolicy",
        env,
        policy_kwargs={"net_arch": [HIDDEN, HIDDEN]},
        learning_rate=5e-4,
        buffer_size=15_000,
        learning_starts=200,
        batch_size=32,
        gamma=0.8,
        train_freq=1,
        gradient_steps=1,
        target_update_interval=50,
        exploration_fraction=0.1,
        seed=seed,
        verbose=verbose,
    )
    model.learn(total_timesteps=total_timesteps)
    env.close()
    return policy_from_sb3(model)


def evaluate(policy: nn.Module, n_episodes: int = 20, seed: int = 1000) -> dict[str, float]:
    """Greedy evaluation: mean return, mean episode length and crash rate."""
    env = make_env()
    returns, lengths, crashes = [], [], 0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total, n, info = False, 0.0, 0, {}
        while not done:
            with torch.no_grad():
                action = int(policy(torch.as_tensor(obs, dtype=torch.float32)).argmax(-1).item())
            obs, r, term, trunc, info = env.step(action)
            total += float(r)
            n += 1
            done = term or trunc
        returns.append(total)
        lengths.append(n)
        crashes += int(info.get("crashed", False))
    env.close()
    return {
        "mean_return": float(np.mean(returns)),
        "mean_length": float(np.mean(lengths)),
        "crash_rate": crashes / n_episodes,
    }


def load_highway_policy(path: str | Path | None = None) -> DrivingPolicy:
    """Load the pretrained driving policy (or a checkpoint at ``path``)."""
    policy = DrivingPolicy()
    if path is None:
        with resources.as_file(resources.files("policylens") / "assets" / _ASSET) as p:
            state = torch.load(p, map_location="cpu", weights_only=True)
    else:
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
    policy.load_state_dict(state)
    policy.eval()
    return policy
