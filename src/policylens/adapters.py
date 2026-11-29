"""Adapters that turn policies from RL libraries into ``(module, act_fn)`` pairs.

:func:`policylens.record_rollouts` needs an ``nn.Module`` to hook and an
``act_fn`` that calls it. These helpers build both for common libraries
without importing them at module load time.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from torch import nn

from policylens.recorder import ActFn


def from_sb3(model: Any, deterministic: bool = True) -> tuple[nn.Module, ActFn]:
    """Wrap a Stable-Baselines3 algorithm (PPO, A2C, DQN, ...).

    The hooked module is ``model.policy`` (an ``nn.Module``); actions come
    from ``model.predict`` so behaviour is identical to SB3's own evaluation.

    Example::

        from stable_baselines3 import PPO
        model = PPO.load("ppo_cartpole.zip")
        module, act_fn = from_sb3(model)
        rollout = record_rollouts(env, module, act_fn=act_fn)

    Note that ``layers=None`` will hook every activation module in the policy,
    including the value network for actor-critic algorithms; pass explicit
    layer names (e.g. ``"mlp_extractor.policy_net.1"``) to focus on the actor.
    """
    policy = getattr(model, "policy", None)
    if not isinstance(policy, nn.Module):
        raise TypeError("expected a Stable-Baselines3 model with a `.policy` nn.Module")

    def act(obs: np.ndarray) -> Any:
        action, _ = model.predict(obs, deterministic=deterministic)
        return action.item() if np.ndim(action) == 0 else action

    return policy, act
