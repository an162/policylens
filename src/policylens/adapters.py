"""Adapters that turn policies from RL libraries into ``(module, act_fn)`` pairs.

:func:`policylens.record_rollouts` needs an ``nn.Module`` to hook and an
``act_fn`` that calls it. These helpers build both for common libraries
without importing them at module load time.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from policylens.recorder import ActFn


class SB3PolicyLogits(nn.Module):
    """Expose a Stable-Baselines3 policy as ``obs -> action logits``.

    SB3 policies return ``(actions, values, log_probs)`` from ``forward``;
    attribution needs the logits (or Q-values) the action is chosen from.
    This wrapper computes them with the same sub-modules SB3 uses in
    ``predict``, so hooks see identical activations. Layer names gain a
    ``"policy."`` prefix, e.g. ``"policy.mlp_extractor.policy_net.1"``.

    Supported: discrete-action actor-critic policies (PPO, A2C) and DQN.
    """

    def __init__(self, policy: nn.Module) -> None:
        super().__init__()
        self.policy = policy
        if hasattr(policy, "q_net"):
            self._kind = "q"
        elif all(hasattr(policy, a) for a in ("mlp_extractor", "action_net", "extract_features")):
            self._kind = "actor_critic"
        else:
            raise TypeError(f"unsupported SB3 policy type {type(policy).__name__}")

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self._kind == "q":
            return self.policy.q_net(obs)
        p = self.policy
        if getattr(p, "share_features_extractor", True):
            features = p.extract_features(obs)
        else:
            features = p.extract_features(obs, p.pi_features_extractor)
        return p.action_net(p.mlp_extractor.forward_actor(features))


def from_sb3(model: Any, deterministic: bool = True) -> tuple[nn.Module, ActFn]:
    """Wrap a Stable-Baselines3 algorithm (PPO, A2C, DQN) for PolicyLens.

    Returns a :class:`SB3PolicyLogits` module (hook it, and attribute
    decisions to it) and an ``act_fn`` that uses ``model.predict``, so the
    recorded behaviour is exactly SB3's own. ``predict`` runs through the same
    sub-modules, so the hooks fire once per step.

    Example::

        from stable_baselines3 import PPO
        model = PPO.load("ppo_cartpole.zip")
        module, act_fn = from_sb3(model)
        analysis = policylens.analyze(module, env, act_fn=act_fn,
                                      layer="policy.mlp_extractor.policy_net.1")

    Pass explicit layer names: ``layers=None`` would also hook the value
    network of actor-critic policies.
    """
    policy = getattr(model, "policy", None)
    if not isinstance(policy, nn.Module):
        raise TypeError("expected a Stable-Baselines3 model with a `.policy` nn.Module")
    module = SB3PolicyLogits(policy)

    def act(obs: np.ndarray) -> Any:
        action, _ = model.predict(obs, deterministic=deterministic)
        return action.item() if np.ndim(action) == 0 else action

    return module, act
