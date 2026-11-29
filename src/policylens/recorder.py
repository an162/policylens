"""Record a policy's internal activations while it acts in an environment.

The recorder attaches PyTorch forward hooks to named sub-modules of a policy
network, runs episodes in a Gymnasium environment, and stores, for every step,
the observation, chosen action, reward, a few environment-state values and the
activations of each hooked layer. The result is a :class:`Rollout`, a flat,
NumPy-backed dataset that the later stages (sparse autoencoders, concept
labelling, attribution) consume.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import nn

ActFn = Callable[[np.ndarray], Any]
StateFn = Callable[[gym.Env, np.ndarray, dict[str, Any]], dict[str, float]]


@dataclass
class Rollout:
    """Step-level record of one or more episodes.

    All arrays share the same first dimension ``N`` (total number of steps).

    Attributes:
        observations: ``(N, obs_dim)`` observations the policy saw.
        actions: ``(N,)`` or ``(N, act_dim)`` actions it took.
        rewards: ``(N,)`` rewards received after each action.
        episode_ids: ``(N,)`` integer episode index of each step.
        steps: ``(N,)`` step index within its episode.
        dones: ``(N,)`` True on the last step of an episode.
        activations: layer name -> ``(N, width)`` flattened activations.
        state: variable name -> ``(N,)`` environment-state values used later
            for concept labelling (e.g. ``cart_position``).
    """

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    episode_ids: np.ndarray
    steps: np.ndarray
    dones: np.ndarray
    activations: dict[str, np.ndarray] = field(default_factory=dict)
    state: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.observations.shape[0])

    @property
    def n_episodes(self) -> int:
        """Number of distinct episodes in the rollout."""
        return int(np.unique(self.episode_ids).size)

    def episode_returns(self) -> np.ndarray:
        """Undiscounted return of each episode, ordered by episode id."""
        ids = np.unique(self.episode_ids)
        return np.array([self.rewards[self.episode_ids == i].sum() for i in ids])

    def episode(self, episode_id: int) -> Rollout:
        """Return the sub-rollout belonging to a single episode."""
        mask = self.episode_ids == episode_id
        if not mask.any():
            raise KeyError(f"episode {episode_id} not in rollout")
        return self._select(mask)

    def _select(self, mask: np.ndarray) -> Rollout:
        return Rollout(
            observations=self.observations[mask],
            actions=self.actions[mask],
            rewards=self.rewards[mask],
            episode_ids=self.episode_ids[mask],
            steps=self.steps[mask],
            dones=self.dones[mask],
            activations={k: v[mask] for k, v in self.activations.items()},
            state={k: v[mask] for k, v in self.state.items()},
        )

    def save(self, path: str | Path) -> Path:
        """Save to a compressed ``.npz`` file and return its path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "observations": self.observations,
            "actions": self.actions,
            "rewards": self.rewards,
            "episode_ids": self.episode_ids,
            "steps": self.steps,
            "dones": self.dones,
        }
        arrays.update({f"act::{k}": v for k, v in self.activations.items()})
        arrays.update({f"state::{k}": v for k, v in self.state.items()})
        np.savez_compressed(path, **arrays)
        return path if path.suffix == ".npz" else path.with_suffix(path.suffix + ".npz")

    @classmethod
    def load(cls, path: str | Path) -> Rollout:
        """Load a rollout previously written by :meth:`save`."""
        with np.load(Path(path)) as data:
            files = data.files
            return cls(
                observations=data["observations"],
                actions=data["actions"],
                rewards=data["rewards"],
                episode_ids=data["episode_ids"],
                steps=data["steps"],
                dones=data["dones"],
                activations={f[5:]: data[f] for f in files if f.startswith("act::")},
                state={f[7:]: data[f] for f in files if f.startswith("state::")},
            )


class ActivationRecorder:
    """Capture outputs of named sub-modules of a PyTorch policy.

    Use it as a context manager so hooks are always removed::

        with ActivationRecorder(model, ["net.1", "net.3"]) as rec:
            model(obs)
            acts = rec.pop()   # {"net.1": array(...), "net.3": array(...)}

    Args:
        model: The policy network (any ``nn.Module``).
        layers: Names of sub-modules (as in ``model.named_modules()``) to hook.
            If ``None``, every activation-function module (ReLU, Tanh, ...)
            is hooked, which is usually what interpretability work wants.
    """

    _ACTIVATIONS = (nn.ReLU, nn.Tanh, nn.GELU, nn.SiLU, nn.ELU, nn.LeakyReLU, nn.Sigmoid)

    def __init__(self, model: nn.Module, layers: Sequence[str] | None = None) -> None:
        self.model = model
        modules = dict(model.named_modules())
        if layers is None:
            layers = [n for n, m in modules.items() if isinstance(m, self._ACTIVATIONS)]
            if not layers:
                raise ValueError(
                    "No activation modules found; pass `layers` explicitly. "
                    f"Available: {[n for n in modules if n]}"
                )
        missing = [n for n in layers if n not in modules]
        if missing:
            raise KeyError(f"Unknown layer(s) {missing}. Available: {[n for n in modules if n]}")
        self.layers: list[str] = list(layers)
        self._modules = modules
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._buffer: dict[str, torch.Tensor] = {}

    def _hook(self, name: str) -> Callable[..., None]:
        def fn(_module: nn.Module, _inp: Any, out: Any) -> None:
            if isinstance(out, tuple):
                out = out[0]
            self._buffer[name] = out.detach().reshape(out.shape[0], -1).cpu()

        return fn

    def attach(self) -> ActivationRecorder:
        """Register the forward hooks (idempotent)."""
        if not self._handles:
            for name in self.layers:
                self._handles.append(self._modules[name].register_forward_hook(self._hook(name)))
        return self

    def detach(self) -> None:
        """Remove all hooks."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def pop(self) -> dict[str, np.ndarray]:
        """Return activations from the latest forward pass and clear the buffer."""
        out = {k: v.numpy() for k, v in self._buffer.items()}
        self._buffer.clear()
        return out

    def __enter__(self) -> ActivationRecorder:
        return self.attach()

    def __exit__(self, *exc: object) -> None:
        self.detach()


def greedy_act_fn(model: nn.Module) -> ActFn:
    """Build an action function that runs ``model`` and takes the arg-max logit."""

    def act(obs: np.ndarray) -> int:
        with torch.no_grad():
            logits = model(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(torch.argmax(logits, dim=-1).item())

    return act


def record_rollouts(
    env: gym.Env,
    model: nn.Module,
    n_episodes: int = 10,
    act_fn: ActFn | None = None,
    layers: Sequence[str] | None = None,
    state_fn: StateFn | None = None,
    seed: int | None = 0,
    max_steps: int | None = None,
) -> Rollout:
    """Run ``n_episodes`` and record activations at every step.

    Args:
        env: A Gymnasium environment.
        model: The policy network whose layers are hooked.
        n_episodes: Number of episodes to run.
        act_fn: Maps a single observation to an action. It must call ``model``
            (directly or indirectly) exactly once per step so the hooks fire.
            Defaults to :func:`greedy_act_fn` (arg-max over discrete logits).
        layers: Layers to record; see :class:`ActivationRecorder`.
        state_fn: Optional ``(env, obs, info) -> {name: value}`` giving extra
            environment-state variables to log for concept labelling.
        seed: Seed for the first ``env.reset``; episode ``i`` uses ``seed + i``.
        max_steps: Optional cap on steps per episode.

    Returns:
        A :class:`Rollout` with one row per environment step.
    """
    act_fn = act_fn or greedy_act_fn(model)
    obs_l, act_l, rew_l, ep_l, step_l, done_l = [], [], [], [], [], []
    acts_l: dict[str, list[np.ndarray]] = {}
    state_l: dict[str, list[float]] = {}

    model.eval()
    with ActivationRecorder(model, layers) as rec:
        for ep in range(n_episodes):
            obs, info = env.reset(seed=None if seed is None else seed + ep)
            t, done = 0, False
            while not done:
                action = act_fn(obs)
                captured = rec.pop()
                if not captured:
                    raise RuntimeError("act_fn did not call the model: no activations captured")
                if state_fn is not None:
                    for k, v in state_fn(env, obs, info).items():
                        state_l.setdefault(k, []).append(float(v))
                for k, v in captured.items():
                    acts_l.setdefault(k, []).append(v[0])
                obs_l.append(np.asarray(obs, dtype=np.float32).reshape(-1))
                act_l.append(np.asarray(action))
                obs, reward, terminated, truncated, info = env.step(action)
                t += 1
                done = bool(terminated or truncated) or (max_steps is not None and t >= max_steps)
                rew_l.append(float(reward))
                ep_l.append(ep)
                step_l.append(t - 1)
                done_l.append(done)

    return Rollout(
        observations=np.stack(obs_l),
        actions=np.stack(act_l),
        rewards=np.asarray(rew_l, dtype=np.float32),
        episode_ids=np.asarray(ep_l, dtype=np.int64),
        steps=np.asarray(step_l, dtype=np.int64),
        dones=np.asarray(done_l, dtype=bool),
        activations={k: np.stack(v).astype(np.float32) for k, v in acts_l.items()},
        state={k: np.asarray(v, dtype=np.float32) for k, v in state_l.items()},
    )
