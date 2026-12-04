"""Run the whole PolicyLens analysis in one call.

``analyze`` goes from a policy and an environment to an :class:`Analysis`:
record rollouts, train a sparse autoencoder on one layer, label its features
as concepts and attribute every decision to them. The dashboard
(:mod:`policylens.dashboard`) and the audit report (:mod:`policylens.report`)
are both rendered from an :class:`Analysis`, so they always show the same
numbers.
"""

from __future__ import annotations

import inspect
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from policylens.attribution import (
    DecisionAttribution,
    attribute_decisions,
    concept_attributions,
    mean_abs_contribution,
)
from policylens.concepts import ConceptLabel, label_features
from policylens.recorder import ActFn, Rollout, StateFn, record_rollouts
from policylens.sae import SAEMetrics, SparseAutoencoder, feature_activations, train_sae


@dataclass
class Analysis:
    """Everything PolicyLens computed about one policy.

    Attributes:
        rollout: The recorded steps.
        layer: The layer the SAE was trained on.
        sae: The trained sparse autoencoder.
        sae_metrics: Its reconstruction/sparsity metrics on ``rollout``.
        feature_acts: ``(N, n_features)`` SAE feature activations.
        labels: Concept label per live feature, strongest first.
        attribution: Per-step decision attribution.
        concept_contrib: ``{concept: (N,)}`` contributions, features grouped
            by label (labels weaker than ``min_label_strength`` are pooled
            as ``"unlabelled"``).
        min_label_strength: The |correlation| threshold used for grouping.
        action_names: Optional names for discrete actions.
        meta: Free-form provenance (env id, seed, versions, timings).
    """

    rollout: Rollout
    layer: str
    sae: SparseAutoencoder
    sae_metrics: SAEMetrics
    feature_acts: np.ndarray
    labels: list[ConceptLabel]
    attribution: DecisionAttribution
    concept_contrib: dict[str, np.ndarray]
    min_label_strength: float
    action_names: dict[int, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def concept_ranking(self) -> list[tuple[str, float]]:
        """Concepts by mean |contribution| to the decision margin, largest first."""
        return mean_abs_contribution(self.concept_contrib)

    def action_name(self, action: int) -> str:
        return self.action_names.get(int(action), f"action {int(action)}")

    def strong_labels(self) -> list[ConceptLabel]:
        return [lab for lab in self.labels if lab.strength >= self.min_label_strength]

    def labelled_share(self) -> float:
        """Share of total |feature contribution| carried by strongly labelled features."""
        fc = np.abs(self.attribution.feature_contrib)
        total = fc.sum()
        if total == 0:
            return 0.0
        idx = [lab.feature for lab in self.strong_labels()]
        return float(fc[:, idx].sum() / total) if idx else 0.0


def analyze(
    policy: nn.Module,
    env: gym.Env,
    layer: str,
    n_episodes: int = 5,
    state_fn: StateFn | None = None,
    act_fn: ActFn | None = None,
    seed: int = 0,
    min_label_strength: float = 0.3,
    action_names: dict[int, str] | None = None,
    sae_kwargs: dict[str, Any] | None = None,
    extra_layers: Sequence[str] = (),
    env_id: str | None = None,
) -> Analysis:
    """Record, train an SAE, label features and attribute decisions.

    Args:
        policy: PyTorch policy mapping observations to discrete-action logits.
        env: Gymnasium environment.
        layer: Layer (name in ``policy.named_modules()``) to analyse.
        n_episodes: Episodes to record.
        state_fn: Environment-state variables for concept labelling.
        act_fn: Action function (default: greedy over logits).
        seed: Seed for episodes and SAE training.
        min_label_strength: |correlation| needed for a feature's label to be
            used when grouping contributions by concept.
        action_names: Optional readable names for actions.
        sae_kwargs: Extra arguments for :func:`policylens.sae.train_sae`.
        extra_layers: Additional layers to record (not analysed).
        env_id: Name of the environment for provenance.
    """
    t0 = time.perf_counter()
    rollout = record_rollouts(
        env,
        policy,
        n_episodes=n_episodes,
        act_fn=act_fn,
        layers=[layer, *extra_layers],
        state_fn=state_fn,
        seed=seed,
    )
    t1 = time.perf_counter()
    result = train_sae(rollout.activations[layer], seed=seed, **(sae_kwargs or {}))
    t2 = time.perf_counter()
    feats = feature_activations(result.sae, rollout.activations[layer])
    labels = label_features(feats, rollout)
    attribution = attribute_decisions(policy, rollout, layer, result.sae)
    contrib = concept_attributions(attribution, labels, min_strength=min_label_strength)
    t3 = time.perf_counter()
    spec = getattr(env, "spec", None)
    meta = {
        "env_id": env_id or (spec.id if spec is not None else type(env).__name__),
        "policy": type(policy).__name__,
        "layer_width": int(rollout.activations[layer].shape[1]),
        "n_steps": len(rollout),
        "n_episodes": rollout.n_episodes,
        "seed": seed,
        "sae_settings": {**_train_sae_defaults(), **(sae_kwargs or {})},
        "seconds": {
            "record": round(t1 - t0, 2),
            "sae": round(t2 - t1, 2),
            "labels_and_attribution": round(t3 - t2, 2),
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
    }
    return Analysis(
        rollout=rollout,
        layer=layer,
        sae=result.sae,
        sae_metrics=result.metrics,
        feature_acts=feats,
        labels=labels,
        attribution=attribution,
        concept_contrib=contrib,
        min_label_strength=min_label_strength,
        action_names=dict(action_names or {}),
        meta=meta,
    )


def _train_sae_defaults() -> dict[str, Any]:
    keep = ("expansion", "l1_coeff", "epochs", "batch_size", "lr", "resample_every")
    params = inspect.signature(train_sae).parameters
    return {k: params[k].default for k in keep}


def run_demo(n_episodes: int = 5, seed: int = 0) -> Analysis:
    """Analyse the bundled CartPole demo policy (CPU, a few seconds)."""
    from policylens import __version__
    from policylens.demo import ENV_ID, cartpole_state, load_demo_policy, make_env

    analysis = analyze(
        load_demo_policy(),
        make_env(),
        layer="net.3",
        n_episodes=n_episodes,
        state_fn=cartpole_state,
        seed=seed,
        action_names={0: "push left", 1: "push right"},
        env_id=ENV_ID,
    )
    analysis.meta["policy"] = "bundled CartPole demo MLP (4-64-64-2)"
    analysis.meta["versions"]["policylens"] = __version__
    return analysis


def run_highway_demo(n_episodes: int = 30, seed: int = 0) -> Analysis:
    """Analyse the bundled highway-env driving policy (needs the ``highway`` extra).

    Records ``n_episodes`` greedy episodes of ``highway-fast-v0`` (30 decisions
    each unless the car crashes), trains the SAE on the policy's second hidden
    layer and names its features with the driving state from
    :func:`policylens.highway.highway_state`.
    """
    from policylens import __version__
    from policylens.highway import (
        ACTION_NAMES,
        ENV_ID,
        HIDDEN,
        highway_state,
        load_highway_policy,
        make_env,
    )

    analysis = analyze(
        load_highway_policy(),
        make_env(),
        layer="net.4",
        n_episodes=n_episodes,
        state_fn=highway_state,
        seed=seed,
        action_names=ACTION_NAMES,
        # The 256-unit layer is denser than CartPole's: a 2x dictionary with a
        # lighter L1 penalty keeps ~99% of the variance (tuned on the bundled policy).
        sae_kwargs={"expansion": 2.0, "l1_coeff": 1e-3},
        env_id=ENV_ID,
    )
    analysis.meta["policy"] = f"bundled highway-env DQN Q-network (25-{HIDDEN}-{HIDDEN}-5)"
    analysis.meta["versions"]["policylens"] = __version__
    return analysis

