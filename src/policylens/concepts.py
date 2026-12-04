"""Name sparse-autoencoder features as human concepts.

A feature is labelled with the candidate concept its activation correlates
with most strongly over a rollout. Candidates are built from what the
:class:`~policylens.recorder.Rollout` already records:

* every state variable ``v`` (``"pole_angle"``): the feature tracks ``v``
  (positive correlation, reported as ``"pole_angle ↑"``) or its opposite
  (``"pole_angle ↓"``);
* its magnitude ``|v|`` (``"|pole_angle|"``): the feature fires when ``v`` is
  far from zero in either direction, e.g. "pole far from upright";
* each discrete action ``a`` (``"action=1"``): the feature fires on steps
  where the policy chose ``a``.

Correlation is a deliberately simple, transparent criterion: it is easy to
explain, fast, and its number can be checked by eye. It finds *associations*,
not causes; :mod:`policylens.attribution` measures what a feature actually
contributes to decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from policylens.recorder import Rollout


@dataclass
class ConceptLabel:
    """The concept assigned to one SAE feature.

    Attributes:
        feature: Feature index in the SAE dictionary.
        concept: Human-readable label, e.g. ``"pole_angle ↑"`` or ``"action=1"``.
        correlation: Pearson correlation between the feature's activation
            and the concept's signal (sign included).
        frequency: Fraction of steps on which the feature is active.
        runner_up: Second-best concept and its correlation, to show how
            clear-cut the label is.
    """

    feature: int
    concept: str
    correlation: float
    frequency: float
    runner_up: tuple[str, float] | None = None

    @property
    def strength(self) -> float:
        """Absolute correlation of the chosen concept."""
        return abs(self.correlation)


def concept_signals(rollout: Rollout) -> dict[str, np.ndarray]:
    """Build the candidate concept signals ``{name: (N,) array}`` for a rollout."""
    signals: dict[str, np.ndarray] = {}
    for name, values in rollout.state.items():
        v = np.asarray(values, dtype=np.float64)
        signals[name] = v
        if np.any(v < 0):  # |v| only adds information for signed variables
            signals[f"|{name}|"] = np.abs(v)
    actions = np.asarray(rollout.actions)
    if actions.ndim == 1 and np.issubdtype(actions.dtype, np.integer):
        values = np.unique(actions)
        if len(values) > 1:
            for a in values:
                signals[f"action={int(a)}"] = (actions == a).astype(np.float64)
    return signals


def _correlations(feats: np.ndarray, signals: np.ndarray) -> np.ndarray:
    """Pearson correlation of each feature column with each signal column.

    Returns an ``(n_features, n_signals)`` matrix; constant columns give 0.
    """
    f = feats - feats.mean(axis=0)
    s = signals - signals.mean(axis=0)
    f_norm = np.linalg.norm(f, axis=0)
    s_norm = np.linalg.norm(s, axis=0)
    denom = np.outer(f_norm, s_norm)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (f.T @ s) / denom
    return np.nan_to_num(corr, nan=0.0)


def label_features(
    feature_acts: np.ndarray,
    rollout: Rollout,
    min_frequency: float = 0.001,
) -> list[ConceptLabel]:
    """Label every live SAE feature with its best-correlated concept.

    Args:
        feature_acts: ``(N, n_features)`` SAE feature activations for the
            rollout's steps (see :func:`policylens.sae.feature_activations`).
        rollout: The rollout the activations came from; its state variables
            and actions provide the candidate concepts.
        min_frequency: Features active on fewer steps than this fraction are
            skipped as dead.

    Returns:
        One :class:`ConceptLabel` per live feature, strongest label first.
    """
    feats = np.asarray(feature_acts, dtype=np.float64)
    if feats.ndim != 2 or len(feats) != len(rollout):
        raise ValueError(
            f"feature_acts must be (N={len(rollout)}, n_features), got {feats.shape}"
        )
    signals = concept_signals(rollout)
    if not signals:
        raise ValueError("rollout has no state variables or discrete actions to label with")
    names = list(signals)
    corr = _correlations(feats, np.stack([signals[n] for n in names], axis=1))
    freq = (feats > 0).mean(axis=0)

    # Action concepts count only when the feature fires *with* the action:
    # "fires when action 0 is NOT chosen" is just another action's concept.
    is_action = np.array([n.startswith("action=") for n in names])
    score = np.where(is_action, np.clip(corr, 0.0, None), np.abs(corr))

    labels: list[ConceptLabel] = []
    for i in np.flatnonzero(freq >= min_frequency):
        order = np.argsort(-score[i])
        best, second = order[0], order[1] if len(order) > 1 else None
        labels.append(
            ConceptLabel(
                feature=int(i),
                concept=_display(names[best], corr[i, best]),
                correlation=float(corr[i, best]),
                frequency=float(freq[i]),
                runner_up=None
                if second is None
                else (_display(names[second], corr[i, second]), float(corr[i, second])),
            )
        )
    labels.sort(key=lambda lab: -lab.strength)
    return labels


def _display(name: str, r: float) -> str:
    """Readable label: signed for state variables, plain for |v| and actions."""
    if name.startswith("|") or name.startswith("action="):
        return name if r >= 0 else f"low {name}"
    return f"{name} {'↑' if r >= 0 else '↓'}"


def md_cell(text: str) -> str:
    """Escape ``|`` so a concept like ``|x|`` stays inside one Markdown table cell."""
    return text.replace("|", "\\|")


def labels_to_markdown(labels: list[ConceptLabel], top: int | None = 15) -> str:
    """Render labels as a Markdown table (strongest first)."""
    rows = ["| feature | concept | correlation | active on | runner-up |",
            "|---:|---|---:|---:|---|"]
    for lab in labels[:top]:
        ru = f"{md_cell(lab.runner_up[0])} ({lab.runner_up[1]:+.2f})" if lab.runner_up else ""
        rows.append(
            f"| {lab.feature} | {md_cell(lab.concept)} | {lab.correlation:+.2f} | "
            f"{lab.frequency:.0%} | {ru} |"
        )
    return "\n".join(rows)
