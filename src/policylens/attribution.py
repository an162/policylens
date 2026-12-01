"""Attribute each decision of a policy to sparse-autoencoder features and concepts.

For a recorded step, let ``h`` be the activation of the hooked layer and
``m(h)`` the *decision margin*: the chosen action's logit minus the mean of the
other actions' logits ("how strongly did the policy prefer what it did?").
The SAE writes ``h`` as a sum of feature directions plus a reconstruction
error::

    h = sum_i f_i * d_i  +  b  +  e        (d_i = decoder column / input scale)

Each part's contribution is its dot product with the gradient ``g = dm/dh``
at the actual ``h``::

    contribution_i = f_i * (d_i · g),   error = e · g,   rest = m - sum - error

If everything after the hooked layer is linear (true for the demo policy,
whose last hidden ReLU feeds one ``nn.Linear``), this is *exact*: ``rest`` is
just the constant bias part. For a nonlinear head it is the standard first-order
(gradient × input) approximation and ``rest`` also holds the nonlinear part,
so it is always reported rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from policylens.concepts import ConceptLabel
from policylens.recorder import Rollout
from policylens.sae import SparseAutoencoder


@dataclass
class DecisionAttribution:
    """Per-step attribution of decision margins.

    Attributes:
        margins: ``(N,)`` decision margin of each step.
        feature_contrib: ``(N, n_features)`` contribution of each SAE feature.
        error_contrib: ``(N,)`` contribution of the SAE reconstruction error.
        rest: ``(N,)`` everything else (constant bias parts, plus the
            nonlinear remainder when the head after the layer is nonlinear).
        actions: ``(N,)`` the chosen actions.
    """

    margins: np.ndarray
    feature_contrib: np.ndarray
    error_contrib: np.ndarray
    rest: np.ndarray
    actions: np.ndarray

    def completeness_gap(self) -> float:
        """Largest |margin - (features + error + rest)|; ~0 by construction."""
        total = self.feature_contrib.sum(axis=1) + self.error_contrib + self.rest
        return float(np.abs(self.margins - total).max())

    def top_features(self, step: int, k: int = 5) -> list[tuple[int, float]]:
        """The ``k`` features with the largest |contribution| at ``step``."""
        row = self.feature_contrib[step]
        idx = np.argsort(-np.abs(row))[:k]
        return [(int(i), float(row[i])) for i in idx if row[i] != 0]


def _layer_module(model: nn.Module, layer: str) -> nn.Module:
    modules = dict(model.named_modules())
    if layer not in modules:
        raise KeyError(f"Unknown layer {layer!r}. Available: {[n for n in modules if n]}")
    return modules[layer]


def attribute_decisions(
    model: nn.Module,
    rollout: Rollout,
    layer: str,
    sae: SparseAutoencoder,
    batch_size: int = 1024,
) -> DecisionAttribution:
    """Attribute every recorded decision to the SAE's features.

    Args:
        model: The policy network; it must map a batch of observations to
            discrete-action logits ``(B, n_actions)``.
        rollout: Recorded rollout with ``layer`` in ``rollout.activations``.
        layer: Name of the hooked layer the SAE was trained on.
        sae: The trained sparse autoencoder.
        batch_size: Steps processed per forward/backward pass.

    Returns:
        A :class:`DecisionAttribution`.
    """
    if layer not in rollout.activations:
        raise KeyError(f"layer {layer!r} not recorded; have {list(rollout.activations)}")
    actions = np.asarray(rollout.actions)
    if actions.ndim != 1 or not np.issubdtype(actions.dtype, np.integer):
        raise ValueError("attribution currently supports discrete (integer) actions only")

    module = _layer_module(model, layer)
    model.eval()
    sae.eval()
    scale = float(sae.scale)
    d = (sae.W_dec / scale).detach()  # (d_in, F) feature directions in raw units

    captured: dict[str, torch.Tensor] = {}

    def hook(_m: nn.Module, _i: object, out: torch.Tensor) -> torch.Tensor:
        # Replace the layer output by a leaf tensor so we can take dm/dh.
        h = out.detach().reshape(out.shape[0], -1).clone().requires_grad_(True)
        captured["h"] = h
        return h.reshape(out.shape)

    margins, feat_c, err_c, rest = [], [], [], []
    for start in range(0, len(rollout), batch_size):
        sl = slice(start, start + batch_size)
        obs = torch.as_tensor(rollout.observations[sl], dtype=torch.float32)
        act = torch.as_tensor(actions[sl], dtype=torch.long)
        h_rec = torch.as_tensor(rollout.activations[layer][sl], dtype=torch.float32)

        handle = module.register_forward_hook(hook)
        try:
            logits = model(obs)
        finally:
            handle.remove()
        h = captured["h"]
        if not torch.allclose(h.detach(), h_rec, atol=1e-4):
            raise RuntimeError(
                "re-computed activations differ from the recorded ones; "
                "was the rollout recorded with this model?"
            )
        chosen = logits.gather(1, act[:, None]).squeeze(1)
        n_act = logits.shape[1]
        others = (logits.sum(dim=1) - chosen) / max(n_act - 1, 1)
        margin = chosen - others
        (grad,) = torch.autograd.grad(margin.sum(), h)

        with torch.no_grad():
            f = sae.encode(h)
            fc = f * (grad @ d)  # (B, F)
            h_hat = sae.decode(f)
            ec = ((h - h_hat) * grad).sum(dim=1)
            r = margin - fc.sum(dim=1) - ec
        margins.append(margin.detach().numpy())
        feat_c.append(fc.numpy())
        err_c.append(ec.numpy())
        rest.append(r.numpy())

    return DecisionAttribution(
        margins=np.concatenate(margins),
        feature_contrib=np.concatenate(feat_c),
        error_contrib=np.concatenate(err_c),
        rest=np.concatenate(rest),
        actions=actions,
    )


def concept_attributions(
    attribution: DecisionAttribution,
    labels: list[ConceptLabel],
    min_strength: float = 0.0,
) -> dict[str, np.ndarray]:
    """Sum feature contributions by concept label.

    Features without a label (dead) or with a label weaker than
    ``min_strength`` (|correlation|) are pooled under ``"unlabelled"``.

    Returns:
        ``{concept: (N,) contribution}``; the values add up to the features'
        total contribution at every step.
    """
    by_feature = {lab.feature: lab for lab in labels}
    out: dict[str, np.ndarray] = {}
    n = attribution.feature_contrib.shape[0]
    for i in range(attribution.feature_contrib.shape[1]):
        lab = by_feature.get(i)
        name = lab.concept if lab is not None and lab.strength >= min_strength else "unlabelled"
        out.setdefault(name, np.zeros(n))
        out[name] = out[name] + attribution.feature_contrib[:, i]
    return out


def mean_abs_contribution(contribs: dict[str, np.ndarray]) -> list[tuple[str, float]]:
    """Rank concepts by mean |contribution| per step, largest first."""
    ranked = [(k, float(np.abs(v).mean())) for k, v in contribs.items()]
    return sorted(ranked, key=lambda kv: -kv[1])
