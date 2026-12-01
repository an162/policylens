import numpy as np
import pytest
import torch
from torch import nn

from policylens.attribution import (
    attribute_decisions,
    concept_attributions,
    mean_abs_contribution,
)
from policylens.concepts import concept_signals, label_features, labels_to_markdown
from policylens.recorder import Rollout, record_rollouts
from policylens.sae import feature_activations, train_sae


def _rollout(n: int = 400, seed: int = 0) -> Rollout:
    rng = np.random.default_rng(seed)
    speed = rng.normal(size=n).astype(np.float32)
    angle = rng.normal(size=n).astype(np.float32)
    return Rollout(
        observations=np.stack([speed, angle], axis=1),
        actions=(angle > 0).astype(np.int64),
        rewards=np.ones(n, dtype=np.float32),
        episode_ids=np.zeros(n, dtype=np.int64),
        steps=np.arange(n),
        dones=np.zeros(n, dtype=bool),
        state={"speed": speed, "angle": angle},
    )


def test_label_features_recovers_planted_concepts() -> None:
    r = _rollout()
    speed, angle = r.state["speed"], r.state["angle"]
    feats = np.stack(
        [
            np.maximum(speed, 0),  # fires with speed
            np.maximum(-angle, 0),  # fires when angle is negative
            np.abs(speed) + 0.01,  # fires when |speed| is large
            np.zeros_like(speed),  # dead
        ],
        axis=1,
    )
    labels = {lab.feature: lab for lab in label_features(feats, r)}
    assert set(labels) == {0, 1, 2}  # dead feature skipped
    assert labels[0].concept == "speed ↑"
    assert labels[1].concept in {"angle ↓", "action=0"}
    assert labels[2].concept == "|speed|"
    assert all(lab.strength > 0.6 for lab in labels.values())


def test_action_concepts_only_count_positive_correlation() -> None:
    r = _rollout()
    feats = (r.actions == 0).astype(np.float64)[:, None] * 2.0
    (lab,) = label_features(feats, r)
    assert lab.concept == "action=0"
    assert lab.correlation > 0


def test_concept_signals_and_markdown() -> None:
    r = _rollout()
    names = set(concept_signals(r))
    assert {"speed", "|speed|", "angle", "|angle|", "action=0", "action=1"} <= names
    md = labels_to_markdown(label_features(np.abs(r.observations), r))
    assert md.startswith("| feature | concept |")


def test_label_features_shape_check() -> None:
    with pytest.raises(ValueError):
        label_features(np.zeros((3, 2)), _rollout())


class _Policy(nn.Module):
    def __init__(self, nonlinear_head: bool) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.body = nn.Sequential(nn.Linear(2, 16), nn.ReLU())
        self.head = (
            nn.Sequential(nn.Linear(16, 8), nn.Tanh(), nn.Linear(8, 3))
            if nonlinear_head
            else nn.Linear(16, 3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class _Env:
    """Minimal Gymnasium-style env with a 2-d observation."""

    def __init__(self) -> None:
        self.rng = np.random.default_rng(0)
        self.t = 0

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.t = 0
        return self.rng.normal(size=2).astype(np.float32), {}

    def step(self, action):
        self.t += 1
        return self.rng.normal(size=2).astype(np.float32), 1.0, False, self.t >= 50, {}


@pytest.mark.parametrize("nonlinear", [False, True])
def test_attribution_is_complete(nonlinear: bool) -> None:
    model = _Policy(nonlinear)
    r = record_rollouts(
        _Env(),
        model,
        n_episodes=4,
        layers=["body.1"],
        state_fn=lambda env, obs, info: {"x0": obs[0], "x1": obs[1]},
    )
    sae = train_sae(r.activations["body.1"], expansion=2, epochs=30).sae
    att = attribute_decisions(model, r, "body.1", sae)
    n = len(r)
    assert att.feature_contrib.shape == (n, sae.n_features)
    assert att.completeness_gap() < 1e-4
    with torch.no_grad():
        logits = model(torch.as_tensor(r.observations))
    chosen = logits[np.arange(n), r.actions]
    expected = chosen - (logits.sum(1) - chosen) / 2
    np.testing.assert_allclose(att.margins, expected.numpy(), atol=1e-5)
    if not nonlinear:
        # Linear head: the remainder is only the constant bias part of the margin.
        bias = model.head.bias.detach().numpy()
        exp_rest = bias[r.actions] - (bias.sum() - bias[r.actions]) / 2
        b_part = (sae.b_dec / sae.scale).detach().numpy()
        w = model.head.weight.detach().numpy()
        w_margin = w[r.actions] - (w.sum(0) - w[r.actions]) / 2
        exp_rest = exp_rest + (w_margin * b_part).sum(1)
        np.testing.assert_allclose(att.rest, exp_rest, atol=1e-4)


def test_concept_attributions_sum_to_feature_total() -> None:
    model = _Policy(False)
    r = record_rollouts(
        _Env(), model, n_episodes=2, layers=["body.1"],
        state_fn=lambda env, obs, info: {"x0": obs[0], "x1": obs[1]},
    )
    sae = train_sae(r.activations["body.1"], expansion=2, epochs=20).sae
    att = attribute_decisions(model, r, "body.1", sae)
    labels = label_features(feature_activations(sae, r.activations["body.1"]), r)
    by_concept = concept_attributions(att, labels, min_strength=0.2)
    total = sum(by_concept.values())
    np.testing.assert_allclose(total, att.feature_contrib.sum(axis=1), atol=1e-5)
    ranked = mean_abs_contribution(by_concept)
    assert ranked == sorted(ranked, key=lambda kv: -kv[1])
    assert att.top_features(0, k=3)


def test_attribution_rejects_mismatched_model() -> None:
    model = _Policy(False)
    r = record_rollouts(_Env(), model, n_episodes=1, layers=["body.1"])
    sae = train_sae(r.activations["body.1"], expansion=2, epochs=5).sae
    other = _Policy(False)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(1.0)
    with pytest.raises(RuntimeError):
        attribute_decisions(other, r, "body.1", sae)
