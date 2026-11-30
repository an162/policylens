import numpy as np
import pytest
import torch

from policylens.sae import (
    SparseAutoencoder,
    evaluate_sae,
    feature_activations,
    train_sae,
)


def _sparse_data(n: int = 2000, d: int = 16, k: int = 32, seed: int = 0) -> np.ndarray:
    """Activations built from a few of ``k`` random directions per sample."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(k, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    codes = rng.exponential(1.0, size=(n, k)) * (rng.random((n, k)) < 0.08)
    return (codes @ dirs).astype(np.float32)


def test_train_sae_beats_mean_baseline_and_is_sparse() -> None:
    x = _sparse_data()
    res = train_sae(x, expansion=2, epochs=60, l1_coeff=1e-2)
    m = res.metrics
    assert m.explained_variance > 0.8
    assert m.l0 < 0.5 * m.n_features
    assert res.history[-1] < res.history[0]


def test_shapes_and_decoder_unit_norm() -> None:
    x = _sparse_data(n=300, d=8)
    res = train_sae(x, n_features=20, epochs=5)
    sae = res.sae
    assert sae.n_features == 20
    f = feature_activations(sae, x)
    assert f.shape == (300, 20)
    assert (f >= 0).all()
    norms = sae.W_dec.detach().norm(dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_higher_l1_gives_sparser_codes() -> None:
    x = _sparse_data()
    low = train_sae(x, expansion=2, epochs=40, l1_coeff=1e-3).metrics.l0
    high = train_sae(x, expansion=2, epochs=40, l1_coeff=5e-2).metrics.l0
    assert high < low


def test_deterministic_given_seed() -> None:
    x = _sparse_data(n=500)
    a = train_sae(x, epochs=5, seed=3).metrics.mse
    b = train_sae(x, epochs=5, seed=3).metrics.mse
    assert a == pytest.approx(b)


def test_resampling_runs_and_counts() -> None:
    x = _sparse_data(n=500)
    res = train_sae(x, expansion=4, epochs=20, l1_coeff=5e-2, resample_every=5)
    assert res.n_resampled >= 0
    assert np.isfinite(res.metrics.mse)


def test_save_load_roundtrip(tmp_path) -> None:
    x = _sparse_data(n=300, d=8)
    sae = train_sae(x, epochs=5).sae
    path = sae.save(tmp_path / "sae.pt")
    loaded = SparseAutoencoder.load(path)
    np.testing.assert_allclose(feature_activations(sae, x), feature_activations(loaded, x))
    assert evaluate_sae(loaded, x).mse == pytest.approx(evaluate_sae(sae, x).mse)


def test_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        train_sae(np.zeros(10, dtype=np.float32))
