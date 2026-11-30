"""Sparse autoencoders (SAEs) for decomposing policy activations into features.

An SAE learns an overcomplete dictionary of directions in a layer's activation
space such that every activation vector is reconstructed from only a few of
them. Each dictionary direction is a candidate *feature* the policy uses; later
stages name features as concepts and attribute decisions to them.

The model follows the standard recipe used in recent interpretability work:

* encoder ``f = ReLU(W_enc (x - b_dec) + b_enc)``, decoder ``x_hat = W_dec f + b_dec``;
* loss = mean squared reconstruction error + ``l1_coeff`` * L1 of ``f``
  weighted by each decoder column's norm (so the penalty can't be dodged by
  shrinking codes and growing decoder weights);
* inputs are scaled by one scalar so their mean squared norm equals their
  dimension, making ``l1_coeff`` comparable across layers;
* optionally, features that stop firing ("dead" features) are periodically
  re-initialised towards inputs the model reconstructs worst.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn


class SparseAutoencoder(nn.Module):
    """A one-layer ReLU sparse autoencoder.

    Args:
        d_in: Width of the activations it is trained on.
        n_features: Number of dictionary features (usually a multiple of ``d_in``).
        scale: Scalar the raw activations are multiplied by before encoding
            (set by :func:`train_sae`; ``1.0`` means raw activations).
    """

    def __init__(self, d_in: int, n_features: int, scale: float = 1.0) -> None:
        super().__init__()
        self.d_in = d_in
        self.n_features = n_features
        self.register_buffer("scale", torch.tensor(float(scale)))
        w = torch.randn(d_in, n_features)
        w = w / w.norm(dim=0, keepdim=True)
        self.W_dec = nn.Parameter(w.clone())  # (d_in, n_features)
        self.W_enc = nn.Parameter(w.t().clone())  # (n_features, d_in)
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Map raw activations ``(N, d_in)`` to feature activations ``(N, n_features)``."""
        x = x * self.scale
        return torch.relu((x - self.b_dec) @ self.W_enc.t() + self.b_enc)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        """Map feature activations back to raw activation space."""
        return (f @ self.W_dec.t() + self.b_dec) / self.scale

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(reconstruction, feature_activations)``."""
        f = self.encode(x)
        return self.decode(f), f

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Rescale decoder columns to unit norm (keeps features comparable)."""
        self.W_dec.data /= self.W_dec.data.norm(dim=0, keepdim=True).clamp_min(1e-8)

    def save(self, path: str | Path) -> Path:
        """Save weights and shape to ``path`` (a ``.pt`` file)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"d_in": self.d_in, "n_features": self.n_features, "state_dict": self.state_dict()},
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> SparseAutoencoder:
        """Load an SAE written by :meth:`save`."""
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        sae = cls(ckpt["d_in"], ckpt["n_features"])
        sae.load_state_dict(ckpt["state_dict"])
        sae.eval()
        return sae


@dataclass
class SAEMetrics:
    """Quality metrics of an SAE on a set of activations.

    Attributes:
        explained_variance: ``1 - MSE / Var(x)``; 1.0 is perfect, 0.0 is no
            better than always predicting the mean activation.
        mse: Mean squared reconstruction error in raw activation units.
        l0: Average number of features active (> 0) per input.
        dead_fraction: Fraction of features that never fire on these inputs.
        n_features: Dictionary size.
    """

    explained_variance: float
    mse: float
    l0: float
    dead_fraction: float
    n_features: int

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class SAETrainingResult:
    """What :func:`train_sae` returns: the model, its metrics and the loss curve."""

    sae: SparseAutoencoder
    metrics: SAEMetrics
    history: list[float] = field(default_factory=list)
    n_resampled: int = 0


@torch.no_grad()
def evaluate_sae(sae: SparseAutoencoder, activations: np.ndarray) -> SAEMetrics:
    """Compute :class:`SAEMetrics` of ``sae`` on ``activations`` ``(N, d_in)``."""
    x = torch.as_tensor(activations, dtype=torch.float32)
    x_hat, f = sae(x)
    mse = float(((x_hat - x) ** 2).mean())
    var = float(((x - x.mean(dim=0)) ** 2).mean())
    return SAEMetrics(
        explained_variance=1.0 - mse / var if var > 0 else float("nan"),
        mse=mse,
        l0=float((f > 0).float().sum(dim=1).mean()),
        dead_fraction=float(((f > 0).sum(dim=0) == 0).float().mean()),
        n_features=sae.n_features,
    )


def _resample_dead(
    sae: SparseAutoencoder, xs: torch.Tensor, dead: torch.Tensor, gen: torch.Generator
) -> int:
    """Re-initialise dead features towards poorly reconstructed (scaled) inputs."""
    idx = torch.nonzero(dead).flatten()
    if idx.numel() == 0:
        return 0
    with torch.no_grad():
        f = torch.relu((xs - sae.b_dec) @ sae.W_enc.t() + sae.b_enc)
        err = ((f @ sae.W_dec.t() + sae.b_dec - xs) ** 2).sum(dim=1)
        probs = err / err.sum() if err.sum() > 0 else torch.full_like(err, 1 / len(err))
        pick = torch.multinomial(probs, idx.numel(), replacement=True, generator=gen)
        dirs = xs[pick] - sae.b_dec
        dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-8)
        alive = ~dead
        enc_norm = sae.W_enc[alive].norm(dim=1).mean() if alive.any() else torch.tensor(1.0)
        sae.W_dec.data[:, idx] = dirs.t()
        sae.W_enc.data[idx] = dirs * enc_norm
        # Bias so each new feature fires only on inputs close to its seed input
        # (projection above the 90th percentile), not on half of all inputs.
        proj = (xs - sae.b_dec) @ sae.W_enc.data[idx].t()
        sae.b_enc.data[idx] = -torch.quantile(proj, 0.9, dim=0)
    return int(idx.numel())


def train_sae(
    activations: np.ndarray,
    expansion: float = 4.0,
    n_features: int | None = None,
    l1_coeff: float = 1e-2,
    epochs: int = 200,
    batch_size: int = 256,
    lr: float = 1e-3,
    resample_every: int | None = None,
    seed: int = 0,
    verbose: bool = False,
) -> SAETrainingResult:
    """Train a :class:`SparseAutoencoder` on recorded activations.

    Args:
        activations: ``(N, d_in)`` array, e.g. ``rollout.activations["net.3"]``.
        expansion: Dictionary size as a multiple of ``d_in`` (ignored if
            ``n_features`` is given).
        n_features: Explicit dictionary size.
        l1_coeff: Sparsity penalty; higher gives fewer active features per
            input at the cost of reconstruction quality.
        epochs: Passes over the data.
        batch_size: Mini-batch size.
        lr: Adam learning rate.
        resample_every: Re-initialise features that were dead during the last
            ``resample_every`` epochs; ``None`` (default) disables it. No
            resampling happens in the final quarter of training. On the
            CartPole demo resampling lowered sparsity without improving
            reconstruction, so it is off by default; it tends to help on
            larger layers where many features die early.
        seed: Seed for initialisation, shuffling and resampling.
        verbose: Print progress.

    Returns:
        A :class:`SAETrainingResult` with the trained SAE (in eval mode),
        its metrics on ``activations`` and the per-epoch loss history.
    """
    x = np.asarray(activations, dtype=np.float32)
    if x.ndim != 2 or len(x) < 2:
        raise ValueError(f"expected activations of shape (N>=2, d_in), got {x.shape}")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    d_in = x.shape[1]
    n_feat = int(n_features or max(1, round(expansion * d_in)))

    xt = torch.from_numpy(x)
    mean_sq_norm = float((xt**2).sum(dim=1).mean())
    scale = (d_in / mean_sq_norm) ** 0.5 if mean_sq_norm > 0 else 1.0
    sae = SparseAutoencoder(d_in, n_feat, scale=scale)
    xs = xt * scale
    with torch.no_grad():
        sae.b_dec.data = xs.mean(dim=0)

    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    history: list[float] = []
    fired = torch.zeros(n_feat, dtype=torch.bool)
    n_resampled = 0
    stop_resampling = int(epochs * 0.75)

    for epoch in range(epochs):
        perm = torch.randperm(len(xs), generator=gen)
        total = 0.0
        for start in range(0, len(xs), batch_size):
            b = xs[perm[start : start + batch_size]]
            f = torch.relu((b - sae.b_dec) @ sae.W_enc.t() + sae.b_enc)
            recon = f @ sae.W_dec.t() + sae.b_dec
            mse = ((recon - b) ** 2).sum(dim=1).mean() / d_in
            l1 = (f * sae.W_dec.norm(dim=0)).sum(dim=1).mean()
            loss = mse + l1_coeff * l1
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize_decoder()
            fired |= (f > 0).any(dim=0).detach()
            total += float(loss.detach()) * len(b)
        history.append(total / len(xs))

        if resample_every and (epoch + 1) % resample_every == 0:
            if epoch + 1 <= stop_resampling:
                n = _resample_dead(sae, xs, ~fired, gen)
                if n:
                    n_resampled += n
                    opt = torch.optim.Adam(sae.parameters(), lr=lr)
            fired.zero_()
        if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:4d}  loss {history[-1]:.4f}")

    sae.eval()
    return SAETrainingResult(
        sae=sae, metrics=evaluate_sae(sae, x), history=history, n_resampled=n_resampled
    )


@torch.no_grad()
def feature_activations(sae: SparseAutoencoder, activations: np.ndarray) -> np.ndarray:
    """Encode raw activations ``(N, d_in)`` into feature activations ``(N, n_features)``."""
    return sae.encode(torch.as_tensor(activations, dtype=torch.float32)).numpy()
