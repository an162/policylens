"""PolicyLens: interpretability for reinforcement-learning policies."""

from policylens.recorder import ActivationRecorder, Rollout, greedy_act_fn, record_rollouts
from policylens.sae import SAEMetrics, SparseAutoencoder, train_sae

__version__ = "0.1.0.dev0"

__all__ = [
    "ActivationRecorder",
    "Rollout",
    "SAEMetrics",
    "SparseAutoencoder",
    "__version__",
    "greedy_act_fn",
    "record_rollouts",
    "train_sae",
]
