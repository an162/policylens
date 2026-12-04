"""PolicyLens: interpretability for reinforcement-learning policies."""

from policylens.attribution import DecisionAttribution, attribute_decisions
from policylens.concepts import ConceptLabel, label_features
from policylens.pipeline import Analysis, analyze, run_demo, run_highway_demo
from policylens.recorder import ActivationRecorder, Rollout, greedy_act_fn, record_rollouts
from policylens.sae import SAEMetrics, SparseAutoencoder, train_sae

__version__ = "0.2.0"

__all__ = [
    "ActivationRecorder",
    "Analysis",
    "ConceptLabel",
    "DecisionAttribution",
    "Rollout",
    "SAEMetrics",
    "SparseAutoencoder",
    "__version__",
    "analyze",
    "attribute_decisions",
    "greedy_act_fn",
    "label_features",
    "record_rollouts",
    "run_demo",
    "run_highway_demo",
    "train_sae",
]
