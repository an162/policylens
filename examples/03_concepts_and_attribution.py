"""Name the SAE features as concepts and explain the policy's decisions with them.

Usage:
    python examples/03_concepts_and_attribution.py
"""

import numpy as np

from policylens import record_rollouts, train_sae
from policylens.attribution import (
    attribute_decisions,
    concept_attributions,
    mean_abs_contribution,
)
from policylens.concepts import label_features, labels_to_markdown
from policylens.demo import cartpole_state, load_demo_policy, make_env
from policylens.sae import feature_activations

LAYER = "net.3"
ACTIONS = {0: "push left", 1: "push right"}

policy = load_demo_policy()
rollout = record_rollouts(make_env(), policy, n_episodes=5, state_fn=cartpole_state, seed=0)
sae = train_sae(rollout.activations[LAYER], seed=0).sae
feats = feature_activations(sae, rollout.activations[LAYER])

# 1. Label features with concepts.
labels = label_features(feats, rollout)
strong = [lab for lab in labels if lab.strength >= 0.5]
print(f"{len(labels)} live features; {len(strong)} have a concept with |correlation| >= 0.5")
print(labels_to_markdown(labels, top=10))

# 2. Attribute every decision to features, then to concepts.
att = attribute_decisions(policy, rollout, LAYER, sae)
print(f"\ncompleteness gap (max |margin - sum of parts|): {att.completeness_gap():.1e}")
total = np.abs(att.feature_contrib).sum()
share = np.abs(att.feature_contrib[:, [lab.feature for lab in strong]]).sum() / total
print(f"share of total |feature contribution| from strongly labelled features: {share:.0%}")

by_concept = concept_attributions(att, labels, min_strength=0.3)
print("\nconcepts ranked by mean |contribution| to the decision margin:")
for name, value in mean_abs_contribution(by_concept)[:6]:
    print(f"  {name:28s} {value:.3f}")

# 3. Explain one decision.
step = 100
obs = rollout.observations[step]
print(f"\nstep {step}: action = {ACTIONS[int(att.actions[step])]}, "
      f"margin {att.margins[step]:+.2f}, pole_angular_velocity {obs[3]:+.2f}")
row = sorted(((k, v[step]) for k, v in by_concept.items()), key=lambda kv: -abs(kv[1]))
for name, value in row[:4]:
    print(f"  {name:28s} {value:+.2f}")
print(f"  {'SAE error':28s} {att.error_contrib[step]:+.2f}")
print(f"  {'bias':28s} {att.rest[step]:+.2f}")
