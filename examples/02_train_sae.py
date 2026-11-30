"""Train a sparse autoencoder on the demo policy's last hidden layer.

Usage:
    python examples/02_train_sae.py
"""

import numpy as np

from policylens import record_rollouts, train_sae
from policylens.demo import cartpole_state, load_demo_policy, make_env
from policylens.sae import feature_activations

LAYER = "net.3"

policy = load_demo_policy()
rollout = record_rollouts(make_env(), policy, n_episodes=5, state_fn=cartpole_state, seed=0)
acts = rollout.activations[LAYER]
print(f"recorded {len(rollout)} steps; layer {LAYER!r} has {acts.shape[1]} units")

result = train_sae(acts, seed=0)
m = result.metrics
print(f"SAE: {m.n_features} features, explained variance {m.explained_variance:.3f}, "
      f"{m.l0:.1f} features active per step, {m.dead_fraction:.0%} never active")

feats = feature_activations(result.sae, acts)
top = np.argsort(-(feats > 0).mean(axis=0))[:5]
print("most frequently active features:",
      ", ".join(f"#{i} ({(feats[:, i] > 0).mean():.0%} of steps)" for i in top))
print(f"saved to {result.sae.save('runs/cartpole_sae.pt')}")
