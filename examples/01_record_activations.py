"""Record the demo policy's activations on CartPole and save them.

Usage:
    python examples/01_record_activations.py
"""

from policylens import record_rollouts
from policylens.demo import cartpole_state, load_demo_policy, make_env

policy = load_demo_policy()
env = make_env()
rollout = record_rollouts(env, policy, n_episodes=5, state_fn=cartpole_state, seed=0)

print(f"recorded {len(rollout)} steps over {rollout.n_episodes} episodes")
print(f"episode returns: {rollout.episode_returns().tolist()}")
for layer, acts in rollout.activations.items():
    dead = (acts.max(axis=0) <= 0).mean()
    print(f"layer {layer!r}: {acts.shape[1]} units, {dead:.0%} never active")
print(f"saved to {rollout.save('runs/cartpole_rollout.npz')}")
