"""Re-train the bundled CartPole demo policy and evaluate it greedily.

Usage:
    python examples/train_demo_policy.py [--out PATH]

By default the checkpoint overwrites ``src/policylens/assets/cartpole_mlp.pt``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from policylens import record_rollouts
from policylens.demo import make_env, train_demo_policy

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "src/policylens/assets/cartpole_mlp.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    start = time.time()
    policy, history = train_demo_policy(seed=args.seed)
    print(f"trained for {len(history)} episodes in {time.time() - start:.0f}s; "
          f"mean of last 20 training returns: {np.mean(history[-20:]):.1f}")

    env = make_env()
    rollout = record_rollouts(env, policy, n_episodes=20, seed=10_000)
    returns = rollout.episode_returns()
    print(f"greedy evaluation over 20 episodes: mean return {returns.mean():.1f} "
          f"(min {returns.min():.0f}, max {returns.max():.0f})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
