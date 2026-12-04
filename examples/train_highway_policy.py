"""Re-train the bundled highway-env driving policy and evaluate it greedily.

Usage:
    pip install -e ".[highway,sb3]"
    python examples/train_highway_policy.py [--out PATH] [--steps N]

By default the checkpoint overwrites ``src/policylens/assets/highway_dqn.pt``.
Training takes roughly 8 minutes on a laptop CPU for 20,000 steps.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from policylens.highway import evaluate, train_highway_policy

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "src/policylens/assets/highway_dqn.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    start = time.time()
    policy = train_highway_policy(total_timesteps=args.steps, seed=args.seed)
    print(f"trained {args.steps} steps in {time.time() - start:.0f} s")
    print("greedy evaluation (30 episodes):", evaluate(policy, n_episodes=30))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
