"""Command-line interface: ``policylens demo``.

Runs the full pipeline on a bundled demo policy and writes everything to one
folder::

    policylens demo --out runs/demo                  # CartPole
    policylens demo --env highway --out runs/drive   # highway-env driving
    # runs/demo/dashboard.html   episode replay + concept timelines
    # runs/demo/report.md        audit report (also report.html)
    # runs/demo/rollout.npz      recorded steps and activations
    # runs/demo/sae.pt           trained sparse autoencoder
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path


def _demo(args: argparse.Namespace) -> int:
    from policylens.dashboard import render_dashboard
    from policylens.pipeline import run_demo, run_highway_demo
    from policylens.report import render_report

    out = Path(args.out)
    t0 = time.perf_counter()
    if args.env == "highway":
        episodes = args.episodes if args.episodes is not None else 30
        print(f"Analysing the highway-env driving policy "
              f"({episodes} episodes, seed {args.seed})...")
        try:
            analysis = run_highway_demo(n_episodes=episodes, seed=args.seed)
        except ImportError as exc:
            print(f"error: {exc}")
            return 1
    else:
        episodes = args.episodes if args.episodes is not None else 5
        print(f"Analysing the CartPole demo policy ({episodes} episodes, seed {args.seed})...")
        analysis = run_demo(n_episodes=episodes, seed=args.seed)
    sm = analysis.sae_metrics
    print(f"  recorded {len(analysis.rollout)} steps, "
          f"mean return {analysis.rollout.episode_returns().mean():.1f}")
    print(f"  SAE: {sm.n_features} features, explained variance {sm.explained_variance:.3f}, "
          f"{sm.l0:.1f} active per step")
    print("  top concepts:", ", ".join(
        f"{c} ({v:.2f})" for c, v in analysis.concept_ranking()[:3]))
    files = [
        analysis.rollout.save(out / "rollout.npz"),
        analysis.sae.save(out / "sae.pt"),
        render_dashboard(analysis, out / "dashboard.html"),
        render_report(analysis, out / "report.md"),
        render_report(analysis, out / "report.html"),
    ]
    print(f"Done in {time.perf_counter() - t0:.1f} s. Wrote:")
    for f in files:
        print(f"  {f}")
    print(f"Open {out / 'dashboard.html'} in a browser to explore the episodes.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    from policylens import __version__

    parser = argparse.ArgumentParser(
        prog="policylens",
        description="Interpretability for reinforcement-learning policies.",
    )
    parser.add_argument("--version", action="version", version=f"policylens {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="run the full pipeline on the bundled CartPole policy")
    demo.add_argument("--out", default="runs/demo", help="output folder (default: runs/demo)")
    demo.add_argument("--env", choices=["cartpole", "highway"], default="cartpole",
                      help="demo policy: cartpole (default) or highway (needs policylens[highway])")
    demo.add_argument("--episodes", type=int, default=None,
                      help="episodes to record (default: 5 for cartpole, 30 for highway)")
    demo.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    demo.set_defaults(func=_demo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
