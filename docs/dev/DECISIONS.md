# Decisions log

## 2026-11-30 — Demo environment: CartPole-v1
- **Why:** ships with Gymnasium (no extra deps, no downloads), solved on CPU in ~20 s, and its 4 observation values are named physical quantities, so concept labels are easy to check by eye.
- **Alternatives:** MiniGrid (extra dep, symbolic grid obs make SAE demo less natural), highway-env (pygame dependency, slower). Kept on the roadmap.

## 2026-11-30 — Demo policy trained with REINFORCE, checkpoint bundled
- **Why:** ~40 lines, no SB3 dependency in the core install; bundling a 21 KB checkpoint makes the quickstart instant. `examples/train_demo_policy.py` reproduces it (seed 0, lr 3e-3; 426 training episodes, 20 s on CPU; greedy eval mean return 500.0 over 20 episodes).
- **Alternatives:** PPO via SB3 (heavier install), DQN (slower to tune). lr 1e-2 failed to solve in 400 episodes, so the default was lowered to 3e-3.

## 2026-11-30 — Recording via forward hooks on activation modules
- **Why:** works on any `nn.Module` without changing the user's code; default hooks every ReLU/Tanh/... module, which is where SAEs are usually trained. Activations are flattened to `(N, width)` and stored in a flat NumPy `Rollout` saved as `.npz` (no pandas/h5py dependency).
- **Alternatives:** requiring users to return activations from `forward` (invasive); TorchLens-style full graph tracing (heavy).

## 2026-11-30 — Stable-Baselines3 is an optional extra
- **Why:** keeps the core install to numpy/torch/gymnasium. `from_sb3` uses duck typing and `model.predict`, so SB3 is only imported by the user.

## 2026-11-30 — BLOCKER: no push access to an162/policylens from the scheduled run
- The run could clone the (empty) repo but the git proxy refused to push: the repo is not in this scheduled task's authorized repository set. Nothing was pushed. The day's commits were handed over as a git bundle in the run's session instead.
- **Needed from Lina:** give the scheduled build task push access to `an162/policylens` (re-create the task with the repo attached). Until then, later runs start from an empty repo.
