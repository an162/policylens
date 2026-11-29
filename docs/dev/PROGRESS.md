# Progress

## 2026-11-30 — Day 1: scaffold, recorder, demo policy
**Done**
- Packaging (`pyproject.toml`, src layout), Apache-2.0 license, `.gitignore`, pytest + ruff config, GitHub Actions CI (Python 3.10 and 3.12, CPU torch).
- `policylens.recorder`: `ActivationRecorder` (forward hooks), `Rollout` (aligned NumPy arrays, save/load `.npz`, per-episode slicing and returns), `record_rollouts` (runs episodes, logs obs/actions/rewards/state variables/activations).
- `policylens.demo`: CartPole-v1, `DemoPolicy` MLP (4→64→64→2), REINFORCE trainer, bundled checkpoint, `cartpole_state` state function.
- `policylens.adapters.from_sb3` for Stable-Baselines3 models (optional extra).
- Examples: `examples/train_demo_policy.py`, `examples/01_record_activations.py`.
- 6 tests passing locally (`pytest`), ruff clean.

**Measured (from code run today)**
- Demo training: 426 episodes, ~20 s on CPU; greedy evaluation mean return 500.0 (20 episodes, seeds 10000–10019).
- `01_record_activations.py`: 2500 steps over 5 episodes, all returns 500; 33% of `net.1` and 31% of `net.3` units never active on these episodes.

**Left for v0.1:** SAE, concept labelling, attribution, CLI, dashboard, report, README verification, CI run on GitHub.

**Known issues**
- Could not push to GitHub (no repo access in the scheduled run) — see DECISIONS.md. CI has therefore never run.
- `record_rollouts` steps one environment at a time (fine for CPU demos, slow for big studies; vectorised envs are roadmap).

**Explain it in an interview**
- *Why hooks?* PyTorch forward hooks let us read any layer's output without touching the model's code, so the same recorder works for a hand-written MLP and for an SB3 `ActorCriticPolicy`.
- *Why flat arrays?* Every step is a row; observations, actions, state variables and activations share the row index. That makes later steps (SAE training, correlations with state, per-episode replay) plain NumPy indexing.
- *Why record state separately from observations?* Concepts are defined over the environment's state ("cart near the edge"), which in richer envs isn't the same as what the policy observes; `state_fn` keeps that general.
- *Why CartPole + REINFORCE?* The goal is a 5-minute install-and-run demo on any laptop. The policy is trained once, the checkpoint ships with the package, and a script reproduces it deterministically.
- *Why `act_fn` separate from the model?* Action selection differs between libraries (argmax, sampling, SB3 `predict`); decoupling it keeps the recorder library-agnostic while still requiring one forward pass per step so activations line up with actions.
