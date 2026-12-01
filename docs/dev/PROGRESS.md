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

## 2026-11-30 (later) — Sparse autoencoder, repo pushed
**Done**
- Day-1 commits pushed to GitHub (the scheduled run could not push; see DECISIONS).
- `policylens.sae`: `SparseAutoencoder` (ReLU encoder, unit-norm decoder, scalar input scaling, save/load), `train_sae`, `evaluate_sae` (explained variance, MSE, L0, dead fraction), `feature_activations`, optional dead-feature resampling.
- `examples/02_train_sae.py`; 7 new tests in `tests/test_sae.py` (12 passed, 1 skipped: SB3 not installed).

**Measured (from code run today)**
- `02_train_sae.py` on `net.3` (64 units, 2500 steps): 256 features, explained variance 0.989, L0 4.7, 23% dead; ~6 s on CPU.
- Settings sweep (200 epochs): 2x/4x dictionaries × L1 {0.01, 0.02, 0.03} × resampling on/off. Without resampling, 4x, L1 0.01 was best (EV 0.989, L0 4.7, 23% dead); with resampling, L0 roughly doubled and more features were dead at the end.

**Left for v0.1:** concept labelling, attribution, CLI, dashboard, report, README verification in a fresh venv.

**Known issues**
- CI has run on GitHub for the first time only with this push; check its result.

**Explain it in an interview**
- *Why an SAE?* Single neurons are often polysemantic; an overcomplete, sparse dictionary splits activations into directions that each fire for one situation, which are easier to name.
- *Why weight the L1 penalty by decoder norm and keep decoder columns unit-norm?* Otherwise the model can shrink the codes and grow the decoder to make the penalty vanish without becoming sparser.
- *Why scale inputs by one scalar?* So the mean squared norm equals the input width and one `l1_coeff` works across layers of different magnitudes; the scale is stored in the model, so users pass raw activations.
- *Why is resampling off by default?* Measured: on this small policy it doubled the number of active features without improving reconstruction. It remains available for larger layers.

## 2026-12-01 — Day 2: concept labelling and decision attribution
**Done**
- `policylens.concepts`: `concept_signals` (state variables, their magnitudes, action indicators), `label_features` (best Pearson-correlated concept per live feature, with runner-up), `labels_to_markdown`.
- `policylens.attribution`: `attribute_decisions` (gradient × component split of each decision margin into SAE features, SAE error and a remainder), `concept_attributions`, `mean_abs_contribution`, `DecisionAttribution.completeness_gap/top_features`.
- `examples/03_concepts_and_attribution.py`; 8 new tests (20 passed, 1 skipped: SB3 not installed). README section added.

**Measured (from `examples/03_concepts_and_attribution.py`, 5 episodes, 2500 steps)**
- 93 live SAE features; 10 have a concept with |correlation| ≥ 0.5; strongest: feature 4 "pole_angular_velocity ↑" (+0.83), feature 209 "pole_angular_velocity ↓" (−0.82).
- Completeness gap 9.5e-07 (demo head after `net.3` is linear, so the split is exact).
- Features with |r| ≥ 0.5 carry 99% of the total |feature contribution|.
- Concepts by mean |contribution| to the margin: pole_angular_velocity ↓ 1.415, pole_angular_velocity ↑ 1.248, action=1 0.213, action=0 0.196.
- Example step 100: push right with margin +5.05, of which +4.58 from "pole_angular_velocity ↑".
- Runtime ~6 s on CPU.

**Left for v0.1:** CLI, HTML dashboard, audit report, README verification in a fresh venv.

**Known issues**
- Most live features (83 of 93) are weakly correlated with any candidate concept; they carry little of the decision, but the labels list should show strength so users don't over-read weak labels (it does: correlation and runner-up columns).
- Action-indicator concepts ("action=1") are partly circular: they say a feature fires when the policy picks that action, not why.

**Explain it in an interview**
- *Why correlation for labels?* It is transparent and checkable: a number between −1 and 1 against a named variable. It finds associations; attribution then measures what each feature actually does to the decision, so the two together avoid over-claiming.
- *Why the decision margin and not the raw logit?* Softmax only cares about logit differences; "chosen minus the others' mean" measures how strongly the policy preferred its action, so contributions explain the choice, not an arbitrary offset.
- *Why gradient × component?* The SAE writes the activation as a sum of feature directions plus an error; dotting each part with the gradient of the margin gives its contribution. When the rest of the network is linear (the demo), the parts add up exactly to the margin; otherwise it is a first-order approximation and the remainder is reported, not hidden.
- *How do you know it's correct?* Tests check completeness on linear and nonlinear heads, recompute margins independently, and verify the linear-head remainder equals the closed-form bias term. Attribution also refuses to run if the model's recomputed activations don't match the recording.
- *Why include |v| as a candidate?* Many control features respond to "far from zero in either direction" (e.g. cart near either edge); a signed correlation would miss them.
