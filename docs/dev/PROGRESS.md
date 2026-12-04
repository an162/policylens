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

## 2026-12-02 — Day 3: pipeline, dashboard, audit report, CLI
**Done**
- `policylens.pipeline`: `analyze` (record → SAE → labels → attribution in one call) returning an `Analysis` with provenance (env, seed, versions, timings, SAE settings read from `train_sae`'s defaults); `run_demo`.
- `policylens.dashboard.render_dashboard`: one self-contained HTML file (inline CSS/JS/data, no network): episode picker, play/slider, CartPole drawing (state values for other envs), stacked-bar concept timeline for a 120-step window, per-step "why this action" breakdown, concept ranking and label tables; light/dark; works at phone width (no horizontal scroll at 390 px).
- `policylens.report`: Markdown audit report (summary, setup, SAE quality, concepts, three explained decisions, limitations, reproducibility) + a small Markdown→HTML converter; concept names containing `|` are escaped.
- `policylens demo` CLI (also `python -m policylens`), console script in `pyproject.toml`.
- 5 new tests (25 passed, 1 skipped: SB3 not installed). Ruff ignores line length only in the two modules that embed web templates.

**Measured (from code run today)**
- `policylens demo`: 4.8 s end to end on CPU (record 0.14 s, SAE 4.53 s, labels + attribution 0.03 s); 2500 steps, mean return 500.0; SAE 256 features, explained variance 0.989, 4.7 active per step; dashboard ~210 KB.
- Dashboard loaded in headless Chromium at 1200 px and 390 px with no JavaScript errors.

**Left for v0.1:** README quickstart verified in a fresh virtualenv; final number check; tag v0.1.0.

**Known issues**
- The replay drawing is CartPole-specific; other environments show state values only.
- The report's "least confident decision" can be a step where every concept contributes ~0 (the policy is indifferent); it is shown as is.

**Explain it in an interview**
- *Why an `Analysis` object?* The dashboard and the report render from the same object, so they can never disagree, and every number in them is traceable to code.
- *Why a single HTML file?* Reviewers can open it offline or attach it to an email; no server, no CDN, nothing to install. Data is embedded as JSON with `</` escaped.
- *Why stacked bars over a window, not lines over the episode?* CartPole's policy alternates actions almost every step, so full-episode lines are unreadable; stacked bars per step show both the total push and its breakdown.
- *How is the report kept honest?* It is generated, not written: it includes the completeness gap, the SAE error's size, how many features are weakly labelled, and a limitations section that is computed from the same numbers.

## 2026-12-03 — Day 4: verification and v0.1.0 release
**Done**
- Found and fixed a real gap: the SB3 adapter returned `model.policy`, whose `forward` returns `(actions, values, log_probs)`, so attribution could not run on SB3 policies (the old test only checked recording and had always been skipped). New `SB3PolicyLogits` wrapper exposes action logits/Q-values through the same sub-modules `predict` uses; `analyze` now runs end to end on PPO and DQN (completeness gap < 1e-4 in tests). SB3 is installed in CI so these tests run there.
- Fresh-install check: clean clone of GitHub `main` (c1d5594) into a new virtualenv, README commands followed verbatim: `pip install -e ".[dev]"` (2 min 10 s, torch from PyPI because the PyTorch CPU index is unreachable from this sandbox; the README marks that step optional), `policylens demo` (7.4 s), all three examples, the README Python snippet and `pytest` (25 passed, 2 skipped without SB3): all succeeded.
- Number audit: every figure in README/PROGRESS reproduced exactly from the fresh install (98.9%, 4.7, 256, 10 of 93, 99%, 9.5e-07, margins and contributions); `examples/train_demo_policy.py` re-run: 426 episodes, 23 s, greedy eval 500.0.
- Version 0.1.0, CHANGELOG, README status and "coming soon" roadmap; STATUS set to DONE. CI green on the release commit (27 passed on Python 3.10 and 3.12, SB3 tests included).
- Tag v0.1.0 could not be pushed from the build sandbox (tag push refused with HTTP 403; branch pushes work). See DECISIONS for how to create it on GitHub.
- 27 tests pass with SB3 installed (0 skipped); ruff clean.

**Known issues / limits of v0.1**
- Discrete actions only; replay drawing is CartPole-specific; labels are correlational.
- Markdown tables printed to the console show escaped pipes (`\|x\|`); they render correctly as Markdown/HTML.

**Explain it in an interview**
- *Why test the SB3 path end to end?* A skipped test is not a passing test: the adapter "worked" for recording but broke attribution. Running the real library in CI found it.
- *Why wrap SB3 instead of calling `policy.forward`?* SB3's `forward` samples actions and returns values; attribution needs the logits. The wrapper reuses SB3's own sub-modules, so the hooked activations are identical to the ones `predict` produces, which `attribute_decisions` verifies.
- *Why a fresh-virtualenv check?* Local environments hide missing dependencies and stale installs; cloning from GitHub and following the README literally is what a recruiter or reviewer will do.
- *Why a number audit?* Every metric in the docs is reproduced from a clean install, so the README can be trusted.

## 2026-12-04: v0.2.0, driving demo (highway-env)
**Done**
- `policylens demo --env highway` runs the whole pipeline on a DQN agent in `highway-fast-v0` (4 lanes, 5 actions). New module `policylens.highway`: `highway_state` (ego speed, lane index, gap and closing speed to the car ahead, left/right lane free, crashed), `DrivingPolicy` (25-256-256-5 MLP), `load_highway_policy`, `evaluate`, `train_highway_policy` (Stable-Baselines3 DQN), `policy_from_sb3`. Optional extra `policylens[highway]`.
- Bundled policy trained with SB3 DQN, 20,000 steps, settings from the highway-env documentation example (478 s on 1 CPU thread). Greedy evaluation, 30 episodes (seeds 1000-1029): mean return 21.77, mean length 26.8 of 30, crash rate 27%. Baselines on the same seeds: always "slower" 21.12 / 0% crashes; always "idle" 12.41 / 93%. Two other runs were worse and not used: 128 units with exploration 0.7 (20k steps: crash 65%; 50k steps: crash 60%) and 128 units with exploration 0.1 (crash 37%).
- SAE settings for the driving demo: expansion 2, L1 1e-3. The CartPole defaults (expansion 4, L1 1e-2) left 96% of features dead and an SAE error larger than the features' contribution on this denser 256-unit layer (explained variance 0.709, L0 1.8). Tuned: explained variance 0.989, L0 21.1, 29% dead.
- Driving demo results (30 episodes, 812 steps, seed 0): 13 of 362 live features at |r| >= 0.5; strongest labels are lane index (up to r = -0.82), right lane free (+0.57), "idle" and "slower" actions (+0.54, +0.52), gap ahead (+0.53). Concept ranking by mean |contribution|: unlabelled 0.078, lane_index down 0.040, left_lane_free down 0.038, |closing_speed_ahead| 0.018. Labelled features carry 66% of the feature contribution. Completeness gap 1.2e-07. Run time 35 s.
- Concept labelling: `|v|` concepts are now only created for signed variables. Before, a non-negative variable got two identical signals and the magnitude one won ties ("low |lane_index|"). CartPole results are unchanged (all four variables are signed).
- Dashboard: road renderer when the state has `lane_index` and `gap_ahead`.
- Tests: `tests/test_highway.py` (state-function keys and ranges, policy shapes, 2-episode end-to-end with dashboard and report); skipped when highway-env is not installed, so CI is unchanged. 30 pass locally with the extra; ruff clean.

**Known issues**
- The driving policy is weak (27% crashes) and only slightly beats "always slower" on return. It is a demo of the analysis, not of driving.
- About a third of the decision weight comes from features that match none of the seven variables.
- `train_highway_policy` re-trains a comparable policy; SB3 training is not bit-for-bit reproducible across machines and thread counts.

**Explain it in an interview**
- *Why highway-env?* It is the standard light driving benchmark: CPU-fast (about 50 steps/s), discrete meta-actions, and real driving notions (lanes, gaps, overtaking) that make concept names meaningful.
- *Why did the SAE need different settings?* Activation scale and width differ per layer. The CartPole L1 penalty was too strong for this 256-unit layer: most features died and the reconstruction error dominated the attribution. Lowering L1 and halving the dictionary fixed it (98.9% variance kept).
- *Why report the crash rate and a trivial baseline?* An interpretability tool is an audit tool. Showing that the agent barely beats "always slow down" while crashing a quarter of the time is the kind of finding it should make easy, and it keeps the README honest.
- *Why drop |v| for non-negative variables?* For a lane index, |v| equals v, so the two signals tie and the label read oddly; removing the duplicate makes labels clearer without changing any signed-variable result.
