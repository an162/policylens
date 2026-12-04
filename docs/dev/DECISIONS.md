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

## 2026-11-30 — SAE defaults: 4x dictionary, L1 0.01, no resampling
- **Why:** a sweep on the demo policy (`net.3`, 2500 steps, 200 epochs) gave the best sparsity/reconstruction trade-off at 4x, L1 0.01 without resampling: explained variance 0.989, 4.7 active features per step. Resampling dead features (with a 90th-percentile bias so new features fire selectively) doubled L0 and did not lower the final dead fraction.
- **Alternatives:** TopK SAEs (fixed L0, no L1 tuning) — good candidate for the roadmap; gated SAEs (more complex for little gain at this size).

## 2026-11-30 — BLOCKER resolved: day-1 work pushed
- The day-1 commits were pushed to `main` from an interactive session with push access. Scheduled runs can only push when the repository is selected on the scheduled task itself; this is being set up outside the repo.

## 2026-12-01 — Concept labels by Pearson correlation with state, |state| and actions
- **Why:** transparent, fast, and each label carries a checkable number plus a runner-up. Magnitude candidates catch "far from zero either way" features; action indicators only count positive correlation so binary actions don't produce duplicate "not action=k" labels.
- **Alternatives:** mutual information (captures non-monotonic relations but less interpretable and needs binning); sparse probing / decision trees per feature (heavier); natural-language auto-labelling (roadmap).

## 2026-12-01 — Attribution: gradient × SAE component on the decision margin
- **Why:** exact for a linear head (the demo), standard first-order approximation otherwise; the SAE error and the remainder are reported so the split always adds up. Margin = chosen logit − mean of the others, because softmax depends only on differences.
- **Alternatives:** integrated gradients (exact for nonlinear heads, ~20–50× the compute; good roadmap item), feature ablation (causal but one forward pass per feature per step).

## 2026-12-02 — Self-contained static HTML dashboard, no frontend framework
- **Why:** opens offline, emails as one file, no build step or server, ~210 KB for the demo. Plain canvas + vanilla JS keeps it dependency-free and testable (the embedded JSON is checked in tests).
- **Alternatives:** Streamlit/Dash (needs a running server and extra deps), Plotly (large bundle or CDN). A live dashboard stays on the roadmap / paid hosted tier.

## 2026-12-02 — Audit report pulled forward to day 3; custom Markdown→HTML
- **Why:** shares the `Analysis` object with the dashboard, so it was cheap now and frees 12-04 for verification and release. The converter handles only the subset the report emits, avoiding a `markdown` dependency.
- **Alternatives:** Jinja2 templates (extra dep), Python-Markdown (extra dep, no control over escaped pipes).

## 2026-12-03 — SB3 support via a logits wrapper; release v0.1.0 a day early
- **Why:** `from_sb3` now returns `SB3PolicyLogits`, exposing logits/Q-values through SB3's own sub-modules so recording (via `predict`) and attribution see the same activations. Layer names gain a `policy.` prefix (pre-release, so no compatibility concern). All checklist items were verified today (fresh install, number audit), so v0.1.0 is tagged now and the 12-04 build run will stop on STATUS DONE, saving usage.
- **Alternatives:** hooking `model.policy` and re-deriving logits inside `attribute_decisions` per library (spreads SB3 knowledge into core code); waiting until 12-04 to tag (no benefit).
- **Note:** the PyTorch CPU wheel index was unreachable from the build sandbox; the README keeps it as an optional step because it is the smaller download for users.

## 2026-12-03 — Tag v0.1.0 needs to be created on GitHub by hand
- The release commit is on `main`, but pushing the `v0.1.0` tag from the build sandbox was refused (HTTP 403), while branch pushes work.
- **Needed from Lina (1 minute):** on GitHub open the repo → Releases → "Draft a new release" → "Choose a tag" → type `v0.1.0` → target `main` → title "PolicyLens v0.1.0" → paste the 0.1.0 section of CHANGELOG.md → Publish. This creates the tag and a release page.

## 2026-12-03 — Marketing: positioning, landscape, static landing page
- **Role:** Marketing.
- **Decision:** position PolicyLens as the small, RL-native bridge between SAE interpretability (LLM-focused tools such as SAELens/TransformerLens) and explainable-RL toolkits (ARLIN, IxDRL), with per-decision explanations and an audit artefact as the differentiator. Landing page is plain HTML/CSS in `site/` (no build step, no external assets, light/dark, checked at 1280 px and 390 px with no horizontal scroll) so GitHub Pages can serve it as is.
- **Why:** truthful claims only (features in v0.1.0, numbers from the README), and zero tooling for Lina to maintain.
- **Alternatives:** a docs-site generator (MkDocs/Docusaurus: more setup), a single README-only launch (less shareable).

## 2026-12-04: Driving demo (v0.2.0)
- **Decision:** add the highway-env demo as an optional extra (`policylens[highway]`) with a bundled 0.3 MB DQN checkpoint, and tune SAE settings per demo (`sae_kwargs` in `run_highway_demo`).
- **Why:** the core install stays light and CI passes without highway-env (its tests are skipped); the CartPole SAE defaults do not suit a wider, denser layer.
- **Policy choice:** of three training runs, the 256-unit DQN with the documentation's settings had the lowest crash rate (27% vs 37% and 60-65%). It is kept, with its weakness reported in the README rather than hidden.
- **Alternatives:** changing the environment's reward (e.g. stronger collision penalty) to get a safer agent (rejected: the demo should use the standard environment); a longer training run (rejected for the time budget; listed in the roadmap).
- **Needed from Lina:** create the v0.2.0 release on GitHub (Releases → Draft a new release → tag `v0.2.0` → target `main` → paste the 0.2.0 section of CHANGELOG.md → Publish). Tag pushes are refused from the build sandbox.

## 2026-12-04 — Marketing: launch kit matched to v0.2.0
- **Role:** Marketing.
- **Decision:** marketing material now describes v0.2.0 (two demos) rather than v0.1, since Lina's 0.2.0 release landed before this run. Added `pricing.md` (open-core sketch, explicitly a plan), `launch-drafts.md` (LinkedIn, Show HN, r/reinforcementlearning, outreach; all marked DRAFT), `HOW-TO-LAUNCH.md` (GitHub Pages via an Actions workflow that publishes `site/`, plus release steps), README badges (CI, license, Python).
- **Why:** the driving demo's honest findings (27% crashes, a third of decision weight unexplained) are the strongest proof that the tool audits rather than decorates; drafts lead with that. Pages needs a workflow because `site/` is neither the repo root nor `/docs`; the workflow file is left for Lina to add, since enabling Pages is a repo-settings change.
- **Alternatives:** moving the site to `docs/` (would mix it with developer docs), a `gh-pages` branch (more moving parts).
