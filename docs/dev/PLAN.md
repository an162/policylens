# PolicyLens — Plan

## Vision
Make the internals of reinforcement-learning policies inspectable with one small,
honest toolkit: record what a policy computes while it acts, discover the features
it uses with sparse autoencoders (SAEs), name those features as human concepts,
and explain individual decisions in terms of those concepts, with a replay
dashboard and an exportable audit report.

## Target users
- **RL researchers** who want to see which features a policy uses beyond reward curves.
- **Robotics / autonomous-driving ML engineers** who need to debug and justify policy behaviour.
- **AI safety and assurance teams** who need audit artefacts for learned controllers.

## v0.1 scope (deliberately small)
1. Record activations of any PyTorch policy (plain `nn.Module` or Stable-Baselines3) in a Gymnasium env.
2. Train a sparse autoencoder on one layer's activations (CPU, seconds).
3. Label SAE features as concepts by correlating them with environment-state variables and events.
4. Attribute each decision to concepts (feature activation × gradient of the chosen action's logit).
5. Static HTML dashboard: episode replay + concept timelines.
6. Audit report export (Markdown and HTML).
7. One demo environment: **CartPole-v1** with a bundled pretrained MLP.
8. `policylens` CLI that runs the full pipeline on the demo in one command.

## Day-by-day plan
| Day | Focus | Acceptance criteria |
|-----|-------|---------------------|
| 2026-11-30 | Scaffold, CI, activation recorder, demo policy | `pip install -e .` works; `record_rollouts` returns aligned arrays; pretrained demo policy scores ≥ 400; tests pass |
| 2026-12-01 | Concept labelling + decision attribution (SAE done early on 11-30) | `label_features` names each live feature by its best-correlated state concept; `attribute_decisions` splits each decision's logit margin into per-feature contributions that add up exactly for the demo (linear head); tests + example |
| 2026-12-02 | CLI + HTML dashboard + audit report (report pulled forward) | `policylens demo` runs record → SAE → labels → attribution end to end; single-file HTML with episode replay and concept timelines opens offline |
| 2026-12-03 | Polish, robustness, docs | README walkthrough with screenshots-free description; edge cases; fresh-venv quickstart dry run |
| 2026-12-04 | Polish, docs, release | README quickstart verified in a clean venv; checklist below complete; tag v0.1.0 |

## "v0.1 ready" checklist
- [x] Package installs with `pip install -e .` (CPU-only) — 2026-11-30
- [x] CI green on GitHub Actions (Python 3.10 and 3.12) — 2026-11-30
- [x] Activation recording for nn.Module and SB3 policies — 2026-11-30
- [x] Bundled pretrained CartPole demo policy, reproducible training script — 2026-11-30
- [x] SAE training with tests — 2026-11-30
- [x] Concept labelling with tests — 2026-12-01
- [x] Decision attribution with tests — 2026-12-01
- [x] HTML dashboard (replay + concept timelines) — 2026-12-02
- [x] Audit report (Markdown + HTML) — 2026-12-02
- [x] CLI `policylens demo` end to end in < 2 min on CPU — 2026-12-02 (~5 s)
- [x] README quickstart verified in a fresh virtualenv — 2026-12-03
- [x] Every number in docs produced by code that was run — 2026-12-03
- [x] Roadmap section in README — 2026-12-03

## Out of scope for v0.1 / Roadmap
- More environments (MiniGrid, highway-env, Atari) and image-based policies (CNN encoders).
- Recurrent / transformer policies and multi-layer SAE dictionaries.
- Interactive live dashboard server (v0.1 ships a static HTML file).
- Causal interventions (feature ablation / steering) beyond gradient attribution.
- Automatic concept discovery with natural-language labels.
- **Paid, planned only (open core):** hosted dashboard, team workspaces, compliance-grade audit reports.

## Today's tasks
### 2026-11-30
1. Scaffold: packaging, license, CI, tests. ✅
2. `ActivationRecorder`, `Rollout`, `record_rollouts`. ✅
3. Demo env + pretrained policy + training script. ✅
4. SB3 adapter. ✅
5. Sparse autoencoder (`train_sae`), tests, example. ✅ (pulled forward from 12-01)

### 2026-12-01
Review: 12 tests pass, ruff clean, CI green on the last 3 pushes. Nothing broken; concept labelling and attribution are the next gap.
1. `policylens.concepts.label_features`: for each live SAE feature, Pearson correlation with every state variable, its absolute value and each action indicator; label = best candidate. Accept: on the demo, most live features get a label with |r| ≥ 0.5; tests on synthetic data recover a planted concept.
2. `policylens.attribution.attribute_decisions`: gradient × component attribution of the chosen action's logit margin to SAE features, plus SAE-error and remainder terms. Accept: on the demo (linear head after `net.3`) contributions + error + remainder equal the margin to < 1e-4; tests cover a nonlinear head too.
3. `concept_attributions`: aggregate feature attributions by concept. Accept: per-step concept table for an episode.
4. `examples/03_concepts_and_attribution.py`, README section, PROGRESS/DECISIONS.

### 2026-12-02
Review: 20 tests pass, ruff clean, CI green. All core analysis pieces exist; what's missing is the "5-minute" experience.
1. `policylens.pipeline.analyze` / `run_demo`: one call from policy + env to an `Analysis` (rollout, SAE + metrics, labels, attribution, concept contributions). Accept: demo analysis in < 30 s on CPU; test on a tiny env.
2. `policylens.dashboard.render_dashboard`: one self-contained HTML file (no network) with episode picker, step slider/play, CartPole drawing when the state allows, concept-contribution timeline and per-step explanation. Accept: file opens offline; loads in headless Chromium without JS errors; test checks embedded data.
3. `policylens.report.render_report`: Markdown + HTML audit report with only computed numbers (setup, SAE quality, labels, concept ranking, explained example decisions, limitations, reproducibility). Accept: tests check sections and that numbers match the `Analysis`.
4. `policylens demo` CLI (+ `python -m policylens`): writes rollout, SAE, dashboard and report into `--out`. Accept: runs end to end in < 2 min; test runs it with few episodes.

### 2026-12-03
Review: 25 tests pass, ruff clean, CI green. Remaining checklist: fresh-venv quickstart, number audit, roadmap. Gap found: the SB3 adapter test has only ever been skipped (SB3 not installed), so "SB3 policies" was never verified.
1. Verify the SB3 adapter against a real Stable-Baselines3 PPO policy (install the extra, run the test, add an attribution check). Accept: test passes, not skipped.
2. Fresh-virtualenv quickstart from a clean clone of GitHub `main`, following the README commands verbatim. Accept: every command succeeds; time recorded.
3. Number audit: re-run every example and the CLI; every number in README/docs matches. Accept: no mismatches.
4. Release: version 0.1.0, CHANGELOG, README roadmap; if 1–3 pass, STATUS DONE and tag v0.1.0 (pulled forward from 12-04).
