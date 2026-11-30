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
| 2026-12-01 | Concept labelling (SAE done early on 11-30) | `label_features` returns per-feature best concept with correlation; tests + example; start attribution if time allows |
| 2026-12-02 | Decision attribution + CLI | Attribution of chosen-action logit to concepts; completeness check (attributions + residual ≈ logit change); `policylens demo` runs end to end |
| 2026-12-03 | Dashboard + audit report | Single-file HTML with replay and timelines opens offline; Markdown/HTML report with only computed numbers |
| 2026-12-04 | Polish, docs, release | README quickstart verified in a clean venv; checklist below complete; tag v0.1.0 |

## "v0.1 ready" checklist
- [x] Package installs with `pip install -e .` (CPU-only) — 2026-11-30
- [ ] CI green on GitHub Actions (needs push access, see DECISIONS 2026-11-30)
- [x] Activation recording for nn.Module and SB3 policies — 2026-11-30
- [x] Bundled pretrained CartPole demo policy, reproducible training script — 2026-11-30
- [x] SAE training with tests — 2026-11-30
- [ ] Concept labelling with tests
- [ ] Decision attribution with tests
- [ ] HTML dashboard (replay + concept timelines)
- [ ] Audit report (Markdown + HTML)
- [ ] CLI `policylens demo` end to end in < 2 min on CPU
- [ ] README quickstart verified in a fresh virtualenv
- [ ] Every number in docs produced by code that was run
- [ ] Roadmap section in README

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
