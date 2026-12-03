# Changelog

## 0.1.0 — 2026-12-03

First release.

- **Record** activations of any PyTorch policy in a Gymnasium environment with forward hooks (`record_rollouts`, `Rollout` with `.npz` save/load); Stable-Baselines3 PPO/A2C/DQN via `policylens.adapters.from_sb3`.
- **Discover** features with a sparse autoencoder (`train_sae`, explained variance / L0 / dead-feature metrics).
- **Label** features as concepts by correlation with state variables, their magnitudes and actions (`label_features`).
- **Attribute** each decision's logit margin to features and concepts, with SAE error and remainder reported (`attribute_decisions`, `concept_attributions`).
- **Inspect**: self-contained offline HTML dashboard with episode replay and concept timelines (`render_dashboard`).
- **Report**: Markdown/HTML audit report generated from the analysis (`render_report`).
- **One call / one command**: `policylens.analyze(...)`, `policylens.run_demo()`, `policylens demo`.
- Bundled CartPole demo policy with a reproducible training script.
