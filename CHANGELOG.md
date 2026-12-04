# Changelog

## 0.2.0 (2026-12-04)

- **Driving demo**: `policylens demo --env highway` explains a DQN agent on highway-env (`highway-fast-v0`) with seven driving variables (speed, lane, gap and closing speed to the car ahead, left/right lane free, crashed). New module `policylens.highway` (state function, policy, loader, evaluation, SB3 training) and optional extra `policylens[highway]`.
- Bundled driving policy (25-256-256-5 Q-network, 0.3 MB) and `examples/train_highway_policy.py` to re-train it.
- Dashboard: road renderer for the driving demo (lanes, agent, car ahead, free side lanes).
- Concept labelling: magnitude concepts (`|v|`) are only created for variables that take negative values, so non-negative variables such as a lane index get a single, readable label.
- `run_highway_demo()` in the Python API.

## 0.1.0 (2026-12-03)

First release.

- **Record** activations of any PyTorch policy in a Gymnasium environment with forward hooks (`record_rollouts`, `Rollout` with `.npz` save/load); Stable-Baselines3 PPO/A2C/DQN via `policylens.adapters.from_sb3`.
- **Discover** features with a sparse autoencoder (`train_sae`, explained variance / L0 / dead-feature metrics).
- **Label** features as concepts by correlation with state variables, their magnitudes and actions (`label_features`).
- **Attribute** each decision's logit margin to features and concepts, with SAE error and remainder reported (`attribute_decisions`, `concept_attributions`).
- **Inspect**: self-contained offline HTML dashboard with episode replay and concept timelines (`render_dashboard`).
- **Report**: Markdown/HTML audit report generated from the analysis (`render_report`).
- **One call / one command**: `policylens.analyze(...)`, `policylens.run_demo()`, `policylens demo`.
- Bundled CartPole demo policy with a reproducible training script.
