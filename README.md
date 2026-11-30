# PolicyLens

**Interpretability for reinforcement-learning policies.** Record what a policy
computes while it acts, discover the features it uses with sparse autoencoders,
name them as concepts, and explain each decision in those terms.

> Status: early development towards v0.1. The activation recorder, the CartPole
> demo and sparse-autoencoder training work; concept labelling, attribution,
> dashboard and audit report are being added (see [Roadmap](#roadmap)).

## Install (CPU-only)

```bash
git clone https://github.com/an162/policylens && cd policylens
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU wheel
pip install -e ".[dev]"
```

## Quickstart

```bash
python examples/01_record_activations.py   # record activations (~2 s)
python examples/02_train_sae.py            # train a sparse autoencoder (~6 s)
pytest
```

Or from Python:

```python
from policylens import record_rollouts
from policylens.demo import cartpole_state, load_demo_policy, make_env

policy = load_demo_policy()               # bundled pretrained CartPole MLP
rollout = record_rollouts(make_env(), policy, n_episodes=5, state_fn=cartpole_state)
print(len(rollout), rollout.activations["net.3"].shape)
rollout.save("runs/cartpole_rollout.npz")

from policylens import train_sae
result = train_sae(rollout.activations["net.3"])   # 4x dictionary, CPU, seconds
print(result.metrics)   # explained variance, active features per step, dead features
```

On the demo policy's last hidden layer (64 units, 2,500 steps) the default SAE
learns 256 features, explains 98.9% of the activation variance and uses on
average 4.7 active features per step (from `examples/02_train_sae.py`).

### Your own policy

Any PyTorch `nn.Module` works. Pass the layer names to record (default: every
activation module) and, if needed, an `act_fn` that maps one observation to an action:

```python
rollout = record_rollouts(env, my_model, layers=["encoder.2"], act_fn=my_act_fn)
```

Stable-Baselines3 (`pip install -e ".[sb3]"`):

```python
from policylens.adapters import from_sb3
module, act_fn = from_sb3(PPO.load("ppo_cartpole.zip"))
rollout = record_rollouts(env, module, act_fn=act_fn, layers=["mlp_extractor.policy_net.1"])
```

## How it works

1. **Record**: forward hooks capture layer activations at every step, aligned with observations, actions, rewards and named environment-state variables.
2. **Discover**: a sparse autoencoder decomposes activations into sparse features (`train_sae`).
3. **Label** *(next)*: features are matched to concepts by correlating them with state variables and events.
4. **Attribute** *(next)*: each decision is attributed to concepts.
5. **Inspect & report** *(next)*: episode replay with concept timelines, and an HTML/Markdown audit report.

## Roadmap

- v0.1: concept labelling, decision attribution, static dashboard, audit report, `policylens` CLI.
- Later: more environments (MiniGrid, highway-env), image and recurrent policies, causal interventions (feature ablation/steering), vectorised recording.
- Planned commercial add-ons (not in this repo): hosted dashboard, team workspaces, compliance reports.

## License

Apache-2.0 © 2026 Lina Wafaa Bentiba
