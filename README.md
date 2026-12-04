# PolicyLens

[![CI](https://github.com/an162/policylens/actions/workflows/ci.yml/badge.svg)](https://github.com/an162/policylens/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Interpretability for reinforcement-learning policies.** Record what a policy
computes while it acts, discover the features it uses with sparse autoencoders,
name them as concepts, and explain each decision in those terms.

> **v0.2.0**: the full pipeline (recording, sparse autoencoders, concept labelling,
> decision attribution, dashboard, audit report, CLI) on PyTorch / Stable-Baselines3
> policies with discrete actions, shown on two demos: CartPole and a highway driving
> agent. See [Roadmap](#roadmap) for what's next.

## Install (CPU-only)

```bash
git clone https://github.com/an162/policylens && cd policylens
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU wheel
pip install -e ".[dev]"
```

## Quickstart

```bash
policylens demo --out runs/demo     # whole pipeline on the bundled CartPole policy (~5 s)
```

For the driving demo, see [Driving demo](#driving-demo-highway-env).

This writes `runs/demo/dashboard.html` (open it in a browser: replay each episode and
see which concepts pushed every decision), an audit report (`report.md` and
`report.html`), the recorded rollout and the trained sparse autoencoder.

From Python, the same in one call:

```python
from policylens import run_demo
from policylens.dashboard import render_dashboard
from policylens.report import render_report

analysis = run_demo()
render_dashboard(analysis, "runs/demo/dashboard.html")
render_report(analysis, "runs/demo/report.md")
```

For your own policy, use `policylens.analyze(policy, env, layer="...", state_fn=...)`.

### Step by step

```bash
python examples/01_record_activations.py   # record activations (~2 s)
python examples/02_train_sae.py            # train a sparse autoencoder (~6 s)
python examples/03_concepts_and_attribution.py  # name features, explain decisions (~6 s)
pytest
```

The individual stages from Python:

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

### Concepts and decision attribution

```python
from policylens import attribute_decisions, label_features
from policylens.attribution import concept_attributions, mean_abs_contribution
from policylens.sae import feature_activations

feats = feature_activations(result.sae, rollout.activations["net.3"])
labels = label_features(feats, rollout)          # e.g. feature 4 -> "pole_angular_velocity ↑"
att = attribute_decisions(policy, rollout, "net.3", result.sae)
print(mean_abs_contribution(concept_attributions(att, labels, min_strength=0.3)))
```

Each decision's *margin* (chosen action's logit minus the others' mean) is split
into one contribution per SAE feature, plus the SAE's reconstruction error and a
bias term; the parts add up to the margin (largest gap on the demo: 9.5e-07).
On the demo, 10 of 93 live features have a concept with |correlation| ≥ 0.5, and
they carry 99% of the total feature contribution; the policy's decisions are
driven mostly by features tracking the pole's angular velocity
(from `examples/03_concepts_and_attribution.py`).

### Your own policy

Any PyTorch `nn.Module` works. Pass the layer names to record (default: every
activation module) and, if needed, an `act_fn` that maps one observation to an action:

```python
rollout = record_rollouts(env, my_model, layers=["encoder.2"], act_fn=my_act_fn)
```

Stable-Baselines3 (`pip install -e ".[sb3]"`):

```python
from policylens import analyze
from policylens.adapters import from_sb3
module, act_fn = from_sb3(PPO.load("ppo_cartpole.zip"))   # PPO, A2C or DQN, discrete actions
analysis = analyze(module, env, layer="policy.mlp_extractor.policy_net.1", act_fn=act_fn,
                   state_fn=my_state_fn)
```

## Driving demo (highway-env)

A DQN agent drives on a four-lane highway
([highway-env](https://github.com/Farama-Foundation/HighwayEnv), `highway-fast-v0`) and
picks one of five actions every second: lane left, idle, lane right, faster, slower.
PolicyLens explains it with seven driving variables: speed, lane, gap and closing speed
to the car ahead, whether the left and right lanes are free, and crashes.

```bash
pip install -e ".[highway]"
policylens demo --env highway --out runs/drive    # 30 episodes, ~40 s on a laptop CPU
```

The dashboard draws the road (lanes, the agent, the car ahead and which side lanes are
free) next to the explanation of each decision.

What it found on the bundled policy (30 episodes, 812 decisions, seed 0):

- **Lane position is its strongest learned concept.** Many SAE features track which lane
  the car is in (up to |r| = 0.82), and lane changes to the right are its most common
  action (44% of decisions). This matches the environment's reward, which pays a bonus
  for driving in the rightmost lane.
- **Overtaking decisions follow traffic, not just position.** Whether the left lane is
  free and how fast the car is closing on the car ahead are the next most influential
  concepts; in the policy's most confident "faster" decision, closing speed was the largest named contribution.
- **The audit also shows what is not explained.** Features that match none of the seven
  variables still carry about a third of the decision weight, so the policy uses cues
  that this state description does not name.

The SAE explains 98.9% of the layer's activation variance with about 21 active features
per step, and the attribution sums to each decision margin (max gap 1.2e-07).

The bundled agent is a small demo, not a good driver: in 30 greedy evaluation episodes
it crashed in 27% (mean return 21.8). A policy that always slows down never crashes and
scores 21.1, so the DQN's return gain over that is small; this is exactly the kind of
behaviour an audit should surface. `examples/train_highway_policy.py` re-trains it with
Stable-Baselines3 DQN.

## How it works

1. **Record**: forward hooks capture layer activations at every step, aligned with observations, actions, rewards and named environment-state variables.
2. **Discover**: a sparse autoencoder decomposes activations into sparse features (`train_sae`).
3. **Label**: features are matched to concepts by correlating them with state variables, their magnitudes and actions (`label_features`).
4. **Attribute**: each decision's logit margin is split into per-feature and per-concept contributions (`attribute_decisions`).
5. **Inspect & report**: a self-contained HTML dashboard (episode replay, concept timelines, per-step explanation) and a Markdown/HTML audit report (`render_dashboard`, `render_report`).

## Roadmap

Coming soon (not in v0.2):

- More demo environments (MiniGrid, continuous-control driving) and a stronger driving policy.
- Continuous-action policies, image (CNN) and recurrent policies.
- TopK sparse autoencoders and multi-layer dictionaries.
- Causal checks: feature ablation and steering, integrated-gradients attribution for nonlinear heads.
- Natural-language concept labels and user-defined event concepts.
- Vectorised (multi-env) recording for large studies.
- Planned commercial add-ons (not in this repo): hosted dashboard, team workspaces, compliance reports.

## License

Apache-2.0 © 2026 Lina Wafaa Bentiba
