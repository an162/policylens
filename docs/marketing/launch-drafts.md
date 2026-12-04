# Launch drafts

> **Every item below is a DRAFT for Lina to edit and send herself.** Nothing has been
> posted. Numbers come from the README (v0.2.0); re-check them if the code changes.
> Replace `<link>` with the GitHub or GitHub Pages URL you want to share.

---

## 1. LinkedIn launch post — DRAFT

I just released PolicyLens, an open-source Python toolkit for looking inside
reinforcement-learning policies. 🔍

RL agents are usually judged by reward curves and videos. When one does something
surprising, it's hard to ask what it was actually paying attention to. PolicyLens tries
to answer that:

1️⃣ it records what the policy's network computes while it acts,
2️⃣ trains a sparse autoencoder to break those activations into features,
3️⃣ names each feature after the environment variable it tracks,
4️⃣ and explains every single decision in terms of those concepts,
with an offline replay dashboard and an auto-generated audit report.

Two demos ship with it:
• CartPole: the whole pipeline runs in ~5 seconds on a laptop CPU, and 10 features carry
99% of what drives the decisions (mostly the pole's angular velocity).
• A highway driving agent: lane position is its strongest learned concept, and overtaking
follows whether the left lane is free. The audit also shows its weak spots: it crashes in
27% of episodes, and about a third of its decision weight comes from cues the seven
driving variables don't name.

That last part is what I care about most: an interpretability tool should make a policy's
weaknesses easy to see, not just produce nice pictures.

It's Apache-2.0, tested, and installs with pip. Feedback very welcome, especially from
people working on RL, robotics or autonomous driving.

👉 <link>

#ReinforcementLearning #Interpretability #MachineLearning #OpenSource #AISafety

---

## 2. Show HN — DRAFT

**Title:** Show HN: PolicyLens – see the concepts an RL agent uses, decision by decision

**Text:**

Hi HN, I'm a final-year AI engineering student and I built PolicyLens, an open-source
(Apache-2.0) Python library for interpreting reinforcement-learning policies.

It hooks into a PyTorch (or Stable-Baselines3) policy while it acts in a Gymnasium
environment, trains a sparse autoencoder on one layer's activations, labels each learned
feature by correlating it with named environment variables, and splits each decision's
logit margin into per-concept contributions (the parts add up exactly when the head after
the layer is linear). It writes a single-file offline HTML dashboard with episode replay
and an audit report.

`pip install -e .` then `policylens demo` runs the CartPole example in about 5 s on a CPU.
There's also a highway-env driving demo where the tool shows the agent leans on lane
position, and that a third of its decisions rely on features none of the driving
variables explain.

Limitations, honestly: discrete actions only, labels are correlations rather than causal
claims, and the bundled driving agent is weak (27% crash rate), which the report says
out loud.

I'd love feedback on the attribution approach and on which environments people would
want next. Repo: <link>

---

## 3. r/reinforcementlearning — DRAFT

**Title:** [P] PolicyLens: sparse autoencoders + concept attribution for RL policies (open source)

**Body:**

I've been working on a small library for interpretability of RL policies and just released
v0.2.0. The pipeline:

- record activations of any layer while the policy acts (PyTorch, SB3 PPO/A2C/DQN)
- train a sparse autoencoder on them
- label features by correlation with state variables, their magnitudes and actions
- attribute each decision's logit margin to features/concepts (gradient × SAE component;
  exact for a linear head, SAE error and remainder reported)
- offline HTML dashboard with episode replay + generated audit report

Demos: CartPole (~5 s on CPU; 10 features carry 99% of the decision contribution, mostly
pole angular velocity) and highway-env `highway-fast-v0` with a DQN agent (lane position is
the strongest concept; ~1/3 of decision weight is in features no driving variable explains).

Things I'm unsure about and would value opinions on:
1. Correlation-based labels are simple and transparent but associative. What would you
   use instead: probes, ablations, something else?
2. Which environment would make the most convincing next demo?

Code: <link>

---

## 4. Outreach templates — DRAFT

### 4a. To an RL / robotics researcher

**Subject:** Interpretability for RL policies: a small open-source tool, feedback welcome

Hi <Name>,

I read your work on <specific paper or topic> and thought this might be relevant. I'm a
final-year AI engineering student at ENSIA (Algeria) and I've built PolicyLens, an
open-source tool that applies sparse autoencoders to RL policies: it finds the features a
policy uses, names them from environment variables, and explains each decision with them.

It runs on a laptop CPU (CartPole in ~5 s) and has a highway driving demo. Would you have
10 minutes to look at it, or tell me which analysis would be most useful for your kind of
policies? <link>

Thank you,
Lina Wafaa Bentiba

### 4b. To a company (robotics, autonomous driving, industrial control)

**Subject:** Explaining RL controller decisions: quick question

Hi <Name>,

I'm building PolicyLens, an open-source toolkit that explains the decisions of
reinforcement-learning policies in terms of concepts from the environment (e.g. lane,
gap to the car ahead), with a replay dashboard and an auto-generated audit report.

I'm trying to learn how teams like <Company> review learned controllers today. Would you
be open to a 15-minute call? I'm not selling anything; I'd like to understand what such a
review needs. The tool is here: <link>

Best regards,
Lina Wafaa Bentiba

### 4c. Short follow-up (any audience)

Hi <Name>, just bringing this back to the top of your inbox. Even a one-line reaction
("useful / not useful for us because…") would help a lot. Thanks! — Lina
