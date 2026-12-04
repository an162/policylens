# PolicyLens — positioning

## One-liner

**PolicyLens shows what a reinforcement-learning policy has learned and why it acts:
it finds the features inside the network, names them as concepts, and explains every
decision in those terms — in one command, on a laptop CPU.**

Shorter variants:

- "Interpretability for RL policies: from activations to explained decisions."
- "See the concepts your RL agent uses, decision by decision."

## The problem

Teams that train RL policies (game agents, robot controllers, driving stacks) mostly
judge them by reward curves and videos. When a policy does something surprising, there
is no standard way to ask *what it was paying attention to*. Two gaps stand out:

1. **Interpretability tools are built for language and vision models.** The best
   sparse-autoencoder and mechanistic-interpretability libraries assume a transformer
   and a text dataset. An RL policy has neither: its "dataset" is the stream of states
   it visits, and the question is about *decisions*, not next tokens.
2. **Explainable-RL tools rarely look inside the network.** Most offer saliency maps,
   SHAP values over inputs, clustering of states or counterfactual rollouts. These
   describe behaviour from the outside; they don't recover the features the network
   itself computes.

Meanwhile, safety and assurance reviews of learned controllers increasingly ask for
evidence about *how* a policy decides, not only how well it scores.

## Who it's for

- **RL researchers** who want to see which features a policy uses beyond its reward curve,
  and compare policies or training runs at the level of learned concepts.
- **Robotics and autonomous-driving ML engineers** who need to debug surprising behaviour
  and justify a policy's decisions to colleagues and reviewers.
- **AI safety and assurance teams** who need a reproducible audit artefact for a learned
  controller.
- **Students and educators** who want a small, readable, end-to-end example of
  sparse autoencoders applied outside language models.

## What it does today (v0.2.0)

All of the following exist in the code and are covered by tests:

1. **Record** — forward hooks capture any layer's activations while a PyTorch policy acts
   in a Gymnasium environment, aligned with observations, actions, rewards and named
   state variables. Stable-Baselines3 PPO, A2C and DQN policies are supported through
   an adapter.
2. **Discover** — a sparse autoencoder decomposes the layer into sparse features.
3. **Label** — each feature is named after the state variable, magnitude or action it
   correlates with most (with the correlation and runner-up shown).
4. **Attribute** — each decision's logit margin is split into contributions from features
   and concepts, plus the autoencoder's error and a bias term, so the parts add up.
5. **Inspect and report** — a self-contained offline HTML dashboard (episode replay,
   concept timelines, per-step explanation) and a generated Markdown/HTML audit report.

Two bundled demos (figures from the README):

- **CartPole** — `policylens demo` runs everything in about 5 seconds on a CPU. The
  autoencoder explains 98.9% of the layer's activation variance with 4.7 active features
  per step; 10 of 93 live features carry 99% of the feature contribution to decisions,
  and they track the pole's angular velocity.
- **Highway driving** — `policylens demo --env highway` (optional extra, ~40 s) explains a
  small DQN agent on a four-lane highway with seven driving variables. Lane position is
  its strongest learned concept; overtaking decisions follow whether the left lane is
  free and the closing speed to the car ahead; and about a third of the decision weight
  comes from features that match none of the seven variables. The audit also surfaces
  that this demo agent crashes in 27% of episodes and barely beats "always slow down"
  on return — exactly the kind of finding the tool is for.

**Coming soon (not in v0.2):** continuous actions, image and recurrent policies, more
environments (MiniGrid, continuous-control driving) and a stronger driving policy, causal
checks (feature ablation, steering), TopK autoencoders, natural-language concept labels.

## Why now

- Sparse autoencoders have become a standard tool for finding interpretable features
  in neural networks, with mature open-source libraries for language models. Applying
  them to RL policies is still mostly one-off research code.
- RL is moving into settings where decisions must be explained: robotics, driving,
  industrial control, and agents trained with RL.
- Assurance and documentation expectations for deployed AI keep rising; a generated,
  reproducible report is easier to defend than screenshots.

## Differentiation

| | PolicyLens | LLM interpretability libraries | General attribution libraries | Explainable-RL toolkits |
|---|---|---|---|---|
| Built for RL rollouts and decisions | yes | no | no | yes |
| Finds internal features (SAEs) | yes | yes | no | rarely |
| Names features with environment concepts | yes | no (text-based) | partial (TCAV needs concept sets) | no |
| Decision attribution that adds up | yes | n/a | yes (input-level) | varies |
| Offline dashboard + audit report | yes | dashboards for LLM features | no | varies |
| Runs end to end on a laptop CPU | yes (5 s CartPole, ~40 s driving) | usually GPU-scale | yes | varies |

The honest summary: PolicyLens is **small and focused**. It does not replace general
attribution libraries or LLM interpretability stacks; it connects the SAE idea to the
data and questions RL practitioners actually have, and packages the result as something
you can hand to a reviewer.

## Business model (plan only)

Open core. The library is Apache-2.0 and stays fully usable on its own. Paid offerings
are **planned, not built**: a hosted dashboard, team workspaces, and compliance-grade
report templates. See [`pricing.md`](pricing.md) for the sketch.

## Messaging guardrails

- Claim only what is in the code; label everything else "coming soon".
- Quote numbers only from the README or `docs/dev/PROGRESS.md`.
- Concept labels are correlations, not causal claims; say so when it matters.
- PolicyLens is general-purpose; do not reference unpublished research.
