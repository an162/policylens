# Landscape: interpretability tools and alternatives

Researched 2026-12-03. Descriptions are summarised from each project's own pages
or papers; check the linked source for current status before quoting.

## 1. Sparse-autoencoder and mechanistic-interpretability libraries (language-model focused)

| Tool | What it is | Relation to PolicyLens |
|---|---|---|
| [SAELens](https://github.com/decoderesearch/SAELens) ([PyPI](https://pypi.org/project/sae-lens)) | Library for training and analysing sparse autoencoders, downloading pre-trained SAEs and generating feature dashboards (SAE-Vis); integrates with TransformerLens. | The reference SAE toolkit, built around transformer language models. PolicyLens applies the same idea to RL policies, where the data is rollouts and the question is decisions. |
| [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) ([PyPI](https://pypi.org/project/transformer-lens)) | Mechanistic-interpretability library for GPT-style language models with hooks into every activation. | Transformer-specific; PolicyLens works with any PyTorch `nn.Module` via forward hooks. |
| nnsight / nnterp ([nnterp paper, arXiv 2511.14465](https://arxiv.org/pdf/2511.14465v2)) | NNsight runs interventions directly on HuggingFace model implementations; nnterp wraps it with a standardised interface. | Again language-model centred. |

**Takeaway:** mature tooling exists for features in language models; none of these is
designed around RL environments, state variables or per-decision explanations.

## 2. General attribution libraries

| Tool | What it is | Relation |
|---|---|---|
| [Captum](https://github.com/meta-pytorch/captum) ([paper](https://arxiv.org/abs/2009.07896), [PyPI](https://pypi.org/project/captum)) | Meta's PyTorch interpretability library: Integrated Gradients, TCAV, influence functions and more, across modalities; Captum Insights for visualisation. | Attributes predictions to inputs, neurons or layers, and TCAV tests user-supplied concepts. PolicyLens instead discovers features with an SAE and names them from environment state automatically. The two are complementary (Captum's integrated gradients is a natural roadmap item for nonlinear heads). |

## 3. Explainable-RL toolkits

| Tool | What it is | Relation |
|---|---|---|
| [ARLIN (MITRE)](https://arxiv.org/abs/2311.15838v1) ([code](https://github.com/mitre/arlin), [NeurIPS 2023 page](https://neurips.cc/virtual/2023/75190)) | Python library for explaining trained deep-RL policies before deployment: latent-space analysis, cluster analysis, semi-aggregated MDP analysis; aimed at assurance and vulnerability detection. | Closest in audience (assurance). ARLIN analyses latent space and states globally; PolicyLens decomposes a layer into SAE features, names them, and explains individual decisions. |
| [IxDRL (SRI International)](https://github.com/SRI-AIC/ixdrl) | Explains agent competence through "interestingness" analysis; supports RLlib. | Behaviour-level analysis rather than internal features. |
| [SafeRL-Lite](https://arxiv.org/html/2506.17297v1) | Lightweight constrained-RL library with SHAP and saliency explanations. | Input-level explanations bundled with a training library. |
| [explainable-rl](https://github.com/gsassatelli/explainable-rl) | Pip-installable XRL framework aimed at pricing / business decisions. | Domain-specific. |

## 4. Research applying SAEs to RL

| Work | Notes |
|---|---|
| [Sparse Autoencoders for Interpretability in RL Models (DuPlessie, MIT PRIMES 2024)](https://math.mit.edu/research/highschool/primes/materials/2024/DuPlessie.pdf) | Student research: SAEs on a DQN playing Ms. Pac-Man; reports many dead features. |
| [Dead feature counts predict DQN effectiveness (DuPlessie, MIT PRIMES 2025)](https://math.mit.edu/research/highschool/primes/materials/2025/DuPlessie.pdf) | Follow-up relating dead SAE features to policy performance. |
| [Data-Centric Interpretability for LLM-based Multi-Agent RL (Yan et al., ICLR 2026)](https://arxiv.org/abs/2602.05183v2) | Pretrained SAEs on LLM agents trained with RL (Diplomacy). |

**Takeaway:** SAEs on RL policies are an active research direction, but the work
lives in one-off code. There is room for a reusable, tested library.

## 5. Where PolicyLens fits

- **Gap it fills:** an end-to-end, RL-native pipeline (record → SAE features → concept
  names → per-decision attribution → dashboard and report), small enough to run on a
  laptop CPU and read in an afternoon.
- **What it does not try to be:** a replacement for Captum's breadth of attribution
  methods, SAELens's scale and LLM ecosystem, or ARLIN's global policy analyses.
- **Credible near-term integrations (roadmap):** integrated gradients for nonlinear heads,
  TopK SAEs, more environments, causal feature ablation.

## Sources

- SAELens: https://github.com/decoderesearch/SAELens · https://pypi.org/project/sae-lens
- TransformerLens: https://github.com/TransformerLensOrg/TransformerLens · https://pypi.org/project/transformer-lens
- nnterp / NNsight: https://arxiv.org/pdf/2511.14465v2
- Captum: https://github.com/meta-pytorch/captum · https://arxiv.org/abs/2009.07896 · https://pypi.org/project/captum
- ARLIN: https://arxiv.org/abs/2311.15838v1 · https://neurips.cc/virtual/2023/75190
- IxDRL: https://github.com/SRI-AIC/ixdrl
- SafeRL-Lite: https://arxiv.org/html/2506.17297v1
- explainable-rl: https://github.com/gsassatelli/explainable-rl
- DuPlessie 2024: https://math.mit.edu/research/highschool/primes/materials/2024/DuPlessie.pdf
- DuPlessie 2025: https://math.mit.edu/research/highschool/primes/materials/2025/DuPlessie.pdf
- Yan et al. 2026: https://arxiv.org/abs/2602.05183v2
