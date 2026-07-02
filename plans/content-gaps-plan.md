# Content Gaps — "Hero" Completeness Implementation Plan

> **Purpose:** A full-site audit (July 2026) against the current ML/AI interview landscape found that EpochZero is deep in system design, agents/MCP-A2A, DSA, and classic ML — but has five pillar-level gaps (reasoning models & test-time compute, reinforcement learning, causal inference, knowledge distillation, interpretability) plus a set of completeness and career-polish gaps. This plan closes all of them.
>
> **Estimated new pages:** ~52 new pages + 1 structural fix (`tries/index.md`) + nav/cross-reference updates
> **Task ID prefix:** `CG` (Content Gaps)
> **Dependencies:** All prior plans (initial, math-foundations, ml-system-design, genai-deep-dive, dsa-patterns, mcp-a2a) are complete. This plan only adds; it does not refactor existing pages except where cross-links are added.

---

## Conventions (read before starting any task)

- **Templates:** Use the templates in `_templates/` at the repo root (`concept-template.md`, `question-template.md`, `system-design-template.md`, `company-guide-template.md`). Follow `docs/contributing.md`.
- **Page anatomy (concept pages):** TL;DR → Intuition → Deep dive sections with Mermaid diagrams → Code Implementation (runnable Python) → Interview Angle (5–8 real question phrasings) → Common Mistakes → Connections (cross-links) → Knowledge Check (5-question quiz using the existing quiz widget format from `docs/assets/javascripts/quiz.js`).
- **Math:** MathJax via `pymdownx.arithmatex` — use `$$...$$` / `$...$`. `\boldsymbol` is available.
- **Code blocks:** Every fence must declare a language (the linter enforces this — see `scripts/lint_content.py`).
- **Quality gate for every task:** `mkdocs build --strict` passes with zero warnings, and `python scripts/lint_content.py` passes.
- **Nav:** `mkdocs.yml` has exactly 7 top-level tabs (Home, Foundations, Deep Learning, GenAI, ML System Design, Coding, Interview Prep). Do NOT add new tabs — nav overflow was fixed in commit `1330bfc`. All new sections nest inside existing tabs.
- **Tags:** Add appropriate `tags:` frontmatter to every new page (see existing pages for the taxonomy).

---

## Gap Analysis: What's Missing and Why It Matters

| # | Gap | Current Coverage | Why it matters for 2025–2026 interviews |
|---|---|---|---|
| 1 | Reasoning models & test-time compute | None. `nlp/fine-tuning/rlhf-dpo.md` stops at DPO | The defining LLM topic of 2025–2026 (o-series, R1, Gemini thinking). Asked at every frontier lab and increasingly everywhere |
| 2 | Modern post-training pipeline | Fine-tuning pages framed pre-2024 | SFT → preference tuning → RLVR pipeline, rejection sampling, RLAIF, merging are standard questions |
| 3 | Reinforcement learning | **Zero RL anywhere on the site** | MDPs/Q-learning/PPO are classic; bandits appear in every recsys/ads system design round; RLHF/RLVR presume RL vocabulary |
| 4 | Causal inference & uplift | Only `ab-testing.md` + `hypothesis-testing.md` | Meta/Netflix/Uber/DoorDash ML rounds go well past A/B tests |
| 5 | Knowledge distillation | None (classic or LLM) | Constantly asked in efficiency/serving contexts; R1-style reasoning distillation is current |
| 6 | Interpretability | None (no SHAP/LIME, no mech interp) | Classic ML rounds ask feature attribution; Anthropic/DeepMind ask mechanistic interpretability |
| 7 | Agent evaluation, computer-use & coding agents | Protocols/orchestration covered; agent evals and newer agent types absent | τ-bench/SWE-bench-style evals and computer-use agents are 2026 staples |
| 8 | Speculative decoding & disaggregated serving | Inference-optimization section otherwise complete | Standard LLM-serving interview questions |
| 9 | SSMs / Mamba / linear attention | Not covered | "What comes after transformers?" discussion question |
| 10 | Self-supervised & contrastive learning | Site covers *using* embeddings, not training them | SimCLR/InfoNCE/CLIP objectives asked in DL and retrieval rounds |
| 11 | GANs | Architectures section has VAEs but no GANs | "GAN vs VAE vs diffusion" is a perennial |
| 12 | Flow matching, video generation, world models | Diffusion covered; the 2025+ formulations absent | Sora/Veo-class questions at multimodal teams |
| 13 | VLA / robotics foundation models | None | "Physical AI" hiring wave (Nvidia, Tesla, Figure) |
| 14 | Time-series fundamentals | Forecasting *systems* only | Modeling page missing (classical vs deep, backtesting) |
| 15 | Federated learning & differential privacy | System-level compliance page only | Apple/Google privacy-team staples |
| 16 | Active learning & weak supervision | None | Pairs with data-curation/labeling; data-centric AI rounds |
| 17 | Company guides: Nvidia, TikTok/ByteDance, xAI, Databricks, AI startups | 9 guides exist | Among the highest-volume ML hirers not covered |
| 18 | Role-based study tracks | Time-based plans only | MLE vs Applied Scientist vs Research Engineer vs AI Engineer prep differs materially |
| 19 | ML product sense round | Partially in `metrics-design.md` | Distinct interview format at Meta-like companies |
| 20 | Career endgame: negotiation, take-homes, resume | None | High-traffic "hero" content |
| 21 | Probability puzzles & rapid-fire question bank | Theory pages only, no drill pages | Last-day prep; high traffic |
| 22 | From-scratch: PCA, KNN, DPO/GRPO, InfoNCE, speculative decoding, diffusion loop, MoE router | Good base list exists | Rounds out both from-scratch sections |
| 23 | `coding/dsa-patterns/tries/index.md` | Missing — only pattern dir without an index | Structural inconsistency |

---

## Phase Dependency Graph

```
CG-0 (placeholders + nav)
 ├── CG-1 (reasoning & post-training)
 ├── CG-2 (reinforcement learning)
 ├── CG-3 (causal inference & experimentation)
 ├── CG-4 (classic DL & ML completeness)
 ├── CG-5 (GenAI frontier)
 ├── CG-6 (interview prep & career)
 └── CG-7 (from-scratch coding)
       └── CG-8 (cross-linking, study-plan updates, QA)  ← requires CG-1..CG-7
```

Phases CG-1 through CG-7 are independent of each other and can be executed by separate agents in parallel once CG-0 lands.

---

## Phase CG-0 — Placeholder Files & Navigation

> **Goal:** Create every new file as a placeholder (title + one-line description + `tags:` frontmatter) and wire up `mkdocs.yml` so parallel content agents never touch the nav again.

### CG-0.1 — Create placeholder files

**Task:** Create all files listed below with valid frontmatter, an H1, and a one-sentence description. No content yet.

```
docs/genai/reasoning/
├── index.md
├── test-time-compute.md
├── reasoning-rl.md
└── reasoning-distillation.md

docs/genai/post-training/
├── index.md
├── post-training-pipeline.md
├── preference-optimization-advanced.md
└── model-merging.md

docs/deep-learning/reinforcement-learning/
├── index.md
├── rl-fundamentals.md
├── policy-gradient-methods.md
└── multi-armed-bandits.md

docs/ml-fundamentals/causal-inference/
├── causal-inference-fundamentals.md
└── uplift-modeling.md

docs/ml-fundamentals/
├── time-series-forecasting.md
├── model-explainability.md
├── privacy-preserving-ml.md
└── active-learning-weak-supervision.md

docs/deep-learning/architectures/
├── gans.md
└── state-space-models.md

docs/deep-learning/training-practices/
├── knowledge-distillation.md
└── self-supervised-learning.md

docs/genai/llm-internals/
└── mechanistic-interpretability.md

docs/genai/inference-optimization/
├── speculative-decoding.md
└── disaggregated-serving.md

docs/genai/multimodal/
├── video-generation-world-models.md
└── vla-robotics-foundation-models.md

docs/genai/agentic-systems/
├── computer-use-agents.md
└── coding-agents.md

docs/genai/evaluation/
└── agent-evaluation.md

docs/ml-system-design/recommendation-systems/
└── bandits-and-exploration.md

docs/ml-system-design/framework/
└── advanced-experimentation.md

docs/ml-system-design/
└── ml-product-sense.md

docs/company-guides/
├── nvidia.md
├── tiktok-bytedance.md
├── xai.md
├── databricks.md
└── ai-startups.md

docs/study-plans/
└── role-based-tracks.md

docs/career/
├── index.md
├── resume-and-portfolio.md
├── take-home-assignments.md
└── offer-negotiation.md

docs/math-foundations/probability-statistics/
└── probability-puzzles.md

docs/resources/
└── rapid-fire-questions.md

docs/coding/implement-from-scratch/
├── pca.md
└── knn.md

docs/coding/genai-from-scratch/
├── dpo-grpo-loss.md
├── contrastive-embeddings.md
├── speculative-decoding.md
├── diffusion-sampler.md
└── moe-router.md

docs/coding/dsa-patterns/tries/
└── index.md            # structural fix — mirror the other pattern index pages
```

### CG-0.2 — Update `mkdocs.yml` nav

**Task:** Insert all new pages into the nav. Exact placements:

Under `GenAI:` — add two new sections after `Pre-training:`:
```yaml
    - Reasoning & Test-Time Compute:
      - genai/reasoning/index.md
      - genai/reasoning/test-time-compute.md
      - genai/reasoning/reasoning-rl.md
      - genai/reasoning/reasoning-distillation.md
    - Post-Training:
      - genai/post-training/index.md
      - genai/post-training/post-training-pipeline.md
      - genai/post-training/preference-optimization-advanced.md
      - genai/post-training/model-merging.md
```

Under `GenAI > LLM Internals:` (after `mixture-of-experts.md`):
```yaml
      - genai/llm-internals/mechanistic-interpretability.md
```

Under `GenAI > Inference Optimization:` (after `continuous-batching.md`):
```yaml
      - genai/inference-optimization/speculative-decoding.md
      - genai/inference-optimization/disaggregated-serving.md
```

Under `GenAI > Multimodal AI:` (after `video-understanding.md`):
```yaml
      - genai/multimodal/video-generation-world-models.md
      - genai/multimodal/vla-robotics-foundation-models.md
```

Under `GenAI > Agentic Systems:` (after `memory-and-state.md`):
```yaml
      - genai/agentic-systems/computer-use-agents.md
      - genai/agentic-systems/coding-agents.md
```

Under `GenAI > Evaluation:` (after `benchmarks.md`):
```yaml
      - genai/evaluation/agent-evaluation.md
```

Under `Deep Learning:` — add a new section after `Training Practices:`:
```yaml
    - Reinforcement Learning:
      - deep-learning/reinforcement-learning/index.md
      - deep-learning/reinforcement-learning/rl-fundamentals.md
      - deep-learning/reinforcement-learning/policy-gradient-methods.md
      - deep-learning/reinforcement-learning/multi-armed-bandits.md
```

Under `Deep Learning > Architectures:` (after `autoencoders-vaes.md`):
```yaml
      - deep-learning/architectures/gans.md
      - deep-learning/architectures/state-space-models.md
```

Under `Deep Learning > Training Practices:` (after `distributed-training.md`):
```yaml
      - deep-learning/training-practices/knowledge-distillation.md
      - deep-learning/training-practices/self-supervised-learning.md
```

Under `Foundations > ML Fundamentals:` — add a subsection after `Feature Engineering:` and extend the flat list:
```yaml
      - Causal Inference:
        - ml-fundamentals/causal-inference/causal-inference-fundamentals.md
        - ml-fundamentals/causal-inference/uplift-modeling.md
```
and after `ml-fundamentals/probabilistic-foundations.md`:
```yaml
      - ml-fundamentals/time-series-forecasting.md
      - ml-fundamentals/model-explainability.md
      - ml-fundamentals/privacy-preserving-ml.md
      - ml-fundamentals/active-learning-weak-supervision.md
```

Under `Foundations > Math Foundations > Probability & Statistics:` (after `bayesian-inference.md`):
```yaml
        - math-foundations/probability-statistics/probability-puzzles.md
```

Under `ML System Design:` — `ml-system-design/ml-product-sense.md` directly after `design-framework.md`; `bandits-and-exploration.md` at the end of `Recommendation Systems:`; `advanced-experimentation.md` at the end of `Framework:`.

Under `Coding > Implement from Scratch:` (after `training-loop.md`):
```yaml
      - coding/implement-from-scratch/pca.md
      - coding/implement-from-scratch/knn.md
```

Under `Coding > GenAI from Scratch:` (after `a2a-server.md`):
```yaml
      - coding/genai-from-scratch/dpo-grpo-loss.md
      - coding/genai-from-scratch/contrastive-embeddings.md
      - coding/genai-from-scratch/speculative-decoding.md
      - coding/genai-from-scratch/diffusion-sampler.md
      - coding/genai-from-scratch/moe-router.md
```

Under `Coding > DSA Patterns > Tries:` — add `coding/dsa-patterns/tries/index.md` **before** `trie-patterns.md`.

Under `Home > Study Plans:` (after `12-week-plan.md`):
```yaml
      - Role-Based Tracks: study-plans/role-based-tracks.md
```

Under `Interview Prep > Company Guides:` (after `deepmind.md`):
```yaml
      - company-guides/nvidia.md
      - company-guides/tiktok-bytedance.md
      - company-guides/xai.md
      - company-guides/databricks.md
      - company-guides/ai-startups.md
```

Under `Interview Prep:` — add a `Career:` section between `Company Guides:` and `Resources:`:
```yaml
    - Career:
      - career/index.md
      - career/resume-and-portfolio.md
      - career/take-home-assignments.md
      - career/offer-negotiation.md
```

Under `Interview Prep > Resources:` (after `practice-platforms.md`):
```yaml
      - resources/rapid-fire-questions.md
```

**Acceptance Criteria:**
- `mkdocs build --strict` passes; every new page appears in the sidebar; still exactly 7 top-level tabs; no orphaned pages (mkdocs "pages exist but not in nav" info list unchanged or shrunk).

---

## Phase CG-1 — Reasoning & Post-Training (8 pages)

> **Goal:** Cover the single biggest gap: how modern models are trained after pre-training and how they reason at inference time. Highest-priority phase.

### CG-1.1 — `genai/reasoning/index.md`
Section landing page: what "reasoning models" are (o-series, DeepSeek-R1, Gemini thinking, Claude extended thinking), the train-time vs test-time compute trade-off (cite the scaling intuition), map of the section, who asks this (frontier labs, but increasingly every GenAI role).

### CG-1.2 — `genai/reasoning/test-time-compute.md`
**Content requirements:**
- Inference-time scaling: why more tokens at inference can substitute for more parameters; compute-optimal test-time scaling intuition
- Techniques taxonomy: chain-of-thought prompting (link existing page) → self-consistency / majority voting → best-of-N with reward models → tree/graph search over reasoning steps (ToT, MCTS-style) → iterative refinement/self-correction
- Verifiers: outcome reward models vs process reward models (PRMs); verifier-guided search; when verification is easier than generation (code, math) vs not
- Budget forcing / thinking-token budgets; latency & cost implications for serving (link `inference-optimization/cost-optimization.md`)
- Failure modes: overthinking, reward hacking of verifiers, self-correction that makes answers worse
- Mermaid: decision tree "which test-time strategy given task verifiability + budget"
- Code: best-of-N sampling with a scoring function; self-consistency vote over sampled CoTs
- Interview Angle: "How would you spend a 10× inference budget to improve accuracy?", "ORM vs PRM?", "Design a math-solver that trades latency for accuracy"

### CG-1.3 — `genai/reasoning/reasoning-rl.md`
**Content requirements:**
- RLVR (RL from verifiable rewards): the R1/o-series recipe — RL on problems with checkable answers (math, code, unit tests); why it sidesteps reward-model hacking
- GRPO deep dive: group-relative baseline, no value network, contrast with PPO (clip objective, KL penalty to reference policy); full loss written in MathJax
- Emergent behaviors: long CoT, self-verification, "aha" backtracking; length hacking and mitigation
- Reward design: binary verifiable vs learned RM vs rubric/LLM-judge rewards; process supervision
- Data: problem difficulty curricula, filtering by pass-rate, on-policy vs off-policy data
- Relationship to RLHF/DPO (link `nlp/fine-tuning/rlhf-dpo.md`) and to RL fundamentals (link `deep-learning/reinforcement-learning/policy-gradient-methods.md` — CG-2)
- Code: minimal GRPO advantage computation over a group of sampled completions
- Interview Angle: "Why did GRPO replace PPO for reasoning training?", "How do you prevent reward hacking with an LLM judge?", "Why does RLVR work better on math/code than on creative writing?"

### CG-1.4 — `genai/reasoning/reasoning-distillation.md`
**Content requirements:**
- Distilling reasoning: SFT on teacher CoT traces (R1-distill recipe); why small models can imitate but not always generalize reasoning
- Trace curation: rejection sampling from the teacher, filtering by correctness, decontamination
- Distillation vs doing RL directly on the small model — when each wins; compute trade-offs
- Relationship to classic KD (link `deep-learning/training-practices/knowledge-distillation.md` — CG-4)
- Interview Angle: "You need o-level math skills in a 7B model — walk me through it"

### CG-1.5 — `genai/post-training/index.md`
Landing page: the modern post-training pipeline diagram (pre-training → mid-training/annealing → SFT → preference optimization → RLVR → safety training), what each stage contributes, and how this section relates to `nlp/fine-tuning/` (that section = mechanics of tuning; this section = the full production recipe).

### CG-1.6 — `genai/post-training/post-training-pipeline.md`
**Content requirements:**
- Stage-by-stage: data mix and objective per stage; instruction data sources (human, synthetic — link `synthetic-data/`); annealing/mid-training on high-quality data
- Rejection sampling / iterative SFT loops (Llama-style); when to interleave RL and SFT
- RLAIF and constitutional AI: AI feedback replacing human preference labels; critique-and-revise
- Evaluation during post-training: benchmark suites, regression detection, capability vs alignment tension (link `genai/evaluation/`)
- Catastrophic forgetting and how labs mitigate it (data replay, KL anchoring)
- Mermaid pipeline diagram with data + eval feedback loops
- Interview Angle: "Design the post-training pipeline for a new open-weights model", "Where do most post-training quality wins come from?"

### CG-1.7 — `genai/post-training/preference-optimization-advanced.md`
**Content requirements:**
- Beyond DPO: IPO, KTO, ORPO, SimPO — one-paragraph each with the loss and the problem it fixes (DPO overfitting, unpaired data, reference-free)
- On-policy vs off-policy preference data; iterative/online DPO
- Reward model training: Bradley-Terry, margin losses, RM overoptimization (Goodhart) and KL-budget intuition
- Choosing between RLHF-with-PPO, DPO-family, and RLVR by task type — decision table
- Interview Angle: "DPO looked great in papers — why do labs still run RL?", "How do you detect reward-model overoptimization?"

### CG-1.8 — `genai/post-training/model-merging.md`
**Content requirements:**
- Weight averaging / model soups, spherical interpolation, task arithmetic (task vectors), TIES/DARE merging
- Why merging works (linear mode connectivity intuition), when it fails (different pre-training)
- Practical uses: combining capability checkpoints, cheap ensembling, merging LoRA adapters (link `nlp/fine-tuning/lora-peft.md`)
- Code: task-vector merge of two fine-tuned checkpoints in PyTorch
- Interview Angle: "You have a code model and a chat model from the same base — options to get both capabilities in one model?"

**Acceptance criteria (all CG-1):** concept-template structure, quiz per page, cross-links resolve, `mkdocs build --strict` clean.
**Dependencies:** CG-0.

---

## Phase CG-2 — Reinforcement Learning Pillar (5 pages)

> **Goal:** The site currently has zero RL. Build the pillar that classic interviews assume and that RLHF/RLVR content depends on.

### CG-2.1 — `deep-learning/reinforcement-learning/index.md`
Landing page: where RL shows up in ML interviews (recsys explore/exploit, ads, RLHF vocabulary, robotics), section map, honest scoping ("you rarely need deep RL theory outside research roles — you always need bandits and PPO vocabulary").

### CG-2.2 — `deep-learning/reinforcement-learning/rl-fundamentals.md`
**Content requirements:**
- MDPs: states, actions, rewards, transitions, discounting; episodic vs continuing
- Value functions: V, Q, Bellman equations (MathJax); policy vs value iteration
- Model-free learning: Monte Carlo vs TD; Q-learning and SARSA (on-policy vs off-policy — define carefully, this vocabulary is reused in RLHF pages)
- Function approximation and DQN in two paragraphs (replay buffer, target network)
- Exploration: ε-greedy, optimism, entropy bonuses
- Code: tabular Q-learning on a gridworld (numpy, no gym dependency)
- Interview Angle: "Explain Q-learning to a PM", "On-policy vs off-policy?", "Why discount?"

### CG-2.3 — `deep-learning/reinforcement-learning/policy-gradient-methods.md`
**Content requirements:**
- REINFORCE: derivation of the policy gradient (log-derivative trick), variance problem, baselines
- Actor-critic: advantage function, GAE in brief
- PPO: clipped surrogate objective written out, why clipping ≈ trust region, KL penalties; PPO as the historical workhorse of RLHF
- Bridge section: "from PPO on games to PPO on tokens" — states=context, actions=tokens, reward at sequence end; sets up `genai/reasoning/reasoning-rl.md` (link)
- Code: REINFORCE with baseline on a toy bandit/CartPole-like simulator in numpy/PyTorch
- Interview Angle: "Derive the policy gradient", "Why does PPO clip?", "What's the baseline for and why doesn't it bias the gradient?"

### CG-2.4 — `deep-learning/reinforcement-learning/multi-armed-bandits.md`
**Content requirements:**
- Explore/exploit; regret definition
- ε-greedy, UCB (with the confidence-bound intuition), Thompson sampling (Beta-Bernoulli worked example)
- Contextual bandits: LinUCB sketch; bandits as "RL with one step"
- Where they appear in industry: ad/content ranking exploration, cold-start (link `recommendation-systems/cold-start-strategies.md`), dynamic pricing (link), A/B testing alternatives
- Code: Thompson sampling simulation comparing regret vs ε-greedy, with a plot description
- Interview Angle: "When would you use a bandit instead of an A/B test?", "UCB vs Thompson?"

### CG-2.5 — `ml-system-design/recommendation-systems/bandits-and-exploration.md`
System-design treatment (use `system-design-template.md`): exploration in production ranking systems — position bias, exploration budget, off-policy evaluation (IPS/DR estimators), logging policies, incrementality. Case framing: "add exploration to a feed-ranking system without tanking engagement." Links: `feed-ranking.md`, `multi-objective-ranking.md`, `multi-armed-bandits.md`, `ab-testing.md`.

**Dependencies:** CG-0. CG-2.5 also reads CG-2.4.

---

## Phase CG-3 — Causal Inference & Experimentation (3 pages)

### CG-3.1 — `ml-fundamentals/causal-inference/causal-inference-fundamentals.md`
**Content requirements:**
- Correlation vs causation with an ML-flavored example (feature importance ≠ causal effect)
- Potential outcomes framework: ATE/ATT, the fundamental problem of causal inference; randomization as the gold standard
- Observational methods: propensity scores (matching/IPW), difference-in-differences, instrumental variables, regression discontinuity — one worked mini-example each
- DAGs and confounders/colliders/mediators; backdoor criterion at intuition level
- Where it shows up in ML work: selection bias in training data, feedback loops in recsys, marketing attribution
- Code: propensity-score weighting on a small synthetic dataset showing bias correction
- Interview Angle: "Users who use feature X churn less — should we push feature X?", "IV in two minutes"

### CG-3.2 — `ml-fundamentals/causal-inference/uplift-modeling.md`
**Content requirements:**
- Uplift vs propensity vs response modeling (the 2×2 persuadables/sure-things/lost-causes/sleeping-dogs framing)
- Meta-learners: S/T/X-learner; causal forests in brief; qini curves / uplift evaluation
- Production uses: promo targeting, retention campaigns, ad incrementality
- Code: T-learner with two gradient-boosted models on synthetic data
- Interview Angle: "Design churn-prevention targeting — why is a churn classifier the wrong model?"

### CG-3.3 — `ml-system-design/framework/advanced-experimentation.md`
**Content requirements:** (system-design framing; extends `evaluation-and-experimentation.md` and `model-serving/ab-testing.md` — link both, don't duplicate basics)
- Variance reduction: CUPED, stratification
- Interference & network effects: cluster randomization, switchback tests (marketplaces), synthetic control
- Sequential testing / always-valid p-values; peeking problem
- Interleaving for ranking evaluation; pairing with offline replay
- Long-term effects: holdouts, surrogate metrics
- Experimentation platforms at scale (link `infrastructure/experiment-platforms.md`)
- Interview Angle: "Test a new ETA model in a two-sided marketplace", "Your metric moved on day 2 — ship it?"

**Dependencies:** CG-0.

---

## Phase CG-4 — Classic DL & ML Completeness (9 pages)

### CG-4.1 — `deep-learning/architectures/gans.md`
Generator/discriminator minimax objective, training instabilities (mode collapse, vanishing gradients), DCGAN/WGAN-GP/StyleGAN lineage in brief, GAN vs VAE vs diffusion comparison table (link `autoencoders-vaes.md`, `genai/multimodal/diffusion-models.md`), where GANs survive today (super-resolution, distillation of diffusion models). Code: minimal GAN training loop on 2-D toy data.

### CG-4.2 — `deep-learning/architectures/state-space-models.md`
Why attention is O(n²); linear attention family in brief; SSM lineage S4 → Mamba (selective state spaces, hardware-aware scan) at interview depth; hybrid architectures (sliding-window + full attention, Jamba-style attention+SSM); comparison table transformers vs SSMs (training parallelism, inference memory, recall ability); honest status "attention still dominates frontier models, hybrids are the practical trend". Links: `attention-variants.md`, `kv-cache.md`, `context-windows.md`.

### CG-4.3 — `deep-learning/training-practices/knowledge-distillation.md`
Classic KD: teacher soft labels, temperature, why dark knowledge helps; feature/attention distillation; self-distillation. LLM-era: sequence-level distillation, logit distillation vs SFT-on-outputs, on-policy distillation; distillation for serving cost (link `inference-optimization/cost-optimization.md`, `genai/reasoning/reasoning-distillation.md`). Code: KD loss (CE + KL with temperature) in PyTorch.

### CG-4.4 — `deep-learning/training-practices/self-supervised-learning.md`
Pretext tasks; contrastive learning: InfoNCE derivation, SimCLR (augmentations, temperature, batch size), MoCo momentum encoder in brief; non-contrastive (BYOL/DINO) intuition; masked modeling (BERT/MAE) as the other family; CLIP as contrastive multimodal (link `vision-language-models.md`); how embedding models for retrieval are trained — hard negatives, in-batch negatives (link `genai/rag/embedding-models.md`). Code: InfoNCE loss. This page is the conceptual anchor for CG-7.4.

### CG-4.5 — `genai/llm-internals/mechanistic-interpretability.md`
Features vs neurons, superposition hypothesis; induction heads and in-context learning; sparse autoencoders for feature extraction; circuits, activation patching/ablation as methods; probing vs mech interp; why it matters (safety auditing, steering); honest scope note (asked at Anthropic/DeepMind research roles — link `company-guides/anthropic.md`). Also cover classic-ML explainability contrast in one paragraph linking `ml-fundamentals/model-explainability.md`.

### CG-4.6 — `ml-fundamentals/model-explainability.md`
Global vs local explanations; permutation importance and its correlated-features trap; SHAP (Shapley intuition, TreeSHAP), LIME, partial dependence/ICE; counterfactual explanations; explaining to regulators vs debugging (link `ml-system-design/infrastructure/privacy-and-compliance.md`); pitfalls (explaining the model ≠ explaining reality — link `causal-inference-fundamentals.md`). Code: SHAP on a gradient-boosted model.

### CG-4.7 — `ml-fundamentals/time-series-forecasting.md`
Stationarity, trend/seasonality decomposition; classical: ARIMA/ETS at interview depth; ML approaches: gradient boosting with lag features (the industry workhorse — be opinionated), deep (DeepAR/N-BEATS/TFT one paragraph each), foundation models for time series in brief; backtesting correctly (no shuffled CV — link `cross-validation.md`); metrics (MAPE/sMAPE/pinball); link `forecasting-and-planning/` system pages.

### CG-4.8 — `ml-fundamentals/privacy-preserving-ml.md`
Differential privacy: ε-δ definition at intuition level, DP-SGD, privacy/utility trade-off; federated learning: FedAvg, systems challenges (stragglers, non-IID), secure aggregation; membership-inference and model-inversion attacks as motivation; LLM memorization & training-data extraction; when each technique is actually used (Apple/Google examples). Links: `privacy-and-compliance.md`, `edge-and-on-device-ml.md`.

### CG-4.9 — `ml-fundamentals/active-learning-weak-supervision.md`
Active learning: uncertainty/margin/entropy sampling, query-by-committee, diversity sampling, practical loop design + when it fails (noisy oracles); weak supervision: labeling functions, Snorkel-style label models; LLMs as labelers changing the economics (link `genai/synthetic-data/llm-data-labeling.md`); data-centric AI framing. Links: `data-curation.md`, `data-quality.md`.

**Dependencies:** CG-0.

---

## Phase CG-5 — GenAI Frontier (7 pages)

### CG-5.1 — `genai/inference-optimization/speculative-decoding.md`
Draft-then-verify: why verification of k tokens costs one target-model pass; acceptance/rejection sampling that preserves the target distribution (state the theorem, prove at intuition level); draft model choices (small LM, n-gram, Medusa/EAGLE-style self-drafting heads); acceptance-rate economics — when speculation hurts; interaction with batching (link `continuous-batching.md`). Code: greedy speculative decoding loop with a toy draft/target pair. This page pairs with CG-7.5.

### CG-5.2 — `genai/inference-optimization/disaggregated-serving.md`
Prefill vs decode: compute-bound vs memory-bandwidth-bound; why colocating them causes interference (TTFT vs ITL trade-off); disaggregated architecture: prefill fleet, decode fleet, KV-cache transfer (and its network cost); prefix caching tie-in (link `production-patterns/caching-strategies.md`, `llm-internals/kv-cache.md`); scheduling policies, SLO-aware routing; vLLM/SGLang ecosystem status. Mermaid: request flow through a disaggregated cluster.

### CG-5.3 — `genai/multimodal/video-generation-world-models.md`
Latent video diffusion: spatiotemporal latents, DiT backbones; **flow matching** subsection: continuous normalizing flows framing, why it replaced DDPM-style objectives in frontier image/video models (straighter paths, fewer sampling steps) — link `diffusion-models.md`; conditioning (text, image, camera); world models: video prediction as learned simulators, action-conditioned generation, relevance to robotics (link CG-5.4) and agents; evaluation of generative video (FVD, human eval, physics consistency). Interview Angle: "Design the data pipeline for a video generation model."

### CG-5.4 — `genai/multimodal/vla-robotics-foundation-models.md`
Vision-Language-Action models: architecture (VLM backbone + action head/decoder), action tokenization vs diffusion policies; data: teleoperation, cross-embodiment datasets, sim-to-real; the "physical AI" stack (Nvidia/Tesla/Figure framing); how robotics interviews differ (control latency, safety, closed-loop eval); honest scope note for non-robotics candidates. Links: `vision-language-models.md`, `video-generation-world-models.md`.

### CG-5.5 — `genai/agentic-systems/computer-use-agents.md`
GUI/browser agents: perception (screenshots vs DOM/accessibility tree), action spaces (click/type/scroll coordinates vs semantic actions), grounding problem; agent loop with verification; benchmarks (OSWorld/WebArena-class); safety: irreversible actions, prompt injection via webpages (link `prompt-engineering/prompt-security.md`), sandboxing; latency/cost realities. Links: `tool-use.md`, `agent-architectures.md`.

### CG-5.6 — `genai/agentic-systems/coding-agents.md`
Coding agents as the most deployed agent category: harness design (edit tools, shell, search), repo context strategies (retrieval vs full-file vs compression — link `memory-and-state.md`), verification loops (tests, linters, type checkers as reward signal), SWE-bench and its limitations, sandboxing/execution safety, human-in-the-loop patterns (review gates); why coding is agent-friendly (verifiable, reversible via git). Links: `ml-system-design/genai-case-studies/code-generation-system.md`, `genai/reasoning/reasoning-rl.md` (verifiable rewards).

### CG-5.7 — `genai/evaluation/agent-evaluation.md`
Why single-turn evals fail for agents; trajectory evaluation: success rate, pass^k (reliability across trials — distinct from pass@k), step-level vs outcome-level grading; benchmark families: τ-bench (tool-use with simulated users), SWE-bench (link CG-5.6), OSWorld/WebArena, GAIA; LLM-as-judge for trajectories and its failure modes (link `nlp/evaluation/llm-as-judge.md`); building an internal agent eval harness: environment seeding, determinism, cost; online: A/B for agents, human escalation rate. Links: `llm-evaluation-frameworks.md`, `benchmarks.md`, `ml-system-design/genai-production-systems/llm-evaluation-pipeline.md`.

**Dependencies:** CG-0. CG-5.3 should land after CG-4.1 only if the GAN comparison table wants a link — not blocking.

---

## Phase CG-6 — Interview Prep & Career (13 pages)

### CG-6.1 — Company guides (5 pages)
Use `company-guide-template.md`; match depth/structure of `company-guides/openai.md`.

- **`nvidia.md`** — interview loop for DL/inference roles; emphasis: GPU architecture literacy, CUDA-adjacent questions, inference optimization (link `inference-optimization/`), physical AI/Omniverse teams (link `vla-robotics-foundation-models.md`).
- **`tiktok-bytedance.md`** — one of the highest-volume ML hirers; recsys-heavy loops (link `recommendation-systems/`, `feed-ranking.md`), Monolith-style online learning talking points, coding bar, org notes (TikTok vs ByteDance research).
- **`xai.md`** — research/infra-heavy loops, large-cluster training questions (link `pretraining/training-infrastructure.md`), reasoning/RL emphasis (link `genai/reasoning/`), culture notes (intensity, small teams).
- **`databricks.md`** — ML platform + GenAI roles; MLflow/feature-platform system design (link `infrastructure/ml-platform-design.md`), lakehouse data-engineering angles (link `data-engineering/`).
- **`ai-startups.md`** — archetype guide (Perplexity/Cursor/Scale-class): full-stack AI engineer loops, take-home prevalence (link `career/take-home-assignments.md`), evals-first product mindset (link `genai/evaluation/`), equity/stage trade-offs (link `career/offer-negotiation.md`, `behavioral/company-specific/startups.md`).

### CG-6.2 — `study-plans/role-based-tracks.md`
Four tracks, each with: role definition, interview loop shape, section-by-section priority map over the existing site (must-do / should-do / skip), and pointers into the 4/8/12-week plans.
- **ML Engineer (product ML)** — heavy: system design, ml-fundamentals, DSA; light: pretraining.
- **Applied Scientist / DS-ML** — heavy: math, causal inference (CG-3), experimentation, product sense.
- **Research Engineer (frontier lab)** — heavy: llm-internals, reasoning/post-training (CG-1), RL (CG-2), from-scratch coding, distributed training.
- **AI Engineer (GenAI product)** — heavy: agents, RAG, evals, production patterns; light: classic ML depth.

### CG-6.3 — `ml-system-design/ml-product-sense.md`
The ML product-sense/case round as its own format: how it differs from system design (metrics & decisions, not architecture); framework: user problem → hypothesis → metric tree (north star, driver, guardrail) → MVP model vs heuristic → launch decision; worked example ("should we add an AI summary to search results?"); counter-metric thinking, cannibalization; link `framework/metrics-design.md`, `framework/requirements-and-scope.md`, CG-3.3.

### CG-6.4 — Career section (4 pages)
- **`career/index.md`** — landing page mapping the endgame: resume → take-home → offer.
- **`career/resume-and-portfolio.md`** — ML resume anatomy (impact bullets with metrics, model-scale honesty), portfolio signal ranking (deployed project > OSS contribution > Kaggle > course certs), GitHub/blog hygiene, ATS realities, tailoring per role track (link CG-6.2).
- **`career/take-home-assignments.md`** — what graders actually score (problem framing, eval rigor, code quality > model fanciness); time-boxing strategy; the README as the deliverable; red flags (data leakage, no error analysis); worked skeleton structure; whether/when to decline take-homes.
- **`career/offer-negotiation.md`** — ML comp structure (base/bonus/RSU, refreshers, sign-on), levels across FAANG/frontier labs (point at levels-data resources rather than hardcoding numbers), competing-offer dynamics, negotiating with startups (equity/409A/dilution basics), scripts for common conversations, common mistakes (negotiating before offer, bluffing).

### CG-6.5 — `math-foundations/probability-statistics/probability-puzzles.md`
Drill page (use `question-template.md` per item): 15–20 classic interview puzzles with full solutions in collapsible `???` admonitions — birthday problem, Monty Hall, expected coin flips until HH vs HT, stick-breaking triangle, two-child problem, biased-coin fair-toss (von Neumann), reservoir sampling as a probability argument, German tank, Bayes medical-test, simulation-vs-closed-form guidance. Each tagged easy/medium/hard with company attribution style used elsewhere on the site.

### CG-6.6 — `resources/rapid-fire-questions.md`
"Night-before" review: ~100 one-liner Q→A pairs grouped by section (ML fundamentals 25, DL 20, GenAI/LLM 30, system design 15, stats 10), each answer ≤3 sentences with a "go deeper" link to the full page. This page is generated from existing content — every item must link to an existing page; no new claims.

### CG-6.7 — `coding/dsa-patterns/tries/index.md` (structural fix)
Mirror the structure of `coding/dsa-patterns/stack/index.md`: pattern overview, when-to-recognize signals, complexity summary, list of child pages (`trie-patterns.md`), typical companies. Small task — bundle with any CG-6 agent.

**Dependencies:** CG-0. CG-6.2 and CG-6.6 must land **after** CG-1..CG-5 pages exist if they link to them — or link only to placeholder-created paths (safe, since CG-0 creates all files).

---

## Phase CG-7 — From-Scratch Coding (7 pages)

> **Goal:** All pages follow the established from-scratch format (problem statement → interface → reference implementation with tests → complexity → variations → interview tips). Pure numpy/PyTorch, no exotic deps.

### CG-7.1 — `coding/implement-from-scratch/pca.md`
Via covariance eigendecomposition AND via SVD (explain why SVD is preferred numerically — link `math-foundations/linear-algebra/svd.md`); centering pitfall; explained-variance ratio; verify against sklearn. Variation: whitening.

### CG-7.2 — `coding/implement-from-scratch/knn.md`
Brute-force KNN classifier/regressor with vectorized distance computation (no loops — the interview point); k selection, distance-metric choice, standardization pitfall; complexity and the "why KNN doesn't scale → ANN indexes" bridge (link `genai-from-scratch/vector-search.md`).

### CG-7.3 — `coding/genai-from-scratch/dpo-grpo-loss.md`
Implement DPO loss from logprobs (policy + reference, chosen/rejected) with the β temperature; implement GRPO advantage (group-normalized rewards) and the clipped policy-gradient step; unit tests with hand-computed values; common bugs (forgetting reference model, mean vs sum over tokens, length bias). Links: `nlp/fine-tuning/rlhf-dpo.md`, `genai/reasoning/reasoning-rl.md`.

### CG-7.4 — `coding/genai-from-scratch/contrastive-embeddings.md`
InfoNCE with in-batch negatives (the temperature-scaled cross-entropy trick over the similarity matrix); train a small text/toy encoder pair; show effect of temperature and batch size; hard-negative mining variation. Links: CG-4.4, `genai/rag/embedding-models.md`.

### CG-7.5 — `coding/genai-from-scratch/speculative-decoding.md`
Draft/target loop with the modified rejection-sampling acceptance rule (implement the actual distribution-preserving rule, not just greedy matching); measure acceptance rate and speedup on toy models; test that output distribution matches target-only sampling. Links: CG-5.1.

### CG-7.6 — `coding/genai-from-scratch/diffusion-sampler.md`
DDPM training (noise prediction, cosine schedule) and DDPM + DDIM sampling on 2-D toy data (Swiss roll); show the fewer-steps trade-off; one-paragraph pointer to flow matching (link CG-5.3). Keep it dependency-light: numpy/PyTorch + described plots.

### CG-7.7 — `coding/genai-from-scratch/moe-router.md`
Top-k gating with softmax router; load-balancing auxiliary loss; token-drop/capacity-factor handling; tests for expert utilization; discuss why routing is trained jointly. Links: `genai/llm-internals/mixture-of-experts.md`.

**Dependencies:** CG-0.

---

## Phase CG-8 — Integration, Cross-Linking & QA

> **Goal:** Make the new content discoverable and keep the site coherent. Run only after CG-1..CG-7 are merged.

### CG-8.1 — Index & landing-page updates
Update these existing pages to mention/link the new sections: `docs/index.md`, `docs/genai/index.md`, `docs/deep-learning/index.md`, `docs/ml-fundamentals/index.md`, `docs/ml-system-design/index.md`, `docs/coding/index.md`, `docs/study-plans/index.md`, `docs/company-guides/index.md`, `docs/resources/index.md`. Each gets the new child pages added to its section table/cards in the existing style.

### CG-8.2 — Study-plan integration
Update `4-week-plan.md`, `8-week-plan.md`, `12-week-plan.md`: insert the Tier-1 topics (reasoning, RL basics, causal inference, distillation, interpretability) into appropriate weeks; 4-week plan gets only `rapid-fire-questions.md` + reasoning overview; 12-week gets full coverage.

### CG-8.3 — Bidirectional cross-links into existing pages
Add "see also" links FROM existing pages TO new ones (the new pages already link back):
- `nlp/fine-tuning/rlhf-dpo.md` → reasoning-rl, preference-optimization-advanced
- `genai/llm-internals/mixture-of-experts.md` → moe-router
- `genai/llm-internals/kv-cache.md` + `continuous-batching.md` → speculative-decoding, disaggregated-serving
- `genai/multimodal/diffusion-models.md` → video-generation-world-models, diffusion-sampler
- `genai/rag/embedding-models.md` → contrastive-embeddings, self-supervised-learning
- `model-serving/ab-testing.md` → advanced-experimentation, bandits pages
- `recommendation-systems/cold-start-strategies.md` → multi-armed-bandits
- `deep-learning/architectures/transformers.md` + `attention-variants.md` → state-space-models
- `autoencoders-vaes.md` → gans
- `company-guides/anthropic.md` → mechanistic-interpretability
- `behavioral/company-specific/startups.md` → ai-startups guide, career section

### CG-8.4 — Cheat-sheet & tags refresh
Update `resources/cheat-sheets.md` and `coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md` if they enumerate sections; verify the tags index (`tags.md`) picks up all new pages' tags.

### CG-8.5 — Final QA sweep
- `mkdocs build --strict` — zero warnings
- `python scripts/lint_content.py` — zero findings (languaged code fences, etc.)
- Link check: no broken internal links (grep for the new slugs; every `[[...]]`-style or relative link resolves)
- Every new page has: frontmatter tags, TL;DR, at least one Mermaid diagram or table, Interview Angle section, quiz (drill/career pages exempt from quiz where it doesn't fit)
- Spot-check 5 random new pages render correctly with `mkdocs serve` (math, mermaid, quiz widget, dark mode)

**Dependencies:** CG-1 through CG-7 complete.

---

## Suggested Agent Assignment

| Agent | Phases | Est. pages |
|---|---|---|
| Agent A | CG-0 (must land first, alone) | 52 placeholders + nav |
| Agent B | CG-1 | 8 |
| Agent C | CG-2 + CG-3 | 8 |
| Agent D | CG-4 | 9 |
| Agent E | CG-5 | 7 |
| Agent F | CG-6 | 13 |
| Agent G | CG-7 | 7 |
| Agent H | CG-8 (must land last, alone) | edits only |

Each content agent must re-read the **Conventions** section and one exemplar page from the section it's writing into before starting.
