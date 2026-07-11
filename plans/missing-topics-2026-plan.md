# Missing Topics 2026 — Gap-Closure Implementation Plan

> **Purpose:** A July 2026 audit of `topics_and_subtopics.txt` against current interview loops,
> 2026 research trends, and frontier-lab curricula found the site deep everywhere but missing a
> small set of genuinely new or newly-tested topics: context engineering, diffusion language
> models, agentic RL, deep-research agents, SLM/on-device economics, watermarking & unlearning,
> uncertainty quantification, generative recommenders, and a handful of classic-DL stragglers
> (meta-learning, multi-task learning, modern vision backbones, 3D/spatial AI). It also found the
> benchmark pages dated (MMLU/GSM8K-era). This plan closes all of it.
>
> **Estimated new pages:** ~24 new pages + 2 existing-page refreshes + nav/cross-link/study-plan updates
> **Task ID prefix:** `MT` (Missing Topics)
> **Dependencies:** All prior content plans are complete. The writing-style unification
> (`plans/writing-style-plan.md`) is **fully rolled out across the corpus** (see
> `plans/writing-style-progress.md`), which changes the contract for this plan: every new page
> must be *born* in the target style — there is no later rewrite wave to catch sloppy prose.

---

## Conventions (read before starting any task)

- **Templates:** Use `_templates/` (`concept-template.md`, `question-template.md`,
  `system-design-template.md`). Follow `docs/contributing.md`.
- **Page anatomy (concept pages):** TL;DR → Intuition → Deep dive sections with Mermaid diagrams →
  Code Implementation (runnable Python) → Interview Angle (5–8 real question phrasings) → Common
  Mistakes → Connections (cross-links) → Knowledge Check (5-question quiz using the existing quiz
  widget format).
- **Math:** MathJax via `pymdownx.arithmatex` (`$$...$$` / `$...$`).
- **Code blocks:** Every fence declares a language (`scripts/lint_content.py` enforces this).
- **Nav:** `mkdocs.yml` has exactly 7 top-level tabs. Do NOT add new tabs; all new sections nest
  inside existing tabs.
- **Tags:** Every new page gets `tags:` frontmatter following the existing taxonomy.

### Writing-style compliance (mandatory — this is the "writing guide" contract)

The site-wide style is the Chip Huyen voice defined in **`_templates/STYLE.md`** with the
reviewer checklist in **`_templates/STYLE-RUBRIC.md`**. For this plan:

1. **Embed `_templates/STYLE.md` in every page-writing prompt.** Read it plus one already-styled
   exemplar page from the target section before writing anything.
2. **New math follows the sampling-article scaffold** (STYLE.md rules 10–15): plain-English
   intuition sentence *before* every display equation, one operational plain-terms sentence
   *after* it, every symbol introduced in prose before it appears, a worked numeric example
   (plain text / code spans, never new display-math walls) after each load-bearing equation,
   ~70/30 prose-to-math balance.
3. **Self-review against `_templates/STYLE-RUBRIC.md`** before committing; the batch's PR/commit
   description includes the rubric table per file (same format as
   `plans/writing-style-batch-protocol.md`).
4. **Gates for every task:** `mkdocs build --strict` (zero warnings),
   `python scripts/lint_content.py` clean, `python scripts/lint_content.py --style` clean for the
   changed files.
5. **Tasks that edit existing pages** (MT-0 nav, MT-8 refreshes, MT-9 cross-links) additionally
   run `python scripts/check_frozen_content.py --base main <files>` — existing equations, code
   blocks, mermaid blocks, and link targets must survive byte-identical unless the task explicitly
   says otherwise.
6. **Word-count discipline:** new concept pages land in the same size band as their section's
   existing pages (spot-check 2 neighbors); no 6,000-word monsters, no 400-word stubs.
7. **Progress tracking:** every completed sub-phase updates `plans/missing-topics-progress.md`
   (created in MT-0.3) — one row per task with status and a style-rubric pass/fail column.

---

## Gap Analysis: What's Missing and Why It Matters

| # | Gap | Current coverage | Why it matters (2026 interviews) |
|---|---|---|---|
| 1 | Context engineering | Only `genai/prompt-engineering/` | The discipline that replaced prompt-craft; loops now test context budgets, context rot, compaction, agent state |
| 2 | Diffusion language models | None (diffusion covered only for images/video) | LLaDA/Mercury/DiffusionGemma (open-sourced June 2026) — the biggest architecture story of 2026 |
| 3 | Agentic RL (multi-turn tool-use RL) | `reasoning-rl.md` stops at single-turn RLVR | Frontier-lab interviews moved from "RL on math" to "RL on trajectories": POMDP framing, rollout infra, trajectory rewards |
| 4 | MCTS & search for RL/test-time compute | RL section has fundamentals/PG/bandits only | AlphaZero vocabulary + verifier-guided tree search back test-time-compute questions |
| 5 | Deep research & browser agents | Computer-use agents covered; the research pattern isn't | Deep-research products are 2026's flagship agent deployments |
| 6 | Small language models & on-device LLMs | Edge deployment only under model compression | "7B vs 70B" cost questions are now a standard serving round; llama.cpp/MLX/ExecuTorch stacks |
| 7 | Watermarking & AI-content detection | None | SynthID-class watermarks + C2PA provenance; pairs with existing regulation page |
| 8 | Machine unlearning | None | GDPR/right-to-be-forgotten for models; pairs with copyright & governance page |
| 9 | Uncertainty quantification & conformal prediction | Calibration metric only | Standard applied-ML question, especially health/finance roles |
| 10 | Meta-learning & few-shot | None | MAML/prototypical networks still asked at research-leaning loops |
| 11 | Multi-task learning | None (MMoE unexplained despite ranking pages) | Shared-bottom/MMoE is load-bearing for every multi-objective ranking design |
| 12 | Modern vision backbones & segmentation | CNNs + generic transformers; no ViT/DINOv2/SAM, no segmentation anywhere | CV rounds assume ViT-era backbones; SAM is a household name |
| 13 | 3D & spatial AI | None | NeRF/Gaussian splatting for AR-VR/robotics/world-model roles |
| 14 | Latent / continuous reasoning | None | Coconut-style continuous CoT — research-frontier discussion question |
| 15 | Hybrid SSM-attention architectures | `state-space-models.md` covers pure SSMs | Jamba-class hybrids are what actually ships; natural extension section |
| 16 | Generative recommenders | RecSys section is retrieval-and-ranking era | Semantic IDs / HSTU-style generative retrieval — Meta's production shift; asked at Meta/Netflix/Pinterest |
| 17 | GPU kernel basics (from scratch) | Kernel *concepts* under hardware-aware optimization; no exercise | NVIDIA/inference-provider loops ask for a simple Triton kernel |
| 18 | 2026 benchmark refresh | `benchmarks.md` centers MMLU/GSM8K/HumanEval (saturated) | Frontier cards now report GPQA Diamond, HLE, ARC-AGI-2, AIME, SWE-bench Verified/Pro, BFCL, GAIA, Arena Elo |

Explicitly **not** gaps (already covered — do not duplicate): RLVR, PPO/Q-learning
(`rl-fundamentals.md`, `policy-gradient-methods.md`), federated learning & DP
(`privacy-preserving-ml.md`), MoE, speculative decoding, flow matching, world models, MCP/A2A,
mechanistic interpretability, disaggregated serving.

---

## Phase Dependency Graph

```
MT-0 (placeholders + nav + progress file)
 ├── MT-1 (context engineering)
 ├── MT-2 (beyond-autoregressive architectures)
 ├── MT-3 (agents & RL frontier)
 ├── MT-4 (efficiency: SLMs + kernels)
 ├── MT-5 (safety & governance)
 ├── MT-6 (classic DL/ML completeness)
 ├── MT-7 (system design additions)
 └── MT-8 (existing-page refreshes)          ← independent of MT-1..MT-7
       └── MT-9 (integration, cross-links, study plans, QA)  ← requires MT-1..MT-8
```

MT-1 through MT-8 are independent and parallelizable once MT-0 lands.

---

## Phase MT-0 — Placeholders, Navigation, Progress File

> **Goal:** Create every new file as a placeholder (frontmatter + H1 + one-sentence description),
> wire `mkdocs.yml`, and set up progress tracking, so parallel content agents never touch the nav.

### MT-0.1 — Create placeholder files

```
docs/genai/context-engineering/
├── index.md
├── context-budgeting.md
├── context-rot.md
├── compaction-and-memory.md
└── agent-harness-engineering.md

docs/genai/comparisons/
├── prompt-vs-context-engineering.md
└── autoregressive-vs-diffusion-lms.md

docs/genai/llm-internals/
├── diffusion-language-models.md
└── hybrid-architectures.md

docs/genai/reasoning/
├── agentic-rl.md
└── latent-reasoning.md

docs/genai/agentic-systems/
└── deep-research-agents.md

docs/genai/inference-optimization/
└── small-language-models.md

docs/genai/guardrails-safety/
├── watermarking-and-content-detection.md
└── machine-unlearning.md

docs/deep-learning/reinforcement-learning/
└── mcts-and-search.md

docs/deep-learning/training-practices/
├── meta-learning.md
└── multi-task-learning.md

docs/deep-learning/architectures/
└── modern-vision-backbones.md

docs/genai/multimodal/
└── 3d-and-spatial-ai.md

docs/ml-fundamentals/
└── uncertainty-quantification.md

docs/ml-system-design/recommendation-systems/
└── generative-recommenders.md

docs/ml-system-design/genai-case-studies/
└── deep-research-system.md

docs/coding/genai-from-scratch/
└── triton-softmax-kernel.md
```

### MT-0.2 — Update `mkdocs.yml` nav

Exact placements (verify against the live nav; keep alphabetical/topical order of each section):

- **GenAI tab** — new section `Context Engineering:` immediately **after** `Prompt Engineering:`,
  listing the five `genai/context-engineering/` pages (index first).
- `GenAI > LLM Internals:` — `diffusion-language-models.md` and `hybrid-architectures.md` after
  `byte-level-models.md`.
- `GenAI > Reasoning & Test-Time Compute:` — `agentic-rl.md` after `reasoning-rl.md`;
  `latent-reasoning.md` after `test-time-compute.md`.
- `GenAI > Agentic Systems:` — `deep-research-agents.md` after `computer-use-agents.md`.
- `GenAI > Inference Optimization:` — `small-language-models.md` after `cost-optimization.md`.
- `GenAI > Guardrails & Safety:` — `watermarking-and-content-detection.md` and
  `machine-unlearning.md` after `copyright-data-governance.md`.
- `GenAI > Multimodal AI:` — `3d-and-spatial-ai.md` after `video-generation-world-models.md`.
- `GenAI > Comparisons:` — the two new comparison pages at the end of the section.
- `Deep Learning > Reinforcement Learning:` — `mcts-and-search.md` after
  `policy-gradient-methods.md`.
- `Deep Learning > Training Practices:` — `meta-learning.md` and `multi-task-learning.md` after
  `transfer-learning-theory.md`.
- `Deep Learning > Architectures:` — `modern-vision-backbones.md` after `cnns.md`.
- `Foundations > ML Fundamentals:` — `uncertainty-quantification.md` after
  `probabilistic-foundations.md`.
- `ML System Design > Recommendation Systems:` — `generative-recommenders.md` after
  `sequential-recommendations.md`.
- `ML System Design > GenAI Case Studies:` — `deep-research-system.md` after
  `ai-agent-platform.md`.
- `Coding > GenAI from Scratch:` — `triton-softmax-kernel.md` after `paged-attention.md`.

### MT-0.3 — Create `plans/missing-topics-progress.md`

Table with one row per sub-phase MT-1.1 … MT-9.6: `| Task | Files | Status | Style rubric | Notes |`.
Every subsequent agent updates its row on completion.

**Acceptance criteria:** `mkdocs build --strict` passes; every new page appears in the sidebar;
still exactly 7 top-level tabs; `check_frozen_content.py --base main` clean for `mkdocs.yml`-adjacent
edits (nav-only change); progress file committed.
**Dependencies:** none. Must land alone before all other phases.

---

## Phase MT-1 — Context Engineering (6 pages) — HIGHEST PRIORITY

> **Goal:** A new GenAI section for the discipline that has largely replaced prompt engineering
> in 2026 interview loops. Tone note: this section is closest in subject to the STYLE.md source
> article — it should read as its natural sequel.

### MT-1.1 — `genai/context-engineering/index.md`
Landing page: definition (deliberate design of *everything* the model sees per call — system
prompt, tools, retrieved docs, history, memory); why agents fail on state management rather than
phrasing; how this section relates to `prompt-engineering/` (that section = the message; this
section = the budget and the state), `rag/`, and `agentic-systems/memory-and-state.md`; section map.

### MT-1.2 — `genai/context-engineering/context-budgeting.md`
- The budget mindset: "you have 32K tokens per turn — where do they go?"; marginal value per
  token of instructions vs examples vs retrieval vs history vs tool schemas
- Token accounting per component; measuring context utilization; cost/latency coupling
  (link `inference-optimization/cost-optimization.md`, `prefix-caching.md`)
- Prompt/context compression: LLMLingua-style token pruning, summarization vs truncation vs
  eviction policies; few-shot example selection under budget (link
  `prompt-engineering/few-shot-prompting.md`)
- Just-in-time retrieval vs preloading; tool-schema slimming
- Code: a context assembler with per-component budgets and overflow policies
- Interview Angle: "Your agent's context is 80% tool definitions — fix it", "Which gets cut first:
  history or retrieved chunks, and why?"

### MT-1.3 — `genai/context-engineering/context-rot.md`
- Long-context degradation: effective vs advertised context; lost-in-the-middle position bias;
  why needle-in-a-haystack overstates real capability (link `llm-internals/context-windows.md`)
- Failure taxonomy: context poisoning (bad info persists), distraction (irrelevant tools/history),
  confusion (contradictory instructions), clash (stale vs fresh state)
- Detection: per-turn evals, degradation curves vs context length; when to reset vs repair
- Mermaid: decision tree "context misbehaving → which rot type → which mitigation"
- Interview Angle: "Agent quality drops after turn 15 — debug it", "Why does adding more retrieved
  documents make answers worse?"

### MT-1.4 — `genai/context-engineering/compaction-and-memory.md`
- Compaction: when to summarize, what to preserve verbatim (IDs, file paths, decisions), recency
  vs importance weighting; structured note-taking / scratchpads as external memory
- Session summarization vs durable memory writes; retrieval from memory as a tool
  (link `agentic-systems/memory-and-state.md`, `memory-architectures.md`)
- Multi-turn RAG interaction: conversation-aware retrieval (link `rag/conversational-rag.md`)
- Code: a compaction routine with a "preserve list" + eval showing task success before/after
- Interview Angle: "Design compaction for a 200-turn coding agent", "What must never be summarized?"

### MT-1.5 — `genai/context-engineering/agent-harness-engineering.md`
- The harness as product: system-prompt architecture (layered instructions), tool definition
  quality (naming, descriptions, error messages as context), response formats
- Skills/procedural knowledge loaded on demand; progressive disclosure of instructions
- Sub-agent context isolation: why orchestrators spawn clean-context workers; what crosses the
  boundary (link `agentic-systems/multi-agent-orchestration.md`)
- Context observability: tracing what the model actually saw (link
  `production-patterns/llm-observability.md`)
- Interview Angle: "Design the harness for a support agent with 200 tools", "Sub-agent vs one big
  context — when and why?"

### MT-1.6 — `genai/comparisons/prompt-vs-context-engineering.md`
Comparison page in the established comparisons format: scope (one message vs whole input stream),
failure modes addressed (phrasing vs state), skills tested in interviews, when prompt-level fixes
still win; verdict paragraph. Links both sections.

**Dependencies:** MT-0.

---

## Phase MT-2 — Beyond-Autoregressive Architectures (4 pages)

### MT-2.1 — `genai/llm-internals/diffusion-language-models.md`
- Core idea: generate by iterative denoising/unmasking of a whole block vs next-token prediction;
  discrete (masked) vs continuous-embedding diffusion
- The lineage at interview depth: D3PM → SEDD → LLaDA → Mercury (commercial latency play) →
  DiffusionGemma (open-weights, June 2026)
- Why it's interesting: parallel token generation (up to ~4× decode speedup), bidirectional
  conditioning, natural infilling; why it's hard: KV-cache incompatibility, fixed-length blocks,
  quality-per-FLOP still behind AR at frontier scale — be honest about status
- Serving implications: denoising steps vs decode steps; where speculative decoding analogies
  break (link `inference-optimization/speculative-decoding.md`, `llm-internals/kv-cache.md`)
- Math: the masked-diffusion training objective with the STYLE.md scaffold (intuition → equation
  → plain-terms → numeric mini-example)
- Interview Angle: "Why can't diffusion LMs use a KV cache?", "When would you pick a dLLM over an
  AR model for production?"

### MT-2.2 — `genai/llm-internals/hybrid-architectures.md`
- Why hybrids: attention quality vs SSM/linear-attention memory economics; the KV-cache cost of
  pure attention at long context (extends `deep-learning/architectures/state-space-models.md` —
  link, don't duplicate SSM internals)
- Interleaving patterns: attention-every-N-layers (Jamba-style), sliding-window + periodic full
  attention, attention+SSM+MoE stacks
- What the attention layers "keep": recall/copying; what SSM layers give up; benchmark evidence
- Inference profile comparison table: KV memory, prefill vs decode cost, long-context throughput
- Interview Angle: "Design a 1M-context model under a fixed memory budget — what architecture?"

### MT-2.3 — `genai/reasoning/latent-reasoning.md`
- Reasoning in hidden states instead of tokens: Coconut-style continuous chain-of-thought,
  feeding hidden states back as input; recurrent-depth models (thinking by looping layers)
- Trade-offs vs token CoT: no interpretable trace (safety/monitoring cost — link
  `alignment/scalable-oversight.md`), compute per "thought", breadth-first latent exploration
- Relationship to test-time compute scaling (link `test-time-compute.md`) and to token-level
  budget forcing
- Honest status: research frontier, asked as a discussion question at frontier labs
- Interview Angle: "What do we lose if models stop thinking in tokens?"

### MT-2.4 — `genai/comparisons/autoregressive-vs-diffusion-lms.md`
Comparison page: generation order, latency profile, cache compatibility, infilling, current
quality gap, ecosystem maturity; a "which one in 2026" verdict. Links MT-2.1 and
`multimodal/diffusion-models.md` (image diffusion is a different regime — say why).

**Dependencies:** MT-0.

---

## Phase MT-3 — Agents & RL Frontier (3 pages)

### MT-3.1 — `genai/reasoning/agentic-rl.md`
- From single-turn RLVR to trajectories: the agent as a POMDP policy (states = context, actions =
  tool calls, observations = tool results); why this extends `reasoning-rl.md` (link; don't
  re-derive GRPO — link `coding/genai-from-scratch/dpo-grpo-loss.md`)
- Reward design over trajectories: outcome vs process rewards, step-level credit assignment,
  simulated users (τ-bench-style), reward hacking with mock environments
- Rollout infrastructure: environments as the bottleneck, async/parallel rollouts, off-policy
  relaxations for long high-variance trajectories, rollout-as-a-service framing
- Training realities: turn-level vs token-level advantages, context growth across turns,
  partial-trajectory replay
- Links: `agentic-systems/coding-agents.md` (verifiable envs), `evaluation/agent-evaluation.md`
- Code: sketch of trajectory collection + group-relative advantage over full-episode rewards
- Interview Angle: "Design the RL environment for a customer-support agent", "Why is agentic RL
  data collection 100× more expensive than RLVR on math?"

### MT-3.2 — `deep-learning/reinforcement-learning/mcts-and-search.md`
- Planning vs learning: when a model of the environment enables search
- MCTS at interview depth: selection (UCT), expansion, simulation, backup — worked mini-example
- AlphaGo → AlphaZero → MuZero in three paragraphs (learned models, no human data, learned dynamics)
- The 2026 relevance: verifier-guided tree search over reasoning steps as "MCTS over thoughts"
  (link `genai/reasoning/test-time-compute.md`, `process-reward-models.md`)
- Code: MCTS on tic-tac-toe (numpy, no deps)
- Interview Angle: "Explain UCT's explore-exploit term", "How does AlphaZero improve without
  human games?", "Map MCTS onto LLM reasoning search"

### MT-3.3 — `genai/agentic-systems/deep-research-agents.md`
- The deep-research pattern: iterative search → read → take notes → refine queries → synthesize
  with citations; contrast with single-shot RAG (link `rag/agentic-rag.md`)
- Browser agents vs API/search-tool agents; DOM/accessibility-tree vs screenshot perception —
  contrast with `computer-use-agents.md` (link; don't duplicate GUI grounding)
- Architecture: planner/searcher/synthesizer decomposition, context management across hundreds of
  sources (link `context-engineering/compaction-and-memory.md` — MT-1.4), citation grounding &
  verification
- Failure modes: source quality, sycophantic synthesis, prompt injection from web pages (link
  `prompt-engineering/prompt-security.md`)
- Evaluation: rubric-based report grading, citation precision/recall, GAIA/BrowseComp-class
  benchmarks (link `evaluation/agent-evaluation.md`)
- Interview Angle: "Design a deep-research agent — where does most of the quality come from?"

**Dependencies:** MT-0. MT-3.3 links MT-1.4 (placeholder path exists from MT-0, safe).

---

## Phase MT-4 — Efficiency: SLMs & Kernels (2 pages)

### MT-4.1 — `genai/inference-optimization/small-language-models.md`
- The SLM case: 10–30× serving-cost gap vs 70B-class; capability-per-parameter trends
  (Phi/Gemma/Qwen-class); where small models are *actually* sufficient (classification, routing,
  extraction, drafting) vs not (open-ended reasoning)
- On-device stacks: llama.cpp/GGUF, MLX, ExecuTorch; NPU offload; memory math for phone-class
  hardware (worked numeric example: 3B at 4-bit ≈ how many GB + KV)
- Distillation + quantization as the SLM production recipe (link
  `deep-learning/training-practices/knowledge-distillation.md`,
  `inference-optimization/quantization.md`, `deep-learning/model-compression/edge-deployment.md` —
  extend, don't duplicate)
- Hybrid cloud-edge routing: local-first with cloud fallback, privacy and offline arguments
  (link `production-patterns/model-routing.md`)
- Interview Angle: "Your feature costs $0.02/request on a frontier API — get it to $0.0002",
  "What breaks first when you swap 70B → 7B?"

### MT-4.2 — `coding/genai-from-scratch/triton-softmax-kernel.md`
From-scratch page in the established format (problem → interface → reference implementation with
tests → complexity → variations → interview tips):
- Why kernels: memory-bound vs compute-bound ops, kernel launch overhead, fusion (link
  `inference-optimization/hardware-aware-optimization.md`, `attention-engineering.md`)
- Implement row-wise softmax in Triton: program IDs, block sizes, masking, the online
  max-subtraction trick for numerical stability
- Verify against PyTorch; measure with `torch.cuda.Event` timing; note the page must state
  clearly it requires a CUDA GPU and provide the CPU-simulated fallback for reading along
- Variation: fused softmax×V step as the bridge to FlashAttention's tiling idea
- Interview tips: this is the standard NVIDIA/inference-provider warm-up

**Dependencies:** MT-0.

---

## Phase MT-5 — Safety & Governance (2 pages)

### MT-5.1 — `genai/guardrails-safety/watermarking-and-content-detection.md`
- Statistical text watermarking: green/red token lists, logit biasing, detection via hypothesis
  test (STYLE.md math scaffold on the z-score detection statistic); SynthID-class deployment
- Image/audio watermarks in one section; C2PA provenance metadata as the complementary approach
- Robustness: paraphrase attacks, translation, cropping; the detection-evasion arms race (frame
  defensively — what a platform integrity team needs to know)
- Post-hoc AI-text detectors and why they underperform (false-positive harm)
- Policy hooks: EU AI Act transparency duties (link `regulation-compliance.md`)
- Interview Angle: "Design AI-content labeling for a social platform", "Why can't we just detect
  AI text with a classifier?"

### MT-5.2 — `genai/guardrails-safety/machine-unlearning.md`
- Motivation: right-to-be-forgotten, copyright takedowns, poisoned-data removal (link
  `copyright-data-governance.md`, `security/data-model-poisoning.md`)
- Exact unlearning (retrain from checkpoints, SISA sharding) vs approximate (gradient ascent on
  forget set, influence-function edits); the verification problem — how do you *prove* forgetting
- Membership inference as the audit tool (link `ml-fundamentals/privacy-preserving-ml.md`)
- LLM-specific: memorization extraction, unlearning benchmarks (TOFU-class), why in-context
  "forgetting" isn't unlearning
- Interview Angle: "A user invokes GDPR erasure and their data is in your training set — options,
  costs, guarantees?"

**Dependencies:** MT-0.

---

## Phase MT-6 — Classic DL/ML Completeness (5 pages)

### MT-6.1 — `ml-fundamentals/uncertainty-quantification.md`
- Aleatoric vs epistemic uncertainty; why softmax confidence is not calibrated probability
  (link `evaluation-metrics/calibration.md` — extend, don't duplicate calibration metrics)
- Classical toolbox: ensembles, MC dropout, quantile regression — one paragraph each
- **Conformal prediction** as the centerpiece: split-conformal recipe with the STYLE.md math
  scaffold (score function → quantile → prediction set), coverage guarantee stated plainly,
  worked numeric example; conformal for regression intervals and for classification sets
- Where it's asked: health/finance/autonomy roles; abstention & selective prediction; routing
  low-confidence cases to humans (link `genai/agentic-systems/human-in-the-loop.md`)
- Code: split-conformal on a small sklearn model with coverage check
- Interview Angle: "Give me a 95% guarantee, not a score", "Ensemble disagrees — what kind of
  uncertainty is that?"

### MT-6.2 — `deep-learning/training-practices/meta-learning.md`
- Learning to learn: N-way K-shot episodic framing; metric-based (prototypical, matching nets),
  optimization-based (MAML — inner/outer loop with the math scaffold), black-box in brief
- The honest 2026 note: in-context learning ate most classic use cases — frame ICL as implicit
  meta-learning (link `nlp/language-models/gpt-family.md`); where classic meta-learning survives
  (robotics adaptation, cold-start personalization, drug discovery)
- Links: `transfer-learning.md`, `transfer-learning-theory.md` (position against both)
- Code: prototypical-network episode on toy data
- Interview Angle: "MAML in two minutes", "Is few-shot prompting meta-learning?"

### MT-6.3 — `deep-learning/training-practices/multi-task-learning.md`
- Why MTL: shared representations, data efficiency, one model serving many heads
- Architectures: hard/soft parameter sharing, shared-bottom → MMoE → PLE progression (this page
  is the missing theory behind `ml-system-design/recommendation-systems/multi-objective-ranking.md`
  — link prominently both ways in MT-9)
- Optimization pathologies: negative transfer, gradient conflict (PCGrad intuition), loss
  balancing (uncertainty weighting)
- Relationship to auxiliary tasks and to instruction tuning as massive MTL
- Code: MMoE forward pass with two task heads
- Interview Angle: "CTR and CVR in one ranking model — architecture and pitfalls?"

### MT-6.4 — `deep-learning/architectures/modern-vision-backbones.md`
- ViT at interview depth: patchify → tokens → standard transformer; inductive-bias trade vs CNNs
  (link `cnns.md`, `transformers.md`); data appetite, DeiT-style training fixes in brief
- Self-supervised vision: DINOv2-class features as the "just use the backbone" default (link
  `training-practices/self-supervised-learning.md`)
- Segmentation finally covered: semantic vs instance vs promptable; SAM/SAM-2 as
  foundation-model segmentation; where detection pages hand off (link
  `ml-system-design/computer-vision/object-detection-systems.md`)
- Hierarchical ViTs (Swin) in one paragraph; ViT as the encoder inside VLMs (link
  `genai/multimodal/vision-language-models.md`)
- Interview Angle: "ViT vs CNN on 50K images?", "How does SAM segment anything?"

### MT-6.5 — `genai/multimodal/3d-and-spatial-ai.md`
- Representations: meshes/voxels/point clouds → NeRF (density+color field, volume rendering
  intuition with the math scaffold) → 3D Gaussian splatting (why it won on speed)
- Text/image-to-3D generation: score distillation in brief; multi-view diffusion
- Spatial intelligence framing: world models tie-in (link `video-generation-world-models.md`),
  robotics perception (link `vla-robotics-foundation-models.md`), AR/VR roles
- Honest scope note: asked at Meta Reality Labs / autonomy / world-model teams, skippable for
  most LLM roles
- Interview Angle: "NeRF vs Gaussian splatting — why did real-time rendering flip the field?"

**Dependencies:** MT-0.

---

## Phase MT-7 — System Design Additions (2 pages)

### MT-7.1 — `ml-system-design/recommendation-systems/generative-recommenders.md`
Use `system-design-template.md`:
- The paradigm shift: retrieval-and-ranking cascade → sequence-to-sequence generation of item IDs;
  HSTU-class sequential transformers replacing DLRM-style models (Meta's production result:
  quality gains + a single scaling-law-driven model)
- Semantic IDs: RQ-VAE quantization of item embeddings into token codes; why raw item IDs don't
  transfer and semantic tokens do; cold-start benefits (link `cold-start-strategies.md`)
- Generative retrieval: decode top-k item codes with beam search (link
  `coding/genai-from-scratch/beam-search.md`); serving cost vs two-tower ANN lookup (link
  `two-tower-models.md` — comparison table)
- LLMs-as-recommenders (prompted, zero-shot) vs trained generative recommenders — keep honest
- Case framing: "migrate a two-tower + ranker stack to a generative recommender — staged plan,
  risks, metrics"
- Links: `sequential-recommendations.md`, `feed-ranking.md`
- Interview Angle: "Why do semantic IDs beat hashed item IDs?", "Where does the cascade still win?"

### MT-7.2 — `ml-system-design/genai-case-studies/deep-research-system.md`
Case study in the established genai-case-studies format (requirements → architecture → deep dives
→ eval → scaling → cost): design "Deep Research" as a product — query planning, search-tool fleet,
parallel sub-agent readers with isolated contexts, note store, synthesis with citation
verification, rubric-based eval pipeline, latency/cost envelope (minutes-long jobs, progress UX),
abuse/injection defenses. Companion to MT-3.3 (concept page = how it works; this page = design it
under constraints — link both ways). Links: `rag-enterprise-search.md`, `ai-agent-platform.md`,
`genai-production-systems/llm-evaluation-pipeline.md`.

**Dependencies:** MT-0. Reads MT-3.3's outline if available (not blocking).

---

## Phase MT-8 — Existing-Page Refreshes (2 edits)

> **Goal:** Bring the dated evaluation pages to 2026. These are **edits to styled pages**: match
> the existing voice seamlessly, and `check_frozen_content.py` must pass for everything you didn't
> deliberately change (equations/code/mermaid stay byte-identical; prose additions only, plus the
> specific factual updates below).

### MT-8.1 — Refresh `genai/evaluation/benchmarks.md`
- Reframe MMLU/GSM8K/HumanEval as the saturated legacy tier (>92% frontier scores, label-error
  ceilings) — keep their explanations, add the status honestly
- Add the 2026 frontier tier with one solid paragraph each: GPQA Diamond, Humanity's Last Exam,
  ARC-AGI-2, AIME-style competition math, SWE-bench Verified/Pro (point to
  `agent-evaluation.md` for the agentic angle), BFCL (tool calling), Arena Elo methodology +
  its gaming problem
- Add a "reading a model card in 2026" mini-guide table (benchmark → what it actually measures →
  saturation status)
- Cross-link `benchmark-contamination.md` and `dynamic-evaluation.md` where the saturation story
  motivates them

### MT-8.2 — Refresh `genai/evaluation/agent-evaluation.md`
Audit and update the benchmark inventory: ensure GAIA, BFCL v4, SWE-bench Pro, OSWorld/WebArena
current generations, and τ-bench extensions are present with one-paragraph treatments; add
pass^k reliability framing if absent; add a pointer to deep-research evaluation (MT-3.3).
Smaller task — bundle with MT-8.1.

**Acceptance criteria:** frozen-content check clean apart from intended prose; `--style` lint
clean; no removed content, only reframed/added.
**Dependencies:** MT-0 (for the MT-3.3 placeholder link). Independent of MT-1..MT-7.

---

## Phase MT-9 — Integration, Cross-Linking & QA

> **Goal:** Make the new content discoverable and keep the corpus coherent. Runs after MT-1..MT-8
> are merged.

### MT-9.1 — Index & landing-page updates
Add the new pages to their section index/landing pages in the existing card/table style:
`docs/genai/index.md`, `genai/llm-internals/index.md`, `genai/reasoning/index.md`,
`genai/inference-optimization/index.md`, `genai/multimodal/index.md`, `genai/comparisons/index.md`,
`deep-learning/index.md`, `deep-learning/reinforcement-learning/index.md`,
`ml-fundamentals/index.md`, `ml-system-design/index.md`,
`ml-system-design/recommendation-systems/index.md`,
`ml-system-design/genai-case-studies/index.md`, `coding/genai-from-scratch/index.md`,
`docs/index.md`.

### MT-9.2 — Bidirectional cross-links into existing pages
Add "see also" links FROM existing pages TO the new ones (new pages already link back). Run
`check_frozen_content.py` on every touched file:
- `genai/prompt-engineering/prompting-techniques.md` + `few-shot-prompting.md` → context-engineering section
- `genai/llm-internals/context-windows.md` + `inference-optimization/long-context-engineering.md` → `context-rot.md`, `hybrid-architectures.md`
- `genai/agentic-systems/memory-and-state.md` + `memory-architectures.md` → `compaction-and-memory.md`
- `genai/agentic-systems/multi-agent-orchestration.md` → `agent-harness-engineering.md`
- `genai/agentic-systems/computer-use-agents.md` → `deep-research-agents.md`
- `genai/reasoning/reasoning-rl.md` + `evaluation/agent-evaluation.md` → `agentic-rl.md`
- `genai/reasoning/test-time-compute.md` + `process-reward-models.md` → `mcts-and-search.md`, `latent-reasoning.md`
- `deep-learning/architectures/state-space-models.md` → `hybrid-architectures.md`
- `genai/multimodal/diffusion-models.md` → `diffusion-language-models.md`, `autoregressive-vs-diffusion-lms.md`
- `genai/multimodal/video-generation-world-models.md` + `vla-robotics-foundation-models.md` → `3d-and-spatial-ai.md`
- `inference-optimization/cost-optimization.md` + `quantization.md` + `model-compression/edge-deployment.md` + `production-patterns/model-routing.md` → `small-language-models.md`
- `inference-optimization/hardware-aware-optimization.md` + `attention-engineering.md` → `triton-softmax-kernel.md`
- `guardrails-safety/copyright-data-governance.md` + `regulation-compliance.md` → watermarking + unlearning pages
- `ml-fundamentals/evaluation-metrics/calibration.md` (or equivalent) + `privacy-preserving-ml.md` → `uncertainty-quantification.md`, `machine-unlearning.md`
- `deep-learning/training-practices/transfer-learning.md` → `meta-learning.md`, `multi-task-learning.md`
- `ml-system-design/recommendation-systems/multi-objective-ranking.md` → `multi-task-learning.md` (MMoE theory)
- `two-tower-models.md` + `sequential-recommendations.md` + `feed-ranking.md` → `generative-recommenders.md`
- `deep-learning/architectures/cnns.md` + `transformers.md` + `ml-system-design/computer-vision/object-detection-systems.md` → `modern-vision-backbones.md`
- `genai-case-studies/ai-agent-platform.md` + `rag-enterprise-search.md` → `deep-research-system.md`

### MT-9.3 — Study-plan & track integration
Update `study-plans/role-based-tracks.md` (AI Engineer track gets context engineering as
must-do; Research Engineer gets agentic RL, latent reasoning, dLLMs) and the 8/12-week plans
(context engineering + SLMs + benchmark refresh into GenAI weeks; 4-week plan gets only
`context-engineering/index.md` + refreshed `benchmarks.md`).

### MT-9.4 — Resources refresh
Add new pages' one-liners to `resources/rapid-fire-questions.md` (~10 new Q→A items, each linking
a new page); update `resources/cheat-sheets.md` and `resources/glossary.md` (new terms: context
rot, semantic IDs, conformal prediction, dLLM, SISA, Gaussian splatting, pass^k, HSTU); add any
new canonical papers to `resources/papers-to-read.md` (LLaDA, HSTU, conformal tutorial, MAML,
SAM, 3DGS). Add one AutoML/NAS and one HMM/EM one-liner to the cheat sheet — deliberately *not*
full pages (legacy topics; cheat-sheet mention is the right depth).

### MT-9.5 — Update `topics_and_subtopics.txt`
Regenerate/extend the inventory file at repo root so it reflects every page added by this plan
(it is the audit source of truth that produced this plan — keep it current).

### MT-9.6 — Final QA sweep
- `mkdocs build --strict` — zero warnings
- `python scripts/lint_content.py` and `python scripts/lint_content.py --style` — zero findings corpus-wide
- `python scripts/check_frozen_content.py --base <pre-MT tag>` on all *pre-existing* files touched
  by MT-8/MT-9 (tag the pre-plan commit `pre-missing-topics` in MT-0's PR)
- Every new page: frontmatter tags, TL;DR, ≥1 Mermaid diagram or table, Interview Angle, quiz,
  STYLE-RUBRIC self-review recorded in `plans/missing-topics-progress.md`
- Spot-render 5 random new pages (`mkdocs serve`): math, mermaid, quiz, dark mode
- Mark every row in `plans/missing-topics-progress.md` done

**Dependencies:** MT-1 through MT-8 complete.

---

## Suggested Agent Assignment

| Agent | Phases | Pages | Notes |
|---|---|---|---|
| Agent A | MT-0 | placeholders + nav + progress file | Must land first, alone; tags `pre-missing-topics` |
| Agent B | MT-1 | 6 | Highest priority; closest to STYLE.md source material |
| Agent C | MT-2 | 4 | Math-bearing (dLLM objective) — STYLE rules 10–15 apply |
| Agent D | MT-3 | 3 | Reads `reasoning-rl.md` + `computer-use-agents.md` first to avoid overlap |
| Agent E | MT-4 + MT-5 | 4 | Kernel page needs CUDA-availability framing |
| Agent F | MT-6 | 5 | Math-heavy (conformal, MAML, NeRF) — STYLE rules 10–15 apply |
| Agent G | MT-7 + MT-8 | 2 + 2 edits | MT-8 edits gated by `check_frozen_content.py` |
| Agent H | MT-9 | edits only | Must land last, alone |

Every content agent must re-read the **Conventions** section (especially the writing-style
compliance block), `_templates/STYLE.md`, and one existing styled page from the target section
before writing.
