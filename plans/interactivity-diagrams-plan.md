# Diagrams & Interactivity Plan — Flashcards, Tabs, Diagram Diversity, Walkthroughs

> **Goal:** Deploy unused infrastructure (flashcards, content tabs), diversify Mermaid diagram
> types beyond the current graph/flowchart monoculture, fill diagram deserts in underserved
> sections, and add step-through walkthroughs — all using features already enabled in the
> MkDocs Material stack.
>
> **Audit findings (July 2026):**
>
> | Metric | Current state | Gap |
> |---|---|---|
> | Flashcard deployments | **0** | Full JS/CSS built (`flashcard.js` 295 lines, `flashcard.css`), loaded on every page, zero `data-cards` in any .md |
> | Content tab instances | **2** (both in `contributing.md`) | `pymdownx.tabbed` enabled in mkdocs.yml, never used in content |
> | Mermaid diagram types | 523 `graph` + 203 `flowchart` = **97%** | Only 21 `sequenceDiagram`, 1 `stateDiagram`, 1 `gantt`, 1 `erDiagram`, 0 `timeline`, 0 `mindmap`, 0 `pie`, 0 `classDiagram`, 0 `quadrantChart` |
> | Diagram coverage | 749 total across 609 files | `coding/` 3 diagrams / 98 files; `behavioral/` 0/11; `company-guides/` 0/29; `interview-prep/` 0/4; `resources/` 0/9; `study-plans/` 1/14 |
> | Quizzes | **574** (near-universal) | No gap — well deployed |
> | ELI5 blocks | **1,866** | No gap — well deployed |
>
> **Scope:** ~600 files touched across 6 phases. No new MkDocs plugins or extensions needed.
> Phases 1–5 use existing infrastructure only. Phase 6 introduces new JS widgets (stretch).
>
> **Non-goals:** Raster/vector image creation; rewriting existing prose or equations; modifying
> quiz content; touching ELI5 blocks; changing mkdocs.yml theme/plugin config (except Phase 6
> JS/CSS registration).
>
> **Task ID prefix:** `DI` (Diagrams & Interactivity)
> **Branch naming:** `di/<type>-<section>-<batch-nn>` (see §Branch Naming below)

---

## How to Use This Document

The plan has **6 phases** (1–6) with numbered sub-phases. Each sub-phase is a self-contained
task for a coding agent, specified as:

- **Task** — what to do
- **Input** — files/context the agent needs
- **Output** — files the agent must produce or modify
- **Acceptance criteria** — how to verify completion
- **Dependencies** — sub-phases that must finish first

**Phases 1–5 are independent** — they can all run in parallel. Within each phase, sub-phases
are also independent unless noted. Phase 6 requires its own JS/CSS infrastructure sub-phase
before content deployment.

Progress tracking lives in `plans/interactivity-diagrams-progress.md`, one line per sub-phase,
updated in the same commit that completes the sub-phase.

---

## Branch Naming

```
di/<type>-<section>-<batch-nn>
```

Where `<type>` is one of: `flash` (flashcards), `tabs` (content tabs), `diagrams` (new/diverse
diagrams), `walkthrough` (step-through content), `widget` (Phase 6 custom JS).

Examples: `di/flash-ml-fundamentals-01`, `di/tabs-genai-01`, `di/diagrams-coding-01`,
`di/walkthrough-rag-01`, `di/widget-comparison-table`.

Each batch gets its own branch. One branch may contain multiple commits but only one batch.
Never mix files from different batches on the same branch.

---

## Batch Size

**8–14 files** per batch. If a section's remaining files are fewer than 8, they form the
final batch.

---

## Format Contracts

### Flashcard Contract

Place the flashcard deck **after** the Knowledge Check quiz section, as the last interactive
element before the page footer. If no quiz exists, place after the last content section.

```markdown
<div class="flashcard-deck" data-deck-id="page-slug" data-cards='[
  {"front": "What is gradient descent?", "back": "An iterative optimization algorithm that updates parameters in the direction of steepest loss decrease, controlled by a learning rate."},
  {"front": "Why square the errors in MSE?", "back": "Squaring prevents positive and negative errors from canceling, and penalizes large errors more heavily than small ones."}
]'></div>
```

**Content rules:**

1. **Deck ID:** use the page's filename slug (e.g., `linear-regression`, `kv-cache`). Must be
   unique across the site — prefix with section if ambiguous (e.g., `genai-state-space-models`
   vs `dl-state-space-models`).
2. **Card count:** 5–10 cards per page. Hard cap: 12. Fewer is fine for short pages.
3. **Front (question):** one clear question or prompt. No multi-part questions.
4. **Back (answer):** 1–3 sentences. Concise and self-contained — a reader shouldn't need to
   re-read the page to understand the answer.
5. **Source material:** derive cards from the page's TL;DR, Key Equations (plain-language
   versions), Interview Questions, and "Common Mistakes" sections. Do not duplicate quiz
   questions verbatim — flashcards test recall, quizzes test understanding.
6. **JSON validity:** escape all double quotes in card text with `\"`. Validate that the
   `data-cards` attribute parses as valid JSON before committing.
7. **No LaTeX in cards:** use plain text for math (e.g., "y-hat = w^T x + b" not `$\hat{y}$`).
   Flashcard.js renders plain text only.

### Content Tab Contract

```markdown
=== "Tab Label A"

    Content indented 4 spaces under the tab label.
    Can contain code blocks, diagrams, admonitions, etc.

=== "Tab Label B"

    Alternative content here.
```

**Content rules:**

1. **Minimum tabs:** 2. Maximum: 4 (more becomes hard to scan on mobile).
2. **Tab labels:** short (1–3 words). Parallel structure across tabs (e.g., "NumPy" / "PyTorch",
   not "NumPy Version" / "Using PyTorch").
3. **Content balance:** tabs should have roughly equal content volume. Don't put 50 lines in one
   tab and 5 in another.
4. **No essential content hidden:** every tab should be self-contained for its use case. Don't
   put a critical definition in Tab B that Tab A readers also need.
5. **Blank line** required before the first `===` and after the last tab's content.
6. **Indentation:** 4 spaces for all tab content, including nested code blocks (8 spaces total
   for code inside a tab).

### Mermaid Diagram Type Guide

Choose the diagram type that best matches the content:

| Content pattern | Diagram type | Mermaid syntax |
|---|---|---|
| Component architecture, data flow, pipelines | `flowchart TD` or `graph LR` | Already dominant — use for new additions where appropriate |
| Multi-actor request/response, protocol flows | `sequenceDiagram` | agent->>tool, client->>server interactions |
| Lifecycle states, mode transitions | `stateDiagram-v2` | model training → deployed → retired |
| Chronological events, study timelines | `timeline` | week-by-week plans, historical evolution |
| Topic taxonomy, concept maps | `mindmap` | section overviews, prerequisite relationships |
| Data models, schema relationships | `erDiagram` | database schemas, knowledge graphs |
| Class hierarchies, type relationships | `classDiagram` | memory types, agent architectures |
| Distribution breakdowns | `pie` | cost allocation, error type distribution |
| Tradeoff analysis (2-axis) | `quadrantChart` | latency vs accuracy, cost vs quality |

**Diagram rules:**

1. Place diagrams near the content they illustrate — not grouped at the top or bottom.
2. Keep node labels short (2–4 words). Use subgraphs for grouping.
3. Every diagram must render without errors under `mkdocs build --strict`.
4. `diagram-zoom.js` auto-applies zoom/pan — no extra markup needed.
5. Use consistent node shapes within a diagram: `[rectangles]` for processes,
   `([rounded])` for data, `{diamonds}` for decisions, `((circles))` for start/end.

---

## Per-Batch Quality Gates (mandatory, run locally before commit)

1. `mkdocs build --strict` — zero warnings.
2. For flashcard batches: validate every `data-cards` attribute parses as JSON:
   ```bash
   python -c "import json, re, sys; [json.loads(m) for m in re.findall(r\"data-cards='([^']+)'\", open(sys.argv[1]).read())]" <file>
   ```
3. For tab batches: verify tabs render correctly under `mkdocs serve` — check that content
   appears under each tab and doesn't leak outside.
4. For diagram batches: verify every new Mermaid block renders without the red error box under
   `mkdocs serve`.
5. `git diff --stat` — confirm only expected files changed. No changes to equations, quiz JSON,
   ELI5 blocks, or frontmatter (except `last_reviewed`, updated to current month per repo
   convention).

---

## Phase Dependency Graph

```
DI-1 Flashcards  ─────────────────────────────────────────┐
DI-2 Content Tabs ────────────────────────────────────────┤
DI-3 Diagram Type Diversity ──────────────────────────────┤  all independent
DI-4 Diagram Desert Fill ─────────────────────────────────┤
DI-5 Step-Through Walkthroughs ───────────────────────────┘
                                                          │
                                              (all merge to main)
                                                          │
DI-6.0 Widget Infrastructure ─────────────────────────────┐
  └── Checkpoint A                                        │
       ├── DI-6.1 Comparison Tables                       │  sequential dependency
       ├── DI-6.2 Equation Explorer                       │
       ├── DI-6.3 Topic Dependency Navigator              │
       └── DI-6.4 Code Playground (stretch)               │
             └── Checkpoint B ────────────────────────────┘
```

---

## Phase 1 — Deploy Flashcards (~450 files, 5 sub-phases)

Per-batch specification (identical shape for every batch below):

- **Task:** For every file in the batch, author a flashcard deck per the Flashcard Contract and
  insert it after the Knowledge Check section.
- **Input:** This plan (Flashcard Contract section), the batch's file list.
- **Output:** One branch `di/flash-<section>-<nn>` with the modified files + progress-file
  update in the same commit.
- **Acceptance criteria:** All quality gates pass; every `data-cards` attribute is valid JSON;
  5–10 cards per file; no cards duplicate quiz questions verbatim; no changes outside inserted
  flashcard blocks and `last_reviewed`.
- **Dependencies:** None. All batches are mutually independent and parallelizable.

### DI-1.1 — Math Foundations & ML Fundamentals Flashcards (~54 files)

**DI-1.1a — `di/flash-math-foundations-01`** (16 files)
- docs/math-foundations/linear-algebra/vectors-matrices.md
- docs/math-foundations/linear-algebra/eigendecomposition.md
- docs/math-foundations/linear-algebra/svd.md
- docs/math-foundations/linear-algebra/matrix-calculus.md
- docs/math-foundations/calculus/derivatives-gradients.md
- docs/math-foundations/calculus/multivariable-calculus.md
- docs/math-foundations/calculus/computational-graphs.md
- docs/math-foundations/probability-statistics/probability-fundamentals.md
- docs/math-foundations/probability-statistics/distributions.md
- docs/math-foundations/probability-statistics/estimation-theory.md
- docs/math-foundations/probability-statistics/hypothesis-testing.md
- docs/math-foundations/probability-statistics/bayesian-inference.md
- docs/math-foundations/probability-statistics/probability-puzzles.md
- docs/math-foundations/information-theory/entropy-kl-divergence.md
- docs/math-foundations/information-theory/information-theoretic-ml.md
- docs/math-foundations/index.md

**DI-1.1b — `di/flash-ml-fundamentals-01`** (14 files)
- docs/ml-fundamentals/supervised-learning/linear-regression.md
- docs/ml-fundamentals/supervised-learning/logistic-regression.md
- docs/ml-fundamentals/supervised-learning/decision-trees-random-forests.md
- docs/ml-fundamentals/supervised-learning/svms.md
- docs/ml-fundamentals/supervised-learning/gradient-boosting.md
- docs/ml-fundamentals/supervised-learning/gradient-boosting-internals.md
- docs/ml-fundamentals/supervised-learning/naive-bayes.md
- docs/ml-fundamentals/unsupervised-learning/clustering.md
- docs/ml-fundamentals/unsupervised-learning/dimensionality-reduction.md
- docs/ml-fundamentals/unsupervised-learning/anomaly-detection.md
- docs/ml-fundamentals/bias-variance-tradeoff.md
- docs/ml-fundamentals/regularization.md
- docs/ml-fundamentals/cross-validation.md
- docs/ml-fundamentals/hyperparameter-tuning.md

**DI-1.1c — `di/flash-ml-fundamentals-02`** (14 files)
- docs/ml-fundamentals/evaluation-metrics/classification-metrics.md
- docs/ml-fundamentals/evaluation-metrics/regression-metrics.md
- docs/ml-fundamentals/evaluation-metrics/ranking-metrics.md
- docs/ml-fundamentals/evaluation-metrics/calibration.md
- docs/ml-fundamentals/feature-engineering/feature-selection.md
- docs/ml-fundamentals/feature-engineering/feature-transformation.md
- docs/ml-fundamentals/feature-engineering/handling-missing-data.md
- docs/ml-fundamentals/feature-engineering/encoding-categorical.md
- docs/ml-fundamentals/probabilistic-foundations.md
- docs/ml-fundamentals/uncertainty-quantification.md
- docs/ml-fundamentals/time-series-forecasting.md
- docs/ml-fundamentals/model-explainability.md
- docs/ml-fundamentals/privacy-preserving-ml.md
- docs/ml-fundamentals/active-learning-weak-supervision.md

**DI-1.1d — `di/flash-ml-fundamentals-03`** (11 files)
- docs/ml-fundamentals/fairness-and-bias.md
- docs/ml-fundamentals/causal-inference/causal-inference-fundamentals.md
- docs/ml-fundamentals/causal-inference/uplift-modeling.md
- docs/ml-fundamentals/data-centric-ai/index.md
- docs/ml-fundamentals/data-centric-ai/data-quality-methodology.md
- docs/ml-fundamentals/data-centric-ai/data-flywheel-design.md
- docs/ml-fundamentals/data-centric-ai/error-taxonomy-debugging.md
- docs/ml-fundamentals/data-centric-ai/data-valuation-selection.md
- docs/ml-fundamentals/comparisons/boosting-vs-deep-learning.md
- docs/ml-fundamentals/comparisons/sql-vs-nosql-for-ml.md
- docs/ml-fundamentals/comparisons/batch-vs-online-learning.md

### DI-1.2 — Deep Learning & NLP Flashcards (~64 files)

**DI-1.2a — `di/flash-deep-learning-01`** (14 files)
- docs/deep-learning/neural-network-basics/perceptrons-mlps.md
- docs/deep-learning/neural-network-basics/activation-functions.md
- docs/deep-learning/neural-network-basics/backpropagation.md
- docs/deep-learning/neural-network-basics/loss-functions.md
- docs/deep-learning/neural-network-basics/weight-initialization.md
- docs/deep-learning/optimization/sgd-variants.md
- docs/deep-learning/optimization/adam-and-beyond.md
- docs/deep-learning/optimization/learning-rate-schedules.md
- docs/deep-learning/optimization/batch-normalization.md
- docs/deep-learning/architectures/cnns.md
- docs/deep-learning/architectures/modern-vision-backbones.md
- docs/deep-learning/architectures/rnns-lstms-grus.md
- docs/deep-learning/architectures/transformers.md
- docs/deep-learning/architectures/attention-mechanisms.md

**DI-1.2b — `di/flash-deep-learning-02`** (14 files)
- docs/deep-learning/architectures/graph-neural-networks.md
- docs/deep-learning/architectures/autoencoders-vaes.md
- docs/deep-learning/architectures/gans.md
- docs/deep-learning/architectures/state-space-models.md
- docs/deep-learning/architectures/normalizing-flows-neural-odes.md
- docs/deep-learning/architectures/neuro-symbolic-ai.md
- docs/deep-learning/training-practices/data-augmentation.md
- docs/deep-learning/training-practices/dropout-regularization.md
- docs/deep-learning/training-practices/transfer-learning.md
- docs/deep-learning/training-practices/mixed-precision.md
- docs/deep-learning/training-practices/distributed-training.md
- docs/deep-learning/training-practices/knowledge-distillation.md
- docs/deep-learning/training-practices/self-supervised-learning.md
- docs/deep-learning/training-practices/continual-learning.md

**DI-1.2c — `di/flash-deep-learning-03`** (14 files)
- docs/deep-learning/training-practices/transfer-learning-theory.md
- docs/deep-learning/training-practices/meta-learning.md
- docs/deep-learning/training-practices/multi-task-learning.md
- docs/deep-learning/model-compression/pruning.md
- docs/deep-learning/model-compression/quantization-pipeline.md
- docs/deep-learning/model-compression/compression-aware-training.md
- docs/deep-learning/model-compression/edge-deployment.md
- docs/deep-learning/ai-for-science/scientific-ml-foundations.md
- docs/deep-learning/ai-for-science/protein-structure-prediction.md
- docs/deep-learning/ai-for-science/molecular-generation-drug-discovery.md
- docs/deep-learning/ai-for-science/materials-discovery.md
- docs/deep-learning/reinforcement-learning/rl-fundamentals.md
- docs/deep-learning/reinforcement-learning/policy-gradient-methods.md
- docs/deep-learning/reinforcement-learning/mcts-and-search.md

**DI-1.2d — `di/flash-deep-learning-04`** (8 files)
- docs/deep-learning/reinforcement-learning/multi-armed-bandits.md
- docs/deep-learning/debugging-dl-models.md
- docs/deep-learning/comparisons/continual-vs-transfer-learning.md
- docs/nlp/text-preprocessing/tokenization.md
- docs/nlp/text-preprocessing/embeddings.md
- docs/nlp/text-preprocessing/subword-methods.md
- docs/nlp/classical-nlp/tfidf-bow.md
- docs/nlp/classical-nlp/named-entity-recognition.md

**DI-1.2e — `di/flash-nlp-01`** (10 files)
- docs/nlp/classical-nlp/text-classification.md
- docs/nlp/language-models/bert-family.md
- docs/nlp/language-models/gpt-family.md
- docs/nlp/language-models/t5-encoder-decoder.md
- docs/nlp/language-models/scaling-laws.md
- docs/nlp/fine-tuning/full-fine-tuning.md
- docs/nlp/fine-tuning/lora-peft.md
- docs/nlp/fine-tuning/instruction-tuning.md
- docs/nlp/fine-tuning/rlhf-dpo.md
- docs/nlp/evaluation/perplexity.md

### DI-1.3 — GenAI Flashcards (~160 files, 12 batches)

Given the volume of `genai/` (162 files), split into sub-directory batches:

**DI-1.3a — `di/flash-genai-internals-01`** (14 files)
- docs/genai/llm-internals/tokenization-deep-dive.md
- docs/genai/llm-internals/positional-encodings.md
- docs/genai/llm-internals/attention-variants.md
- docs/genai/llm-internals/kv-cache.md
- docs/genai/llm-internals/decoding-strategies.md
- docs/genai/llm-internals/context-windows.md
- docs/genai/llm-internals/mixture-of-experts.md
- docs/genai/llm-internals/mechanistic-interpretability.md
- docs/genai/llm-internals/test-time-training.md
- docs/genai/llm-internals/byte-level-models.md
- docs/genai/llm-internals/diffusion-language-models.md
- docs/genai/llm-internals/hybrid-architectures.md
- docs/genai/llm-internals/state-space-models.md
- docs/genai/llm-internals/efficient-transformers.md

**DI-1.3b — `di/flash-genai-inference-01`** (14 files)
- docs/genai/inference-optimization/quantization.md
- docs/genai/inference-optimization/model-parallelism.md
- docs/genai/inference-optimization/continuous-batching.md
- docs/genai/inference-optimization/speculative-decoding.md
- docs/genai/inference-optimization/disaggregated-serving.md
- docs/genai/inference-optimization/serving-frameworks.md
- docs/genai/inference-optimization/gpu-memory-management.md
- docs/genai/inference-optimization/cost-optimization.md
- docs/genai/inference-optimization/small-language-models.md
- docs/genai/inference-optimization/long-context-engineering.md
- docs/genai/inference-optimization/attention-engineering.md
- docs/genai/inference-optimization/kv-cache-optimization.md
- docs/genai/inference-optimization/prefix-caching.md
- docs/genai/inference-optimization/inference-hardware-landscape.md

**DI-1.3c — `di/flash-genai-inference-02`** (8 files)
- docs/genai/inference-optimization/hardware-aware-optimization.md
- docs/genai/inference-optimization/moe-inference-offloading.md
- docs/genai/pretraining/pretraining-objectives.md
- docs/genai/pretraining/data-curation.md
- docs/genai/pretraining/training-infrastructure.md
- docs/genai/pretraining/training-dynamics.md
- docs/genai/reasoning/test-time-compute.md
- docs/genai/reasoning/latent-reasoning.md

**DI-1.3d — `di/flash-genai-reasoning-01`** (12 files)
- docs/genai/reasoning/reasoning-rl.md
- docs/genai/reasoning/agentic-rl.md
- docs/genai/reasoning/reasoning-distillation.md
- docs/genai/reasoning/reward-modeling-deep-dive.md
- docs/genai/reasoning/process-reward-models.md
- docs/genai/post-training/post-training-pipeline.md
- docs/genai/post-training/preference-optimization-advanced.md
- docs/genai/post-training/model-merging.md
- docs/genai/multimodal/vision-language-models.md
- docs/genai/multimodal/diffusion-models.md
- docs/genai/multimodal/text-to-image.md
- docs/genai/multimodal/speech-audio.md

**DI-1.3e — `di/flash-genai-multimodal-01`** (12 files)
- docs/genai/multimodal/video-understanding.md
- docs/genai/multimodal/video-generation-world-models.md
- docs/genai/multimodal/3d-and-spatial-ai.md
- docs/genai/multimodal/vla-robotics-foundation-models.md
- docs/genai/multimodal/multimodal-rag.md
- docs/genai/multimodal/native-multimodal-models.md
- docs/genai/multimodal/any-to-any-generation.md
- docs/genai/multimodal/flow-matching.md
- docs/genai/rag/rag-fundamentals.md
- docs/genai/rag/chunking-strategies.md
- docs/genai/rag/embedding-models.md
- docs/genai/rag/vector-databases.md

**DI-1.3f — `di/flash-genai-rag-01`** (14 files)
- docs/genai/rag/retrieval-strategies.md
- docs/genai/rag/reranking.md
- docs/genai/rag/advanced-rag.md
- docs/genai/rag/agentic-rag.md
- docs/genai/rag/corrective-rag.md
- docs/genai/rag/conversational-rag.md
- docs/genai/rag/domain-specific-rag.md
- docs/genai/rag/cache-augmented-generation.md
- docs/genai/rag/streaming-real-time-rag.md
- docs/genai/rag/federated-privacy-rag.md
- docs/genai/rag/rag-evaluation.md
- docs/genai/structured-grounding/text-to-sql.md
- docs/genai/structured-grounding/knowledge-graph-grounding.md
- docs/genai/structured-grounding/api-as-retrieval.md

**DI-1.3g — `di/flash-genai-agents-01`** (14 files)
- docs/genai/structured-grounding/hybrid-retrieval-architectures.md
- docs/genai/prompt-engineering/prompting-techniques.md
- docs/genai/prompt-engineering/chain-of-thought.md
- docs/genai/prompt-engineering/few-shot-prompting.md
- docs/genai/prompt-engineering/prompt-security.md
- docs/genai/context-engineering/context-budgeting.md
- docs/genai/context-engineering/context-rot.md
- docs/genai/context-engineering/compaction-and-memory.md
- docs/genai/context-engineering/agent-harness-engineering.md
- docs/genai/agentic-systems/tool-use.md
- docs/genai/agentic-systems/agent-architectures.md
- docs/genai/agentic-systems/multi-agent-orchestration.md
- docs/genai/agentic-systems/mcp-a2a-protocols.md
- docs/genai/agentic-systems/mcp-deep-dive.md

**DI-1.3h — `di/flash-genai-agents-02`** (14 files)
- docs/genai/agentic-systems/a2a-deep-dive.md
- docs/genai/agentic-systems/mcp-a2a-integration.md
- docs/genai/agentic-systems/memory-and-state.md
- docs/genai/agentic-systems/memory-architectures.md
- docs/genai/agentic-systems/memory-frameworks.md
- docs/genai/agentic-systems/computer-use-agents.md
- docs/genai/agentic-systems/deep-research-agents.md
- docs/genai/agentic-systems/coding-agents.md
- docs/genai/agentic-systems/reflection-patterns.md
- docs/genai/agentic-systems/human-in-the-loop.md
- docs/genai/agentic-systems/deterministic-workflows.md
- docs/genai/agentic-systems/agent-safety-guardrails.md
- docs/genai/production-patterns/structured-output.md
- docs/genai/production-patterns/streaming-architecture.md

**DI-1.3i — `di/flash-genai-production-01`** (14 files)
- docs/genai/production-patterns/llm-observability.md
- docs/genai/production-patterns/model-routing.md
- docs/genai/production-patterns/caching-strategies.md
- docs/genai/production-patterns/agentic-rag-production.md
- docs/genai/ai-engineering/llm-app-lifecycle.md
- docs/genai/ai-engineering/evaluation-driven-development.md
- docs/genai/ai-engineering/llmops-platforms.md
- docs/genai/ai-engineering/prompt-management.md
- docs/genai/ai-engineering/production-monitoring-observability.md
- docs/genai/synthetic-data/synthetic-data-generation.md
- docs/genai/synthetic-data/llm-data-labeling.md
- docs/genai/synthetic-data/self-improvement.md
- docs/genai/comparisons/rag-vs-fine-tuning.md
- docs/genai/comparisons/open-vs-closed-models.md

**DI-1.3j — `di/flash-genai-safety-01`** (14 files)
- docs/genai/comparisons/agents-vs-pipelines.md
- docs/genai/comparisons/flow-matching-vs-diffusion.md
- docs/genai/comparisons/native-vs-modular-multimodal.md
- docs/genai/comparisons/prompt-vs-context-engineering.md
- docs/genai/comparisons/autoregressive-vs-diffusion-lms.md
- docs/genai/guardrails-safety/hallucination-detection.md
- docs/genai/guardrails-safety/content-filtering.md
- docs/genai/guardrails-safety/alignment-techniques.md
- docs/genai/guardrails-safety/red-teaming.md
- docs/genai/guardrails-safety/bias-fairness.md
- docs/genai/guardrails-safety/copyright-data-governance.md
- docs/genai/guardrails-safety/watermarking-and-content-detection.md
- docs/genai/guardrails-safety/machine-unlearning.md
- docs/genai/guardrails-safety/regulation-compliance.md

**DI-1.3k — `di/flash-genai-security-01`** (14 files)
- docs/genai/security/prompt-injection-deep-dive.md
- docs/genai/security/data-model-poisoning.md
- docs/genai/security/supply-chain-security.md
- docs/genai/security/output-handling-excessive-agency.md
- docs/genai/security/rag-vector-attacks.md
- docs/genai/security/llm-red-teaming.md
- docs/genai/security/security-architecture.md
- docs/genai/alignment/rlhf-failure-modes.md
- docs/genai/alignment/scalable-oversight.md
- docs/genai/alignment/alignment-open-problems.md
- docs/genai/evaluation/llm-evaluation-frameworks.md
- docs/genai/evaluation/human-evaluation.md
- docs/genai/evaluation/benchmarks.md
- docs/genai/evaluation/agent-evaluation.md

**DI-1.3l — `di/flash-genai-eval-01`** (2 files — final genai batch)
- docs/genai/evaluation/benchmark-contamination.md
- docs/genai/evaluation/dynamic-evaluation.md

### DI-1.4 — ML System Design Flashcards (~148 files, 12 batches)

Given the volume, organize by sub-directory. Same task/acceptance criteria as above.

**DI-1.4a — `di/flash-mlsd-framework-01`** (11 files)
- docs/ml-system-design/design-framework.md
- docs/ml-system-design/ml-product-sense.md
- docs/ml-system-design/framework/requirements-and-scope.md
- docs/ml-system-design/framework/metrics-design.md
- docs/ml-system-design/framework/data-strategy.md
- docs/ml-system-design/framework/feature-engineering-at-scale.md
- docs/ml-system-design/framework/model-selection-and-training.md
- docs/ml-system-design/framework/serving-and-inference.md
- docs/ml-system-design/framework/evaluation-and-experimentation.md
- docs/ml-system-design/framework/monitoring-and-iteration.md
- docs/ml-system-design/framework/advanced-experimentation.md

**DI-1.4b — `di/flash-mlsd-framework-02`** (9 files)
- docs/ml-system-design/framework/ml-experimentation-deep-dive.md
- docs/ml-system-design/case-studies/recommendation-system.md
- docs/ml-system-design/case-studies/search-ranking.md
- docs/ml-system-design/case-studies/fraud-detection.md
- docs/ml-system-design/case-studies/content-moderation.md
- docs/ml-system-design/case-studies/ad-click-prediction.md
- docs/ml-system-design/case-studies/document-intelligence.md
- docs/ml-system-design/case-studies/chatbot-system.md
- docs/ml-system-design/case-studies/real-time-personalization.md

**DI-1.4c — `di/flash-mlsd-recsys-01`** (10 files)
- docs/ml-system-design/recommendation-systems/collaborative-filtering-at-scale.md
- docs/ml-system-design/recommendation-systems/content-based.md
- docs/ml-system-design/recommendation-systems/two-tower-models.md
- docs/ml-system-design/recommendation-systems/multi-objective-ranking.md
- docs/ml-system-design/recommendation-systems/sequential-recommendations.md
- docs/ml-system-design/recommendation-systems/generative-recommenders.md
- docs/ml-system-design/recommendation-systems/cold-start-strategies.md
- docs/ml-system-design/recommendation-systems/feed-ranking.md
- docs/ml-system-design/recommendation-systems/bandits-and-exploration.md
- docs/ml-system-design/search-and-ranking/index.md

**DI-1.4d — `di/flash-mlsd-search-01`** (12 files)
- All remaining docs/ml-system-design/search-and-ranking/ files (5)
- All docs/ml-system-design/ads-and-monetization/ files (6)
- docs/ml-system-design/trust-and-safety/index.md

**DI-1.4e — `di/flash-mlsd-trust-01`** (14 files)
- Remaining docs/ml-system-design/trust-and-safety/ files (4)
- All docs/ml-system-design/nlp-systems/ files (6)
- All docs/ml-system-design/computer-vision/ files (4 non-index)

**DI-1.4f — `di/flash-mlsd-forecast-01`** (14 files)
- All docs/ml-system-design/forecasting-and-planning/ files (6)
- All docs/ml-system-design/marketplace-and-matching/ files (5)
- All docs/ml-system-design/health-and-science/ files (3 non-index)

**DI-1.4g — `di/flash-mlsd-genai-01`** (12 files)
- All docs/ml-system-design/genai-case-studies/ files (12 non-index)

**DI-1.4h — `di/flash-mlsd-genai-prod-01`** (9 files)
- All docs/ml-system-design/genai-production-systems/ files (9 non-index)

**DI-1.4i — `di/flash-mlsd-infra-01`** (13 files)
- All docs/ml-system-design/infrastructure/ files (13 non-index)

**DI-1.4j — `di/flash-mlsd-arch-01`** (8 files)
- All docs/ml-system-design/company-architectures/ files (8 non-index: netflix, uber, airbnb, spotify, doordash, linkedin, pinterest, stripe)

**DI-1.4k — `di/flash-mlsd-misc-01`** (14 files)
- All docs/ml-system-design/comparisons/ files (3 non-index)
- All docs/ml-system-design/mock-interviews/ files (6 non-index)
- All docs/ml-system-design/data-engineering/ files (3)
- All docs/ml-system-design/model-serving/ files (up to 4 — agent should ls to confirm)

**DI-1.4l — `di/flash-mlsd-mlops-01`** (4 files — final mlsd batch)
- All docs/ml-system-design/mlops/ files (4)

### DI-1.5 — Remaining Sections Flashcards (~100 files)

**DI-1.5a — `di/flash-coding-01`** (14 files)
- docs/coding/python-for-ml/numpy-essentials.md
- docs/coding/python-for-ml/pandas-essentials.md
- docs/coding/python-for-ml/pytorch-essentials.md
- docs/coding/python-for-ml/scikit-learn-patterns.md
- docs/coding/implement-from-scratch/linear-regression.md
- docs/coding/implement-from-scratch/logistic-regression.md
- docs/coding/implement-from-scratch/decision-tree.md
- docs/coding/implement-from-scratch/kmeans.md
- docs/coding/implement-from-scratch/neural-network.md
- docs/coding/implement-from-scratch/attention-mechanism.md
- docs/coding/implement-from-scratch/transformer-block.md
- docs/coding/implement-from-scratch/training-loop.md
- docs/coding/implement-from-scratch/pca.md
- docs/coding/implement-from-scratch/knn.md

**DI-1.5b — `di/flash-coding-02`** (14 files)
- docs/coding/genai-from-scratch/bpe-tokenizer.md
- docs/coding/genai-from-scratch/kv-cache.md
- docs/coding/genai-from-scratch/sampling-strategies.md
- docs/coding/genai-from-scratch/beam-search.md
- docs/coding/genai-from-scratch/rope-encoding.md
- docs/coding/genai-from-scratch/lora-layer.md
- docs/coding/genai-from-scratch/vector-search.md
- docs/coding/genai-from-scratch/mcp-server.md
- docs/coding/genai-from-scratch/a2a-server.md
- docs/coding/genai-from-scratch/dpo-grpo-loss.md
- docs/coding/genai-from-scratch/contrastive-embeddings.md
- docs/coding/genai-from-scratch/speculative-decoding.md
- docs/coding/genai-from-scratch/diffusion-sampler.md
- docs/coding/genai-from-scratch/moe-router.md

**DI-1.5c — `di/flash-coding-03`** (8 files)
- docs/coding/genai-from-scratch/flow-matching-sampler.md
- docs/coding/genai-from-scratch/byte-level-encoder.md
- docs/coding/genai-from-scratch/paged-attention.md
- docs/coding/genai-from-scratch/triton-softmax-kernel.md
- docs/coding/genai-from-scratch/process-reward-model.md
- docs/coding/sql-for-ml/window-functions.md
- docs/coding/sql-for-ml/aggregation-patterns.md
- docs/coding/sql-for-ml/data-manipulation.md

**DI-1.5d — `di/flash-coding-dsa-01`** through **DI-1.5h — `di/flash-coding-dsa-05`**
- Split the ~65 DSA pattern files into 5 batches of 13 each, ordered by sub-directory
  (arrays-and-hashing through bit-manipulation). Agent should `ls` each sub-directory and batch
  sequentially.
- **Special instruction for DSA:** flashcard fronts should describe a problem pattern or
  technique. Backs should describe when to use it and the key insight. Do NOT include
  problem-specific solutions — focus on pattern recognition.

**DI-1.5i — `di/flash-interview-behavioral-01`** (14 files)
- docs/interview-prep/mock-interviews/ml-theory-rapid-fire.md
- docs/interview-prep/mock-interviews/genai-deep-dive-mock.md
- docs/interview-prep/mock-interviews/ml-fundamentals-walkthrough.md
- docs/interview-prep/mock-interviews/research-frontiers-deep-dive.md
- docs/behavioral/star-method.md
- docs/behavioral/common-questions.md
- docs/behavioral/leadership-principles.md
- docs/behavioral/ml-specific-behavioral.md
- docs/behavioral/company-specific/google.md
- docs/behavioral/company-specific/meta.md
- docs/behavioral/company-specific/amazon.md
- docs/behavioral/company-specific/apple.md
- docs/behavioral/company-specific/microsoft.md
- docs/behavioral/company-specific/startups.md

**DI-1.5j — `di/flash-company-guides-01`** (14 files)
- docs/company-guides/google.md
- docs/company-guides/meta.md
- docs/company-guides/amazon.md
- docs/company-guides/apple.md
- docs/company-guides/microsoft.md
- docs/company-guides/netflix.md
- docs/company-guides/tiktok-bytedance.md
- docs/company-guides/nvidia.md
- docs/company-guides/openai.md
- docs/company-guides/anthropic.md
- docs/company-guides/deepmind.md
- docs/company-guides/xai.md
- docs/company-guides/mistral.md
- docs/company-guides/frontier-stealth-labs.md

**DI-1.5k — `di/flash-company-guides-02`** (14 files)
- docs/company-guides/perplexity.md
- docs/company-guides/cursor.md
- docs/company-guides/character-ai.md
- docs/company-guides/elevenlabs.md
- docs/company-guides/sierra.md
- docs/company-guides/databricks.md
- docs/company-guides/scale-ai.md
- docs/company-guides/hugging-face.md
- docs/company-guides/cohere.md
- docs/company-guides/inference-providers.md
- docs/company-guides/media-genai.md
- docs/company-guides/ai-startups.md
- docs/company-guides/isomorphic-labs.md
- docs/company-guides/stability-ai.md

**DI-1.5l — `di/flash-career-resources-01`** (14 files)
- docs/career/resume-and-portfolio.md
- docs/career/take-home-assignments.md
- docs/career/offer-negotiation.md
- docs/career/ai-native-interviews.md
- docs/career/ai-tools-interview-strategy.md
- docs/resources/cheat-sheets.md
- docs/resources/papers-to-read.md
- docs/resources/recommended-books.md
- docs/resources/youtube-channels.md
- docs/resources/practice-platforms.md
- docs/resources/rapid-fire-questions.md
- docs/resources/glossary.md
- docs/resources/whats-new.md
- docs/study-plans/4-week-plan.md

**DI-1.5m — `di/flash-study-plans-01`** (13 files — final flashcard batch)
- docs/study-plans/8-week-plan.md
- docs/study-plans/12-week-plan.md
- docs/study-plans/role-based-tracks.md
- docs/study-plans/company-specific/meta-mle.md
- docs/study-plans/company-specific/google-mle.md
- docs/study-plans/company-specific/amazon-mle.md
- docs/study-plans/company-specific/apple-mle.md
- docs/study-plans/company-specific/microsoft-mle.md
- docs/study-plans/company-specific/anthropic.md
- docs/study-plans/company-specific/openai.md
- docs/study-plans/company-specific/startup-generalist.md
- docs/nlp/evaluation/bleu-rouge.md
- docs/nlp/evaluation/llm-as-judge.md

---

## Phase 2 — Activate Content Tabs (~150 files, 5 sub-phases)

Per-batch specification:

- **Task:** Restructure existing content into tabbed layouts per the Content Tab Contract.
  Identify sections within each page that benefit from parallel presentation (code vs. math,
  framework comparisons, option A vs. option B).
- **Input:** This plan (Content Tab Contract section), the batch's file list.
- **Output:** One branch `di/tabs-<section>-<nn>` with the modified files + progress-file update.
- **Acceptance criteria:** All quality gates pass; tabs render correctly under `mkdocs serve`;
  no content is lost (only restructured); tab content is balanced; no changes to equations,
  quizzes, ELI5 blocks, or flashcards.
- **Dependencies:** None. All batches are mutually independent.

### DI-2.1 — Code Implementation Tabs

**DI-2.1a — `di/tabs-coding-scratch-01`** (10 files)

Target: `docs/coding/implement-from-scratch/` (all 10 files).

For each implementation page, add tabs where the code section currently has a single long block:

- **"Full Implementation" / "Step-by-Step"** — the complete class/function vs. the same code
  broken into numbered steps with inline commentary after each step.

Agent should read the existing code block and split it at logical boundaries (init, forward
pass, loss, backward pass, update). The "Step-by-Step" tab walks through each piece with
1–2 sentences of explanation between code snippets.

**DI-2.1b — `di/tabs-coding-genai-01`** (14 files)

Target: `docs/coding/genai-from-scratch/` (first 14 files alphabetically).

Same tab pattern as DI-2.1a. Additionally, where a page discusses multiple approaches (e.g.,
`sampling-strategies.md` covers greedy, top-k, top-p, temperature), use tabs per approach.

**DI-2.1c — `di/tabs-coding-genai-02`** (5 files)

Target: remaining `docs/coding/genai-from-scratch/` files.

### DI-2.2 — Theory vs. Practice Tabs in Core Content

**DI-2.2a — `di/tabs-ml-fundamentals-01`** (14 files)

Target: all `docs/ml-fundamentals/supervised-learning/` (7 files) +
`docs/ml-fundamentals/unsupervised-learning/` (3 files) +
`docs/ml-fundamentals/evaluation-metrics/` (4 files).

For pages with both equations and Python code blocks (sklearn patterns, metric computations):
wrap in **"Math" / "Code"** tabs. Only add tabs where the code block is 10+ lines — short
inline snippets stay inline.

**DI-2.2b — `di/tabs-deep-learning-01`** (14 files)

Target: `docs/deep-learning/neural-network-basics/` (5 files) +
`docs/deep-learning/optimization/` (4 files) +
`docs/deep-learning/architectures/` (first 5 files alphabetically).

Same **"Math" / "Code"** pattern. For architecture pages, also consider
**"Architecture" / "Key Equations" / "Implementation"** (3-tab) where all three are substantial.

**DI-2.2c — `di/tabs-math-foundations-01`** (14 files)

Target: all `docs/math-foundations/` content files. Add **"Intuition" / "Formal"** tabs where
a page has both an analogy-driven explanation and rigorous definitions in the same section.
Only where both sides are substantial enough to justify separation.

### DI-2.3 — Comparison Page Tabs

**DI-2.3a — `di/tabs-comparisons-01`** (15 files)

Target: ALL comparison pages across the site:
- docs/ml-fundamentals/comparisons/ (3 files)
- docs/deep-learning/comparisons/ (1 file)
- docs/genai/comparisons/ (8 files)
- docs/ml-system-design/comparisons/ (3 files)

Tab pattern: **"Option A" / "Option B" / "When to Choose"**. The "When to Choose" tab should
contain a decision matrix or flowchart. If the page already has a "When to Use" section,
restructure it into the third tab. The first two tabs should present each option's strengths,
weaknesses, and use cases independently.

### DI-2.4 — Framework & Library Tabs in GenAI

**DI-2.4a — `di/tabs-genai-frameworks-01`** (14 files)

Target: GenAI pages that discuss multiple tools/frameworks in sequence. Key candidates:
- docs/genai/rag/vector-databases.md — tabs per DB (Pinecone / Weaviate / Qdrant / Chroma)
- docs/genai/inference-optimization/serving-frameworks.md — tabs per framework
- docs/genai/agentic-systems/agent-architectures.md — tabs per pattern
- docs/genai/agentic-systems/memory-frameworks.md — tabs per framework
- docs/genai/production-patterns/structured-output.md — tabs per output method
- docs/genai/ai-engineering/llmops-platforms.md — tabs per platform
- docs/genai/prompt-engineering/ (all 4 files) — tabs showing same example across techniques
- docs/genai/context-engineering/ (4 files) — tabs per strategy where applicable

Agent should read each page and only add tabs where 3+ items are discussed with enough depth
(5+ lines each). Don't tab-ify a bulleted list — only substantial multi-paragraph discussions.

### DI-2.5 — Study Plan & Company Guide Tabs

**DI-2.5a — `di/tabs-study-plans-01`** (14 files)

Target: all study plan pages + company-specific prep pages.

Tab patterns:
- Study plans: **"Week-by-Week" / "By Topic" / "Key Milestones"** — same plan presented three
  ways for different learning styles.
- Company-specific: **"Interview Process" / "What to Study" / "Tips & Culture"** — reorganize
  existing content into interview-round-focused tabs.

**DI-2.5b — `di/tabs-company-guides-01`** (14 files)

Target: first 14 company guides (alphabetically). For each company guide, add tabs for
different interview rounds where the page discusses them sequentially:
**"Phone Screen" / "Onsite Technical" / "System Design" / "Behavioral"** (use only the rounds
that exist for that company).

**DI-2.5c — `di/tabs-company-guides-02`** (15 files)

Target: remaining company guides.

---

## Phase 3 — Diversify Mermaid Diagram Types (~120 files, 6 sub-phases)

Per-batch specification:

- **Task:** Add new Mermaid diagrams of the specified type to pages where the content pattern
  matches. Where an existing `graph`/`flowchart` diagram poorly represents the content (e.g.,
  a sequence of interactions shoehorned into a flowchart), replace it with the appropriate type.
- **Input:** This plan (Mermaid Diagram Type Guide), the batch's file list.
- **Output:** One branch `di/diagrams-<type>-<nn>` with modified files + progress-file update.
- **Acceptance criteria:** All quality gates pass; every new Mermaid block renders without
  errors; diagram type matches the content pattern per the Type Guide; no changes to prose,
  equations, quizzes, ELI5, or flashcards.
- **Dependencies:** None. All batches are mutually independent.

### DI-3.1 — Sequence Diagrams

**DI-3.1a — `di/diagrams-sequence-genai-01`** (14 files)

Add `sequenceDiagram` to pages describing multi-actor interactions:
- docs/genai/agentic-systems/tool-use.md — agent-tool-LLM loop
- docs/genai/agentic-systems/mcp-deep-dive.md — client-server protocol
- docs/genai/agentic-systems/a2a-deep-dive.md — agent-to-agent messaging
- docs/genai/agentic-systems/mcp-a2a-integration.md — combined protocol flow
- docs/genai/agentic-systems/human-in-the-loop.md — human-agent approval
- docs/genai/agentic-systems/multi-agent-orchestration.md — orchestrator-worker agents
- docs/genai/agentic-systems/reflection-patterns.md — actor-critic loop
- docs/genai/production-patterns/streaming-architecture.md — SSE/WebSocket flow
- docs/genai/inference-optimization/speculative-decoding.md — draft-target model
- docs/genai/rag/rag-fundamentals.md — query-retrieve-rerank-generate
- docs/genai/rag/agentic-rag.md — agent decides retrieval steps
- docs/genai/rag/corrective-rag.md — retrieve-evaluate-correct-generate
- docs/genai/rag/conversational-rag.md — multi-turn retrieval with memory
- docs/genai/structured-grounding/text-to-sql.md — user-NL2SQL-DB-response

**DI-3.1b — `di/diagrams-sequence-mlsd-01`** (14 files)

Add `sequenceDiagram` to ML system design pages with service interactions:
- docs/ml-system-design/infrastructure/ (select 8 most interaction-heavy files — agent should
  read each and pick the ones describing service-to-service flows)
- docs/ml-system-design/model-serving/ (4 files — model server-feature store-cache)
- docs/ml-system-design/framework/serving-and-inference.md
- docs/ml-system-design/framework/evaluation-and-experimentation.md

### DI-3.2 — State Diagrams

**DI-3.2a — `di/diagrams-state-01`** (14 files)

Add `stateDiagram-v2` to pages describing lifecycle states and transitions:
- docs/deep-learning/training-practices/continual-learning.md — model lifecycle states
- docs/deep-learning/training-practices/transfer-learning.md — pretrained-fine-tuned-deployed
- docs/genai/post-training/post-training-pipeline.md — base-SFT-RLHF-DPO stages
- docs/genai/pretraining/training-dynamics.md — training phases
- docs/ml-system-design/mlops/ (4 files) — CI/CD pipeline states
- docs/ml-system-design/infrastructure/model-management.md — model registry states
- docs/ml-system-design/framework/monitoring-and-iteration.md — alert-investigate-retrain
- docs/deep-learning/model-compression/quantization-pipeline.md — compression pipeline states
- docs/genai/guardrails-safety/content-filtering.md — content state: received-filtered-approved/rejected
- docs/genai/agentic-systems/deterministic-workflows.md — workflow execution states

### DI-3.3 — Timeline Diagrams

**DI-3.3a — `di/diagrams-timeline-01`** (14 files)

Add `timeline` diagrams to pages with chronological or sequential content:
- docs/study-plans/4-week-plan.md — week-by-week timeline
- docs/study-plans/8-week-plan.md — week-by-week timeline
- docs/study-plans/12-week-plan.md — week-by-week timeline
- docs/study-plans/role-based-tracks.md — career progression timeline
- docs/study-plans/company-specific/meta-mle.md — prep timeline
- docs/study-plans/company-specific/google-mle.md — prep timeline
- docs/study-plans/company-specific/amazon-mle.md — prep timeline
- docs/study-plans/company-specific/apple-mle.md — prep timeline
- docs/study-plans/company-specific/microsoft-mle.md — prep timeline
- docs/study-plans/company-specific/anthropic.md — prep timeline
- docs/study-plans/company-specific/openai.md — prep timeline
- docs/study-plans/company-specific/startup-generalist.md — prep timeline
- docs/nlp/language-models/scaling-laws.md — model size evolution over time
- docs/resources/whats-new.md — recent developments timeline

### DI-3.4 — Mindmap Diagrams

**DI-3.4a — `di/diagrams-mindmap-01`** (14 files)

Add `mindmap` diagrams to section index pages to show topic relationships:
- docs/ml-fundamentals/index.md
- docs/deep-learning/index.md
- docs/nlp/index.md
- docs/genai/index.md
- docs/ml-system-design/index.md
- docs/math-foundations/index.md
- docs/coding/index.md
- docs/behavioral/index.md
- docs/career/index.md
- docs/company-guides/index.md
- docs/resources/index.md
- docs/study-plans/index.md
- docs/interview-prep/mock-interviews/ (use ml-theory-rapid-fire.md as a topic map)
- docs/coding/dsa-patterns/index.md

Place after the introductory paragraph, before the page listing. Show the top-level topic at
center with branches for each sub-topic. Keep depth to 2–3 levels.

**DI-3.4b — `di/diagrams-mindmap-02`** (14 files)

Add `mindmap` to sub-section index pages:
- docs/genai/llm-internals/index.md
- docs/genai/inference-optimization/index.md
- docs/genai/rag/index.md (if exists)
- docs/genai/agentic-systems/ (derive from file list — no index exists, add mindmap to first file)
- docs/genai/multimodal/index.md
- docs/genai/guardrails-safety/ (derive index)
- docs/genai/security/index.md
- docs/ml-system-design/recommendation-systems/index.md
- docs/ml-system-design/infrastructure/index.md
- docs/ml-system-design/genai-case-studies/index.md
- docs/ml-system-design/genai-production-systems/index.md
- docs/ml-system-design/company-architectures/index.md
- docs/deep-learning/architectures/ (add to first file if no index)
- docs/ml-fundamentals/data-centric-ai/index.md

### DI-3.5 — Class & ER Diagrams

**DI-3.5a — `di/diagrams-class-er-01`** (12 files)

Add `classDiagram` or `erDiagram` where pages describe data models or type hierarchies:
- docs/genai/structured-grounding/text-to-sql.md — ER diagram for example schemas
- docs/genai/structured-grounding/knowledge-graph-grounding.md — entity-relationship diagram
- docs/genai/agentic-systems/memory-architectures.md — class diagram for memory types
- docs/genai/agentic-systems/agent-architectures.md — class diagram for agent patterns
- docs/genai/production-patterns/structured-output.md — class diagram for output schemas
- docs/ml-system-design/data-engineering/ (3 files) — data model ER diagrams
- docs/genai/rag/vector-databases.md — ER diagram for vector store schema
- docs/genai/agentic-systems/memory-and-state.md — class diagram for state types
- docs/genai/ai-engineering/llm-app-lifecycle.md — class diagram for app components
- docs/ml-system-design/infrastructure/feature-stores.md — ER diagram for feature store schema

### DI-3.6 — Pie & Quadrant Charts

**DI-3.6a — `di/diagrams-charts-01`** (14 files)

Add `pie` charts for distribution breakdowns and `quadrantChart` for tradeoff analysis:
- docs/ml-fundamentals/evaluation-metrics/classification-metrics.md — confusion matrix as pie
- docs/ml-fundamentals/evaluation-metrics/calibration.md — calibration bucket distribution
- docs/genai/comparisons/rag-vs-fine-tuning.md — quadrant: cost vs customization
- docs/genai/comparisons/open-vs-closed-models.md — quadrant: capability vs control
- docs/genai/comparisons/agents-vs-pipelines.md — quadrant: flexibility vs reliability
- docs/genai/comparisons/flow-matching-vs-diffusion.md — quadrant: speed vs quality
- docs/genai/comparisons/native-vs-modular-multimodal.md — quadrant: integration vs modularity
- docs/genai/comparisons/prompt-vs-context-engineering.md — quadrant: simplicity vs power
- docs/genai/inference-optimization/cost-optimization.md — pie: cost distribution
- docs/genai/inference-optimization/gpu-memory-management.md — pie: GPU memory allocation
- docs/ml-system-design/comparisons/ (3 files) — quadrant charts for system tradeoffs
- docs/genai/comparisons/autoregressive-vs-diffusion-lms.md — quadrant

---

## Phase 4 — Fill Diagram Deserts (~170 files, 5 sub-phases)

Per-batch specification:

- **Task:** Add the most appropriate Mermaid diagram type (per the Type Guide) to every content
  page in the batch that currently lacks any diagram. Read the page content and choose the best
  diagram type for that page's subject matter.
- **Input:** This plan (Mermaid Diagram Type Guide), the batch's file list.
- **Output:** One branch `di/diagrams-fill-<section>-<nn>` with modified files + progress update.
- **Acceptance criteria:** All quality gates pass; every page in the batch now has at least one
  diagram; diagram type matches content; no forced diagrams on purely mathematical pages where
  equations are the primary content.
- **Dependencies:** None. All batches are mutually independent. Can run in parallel with Phase 3.

### DI-4.1 — Coding Section Diagrams

**DI-4.1a — `di/diagrams-fill-coding-01`** (14 files)

Target: `docs/coding/implement-from-scratch/` (10 files) +
`docs/coding/python-for-ml/` (4 files).

For implement-from-scratch pages: add a `flowchart TD` showing the computational flow
(input-forward pass-loss-backward pass-parameter update). For python-for-ml pages:
add a `graph LR` showing data transformation pipelines.

**DI-4.1b — `di/diagrams-fill-coding-02`** (14 files)

Target: first 14 `docs/coding/genai-from-scratch/` files (alphabetically).

For each page: add an architecture diagram showing the component being implemented and how it
fits into the larger system (e.g., KV cache within transformer inference, LoRA layer wrapping
a frozen weight matrix).

**DI-4.1c — `di/diagrams-fill-coding-03`** (5 files)

Target: remaining `docs/coding/genai-from-scratch/` files.

**DI-4.1d — `di/diagrams-fill-coding-dsa-01`** through **DI-4.1g — `di/diagrams-fill-coding-dsa-04`**

Target: DSA pattern index pages and representative problem files (~52 files, 4 batches of 13).

For each pattern's `index.md`: add a decision flowchart ("When to use this pattern?" then
conditions then "Use this pattern"). For individual problem files: add a flowchart showing the
algorithm's key steps only where the algorithm is non-trivial (skip simple array scans).

### DI-4.2 — Company Guides Diagrams

**DI-4.2a — `di/diagrams-fill-company-guides-01`** (14 files)

Target: first 14 company guides (alphabetically).

For each company: add a `flowchart LR` showing the interview pipeline
(Application-Recruiter Screen-Phone Technical-Onsite-[rounds]-Offer).

**DI-4.2b — `di/diagrams-fill-company-guides-02`** (15 files)

Target: remaining company guides.

### DI-4.3 — Behavioral & Interview Prep Diagrams

**DI-4.3a — `di/diagrams-fill-behavioral-01`** (14 files)

Target: all `docs/behavioral/` files (11) + `docs/interview-prep/mock-interviews/` (4 files,
but one may already have been hit — agent should check).

Key diagrams:
- `star-method.md` — flowchart: Situation-Task-Action-Result
- `leadership-principles.md` — mindmap of principles with example categories
- `common-questions.md` — decision tree: question category-preparation strategy
- Mock interview pages — sequence diagram: interviewer-candidate flow

### DI-4.4 — Study Plans & Resources Diagrams

**DI-4.4a — `di/diagrams-fill-studyplans-01`** (14 files)

Target: all `docs/study-plans/` (14 files) not yet covered by Phase 3 timeline diagrams.

Add prerequisite dependency graphs (`graph TD`) showing which topics build on which. These
complement the timeline diagrams from DI-3.3 — timelines show *when*, dependency graphs show
*what depends on what*.

**DI-4.4b — `di/diagrams-fill-resources-01`** (9 files)

Target: all `docs/resources/` files (9).

Add mindmaps for categorization pages (cheat-sheets, papers, books, channels) and flowcharts
for decision-oriented pages (practice-platforms — "what should I practice first?").

### DI-4.5 — Gap-Fill in Core Content Sections

**DI-4.5a — `di/diagrams-fill-ml-fundamentals-01`** (10 files)

Target: ml-fundamentals files currently without diagrams:
- docs/ml-fundamentals/bias-variance-tradeoff.md
- docs/ml-fundamentals/cross-validation.md
- docs/ml-fundamentals/hyperparameter-tuning.md
- docs/ml-fundamentals/regularization.md
- docs/ml-fundamentals/probabilistic-foundations.md
- docs/ml-fundamentals/evaluation-metrics/classification-metrics.md
- docs/ml-fundamentals/evaluation-metrics/regression-metrics.md
- docs/ml-fundamentals/evaluation-metrics/ranking-metrics.md
- docs/ml-fundamentals/evaluation-metrics/calibration.md
- docs/ml-fundamentals/comparisons/sql-vs-nosql-for-ml.md

**DI-4.5b — `di/diagrams-fill-deep-learning-01`** (12 files)

Target: deep-learning files currently without diagrams:
- docs/deep-learning/optimization/batch-normalization.md
- docs/deep-learning/optimization/adam-and-beyond.md
- docs/deep-learning/optimization/learning-rate-schedules.md
- docs/deep-learning/optimization/sgd-variants.md
- docs/deep-learning/neural-network-basics/weight-initialization.md
- docs/deep-learning/neural-network-basics/perceptrons-mlps.md
- docs/deep-learning/ai-for-science/scientific-ml-foundations.md
- docs/deep-learning/ai-for-science/materials-discovery.md
- docs/deep-learning/ai-for-science/protein-structure-prediction.md
- docs/deep-learning/ai-for-science/molecular-generation-drug-discovery.md
- docs/deep-learning/training-practices/data-augmentation.md
- docs/deep-learning/training-practices/dropout-regularization.md

**DI-4.5c — `di/diagrams-fill-nlp-01`** (8 files)

Target: NLP files currently without diagrams:
- docs/nlp/evaluation/perplexity.md
- docs/nlp/evaluation/llm-as-judge.md
- docs/nlp/evaluation/bleu-rouge.md
- docs/nlp/fine-tuning/full-fine-tuning.md
- docs/nlp/fine-tuning/lora-peft.md
- docs/nlp/fine-tuning/instruction-tuning.md
- docs/nlp/fine-tuning/rlhf-dpo.md
- docs/nlp/text-preprocessing/subword-methods.md

**DI-4.5d — `di/diagrams-fill-genai-01`** (14 files)

Target: GenAI files currently without diagrams (first 14):
- docs/genai/llm-internals/tokenization-deep-dive.md
- docs/genai/llm-internals/positional-encodings.md
- docs/genai/llm-internals/decoding-strategies.md
- docs/genai/llm-internals/state-space-models.md
- docs/genai/llm-internals/efficient-transformers.md
- docs/genai/security/output-handling-excessive-agency.md
- docs/genai/security/data-model-poisoning.md
- docs/genai/evaluation/benchmark-contamination.md
- docs/genai/evaluation/dynamic-evaluation.md
- docs/genai/ai-engineering/prompt-management.md
- docs/genai/pretraining/pretraining-objectives.md
- docs/genai/pretraining/data-curation.md
- docs/genai/post-training/preference-optimization-advanced.md
- docs/genai/post-training/model-merging.md

**DI-4.5e — `di/diagrams-fill-mlsd-01`** (14 files)

Target: ML system design files currently without diagrams (agent should `ls` and cross-reference
with existing diagrams to identify the specific files — the audit found ~10 files including
mock interviews, data engineering, and some infrastructure pages).

---

## Phase 5 — Step-Through Walkthroughs (~40 files, 3 sub-phases)

Per-batch specification:

- **Task:** Add step-by-step collapsible walkthroughs with concrete examples. Each step is a
  `???+ example "Step N: Title"` block (first step open, subsequent steps collapsed with `???`)
  that reveals the state, computation, or decision at that stage. Readers can try each step
  themselves before revealing the answer.
- **Input:** This plan, the batch's file list.
- **Output:** One branch `di/walkthrough-<section>-<nn>` with modified files + progress update.
- **Acceptance criteria:** All quality gates pass; each walkthrough has 3–7 steps with concrete
  data/numbers; steps build on each other logically; no changes outside inserted walkthrough
  blocks and `last_reviewed`.
- **Dependencies:** None. All batches are mutually independent.

### DI-5.1 — Algorithm Walkthroughs

**DI-5.1a — `di/walkthrough-algorithms-01`** (14 files)

Target: algorithm-heavy pages in ml-fundamentals and deep-learning:
- docs/ml-fundamentals/supervised-learning/linear-regression.md — gradient descent with numbers
- docs/ml-fundamentals/supervised-learning/logistic-regression.md — sigmoid + cross-entropy steps
- docs/ml-fundamentals/supervised-learning/decision-trees-random-forests.md — split selection
- docs/ml-fundamentals/supervised-learning/svms.md — margin computation
- docs/ml-fundamentals/supervised-learning/gradient-boosting.md — sequential boosting steps
- docs/ml-fundamentals/supervised-learning/naive-bayes.md — probability computation
- docs/ml-fundamentals/unsupervised-learning/clustering.md — k-means iterations
- docs/ml-fundamentals/unsupervised-learning/dimensionality-reduction.md — PCA step-by-step
- docs/ml-fundamentals/cross-validation.md — k-fold split walkthrough
- docs/deep-learning/neural-network-basics/backpropagation.md — forward + backward pass
- docs/deep-learning/neural-network-basics/perceptrons-mlps.md — single perceptron computation
- docs/deep-learning/optimization/sgd-variants.md — SGD vs momentum vs Adam update comparison
- docs/deep-learning/optimization/batch-normalization.md — normalize-scale-shift with numbers
- docs/deep-learning/neural-network-basics/weight-initialization.md — Xavier/He init with dims

**DI-5.1b — `di/walkthrough-algorithms-02`** (10 files)

Target: additional algorithm pages:
- docs/deep-learning/architectures/transformers.md — attention computation with example matrices
- docs/deep-learning/architectures/cnns.md — convolution + pooling with small grids
- docs/deep-learning/architectures/rnns-lstms-grus.md — unrolled timestep computation
- docs/deep-learning/training-practices/knowledge-distillation.md — teacher-student flow
- docs/ml-fundamentals/evaluation-metrics/classification-metrics.md — confusion matrix walkthrough
- docs/ml-fundamentals/evaluation-metrics/calibration.md — reliability diagram construction
- docs/math-foundations/probability-statistics/bayesian-inference.md — prior-likelihood-posterior
- docs/math-foundations/probability-statistics/hypothesis-testing.md — p-value computation
- docs/math-foundations/linear-algebra/svd.md — decomposition with small matrix
- docs/math-foundations/linear-algebra/eigendecomposition.md — eigenvalue computation

### DI-5.2 — System Design Case Study Walkthroughs

**DI-5.2a — `di/walkthrough-system-design-01`** (14 files)

Target: case studies + mock interviews:
- docs/ml-system-design/case-studies/ (all 8 files)
- docs/ml-system-design/mock-interviews/ (all 6 files)

For each page, add a framework-application walkthrough:
- Step 1: "Requirements" — example clarification questions + answers (collapsed)
- Step 2: "Metrics" — metric choices with reasoning (collapsed)
- Step 3: "Data & Features" — data sources and feature engineering (collapsed)
- Step 4: "Model Architecture" — include a building Mermaid diagram (collapsed)
- Step 5: "Serving & Monitoring" — production considerations (collapsed)

### DI-5.3 — RAG & Agent Pipeline Walkthroughs

**DI-5.3a — `di/walkthrough-rag-agents-01`** (14 files)

Target: RAG and agentic system pages:
- docs/genai/rag/rag-fundamentals.md — end-to-end query flow with example data
- docs/genai/rag/chunking-strategies.md — document-chunks with examples
- docs/genai/rag/embedding-models.md — text-vector with dimensions
- docs/genai/rag/retrieval-strategies.md — query-candidates-ranked results
- docs/genai/rag/reranking.md — initial ranking-reranked output
- docs/genai/rag/advanced-rag.md — multi-hop retrieval steps
- docs/genai/rag/agentic-rag.md — agent deciding retrieval strategy
- docs/genai/agentic-systems/tool-use.md — tool selection-execution-result
- docs/genai/agentic-systems/agent-architectures.md — ReAct loop with example
- docs/genai/agentic-systems/multi-agent-orchestration.md — task decomposition + delegation
- docs/genai/agentic-systems/reflection-patterns.md — generate-critique-revise
- docs/genai/agentic-systems/memory-and-state.md — write-retrieve-update memory
- docs/genai/context-engineering/context-budgeting.md — token allocation example
- docs/genai/production-patterns/model-routing.md — request-classify-route

---

## Phase 6 — Custom Interactive Widgets (stretch, new JS required)

> **Note:** This phase requires building new JavaScript and CSS. Phases 1–5 use only existing
> infrastructure. Phase 6 should be attempted only after Phases 1–5 are substantially complete.

### DI-6.0 — Widget Infrastructure

- **Task:** Create the JavaScript and CSS foundations for custom interactive widgets. Establish
  a consistent widget API pattern (JSON-in-data-attribute, auto-init on DOMContentLoaded,
  localStorage for state).
- **Input:** `docs/assets/javascripts/quiz.js` and `docs/assets/javascripts/flashcard.js` as
  implementation patterns; `mkdocs.yml` for JS/CSS registration.
- **Output:**
  - `docs/assets/javascripts/comparison-table.js` — sortable, filterable comparison table widget
  - `docs/assets/stylesheets/comparison-table.css` — styles for both themes
  - Updated `mkdocs.yml` — register new JS/CSS in `extra_javascript` / `extra_css`
- **Acceptance criteria:** A test page with a `<div class="comparison-table">` renders
  correctly in both themes; columns are sortable by click; `mkdocs build --strict` passes.
- **Dependencies:** None (can start anytime, but deploy only after human review).

### Checkpoint A — repo owner reviews the comparison-table widget rendering in both themes,
### API format, and performance. Feedback folds back into DI-6.0. **No Phase 6 content deployment
### starts before approval.**

### DI-6.1 — Interactive Comparison Tables (~15 files)

- **Task:** Deploy `comparison-table` widgets to comparison and framework pages.
- **Input:** DI-6.0 widget, the file list below.
- **Output:** Branch `di/widget-comparison-01` with modified files.
- **Acceptance criteria:** Tables render, sort, and filter correctly; data matches existing
  page content (restructured from prose/markdown tables into widget format).
- **Dependencies:** DI-6.0 + Checkpoint A.

Target files:
- All docs/genai/comparisons/ (8 files)
- All docs/ml-fundamentals/comparisons/ (3 files)
- All docs/ml-system-design/comparisons/ (3 files)
- docs/genai/inference-optimization/serving-frameworks.md
- docs/genai/rag/vector-databases.md

### DI-6.2 — Interactive Equation Explorer (~10 files)

- **Task:** Build `docs/assets/javascripts/equation-explorer.js` — a Canvas-based widget that
  lets users adjust parameters via sliders and see how mathematical functions change in
  real-time. Deploy to key equation-heavy pages.
- **Input:** Quiz.js / flashcard.js as patterns; target files.
- **Output:** New JS/CSS + branch `di/widget-equation-01` with modified files.
- **Acceptance criteria:** Sliders update the visualization smoothly; Canvas renders in both
  themes; no external dependencies.
- **Dependencies:** Checkpoint A.

Target files:
- docs/ml-fundamentals/bias-variance-tradeoff.md — model complexity slider
- docs/ml-fundamentals/regularization.md — lambda slider
- docs/deep-learning/optimization/learning-rate-schedules.md — schedule parameter sliders
- docs/deep-learning/neural-network-basics/activation-functions.md — activation function plotter
- docs/math-foundations/probability-statistics/distributions.md — distribution parameter sliders
- docs/deep-learning/optimization/sgd-variants.md — momentum visualization
- docs/deep-learning/architectures/attention-mechanisms.md — attention weight heatmap
- docs/genai/llm-internals/positional-encodings.md — position encoding visualization
- docs/genai/inference-optimization/quantization.md — quantization effect visualization
- docs/ml-fundamentals/supervised-learning/svms.md — margin + kernel visualization

### DI-6.3 — Topic Dependency Navigator (~30 files)

- **Task:** Build `docs/assets/javascripts/topic-nav.js` — an interactive prerequisite graph
  (Canvas or inline SVG) where users can click nodes to navigate to pages and see which topics
  they should study first. Parse existing `!!! prerequisite` admonitions to extract dependency
  links.
- **Input:** `!!! prerequisite` blocks across docs; target files.
- **Output:** New JS/CSS + branch `di/widget-topic-nav-01` with modified files.
- **Acceptance criteria:** Graph renders in both themes; nodes are clickable and navigate to
  the target page; graph data matches actual prerequisite relationships.
- **Dependencies:** Checkpoint A.

Target files: all section index pages (~15) + all study plan pages (~14).

### DI-6.4 — Code Playground (stretch goal)

- **Task:** Build a lightweight Pyodide-based in-browser Python REPL for selected code blocks.
  Due to CSP constraints, Pyodide assets must be self-hosted. Lazy-load only when user clicks
  "Run".
- **Input:** Target files; Pyodide documentation.
- **Output:** New JS/CSS + self-hosted Pyodide assets + branch `di/widget-playground-01`.
- **Acceptance criteria:** Code runs in-browser; Pyodide is lazy-loaded (no impact on initial
  page load); works in both themes.
- **Dependencies:** Checkpoint A. Assess bundle size impact before committing — Pyodide is
  ~20MB. May require adjusting CSP and hosting configuration.

Target files: `docs/coding/implement-from-scratch/` (10 files) +
`docs/coding/genai-from-scratch/` (19 files, select 10 most suitable).

### Checkpoint B — Final review of all Phase 6 widgets. Verify performance impact,
### accessibility, and mobile rendering. Remove any widgets that degrade page load time
### significantly.

---

## Summary

| Phase | Type | Sub-phases | Batches | Files | New infra? |
|---|---|---|---|---|---|
| 1 | Flashcard deployment | 5 top-level, 43 batches | 43 | ~450 | No |
| 2 | Content tabs | 5 top-level, 11 batches | 11 | ~150 | No |
| 3 | Diagram type diversity | 6 top-level, 9 batches | 9 | ~120 | No |
| 4 | Diagram desert fill | 5 top-level, 14 batches | 14 | ~170 | No |
| 5 | Step-through walkthroughs | 3 top-level, 4 batches | 4 | ~52 | No |
| 6 | Custom widgets (stretch) | 4 top-level + infra | 5 | ~65 | Yes |
| **Total** | | **28 top-level** | **86 batches** | **~1,000 file-touches** | |

**Maximum parallelism:** Phases 1–5 have no dependencies on each other. Within each phase,
all batches are independent. The theoretical maximum is 81 parallel agent tasks (all batches
of phases 1–5). Phase 6 is sequential through Checkpoint A, then 4 parallel widget tasks.
