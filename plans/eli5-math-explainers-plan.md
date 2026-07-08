# ELI5 Math Explainers Plan — Simple Explanations for Every Equation

> **Goal:** Every mathematical equation on the site currently gets, at best, a one-line
> practitioner-level "intuition sentence" (writing-style rules 10–11). Readers want genuinely
> simple explanations — the kind you'd give a smart five-year-old — for every equation. This
> plan adds a dedicated, visually distinct **"Explain Like I'm 5"** admonition block after every
> display equation (or tight cluster of equations), plus the CSS, style-guide amendments, and
> lint enforcement to keep future pages compliant.
>
> **Scope:** ~650 display equations across 214 math-bearing pages under `docs/` → ~450–500 ELI5
> blocks (clusters share one). Inline-math-only pages get a per-concept-section sweep in Phase 7.
> **Non-goals:** Rewriting existing prose, changing any equation, touching the practitioner-level
> intuition sentences required by `_templates/STYLE.md` — ELI5 blocks *complement* them at a much
> lower reading level. `site/`, `overrides/`, and quiz JSON are untouched.
>
> **Task ID prefix:** `E5` **Branch naming:** `eli5/<section>-<batch-nn>`
> **Relationship to the writing-style plan:** that plan is complete (see
> `plans/writing-style-progress.md`); this plan reuses its safety rails —
> `scripts/check_frozen_content.py`, `scripts/lint_content.py --style`, `_templates/STYLE.md`,
> `_templates/STYLE-RUBRIC.md` — and mirrors its batch protocol and checkpoint structure.

---

## How to Use This Document

The plan has **8 phases** (0–7) with numbered sub-phases. Each sub-phase is a self-contained task
for a coding agent, specified as:

- **Task** — what to do
- **Input** — files/context the agent needs
- **Output** — files the agent must produce or modify
- **Acceptance criteria** — how to verify completion
- **Dependencies** — sub-phases that must finish first

Phase 0 is sequential and ends in a **human review checkpoint** (marked 🧑‍⚖️). Content phases 1–6
are batches that run in parallel once Checkpoint A is approved; each batch lands as its own branch.
Phase 7 closes out: sweep, enforcement flip, reader docs, and a final checkpoint.

Progress tracking lives in `plans/eli5-progress.md` (created in E5-0.5), one line per batch,
updated in the same commit that completes the batch.

---

## The ELI5 Block Contract (embed this in every batch prompt)

### Exact format

Immediately **after** the plain-terms sentence that follows a display equation (and after the
worked numeric example, if present), insert:

```markdown
???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're walking up a bumpy hill wearing a blindfold. You slide your foot around
    in a little circle to feel which way the ground rises fastest — that direction is the
    gradient. The steeper the ground feels, the bigger the gradient. Computers do the same
    foot-sliding trick with math so they know which way to walk to get better at their job.
```

### Content rules

1. **Marker:** `???+ eli5` — collapsible, **open by default**. Title is always exactly
   `"🧸 Explain Like I'm 5"`. Never `!!!` (not dismissible) and never `???` (hidden by default).
2. **Length:** 4–12 sentences. Hard cap: 250 words.
3. **Zero notation:** no LaTeX, no `$…$`, no Greek letters, no variable names, no jargon (not
   even "vector," "probability," or "log" — say "arrow," "chance," "how many times you double").
   This also keeps the frozen-content verifier strict: ELI5 blocks add **no** math spans, so
   `check_frozen_content.py` still guarantees zero equation changes.
4. **Structure:** concrete scene first (toys, cookies, hills, guessing games, sorting socks…),
   then map the scene onto what the formula does, then one sentence on why anyone bothers.
5. **Vary the imagery.** Never reuse the same analogy family (e.g. "hill") more than once per
   page. No stock openers — do not begin every block with "Imagine…". (Same anti-robotic
   principle as writing-style rule 11 and audit check 5.2.)
6. **Register carve-out:** ELI5 blocks are deliberately *below* the site's Chip Huyen voice —
   simpler words, shorter sentences, second person throughout. E5-0.2 adds an explicit carve-out
   to `_templates/STYLE.md` so style review doesn't flag them; everything *outside* the block
   stays in the established voice.
7. **Indentation:** body indented 4 spaces under the marker, per `pymdownx.details`.

### Placement and clustering rules

- **Default:** one ELI5 block per display (`$$`) equation, placed after the equation's
  operational-meaning sentence and numeric example, before the next heading.
- **Clusters:** up to **3 consecutive, closely related** equations in the same `###` subsection
  (e.g. a definition and its expanded/vectorized form) may share **one** block placed after the
  last equation in the cluster. The block must touch every equation it covers ("The first recipe
  says… the second just writes the same recipe for many toys at once…" — in kid terms).
- **Opt-out:** an equation that is pure notation restatement may be skipped with an HTML comment
  on the line directly after its closing `$$`:
  `<!-- eli5-skip: notation restatement of previous equation -->`. Use sparingly; the reason is
  mandatory.
- **Inline-math-only sections:** pages/sections with no `$$` but with a load-bearing inline
  formula get **one block per concept section**. Judgment call — Phase 7 sweeps these.
- Never place a block inside a table, list item, code fence, or another admonition.
- Never modify, move, or reorder anything else — equations, prose, code, quizzes, links,
  frontmatter (except `last_reviewed`, updated to the current month per repo convention).

### Per-batch quality gates (mandatory, run locally before commit)

1. `python scripts/check_frozen_content.py --base pre-eli5 --allow-frontmatter-field last_reviewed <batch files>` — clean.
2. `python scripts/lint_content.py --style` — passes.
3. `python scripts/lint_content.py --eli5 <batch files>` — passes (available after E5-0.4).
4. `mkdocs build --strict` — zero warnings.
5. Self-review every block against the ELI5 items added to `_templates/STYLE-RUBRIC.md` (E5-0.2);
   the most common failure is smuggled jargon.

---

## Phase Dependency Graph

```
E5-0 (CSS → style guide/rubric → exemplars → linter → protocol + progress file)
  └── 🧑‍⚖️ Checkpoint A
       ├── E5-1 math-foundations   (2 batches)
       ├── E5-2 deep-learning      (4 batches)
       ├── E5-3 ml-fundamentals    (3 batches)
       ├── E5-4 nlp                (2 batches)
       ├── E5-5 genai              (8 batches)
       └── E5-6 coding + ml-system-design (2 batches)
             └── E5-7 sweep → enforcement flip → docs → 🧑‍⚖️ Checkpoint B
```

---

## Phase 0 — Infrastructure and Calibration (sequential, one agent per sub-phase)

### E5-0.1 Custom `eli5` admonition styling

- **Task:** Add a custom admonition style for type `eli5` to `docs/assets/stylesheets/extra.css`
  following the Material for MkDocs custom-admonition pattern (`.md-typeset .admonition.eli5` +
  `.md-typeset details.eli5`, `--md-admonition-icon--eli5` with an inline SVG icon — a
  child/balloon/crayon motif). Warm, friendly accent color distinct from the existing
  tip/info/warning palette; must look right in both color schemes
  (`[data-md-color-scheme="slate"]`). Also tag the repo state before any content lands:
  `git tag pre-eli5` on the commit preceding this one, so gate 1 has its base ref.
- **Input:** `docs/assets/stylesheets/extra.css`; Material custom-admonition docs;
  `mkdocs.yml` (verify only — `admonition` + `pymdownx.details` already enabled, `extra.css`
  already loaded; no `mkdocs.yml` change expected).
- **Output:** Modified `extra.css`; `pre-eli5` git tag.
- **Acceptance criteria:** A temporary test block renders correctly in both light and dark
  themes under `mkdocs serve` (screenshot or manual confirmation), then the test block is
  reverted; `mkdocs build --strict` passes; tag exists.
- **Dependencies:** none.

### E5-0.2 Style guide, rubric, templates, contributing docs

- **Task:** Teach the repo's style system about ELI5 blocks:
  (a) `_templates/STYLE.md` — add an "ELI5 blocks" subsection under the Mathematics rules,
  copying the Block Contract above verbatim, including the register carve-out (rule 6) stating
  the block is exempt from the Chip Huyen voice rules but everything outside it is not.
  (b) `_templates/STYLE-RUBRIC.md` — add 4 yes/no items: "Every `$$` block is covered by a
  `???+ eli5` block or a reasoned `eli5-skip` comment", "No ELI5 block contains LaTeX, symbols,
  or jargon", "No ELI5 block exceeds 12 sentences / 250 words", "No two ELI5 blocks on the page
  reuse the same analogy family".
  (c) `_templates/concept-template.md` and `_templates/question-template.md` — add one example
  ELI5 block after the sample equation, with inline instructions.
  (d) `docs/contributing.md` — document the block in the math-authoring section; mark its own
  `$$` authoring examples with `<!-- eli5-skip: authoring example -->`.
- **Input:** This plan; the four files above.
- **Output:** Four modified files.
- **Acceptance criteria:** A fresh agent given only STYLE.md and a raw math page produces
  blocks matching the contract; rubric items are mechanically checkable per page;
  `mkdocs build --strict` passes.
- **Dependencies:** E5-0.1.

### E5-0.3 Gold-standard exemplars

- **Task:** Fully convert three deliberately hard pages (~30 display equations total) and link
  them from STYLE.md as "ELI5 worked examples":
  `docs/math-foundations/calculus/derivatives-gradients.md` (limits, gradients, chain rule),
  `docs/deep-learning/neural-network-basics/backpropagation.md` (chain-rule cascade — heaviest
  page on the site), `docs/genai/llm-internals/attention-variants.md` (softmax attention).
  These set the quality bar; spend real effort on analogy freshness.
- **Input:** E5-0.1 CSS, E5-0.2 guide/rubric, the three pages.
- **Output:** Three converted pages on branch `eli5/exemplars`; STYLE.md updated with links.
- **Acceptance criteria:** All five batch gates pass (gate 3 deferred to E5-0.4 — re-run then);
  rubric all-yes per page; every equation covered or reason-skipped; no analogy family repeats
  within a page.
- **Dependencies:** E5-0.2.

### E5-0.4 Linter enforcement (`--eli5` flag)

- **Task:** Extend `scripts/lint_content.py` with an opt-in `--eli5` check group:
  - For every closing `$$` in a file: within the same `##`/`###` section, there must be a
    following `???+ eli5` block **or** an `<!-- eli5-skip: … -->` comment on the next line.
  - Clustering: one `???+ eli5` block satisfies up to the 3 most recent uncovered `$$` blocks
    in the same section.
  - Block content checks: 4-space-indented body present; ≤ 250 words; contains no `$`, `\(`, or
    backslash-LaTeX commands; title is exactly `"🧸 Explain Like I'm 5"`.
  - `eli5-skip` comments must carry a non-empty reason.
  - `--eli5` accepts optional file paths so batch agents can lint just their batch.
  - Do **not** wire `--eli5` into the default run yet — that flip is E5-7.2.
- **Input:** `scripts/lint_content.py` (match its existing CLI/check-group conventions, see how
  `--style` was added); E5-0.3 exemplars as positive fixtures.
- **Output:** Modified `scripts/lint_content.py`; self-test fixtures (follow the repo's existing
  pattern — `--self-test` flag or pytest file, whichever `check_frozen_content.py` used).
- **Acceptance criteria:** Default (no-flag) behavior unchanged; `--eli5` passes on the three
  exemplar pages and fails with precise file:line messages on a deliberately broken fixture
  (uncovered equation, jargon in block, missing skip reason); false-positive rate spot-checked
  on 10 untouched files (they should *fail* only for missing blocks, never crash).
- **Dependencies:** E5-0.3.

### E5-0.5 Batch protocol + progress file

- **Task:** Write `plans/eli5-batch-protocol.md` mirroring
  `plans/writing-style-batch-protocol.md`: branch naming (`eli5/<section>-<batch-nn>`), the
  batch prompt template (embeds the Block Contract verbatim + the batch's file list with
  equation counts), mandatory self-review against the rubric items, the five local gates,
  `last_reviewed` update, commit message format
  (`feat(eli5): add ELI5 math explainers to <section> batch <nn>`), and the progress-file
  update rule. Create `plans/eli5-progress.md` with one line per batch from the tables below,
  all unchecked.
- **Input:** This plan; `plans/writing-style-batch-protocol.md` as the model.
- **Output:** `plans/eli5-batch-protocol.md`, `plans/eli5-progress.md`.
- **Acceptance criteria:** A fresh agent given only the protocol + a file list completes a batch
  with no additional questions.
- **Dependencies:** E5-0.4.

### 🧑‍⚖️ Checkpoint A — repo owner reviews the rendered exemplar pages (both themes), the STYLE.md
### amendments, and the linter output, then approves. Feedback folds back into E5-0.2/0.3 and
### repeats until approved. **No Phase 1–6 work starts before approval.** In particular, confirm
### the open-by-default choice (`???+`): if pages with 10+ equations feel bloated, the one-word
### switch to collapsed-by-default (`???`) happens here, before 21 batches bake it in.

---

## Phases 1–6 — Content Batches

Per-batch specification (identical shape for every batch below):

- **Task:** For every file in the batch, insert ELI5 blocks per the Block Contract — locate
  every `$$` occurrence (block-style *and* single-line `$$…$$`; files marked ×0 below have
  only the latter or inline math), apply the placement/cluster/skip rules, write the blocks.
- **Input:** `plans/eli5-batch-protocol.md`, `_templates/STYLE.md` (ELI5 section), the three
  exemplar pages, the batch's file list.
- **Output:** One branch `eli5/<section>-<nn>` with the converted files + the progress-file
  update in the same commit.
- **Acceptance criteria:** All five gates in the Block Contract pass; rubric all-yes per file;
  no changes outside inserted blocks and `last_reviewed`.
- **Dependencies:** Checkpoint A. Batches are mutually independent and parallelizable.

Equation counts (`×n`) are display-equation block counts at planning time — re-derive if the
file changed. Files done in E5-0.3 appear in their home batch as "verify only."

### Phase 1 — `docs/math-foundations/` (14 files, ~97 equations) — run first as proving ground

**E5-1.1 — `eli5/math-foundations-01`** (calculus + linear algebra, 8 files, ~45 eqs)
- docs/math-foundations/calculus/computational-graphs.md ×7
- docs/math-foundations/calculus/derivatives-gradients.md — E5-0.3, verify only
- docs/math-foundations/calculus/multivariable-calculus.md ×13
- docs/math-foundations/linear-algebra/eigendecomposition.md ×3
- docs/math-foundations/linear-algebra/matrix-calculus.md ×4
- docs/math-foundations/linear-algebra/svd.md ×2
- docs/math-foundations/linear-algebra/vectors-matrices.md ×5
- docs/math-foundations/probability-statistics/probability-puzzles.md (inline math — per-concept rule)

**E5-1.2 — `eli5/math-foundations-02`** (probability + information theory, 7 files, ~52 eqs)
- docs/math-foundations/probability-statistics/bayesian-inference.md ×8
- docs/math-foundations/probability-statistics/distributions.md ×7
- docs/math-foundations/probability-statistics/estimation-theory.md ×12
- docs/math-foundations/probability-statistics/hypothesis-testing.md ×5
- docs/math-foundations/probability-statistics/probability-fundamentals.md ×6
- docs/math-foundations/information-theory/entropy-kl-divergence.md ×6
- docs/math-foundations/information-theory/information-theoretic-ml.md ×8

### Phase 2 — `docs/deep-learning/` (34 files, ~170 equations)

**E5-2.1 — `eli5/deep-learning-01`** (nn-basics + optimization, 9 files)
- docs/deep-learning/neural-network-basics/activation-functions.md ×4
- docs/deep-learning/neural-network-basics/backpropagation.md — E5-0.3, verify only
- docs/deep-learning/neural-network-basics/loss-functions.md ×4
- docs/deep-learning/neural-network-basics/perceptrons-mlps.md ×3
- docs/deep-learning/neural-network-basics/weight-initialization.md ×2
- docs/deep-learning/optimization/adam-and-beyond.md ×6
- docs/deep-learning/optimization/batch-normalization.md ×6
- docs/deep-learning/optimization/learning-rate-schedules.md ×4
- docs/deep-learning/optimization/sgd-variants.md ×6

**E5-2.2 — `eli5/deep-learning-02`** (architectures I, 8 files)
- docs/deep-learning/architectures/attention-mechanisms.md ×6
- docs/deep-learning/architectures/autoencoders-vaes.md ×9
- docs/deep-learning/architectures/cnns.md ×2
- docs/deep-learning/architectures/gans.md ×4
- docs/deep-learning/architectures/graph-neural-networks.md ×7
- docs/deep-learning/architectures/rnns-lstms-grus.md ×8
- docs/deep-learning/architectures/transformers.md ×6
- docs/deep-learning/architectures/state-space-models.md ×6

**E5-2.3 — `eli5/deep-learning-03`** (architectures II + RL + training I, 8 files)
- docs/deep-learning/architectures/neuro-symbolic-ai.md ×3
- docs/deep-learning/architectures/normalizing-flows-neural-odes.md ×11
- docs/deep-learning/reinforcement-learning/multi-armed-bandits.md ×1
- docs/deep-learning/reinforcement-learning/policy-gradient-methods.md ×5
- docs/deep-learning/reinforcement-learning/rl-fundamentals.md ×7
- docs/deep-learning/training-practices/continual-learning.md ×6
- docs/deep-learning/training-practices/knowledge-distillation.md ×4
- docs/deep-learning/training-practices/self-supervised-learning.md ×4

**E5-2.4 — `eli5/deep-learning-04`** (training II, compression, AI-for-science, 12 files)
- docs/deep-learning/training-practices/transfer-learning-theory.md ×4
- docs/deep-learning/training-practices/transfer-learning.md (inline math — per-concept rule)
- docs/deep-learning/training-practices/distributed-training.md (inline math — per-concept rule)
- docs/deep-learning/training-practices/dropout-regularization.md (inline math — per-concept rule)
- docs/deep-learning/model-compression/quantization-pipeline.md ×1
- docs/deep-learning/model-compression/pruning.md ×0
- docs/deep-learning/model-compression/compression-aware-training.md ×0
- docs/deep-learning/ai-for-science/materials-discovery.md ×3
- docs/deep-learning/ai-for-science/molecular-generation-drug-discovery.md ×2
- docs/deep-learning/ai-for-science/protein-structure-prediction.md ×3
- docs/deep-learning/ai-for-science/scientific-ml-foundations.md ×2
- docs/deep-learning/debugging-dl-models.md (inline math — per-concept rule)

### Phase 3 — `docs/ml-fundamentals/` (30 files, ~90 equations)

**E5-3.1 — `eli5/ml-fundamentals-01`** (supervised + unsupervised, 10 files)
- docs/ml-fundamentals/supervised-learning/decision-trees-random-forests.md ×1
- docs/ml-fundamentals/supervised-learning/gradient-boosting-internals.md ×3
- docs/ml-fundamentals/supervised-learning/gradient-boosting.md ×2
- docs/ml-fundamentals/supervised-learning/linear-regression.md ×2
- docs/ml-fundamentals/supervised-learning/logistic-regression.md ×3
- docs/ml-fundamentals/supervised-learning/naive-bayes.md ×4
- docs/ml-fundamentals/supervised-learning/svms.md ×3
- docs/ml-fundamentals/unsupervised-learning/anomaly-detection.md ×2
- docs/ml-fundamentals/unsupervised-learning/clustering.md ×2
- docs/ml-fundamentals/unsupervised-learning/dimensionality-reduction.md ×3

**E5-3.2 — `eli5/ml-fundamentals-02`** (metrics + features, 10 files)
- docs/ml-fundamentals/evaluation-metrics/calibration.md ×5
- docs/ml-fundamentals/evaluation-metrics/classification-metrics.md ×4
- docs/ml-fundamentals/evaluation-metrics/ranking-metrics.md ×6
- docs/ml-fundamentals/evaluation-metrics/regression-metrics.md ×3
- docs/ml-fundamentals/feature-engineering/encoding-categorical.md ×3
- docs/ml-fundamentals/feature-engineering/feature-selection.md ×2
- docs/ml-fundamentals/feature-engineering/feature-transformation.md ×4
- docs/ml-fundamentals/feature-engineering/handling-missing-data.md ×1
- docs/ml-fundamentals/bias-variance-tradeoff.md ×1
- docs/ml-fundamentals/cross-validation.md ×1

**E5-3.3 — `eli5/ml-fundamentals-03`** (cross-cutting topics, 10 files)
- docs/ml-fundamentals/active-learning-weak-supervision.md ×5
- docs/ml-fundamentals/causal-inference/causal-inference-fundamentals.md ×2
- docs/ml-fundamentals/causal-inference/uplift-modeling.md ×2
- docs/ml-fundamentals/fairness-and-bias.md ×2
- docs/ml-fundamentals/hyperparameter-tuning.md ×0
- docs/ml-fundamentals/model-explainability.md ×5
- docs/ml-fundamentals/privacy-preserving-ml.md ×3
- docs/ml-fundamentals/probabilistic-foundations.md ×6
- docs/ml-fundamentals/regularization.md ×5
- docs/ml-fundamentals/time-series-forecasting.md ×3

### Phase 4 — `docs/nlp/` (17 files, ~60 equations)

**E5-4.1 — `eli5/nlp-01`** (classical + preprocessing + evaluation, 9 files)
- docs/nlp/classical-nlp/named-entity-recognition.md ×5
- docs/nlp/classical-nlp/text-classification.md ×8
- docs/nlp/classical-nlp/tfidf-bow.md ×4
- docs/nlp/text-preprocessing/embeddings.md ×5
- docs/nlp/text-preprocessing/subword-methods.md ×4
- docs/nlp/text-preprocessing/tokenization.md ×1
- docs/nlp/evaluation/bleu-rouge.md ×5
- docs/nlp/evaluation/llm-as-judge.md ×2
- docs/nlp/evaluation/perplexity.md ×3

**E5-4.2 — `eli5/nlp-02`** (language models + fine-tuning, 8 files)
- docs/nlp/language-models/bert-family.md ×1
- docs/nlp/language-models/gpt-family.md ×1
- docs/nlp/language-models/scaling-laws.md ×3
- docs/nlp/language-models/t5-encoder-decoder.md ×1
- docs/nlp/fine-tuning/full-fine-tuning.md ×4
- docs/nlp/fine-tuning/instruction-tuning.md ×3
- docs/nlp/fine-tuning/lora-peft.md ×5
- docs/nlp/fine-tuning/rlhf-dpo.md ×5

### Phase 5 — `docs/genai/` (87 files, ~190 equations)

**E5-5.1 — `eli5/genai-01`** (llm-internals, 10 files)
- docs/genai/llm-internals/attention-variants.md — E5-0.3, verify only
- docs/genai/llm-internals/byte-level-models.md ×4
- docs/genai/llm-internals/context-windows.md ×5
- docs/genai/llm-internals/decoding-strategies.md ×8
- docs/genai/llm-internals/kv-cache.md ×4
- docs/genai/llm-internals/mechanistic-interpretability.md ×4
- docs/genai/llm-internals/mixture-of-experts.md ×4
- docs/genai/llm-internals/positional-encodings.md ×6
- docs/genai/llm-internals/test-time-training.md ×2
- docs/genai/llm-internals/tokenization-deep-dive.md ×1

**E5-5.2 — `eli5/genai-02`** (inference-optimization I, 7 files)
- docs/genai/inference-optimization/attention-engineering.md ×6
- docs/genai/inference-optimization/continuous-batching.md ×2
- docs/genai/inference-optimization/cost-optimization.md ×5
- docs/genai/inference-optimization/disaggregated-serving.md ×3
- docs/genai/inference-optimization/gpu-memory-management.md ×5
- docs/genai/inference-optimization/hardware-aware-optimization.md ×1
- docs/genai/inference-optimization/inference-hardware-landscape.md ×0

**E5-5.3 — `eli5/genai-03`** (inference-optimization II, 7 files)
- docs/genai/inference-optimization/kv-cache-optimization.md ×4
- docs/genai/inference-optimization/long-context-engineering.md ×7
- docs/genai/inference-optimization/model-parallelism.md ×3
- docs/genai/inference-optimization/prefix-caching.md ×2
- docs/genai/inference-optimization/quantization.md ×4
- docs/genai/inference-optimization/serving-frameworks.md ×2
- docs/genai/inference-optimization/speculative-decoding.md ×3

**E5-5.4 — `eli5/genai-04`** (multimodal + comparisons, 11 files)
- docs/genai/multimodal/any-to-any-generation.md ×3
- docs/genai/multimodal/diffusion-models.md ×5
- docs/genai/multimodal/flow-matching.md ×8
- docs/genai/multimodal/multimodal-rag.md ×2
- docs/genai/multimodal/speech-audio.md ×2
- docs/genai/multimodal/text-to-image.md ×2
- docs/genai/multimodal/video-generation-world-models.md ×3
- docs/genai/multimodal/video-understanding.md ×1
- docs/genai/multimodal/vision-language-models.md ×1
- docs/genai/multimodal/vla-robotics-foundation-models.md ×2
- docs/genai/comparisons/flow-matching-vs-diffusion.md ×2

**E5-5.5 — `eli5/genai-05`** (rag, 14 files)
- docs/genai/rag/advanced-rag.md ×3
- docs/genai/rag/agentic-rag.md ×0
- docs/genai/rag/cache-augmented-generation.md ×0
- docs/genai/rag/chunking-strategies.md ×2
- docs/genai/rag/conversational-rag.md ×0
- docs/genai/rag/domain-specific-rag.md ×0
- docs/genai/rag/embedding-models.md ×2
- docs/genai/rag/federated-privacy-rag.md ×1
- docs/genai/rag/rag-evaluation.md ×0
- docs/genai/rag/rag-fundamentals.md ×1
- docs/genai/rag/reranking.md ×2
- docs/genai/rag/retrieval-strategies.md ×3
- docs/genai/rag/streaming-real-time-rag.md ×1
- docs/genai/rag/vector-databases.md ×2

**E5-5.6 — `eli5/genai-06`** (reasoning + post-training + pretraining, 12 files)
- docs/genai/reasoning/process-reward-models.md ×3
- docs/genai/reasoning/reasoning-distillation.md ×1
- docs/genai/reasoning/reasoning-rl.md ×4
- docs/genai/reasoning/reward-modeling-deep-dive.md ×4
- docs/genai/reasoning/test-time-compute.md ×1
- docs/genai/post-training/model-merging.md ×4
- docs/genai/post-training/post-training-pipeline.md ×0
- docs/genai/post-training/preference-optimization-advanced.md ×4
- docs/genai/pretraining/data-curation.md ×2
- docs/genai/pretraining/pretraining-objectives.md ×1
- docs/genai/pretraining/training-dynamics.md ×5
- docs/genai/pretraining/training-infrastructure.md ×2

**E5-5.7 — `eli5/genai-07`** (evaluation + guardrails, 12 files)
- docs/genai/evaluation/agent-evaluation.md ×4
- docs/genai/evaluation/benchmark-contamination.md ×1
- docs/genai/evaluation/benchmarks.md ×1
- docs/genai/evaluation/dynamic-evaluation.md ×3
- docs/genai/evaluation/human-evaluation.md ×2
- docs/genai/evaluation/llm-evaluation-frameworks.md ×2
- docs/genai/guardrails-safety/alignment-techniques.md ×3
- docs/genai/guardrails-safety/bias-fairness.md ×2
- docs/genai/guardrails-safety/content-filtering.md ×1
- docs/genai/guardrails-safety/copyright-data-governance.md ×0
- docs/genai/guardrails-safety/hallucination-detection.md ×2
- docs/genai/guardrails-safety/red-teaming.md ×0

**E5-5.8 — `eli5/genai-08`** (production + prompting + agents + synthetic-data, 12 files)
- docs/genai/production-patterns/agentic-rag-production.md ×2
- docs/genai/production-patterns/caching-strategies.md ×2
- docs/genai/production-patterns/model-routing.md ×1
- docs/genai/production-patterns/streaming-architecture.md ×2
- docs/genai/production-patterns/structured-output.md ×1
- docs/genai/prompt-engineering/chain-of-thought.md ×2
- docs/genai/prompt-engineering/few-shot-prompting.md ×2
- docs/genai/prompt-engineering/prompting-techniques.md ×1
- docs/genai/prompt-engineering/prompt-security.md ×1
- docs/genai/agentic-systems/coding-agents.md ×1
- docs/genai/agentic-systems/computer-use-agents.md ×1
- docs/genai/synthetic-data/llm-data-labeling.md ×0

### Phase 6 — `docs/coding/` + `docs/ml-system-design/` (26 files, ~45 equations)

**E5-6.1 — `eli5/coding-01`** (16 files)
- docs/coding/genai-from-scratch/beam-search.md ×2
- docs/coding/genai-from-scratch/bpe-tokenizer.md ×1
- docs/coding/genai-from-scratch/byte-level-encoder.md ×1
- docs/coding/genai-from-scratch/contrastive-embeddings.md ×1
- docs/coding/genai-from-scratch/diffusion-sampler.md ×3
- docs/coding/genai-from-scratch/dpo-grpo-loss.md ×3
- docs/coding/genai-from-scratch/flow-matching-sampler.md ×2
- docs/coding/genai-from-scratch/kv-cache.md ×4
- docs/coding/genai-from-scratch/lora-layer.md ×2
- docs/coding/genai-from-scratch/moe-router.md ×2
- docs/coding/genai-from-scratch/process-reward-model.md ×1
- docs/coding/genai-from-scratch/rope-encoding.md ×5
- docs/coding/genai-from-scratch/sampling-strategies.md ×2
- docs/coding/genai-from-scratch/speculative-decoding.md ×3
- docs/coding/genai-from-scratch/vector-search.md ×1
- docs/coding/implement-from-scratch/pca.md ×0

**E5-6.2 — `eli5/ml-system-design-01`** (10 files)
- docs/ml-system-design/framework/advanced-experimentation.md ×3
- docs/ml-system-design/framework/ml-experimentation-deep-dive.md ×0
- docs/ml-system-design/recommendation-systems/bandits-and-exploration.md ×3
- docs/ml-system-design/recommendation-systems/cold-start-strategies.md ×0
- docs/ml-system-design/recommendation-systems/collaborative-filtering-at-scale.md ×2
- docs/ml-system-design/recommendation-systems/content-based-recommendations.md ×1
- docs/ml-system-design/recommendation-systems/feed-ranking.md ×0
- docs/ml-system-design/recommendation-systems/multi-objective-ranking.md ×0
- docs/ml-system-design/recommendation-systems/sequential-recommendations.md ×0
- docs/ml-system-design/recommendation-systems/two-tower-models.md ×1

---

## Phase 7 — Sweep, Enforcement, Docs (sequential, after Phases 1–6)

### E5-7.1 Inline-math and stragglers sweep

- **Task:** Re-run discovery across all of `docs/`:
  `grep -rlE '\$\$|\\\\frac|\\\\sum|\\\\log|\\\\sqrt|\\\\mathbb' docs --include='*.md'`.
  Diff against the union of all Phase 0–6 file lists. For every page found only via inline math,
  apply the per-concept-section rule where the math is load-bearing (a formula the reader must
  understand, not a passing symbol) — expect a small tail in interview-prep, study-plans, and
  career pages. Also catch pages added to the site *while* this plan executed (compare
  `git log --diff-filter=A --since=<pre-eli5 tag date> -- docs` against the batch lists).
- **Input:** All batch file lists; `plans/eli5-progress.md`.
- **Output:** One branch `eli5/sweep-01` with the tail conversions; a short findings note
  appended to `plans/eli5-progress.md` listing every swept page and every page judged
  not-load-bearing (with one-line reasons).
- **Acceptance criteria:** All five gates pass; the findings note accounts for every file in
  the discovery diff.
- **Dependencies:** All Phase 1–6 batches merged.

### E5-7.2 Flip enforcement on

- **Task:** Promote `--eli5` from opt-in to default in `scripts/lint_content.py`, mirroring how
  `--style` was promoted in writing-style sub-phase 6.2. Update every call site: check
  `.github/workflows/`, `CONTRIBUTING.md`, `docs/contributing.md`, and the batch protocols for
  documented linter invocations.
- **Input:** E5-7.1 complete; `scripts/lint_content.py`.
- **Output:** Modified linter + updated call-site docs/workflows.
- **Acceptance criteria:** Full-site `python scripts/lint_content.py` (default run) exits 0 on
  main; CI green if a workflow runs the linter.
- **Dependencies:** E5-7.1.

### E5-7.3 Reader-facing docs and housekeeping

- **Task:** (a) `docs/how-to-use.md` — one short paragraph: every equation now has a
  collapsible "Explain Like I'm 5" box; collapse it if you don't need it. (b)
  `docs/resources/whats-new.md` + `CHANGELOG.md` — entry describing the feature. (c) Mark this
  plan complete in `plans/eli5-progress.md`.
- **Input:** E5-7.2 complete.
- **Output:** Three modified files + progress file.
- **Acceptance criteria:** `mkdocs build --strict` passes; entries match the repo's existing
  what's-new/changelog format.
- **Dependencies:** E5-7.2.

### 🧑‍⚖️ Checkpoint B — repo owner spot-reads 2 pages per section (both themes, including one
### 10+-equation page) and signs off. Analogy-variety complaints route back as a fix batch
### (`eli5/fixes-01`) before the plan is closed.

---

## Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Agents alter equations or prose while inserting blocks | `check_frozen_content.py --base pre-eli5` hard gate in every batch; "no changes outside inserted blocks" acceptance criterion |
| Jargon smuggled into "simple" explanations | Linter bans `$`/LaTeX in blocks; rubric item; exemplars set the bar; Checkpoint B spot-read |
| Robotic sameness (every block starts "Imagine a hill…") | Contract rule 5 (no repeated analogy family per page, no stock openers); rubric item; Checkpoint B routes complaints to a fix batch |
| Page bloat on equation-heavy pages (10+ open boxes) | Cluster rule caps block count; 90-word cap; Checkpoint A explicitly decides open-vs-collapsed default before rollout |
| ELI5 register leaks into surrounding practitioner prose | STYLE.md carve-out is scoped to block bodies only; `--style` lint still runs on every batch |
| Blocks conflict with `--style` equation-prose check (rule: `$$` followed by prose line) | E5-0.4 verifies the two check groups pass together on the exemplars; block insertion goes *after* the existing post-equation prose line, never between `$$` and prose |
| Coverage gaps (inline-math pages, pages added mid-plan) | E5-7.1 sweep with an accounted-for discovery diff; enforcement flip in E5-7.2 keeps future pages compliant |
| Style drift across 21 parallel batches | Single Block Contract embedded verbatim in every batch prompt; three exemplars; per-batch rubric |

---

## Definition of Done

1. Every display equation on the site is covered by a `???+ eli5` block or an explicit,
   reasoned `eli5-skip` comment; the default `lint_content.py` run enforces this.
2. Every block passes the contract (2–5 sentences, ≤ 250 words, zero notation/jargon, fresh
   analogy, correct marker/title/indentation).
3. `check_frozen_content.py --base pre-eli5` confirms zero equation/code/link changes across
   the whole plan.
4. STYLE.md, the rubric, templates, and contributing docs teach the pattern so future pages
   ship with it.
5. `mkdocs build --strict` and the full default linter pass on `main`; Checkpoints A and B
   signed off.
