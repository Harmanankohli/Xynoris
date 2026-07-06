# Writing Style Unification Plan — "Chip Huyen Voice" Across All Articles

> **Goal:** Rewrite the prose of every content article under `docs/` to match the writing style of
> Chip Huyen's blog, while preserving the site's reference structure, all mathematics, diagrams, code,
> and metadata. Two source articles define the style:
>
> - [Building A Generative AI Platform](https://huyenchip.com/2024/07/25/genai-platform.html) (2024-07)
>   — canonical for **architecture/systems prose**: progressive buildup, trade-off framing, voice.
> - [Generation Configurations: Temperature, Top-K, and Top-P](https://huyenchip.com/2024/01/16/sampling.html) (2024-01)
>   — canonical for **mathematical writing**: how equations, notation, and probability intuition are
>   handled. Every math rule below is derived from observed practice in this article, not extrapolation.
>
> **Scope:** ~525 content articles across 13 sections (`docs/`), 179 of which contain LaTeX math.
> **Non-goals:** Restructuring the section skeleton (TL;DR / Intuition / How It Works / Interview Angle),
> changing technical claims, adding or removing topics, touching `site/`, `overrides/`, or `assets/`.

---

## How to Use This Document

The plan has **6 phases** with numbered sub-phases. Each sub-phase is a self-contained task for a coding
agent, specified as:

- **Task** — what to do
- **Input** — files/context the agent needs
- **Output** — files the agent must produce or modify
- **Acceptance criteria** — how to verify completion
- **Dependencies** — sub-phases that must finish first

Phases 1–3 are sequential and include a **human review checkpoint** (marked 🧑‍⚖️). Phase 4's rewrite
waves can run in parallel once Phase 3 is approved. Every rewrite sub-phase works on its own git branch
and lands as a reviewable PR.

---

## The Target Style (distilled — embed this in every rewrite prompt)

These rules are the contract. Phase 1 turns them into a full style guide; they are summarized here so
the plan is self-contained.

### Voice and tone
1. **Conversational formality.** Contractions are fine ("it's", "you'll"). Direct second-person address
   for advice ("you can mitigate this with…"), third person for description ("A router typically
   consists of…"). Knowledgeable but never patronizing.
2. **Active voice, present tense** by default.
3. **Opinions are stated, then justified.** "Semantic caching's value is more dubious — here's why."
   Never unexplained hedging; strategic hedging is fine ("It's unclear whether…", "My guess is…") when
   the evidence genuinely runs out.
4. **Sentence length varies deliberately.** Short declarative sentences carry the key claims
   ("Guardrails protect not just your users but also you."); longer sentences carry the mechanics.

### Explanation technique
5. **Progressive complexity.** Start from the simplest version of the idea, add one layer at a time.
   Name the pattern before the acronym: "…a pattern known as retrieval-augmented generation (RAG)."
6. **Analogies ground abstractions**, stated as equivalences: "Context construction for foundation
   models is equivalent to feature engineering for classical ML models. They serve the same purpose."
7. **Concrete before abstract.** Introduce a mechanism with a real scenario or worked mini-example,
   then generalize.
8. **Bracketed terminology clarifications** inline: "term-based retrieval (also called lexical or
   keyword retrieval)".
9. **Trade-offs get explicit framing**: name the trade-off ("Reliability vs. latency"), present both
   sides fairly, then weigh in with a recommendation and the reason.

### Mathematics (modeled on the sampling article)

The sampling article repeats one pedagogical scaffold for temperature, top-k, and top-p alike:
**intuitive motivation → conceptual explanation in prose → the formalism → a numeric example →
(existing) visualization → practical implications.** Math-heavy sections of our articles should read
the same way. Reorder surrounding prose to achieve this if needed; never reorder or alter the
equations themselves. The numbered rules:

10. **Plain-English intuition immediately before every display equation.** A purpose sentence
    precedes the formalism — Huyen: "To convert logits to probabilities, a softmax layer is often
    used." The reader should be able to predict roughly what the equation will say before seeing it.
11. **One plain-terms sentence immediately after every display equation** stating what it means
    operationally. Vary the framing — the identical stock sentence on every equation is a rubric
    failure.
12. **Every symbol defined at first use — preferably in prose *before* the equation.** Huyen's
    pattern: "Let's say the model has a vocabulary of N and the logit vector is
    $[x_1, x_2, \ldots, x_N]$. The probability for the $i$-th token, $p_i$, is computed as follows."
    The reader meets every symbol with an antecedent before it appears in a formula; a compact
    symbol list under the equation is the fallback when prose setup would be unwieldy.
13. **Equations are frozen content.** The LaTeX inside `$…$` and `$$…$$` must not change — not even
    whitespace normalization — unless it is verifiably wrong (which is a separate bug report, not a
    style edit). Newly written numeric examples (rule 14) use plain text or code spans for numbers,
    exactly as the sampling article does (`[0.12, 0.88]`), never new LaTeX — so the frozen check
    stays strict: no inline-math additions either.
14. **A worked numeric example after each load-bearing equation, showing what the formula *does* —
    across parameter values where relevant.** Model example from the source: "Imagine a model with
    only two possible outputs: A and B. The logits are `[1, 3]`. Without temperature (temperature
    = 1), the softmax probabilities are `[0.12, 0.88]` — the model picks B 88% of the time. With
    temperature = 0.5, the probabilities become `[0.02, 0.98]`." 2–5 lines, real numbers, where one
    fits naturally.
15. **Parenthetical math asides and prose-to-math balance.** Resolve small confusions inline without
    breaking flow — "(log(1) = 0, and log of all positive values less than 1 is negative)" — rather
    than with footnotes or extra subsections. Keep prose-to-math around 70/30: equations are
    supporting evidence, not primary content, and a wall of consecutive display equations with no
    connective prose is a rubric failure.

### What is NOT prose (never rewrite, byte-preserve)
- YAML frontmatter, tags, `last_reviewed`
- Mermaid blocks, code blocks, tables' data cells (header/caption prose may be polished)
- Admonition **syntax** (`!!! tip "…"`) — the body text inside is prose and in scope
- Internal/external links (targets must not change; link text may be polished)
- LaTeX math (rule 13)

---

## Phase 1 — Codify the Style

### 1.1 Write the canonical style guide

- **Task:** Produce `docs/_style/STYLE.md` (or `_templates/STYLE.md` — keep it out of the rendered nav
  via `.pages` if placed under `docs/`). Expand the distilled rules above into a full guide with, for
  each rule: the rule, a ❌ before / ✅ after pair taken from *actual current repo articles*, and a
  one-line rationale. Include a dedicated **Math section** (rules 10–15) with a worked before/after
  using a real equation from `docs/math-foundations/`, modeled on the sampling article's
  temperature walkthrough (scaffold, prose-first notation, numeric example). Include a **"do not touch" list** (frozen
  content classes above) and a **per-page-type note** for the 6 content types: concept pages, math
  pages, system-design pages, coding/from-scratch pages, company guides, mock interviews / study plans
  (the latter two need only light-touch prose polish).
- **Input:** This plan; both source articles (https://huyenchip.com/2024/07/25/genai-platform.html
  for systems prose, https://huyenchip.com/2024/01/16/sampling.html for math writing); 6 sample
  articles, one
  per content type (suggested: `docs/genai/agentic-systems/memory-architectures.md`,
  `docs/math-foundations/probability-statistics/bayesian-inference.md`,
  `docs/ml-system-design/framework/` (any), `docs/coding/genai-from-scratch/vector-search.md`,
  `docs/company-guides/` (any), `docs/ml-system-design/mock-interviews/45-min-rag-system.md`).
- **Output:** `_templates/STYLE.md` (~2–4 pages).
- **Acceptance criteria:** Every rule has a repo-sourced before/after example; math section present;
  frozen-content list present; a second agent given only STYLE.md and a raw article produces a rewrite
  that a reviewer can match to the rules.
- **Dependencies:** none.

### 1.2 Write the reviewer rubric

- **Task:** Produce `_templates/STYLE-RUBRIC.md`: a 10–15 item yes/no checklist a reviewing agent runs
  per rewritten article (e.g., "Every `$$` block has a plain-English sentence before AND after it",
  "No passive-voice sentence in the TL;DR", "All equations byte-identical to original", "At least one
  explicit trade-off framing where the article compares alternatives").
- **Input:** 1.1 output.
- **Output:** `_templates/STYLE-RUBRIC.md`.
- **Acceptance criteria:** Every checklist item is mechanically checkable by reading a single article
  (no cross-article judgment); math-freeze item references the Phase 2.1 script.
- **Dependencies:** 1.1.

### 🧑‍⚖️ Checkpoint A — repo owner reviews and approves STYLE.md + rubric before anything is rewritten.

---

## Phase 2 — Tooling and Safety Rails

### 2.1 Frozen-content verifier script

- **Task:** Write `scripts/check_frozen_content.py`. Given `--base <git-ref>` and a list of changed
  `.md` files, it extracts and compares, per file: (a) all `$$…$$` and `$…$` spans — exact equality,
  no additions, removals, or edits (numeric examples use code spans, not LaTeX; see rule 13);
  (b) all fenced code blocks, (c) all mermaid blocks, (d) YAML frontmatter, (e) the multiset of link
  targets. Exits 1 with a precise diff report naming the offending span. Add a
  `--allow-frontmatter-field last_reviewed` escape hatch.
- **Input:** repo; `scripts/lint_content.py` for conventions (pure Python + PyYAML, same CLI style).
- **Output:** `scripts/check_frozen_content.py` + a pytest-style self-test or `--self-test` flag with
  fixture strings.
- **Acceptance criteria:** Self-test passes; running it against a deliberately math-mutated file fails
  with the offending span printed; running against a prose-only change passes.
- **Dependencies:** none (parallel with 1.x).

### 2.2 Style-lint additions

- **Task:** Extend `scripts/lint_content.py` (new check group, opt-in flag `--style`) with the cheap
  mechanical style checks: display equation not immediately preceded/followed by a prose line; body
  prose containing banned boilerplate phrases (build the list in 1.1, e.g. "In this article we will",
  "It is important to note that", "delve"); TL;DR longer than 6 sentences.
- **Input:** 1.1, existing linter.
- **Output:** Modified `scripts/lint_content.py`.
- **Acceptance criteria:** `python scripts/lint_content.py` (no flag) behavior unchanged; `--style`
  runs and reports on current corpus without crashing; false-positive rate spot-checked on 10 files.
- **Dependencies:** 1.1.

### 2.3 Rewrite batch protocol document

- **Task:** Write `plans/writing-style-batch-protocol.md`: the exact per-batch procedure every Phase 4
  agent follows. Contents: branch naming (`style/<section>-<batch-nn>`); batch size (8–12 articles);
  the rewrite prompt template (embeds STYLE.md verbatim + the article's content type); mandatory
  self-review against STYLE-RUBRIC.md; mandatory local gate
  (`python scripts/check_frozen_content.py --base main <files>` +
  `python scripts/lint_content.py --style` + `mkdocs build --strict`); update `last_reviewed` to the
  current month; commit message format; PR description template listing rubric results per file.
- **Input:** 1.1, 1.2, 2.1, 2.2.
- **Output:** `plans/writing-style-batch-protocol.md`.
- **Acceptance criteria:** A fresh agent given only this document + a file list completes a batch with
  no additional questions.
- **Dependencies:** 1.1, 1.2, 2.1, 2.2.

---

## Phase 3 — Calibration on Golden Exemplars

### 3.1 Rewrite 6 exemplar articles (one per content type)

- **Task:** Apply the batch protocol to the 6 sample articles from 1.1. These become the permanent
  reference rewrites; link them from STYLE.md as "worked examples".
- **Input:** STYLE.md, rubric, protocol, the 6 articles.
- **Output:** 6 rewritten articles on branch `style/exemplars`; STYLE.md updated with links.
- **Acceptance criteria:** All gates in 2.3 pass; rubric all-yes for each; the math exemplar
  (`bayesian-inference.md`) demonstrates rules 10–15 on at least 5 equations — full scaffold on at
  least 2 concepts, numeric examples included — with equations byte-identical.
- **Dependencies:** 2.3.

### 🧑‍⚖️ Checkpoint B — repo owner reads all 6 exemplars. Feedback is folded back into STYLE.md and the
### rubric (sub-phase 3.2, repeat until approved). **No Phase 4 work starts before approval.**

### 3.2 Fold feedback into the style guide

- **Task:** Apply Checkpoint B feedback to STYLE.md, STYLE-RUBRIC.md, and the exemplars; re-run gates.
- **Output:** Updated guide/rubric/exemplars; merge `style/exemplars` to `main`.
- **Dependencies:** 3.1 + human feedback.

---

## Phase 4 — Rewrite Waves

Each sub-phase below is a **wave** covering one section, split internally into batches of 8–12 articles
per the protocol. Waves are independent and parallelizable; suggested order puts math-heavy and
flagship content first while attention on quality is highest. Article counts from July 2026.

| Wave | Section | Articles | Notes |
|---|---|---|---|
| 4.1 | `docs/math-foundations/` | 16 | Math-densest; do first as the proving ground for rules 10–15 |
| 4.2 | `docs/genai/` | 112 | Flagship section; closest in subject to the source article |
| 4.3 | `docs/ml-system-design/` | 140 | Largest; trade-off framing (rule 9) is the dominant transform |
| 4.4 | `docs/deep-learning/` + `docs/nlp/` | 53 | Heavy math overlap with 4.1 conventions |
| 4.5 | `docs/ml-fundamentals/` | 40 | Concept pages; analogy-first transforms |
| 4.6 | `docs/coding/` | 93 | Prose around code only; code blocks frozen |
| 4.7 | `docs/company-guides/` + `docs/behavioral/` + `docs/career/` | 44 | Light touch: voice/tone only |
| 4.8 | `docs/study-plans/`, `docs/interview-prep/`, `docs/resources/`, top-level `docs/*.md` | ~32 | Lightest touch; skip pure link-lists and `rapid-fire-questions.md` answer text style-polish only |

Per-wave specification (identical shape for 4.1–4.8):

- **Task:** For every article in the section, apply the batch protocol (2.3). Math-bearing articles
  (detect via `$$`) additionally get rules 10–15 applied to every display equation.
- **Input:** `_templates/STYLE.md`, `_templates/STYLE-RUBRIC.md`,
  `plans/writing-style-batch-protocol.md`, exemplar for the matching content type, the batch's files.
- **Output:** One PR per batch, branch `style/<section>-<nn>`, protocol-compliant description.
- **Acceptance criteria (per batch):** `check_frozen_content.py` clean; `lint_content.py --style`
  clean for the batch's files; `mkdocs build --strict` passes; rubric table in PR description with
  all-yes per file; word count of each article within ±25% of original (style transfer, not expansion
  or summarization).
- **Dependencies:** 3.2. (4.4 additionally benefits from 4.1 being merged, but is not blocked.)

Progress tracking: add a checklist file `plans/writing-style-progress.md` (one line per batch:
`- [ ] style/genai-03 — 10 files — PR #NNN`) that each batch agent updates in its PR.

---

## Phase 5 — Corpus-Level Verification

### 5.1 Full-repo mechanical gate

- **Task:** On a branch with all waves merged: run `python scripts/lint_content.py --style`,
  `python scripts/check_frozen_content.py --base <pre-plan-tag>` across all of `docs/`, and
  `mkdocs build --strict`. Tag the pre-plan commit as `pre-style-rewrite` in sub-phase 4.1's first PR
  so this comparison is possible.
- **Output:** A report appended to `plans/writing-style-progress.md`; fixes for any failures.
- **Acceptance criteria:** All three gates exit 0.
- **Dependencies:** all of Phase 4.

### 5.2 Cross-article consistency audit

- **Task:** Sample 3 articles per section (random, seeded) and review as a set for: consistent analogy
  register, consistent equation-framing phrasing (not the *identical* stock sentence everywhere —
  flag "In plain terms:" appearing verbatim on >70% of equations as robotic), consistent handling of
  trade-off sections. File findings as a fix batch.
- **Output:** Audit notes + one cleanup PR if needed.
- **Acceptance criteria:** Audit notes list per-finding file:line; cleanup PR passes 2.3 gates.
- **Dependencies:** 5.1.

### 🧑‍⚖️ Checkpoint C — repo owner spot-reads the audit sample; sign-off closes the phase.

---

## Phase 6 — Lock It In for Future Content

### 6.1 Update templates

- **Task:** Rewrite the four files in `_templates/` (`concept-template.md`, `question-template.md`,
  `system-design-template.md`, `company-guide-template.md`) so their placeholder prose and inline
  instructions *demonstrate* the style (e.g., the Key Equations section instructs: intuition sentence →
  equation → plain-terms sentence → symbols → numeric mini-example).
- **Acceptance criteria:** Templates reference STYLE.md; placeholder text passes the rubric.
- **Dependencies:** 3.2 (not Phase 4/5).

### 6.2 Update CONTRIBUTING.md and CI

- **Task:** Add a "Writing style" section to `CONTRIBUTING.md` linking STYLE.md and the exemplars.
  Promote `lint_content.py --style` from opt-in to default, and add `check_frozen_content.py` guidance
  for content-editing PRs. Wire both into the existing CI workflow if one runs the linter.
- **Acceptance criteria:** CI green on main after the switch; CONTRIBUTING renders correctly.
- **Dependencies:** 5.1 (style lint must be corpus-clean before it becomes a default gate).

---

## Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Agents "improve" math while rewriting prose | Rule 13 + `check_frozen_content.py` hard gate in every batch |
| Style drift across 50+ parallel batches | Single STYLE.md source of truth embedded in every prompt; exemplars; 5.2 audit |
| Robotic sameness (every equation gets the same stock sentence) | Rubric + 5.2 explicitly checks phrasing variety |
| Content bloat or silent summarization | ±25% word-count acceptance bound per article |
| Broken links/anchors from heading rewording | Keep `##`-level headings stable (protocol rule); `lint_content.py` link check + `mkdocs build --strict` |
| Huge review burden on owner | Only 3 human checkpoints (A, B, C); batch PRs carry rubric tables so review is sampling, not line-by-line |
