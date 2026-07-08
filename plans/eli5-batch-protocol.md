# ELI5 Math Explainers — Batch Protocol

This document specifies the exact procedure every Phase 1–6 agent follows to add ELI5
explainer blocks to a batch of articles. A fresh agent given this document + a file list
must complete a batch with no additional questions.

---

## 1. Branch Naming

```
eli5/<section>-<batch-nn>
```

Examples: `eli5/math-foundations-01`, `eli5/genai-03`, `eli5/ml-system-design-01`.

Each batch gets its own branch. One branch may contain multiple commits but only one batch.
Never mix files from different batches on the same branch.

---

## 2. Batch Size

**8–14 files** per batch (matching the plan's pre-grouped file lists in
`plans/eli5-math-explainers-plan.md`). If a section's remaining files are fewer than 8,
they form the final batch.

---

## 3. ELI5 Block Contract (embed this as your prompt)

### Exact format

Immediately **after** the plain-terms sentence that follows a display equation (and after
the worked numeric example, if present), insert:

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
4. **Structure:** concrete scene first (toys, cookies, hills, guessing games, sorting socks…),
   then map the scene onto what the formula does, then one sentence on why anyone bothers.
5. **Vary the imagery.** Never reuse the same analogy family (e.g. "hill") more than once per
   page. No stock openers — do not begin every block with "Imagine…".
6. **Register carve-out:** ELI5 blocks are deliberately *below* the site's Chip Huyen voice —
   simpler words, shorter sentences, second person throughout. Everything *outside* the block
   stays in the established voice.
7. **Indentation:** body indented 4 spaces under the marker, per `pymdownx.details`.

### Placement and clustering rules

- **Default:** one ELI5 block per display (`$$`) equation, placed after the equation's
  operational-meaning sentence and numeric example, before the next heading.
- **Clusters:** up to **3 consecutive, closely related** equations in the same `###` subsection
  (e.g. a definition and its expanded/vectorized form) may share **one** block placed after the
  last equation in the cluster. The block must touch every equation it covers.
- **Opt-out:** an equation that is pure notation restatement may be skipped with an HTML comment
  on the line directly after its closing `$$`:
  `<!-- eli5-skip: notation restatement of previous equation -->`. Use sparingly; the reason is
  mandatory.
- **Inline-math-only sections:** pages/sections with no `$$` but with a load-bearing inline
  formula get **one block per concept section**.
- Never place a block inside a table, list item, code fence, or another admonition.
- Never modify, move, or reorder anything else — equations, prose, code, quizzes, links,
  frontmatter (except `last_reviewed`, updated to the current month per repo convention).

---

## 4. Mandatory Local Gates

Before committing, run **all four** gates. The batch must pass all four.

### 4.1 Frozen content check

```bash
python scripts/check_frozen_content.py --base pre-eli5 --allow-frontmatter-field last_reviewed <batch-files>
```

Must exit 0. If it fails, revert any changes to frozen content classes and recheck.

### 4.2 Style lint

```bash
python scripts/lint_content.py --style
```

Must exit 0 for the batch's files. If it flags issues in the modified files, fix them.
Pre-existing issues in other files are out of scope — ignore them.

### 4.3 ELI5 lint

```bash
python scripts/lint_content.py --eli5 <batch-files>
```

Must exit 0.

### 4.4 MkDocs build

```bash
mkdocs build --strict
```

Must exit 0. A `--strict` failure means broken links, missing files, or other site errors.
Fix any issues introduced by the changes.

---

## 5. Frozen Content — Do Not Touch

| Class | Rule |
|---|---|
| **YAML frontmatter** | Only `last_reviewed` may be updated (to current month: `YYYY-MM`). Do not change `title`, `tags`, or any other field. |
| **LaTeX math** | All `$…$` and `$$…$$` spans — not even whitespace normalization. |
| **Fenced code blocks** | ```` ``` ```` content, including language tag, indentation, comments. |
| **Mermaid blocks** | ` ```mermaid ` → ` ``` ` content. |
| **Link targets** | URLs and relative paths in `[text](target)`. Link text may be polished. |
| **Table data cells** | Cell contents preserved. Header and caption prose may be polished. |
| **Admonition syntax** | `!!! type "title"` preserved. Body text inside is in scope. |
| **HTML/div blocks** | `<div class="quiz">` etc. preserved. |
| **Images** | `![alt](path)` paths preserved. Alt text may be polished. |
| **Headings** | All `#`/`##`/`###` heading text — anchors are generated from every heading level. |

---

## 6. Update `last_reviewed`

Set `last_reviewed` in the YAML frontmatter of every modified file to the current month:

```yaml
last_reviewed: YYYY-MM
```

This is the **only** frontmatter field that may change.

---

## 7. Commit Message Format

```
feat(eli5): add ELI5 math explainers to <section> batch <nn> — <file-count> files

Add ELI5 blocks to the following files:
- path/to/file-1.md
- path/to/file-2.md
...
```

Use conventional commit format. The body lists every file in the batch. Example:

```
feat(eli5): add ELI5 math explainers to math-foundations batch 01 — 8 files

Add ELI5 blocks to the following files:
- docs/math-foundations/calculus/computational-graphs.md
- docs/math-foundations/calculus/multivariable-calculus.md
- docs/math-foundations/linear-algebra/eigendecomposition.md
- docs/math-foundations/linear-algebra/matrix-calculus.md
- docs/math-foundations/linear-algebra/svd.md
- docs/math-foundations/linear-algebra/vectors-matrices.md
- docs/math-foundations/probability-statistics/probability-puzzles.md
- docs/math-foundations/probability-statistics/probability-fundamentals.md
```

---

## 8. Self-Review Against Rubric

After adding blocks to every file in the batch, check every item in
`_templates/STYLE-RUBRIC.md` items 17–20. Each item must pass (✅) for every modified file:

| # | Item |
|---|---|
| 17 | Every `$$` block is covered by a `???+ eli5` block or a reasoned `eli5-skip` comment |
| 18 | No ELI5 block contains LaTeX, symbols, or jargon |
| 19 | No ELI5 block exceeds 12 sentences / 250 words |
| 20 | No two ELI5 blocks on the page reuse the same analogy family |

Record results in the PR description table (see §9).

---

## 9. PR Description Template

The PR description must include:

```markdown
## ELI5 Math Explainers — <section> batch <nn>

### Files

<list of files in the batch>

### Rubric (items 17–20)

| File | 17 | 18 | 19 | 20 |
|------|----|----|----|----|
| file-1.md | ✅ | ✅ | ✅ | ✅ |
| file-2.md | ✅ | ✅ | ✅ | ✅ |

### Gates

- [ ] `python scripts/check_frozen_content.py --base pre-eli5 --allow-frontmatter-field last_reviewed <files>` — clean
- [ ] `python scripts/lint_content.py --style` — clean for batch files
- [ ] `python scripts/lint_content.py --eli5 <files>` — clean
- [ ] `mkdocs build --strict` — passes

All cells ✅ — ready for review.
```

---

## 10. Progress Tracking

After creating the PR (or committing to main for direct-land batches), update
`plans/eli5-progress.md` by changing the batch's checkbox from `[ ]` to `[x]` and appending
the PR number or commit hash.

---

## 11. Exemplar Reference Pages

These three pages set the quality bar. Study their ELI5 blocks before writing your own:

- `docs/math-foundations/calculus/derivatives-gradients.md` — limits, gradients, chain rule
- `docs/deep-learning/neural-network-basics/backpropagation.md` — chain-rule cascade
- `docs/genai/llm-internals/attention-variants.md` — softmax attention
