# Writing Style Rewrite — Batch Protocol

This document specifies the exact procedure every Phase 4 agent follows to rewrite a batch
of articles. A fresh agent given this document + a file list must complete a batch with no
additional questions.

---

## 1. Branch Naming

```
style/<section>-<batch-nn>
```

Examples: `style/math-foundations-01`, `style/genai-03`, `style/ml-system-design-07`.

Each batch gets its own branch. One branch may contain multiple commits but only one batch.
Never mix files from different batches on the same branch.

---

## 2. Batch Size

**8–12 articles** per batch. If the section's remaining articles are fewer than 8, they form
the final batch.

---

## 3. Rewrite Prompt Template

For every article in the batch, apply the following procedure:

### 3.1 Read

Read the article's full content. Identify the content type (see §3.3).

### 3.2 Rewrite

Keeping **frozen content unchanged** (see §5), rewrite all prose to match `_templates/STYLE.md`.
Embed the rules as your constraints:

1. **Voice and tone** (rules 1–4): conversational formality, active voice/present tense,
   opinions stated then justified, deliberate sentence-length variation.
2. **Explanation technique** (rules 5–9): progressive complexity, analogies, concrete before
   abstract, bracketed terminology clarifications, explicit trade-off framing.
3. **Mathematics** (rules 10–15): intuition before every `$$`, plain-terms sentence after,
   every symbol defined (preferably in prose before the equation), equations byte-identical, worked
   numeric example after load-bearing equations (plain text/code spans, no new LaTeX), parenthetical
   asides, ~70/30 prose-to-math balance.
4. **TL;DR** ≤ 6 sentences, lead with the key claim, no passive voice.
5. **Per-page-type notes**: follow the guidance in STYLE.md for the specific content type.

### 3.3 Content Type Detection

| Content type | Detected by |
|---|---|
| Concept page | File under `docs/genai/`, `docs/deep-learning/`, `docs/nlp/`, `docs/ml-fundamentals/` |
| Math page | File under `docs/math-foundations/` |
| System-design page | File under `docs/ml-system-design/framework/` |
| Coding / from-scratch | File under `docs/coding/` |
| Company guide | File under `docs/company-guides/` |
| Mock interview / study plan | File under `docs/*/mock-interviews/`, `docs/study-plans/`, `docs/interview-prep/` |

### 3.4 Self-Review Against Rubric

After rewriting, check every item in `_templates/STYLE-RUBRIC.md` against the rewritten article.
Each item must pass (✅). Record results in the PR description table (see §8).

---

## 4. Mandatory Local Gates

Before committing, run **all three** gates. The batch must pass all three.

### 4.1 Frozen content check

```bash
python scripts/check_frozen_content.py --base main <list-of-changed-files>
```

Must exit 0. If it fails, revert any changes to frozen content classes and recheck.

If the only frozen-content change is `last_reviewed` in frontmatter, use:

```bash
python scripts/check_frozen_content.py --base main --allow-frontmatter-field last_reviewed <files>
```

### 4.2 Style lint

```bash
python scripts/lint_content.py --style
```

Must exit 0 for the batch's files. If it flags issues in the rewritten files, fix them.
Pre-existing issues in other files are out of scope — ignore them.

### 4.3 MkDocs build

```bash
mkdocs build --strict
```

Must exit 0. A `--strict` failure means broken links, missing files, or other site errors.
Fix any issues introduced by the rewrite.

---

## 5. Frozen Content — Do Not Touch

| Class | Rule |
|---|---|
| **YAML frontmatter** | Only `last_reviewed` may be updated (to current month: `YYYY-MM`). Do not change `title`, `tags`, or any other field. |
| **LaTeX math** | All `$…$` and `$$…$$` spans — not even whitespace normalization (Rule 13). |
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

Set `last_reviewed` in the YAML frontmatter of every rewritten file to the current month:

```yaml
last_reviewed: YYYY-MM
```

This is the **only** frontmatter field that may change.

---

## 7. Commit Message Format

```
style(<section>): rewrite batch <nn> — <file-count> files

Rewrite the following files to match STYLE.md:
- path/to/file-1.md
- path/to/file-2.md
...
```

Use conventional commit format. The body lists every file in the batch. Example:

```
style(math-foundations): rewrite batch 01 — 10 files

Rewrite the following files to match STYLE.md:
- docs/math-foundations/calculus/derivatives-gradients.md
- docs/math-foundations/calculus/multivariable-calculus.md
...
```

---

## 8. PR Description Template

The PR description must include:

```markdown
## Style Rewrite — <section> batch <nn>

### Files

<list of files in the batch>

### Style Rubric

| File | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| file-1.md | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| file-2.md | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

### Gates

- [x] `python scripts/check_frozen_content.py --base main --allow-frontmatter-field last_reviewed <files>` — clean
- [x] `python scripts/lint_content.py --style` — clean for batch files
- [x] `mkdocs build --strict` — passes

All cells ✅ — ready for review.
```

---

## 9. Progress Tracking

After creating the PR, update `plans/writing-style-progress.md` by appending a line:

```markdown
- [ ] style/<section>-<nn> — <file-count> files — PR #<number>
```

If the file does not exist yet, create it with a header and this first entry.

---

## 10. Per-Wave Notes

| Wave | Section | Special Instructions |
|---|---|---|
| 4.1 | `docs/math-foundations/` | Rules 10–15 mandatory for every display equation. Reference exemplar `docs/math-foundations/probability-statistics/bayesian-inference.md` for the math pattern; the [sampling article](https://huyenchip.com/2024/01/16/sampling.html) is the canonical source for math writing. |
| 4.2 | `docs/genai/` | Flagship section. Closest in subject to the source article. Trade-off framing (Rule 9) is the dominant transform. |
| 4.3 | `docs/ml-system-design/` | Largest section. Trade-off framing (Rule 9) is the dominant transform. Every alternative gets a trade-off framing. |
| 4.4 | `docs/deep-learning/` + `docs/nlp/` | Heavy math overlap — follow math-foundations conventions for equation-heavy pages. |
| 4.5 | `docs/ml-fundamentals/` | Concept pages; analogy-first transforms (Rule 6). |
| 4.6 | `docs/coding/` | Prose around code only. Code blocks frozen. Use Step-by-Step Walkthrough to explain *why* decisions were made. |
| 4.7 | `docs/company-guides/` + `docs/behavioral/` + `docs/career/` | Light touch: rules 1–4 only. Keep factual structure intact. |
| 4.8 | `docs/study-plans/`, `docs/interview-prep/`, `docs/resources/`, top-level `docs/*.md` | Lightest touch. Pure link-lists and rapid-fire-questions answer text get style-polish only. |
