# Writing Style Rewrite — Progress

> Lines track batches of ~8–12 articles. Update after each batch.
> Format extends the §9 checkpoint line with a table for notes and status.
> Batches without a PR number were committed directly to main.

---

## Phase 4 — Full Article Rewrite (All 530 articles)

| Batch | Files | Status | Notes |
|-------|-------|--------|-------|
| 4.1 w1 | `docs/math-foundations/` (16 files) | ✅ done | Rewritten in commit d5360ee (predates batch protocol) |
| 4.2 w1 | `docs/genai/` (25 files) | ✅ done | Committed to main |
| 4.2 w2 | `docs/genai/` (25 files) | ✅ done | |
| 4.2 w3 | `docs/genai/` (25 files) | ✅ done | |
| 4.2 w4 | `docs/genai/` (23 files) | ✅ done | |
| 4.3 w1 | `docs/ml-system-design/` (41 files) | ✅ done | |
| 4.3 w2 | `docs/ml-system-design/` (41 files) | ✅ done | |
| 4.3 w3 | `docs/ml-system-design/` (41 files) | ✅ done | |
| 4.4 dw1 | `docs/deep-learning/` (16 files) | ✅ done | |
| 4.4 dw2 | `docs/deep-learning/` (16 files) | ✅ done | |
| 4.4 nlp | `docs/nlp/` (17 files) | ✅ done | |
| 4.4 dl-remaining | `docs/deep-learning/` (9 files) | ✅ done | Fixed after NLP pass |
| 4.5 w1 | `docs/ml-fundamentals/` (5 files) | ✅ done | |
| 4.5 w2 | `docs/ml-fundamentals/` (13 files) | ✅ done | |
| 4.5 remaining | `docs/ml-fundamentals/` (13 files) | ✅ done | |
| 4.6 w1 | `docs/coding/` (23 files) | ✅ done | |
| 4.6 w2 | `docs/coding/` (23 files) | ✅ done | |
| 4.6 w3 | `docs/coding/` (26 files) | ✅ done | |
| 4.7 tw1 | company-guides, behavioral, career | ✅ done | |
| 4.7 tw2 | study-plans, interview-prep, resources | ✅ done | |
| 4.8 tw3 | top-level docs | ✅ done | |

### Lint Fixes

| Batch | Issues | Status |
|-------|--------|--------|
| Equation-prose fix pass | 26 `style-equation-prose` issues across ~20 files | ✅ done |

### Verification Gates (Post-Phase 4)

| Gate | Result |
|------|--------|
| `python3 scripts/lint_content.py --style` (530 files) | ✅ All checks passed |
| `python3 scripts/check_frozen_content.py --base pre-style-rewrite --allow-frontmatter-field last_reviewed` | ✅ All frozen content preserved |
| `mkdocs build --strict` | ✅ Clean build |

## Phase 5 — Cross-Article Consistency Audit

- [x] Sample 3 articles per section for voice/style consistency
- [x] Verify Chip Huyen voice markers (plain-terms descriptions, intuition-first, TL;DR structure)
- [x] Fix actionable issues found in audit

### Audit Summary

| Section | Sampled Files | Verdict |
|---------|---------------|---------|
| genai | alignment-techniques, positional-encodings, training-dynamics | ✅ Strong voice, minor bold/rhetorical-q issues |
| ml-system-design | cold-start-strategies, feed-ranking, content-based-recommendations | ✅ Strong voice, no TL;DR (Problem Statement pattern) |
| deep-learning + nlp | gans, transformers, text-classification | ✅ Strong voice, equation lead-ins could be improved |
| ml-fundamentals | logistic-regression, anomaly-detection, privacy-preserving-ml | ✅ Strong voice, privacy file has most drift |
| coding + math + rest | numpy-essentials, estimation-theory, diffusion-models | ✅ estimation-theory & diffusion-models are exemplary; numpy-essentials is a reference sheet |

### Actionable Fixes Applied

| File | Fix |
|------|-----|
| `logistic-regression.md` | "Note the gradient" → removed banned phrase |
| `privacy-preserving-ml.md` | "There is no free lunch" → removed "There is" construction |
| `transformers.md` | "Why sinusoidal?" → statement; "Why multiple heads?" → statement; "Why scale by √d_k?" → statement |
| `gans.md` | Removed duplicate sentence in gradient penalty paragraph |

### Non-actionable Patterns (by design or frozen)

- Title Case headings (frozen content per STYLE.md)
- Bold used for layout/formatting (convention across all sections)
- TL;DR length variance (6-sentence max per STYLE.md)
- Missing TL;DR in system design articles (use "Problem Statement" pattern)

## Phase 6 — Templates, CI, CONTRIBUTING

- ✅ Completed on `style/exemplars` branch (merged to main)
