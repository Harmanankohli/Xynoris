---
title: LLM Application Lifecycle
tags:
  - genai
  - ai-engineering
  - lifecycle
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# LLM Application Lifecycle

## TL;DR

The six phases of LLM application development: discovery (vibes-based prototyping), structured evaluation (define "good"), hardening (production readiness), deployment (safe rollout), production monitoring (quality maintenance), and iteration (continuous improvement). Key decisions at each phase: build vs buy, model selection, when to fine-tune vs prompt vs RAG. Anti-patterns: shipping without evals, prompt-and-pray, manual testing only.

---

## Intuition

Building an LLM app is like building a house: you start with a sketch (prototype), then blueprints (evals), then construction (hardening), inspection (staging), occupancy (production), and maintenance (iteration). Skip the blueprints and you'll discover problems after you've moved in.

---

## How It Works

### The Six Phases

```mermaid
graph LR
    A[1. Discovery] --> B[2. Structured Eval]
    B --> C[3. Hardening]
    C --> D[4. Deployment]
    D --> E[5. Monitoring]
    E --> F[6. Iteration]
    F --> B
```

**Phase 1 — Discovery & Prototyping:**
- Manual prompt testing in playgrounds
- Vibes-based evaluation ("does this look good?")
- Goal: prove the concept is feasible
- Output: working prototype + initial prompt

**Phase 2 — Structured Evaluation:**
- Build eval datasets: golden sets, edge cases, adversarial inputs
- Define scoring: exact match, rubric-based, LLM-as-judge
- Establish baselines
- Output: eval pipeline + baseline metrics

**Phase 3 — Hardening:**
- Systematic prompt engineering (few-shot, CoT, format enforcement)
- RAG pipeline tuning (chunking, retrieval, reranking)
- Guardrail implementation (input validation, output filtering)
- Output: production-ready system

**Phase 4 — Deployment:**
- Staging environment testing
- Shadow mode (run alongside existing system, compare)
- Gradual rollout (1% → 10% → 100%)
- A/B testing for LLM variants
- Output: live system with monitoring

**Phase 5 — Production Monitoring:**
- Quality regression detection
- Cost tracking and optimization
- Latency budgets (P50, P95, P99)
- User feedback collection
- Output: dashboards + alerting

**Phase 6 — Iteration:**
- Data flywheel from production
- Fine-tuning triggers (when prompt engineering hits limits)
- Prompt versioning and rollback
- Model upgrades (new provider models)
- Output: improved system + updated evals

### Key Decisions at Each Phase

| Decision | Phase | Considerations |
|---|---|---|
| Build vs buy | 1 | Time to market, control, cost |
| Model selection | 1-2 | Quality, cost, latency, context window |
| Fine-tune vs prompt | 2-3 | Data availability, cost, customization needs |
| RAG vs long context | 3 | Data freshness, cost, latency |
| Guardrails level | 3 | Risk tolerance, false positive rate |

### Anti-Patterns

- **Prompt-and-pray**: Ship without evals, hope for the best
- **Manual testing only**: No automated regression detection
- **No versioning**: Can't roll back prompt changes
- **Over-engineering early**: Building infrastructure before proving the concept

---

## Interview Angle

**Common question phrasings:**

- "Walk me through taking an LLM feature from prototype to production"
- "How do you know when your LLM feature is ready to ship?"
- "What's your testing strategy for a non-deterministic system?"
- "How do you decide between fine-tuning and prompt engineering?"

---

## Connections

- **[AI Engineering Overview](index.md)**: Parent section
- **[Evaluation-Driven Development](evaluation-driven-development.md)**: Phase 2 methodology
- **[Production Monitoring](production-monitoring-observability.md)**: Phase 5 specifics
- **[Prompt Management](prompt-management.md)**: Phase 3 and 6 prompt iteration
- **[RAG vs Fine-Tuning](../comparisons/rag-vs-fine-tuning.md)**: Key decision at Phase 2-3

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In the LLM application lifecycle, what is the primary output of Phase 2 (Structured Evaluation)?", "options": ["A deployed production system", "An eval pipeline with baseline metrics and golden test sets", "A user interface", "A marketing plan"], "correct": 1, "explanation": "Phase 2 establishes the evaluation infrastructure: eval datasets (golden sets, edge cases, adversarial inputs), scoring methods (exact match, rubric, LLM-as-judge), and baseline metrics. This defines what \"good\" means before you start optimizing."}, {"question": "What is the \"prompt-and-pray\" anti-pattern?", "options": ["A prompt engineering technique", "Shipping an LLM feature without automated evaluation, hoping the output quality is acceptable", "A deployment strategy", "A monitoring approach"], "correct": 1, "explanation": "Prompt-and-pray is when teams ship LLM features without structured evaluation — they manually test a few examples, declare it works, and deploy. This leads to quality regressions going undetected, no baseline for comparison, and no way to measure improvement."}]'</div>
