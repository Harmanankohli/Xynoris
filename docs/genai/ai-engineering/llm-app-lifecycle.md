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

Don't ship an LLM app without evals. The six phases of LLM application development — discovery, structured evaluation, hardening, deployment, monitoring, and iteration — each have critical decisions (build vs buy, model selection, fine-tune vs prompt vs RAG) and anti-patterns to avoid. The most common failure: shipping without evals, treating prompting as prayer, and relying on manual testing alone.

???+ eli5 "🧸 Explain Like I'm 5"
    Building an LLM app has a lifecycle just like any software project — but the traps are different. The biggest one: most teams skip evaluation, ship something that "feels good" in demo, and then get surprised when real users expose failures. The lifecycle forces you to define what success looks like early, harden the app against edge cases before launch, and keep measuring quality after you ship.

---

## Intuition

Building an LLM app is like building a house: you start with a sketch (prototype), then blueprints (evals), then construction (hardening), inspection (staging), occupancy (production), and maintenance (iteration). Skip the blueprints and you'll discover problems after you've moved in.

---

```mermaid
classDiagram
    class DiscoveryPhase {
        +string prototype_prompt
        +List~string~ use_cases
        +validate_feasibility()
    }
    class EvalPhase {
        +Dataset golden_set
        +Dataset edge_cases
        +Scoring rubric
        +evaluate()
    }
    class HardeningPhase {
        +Guardrails guardrails
        +FallbackHandlers fallbacks
        +PerformanceTest perf
        +stress_test()
    }
    class DeploymentPhase {
        +string model_provider
        +string serving_endpoint
        +MonitoringConfig monitoring
        +deploy()
    }
    class MonitoringPhase {
        +Metrics latency
        +Metrics cost
        +Metrics quality
        +alert_on_drift()
    }
    class IterationPhase {
        +FeedbackLoop feedback
        +ABTest experiment
        +update_prompt()
    }
    DiscoveryPhase --> EvalPhase : transitions_to
    EvalPhase --> HardeningPhase : transitions_to
    HardeningPhase --> DeploymentPhase : transitions_to
    DeploymentPhase --> MonitoringPhase : transitions_to
    MonitoringPhase --> IterationPhase : transitions_to
    IterationPhase --> EvalPhase : loops_back
```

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

linkStyle default stroke:#888,stroke-width:1.5px;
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

<div class="flashcard-deck" data-deck-id="llm-app-lifecycle" data-cards='[
  {"front": "What are the six phases of the LLM application lifecycle?", "back": "Discovery, structured evaluation, hardening, deployment, monitoring, and iteration. The cycle loops back from iteration to evaluation."},
  {"front": "What is the most common failure mode in LLM app development?", "back": "Prompt-and-pray: shipping without automated evaluation, hoping the output quality is acceptable. Teams rely on manual testing and vibe checks instead of structured evals."},
  {"front": "What is the output of Phase 2 Structured Evaluation?", "back": "An eval pipeline with baseline metrics, golden test sets, edge cases, and adversarial inputs. This defines what good looks like before you start optimizing."},
  {"front": "What decisions are made in the LLM application lifecycle?", "back": "Build vs buy, model selection, fine-tune vs prompt vs RAG, and guardrail level. Each decision applies at different phases of the lifecycle."},
  {"front": "What does Phase 5 Production Monitoring track?", "back": "Quality regression detection, cost tracking and optimization, latency budgets (P50, P95, P99), and user feedback collection. Output is dashboards and alerting."},
  {"front": "How does the data flywheel work in Phase 6 Iteration?", "back": "Production data feeds back: failures become regression tests, user feedback guides prompt updates, and usage patterns trigger fine-tuning when prompt engineering hits limits."},
  {"front": "What is the over-engineering anti-pattern in the LLM lifecycle?", "back": "Building infrastructure and complex systems before proving the concept works. The lifecycle recommends starting simple with manual testing and adding structure incrementally."}
]'></div>
