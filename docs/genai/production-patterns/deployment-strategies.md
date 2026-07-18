---
title: "Deployment Strategies for LLMs"
tags:
  - production-patterns
  - serving
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Deployment Strategies for LLMs

Shadow deployments, canary releases, progressive rollouts, and A/B testing patterns for production LLM serving.

## TL;DR

Shadow, canary, and progressive rollout are the three standard patterns for deploying new LLM versions without risking production traffic. **Shadow deployment** mirrors live traffic to a new model without serving its responses to users — you evaluate offline. **Canary release** sends a small percentage of real users to the new model, expanding gradually as confidence grows. **Progressive rollout** automates the expansion based on monitoring signals (latency, error rate, quality scores). **A/B testing** is the evaluation layer on top: statistical comparison of user-facing metrics between model versions. The key insight: LLM deployment differs from traditional microservice deployment because model outputs are non-deterministic, quality assessment requires automated judges, and regressions are subtle rather than binary.

## Intuition

Think of deploying a new model version like a airline introducing a new pilot. You don't let the rookie fly solo with 200 passengers on day one. First, they sit in the jump seat and observe (shadow deployment — the new model sees real traffic but doesn't influence outcomes). Then they fly with a senior captain monitoring (canary — small percentage of flights, close supervision). If they perform well, they get their own route (progressive rollout — gradually increasing responsibility). The entire time, you compare their metrics against the veteran pilots (A/B testing).

## How It Works

### Shadow Deployment

In shadow mode, every request is sent to both the current (stable) model and the new (candidate) model. Only the stable model's response is returned to the user. The candidate's response is logged for offline evaluation.

```mermaid
graph LR
    Request --> Router[API Gateway]
    Router --> Stable[Stable Model]
    Request -.->|Shadow| Candidate[Candidate Model]
    Stable -->|Serve to user| User
    Candidate -->|Log for eval| Eval[Offline Evaluation]

linkStyle default stroke:#888,stroke-width:1.5px;
```

The candidate model sees production traffic patterns without any risk to user experience. Use this to collect latency profiles, output quality samples, and failure modes before exposing users.

### Canary Release

A small percentage of users (typically 1-5%) are routed to the new model. Monitor key metrics and compare against the stable model. If metrics stay within SLO, increase the percentage.

Common canary percentages by phase:
- **Phase 1**: 1% — validate no crashes, severe errors
- **Phase 2**: 5% — validate latency and basic quality
- **Phase 3**: 20% — validate at scale with statistical significance
- **Phase 4**: 50% — final validation before full rollout
- **Phase 5**: 100% — full rollout, old model retired

```mermaid
graph LR
    Request --> Router[Canary Router]
    Router -->|95%| Stable[Stable Model v1.0]
    Router -->|5%| Canary[Candidate v2.0]
    Stable --> Monitor
    Canary --> Monitor
    Monitor -->|All green| Increase[Increase canary %]
    Monitor -->|Regression| Rollback[Rollback to stable]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Progressive Rollout with Automated Gating

Progressive rollout automates the canary phases. The deployment pipeline monitors key metrics and automatically promotes or rolls back:

$$P_{t+1} = \begin{cases} P_t + \Delta & \text{if } \forall m \in M: |m_{\text{candidate}} - m_{\text{stable}}| < \text{threshold}_m \\ 0 & \text{if } \exists m \in M: m_{\text{candidate}} < \text{SLO}_m \end{cases}$$

<!-- eli5-skip: explained in prose above -->

| Symbol | Meaning |
|---|---|
| $P_t$ | percentage of traffic on candidate at time $t$ |
| $\Delta$ | step increase (typically 1-5%) |
| $M$ | set of monitored metrics |
| $m$ | a specific metric (latency, error rate, quality score) |
| $\text{threshold}_m$ | acceptable deviation for metric $m$ |
| $\text{SLO}_m$ | minimum acceptable value for metric $m$ |

**Mini-example:** P99 latency threshold is +20%. If stable P99 = 800ms and candidate P99 = 950ms (18.8% increase), promote. If candidate P99 = 1200ms (50% increase), rollback.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're baking cookies with a new recipe. You don't serve them to a party of 100 people right away. First you taste one yourself (shadow). Then you give one to your partner (canary 5%). If they like it, you give one to your kid (canary 20%). If everyone's happy, you bring the full batch to the party (full rollout). If anyone says "these taste weird," you scrap the new recipe and go back to the old one (rollback). The computer does the same thing automatically — tasting the new recipe alongside the old one and deciding when to switch.

### A/B Testing for Model Quality

Unlike canary (which is about operational safety), A/B testing is about statistical comparison of user-facing outcomes:

- **Null hypothesis**: The new model produces equivalent or worse outcomes than the current model.
- **Metrics**: Task completion rate, user satisfaction, response acceptance rate, hallucination rate.
- **Duration**: Run until statistical significance (p < 0.05) is reached, typically 1-7 days depending on traffic volume.
- **Confounders**: Model outputs are non-deterministic — the same prompt can produce different responses. Use multiple trials per prompt variant.

### Comparing LLM Deployment vs Traditional Microservice Deployment

| Dimension | Traditional Microservice | LLM Model |
|---|---|---|
| Output determinism | Deterministic (same inputs → same outputs) | Non-deterministic (temperature > 0) |
| Quality check | Unit tests, integration tests pass/fail | LLM-as-judge, human eval, proxy metrics |
| Regression detection | Binary (works/doesn't work) | Continuous (slightly worse, better in some cases) |
| Rollback speed | Seconds (swap container) | Minutes to hours (model download, GPU memory) |
| Data dependency | No | Prompt templates, few-shot examples, RAG context |
| Cost implication | CPU/memory usually similar | Different models have 10x cost differences |

## Code Implementation

### Canary Router with Automated Gating

```python
import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Callable

@dataclass
class ModelEndpoint:
    name: str
    version: str
    is_candidate: bool = False

@dataclass
class CanaryConfig:
    initial_pct: float = 0.05
    max_pct: float = 1.0
    step_pct: float = 0.05
    promotion_window_min: int = 10
    metrics_window: int = 100

class CanaryRouter:
    def __init__(self, stable: ModelEndpoint, candidate: ModelEndpoint,
                 config: CanaryConfig, metrics_fn: Callable):
        self.stable = stable
        self.candidate = candidate
        self.config = config
        self.metrics_fn = metrics_fn
        self.current_pct = config.initial_pct
        self.stable_metrics: list[dict] = []
        self.candidate_metrics: list[dict] = []
        self.last_promotion_time = time.time()

    def route(self, request_id: str) -> ModelEndpoint:
        """Route a request to stable or candidate."""
        if random.random() < self.current_pct:
            return self.candidate
        return self.stable

    def record_metrics(self, endpoint: ModelEndpoint, latency: float,
                       error: bool, quality_score: float):
        entry = {
            "latency": latency,
            "error": error,
            "quality_score": quality_score,
            "timestamp": time.time(),
        }
        if endpoint.is_candidate:
            self.candidate_metrics.append(entry)
        else:
            self.stable_metrics.append(entry)

    def evaluate_and_promote(self) -> str:
        """Check metrics and decide: promote, hold, or rollback."""
        if len(self.candidate_metrics) < self.config.metrics_window:
            return "hold (insufficient data)"

        recent_s = self.stable_metrics[-self.config.metrics_window:]
        recent_c = self.candidate_metrics[-self.config.metrics_window:]

        stable_lat = sum(m["latency"] for m in recent_s) / len(recent_s)
        candidate_lat = sum(m["latency"] for m in recent_c) / len(recent_c)

        stable_err = sum(m["error"] for m in recent_s) / len(recent_s)
        candidate_err = sum(m["error"] for m in recent_c) / len(recent_c)

        stable_qual = sum(m["quality_score"] for m in recent_s) / len(recent_s)
        candidate_qual = sum(m["quality_score"] for m in recent_c) / len(recent_c)

        # Check SLO violations
        if candidate_err > 0.05 or candidate_err > stable_err * 2:
            return "rollback (error rate exceeded)"

        if candidate_lat > stable_lat * 1.5:
            return "rollback (latency exceeded)"

        # Check quality regression
        if candidate_qual < stable_qual * 0.9:
            return "rollback (quality regression)"

        # Promote if all metrics are acceptable
        time_since_promotion = time.time() - self.last_promotion_time
        if (candidate_lat <= stable_lat * 1.2
                and candidate_err <= stable_err * 1.1
                and candidate_qual >= stable_qual * 0.95
                and time_since_promotion >= self.config.promotion_window_min * 60):

            if self.current_pct >= self.config.max_pct:
                return "promote (full rollout)"

            self.current_pct = min(
                self.current_pct + self.config.step_pct,
                self.config.max_pct
            )
            self.last_promotion_time = time.time()
            return f"promote to {self.current_pct:.0%}"

        return "hold (within gating thresholds)"

# Demo
def demo_canary():
    config = CanaryConfig(initial_pct=0.05, step_pct=0.10)
    router = CanaryRouter(
        stable=ModelEndpoint("gpt-4o", "v1"),
        candidate=ModelEndpoint("gpt-5", "v2", is_candidate=True),
        config=config,
        metrics_fn=lambda: None,
    )

    for i in range(50):
        endpoint = router.route(f"req_{i}")
        latency = random.gauss(0.5 if endpoint.is_candidate else 0.8, 0.1)
        error = random.random() < 0.02
        quality = random.gauss(0.92 if endpoint.is_candidate else 0.88, 0.05)
        router.record_metrics(endpoint, latency, error, quality)

        if i > 0 and i % 20 == 0:
            print(f"Iteration {i}: {router.evaluate_and_promote()}")
            print(f"  Candidate traffic: {router.current_pct:.0%}")

    print(f"\nFinal candidate traffic: {router.current_pct:.0%}")
    print(f"Stable avg latency: {sum(m['latency'] for m in router.stable_metrics)/len(router.stable_metrics):.3f}s")
    print(f"Candidate avg latency: {sum(m['latency'] for m in router.candidate_metrics)/len(router.candidate_metrics):.3f}s")

demo_canary()
```

## Interview Angle

Deployment strategy questions test your understanding of the full release lifecycle — not just how to train a model, but how to safely put it in front of users.

!!! info "What Interviewers Want to Hear"
    - **Safety-first progression** — Always shadow → canary → progressive. Never go straight to 100%. The cost of a bad LLM deployment (hallucinations, toxic content) is higher than a bad microservice deployment.
    - **Automated gating** — Manual canary promotion doesn't scale. Define metric thresholds, automate the promotion decision, and have an automatic rollback trigger.
    - **Quality evaluation strategy** — The hardest part. How do you measure output quality automatically? LLM-as-judge, embedding similarity to reference, human eval on a sample.
    - **Rollback speed** — Model rollback is slow (GPU memory, model download). Plan for it. Use blue-green with pre-warmed replicas to make rollback fast.

**Common question phrasings:**

- "How would you deploy a new LLM model version to production with minimal risk?"
- "Design a canary release system for a multi-model serving platform."
- "What metrics would you gate a progressive rollout on, and what thresholds?"
- "How does A/B testing for LLMs differ from A/B testing for web features?"
- "Walk me through a deployment that went wrong and how you'd detect it."
- "How do you measure output quality differences between model versions?"

## Common Follow-Up Questions

- **Q: How long should a canary phase last?**
  A: At minimum, long enough to collect statistically significant metrics. For high-traffic endpoints, 10-30 minutes per phase. For low-traffic, 1-7 days. Base it on the time required to get 1000+ samples in the canary group.

- **Q: What if the new model is better on latency but worse on quality?**
  A: That's a product decision, not an automated one. The progressive rollout should block on quality regression by default. A deliberate trade-off requires human approval and updated SLOs.

- **Q: How do you handle prompt template changes alongside model changes?**
  A: Version both together. A new prompt + new model is a single candidate. If either changes independently, it's a separate deployment. Use prompt versioning (hash the template) and include it in the deployment manifest.

- **Q: What about model distillation deployment? A distilled model replacing its teacher?**
  A: The distilled model is a new candidate. Shadow deploy it first to compare quality distribution. A/B test on task-specific metrics. Distilled models often have different failure modes (more confident mistakes), so quality gates matter more, not less.

- **Q: How do you handle the cold start of a canary replica?**
  A: Pre-warm the canary replicas before routing traffic to them. Use the warm pool from cold start mitigation. The canary percentage should account for warm-up time — start at 0% for the first minute while the model loads.

- **Q: How do you A/B test when model outputs are non-deterministic?**
  A: Run multiple trials for the same prompt (e.g., 5 generations at temperature 0.7) and aggregate quality scores. Use the distribution of scores, not point estimates. Statistical tests like Mann-Whitney U handle non-normal distributions well.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Skipping shadow deployment and going straight to canary. You miss the opportunity to collect latency profiles and failure modes without user impact. Always shadow first.
    - **Mistake:** Using the same metrics for gating as for evaluation. Latency and error rate are gating metrics (operational safety). Quality scores are evaluation metrics (user experience). Don't promote based only on latency.
    - **Mistake:** Canarying based on random splitting instead of user-level consistency. A user who gets different responses from different models on the same query will notice inconsistency. Use user-ID-based routing.
    - **Mistake:** Not planning for rollback. A model rollback may require downloading different weights, which takes minutes. Pre-position the previous model version on idle GPUs for fast rollback.
    - **Mistake:** Treating A/B test results as permanent. Model performance changes as the world changes. A model that won last month's A/B test may lose this month's. Run ongoing evaluations.

## Connections

- **[Cold Start Mitigation](../inference-optimization/cold-start-mitigation.md)**: Canary deployments trigger cold starts on new replicas. Warm pools and model preloading reduce the time from deploy to serving.
- **[AI Gateways](ai-gateways.md)**: The API gateway implements the routing logic for canary percentages, provider fallbacks during deployment, and metrics collection for gating.
- **[SRE for AI](sre-for-ai.md)**: Progressive rollout gates are SLO-based. SRE practices define the metrics, thresholds, and incident response for deployment failures.
- **[LLM Observability](llm-observability.md)**: Tracing and quality monitoring are essential for comparing model versions during shadow and canary phases.
- **[Caching Strategies](caching-strategies.md)**: Cache invalidation during deployment — new model versions invalidate semantic caches built from the old model's responses.

## Knowledge Check

<div class="quiz" data-questions='[
  {"question": "What is the purpose of a shadow deployment for LLM models?", "options": ["To serve the new model to 50% of users for direct comparison", "To send live traffic to the new model but only serve the stable model&#39;s response to users, enabling offline evaluation without user impact", "To run the new model only on test data without production traffic", "To replace the old model immediately and monitor for errors"], "correct": 1, "explanation": "Shadow deployment mirrors production traffic to the candidate model but discards its responses (or logs them for analysis). The user always sees the stable model&#39;s response. This lets you collect latency profiles, output quality samples, and failure modes under real traffic patterns without any risk to user experience. It&#39;s the safest first step in any deployment pipeline."},
  {"question": "How does a canary release for an LLM differ from a canary for a traditional microservice?", "options": ["They are identical — the same patterns apply", "LLM canaries must account for non-deterministic outputs, quality regression that is continuous (not binary), and slower rollback due to model download times", "Traditional microservices cannot use canary releases", "LLM canaries use smaller percentages because LLMs are more dangerous"], "correct": 1, "explanation": "LLM deployments face unique challenges: model outputs are non-deterministic (same prompt can give different responses), quality degradation is continuous rather than pass/fail, detecting regressions requires automated judges rather than unit tests, and rollback requires downloading different model weights (minutes, not seconds). The canary pipeline must account for all of these."},
  {"question": "What metrics should gate a progressive rollout, and what thresholds are reasonable?", "options": ["Only latency — if the new model is fast enough, promote it", "Latency (threshold: candidate < 1.5x stable), error rate (threshold: candidate < 2x stable or < 5% absolute), and quality score (threshold: candidate > 0.9x stable or statistically non-inferior)", "Only quality scores — latency doesn&#39;t matter for LLMs", "Revenue and user engagement — operational metrics are secondary"], "correct": 1, "explanation": "Three metric categories are essential: (1) Performance — latency should not regress beyond 1.5x; (2) Reliability — error rate should not double or exceed an absolute threshold; (3) Quality — output quality should not drop below 90% of stable or show statistical inferiority. Missing any category risks a deployment that is fast but wrong, or correct but unusably slow."},
  {"question": "How do you A/B test LLM outputs when the same prompt produces different responses each time?", "options": ["A/B testing is impossible for non-deterministic systems; you must use deterministic sampling (temperature=0)", "Run multiple trials per prompt (e.g., 5 generations at temperature 0.7), aggregate quality scores per prompt, and use statistical tests like Mann-Whitney U that handle non-normal distributions", "Compare only the first token of each response", "Use exact string matching between candidate and stable responses"], "correct": 1, "explanation": "Non-determinism requires multiple trials per prompt to estimate the output distribution. Rather than comparing point estimates, compare distributions using rank-based tests (Mann-Whitney U) that don&#39;t assume normality. Aggregate quality scores (e.g., LLM-as-judge ratings) across the trials and test whether the candidate&#39;s distribution is equivalent or better."},
  {"question": "What is the correct order of deployment phases for a new LLM model version?", "options": ["Canary → Shadow → Full rollout", "Shadow → Canary (1% → 5% → 20% → 50%) → Progressive rollout with automated gating → Full rollout", "Full rollout immediately with monitoring", "Canary at 50% → Progressive to 100% — shadow is optional"], "correct": 1, "explanation": "The safest progression is: (1) Shadow deployment — collect metrics without user impact; (2) Small canary (1-5%) — validate operational safety; (3) Medium canary (20%) — validate at scale; (4) Progressive rollout with automated gates — gradually increase percentage based on metric thresholds; (5) Full rollout once candidate reaches 100% with all metrics green. Never skip phases — each catches different failure modes."}
]'></div>

<div class="flashcard-deck" data-deck-id="deployment-strategies" data-cards='[
  {"front": "What is the purpose of a shadow deployment?", "back": "Send live traffic to the new model but serve only the stable model&#39;s response. Log candidate outputs for offline evaluation without user impact."},
  {"front": "What are the five phases of a canary release?", "back": "1% (crash check) → 5% (latency) → 20% (scale) → 50% (final validation) → 100% (full rollout)."},
  {"front": "What three metric categories should gate progressive rollout?", "back": "Latency (< 1.5x stable), Error rate (< 2x stable or < 5%), Quality score (> 0.9x stable or non-inferior)."},
  {"front": "How do you A/B test non-deterministic LLM outputs?", "back": "Multiple trials per prompt, aggregate quality scores, use Mann-Whitney U for distribution comparison instead of point estimates."},
  {"front": "What is the key difference between LLM and microservice deployment?", "back": "Non-deterministic outputs, continuous quality regression detection (not binary), and slower rollback (minutes for model download)."}
]'></div>

## References

- [Progressive Delivery for ML Models](https://www.mlops.community/progressive-delivery/) — MLOps Community
- [Canary Deployments for LLMs](https://docs.anthropic.com/en/docs/deploy-canary) — Anthropic
- [A/B Testing for Generative AI](https://huyenchip.com/2024/07/25/genai-platform.html) — Chip Huyen
- [Feature Flags for Model Deployments](https://launchdarkly.com/blog/model-flags/) — LaunchDarkly

