---
title: Metrics Design
tags:
  - ml-system-design
  - framework
  - metrics
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Metrics Design

Metrics are the contract between your ML system and the business. Without a clear metrics hierarchy, you can't evaluate whether a model improvement matters, whether an A/B test succeeded, or whether the system is degrading in production. The right metrics align engineering effort with business outcomes — the wrong ones optimize for the wrong thing entirely.

This step typically takes 3–5 minutes in an interview. It's where you demonstrate that you think about ML as a *business tool*, not an academic exercise.

???+ eli5 "🧸 Explain Like I'm 5"
    Metrics tell you if your ML system is working — but "working" means different things at different layers. A recommendation model might get better AUC (model metric) while users click less (online metric) because it's surfacing irrelevant content more confidently. You need three levels: offline model quality, real-user behavior, and business outcomes — and you need to make sure improving the first actually moves the second and third.

---

## The Metrics Hierarchy

Every production ML system needs metrics at three levels. They form a causal chain: better offline metrics → better online metrics → better business metrics.

```mermaid
flowchart TD
    B["Business Metrics\nRevenue, Retention, DAU"] --> O["Online Metrics\nCTR, Conversion, Latency"]
    O --> F["Offline Metrics\nAUC, NDCG, RMSE, F1"]
    F -->|"train & evaluate"| M["Model Training"]
    M -->|"deploy"| S["Serving System"]
    S -->|"measure"| O
    O -->|"correlate"| B

    G["Guardrail Metrics\nLatency, Diversity, Fairness"] -.->|"constrain"| O

    style B fill:#4A90D9,color:#fff
    style O fill:#50B86C,color:#fff
    style F fill:#E8A838,color:#fff
    style G fill:#D9534F,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

The key insight: **offline metrics are proxies**. AUC doesn't pay the bills — revenue does. Your job is to choose offline metrics that *correlate* with online metrics, which in turn *correlate* with business metrics. When that chain breaks (and it will), you need to know why.

---

## Business Metrics

Business metrics are what stakeholders care about. Always start here and work backwards.

### Core Business Metrics

| Metric | Definition | When to Use |
|---|---|---|
| **Revenue** | Total GMV, ad revenue, subscription revenue | E-commerce, ads, SaaS |
| **Retention** | % of users returning within N days | Consumer apps, content platforms |
| **DAU / MAU** | Daily / Monthly Active Users | Engagement-focused products |
| **LTV** | Lifetime Value — expected revenue per user over their lifetime | Subscription, marketplace |
| **NPS** | Net Promoter Score — user satisfaction survey | Product quality, brand health |
| **Cost savings** | Reduction in manual labor, support tickets, fraud losses | Operations, automation |

### Connecting ML to Business Metrics

The link from model to business is rarely direct. Map the causal chain:

```text
Model improvement → Better ranking → Higher CTR → More purchases → More revenue
                → Lower latency  → Less abandonment → More purchases → More revenue
                → Better fraud recall → Less fraud loss → Net revenue ↑
```

Be explicit about this chain in the interview. It shows you understand *why* you're building the ML system, not just *how*.

### Revenue per Query (RPQ)

A powerful composite metric for recommendation and search systems:

```text
RPQ = Σ (P(conversion) × expected_revenue) / total_queries
```

This naturally balances relevance (P(conversion)) with business value (expected_revenue). A model that surfaces only cheap high-conversion items might have great CTR but poor RPQ.

---

## Online Metrics

Online metrics are measured in production, typically through A/B tests. They're the ground truth for whether your ML system works.

### Engagement Metrics

| Metric | Definition | Pros | Cons |
|---|---|---|---|
| **CTR** | Clicks / Impressions | Easy to measure, fast signal | Clickbait bias, position bias |
| **Dwell time** | Time spent on content after click | Better engagement signal | Gaming, autoplay confounds |
| **Scroll depth** | % of page scrolled | Captures content consumption | Varies by content length |
| **Session length** | Total time in session | Holistic engagement | Doesn't indicate satisfaction |
| **Bounce rate** | % of sessions with only 1 page view | Lower is better | Context-dependent (quick answers are good) |

### Conversion Metrics

| Metric | Definition | Best For |
|---|---|---|
| **Conversion rate** | Purchases / Sessions | E-commerce |
| **Add-to-cart rate** | Add-to-carts / Impressions | Shopping recommendations |
| **Subscription rate** | New subscriptions / Trials | SaaS |
| **Completion rate** | Completed actions / Started actions | Content, onboarding flows |

### System Metrics

| Metric | Definition | Why It Matters |
|---|---|---|
| **Latency p50** | Median response time | Typical user experience |
| **Latency p99** | 99th percentile response time | Tail latency, worst-case UX |
| **Throughput** | Requests served per second | Capacity planning |
| **Error rate** | Failed requests / Total requests | System reliability |
| **Cache hit rate** | Cache hits / Total lookups | Cost and latency optimization |

### Why p99 Matters More Than p50

A p50 of 50ms and p99 of 500ms means 1% of your users wait 10× longer. At 10M daily requests, that's 100K frustrated users per day. Always discuss tail latency.

```text
Example latency SLO:
  - p50  < 50ms   (good)
  - p95  < 150ms  (acceptable)
  - p99  < 300ms  (hard limit)
  - p999 < 1s     (alerts trigger)
```

---

## Offline Metrics

Offline metrics are computed on held-out datasets during model development. They're cheap, fast, and deterministic — but they're proxies, not truth.

### Classification Metrics

| Metric | Formula | When to Use |
|---|---|---|
| **AUC-ROC** | Area under ROC curve | Balanced classes, ranking quality |
| **AUC-PR** | Area under Precision-Recall curve | Imbalanced classes (fraud, rare events) |
| **F1 Score** | 2 × (Precision × Recall) / (Precision + Recall) | When precision and recall are equally important |
| **Precision@K** | Relevant items in top K / K | When only top predictions matter |
| **Recall@K** | Relevant items in top K / Total relevant | When coverage matters |
| **Log Loss** | -Σ[y·log(p) + (1-y)·log(1-p)] | When calibration matters (ads, pricing) |

### Ranking Metrics

| Metric | Formula | When to Use |
|---|---|---|
| **NDCG@K** | Normalized Discounted Cumulative Gain | Search, recommendation — rewards relevant items at top |
| **MAP** | Mean Average Precision | When order of all relevant items matters |
| **MRR** | Mean Reciprocal Rank | When only the first correct result matters |
| **Hit Rate@K** | % of queries where a relevant item is in top K | Recommendation coverage |

### Regression Metrics

| Metric | Formula | When to Use |
|---|---|---|
| **RMSE** | √(mean squared error) | When large errors are disproportionately bad |
| **MAE** | Mean absolute error | When all errors are equally costly |
| **MAPE** | Mean absolute percentage error | When scale varies across predictions |
| **R²** | Explained variance | When you need a scale-independent goodness-of-fit |

### Choosing the Right Offline Metric

The offline metric must correlate with the online objective. Here's a decision tree:

1. **Is it a ranking problem?** → NDCG@K or MAP
2. **Is it imbalanced classification?** → AUC-PR or Precision@K/Recall@K
3. **Does calibration matter?** → Log loss (not just AUC)
4. **Is it regression?** → RMSE if large errors are costly, MAE otherwise
5. **Is it a generative task?** → BLEU/ROUGE for translation/summarization, human eval for quality

---

## Guardrail Metrics

Guardrail metrics are constraints you *must not violate* while optimizing your primary metric. They prevent Goodhart's Law — where optimizing one metric degrades the system in unexpected ways.

### Common Guardrail Patterns

| Primary Metric | Guardrail Metrics | Risk Without Guardrail |
|---|---|---|
| CTR | Latency p99, diversity | Model serves clickbait; latency degrades |
| Conversion rate | User satisfaction (NPS), return rate | Aggressive tactics frustrate users |
| Fraud recall | False positive rate, customer complaints | Blocking legitimate transactions |
| Recommendation relevance | Catalog coverage, creator fairness | Popularity bias, creator churn |
| Response quality | Toxicity rate, hallucination rate | Harmful or misleading outputs |

### How to Define Guardrails

1. **List the failure modes** of optimizing only the primary metric
2. **Quantify each failure mode** as a measurable metric
3. **Set a threshold** — "this metric must not degrade by more than X%"
4. **Automate checks** in the A/B testing framework

```text
Example guardrail configuration:
  Primary metric:   CTR (target: +2% relative improvement)
  Guardrails:
    - Latency p99 must not exceed 200ms
    - Catalog coverage (items shown to >1 user) must not drop below 80%
    - Diversity (unique items in top-10) must not decrease
    - Revenue per session must not decrease
```

---

## Counter Metrics

Counter metrics are the *opposite* of what you're optimizing. They catch cases where your model "cheats" by gaming the primary metric.

### Examples

| Primary Metric | Counter Metric | What It Catches |
|---|---|---|
| Clicks | Unsubscribe rate | Clickbait that drives churn |
| Engagement time | Content complaints | Addictive but harmful content |
| Fraud detection rate | Customer support tickets | Overly aggressive blocking |
| Recommendation relevance | Filter bubble score | Echo chambers, lack of diversity |
| Response speed | Answer accuracy | Rushing to respond with wrong answers |

### The Litmus Test

Ask yourself: "If my model could magically increase the primary metric by 50% overnight, what would I check to make sure it didn't cheat?" Those checks are your counter metrics.

---

## Proxy Metrics

Sometimes the metric you really care about is too slow, too sparse, or too expensive to measure. Proxy metrics are faster, cheaper stand-ins.

### Common Proxy Relationships

| True Metric | Proxy Metric | Why It Works |
|---|---|---|
| Revenue | Conversion rate | Conversions lead to revenue |
| User retention (30-day) | Day-7 retention | Leading indicator |
| Customer satisfaction | Support ticket rate | Dissatisfied users file tickets |
| Ad revenue | CTR × predicted bid | Revenue = engagement × value |
| Model quality | Offline AUC | AUC correlates with online performance |

### Proxy Metric Risks

Proxies can diverge from the true metric:

- **Short-term engagement ≠ long-term retention** — Users might click more now but churn later
- **Offline AUC ≠ online performance** — Distribution shift, feature skew, or feedback loops
- **CTR ≠ user satisfaction** — Clickbait has high CTR but low satisfaction

**Mitigation:** Periodically validate the proxy-to-truth correlation with A/B tests that measure both.

---

## GenAI Metrics

LLM and generative AI systems require a distinct metrics vocabulary. Traditional classification metrics don't apply when the output is free-form text.

### Quality Metrics

| Metric | Definition | How to Measure |
|---|---|---|
| **Faithfulness** | Does the response stay true to the source material? | Claim verification against context |
| **Relevance** | Does the response answer the question? | Human eval or LLM-as-judge |
| **Coherence** | Is the response logically consistent and fluent? | Human eval rubric (1–5 scale) |
| **Completeness** | Does the response cover all aspects of the query? | Checklist-based human eval |
| **Hallucination rate** | % of responses containing fabricated facts | Human annotation, automated fact-checking |

### Safety Metrics

| Metric | Definition | Threshold |
|---|---|---|
| **Toxicity rate** | % of outputs containing toxic content | < 0.1% for user-facing |
| **Bias score** | Disparity in quality across demographic groups | Parity within ±5% |
| **PII leakage** | % of outputs containing personal information | 0% (hard requirement) |
| **Refusal rate** | % of legitimate queries incorrectly refused | < 5% |

### Operational Metrics

| Metric | Definition | Why It Matters |
|---|---|---|
| **Cost per query** | Total inference cost / queries | LLM inference is expensive |
| **Latency to first token** | Time to generate the first output token | Perceived responsiveness |
| **Tokens per second** | Generation speed | Throughput and user experience |
| **Context utilization** | % of context window used | Efficiency of RAG retrieval |
| **Cache hit rate** | % of queries served from cache | Cost reduction |

### LLM-as-Judge

A practical approach for evaluating LLM outputs at scale:

```python
# Pseudocode for LLM-as-judge evaluation
judge_prompt = """
Rate the following response on a scale of 1-5 for:
1. Faithfulness: Is every claim supported by the context?
2. Relevance: Does it answer the question?
3. Coherence: Is it well-structured and fluent?

Context: {context}
Question: {question}
Response: {response}

Provide a JSON score: {"faithfulness": N, "relevance": N, "coherence": N}
"""
```

**Caveats:** LLM judges have biases (position bias, verbosity bias, self-preference). Calibrate against human annotations and use multiple judges for high-stakes evaluations.

---

## Goodhart's Law

> "When a measure becomes a target, it ceases to be a good measure."

Every metric can be gamed: CTR leads to clickbait, watch time to addictive loops, accuracy to majority-class optimization. Defend against this by using metric bundles (primary + guardrails + counter), measuring long-term effects (30-day retention, not 1-day engagement), including human evaluation, rotating metrics when the team overfits, and monitoring for self-reinforcing feedback loops.

---

## Domain-Specific Metrics Guidance

| Domain | Stage | Primary Metric | Key Guardrails |
|---|---|---|---|
| **Recommendation** | Retrieval | Recall@K | Latency, catalog coverage |
| | Ranking | NDCG@K, Revenue/query | Diversity, fairness |
| | Overall | Session revenue, 30-day retention | Clickbait rate, filter bubbles |
| **Search** | Ranking | NDCG@10, MRR | Query reformulation rate, zero-result rate |
| **Fraud detection** | Classification | AUC-PR, Precision@Recall=X | False positive rate, detection latency |
| **Content moderation** | Classification | Recall (>95%) | Precision (false flags), appeal overturn rate |

---

## Interview Angle

### What Interviewers Evaluate

| Signal | What They're Looking For |
|---|---|
| **Metrics hierarchy** | Can you connect offline metrics to business outcomes? |
| **Trade-off awareness** | Do you understand precision vs. recall, latency vs. accuracy? |
| **Guardrail thinking** | Do you consider failure modes of metric optimization? |
| **Domain knowledge** | Do you know standard metrics for this problem type? |
| **Goodhart's awareness** | Do you anticipate how metrics can be gamed? |

### Scored Sample Answer

> **Interviewer:** "What metrics would you use to evaluate a news feed ranking system?"
>
> **You:** "I'd structure this in three layers. *(Structure: +2)*
>
> **Business metrics:** The ultimate goal is user retention — DAU coming back over 30 days. Revenue per user matters if there are ads, but retention is the leading indicator. *(Business alignment: +2)*
>
> **Online metrics:** I'd track CTR as the primary engagement signal, but with guardrails. CTR alone is dangerous — it rewards clickbait. So I'd add dwell time as a quality signal, and a diversity metric to prevent filter bubbles. A critical counter metric is the 'see less like this' rate. *(Guardrails + counter metrics: +5)*
>
> **Offline metrics:** NDCG@10 for the ranking model, but with composite labels — weighted combination of click, dwell time > 30s, and share — not just clicks. I'd also track catalog coverage. *(Offline design: +5)*
>
> For A/B testing, I'd run experiments for at least 2 weeks and measure 30-day retention impact. *(Experiment design: +2)*"
>
> **Score: 16/20** — Strong across all three layers with explicit guardrails, counter metrics, and composite label design.

### Common Scoring Deductions

| Mistake | Deduction | Fix |
|---|---|---|
| Only mentioning accuracy/AUC | -5 | Always connect to online and business metrics |
| No guardrail metrics | -3 | Define at least one constraint metric |
| Ignoring latency as a metric | -2 | Latency is always a metric in production |
| Not discussing metric trade-offs | -3 | Explicitly state what you're trading off |

---

## Quick Reference: Metrics Cheat Sheet

| Problem Type | Primary Offline | Primary Online | Key Guardrail |
|---|---|---|---|
| Recommendation | NDCG@K | CTR, Revenue/session | Diversity, latency |
| Search | NDCG@10, MRR | CTR, reformulation rate | Zero-result rate |
| Fraud detection | AUC-PR | Dollar loss prevented | False positive rate |
| Content moderation | Recall | Time to action | Appeal overturn rate |
| Ads CTR prediction | Log loss, AUC | CTR, RPM | Latency, fill rate |
| NLP generation | BLEU, ROUGE | Human eval score | Toxicity, hallucination |
| LLM RAG | Faithfulness, relevance | User satisfaction | Cost per query, latency |

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the correct causal chain in the metrics hierarchy for a production ML system?", "options": ["Business metrics → Online metrics → Offline metrics", "Offline metrics → Online metrics → Business metrics", "Online metrics → Business metrics → Offline metrics", "Offline metrics → Business metrics → Online metrics"], "correct": 1, "explanation": "The metrics hierarchy forms a causal chain: better offline metrics lead to better online metrics, which lead to better business metrics. You train models using offline metrics, deploy them, measure online metrics, then correlate with business outcomes."}, {"question": "Why is AUC-PR preferred over AUC-ROC for fraud detection?", "options": ["AUC-PR is always higher than AUC-ROC", "AUC-PR focuses on the positive class performance and is more informative for imbalanced datasets", "AUC-ROC does not work for binary classification", "AUC-PR is faster to compute"], "correct": 1, "explanation": "In fraud detection, the positive class (fraud) is extremely rare. AUC-PR focuses on precision and recall of the positive class, making it far more informative than AUC-ROC, which can look deceptively good even with poor minority-class performance due to the large number of true negatives."}, {"question": "What is the purpose of counter metrics in a metrics bundle?", "options": ["They duplicate the primary metric for redundancy", "They catch cases where the model games the primary metric by measuring the opposite of what is being optimized", "They replace guardrail metrics when those fail", "They are used only during offline evaluation"], "correct": 1, "explanation": "Counter metrics measure the opposite of the primary metric to catch gaming behavior. For example, if you optimize for clicks, the unsubscribe rate is a counter metric that catches clickbait. The litmus test is: if the primary metric magically improved 50%, what would you check to ensure the model didn&#39;t cheat?"}, {"question": "Which offline metric should you choose for a ranking problem where the order of results at the top matters most?", "options": ["RMSE", "AUC-ROC", "NDCG@K", "Log loss"], "correct": 2, "explanation": "NDCG@K (Normalized Discounted Cumulative Gain) is the standard ranking metric that rewards placing relevant items at the top positions. It applies a logarithmic discount so items ranked lower contribute less, making it ideal when top-position quality matters most."}, {"question": "What does Goodhart&#39;s Law warn about in the context of ML metrics?", "options": ["Metrics always improve over time without intervention", "When a measure becomes a target, it ceases to be a good measure because it can be gamed", "Only one metric should ever be used per experiment", "Offline metrics always correlate with online metrics"], "correct": 1, "explanation": "Goodhart&#39;s Law states that when a metric becomes an optimization target, it can be gamed in ways that undermine its original intent — CTR leads to clickbait, watch time leads to addictive loops. Defend against this with metric bundles (primary + guardrails + counter metrics) and long-term measurement."}]'></div>

<div class="flashcard-deck" data-deck-id="metrics-design" data-cards='[
  {"front": "What is the correct causal chain in the metrics hierarchy?", "back": "Better offline metrics lead to better online metrics, which lead to better business metrics."},
  {"front": "Why is AUC-PR preferred over AUC-ROC for fraud detection?", "back": "AUC-PR focuses on positive class performance and is more informative for imbalanced datasets where the positive class is rare."},
  {"front": "What is the purpose of counter metrics in a metrics bundle?", "back": "They catch cases where the model games the primary metric by measuring the opposite of what is being optimized."},
  {"front": "Which offline metric should you choose for ranking problems where top positions matter most?", "back": "NDCG@K -- it rewards relevant items at the top with logarithmic discounting."},
  {"front": "What does Goodhart&#39;s Law warn about in ML metrics?", "back": "When a measure becomes a target it ceases to be a good measure -- defend with metric bundles and long-term measurement."},
  {"front": "What are guardrail metrics and how should they be defined?", "back": "Constraints that must not be violated while optimizing the primary metric. List failure modes, quantify them, set thresholds, and automate checks."}
]'></div>
