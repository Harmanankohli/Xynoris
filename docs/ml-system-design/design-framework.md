---
title: ML System Design Framework
tags:
  - ml-system-design
  - framework
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# ML System Design Framework

The difference between a good interview and a great one is structure. Use this 9-step framework as your mental checklist during a 45-minute session — it keeps you organized, covers every critical area, and lets you go deep without getting lost in the weeds. Adapt it to the conversation, don't recite it.

???+ eli5 "🧸 Explain Like I'm 5"
    A 45-minute ML design interview is like being handed a blank whiteboard and asked to build something big. Without a checklist you'll ramble; with one you'll look like an engineer who ships things. This framework gives you 9 stops to hit — from "what problem are we solving?" to "how do we know it's working?" — so you never forget a whole dimension like fairness or monitoring.

---

## The Framework at a Glance

```mermaid
flowchart TD
    A["1. Clarify Requirements\n& Constraints"] --> B["2. Define Metrics\n(Offline + Online + Business)"]
    B --> C["3. Data\nSources, Labeling, Pipelines"]
    C --> D["4. Feature\nEngineering"]
    D --> E["5. Model Selection\n& Architecture"]
    E --> F["6. Training\nStrategy"]
    F --> G["7. Serving\n& Inference"]
    G --> H["8. Evaluation\n& Iteration"]
    H --> I["9. Failure Modes\n& Monitoring"]
    I -->|"Iterate"| D

    style A fill:#4A90D9,color:#fff
    style B fill:#4A90D9,color:#fff
    style C fill:#50B86C,color:#fff
    style D fill:#50B86C,color:#fff
    style E fill:#E8A838,color:#fff
    style F fill:#E8A838,color:#fff
    style G fill:#D9534F,color:#fff
    style H fill:#D9534F,color:#fff
    style I fill:#D9534F,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Time Allocation (45-Minute Interview)

| Phase | Minutes | What You're Doing |
|---|---|---|
| 1. Clarify | 3–5 | Asking questions, scoping the problem |
| 2. Metrics | 3–5 | Aligning on success criteria |
| 3. Data | 5–7 | Discussing sources, labels, volume |
| 4. Features | 5–7 | Designing the feature pipeline |
| 5. Model | 5–7 | Proposing and justifying a model |
| 6. Training | 3–5 | Loss, optimization, infrastructure |
| 7. Serving | 5–7 | Latency, scaling, deployment |
| 8. Evaluation | 3–5 | A/B tests, offline/online gaps |
| 9. Monitoring | 3–5 | Alerts, failure modes, drift |

Total: ~40–45 minutes. Spend more time on the phases your interviewer engages with — if they probe on data, go deeper there and trim later sections.

---

## Step 1: Clarify Requirements & Constraints

**Goal:** Turn a vague prompt ("build a recommendation system") into a scoped, testable problem.

### Example Clarifying Questions

- What is the business objective? (Engagement? Revenue? Safety?)
- Who are the end users and how do they interact with the system?
- What are the scale requirements? (QPS, data volume, number of users)
- What is the latency budget? (Real-time < 100ms vs. batch)
- Are there privacy, fairness, or regulatory constraints?
- Is this a greenfield build or an iteration on an existing system?
- What does the input data look like? What is available at inference time?

### Tips

- **Write down assumptions visibly.** State them and get interviewer buy-in before proceeding.
- **Scope ruthlessly.** A 45-minute interview can't cover a full production system — pick the highest-signal components.
- **Anchor on a concrete use case.** "Show top-10 ranked items on the homepage" is better than "improve recommendations."

### Common Mistakes

- Jumping straight to model architecture without understanding the problem.
- Asking too many questions and burning time — aim for 5–8 high-impact ones.
- Ignoring constraints that fundamentally shape the design (latency, privacy, scale).

---

## Step 2: Define Metrics

**Goal:** Establish how you'll measure success at every level — offline, online, and business.

### Three Layers of Metrics

| Layer | Examples | When It Matters |
|---|---|---|
| **Offline** | AUC, NDCG, RMSE, F1, perplexity | Model development, iteration speed |
| **Online** | CTR, conversion rate, dwell time, latency p99 | Real-world performance via A/B tests |
| **Business** | Revenue, user retention, DAU, cost savings | Stakeholder alignment |

### Tips

- **Start with the business metric and work backwards.** If the goal is revenue, your offline metric should correlate with revenue, not just accuracy.
- **Propose a primary metric and 2–3 guardrail metrics.** Example: optimize CTR, but guardrail against latency regression and diversity loss.
- **Discuss metric trade-offs explicitly.** Precision vs. recall matters in fraud detection — which matters more here?

### Common Mistakes

- Only mentioning accuracy/AUC without connecting to business value.
- Ignoring latency and cost as metrics — they are in production.
- Not discussing how offline metrics might diverge from online performance.

---

## Step 3: Data — Sources, Labeling, Pipelines

**Goal:** Describe the data lifecycle from raw signals to training-ready datasets.

### Key Topics

- **Data sources:** User logs, third-party APIs, internal databases, crowdsourcing.
- **Labeling strategy:** Implicit signals (clicks, views) vs. explicit labels (ratings, human annotation). Consider label latency — how quickly can you get ground truth?
- **Data volume & quality:** How much data? What's the class balance? How noisy are the labels?
- **Pipeline:** ETL/ELT, feature store, training data generation. Batch vs. streaming.
- **Privacy & compliance:** PII handling, data retention policies, consent.

### Tips

- **Discuss cold-start early.** New users or items have no history — how do you handle them?
- **Talk about data freshness.** Does the model need real-time features or can it rely on daily snapshots?
- **Mention data validation.** Schema checks, distribution monitoring, and anomaly detection on incoming data.

### Common Mistakes

- Ignoring label noise and its impact on model quality.
- Not discussing how training data differs from serving data (skew).
- Assuming unlimited, clean, labeled data exists.

---

## Step 4: Feature Engineering

**Goal:** Design the feature pipeline that transforms raw data into model inputs.

### Feature Categories

- **User features:** Demographics, historical behavior, session context.
- **Item/Content features:** Metadata, embeddings, popularity signals.
- **Contextual features:** Time of day, device, location, recent interactions.
- **Cross features:** User-item interactions, co-occurrence statistics.

### Tips

- **Distinguish between features available at training time vs. serving time.** A feature you can compute offline but not at inference is useless for real-time models.
- **Discuss feature freshness.** Embeddings recomputed daily? User stats updated hourly?
- **Mention embedding tables and dimensionality.** High-cardinality categorical features need embedding lookups — discuss memory and lookup latency.

### Common Mistakes

- Designing features that leak future information (data leakage).
- Over-engineering features without considering serving cost.
- Not versioning features or tracking feature lineage.

---

## Step 5: Model Selection & Architecture

**Goal:** Propose a model that fits the problem's constraints, not just one that maximizes accuracy.

### Decision Framework

| Consideration | Questions to Ask |
|---|---|
| **Complexity** | Is a simple baseline (logistic regression, gradient-boosted trees) sufficient? |
| **Latency** | Can you afford a two-tower neural net, or do you need something faster? |
| **Interpretability** | Do stakeholders need to understand why a decision was made? |
| **Data regime** | Do you have millions of labels or hundreds? |

### Tips

- **Always propose a baseline first.** "I'd start with a gradient-boosted tree as a strong baseline, then explore a neural approach if we need richer representations." This shows engineering judgment.
- **Justify the architecture, don't just name it.** Explain *why* a two-tower model for retrieval, or *why* cross-encoders for re-ranking.
- **Discuss the full pipeline, not just one model.** A recommendation system might have retrieval → filtering → ranking → re-ranking → business logic.

### Common Mistakes

- Jumping to transformers/deep learning without justifying why a simpler model won't work.
- Presenting a model as a black box without discussing inputs, outputs, and training signal.
- Ignoring the retrieval-vs-ranking distinction in recommendation or search problems.

---

## Step 6: Training Strategy

**Goal:** Define how the model will be trained, updated, and optimized.

### Key Topics

- **Loss function:** Cross-entropy, pairwise ranking loss, MSE — match it to your metric.
- **Optimization:** Learning rate schedules, warmup, gradient clipping.
- **Infrastructure:** Distributed training (data parallelism vs. model parallelism), GPU/TPU selection.
- **Iteration cadence:** How often is the model retrained? Daily? Weekly? Continuously?
- **Experimentation:** How do you run A/B tests? What's the holdout strategy?

### Tips

- **Mention class imbalance handling.** Oversampling, undersampling, focal loss, or weighted cross-entropy.
- **Discuss transfer learning if relevant.** Pre-trained embeddings or fine-tuned LLMs can drastically reduce data requirements.
- **Talk about training-serving skew prevention.** Shared feature pipelines, consistent preprocessing.

### Common Mistakes

- Ignoring how often the model needs to be retrained for freshness.
- Not discussing the computational cost of training at scale.
- Skipping the discussion of hyperparameter tuning strategy.

---

## Step 7: Serving & Inference

**Goal:** Design the production serving system that delivers predictions at scale.

### Key Topics

- **Architecture:** Online serving (REST/gRPC), batch prediction, or near-real-time (streaming).
- **Latency optimization:** Model distillation, quantization, caching, feature pre-computation.
- **Scaling:** Auto-scaling policies, load balancing, multi-region deployment.
- **Fallbacks:** What happens when the model fails? Default recommendations, rule-based fallbacks.

### Tips

- **Draw the request flow.** User request → feature lookup → model inference → post-processing → response. Call out each component.
- **Discuss caching explicitly.** Predictions for popular items can be cached; cold items need fresh inference.
- **Mention model versioning and rollback.** How do you deploy a new model without downtime? Shadow mode, canary deployment, blue-green.

### Common Mistakes

- Designing for accuracy only and ignoring latency budgets.
- Not discussing what happens when the model service is down.
- Forgetting about feature serving infrastructure (feature store, online lookups).

---

## Step 8: Evaluation & Iteration

**Goal:** Define how you'll validate the system works in production and improve it over time.

### Key Topics

- **Offline evaluation:** Holdout test set, cross-validation, time-based splits for temporal data.
- **Online evaluation:** A/B testing framework, metric significance, experiment duration.
- **Iterating on failures:** Error analysis — where does the model fail? What data or features would fix it?

### Tips

- **Emphasize time-based splits** for any problem with temporal dynamics. Random splits can leak future information.
- **Discuss the A/B test design.** Sample size, metric selection, guardrail checks, and when to call a winner.
- **Talk about human evaluation** when automated metrics aren't sufficient (e.g., generated text quality).

### Common Mistakes

- Using random train/test splits on temporal data.
- Not discussing how to close the loop from online metrics back to model improvements.
- Ignoring the statistical power needed for A/B test significance.

---

## Step 9: Failure Modes & Monitoring

**Goal:** Anticipate what can go wrong and design guardrails.

### Key Failure Modes

- **Data drift:** Input distribution shifts over time (e.g., seasonal behavior changes).
- **Concept drift:** The relationship between features and labels changes.
- **Feature pipeline failures:** Stale features, missing data, schema changes.
- **Adversarial inputs:** Spam, click fraud, manipulated content.
- **Cascading failures:** Model latency spike causes timeouts, retries amplify load.

### Monitoring Checklist

- **Data quality:** Distribution checks, null rates, schema validation.
- **Model performance:** Metric tracking over time, alerting on degradation.
- **System health:** Latency percentiles, error rates, throughput, resource utilization.
- **Business impact:** Revenue, engagement, and user satisfaction trends.

### Tips

- **Propose specific alerts, not just "monitor things."** E.g., "Alert if p99 latency exceeds 200ms for 5 minutes" or "Alert if prediction distribution shifts by more than 2 standard deviations."
- **Discuss rollback triggers.** What signal would cause you to revert to the previous model?
- **Mention shadow mode for new models.** Run the new model in parallel, log predictions, and compare before switching traffic.

### Common Mistakes

- Treating deployment as the finish line — production ML is where the work begins.
- Not discussing what happens when monitoring detects an issue.
- Ignoring feedback loops (e.g., a recommender that over-promotes popular items, making them even more popular).

---

## Putting It All Together

The framework is a **menu, not a script.** In a real interview, your interviewer will steer you toward specific areas. The key is to:

1. **Hit every step briefly** in the first 20 minutes to show breadth.
2. **Go deep on 2–3 areas** based on interviewer interest and the problem's critical path.
3. **Connect the steps** — your model choice should flow from your metrics, your serving design should respect your latency constraints, your monitoring should catch the failure modes you identified.

Practice this framework on 5–10 different problem types (recommendation, search ranking, fraud detection, content moderation, ads click prediction) until the structure becomes second nature. The goal isn't to memorize steps — it's to internalize the *way of thinking* so you can adapt in real time.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "During a 45-minute ML system design interview, what is the recommended time allocation strategy?", "options": ["Spend equal time on all 9 steps regardless of interviewer engagement", "Skip the clarification step to save time for the model architecture discussion", "Cover all steps briefly in the first 20 minutes, then go deep on 2-3 areas based on interviewer interest", "Spend 30 minutes on model selection and the remaining 15 on serving"], "correct": 2, "explanation": "The framework recommends hitting every step briefly to demonstrate breadth in the first 20 minutes, then going deep on 2-3 areas based on interviewer interest and the problem&#39;s critical path. This shows both systematic thinking and the ability to prioritize. Spending too long on one step without coverage signals a narrow understanding."}, {"question": "You are designing a fraud detection system. Your offline metric is AUC = 0.95, but the business team reports that fraud losses have not decreased after deployment. What is the most likely explanation?", "options": ["The AUC metric is computed incorrectly", "The offline AUC does not account for the precision-recall trade-off that matters for fraud — high recall at an acceptable precision is the actual business requirement", "The model needs more training data", "The serving infrastructure is dropping predictions"], "correct": 1, "explanation": "AUC measures overall ranking quality but does not capture the precision-recall trade-off that directly impacts business outcomes. In fraud detection, missing a fraud case (low recall) has a much higher cost than a false alarm (low precision). The offline metric must align with the business metric — optimizing for high recall at an acceptable precision threshold, not just overall AUC."}, {"question": "Why should you always propose a baseline model first in an ML system design interview?", "options": ["Baseline models are always sufficient for production", "Interviewers only want to hear about simple models", "It saves time in the discussion", "It demonstrates engineering judgment and provides a reference point to justify more complex architectures"], "correct": 3, "explanation": "Proposing a baseline (e.g., logistic regression or gradient-boosted trees) first shows practical engineering judgment — you understand that simpler models are easier to debug, deploy, and maintain. It also creates a concrete reference point: you can then explain what specific capability a more complex model adds (richer representations, better generalization) and justify the added complexity."}, {"question": "What is the most common mistake when evaluating models with temporal data?", "options": ["Using random train/test splits instead of time-based splits, which leaks future information into training", "Using too small a test set", "Evaluating only on accuracy instead of AUC", "Not running enough A/B tests"], "correct": 0, "explanation": "Random splits on temporal data allow the model to train on future data and evaluate on past data, which is unrealistic and inflates metrics. Time-based splits (train on data before time T, test on data after time T) mirror how the model will actually be used in production and give a realistic estimate of performance."}, {"question": "When designing a serving system, why should you explicitly discuss fallback strategies?", "options": ["Fallbacks are only needed for experimental models", "Production systems must degrade gracefully when the model service fails — returning default recommendations or rule-based results is better than complete failure", "Fallbacks eliminate the need for monitoring", "Interviewers always ask about fallbacks as a standard question"], "correct": 1, "explanation": "In production, model services can fail due to infrastructure issues, latency spikes, or dependency failures. A well-designed serving system has fallback strategies (default recommendations, cached results, rule-based systems) that ensure the user experience degrades gracefully rather than failing completely. This is a hallmark of production-readiness thinking."}]'></div>

<div class="flashcard-deck" data-deck-id="design-framework" data-cards='[
  {"front": "What is the 9-step ML system design framework used in interviews?", "back": "Clarify requirements, define metrics, data strategy, feature engineering, model selection, training strategy, serving and inference, evaluation and iteration, failure modes and monitoring."},
  {"front": "What is the recommended time allocation for a 45-minute ML design interview?", "back": "Spend 3-5 minutes on each step, covering all briefly in the first 20 minutes, then go deep on 2-3 areas based on interviewer interest."},
  {"front": "Why should you always propose a baseline model first?", "back": "It demonstrates engineering judgment and provides a reference point to justify more complex architectures if needed."},
  {"front": "What is the most common mistake when evaluating models with temporal data?", "back": "Using random train/test splits instead of time-based splits, which leaks future information into training and inflates metrics."},
  {"front": "Why should you discuss fallback strategies in a serving system?", "back": "Production systems must degrade gracefully when the model service fails -- returning defaults or rule-based results is better than complete failure."},
  {"front": "What are the three layers of metrics every ML system needs?", "back": "Offline metrics (AUC, NDCG), online metrics (CTR, conversion), and business metrics (revenue, retention)."}
]'></div>
