---
title: Monitoring & Iteration
tags:
  - ml-system-design
  - framework
  - monitoring
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Monitoring & Iteration

Step 8 of the ML system design framework. Anticipating what can go wrong, detecting it when it does, and building the feedback loops that drive continuous improvement. Deployment is not the finish line — production ML is where the real work begins.

???+ eli5 "🧸 Explain Like I'm 5"
    A model that worked great last month can go stale as the world changes — user behavior shifts, new slang appears, prices move. Monitoring catches this before it hurts users: you track model outputs, data distributions, and business metrics every day. When something drifts, you retrain. It's like a car's dashboard: you don't stare at it constantly, but if a warning light comes on you stop and fix it before the engine fails.

---

```mermaid
stateDiagram-v2
    [*] --> Healthy: Deployed model
    Healthy --> DataDrift: Input distribution change
    Healthy --> ConceptDrift: Label relationship change
    DataDrift --> Degraded: Accuracy drops
    ConceptDrift --> Degraded: Accuracy drops
    Degraded --> Investigation: Root cause analysis
    Investigation --> Retrain: Fix identified
    Investigation --> Rollback: Revert to stable
    Retrain --> Staging: New version
    Staging --> Healthy: Deploy fix
    Healthy --> [*]: Retirement
```

## Why ML Models Degrade

Unlike traditional software, ML models degrade silently over time because the world changes but the model doesn't (until you retrain it).

```mermaid
flowchart TD
    DEPLOY["Model Deployed\n(performs well)"] --> TIME["Time Passes"]
    TIME --> DD["Data Drift\n(input distribution changes)"]
    TIME --> CD["Concept Drift\n(feature-label relationship changes)"]
    TIME --> FD["Feature Drift\n(feature pipeline changes)"]
    TIME --> LD["Label Drift\n(labeling criteria changes)"]
    DD --> DEGRADE["Model Performance\nDegrades"]
    CD --> DEGRADE
    FD --> DEGRADE
    LD --> DEGRADE
    DEGRADE --> DETECT["Detection &\nRetraining"]

    style DEPLOY fill:#50B86C,color:#fff
    style DEGRADE fill:#D9534F,color:#fff
    style DETECT fill:#4A90D9,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Types of Drift

| Drift Type | What Changes | Example | Detection |
|---|---|---|---|
| **Data drift** (covariate shift) | Distribution of input features P(X) | Pandemic changes shopping patterns; new product categories appear | Compare feature distributions (KS test, PSI) |
| **Concept drift** | Relationship between features and labels P(Y\|X) | Spam patterns evolve; user preferences shift seasonally | Monitor prediction accuracy over time |
| **Feature drift** | Feature pipeline changes, missing features, schema changes | A feature source goes down; data format changes | Schema validation, null rate monitoring |
| **Label drift** | Distribution of labels P(Y) | Fraud rate changes; new content moderation policy | Compare label distributions over time |

Common causes include seasonality (predictable), user behavior change (gradual), product changes and external events (sudden), and adversarial adaptation (gradual arms race).

---

## Drift Detection

### Statistical Tests

| Method | What It Tests | Strengths | Weaknesses |
|---|---|---|---|
| **Kolmogorov-Smirnov (KS) test** | Two samples from same distribution? | Non-parametric, no distribution assumption | Sensitive to sample size, univariate |
| **Population Stability Index (PSI)** | Magnitude of distribution shift | Simple threshold (> 0.2 = significant) | Requires binning, loses granularity |
| **Chi-squared test** | Categorical distribution change | Good for categorical features | Requires sufficient sample per bin |
| **Jensen-Shannon divergence** | Difference between distributions | Symmetric, bounded [0,1] | Requires density estimation |
| **Page-Hinkley test** | Detect change points in streaming data | Online, real-time | Sensitive to threshold tuning |

### PSI Calculation

PSI is the most common drift metric: `PSI = Σ (Actual% - Expected%) × ln(Actual% / Expected%)`. Below 0.1 is stable, 0.1–0.2 warrants investigation, above 0.2 triggers retraining.

### What to Monitor

| Signal | Method | Frequency |
|---|---|---|
| **Feature distributions** | PSI, KS test per feature | Daily |
| **Prediction distribution** | Histogram comparison | Hourly |
| **Label distribution** | PSI on labels (when available) | Daily |
| **Feature missing rates** | Null rate per feature | Real-time |
| **Feature freshness** | Time since last update per feature | Real-time |

---

## Performance Monitoring

Beyond drift, you need to track how well the model is actually performing.

### Monitoring Dashboard

```mermaid
flowchart LR
    subgraph "System Health"
        L["Latency\np50, p95, p99"]
        E["Error Rate\n4xx, 5xx"]
        T["Throughput\nQPS"]
        R["Resource Usage\nCPU, GPU, Memory"]
    end
    subgraph "Model Quality"
        A["Accuracy\n(AUC, NDCG, RMSE)"]
        P["Prediction\nDistribution"]
        C["Calibration\n(are probabilities accurate?)"]
        S["Slice-based\nPerformance"]
    end
    subgraph "Business Impact"
        BIZ["Revenue, CTR,\nConversion, Retention"]
        UX["User Complaints,\nBounce Rate"]
        COST["Inference Cost\nper Prediction"]
    end

    style L fill:#4A90D9,color:#fff
    style A fill:#E8A838,color:#fff
    style BIZ fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Metric | What It Tells You | Alert Threshold |
|---|---|---|
| **Latency p99** | Tail latency for user experience | > SLA (e.g., 200ms) for 5 min |
| **Error rate** | Service health | > 2x baseline for 2 min |
| **Prediction distribution** | Model stability (are predictions shifting?) | > 2σ shift from baseline |
| **Feature null rate** | Pipeline health | > 5% for any feature |
| **Online metric (CTR, etc.)** | Real-world model quality | > 3σ drop from baseline |

---

## Alerting

Good alerting catches real problems. Bad alerting creates pager fatigue that causes teams to ignore alerts.

### Threshold vs Anomaly-Based Alerting

| Approach | How It Works | Pros | Cons |
|---|---|---|---|
| **Static threshold** | Alert if metric > X | Simple, predictable | Doesn't adapt to natural variation |
| **Dynamic threshold** | Alert if metric > rolling mean + kσ | Adapts to trends/seasonality | More complex to configure |
| **Anomaly detection** | ML-based anomaly detection on metrics | Catches novel patterns | Can be noisy, needs tuning |

### Pager Fatigue Prevention

| Strategy | Description |
|---|---|
| **Use rolling baselines** | Compare to last 7 days, not a fixed number |
| **Aggregate before alerting** | Alert on 5-min aggregates, not individual requests |
| **Severity levels** | P0 (page immediately), P1 (page during business hours), P2 (ticket) |
| **Auto-resolve** | Don't alert if the issue resolves within the window |
| **Suppress during maintenance** | Known deploys, scheduled retraining |
| **Alert on causes, not symptoms** | Alert on "feature X is 40% null" not "CTR dropped" |

### Alert Hierarchy

```mermaid
flowchart TD
    SIGNAL["Metric Deviates"] --> SEV{"Severity?"}
    SEV -->|"Critical\n(Error rate > 5%)"| P0["P0: Page on-call\nImmediate response"]
    SEV -->|"Warning\n(Metric > 2σ)"| P1["P1: Slack alert\nInvestigate within 1 hour"]
    SEV -->|"Info\n(Metric > 1σ)"| P2["P2: Ticket\nReview next business day"]

    style SIGNAL fill:#4A90D9,color:#fff
    style P0 fill:#D9534F,color:#fff
    style P1 fill:#E8A838,color:#fff
    style P2 fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Feedback Loops

ML systems influence the data they're trained on. This creates feedback loops that can amplify biases or degrade performance.

### Types of Feedback Loops

| Type | Mechanism | Example | Risk |
|---|---|---|---|
| **Positive (amplifying)** | Model output influences future training data | Recommender shows popular items → they get more clicks → model recommends them more | Popularity bias, filter bubbles |
| **Negative (correcting)** | Model errors create data that helps fix the error | Fraud model blocks fraud → fraudsters adapt → new fraud data trains model | Arms race, model lag |
| **Implicit** | Model changes user behavior over time | Autocomplete influences what people search for | Distribution shift, bias |

### Explicit vs Implicit Feedback

| Feedback Type | Signal | Strengths | Weaknesses |
|---|---|---|---|
| **Explicit** | Ratings, likes, thumbs up/down | Clear intent | Sparse, biased (only extreme users rate) |
| **Implicit** | Clicks, dwell time, purchases, skips | Abundant, natural | Noisy (click ≠ satisfaction), position bias |

### Breaking Harmful Feedback Loops

| Strategy | How It Works |
|---|---|
| **Exploration** | Show a fraction of users non-optimal items (ε-greedy, Thompson sampling) |
| **Position debiasing** | Account for position bias in click data (inverse propensity weighting) |
| **Diversity injection** | Re-rank to ensure diverse content in recommendations |
| **Counterfactual evaluation** | Evaluate model using logged data with importance weighting |

---

## Retraining Strategies

When and how often you retrain is a critical design decision.

### Retraining Approaches

```mermaid
flowchart TD
    START["Model Performance\nMonitoring"] --> CHECK{"Performance\nDegraded?"}
    CHECK -->|"Yes"| TRIGGER["Triggered\nRetraining"]
    CHECK -->|"No"| SCHEDULED["Continue\nScheduled Retraining"]
    TRIGGER --> RETRAIN["Retrain on\nRecent Data"]
    SCHEDULED --> RETRAIN
    RETRAIN --> VAL["Validate\nOffline + Shadow"]
    VAL --> DEPLOY{"Better?"}
    DEPLOY -->|"Yes"| SHIP["Deploy New Model"]
    DEPLOY -->|"No"| KEEP["Keep Current Model"]

    style START fill:#4A90D9,color:#fff
    style TRIGGER fill:#D9534F,color:#fff
    style SCHEDULED fill:#E8A838,color:#fff
    style SHIP fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Strategy | When to Retrain | Pros | Cons |
|---|---|---|---|
| **Scheduled** | Fixed cadence (daily, weekly) | Predictable, simple | May retrain unnecessarily or miss drift |
| **Triggered** | When drift/performance threshold hit | Responsive to actual degradation | Requires robust monitoring |
| **Online learning** | Continuously, on each new data point | Always fresh | Complex, risk of instability |
| **Hybrid** | Scheduled + triggered override | Best of both | More infrastructure |

### Retraining Data Window

| Window | When to Use | Risk |
|---|---|---|
| **Full history** | Stable domains, large compute budget | Slow, includes stale patterns |
| **Rolling window** (e.g., last 90 days) | Most production systems | May lose long-term patterns |
| **Importance-weighted** | Emphasize recent data, retain older | More complex, needs tuning |
| **Curated** | Manually select representative data | Labor-intensive, subjective |

### Online Learning

Online learning updates model parameters incrementally as new data arrives, without full retraining.

| Aspect | Batch Retraining | Online Learning |
|---|---|---|
| **Freshness** | Hours to days stale | Seconds to minutes stale |
| **Stability** | High | Lower — can drift or oscillate |
| **Complexity** | Simple pipeline | Complex, needs careful monitoring |
| **Best for** | Most ML systems | High-velocity data (ads, fraud, news) |

---

## Model Debugging

When the model underperforms, systematic debugging beats ad-hoc tweaking.

### Error Analysis

1. **Sample errors.** Pull 100–200 misclassified examples.
2. **Categorize.** Group errors by type (false positives vs false negatives), by feature patterns, by user segment.
3. **Prioritize.** Which error category has the highest impact?
4. **Hypothesize.** What data, features, or model change would fix this category?
5. **Test.** Implement the fix and measure improvement on that slice.

### Slice-Based Evaluation

Overall metrics can hide poor performance on important subgroups.

| Slice Dimension | Why It Matters | Example |
|---|---|---|
| **User segment** | New vs returning users behave differently | Model may work great for power users, fail for new users |
| **Geography** | Regional differences in behavior | US vs EU vs APAC performance |
| **Device** | Mobile vs desktop interactions differ | Mobile users have shorter sessions |
| **Content type** | Different content categories | Model works for popular items, fails for niche |
| **Time period** | Weekend vs weekday, seasonal | Model trained on summer data fails in winter |
| **Demographic** | Fairness across groups | Must ensure equitable performance |

**Interview tip:** Always mention slice-based evaluation. "I'd break down model performance by user segment, device, and geography to identify where the model underperforms."

---

## Logging for ML

Good logging is the foundation of debugging, monitoring, and iteration.

### What to Log

| Log Type | Content | Purpose |
|---|---|---|
| **Request logs** | Input features, model version, timestamp | Debugging, retraining data |
| **Prediction logs** | Model output, confidence score | Monitoring, comparison |
| **Feature logs** | Computed feature values | Detect training-serving skew |
| **Feedback logs** | User actions (clicks, purchases) | Ground truth for evaluation |
| **System logs** | Latency, errors, resource usage | Operational monitoring |

### Logging Best Practices

| Practice | Why |
|---|---|
| **Log features at serving time** | Detect training-serving skew |
| **Log model version with every prediction** | Tie predictions back to model |
| **Sample logs, don't drop them** | 1% sampling is better than nothing |
| **Include request ID** | Link request → features → prediction → feedback |
| **Store raw inputs, not just features** | Re-derive features if pipeline changes |

---

## GenAI Monitoring

Generative AI introduces monitoring challenges that traditional ML doesn't face.

### Hallucination Detection

| Method | Description | Reliability |
|---|---|---|
| **Self-consistency** | Ask the same question multiple times, flag inconsistent answers | Moderate — catches random hallucinations |
| **Retrieval verification** | Check if generated claims are supported by retrieved documents | High for RAG systems |
| **Knowledge base lookup** | Verify facts against a trusted KB | High when KB is comprehensive |
| **LLM-as-judge** | Use a larger model to fact-check a smaller model | Moderate — depends on judge quality |
| **User feedback** | "Was this helpful?" + thumbs down analysis | High signal but sparse |

### Prompt Injection Monitoring

| Signal | What to Monitor | Action |
|---|---|---|
| **Unusual prompt patterns** | Inputs that look like system prompts or jailbreaks | Flag, log, potentially block |
| **Output policy violations** | Responses that violate content policy | Block response, log for analysis |
| **Token usage spikes** | Sudden increase in input/output tokens | Investigate for abuse |
| **Repetitive queries** | Same query from many users (bot behavior) | Rate limit, investigate |

### Cost Tracking

LLM costs are significant and variable. Track them aggressively.

| Metric | What to Track | Why |
|---|---|---|
| **Tokens per request** | Input + output tokens | Direct cost driver |
| **Cost per request** | Tokens × price per token | Budget management |
| **Cost per user** | Aggregated cost by user/tenant | Identify heavy users, enforce limits |
| **Cost per task type** | Group by use case | Identify expensive task types |
| **Cache hit rate** | % of requests served from prompt cache | Cost optimization metric |

---

## Continuous Improvement: The ML Flywheel

The best ML systems create a self-reinforcing cycle where better models generate better data that trains even better models.

```mermaid
flowchart TD
    MODEL["Deploy Model"] --> SERVE["Serve Predictions\n(to users)"]
    SERVE --> FEEDBACK["Collect User\nFeedback"]
    FEEDBACK --> DATA["Enrich\nTraining Data"]
    DATA --> TRAIN["Retrain\nModel"]
    TRAIN --> EVAL["Evaluate\n(offline + online)"]
    EVAL --> MODEL

    style MODEL fill:#4A90D9,color:#fff
    style SERVE fill:#E8A838,color:#fff
    style FEEDBACK fill:#D9534F,color:#fff
    style DATA fill:#50B86C,color:#fff
    style TRAIN fill:#50B86C,color:#fff
    style EVAL fill:#4A90D9,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### The Flywheel Components

| Component | What It Does | Key Metric |
|---|---|---|
| **Model serving** | Delivers predictions to users | Latency, throughput |
| **Feedback collection** | Captures user reactions (clicks, purchases, ratings) | Feedback coverage, signal quality |
| **Data enrichment** | Joins predictions with outcomes to create training data | Data freshness, label quality |
| **Retraining** | Updates the model with new data | Retraining frequency, model quality |
| **Evaluation** | Validates improvement before deployment | Offline/online metric correlation |

Accelerate the flywheel by investing in faster retraining pipelines, richer feedback signals (implicit + explicit), automated evaluation, a shared feature store, and an experiment platform that makes A/B testing cheap.

---

## Interview Angle

### What Interviewers Look For

1. **Drift awareness.** "I'd monitor feature distributions with PSI and trigger retraining when PSI exceeds 0.2 on key features."

2. **Monitoring specificity.** "I'd set up a dashboard with three layers: system health (latency, errors), model quality (prediction distribution, slice-based AUC), and business impact (CTR, revenue)."

3. **Retraining strategy.** "I'd start with weekly scheduled retraining on a 90-day rolling window, then add triggered retraining when drift thresholds are exceeded."

4. **Feedback loop awareness.** "I'd break popularity bias with exploration (ε-greedy) and diversity injection in re-ranking."

5. **Error analysis methodology.** "I'd sample errors, categorize by type and slice, and prioritize fixing the highest-impact category."

6. **GenAI monitoring.** "I'd track hallucination rate via retrieval verification, monitor prompt injection, and track cost per request."

### Common Questions

- "How would you detect and handle model degradation in production?"
- "Your model's offline metrics are stable but online metrics are declining. What's happening?"
- "How do you design a retraining pipeline?"
- "What monitoring would you set up for this system?"
- "How would you handle a feedback loop in a recommendation system?"
- "How do you monitor an LLM-based system for hallucinations and cost?"

### Red Flags to Avoid

- Treating deployment as the finish line.
- Not discussing specific monitoring signals — "we'll monitor the model" is not enough.
- Ignoring feedback loops — this is a classic systems thinking question.
- Not mentioning slice-based evaluation — overall metrics hide important failure modes.
- Forgetting about training-serving skew — it's the most common production ML bug.
- Not discussing cost monitoring for GenAI systems.
- Proposing retraining without discussing what data window to use.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the difference between data drift and concept drift?", "options": ["Data drift is a change in input features P(X); concept drift is a change in the feature-label relationship P(Y|X)", "Data drift only affects deep learning models; concept drift only affects tree ensembles", "Data drift requires retraining while concept drift can be ignored", "There is no meaningful difference — both terms describe the same phenomenon"], "correct": 0, "explanation": "Data drift (covariate shift) occurs when the distribution of input features P(X) changes, such as new product categories appearing. Concept drift occurs when the relationship between features and labels P(Y|X) changes, such as spam patterns evolving. Both degrade model performance but require different detection and mitigation strategies."}, {"question": "What PSI value threshold typically triggers model retraining?", "options": ["PSI below 0.1", "PSI between 0.1 and 0.2", "PSI above 0.2", "PSI exactly equal to 0.5"], "correct": 2, "explanation": "A PSI above 0.2 indicates a significant distribution shift that warrants retraining. PSI between 0.1 and 0.2 warrants investigation but may not require immediate action, and PSI below 0.1 indicates stable distributions."}, {"question": "Why is slice-based evaluation critical even when overall model metrics appear healthy?", "options": ["Slice-based evaluation is faster to compute than aggregate metrics", "Overall metrics can hide poor performance on important subgroups like new users or specific geographies", "Slices are required by regulatory frameworks for all ML deployments", "Aggregate metrics are always unreliable and should never be reported"], "correct": 1, "explanation": "Overall metrics like average AUC can mask significant performance differences across user segments, geographies, devices, or content types. A model may perform well for power users but fail for new users. Slice-based evaluation identifies these hidden failure modes."}, {"question": "What is the most effective strategy for breaking a positive feedback loop in a recommendation system?", "options": ["Train the model on a longer historical data window", "Use exploration strategies like epsilon-greedy or Thompson sampling to show non-optimal items", "Increase the model capacity to better capture user preferences", "Deploy the model more frequently to reduce staleness"], "correct": 1, "explanation": "Exploration strategies like epsilon-greedy and Thompson sampling deliberately show a fraction of users non-optimal items. This breaks the amplifying cycle where popular items get more exposure, which generates more clicks, which makes the model recommend them even more, leading to popularity bias and filter bubbles."}, {"question": "What is the primary difference between scheduled and triggered retraining?", "options": ["Scheduled retraining is always more expensive than triggered retraining", "Scheduled retraining runs at fixed intervals regardless of performance; triggered retraining activates when drift or performance thresholds are exceeded", "Triggered retraining requires no monitoring infrastructure", "Scheduled retraining uses more recent data than triggered retraining"], "correct": 1, "explanation": "Scheduled retraining runs at a fixed cadence (daily, weekly) which is predictable but may retrain unnecessarily or miss sudden drift. Triggered retraining activates when monitoring detects that drift or performance degradation has crossed a threshold, making it more responsive but requiring robust monitoring infrastructure."}]'></div>

<div class="flashcard-deck" data-deck-id="monitoring-and-iteration" data-cards='[
  {"front": "What is the difference between data drift and concept drift?", "back": "Data drift changes input features P(X); concept drift changes the feature-label relationship P(Y|X). Both degrade performance."},
  {"front": "What PSI value threshold typically triggers model retraining?", "back": "PSI above 0.2 indicates significant distribution shift warranting retraining. 0.1-0.2 warrants investigation."},
  {"front": "Why is slice-based evaluation critical even when overall metrics look healthy?", "back": "Overall metrics can hide poor performance on important subgroups like new users, specific geographies, or device types."},
  {"front": "What is the most effective strategy for breaking positive feedback loops in recommenders?", "back": "Exploration strategies like epsilon-greedy or Thompson sampling that deliberately show non-optimal items to break the popularity amplification cycle."},
  {"front": "What is the difference between scheduled and triggered retraining?", "back": "Scheduled runs at fixed intervals; triggered activates when drift or performance thresholds are exceeded, requiring robust monitoring."},
  {"front": "What should be logged for ML systems to enable debugging?", "back": "Request logs (features, model version), prediction logs (output, confidence), feature logs (detect skew), feedback logs (user actions), and system logs (latency, errors)."}
]'></div>
