---
title: Online-Offline Consistency
tags:
  - ml-system-design
  - infrastructure
  - training-serving-skew
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Online-Offline Consistency

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Feature Platforms](feature-platforms.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Online-offline consistency means the model sees the exact same features during training as it does when making live predictions. If training uses "average rating over all history" but production uses "average rating from the last 90 days," the model is trying to predict using signals it was never trained on — like a chef learning to cook with one set of ingredients but being handed completely different ones at service time. Even small inconsistencies compound into large accuracy drops.

```mermaid
sequenceDiagram
    participant T as Training Pipeline
    participant O as Online Service
    participant F as Feature Store
    participant C as Comparator

    T->>F: Compute offline features
    O->>F: Compute online features
    F->>C: Offline values
    F->>C: Online values
    C->>C: Compare distributions
    alt Skew detected
        C->>T: Alert: feature mismatch
        C->>O: Alert: serving differs
    else Consistent
        C-->>T: All good
    end
```

## The Training-Serving Skew Problem

Training-serving skew is the #1 silent killer of production ML models. It occurs when the data a model sees during training differs from what it sees during serving — not because the world changed, but because the computation changed.

> A model that performs at 95% AUC in the notebook can drop to 70% in production if features are computed differently.

### Types of Skew

| Type | Description | Example |
|------|-------------|---------|
| **Feature computation skew** | Different code paths for training vs. serving | Training uses Spark SQL, serving uses Python |
| **Data timing skew** | Serving uses data not available at training time | Training includes future data via leaky joins |
| **Data distribution skew** | Production data differs from training data | New user segment not in training set |
| **Preprocessing skew** | Different normalization, encoding, or cleaning | Training normalizes per-batch, serving uses global stats |

---

## Sources of Skew

### Different Code Paths

The most common source: training features are computed in Spark/SQL, but serving features are computed in Python/Java.

```mermaid
graph TB
    subgraph "Training Path"
        RAW_T[Raw Data] --> SPARK[Spark Job<br/>PySpark SQL]
        SPARK --> FEAT_T[Feature Values<br/>for Training]
    end

    subgraph "Serving Path"
        RAW_S[Raw Data] --> PYTHON[Python Function<br/>custom code]
        PYTHON --> FEAT_S[Feature Values<br/>for Serving]
    end

    FEAT_T -.->|"SAME feature,<br/>DIFFERENT values"| FEAT_S

linkStyle default stroke:#888,stroke-width:1.5px;
```

Example: A `purchase_count_7d` feature:
- **Training Spark**: `count(*) WHERE purchase_date >= event_date - INTERVAL 7 DAYS` (uses event_date)
- **Serving Python**: `count(*) WHERE purchase_date >= today() - timedelta(days=7)` (uses today)

These produce different values because `today()` is not the same as `event_date`.

### Data Timing

Training data often includes information from the future that would not be available at prediction time:

| Skew | Training | Serving | Impact |
|------|----------|---------|--------|
| **Leaky feature** | Uses user's total spend (includes future) | Uses current spend (only past) | Over-optimistic training |
| **Stale online store** | Features computed daily | Features served hourly | Serving features are older |
| **Different timezones** | Training uses UTC | Serving uses local time | Off-by-one-day errors |

### Feature Computation Differences

Even small differences in implementation cause skew:

| Difference | Training | Serving | Skew |
|------------|----------|---------|------|
| **Null handling** | Replace with 0 | Replace with -1 | Model sees different values |
| **Rounding** | `round(x, 2)` | `round(x, 4)` | Floating point differences |
| **Time windows** | Calendar days (midnight) | Rolling 24 hours | Different aggregation boundaries |
| **Deduplication** | Distinct events | All events | Count inflation |

---

## Detection

### Online vs. Offline Re-Scoring

The gold standard for detecting skew: take production requests, re-score them with the training feature pipeline, and compare.

```mermaid
graph TB
    REQ[Production Request] --> SERVE[Online Serving<br/>online features]
    REQ --> RECOMPUTE[Offline Recompute<br/>Spark features]
    SERVE --> COMPARE[Compare Predictions]
    RECOMPUTE --> COMPARE
    COMPARE --> REPORT[Skew Report<br/>distribution of differences]

linkStyle default stroke:#888,stroke-width:1.5px;
```

```python
def detect_skew(production_requests, feature_store, spark_features):
    """Compare online vs offline feature values for the same requests."""
    differences = []
    for req in production_requests:
        online_vals = feature_store.get_online_features(req.entity_id, req.features)
        offline_vals = spark_features.get(req.entity_id, req.timestamp)
        for feature_name in req.features:
            diff = online_vals[feature_name] - offline_vals[feature_name]
            differences.append((feature_name, diff))

    # Alert if mean absolute difference > threshold
    for feature_name in unique_features:
        mean_abs_diff = mean(abs(d) for f, d in differences if f == feature_name)
        if mean_abs_diff > THRESHOLD:
            alert(f"Skew detected: {feature_name} MAE = {mean_abs_diff}")
```

### Statistical Comparison

| Metric | What It Detects | Threshold |
|--------|----------------|-----------|
| **Mean absolute error** | Systematic bias | > 1% of feature range |
| **Correlation** | Rank-order differences | < 0.99 |
| **Distribution KS test** | Distribution shift | p < 0.01 |
| **Prediction difference** | Model output skew | > 0.5% AUC impact |

---

## Prevention Strategies

### Unified Feature Computation

The most effective prevention: compute features once, serve everywhere.

| Approach | How It Works | Tool |
|----------|-------------|------|
| **Feature store** | Single definition → offline + online store | Feast, Tecton |
| **Shared transform library** | Same Python/Java code for both paths | Custom shared package |
| **Compiled transforms** | Define in DSL, compile to Spark + serving | TFX Transform, dbt |

### Feature Store Approach

```python
# Single definition used for both training and serving
@feature(entity="user", online=True)
def purchase_count_7d(events, timestamp):
    return events.filter(events.purchase_date >= timestamp - 7d).groupby("user_id").count()
```

The feature store handles:
- **Training**: Materializes historical values with point-in-time correctness.
- **Serving**: Provides the latest value from the online store.

### Replay Testing

Replay testing simulates production conditions using historical data:

1. Take a production request from time T.
2. Fetch the features that were available in the online store at time T.
3. Fetch the features that would be computed by the training pipeline for time T.
4. Compare.

If the values match, your feature computation is consistent. If they diverge, you have skew.

```mermaid
sequenceDiagram
    participant Prod as Production
    participant Online as Online Store
    participant Replay as Replay Test
    participant Offline as Offline Store

    Prod->>Online: Request features at T
    Online->>Prod: Return features

    Replay->>Online: Get features at T
    Replay->>Offline: Get features for T
    Replay->>Replay: Compare values
    Replay->>Replay: Alert if divergence
```

---

## Time Travel

Time travel ensures features are served as they existed at a specific historical timestamp.

### Why Time Travel Matters

When generating training data for a churn prediction at time T:
- You must use features as they were at time T.
- You cannot use the user's total purchases including purchases made after T.
- You cannot use the user's current age (they were younger at T).

### Implementation

| Method | How It Works | Limitation |
|--------|-------------|------------|
| **Feature store PIT join** | Join features where `feature_timestamp <= event_timestamp` | Requires historical storage |
| **Snapshot tables** | Daily snapshots of all feature values | Storage expensive |
| **Delta Lake time travel** | Query data as of historical version | Requires Delta Lake |
| **Replay logs** | Record all feature values with timestamps | Event sourcing overhead |

### Point-in-Time Join

```sql
-- Generate training data with time-correct features
SELECT
    e.event_timestamp,
    e.user_id,
    e.label,
    f.purchase_count_7d,
    f.avg_order_value
FROM events e
JOIN LATERAL (
    SELECT *
    FROM feature_values
    WHERE entity_id = e.user_id
      AND feature_timestamp <= e.event_timestamp
    ORDER BY feature_timestamp DESC
    LIMIT 1
) f ON true
```

---

## GenAI-Specific Skew

LLM-based systems have their own forms of training-serving skew:

### Prompt Template Mismatches

| Skew | Training/Eval | Serving | Impact |
|------|---------------|---------|--------|
| **Prompt wording** | "Classify this review:" | "Analyze the sentiment of:" | Different model behavior |
| **Few-shot examples** | 3 examples in eval | 5 examples in production | Different context window |
| **System prompt** | Default system prompt | Custom system prompt | Different model persona |
| **Temperature** | Eval at temperature=0 | Serving at temperature=0.7 | Non-deterministic outputs |

### Context Window Differences

```mermaid
graph TB
    subgraph "Evaluation"
        E_CTX["Context: 5 documents<br/>500 tokens each"]
        E_MODEL[Model Response<br/>High quality]
    end

    subgraph "Production"
        P_CTX["Context: 20 documents<br/>2000 tokens each"]
        P_MODEL[Model Response<br/>Degraded quality]
    end

    E_MODEL -.->|"Different context<br/>= different behavior"| P_MODEL

linkStyle default stroke:#888,stroke-width:1.5px;
```

RAG systems are especially vulnerable: the evaluation may use 5 relevant documents, but production retrieval returns 20 documents of mixed relevance, diluting the model's attention.

### Model Version Drift

| Change | Impact | Mitigation |
|--------|--------|------------|
| **Provider updates base model** | Behavior changes without warning | Pin model version, regression test |
| **Fine-tune checkpoint** | New fine-tune may not generalize | A/B test before promoting |
| **Embedding model change** | All cached embeddings stale | Version embeddings, re-index |

### Preventing GenAI Skew

1. **Pin everything** — Lock model version, prompt template, temperature, and context size.
2. **Eval on production-like data** — Use production request distributions for evaluation, not synthetic data.
3. **Shadow mode** — Run production requests through both the new and old prompts, compare outputs.
4. **Regression suite** — Maintain a fixed test set that runs on every prompt or model change.

---

## Interview Angle

Online-offline consistency comes up when discussing **production ML bugs**, **feature engineering**, or **model degradation**. Key talking points:

- **Problem**: Training-serving skew is the #1 silent production ML bug — models degrade without any code change.
- **Detection**: Online vs. offline re-scoring, statistical comparison of feature distributions.
- **Prevention**: Unified feature computation (feature store), replay testing, shared transform libraries.
- **Time travel**: Serve features as of historical timestamp to prevent data leakage.
- **GenAI skew**: Prompt template mismatches, context window differences, model version drift.

---

## Common Follow-Up Questions

1. **How do you detect skew in production?**

   Periodically re-score production requests with the training pipeline and compare predictions. Large divergences indicate skew.
2. **What is the most common source of skew?**

   Null handling differences. Training replaces nulls with 0, serving replaces with -1, and the model treats these differently.
3. **How do you handle skew in real-time systems?**

   Use a feature store with streaming computation for both training and serving. Avoid separate code paths.
4. **Is some skew acceptable?**

   Minor floating-point differences (< 0.01%) are acceptable. Systematic differences in feature values (> 1%) must be fixed.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most common source of training-serving skew in production ML?", "options": ["Different model architectures between training and serving", "Feature computation skew — different code paths (Spark SQL vs Python) compute features differently for training vs serving", "Different data sources for training and serving", "Network latency between training and serving infrastructure"], "correct": 1, "explanation": "The most common source is different code paths: training features are computed in Spark/SQL while serving features are computed in Python/Java. Even small implementation differences (null handling, rounding, time windows) cause the model to see different values in production than training."}, {"question": "What is the gold standard method for detecting training-serving skew?", "options": ["Comparing model accuracy metrics", "Online vs. offline re-scoring — take production requests, re-score with the training pipeline, and compare predictions", "Monitoring CPU and memory usage", "Checking if the model loads without errors"], "correct": 1, "explanation": "The gold standard is to take production requests and re-score them with the training feature pipeline, then compare the feature values and predictions. Large divergences indicate skew. This is more reliable than just monitoring accuracy, which can mask skew with coincidental offsets."}, {"question": "What is point-in-time join and why is it critical for training data?", "options": ["Joining data at the current timestamp", "Joining features where feature_timestamp <= event_timestamp to prevent data leakage from future information", "Joining all available features regardless of timing", "Joining training and test data together"], "correct": 1, "explanation": "Point-in-time join ensures features are served as they existed at the event timestamp, not using future information. For churn prediction at time T, you must use features available at T, not the user&#39;s total purchases including those made after T. This prevents data leakage."}, {"question": "What GenAI-specific form of training-serving skew occurs with RAG systems?", "options": ["The LLM runs too slowly", "Context window differences — evaluation uses 5 relevant documents but production returns 20 documents of mixed relevance, diluting model attention", "The embedding model changes", "The prompt template is too long"], "correct": 1, "explanation": "RAG systems are vulnerable to context window skew: evaluation may use 5 highly relevant documents, but production retrieval returns 20 documents of mixed relevance. This dilutes the model&#39;s attention and degrades response quality. Prevention requires matching production retrieval characteristics during evaluation."}, {"question": "What is the recommended strategy for preventing GenAI training-serving skew?", "options": ["Use the most powerful model available", "Pin everything (model version, prompt template, temperature, context size), eval on production-like data, use shadow mode, and maintain a regression suite", "Change prompts frequently to improve results", "Only use synthetic evaluation data"], "correct": 1, "explanation": "Prevention requires: (1) pinning all variables (model version, prompt, temperature, context), (2) evaluating on production-like data distributions, (3) running new prompts in shadow mode alongside old ones, and (4) maintaining a fixed regression test set that runs on every change."}]'></div>

<div class="flashcard-deck" data-deck-id="online-offline-consistency" data-cards='[{"front": "What is the most common source of training-serving skew in production ML?", "back": "Feature computation skew - different code paths compute features differently for training vs serving. For example, training uses Spark SQL with event_date while serving uses Python with today(), producing systematically different values."}, {"front": "What is the gold standard method for detecting training-serving skew?", "back": "Online vs offline re-scoring: take production requests, re-score them with the training feature pipeline, and compare the feature values and predictions. Large divergences indicate skew that must be investigated."}, {"front": "What is point-in-time join and why is it critical?", "back": "Joining features where feature_timestamp <= event_timestamp to prevent data leakage from future information. For churn prediction at time T, you must use features as they existed at T, not including future purchases."}, {"front": "What is the most effective strategy for preventing training-serving skew?", "back": "Unified feature computation using a feature store - define each feature once and serve the same value to both training and serving pipelines. The feature store handles point-in-time correctness for training and latest-value retrieval for serving."}, {"front": "What are the GenAI-specific forms of training-serving skew?", "back": "Prompt template mismatches (different wording between eval and production), context window differences (5 docs in eval vs 20 in production), model version drift (provider updates base model without notice), and temperature differences."}, {"front": "How do you prevent GenAI skew in production?", "back": "Pin everything - lock model version, prompt template, temperature, and context size. Evaluate on production-like data distributions. Use shadow mode to run production requests through both old and new versions and compare outputs."}]'></div>

