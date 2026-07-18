---
title: Data Quality Systems
tags:
  - ml-system-design
  - infrastructure
  - data-quality
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Data Quality Systems

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Feature Platforms](feature-platforms.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Data quality systems are automated health checks that run on your data before it reaches your model. They ask: are any columns suddenly empty? Are values in an impossible range? Did record counts drop 40% overnight? Without these checks, bad data silently flows into training and makes your model worse — and you only find out weeks later when predictions degrade. Think of it as a smoke alarm for your data pipeline.

```mermaid
sequenceDiagram
    participant P as Pipeline
    participant DQ as Data Quality Monitor
    participant A as Alert System
    participant O as On-call Engineer
    participant M as Model

    P->>DQ: Feature batch
    DQ->>DQ: Validate schema
    DQ->>DQ: Check ranges
    DQ->>DQ: Detect drift
    alt Violation found
        DQ->>A: Fire alert
        A->>O: Notify
        O->>P: Fix upstream
    else All clear
        DQ->>M: Pass features
    end
```

## Why Data Quality for ML

ML models amplify data problems. A data quality issue that causes a 1% error in a dashboard can cause a 15% accuracy drop in a model because models learn spurious correlations from bad data.

> Garbage in, garbage out — but in ML, garbage in, garbage amplified.

Common data quality failures in ML:

| Failure | Example | Impact |
|---------|---------|--------|
| **Schema change** | Column `revenue` renamed to `amount` | Pipeline crashes, stale features |
| **Null explosion** | 40% of `user_age` suddenly null | Model degrades silently |
| **Distribution shift** | New pricing tier skews `order_value` | Model predictions drift |
| **Stale data** | Feature store not updated for 3 days | Model makes decisions on old data |
| **Duplicate records** | Events double-counted after upstream fix | Inflated training labels |

---

## Schema Validation

Schema validation catches structural changes before they reach models.

### What to Validate

| Check | Description | Example |
|-------|-------------|---------|
| **Column presence** | Required columns exist | `user_id`, `event_type`, `timestamp` must be present |
| **Data types** | Columns have expected types | `timestamp` is datetime, `amount` is float |
| **Nullability** | Null percentage within bounds | `user_id` must be 0% null, `address` can be 5% null |
| **Value ranges** | Numeric values within bounds | `age` between 0 and 150, `amount` >= 0 |
| **Cardinality** | Categorical values from known set | `country` in known ISO codes |
| **Referential integrity** | Foreign keys exist in parent table | `user_id` exists in users table |
| **Uniqueness** | Primary keys are unique | `order_id` has no duplicates |

### Schema Validation Pipeline

```mermaid
graph LR
    DATA[Incoming Data] --> SCHEMA[Schema Check]
    SCHEMA -->|Pass| STATS[Statistical Check]
    SCHEMA -->|Fail| REJECT[Reject + Alert]
    STATS -->|Pass| ACCEPT[Accept to Store]
    STATS -->|Fail| QUARANTINE[Quarantine + Review]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Statistical Monitoring

Beyond schema, monitor the statistical properties of your data.

### Feature Statistics

| Statistic | What It Catches | Threshold |
|-----------|----------------|-----------|
| **Mean** | Distribution shift | ± 3 standard deviations from baseline |
| **Median** | Outlier contamination | ± 3 MAD from baseline |
| **Standard deviation** | Variance change | 2x or 0.5x baseline |
| **Null rate** | Data pipeline break | > 2x baseline |
| **Unique count** | Cardinality explosion | > 5x baseline |
| **Min/Max** | Outlier injection | Outside historical range |

### Distribution Drift Detection

| Method | What It Measures | Best For |
|--------|-----------------|----------|
| **KL Divergence** | Difference between two distributions | Categorical features |
| **Jensen-Shannon Divergence** | Symmetric version of KL | Categorical, bounded |
| **Kolmogorov-Smirnov** | Max difference in CDFs | Continuous features |
| **Population Stability Index (PSI)** | Shift magnitude | Credit risk, regulatory |
| **Wasserstein Distance** | Earth mover's distance | Continuous, interpretable |

### PSI Calculation

```text
PSI = Σ (actual_% - expected_%) × ln(actual_% / expected_%)

PSI < 0.1  → No significant shift
PSI 0.1-0.25 → Moderate shift, investigate
PSI > 0.25 → Significant shift, alert
```

---

## Freshness Monitoring

ML features must be fresh enough for their use case:

| Use Case | Required Freshness | Alert If Stale |
|----------|-------------------|----------------|
| **Fraud detection** | < 1 minute | > 5 minutes |
| **Recommendations** | < 1 hour | > 4 hours |
| **Churn prediction** | < 24 hours | > 48 hours |
| **Quarterly forecasting** | < 1 week | > 2 weeks |

### Freshness Checks

```python
def check_freshness(table, expected_interval, alert_threshold):
    last_update = query(f"SELECT MAX(updated_at) FROM {table}")
    age = now() - last_update

    if age > expected_interval:
        log_warning(f"{table} is {age} old (expected: {expected_interval})")
    if age > alert_threshold:
        alert_oncall(f"CRITICAL: {table} stale for {age}")
        trigger_repair(table)
```

---

## Data Validation Tools

| Tool | Type | Key Strength |
|------|------|--------------|
| **Great Expectations** | Open-source | Declarative expectations, rich reporting |
| **Evidently** | Open-source | ML-specific drift detection |
| **TFX Data Validation** | Open-source (Google) | TensorFlow integration, anomaly detection |
| **Deequ** | Open-source (Amazon) | Spark-native, scalable |
| **Monte Carlo** | Managed | Data observability, automated lineage |
| **Bigeye** | Managed | Automated anomaly detection |

### Great Expectations

Declarative data validation with Python:

```python
import great_expectations as gx

context = gx.get_context()

# Define expectations
validator = context.sources.pandas_default.read_csv("orders.csv")
validator.expect_column_values_to_not_be_null("order_id")
validator.expect_column_values_to_be_between("amount", min_value=0, max_value=100000)
validator.expect_column_values_to_be_in_set("status", ["pending", "completed", "cancelled"])
validator.expect_column_mean_to_be_between("amount", min_value=40, max_value=60)

# Run validation
results = validator.validate()
```

### Evidently

ML-focused data and model monitoring:

```python
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=train_data, current_data=production_data)
report.save_html("drift_report.html")
```

Evidently produces HTML reports showing per-feature drift scores, distribution comparisons, and alerts.

### TFX Data Validation

Google's anomaly detection for ML data:

- Automatically computes statistics over training data.
- Detects anomalies by comparing new data against the training baseline.
- Integrates with TFX pipelines as the `ExampleValidator` component.

---

## Data Quality Metrics

### The Four Dimensions

| Dimension | Definition | How to Measure |
|-----------|-----------|----------------|
| **Completeness** | Data is present, not missing | Null rate per column |
| **Accuracy** | Data correctly represents reality | Comparison to ground truth |
| **Consistency** | Data is the same across systems | Cross-system reconciliation |
| **Timeliness** | Data is fresh enough | Age of latest record |

### Composite Quality Score

```text
quality_score = w1 × completeness + w2 × accuracy + w3 × consistency + w4 × timeliness

where w1 + w2 + w3 + w4 = 1
```

Example weights for ML use case: completeness (0.3), accuracy (0.3), consistency (0.2), timeliness (0.2).

---

## Alerting and Remediation

### Alert Severity Levels

| Severity | Trigger | Response |
|----------|---------|----------|
| **P0 (Critical)** | Pipeline broken, no data for > 1 hour | Page on-call, halt model serving |
| **P1 (High)** | Schema change, null rate > 20% | Alert team, investigate within 1 hour |
| **P2 (Medium)** | Drift detected, PSI > 0.25 | Alert team, investigate within 24 hours |
| **P3 (Low)** | Minor stat changes, PSI 0.1-0.25 | Log for review |

### Remediation Strategies

```mermaid
graph TB
    DETECT[Detection] --> CLASSIFY[Classify Severity]
    CLASSIFY --> P0["P0: Pipeline Broken"]
    CLASSIFY --> P1["P1: Schema Change"]
    CLASSIFY --> P2["P2: Drift Detected"]

    P0 --> FIX0[Fix pipeline, replay data]
    P1 --> FIX1[Update schema, reprocess]
    P2 --> FIX2[Investigate root cause]

    FIX0 --> VERIFY[Verify fix, resume serving]
    FIX1 --> VERIFY
    FIX2 --> DECIDE{Drift is<br/>expected?}
    DECIDE -->|Yes| RETRAIN[Trigger retrain]
    DECIDE -->|No| INVESTIGATE[Deeper investigation]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Auto-Remediation

For known failure patterns, automate the response:

| Pattern | Auto-Remediation |
|---------|-----------------|
| **Null rate spike** | Fill with default/historical values, alert for investigation |
| **Stale data** | Trigger pipeline re-run |
| **Schema change** | Block ingestion, alert team |
| **Duplicate records** | Deduplicate and reprocess |
| **Outlier injection** | Winsorize to historical bounds |

---

## Data Quality in the ML Lifecycle

| Stage | Quality Check | Failure Mode |
|-------|--------------|--------------|
| **Raw ingestion** | Schema validation, null checks | Bad data enters the system |
| **Feature computation** | Statistic bounds, distribution check | Bad features used for training |
| **Training data** | Label quality, class balance, leakage check | Model learns wrong patterns |
| **Serving features** | Freshness check, online/offline consistency | Stale predictions |
| **Predictions** | Output distribution check | Silent model degradation |

---

## Interview Angle

Data quality comes up when discussing **ML reliability**, **debugging model degradation**, or **production ML systems**. Key talking points:

- **Why**: Models amplify data quality issues — a 1% data error can cause 15% model accuracy drop.
- **Schema validation**: Catch structural changes before they break pipelines.
- **Statistical monitoring**: Detect distribution drift with PSI, KS test, or Wasserstein distance.
- **Freshness**: Monitor data age relative to use case requirements.
- **Tools**: Great Expectations for declarative validation, Evidently for ML drift detection.

---

## Common Follow-Up Questions

1. **How do you distinguish data drift from model drift?**

   Run the model on new data with old features (data drift) and old data with new features (model drift). If data drift explains the degradation, it is a data quality issue.
2. **How do you handle expected drift?**

   Seasonal patterns, new product launches, and pricing changes cause expected drift. Validate that drift patterns match historical seasonality before alerting.
3. **What is the most common data quality issue in production ML?**

   Feature freshness — the online store is not updated as frequently as the model expects.
4. **How do you validate label quality?**

   Spot-check labels with human review, measure inter-annotator agreement (Cohen's kappa), and track label distribution over time.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why do ML models amplify data quality issues more than dashboards?", "options": ["ML models are more sensitive to outliers", "A 1% data error can cause 15% model accuracy drop because models learn spurious correlations from bad data", "ML models require more data than dashboards", "Dashboards don&#39;t use the same data"], "correct": 1, "explanation": "ML models amplify data problems because they learn patterns from data — including patterns in the bad data. A data quality issue causing 1% dashboard error can cause 15% model accuracy drop because the model learns and reinforces spurious correlations."}, {"question": "What does a PSI (Population Stability Index) value above 0.25 indicate?", "options": ["No significant shift", "Moderate shift — investigate", "Significant shift — alert", "The feature is no longer useful"], "correct": 2, "explanation": "PSI above 0.25 indicates a significant distribution shift requiring immediate attention. PSI below 0.1 indicates no significant shift, and 0.1-0.25 indicates moderate shift worth investigating. PSI is widely used in credit risk and regulatory contexts."}, {"question": "What is the most common data quality issue in production ML systems?", "options": ["Schema changes breaking pipelines", "Feature freshness — the online store is not updated as frequently as the model expects", "Duplicate records inflating training labels", "Null values in training data"], "correct": 1, "explanation": "Feature freshness is the most common production ML data quality issue. When the online store isn&#39;t updated as frequently as the model expects, the model makes decisions on stale data. For example, fraud detection needs features updated within minutes, not hours."}, {"question": "How do you distinguish data drift from model drift?", "options": ["They are the same thing", "Run the model on new data with old features (data drift) and old data with new features (model drift) to isolate the cause", "Only check model accuracy — if it drops, it&#39;s always data drift", "Data drift doesn&#39;t affect production models"], "correct": 1, "explanation": "To isolate the cause, run the model on new data with old features (if this degrades, it&#39;s data drift) and old data with new features (if this degrades, it&#39;s model drift). This diagnostic approach determines whether the issue is in the data pipeline or the model itself."}, {"question": "What auto-remediation strategy is appropriate for a null rate spike in a feature?", "options": ["Delete the feature from the model", "Fill with default or historical values and alert for investigation", "Ignore it — nulls are normal", "Retrain the model immediately"], "correct": 1, "explanation": "Auto-remediation for null spikes fills missing values with defaults or historical averages to keep the model running, while simultaneously alerting the team for investigation. This maintains service availability while the root cause is identified and fixed."}]'></div>

<div class="flashcard-deck" data-deck-id="data-quality-systems" data-cards='[{"front": "Why do ML models amplify data quality issues (1% error causing 15% accuracy drop)?", "back": "ML models learn patterns from data including patterns in bad data. Unlike dashboards that surface aggregate stats, models rely on feature-level distributions. A small bias in one feature can cascade through the model’s learned correlations."}, {"front": "What does a PSI (Population Stability Index) value indicate at different thresholds?", "back": "PSI < 0.1 means no significant shift. PSI 0.1-0.25 means moderate shift - investigate. PSI > 0.25 means significant shift - immediate alert. PSI measures the magnitude of distribution shift using actual vs expected proportions."}, {"front": "What is the most common data quality issue in production ML?", "back": "Feature freshness - the online store is not updated as frequently as the model expects. A fraud model needing minute-fresh features receiving hour-old data silently degrades predictions."}, {"front": "How do you distinguish data drift from model drift?", "back": "Run the model on new data with old features (tests data drift) and old data with new features (tests model drift). If data drift explains the degradation, it is a data quality issue requiring pipeline fixes."}, {"front": "What are the four dimensions of data quality?", "back": "Completeness (data is present, measured by null rate), accuracy (correctly reflects reality, measured against ground truth), consistency (same across systems, measured by cross-system reconciliation), and timeliness (fresh enough, measured by age of latest record)."}, {"front": "What auto-remediation strategies exist for common data quality failures?", "back": "Null rate spike: fill with default/historical values. Stale data: trigger pipeline re-run. Schema change: block ingestion, alert team. Duplicate records: deduplicate and reprocess. Outlier injection: winsorize to historical bounds."}]'></div>

