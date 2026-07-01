# Data Quality Systems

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

```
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

```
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
    CLASSIFY --> P0[P0: Pipeline Broken]
    CLASSIFY --> P1[P1: Schema Change]
    CLASSIFY --> P2[P2: Drift Detected]

    P0 --> FIX0[Fix pipeline, replay data]
    P1 --> FIX1[Update schema, reprocess]
    P2 --> FIX2[Investigate root cause]

    FIX0 --> VERIFY[Verify fix, resume serving]
    FIX1 --> VERIFY
    FIX2 --> DECIDE{Drift is<br/>expected?}
    DECIDE -->|Yes| RETRAIN[Trigger retrain]
    DECIDE -->|No| INVESTIGATE[Deeper investigation]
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

1. **How do you distinguish data drift from model drift?** — Run the model on new data with old features (data drift) and old data with new features (model drift). If data drift explains the degradation, it is a data quality issue.
2. **How do you handle expected drift?** — Seasonal patterns, new product launches, and pricing changes cause expected drift. Validate that drift patterns match historical seasonality before alerting.
3. **What is the most common data quality issue in production ML?** — Feature freshness — the online store is not updated as frequently as the model expects.
4. **How do you validate label quality?** — Spot-check labels with human review, measure inter-annotator agreement (Cohen's kappa), and track label distribution over time.
