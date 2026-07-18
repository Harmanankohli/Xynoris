---
title: Data Quality
tags:
  - ml-system-design
  - data-engineering
  - data-quality
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Data Quality

## TL;DR

No amount of architecture tuning compensates for bad data. Data quality is the set of practices that catch bad data before it reaches your model — accuracy, completeness, consistency, timeliness, and validity checks embedded at every pipeline stage. Most teams focus on model improvements while their training data silently degrades; the best teams treat data quality as a first-class engineering problem.

???+ eli5 "🧸 Explain Like I'm 5"
    If you train a model on bad data, you get a bad model — and a bad model confidently giving wrong answers is worse than no model at all. Data quality means checking every incoming record: is the timestamp in the future? Is the price negative? Are 40% of rows suddenly missing a field that was always there? Think of it as a health check at every door your data walks through before it touches training.

---

## Intuition

**Analogy: Quality control in a factory.** A car manufacturer does not wait until the finished car fails inspection to check for defects. They inspect raw materials on arrival (steel composition, paint quality), check sub-assemblies (engine tolerances, wiring), and validate the finished product (road test, emissions). Data quality applies the same philosophy: check early, check often, and stop bad data from propagating downstream. A corrupted feature that reaches production silently degrades every model that uses it.

---

```mermaid
erDiagram
    DATASET ||--o{ EXPECTATION : has
    EXPECTATION ||--|| VALIDATION_RUN : produces
    VALIDATION_RUN ||--o{ RESULT : contains
    RESULT ||--|| ACTION : triggers
    DATASET {
        string id PK
        string name
        string source
        int row_count
    }
    EXPECTATION {
        string id PK
        string dataset_id FK
        string type
        string column
        any expected_value
    }
    VALIDATION_RUN {
        string id PK
        timestamp run_at
        string status
    }
    RESULT {
        string id PK
        string run_id FK
        string expectation_id FK
        bool passed
        float observed_value
    }
    ACTION {
        string id PK
        string result_id FK
        string action_type
        string description
    }
```

## How It Works

### The Dimensions of Data Quality

1. **Completeness** — Are there missing values? Missing rows? Expected partitions that never arrived?
2. **Accuracy** — Do values reflect reality? Is `age = 250` a valid entry?
3. **Consistency** — Do values agree across sources? Does the user count in the events table match the users table?
4. **Timeliness** — Is data fresh? Is the latest partition from today or three days ago?
5. **Uniqueness** — Are there unexpected duplicates? Is the primary key truly unique?
6. **Validity** — Do values conform to expected formats, types, and ranges?

### Where to Check

**At ingestion**: Validate schema, check for empty files, verify expected columns exist. Reject or quarantine bad data before it enters the system.

**After transformation**: Check row counts (did the join blow up or shrink unexpectedly?), null rates, value distributions, and statistical properties (mean, min, max within expected bounds).

**Before training**: Validate the training dataset against feature expectations. Check label distribution (is the class balance what you expect?), feature correlations (did a pipeline bug make two features identical?), and temporal consistency (no future data leaking in).

**In production (monitoring)**: Track incoming feature distributions against training distributions. Alert on drift, sudden null spikes, or schema changes.

### Tools and Frameworks

**Great Expectations** — Declarative data quality framework. Define expectations as Python assertions:
```python
expect_column_values_to_not_be_null("user_id")
expect_column_values_to_be_between("age", min_value=0, max_value=150)
expect_column_distinct_values_to_be_in_set("status", ["active", "inactive", "churned"])
```

**Pandera** — Schema validation for pandas DataFrames. Type-safe, integrates with pandas workflows.

**dbt tests** — SQL-based tests for data warehouse transformations. Good for referential integrity, uniqueness, and freshness checks.

**Soda** — Data quality platform with a SQL-based check language. Supports many data sources.

### Statistical Quality Checks

Beyond schema validation, apply statistical tests:

- **Distribution comparison**: KS test or PSI (Population Stability Index) to detect distribution shifts between training and production data.
- **Outlier detection**: Flag values > 3 standard deviations from the mean.
- **Correlation checks**: Monitor expected correlations between features. A sudden decorrelation may indicate a pipeline bug.

### Alerting and Quarantine

When a check fails, the pipeline should:

1. **Alert** — Notify the data engineering team with context (which check failed, which partition, how many rows affected).
2. **Quarantine** — Isolate bad data instead of dropping it silently. This allows investigation and recovery.
3. **Block or degrade** — For critical failures (missing today's partition), block downstream jobs. For non-critical failures (slight null increase), log and continue with a warning.

---

## Key Equations

**Null rate**: null_rate = count(null values) / count(total values). Threshold: typically < 5% for critical features.

**Population Stability Index (PSI)**: PSI = Σ (actual_pct - expected_pct) × ln(actual_pct / expected_pct). PSI < 0.1: no significant shift. 0.1–0.25: moderate shift. > 0.25: significant shift, investigate.

**Freshness**: freshness_delay = current_time - max(event_timestamp). Alert if freshness_delay > SLA threshold.

**Row count ratio**: ratio = current_row_count / expected_row_count. Expected = rolling average of last N partitions. Alert if ratio < 0.8 or > 1.2.

---

## Code Implementation

```python
"""Data quality checker with composable checks and alerting."""
from dataclasses import dataclass
from enum import Enum
import numpy as np
import pandas as pd


class Severity(Enum):
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class QualityResult:
    check_name: str
    passed: bool
    severity: Severity
    message: str
    details: dict | None = None


class DataQualityChecker:
    def __init__(self, df: pd.DataFrame, name: str = "dataset"):
        self.df = df
        self.name = name
        self.results: list[QualityResult] = []

    def check_not_null(self, column: str, max_null_pct: float = 0.05, severity: Severity = Severity.ERROR):
        null_pct = self.df[column].isna().mean()
        passed = null_pct <= max_null_pct
        self.results.append(QualityResult(
            check_name=f"not_null:{column}",
            passed=passed,
            severity=severity,
            message=f"{column} null rate: {null_pct:.2%} (max {max_null_pct:.2%})",
            details={"null_pct": null_pct},
        ))
        return self

    def check_unique(self, column: str, severity: Severity = Severity.ERROR):
        dup_count = self.df[column].duplicated().sum()
        passed = dup_count == 0
        self.results.append(QualityResult(
            check_name=f"unique:{column}",
            passed=passed,
            severity=severity,
            message=f"{column} has {dup_count} duplicate values",
            details={"dup_count": dup_count},
        ))
        return self

    def check_range(self, column: str, min_val: float, max_val: float, severity: Severity = Severity.WARNING):
        out_of_range = ((self.df[column] < min_val) | (self.df[column] > max_val)).sum()
        passed = out_of_range == 0
        self.results.append(QualityResult(
            check_name=f"range:{column}",
            passed=passed,
            severity=severity,
            message=f"{column} has {out_of_range} values outside [{min_val}, {max_val}]",
            details={"out_of_range_count": out_of_range},
        ))
        return self

    def check_row_count(self, min_rows: int = 1, severity: Severity = Severity.CRITICAL):
        count = len(self.df)
        passed = count >= min_rows
        self.results.append(QualityResult(
            check_name="row_count",
            passed=passed,
            severity=severity,
            message=f"Row count: {count} (min {min_rows})",
            details={"row_count": count},
        ))
        return self

    def check_distribution_shift(
        self, column: str, reference: pd.Series, threshold: float = 0.25, severity: Severity = Severity.WARNING
    ):
        """Check PSI between current and reference distributions."""
        # Simple PSI implementation using histogram binning
        bins = np.linspace(
            min(self.df[column].min(), reference.min()),
            max(self.df[column].max(), reference.max()),
            num=20,
        )
        current_hist, _ = np.histogram(self.df[column].dropna(), bins=bins, density=True)
        ref_hist, _ = np.histogram(reference.dropna(), bins=bins, density=True)

        # Avoid division by zero
        current_hist = np.clip(current_hist, 1e-6, None)
        ref_hist = np.clip(ref_hist, 1e-6, None)

        psi = np.sum((current_hist - ref_hist) * np.log(current_hist / ref_hist))
        passed = psi < threshold
        self.results.append(QualityResult(
            check_name=f"psi:{column}",
            passed=passed,
            severity=severity,
            message=f"{column} PSI: {psi:.4f} (threshold {threshold})",
            details={"psi": psi},
        ))
        return self

    def run(self) -> list[QualityResult]:
        failed = [r for r in self.results if not r.passed]
        if failed:
            print(f"=== {self.name}: {len(failed)} checks FAILED ===")
            for r in failed:
                print(f"  [{r.severity.value}] {r.check_name}: {r.message}")
        else:
            print(f"=== {self.name}: All {len(self.results)} checks passed ===")
        return self.results


# Usage
df = pd.DataFrame({
    "user_id": ["u1", "u2", "u3", "u4", "u5"],
    "age": [25, 30, None, 45, 300],
    "purchase_amount": [10.5, 20.0, 15.5, 30.0, 25.0],
})

checker = DataQualityChecker(df, "user_features")
(checker
    .check_not_null("user_id", max_null_pct=0.0)
    .check_not_null("age", max_null_pct=0.1)
    .check_unique("user_id")
    .check_range("age", min_val=0, max_value=150)
    .check_row_count(min_rows=3)
    .run())
```

---

## Interview Angle

Data quality questions test whether you understand the **garbage in, garbage out** principle at a systems level. Key frameworks:

- **Where do you add checks?** At ingestion, after transforms, before training, and in production monitoring.
- **What do you check?** Schema, nulls, ranges, distributions, freshness, row counts, uniqueness.
- **What happens on failure?** Alert, quarantine, block (critical) or log and continue (non-critical).

A strong answer connects data quality to business impact: "A null spike in the `user_age` feature silently degrades our recommendation model's accuracy for 15% of users. We detect this with null-rate checks and PSI monitoring."

---

## Common Follow-Up Questions

1. **How do you handle data quality in streaming pipelines?**

   Check micro-batches (not individual events). Aggregate over time windows and validate stats (count, null rate, mean). Use watermarks to handle late data.
2. **How do you decide between blocking vs. alerting?**

   Block if downstream consumers will produce incorrect results (missing partition, schema change). Alert if the issue is informational (slight distribution shift, minor null increase).
3. **How do you validate labels?**

   Check label distribution against historical baselines, verify label-to-outcome consistency (e.g., "churned" users should have no logins after churn date), and spot-check with manual review.
4. **What is the difference between data quality and data validation?**

   Data quality is the goal (accurate, complete, timely data). Data validation is the mechanism (specific checks that enforce quality).

---

## Common Mistakes

- **Checking only schema, not content**: A column can pass schema validation (correct type, present) while containing nonsensical values. Always check value ranges and distributions.
- **No reference baseline**: Checking absolute values without a baseline. "Null rate is 2%" means nothing without knowing whether it was 0.1% last week.
- **Too many alerts**: If every minor fluctuation triggers an alert, the team learns to ignore them. Tune thresholds to catch real issues, not noise.
- **Checking only at training time**: By the time you discover bad data in the training set, weeks of pipeline runs may have propagated it. Check early and often.
- **Silent failures**: Dropping bad rows without logging. The model trains fine, but you have lost data and introduced selection bias.

---

## Connections

- **Data Pipelines** are where quality checks are implemented as pipeline steps.
- **Feature Stores** rely on quality checks before materializing features to offline/online stores.
- **Experiment Tracking** should record data quality metrics alongside model metrics.
- **Observability** extends data quality monitoring into production with drift detection and alerting.
- **CI/CD for ML** gates model promotion on data quality check results.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "A PSI value of 0.32 is computed between your training data feature distribution and the current production data. What should you do?", "options": ["Ignore it since PSI below 1.0 is acceptable", "Retrain the model with the production data distribution", "Investigate immediately — this indicates a significant distribution shift that likely impacts model performance", "Lower the PSI threshold to reduce false alarms"], "correct": 2, "explanation": "A PSI above 0.25 indicates a significant distribution shift between the reference (training) and current (production) data. This means the model is seeing inputs it was not trained on, which likely degrades performance. Immediate investigation is needed to identify the root cause — upstream data changes, seasonal effects, or pipeline bugs."}, {"question": "Why is it important to quarantine bad data rather than silently dropping it during quality checks?", "options": ["Quarantining reduces storage costs", "It allows investigation and recovery while preventing silent selection bias in downstream models", "Dropping data violates data retention policies", "Quarantining automatically fixes data quality issues"], "correct": 1, "explanation": "Silently dropping bad rows introduces selection bias — the model trains on a non-random subset of data without understanding what was excluded. Quarantining preserves the bad data for investigation, root cause analysis, and potential recovery, while keeping it out of downstream processing."}, {"question": "At which stage should you check for label distribution balance in a classification pipeline?", "options": ["Only at ingestion time", "At every stage including ingestion", "After transformation and before training", "Only during production monitoring"], "correct": 2, "explanation": "Label distribution should be validated after transformation but before training. At this stage, you can verify that the class balance matches expectations and detect issues like label corruption or filtering bugs. Checking at ingestion is too early (labels may not exist yet), and production monitoring is too late for training data issues."}, {"question": "What is the key difference between data quality and data validation?", "options": ["Data quality applies only to structured data; data validation applies to all data types", "Data validation is automated while data quality requires manual review", "They are interchangeable terms for the same concept", "Data quality is the goal (accurate, complete data); data validation is the mechanism (specific checks that enforce quality)"], "correct": 3, "explanation": "Data quality is the desired state — data that is accurate, complete, consistent, timely, unique, and valid. Data validation is the implementation mechanism: the specific checks, tests, and assertions (like null rate thresholds or schema checks) that enforce data quality. You implement validation to achieve quality."}, {"question": "A feature has a null rate of 3.2%, which is below your 5% threshold. However, last week it was 0.1%. What does this indicate and how should you respond?", "options": ["No action needed since it passes the threshold", "Alert and investigate — the null rate increased 32x, suggesting an upstream issue even though the absolute threshold is met", "Block the pipeline immediately", "Reduce the threshold to 3% to catch this in the future"], "correct": 1, "explanation": "Absolute thresholds alone are insufficient. A 32x increase in null rate (from 0.1% to 3.2%) indicates a significant change in upstream data, even though it passes the 5% check. You should alert on relative changes and investigate the root cause — this pattern often signals an upstream pipeline bug, schema change, or data source issue."}]'></div>

<div class="flashcard-deck" data-deck-id="data-quality" data-cards='[{"front": "What does a PSI value of 0.32 between training and production data indicate?", "back": "A significant distribution shift above 0.25 that requires immediate investigation as it likely impacts model performance."}, {"front": "Why is it important to quarantine bad data rather than silently dropping it?", "back": "Silently dropping bad rows introduces selection bias \u2014 the model trains on a non-random subset without understanding what was excluded."}, {"front": "At which stage should you check for label distribution balance in a classification pipeline?", "back": "After transformation and before training, to verify class balance matches expectations."}, {"front": "What are the six dimensions of data quality?", "back": "Completeness, accuracy, consistency, timeliness, uniqueness, and validity."}, {"front": "Where should data quality checks be placed in a pipeline?", "back": "At ingestion, after transformation, before training, and in production monitoring."}, {"front": "What happens when a data quality check fails?", "back": "Alert with context, quarantine bad data for investigation and recovery, and block or degrade based on severity."}]'></div>
