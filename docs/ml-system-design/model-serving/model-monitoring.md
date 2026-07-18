---
title: "Model Monitoring"
tags:
  - ml-system-design
  - model-serving
  - monitoring
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Model Monitoring

## TL;DR

Model monitoring detects when a deployed model degrades in production. The three pillars — **data drift**, **model performance**, and **data quality** — catch different failure modes. Without monitoring, models silently rot as the world changes around them.

???+ eli5 "🧸 Explain Like I'm 5"
    Model monitoring is the set of dashboards that tell you when your model is quietly becoming worse. Unlike a server crash (immediately obvious), model degradation is invisible — predictions still come back, just less accurate. A data drift alert fires when users' behavior changes so much that the model's training data no longer represents reality. A performance alert fires when your accuracy metric drops below a threshold. Both catch problems before customers start complaining.

## Intuition

Imagine a weather forecaster who trained on Seattle data and is now predicting weather in Miami. Their model learned "if it's cloudy, it'll rain" — which works in Seattle but fails in Miami where afternoon thunderstorms are driven by humidity, not cloud cover. The model hasn't changed, but the world it's operating in has.

This is **data drift**: the statistical properties of inputs shift over time. It's the most common cause of silent model degradation. Models don't crash — they just get gradually worse, and without monitoring, you won't know until a business metric tanks.

## How It Works

```mermaid
sequenceDiagram
    participant P as Production Model
    participant M as Monitor
    participant D as Drift Detector
    participant A as Alert
    participant O as Engineer

    P->>M: Prediction log
    M->>M: Compute statistics
    M->>D: Compare with baseline
    alt Drift detected
        D->>A: Fire alert
        A->>O: Investigate
        O->>P: Rollback or retrain
    else Normal
        D-->>P: No action
    end
```

### Data Drift Detection

Drift means the distribution of production data differs from the training data. Two types:

- **Covariate shift**: P(X) changes but P(Y|X) stays the same. Example: your user base grows to include a younger demographic, but the relationship between features and outcome is unchanged.
- **Concept drift**: P(Y|X) changes but P(X) stays the same. Example: fraud patterns evolve — what was fraud last year is normal behavior this year.

Detection methods:
- **Statistical tests**: Kolmogorov-Smirnov (KS) test, chi-squared test, Jensen-Shannon divergence between training and production distributions.
- **Population Stability Index (PSI)**: Common in finance. PSI > 0.2 indicates significant shift.
- **Drift detection on model outputs**: Monitor prediction distribution. If your binary classifier suddenly predicts 80% positive instead of 30%, something shifted.

### Model Performance Monitoring

Track metrics that indicate model quality:

- **Labeled metrics** (when ground truth is available): accuracy, precision, recall, F1, AUC. Log these with a delay matching your label availability (hours for clicks, days for purchases, months for loan defaults).
- **Proxy metrics** (immediate signals): prediction confidence, feature importance stability, prediction latency.
- **Business metrics**: revenue per impression, user engagement, conversion rate. These are downstream but catch what technical metrics miss.

### Data Quality Monitoring

Bad data in → bad predictions out. Monitor:

- **Missing values**: Sudden spike in null features signals an upstream pipeline break.
- **Schema violations**: New categories, out-of-range values, wrong data types.
- **Volume anomalies**: Sudden drop in traffic may indicate a pipeline failure, not low demand.
- **Feature freshness**: Stale features (computed hours ago instead of minutes) degrade real-time models.

### Alerting Strategy

Not every drift warrants an alert. Design a tiered system:

- **P0 (page immediately)**: Model returning errors, prediction distribution collapsed, data pipeline down.
- **P1 (investigate within hours)**: Significant drift in input features, performance metric below threshold, data quality anomaly.
- **P2 (review in standup)**: Gradual drift trending toward threshold, minor feature distribution shift.

## Key Equations

**Population Stability Index (PSI)**:

```text
PSI = Σ (p_i - q_i) × ln(p_i / q_i)
```

Where p_i is the production distribution proportion in bin i, q_i is the training distribution proportion. PSI < 0.1: no drift. 0.1–0.2: moderate. > 0.2: significant.

**Jensen-Shannon Divergence**:

```text
JSD(P || Q) = 0.5 × KL(P || M) + 0.5 × KL(Q || M)
where M = 0.5 × (P + Q)
```

Bounded in [0, 1], symmetric, and always finite — preferred over KL divergence for drift detection.

**KS Statistic** (for continuous features):

```text
D = max|F_production(x) - F_training(x)|
```

The maximum absolute difference between empirical CDFs. Reject null (no drift) if D > critical value at your chosen significance level.

**Windowed monitoring** (exponential moving average for smoothed metrics):

```text
EMA_t = α × metric_t + (1 - α) × EMA_{t-1}
```

Smooths noisy per-request metrics into a stable signal. α = 0.1 gives heavy smoothing; α = 0.5 is responsive.

## Code Implementation

### Feature Drift Detection with KS Test

```python
import numpy as np
from scipy.stats import ks_2samp

class FeatureDriftDetector:
    def __init__(self, training_data: dict[str, np.ndarray], p_threshold: float = 0.01):
        """
        training_data: {feature_name: array_of_training_values}
        """
        self.training_data = training_data
        self.p_threshold = p_threshold

    def check(self, production_data: dict[str, np.ndarray]) -> dict[str, dict]:
        results = {}
        for feature, train_vals in self.training_data.items():
            prod_vals = production_data.get(feature)
            if prod_vals is None:
                results[feature] = {"status": "missing", "drifted": True}
                continue
            stat, p_value = ks_2samp(train_vals, prod_vals)
            results[feature] = {
                "ks_statistic": round(stat, 4),
                "p_value": round(p_value, 4),
                "drifted": p_value < self.p_threshold,
            }
        return results

# Usage
train = {"age": np.random.normal(35, 10, 10000), "income": np.random.normal(50000, 15000, 10000)}
prod = {"age": np.random.normal(38, 12, 5000), "income": np.random.normal(52000, 16000, 5000)}
detector = FeatureDriftDetector(train)
print(detector.check(prod))
```

### Prediction Distribution Monitoring

```python
import numpy as np
from scipy.stats import entropy

class PredictionMonitor:
    def __init__(self, training_predictions: np.ndarray, n_bins: int = 50, threshold: float = 0.1):
        self.train_hist, self.bin_edges = np.histogram(training_predictions, bins=n_bins, density=True)
        self.train_hist = self.train_hist / self.train_hist.sum()
        self.threshold = threshold

    def check(self, production_predictions: np.ndarray) -> dict:
        prod_hist, _ = np.histogram(production_predictions, bins=self.bin_edges, density=True)
        prod_hist = prod_hist / prod_hist.sum()

        # Jensen-Shannon divergence
        m = 0.5 * (self.train_hist + prod_hist)
        jsd = 0.5 * entropy(self.train_hist, m) + 0.5 * entropy(prod_hist, m)

        return {
            "js_divergence": round(float(jsd), 4),
            "drifted": jsd > self.threshold,
            "prod_mean": round(float(production_predictions.mean()), 4),
            "train_mean": round(float(self.train_hist @ ((self.bin_edges[:-1] + self.bin_edges[1:]) / 2)), 4),
        }
```

### Data Quality Checks

```python
import pandas as pd
from dataclasses import dataclass

@dataclass
class DataQualityReport:
    missing_pct: dict[str, float]
    schema_violations: int
    row_count: int
    anomalies: list[str]

class DataQualityMonitor:
    def __init__(self, expected_schema: dict, missing_threshold: float = 0.05):
        self.expected_schema = expected_schema  # {col: dtype}
        self.missing_threshold = missing_threshold

    def check(self, df: pd.DataFrame) -> DataQualityReport:
        anomalies = []

        # Missing value check
        missing_pct = {}
        for col in df.columns:
            pct = df[col].isnull().mean()
            missing_pct[col] = round(pct, 4)
            if pct > self.missing_threshold:
                anomalies.append(f"{col}: {pct:.1%} missing (threshold: {self.missing_threshold:.1%})")

        # Schema check
        violations = 0
        for col, expected_dtype in self.expected_schema.items():
            if col not in df.columns:
                anomalies.append(f"Missing column: {col}")
                violations += 1
            elif not pd.api.types.is_dtype_equal(df[col].dtype, expected_dtype):
                anomalies.append(f"Type mismatch: {col} is {df[col].dtype}, expected {expected_dtype}")
                violations += 1

        return DataQualityReport(
            missing_pct=missing_pct,
            schema_violations=violations,
            row_count=len(df),
            anomalies=anomalies,
        )
```

### Alerting with Tiered Thresholds

```python
import time
from enum import Enum
from dataclasses import dataclass

class Severity(Enum):
    P0 = "critical"
    P1 = "warning"
    P2 = "info"

@dataclass
class Alert:
    metric: str
    severity: Severity
    value: float
    threshold: float
    message: str
    timestamp: float

class AlertManager:
    def __init__(self):
        self.rules = []

    def add_rule(self, metric: str, severity: Severity, threshold: float, direction: str = "above"):
        self.rules.append({"metric": metric, "severity": severity, "threshold": threshold, "direction": direction})

    def evaluate(self, metrics: dict[str, float]) -> list[Alert]:
        alerts = []
        for rule in self.rules:
            value = metrics.get(rule["metric"])
            if value is None:
                continue
            triggered = (
                (rule["direction"] == "above" and value > rule["threshold"])
                or (rule["direction"] == "below" and value < rule["threshold"])
            )
            if triggered:
                alerts.append(Alert(
                    metric=rule["metric"],
                    severity=rule["severity"],
                    value=value,
                    threshold=rule["threshold"],
                    message=f"{rule['metric']} = {value} {'>' if rule['direction'] == 'above' else '<'} {rule['threshold']}",
                    timestamp=time.time(),
                ))
        return alerts

# Usage
manager = AlertManager()
manager.add_rule("prediction_null_rate", Severity.P0, 0.5, direction="above")
manager.add_rule("feature_drift_jsd", Severity.P1, 0.2, direction="above")
manager.add_rule("accuracy", Severity.P1, 0.85, direction="below")

alerts = manager.evaluate({
    "prediction_null_rate": 0.01,
    "feature_drift_jsd": 0.25,
    "accuracy": 0.82,
})
for alert in alerts:
    print(f"[{alert.severity.value.upper()}] {alert.message}")
```

## Interview Angle

Interviewers ask: **"How do you know when to retrain?"** or **"What happens when your model degrades?"** They want to see you think about the full lifecycle, not just training.

**Framework:**
1. **Detect**: What signals indicate degradation? (Drift, performance, data quality)
2. **Diagnose**: Is it data drift, concept drift, or a pipeline bug?
3. **Decide**: Is the degradation actionable? (Gradual drift vs. sudden break)
4. **Act**: Retrain, roll back, update features, or fix upstream.

**Red flags:**
- "I'd retrain on a schedule" without monitoring to justify retraining
- Not distinguishing covariate shift from concept drift
- Ignoring data quality (assuming inputs are always clean)
- No mention of alerting or escalation

## Common Follow-Up Questions

1. **"How do you handle delayed labels?"**

   Use proxy metrics (prediction confidence, feature drift) until labels arrive. Maintain a labeled evaluation set refreshed periodically. For long-delay labels (months), use forward-looking metrics as early signals.

2. **"What's your retraining strategy?"**

   Options: scheduled (weekly), triggered (when drift exceeds threshold), or continuous (online learning). Scheduled is simplest; triggered is most efficient. Continuous is powerful but operationally complex.

3. **"How do you distinguish drift from noise?"**

   Use windowed statistics (compare last N hours vs. training, not individual requests). Apply multiple testing correction (Bonferroni) when checking many features. Require drift to persist across multiple consecutive windows before alerting.

4. **"What about monitoring for fairness?"**

   Track model performance across demographic segments. A model can have good overall accuracy while performing poorly for minority groups. Per-segment monitoring catches this.

5. **"How do you monitor a model with no ground truth?"**

   Monitor input distributions, prediction distributions, and business metrics that correlate with model quality. Compare against a holdout from the training period. Use anomaly detection on prediction patterns.

## Common Mistakes

- **Monitoring only accuracy, not inputs.** By the time accuracy drops, the model has been wrong for weeks. Input drift is an early warning.
- **Alerting on every threshold breach.** Alerts should be actionable. If your team ignores alerts because there are too many, you have no monitoring at all.
- **No baseline period.** You need a reference distribution to compare against. Define it clearly (last month of training data, first week of deployment, etc.).
- **Checking drift on raw features without accounting for seasonality.** User behavior differs on weekends vs. weekdays. Compare like-for-like time windows.
- **Forgetting to monitor the monitoring system.** If your data pipeline breaks, your monitoring pipeline may also break. Have a dead-man's switch.

## Connections

- **Serving Architectures**: Architecture determines what's loggable. Real-time serving enables per-request logging; batch serving gives per-run aggregates. Serverless may limit logging to cloud provider's tooling.
- **A/B Testing**: During experiments, monitor per-group to catch treatment-specific degradation. Monitoring metrics are also experiment metrics.
- **Latency Optimization**: Monitor accuracy of optimized models (quantized, distilled) separately. Optimized models may degrade faster under drift than full-precision models.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the difference between covariate shift and concept drift?", "options": ["They are the same thing", "Covariate shift: P(X) changes but P(Y|X) stays the same; concept drift: P(Y|X) changes but P(X) stays the same", "Covariate shift only affects features; concept drift only affects labels", "Covariate shift is always worse than concept drift"], "correct": 1, "explanation": "Covariate shift means the input distribution changed (e.g., younger user base) but the feature-outcome relationship is unchanged. Concept drift means the relationship changed (e.g., fraud patterns evolved) while inputs look normal. Concept drift is harder to detect because inputs appear normal."}, {"question": "Why should you monitor input feature distributions, not just model accuracy?", "options": ["Feature monitoring is cheaper", "By the time accuracy drops, the model has been wrong for weeks — input drift is an early warning signal that enables proactive intervention", "Feature monitoring is always more accurate", "Accuracy monitoring is unnecessary"], "correct": 1, "explanation": "Accuracy requires labels, which arrive with delay (days to months). Input feature drift detects problems immediately — if the average user age shifts from 35 to 42, you know something changed before accuracy metrics can confirm it. This early warning enables proactive retraining."}, {"question": "What PSI value indicates significant distribution shift requiring investigation?", "options": ["PSI < 0.1", "PSI between 0.1 and 0.2", "PSI > 0.2", "PSI > 1.0"], "correct": 2, "explanation": "PSI > 0.2 indicates significant shift. PSI < 0.1 is stable (no action needed). PSI 0.1-0.2 is moderate (investigate). The PSI formula Σ(p_i - q_i) × ln(p_i/q_i) compares production distribution proportions against training distribution proportions across bins."}, {"question": "What is the 4-step framework for handling model degradation?", "options": ["Retrain immediately, deploy, monitor, repeat", "Detect (signals indicate degradation), diagnose (data drift vs concept drift vs pipeline bug), decide (is it actionable?), act (retrain, roll back, or fix upstream)", "Alert, investigate, fix, deploy", "Monitor, alert, retrain, deploy"], "correct": 1, "explanation": "The framework is: (1) Detect — what signals indicate degradation? (2) Diagnose — is it data drift, concept drift, or a pipeline bug? (3) Decide — is the degradation actionable (gradual drift vs sudden break)? (4) Act — retrain, roll back, update features, or fix upstream."}, {"question": "How do you handle monitoring for models with no ground truth labels?", "options": ["You can&#39;t monitor without labels", "Monitor input distributions, prediction distributions, and business metrics that correlate with model quality — compare against a holdout from the training period", "Only monitor system metrics like latency", "Wait until labels arrive"], "correct": 1, "explanation": "Without labels, use proxy signals: (1) input distribution drift (PSI, KS test on features), (2) prediction distribution drift (is the model predicting differently than before?), (3) correlated business metrics (click-through rate for recommendation models), and (4) comparison against a holdout from the training period."}]'></div>

<div class="flashcard-deck" data-deck-id="model-monitoring" data-cards='[{"front": "What is the difference between covariate shift and concept drift?", "back": "Covariate shift: input distribution P(X) changes. Concept drift: the relationship P(Y|X) changes while inputs look normal."}, {"front": "Why should you monitor input feature distributions, not just model accuracy?", "back": "By the time accuracy drops, the model has been wrong for weeks \u2014 input drift is an early warning signal for proactive intervention."}, {"front": "What PSI value indicates significant distribution shift requiring investigation?", "back": "PSI above 0.2. Below 0.1 is stable, 0.1-0.2 is moderate, above 0.2 is significant."}, {"front": "What is the 4-step framework for handling model degradation?", "back": "Detect (what signals indicate degradation), diagnose (data drift vs concept drift vs pipeline bug), decide (is it actionable?), act (retrain, roll back, or fix upstream)."}, {"front": "What are the three pillars of model monitoring?", "back": "Data drift detection, model performance monitoring, and data quality monitoring."}, {"front": "How do you handle delayed labels in model monitoring?", "back": "Use proxy metrics like prediction confidence and feature drift until labels arrive, then validate against ground truth."}]'></div>
