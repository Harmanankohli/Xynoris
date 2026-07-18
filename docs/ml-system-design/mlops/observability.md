---
title: Observability
tags:
  - ml-system-design
  - mlops
  - observability
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Observability

## TL;DR

"Is the service up?" is not enough for ML systems. Observability answers harder questions: Is the model still accurate? Has the input distribution shifted? Are predictions biased? It combines metrics, logs, traces, and ML-specific signals — data drift, prediction drift, feature importance shifts — into a unified view of production model health.

???+ eli5 "🧸 Explain Like I'm 5"
    Traditional software observability checks "is the server responding?" ML observability goes deeper: "is the model still making good predictions?" A server can be perfectly up while the model silently degrades because users started behaving differently. You need dashboards that watch for signs of trouble — unusual prediction distributions, features that look different from training, accuracy drops on slices of users — before customers start complaining.

---

## Intuition

**Analogy: A car's dashboard.** A car dashboard does not just tell you if the engine is running. It shows oil temperature, fuel level, tire pressure, battery voltage, and engine RPM. Each gauge tells you something specific about the car's health. If the oil temperature spikes, you know to pull over before the engine fails — even though the car is still driving. ML observability is the dashboard for your model: it shows the signals that indicate health or trouble, so you can intervene before users are affected.

---

```mermaid
stateDiagram-v2
    [*] --> Healthy: Model serving
    Healthy --> DriftDetected: Data distribution shifts
    DriftDetected --> Investigation: Alert fired
    Investigation --> Healthy: No action needed
    Investigation --> Degraded: Confirmed issue
    Degraded --> Retraining: Trigger pipeline
    Retraining --> Staging: New model ready
    Staging --> Healthy: Deploy fix
    Degraded --> Rollback: Revert to old version
    Healthy --> [*]: End of life
```

## How It Works

### The Three Pillars (Adapted for ML)

**Metrics** — Numerical time-series data. Traditional metrics (latency, throughput, error rate) plus ML-specific metrics (prediction distribution, feature drift scores, accuracy estimates).

**Logs** — Structured event records. Every prediction request and response logged with input features, output prediction, confidence score, and timestamp. Enables debugging individual predictions.

**Traces** — End-to-end request tracking through the system. A trace shows: request received → features retrieved from feature store → model inference → post-processing → response returned. Identifies bottlenecks and failure points.

### ML-Specific Signals

**Data Drift** — The distribution of input features has changed compared to training data. Detected using statistical tests (KS test, PSI, chi-squared). Example: the average user age in production shifts from 35 to 42 after a marketing campaign targets older users.

**Prediction Drift** — The distribution of model outputs has changed. This can indicate data drift (the model sees different inputs) or concept drift (the relationship between inputs and outputs has changed). Example: a fraud model starts flagging 20% of transactions when it used to flag 5%.

**Concept Drift** — The underlying relationship between features and labels has changed. The model's learned patterns no longer hold. Example: pre-COVID shopping patterns differ from post-COVID patterns. Concept drift is the hardest to detect because the input distribution may look normal, but the model's accuracy degrades.

**Performance Degradation** — Direct measurement of model accuracy against ground truth. Requires labels, which often arrive with a delay. For a churn model, you only know if a user actually churned 30 days later.

**Feature Anomalies** — Individual features behaving unexpectedly: sudden null spikes, values outside training range, constant values (a feature that was informative becomes a constant).

### Monitoring Architecture

```text
Prediction Request → Model Service → Prediction Response
         |                                    |
         v                                    v
    Input Log                            Output Log
         |                                    |
         v                                    v
    Feature Drift ← ─ ─ ─ ─ ─ ─ ─ ─ Prediction Drift
         |                                    |
         v                                    v
    Alert if drift > threshold        Alert if drift > threshold
                                              |
                                              v
                                     Compare with delayed labels
                                              |
                                              v
                                     Performance Metrics Dashboard
```

### Alerting Strategy

Not every signal warrants an alert. Structure alerts by severity:

- **Critical** (page on-call): Error rate > 1%, prediction latency > SLA, model returning nulls or errors.
- **Warning** (Slack notification): Drift score > 0.25, feature null rate > 5%, prediction distribution shift > 2 sigma.
- **Informational** (dashboard only): Gradual drift trends, minor metric fluctuations, feature importance changes.

### Tools

**Evidently AI** — Open-source ML monitoring. Computes drift, data quality, and model performance reports. Integrates with Grafana.

**WhyLabs** — Observability platform for ML. Profiles data and model behavior, detects anomalies, and provides root cause analysis.

**Arize AI** — ML observability platform with real-time monitoring, explainability, and debugging tools.

**Prometheus + Grafana** — General-purpose monitoring stack. Good for system metrics (latency, throughput) and custom ML metrics.

**Custom dashboards** — Many teams build dashboards in Grafana or Kibana that combine system metrics with ML metrics.

---

## Key Equations

**Population Stability Index (PSI)**: PSI = Σ (actual_pct - expected_pct) × ln(actual_pct / expected_pct). Thresholds: < 0.1 stable, 0.1–0.25 moderate shift, > 0.25 significant shift.

**Drift detection (KS test)**: D = max|F_production(x) - F_training(x)|. If D > critical value (based on sample size and significance level), reject the null hypothesis that distributions are the same.

**Accuracy estimation without labels**: Use proxy metrics — prediction confidence distribution, agreement with a reference model, or business metrics that correlate with accuracy (e.g., click-through rate for a recommendation model).

**Alert fatigue threshold**: If alert_rate > actionable_rate, tune thresholds. Target: < 1 alert per day that requires human action.

---

## Code Implementation

```python
"""ML observability system with drift detection, alerting, and logging."""
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import numpy as np
import pandas as pd


class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class Alert:
    severity: AlertSeverity
    metric_name: str
    message: str
    value: float
    threshold: float
    timestamp: str


@dataclass
class DriftReport:
    feature: str
    psi_score: float
    ks_statistic: float
    p_value: float
    drifted: bool


class MLObservabilitySystem:
    def __init__(self, reference_data: pd.DataFrame, drift_threshold: float = 0.25):
        self.reference_data = reference_data
        self.drift_threshold = drift_threshold
        self.prediction_logs: list[dict] = []
        self.alerts: list[Alert] = []
        self.metrics_history: list[dict] = []

    def log_prediction(self, features: dict, prediction: float, confidence: float, timestamp: str | None = None):
        self.prediction_logs.append({
            "features": features,
            "prediction": prediction,
            "confidence": confidence,
            "timestamp": timestamp or datetime.utcnow().isoformat(),
        })

    def compute_psi(self, reference: pd.Series, current: pd.Series, bins: int = 20) -> float:
        """Population Stability Index between two distributions."""
        all_values = pd.concat([reference, current])
        bin_edges = np.linspace(all_values.min(), all_values.max(), bins + 1)

        ref_hist, _ = np.histogram(reference, bins=bin_edges, density=True)
        cur_hist, _ = np.histogram(current, bins=bin_edges, density=True)

        # Clip to avoid log(0)
        ref_hist = np.clip(ref_hist, 1e-6, None)
        cur_hist = np.clip(cur_hist, 1e-6, None)

        psi = np.sum((cur_hist - ref_hist) * np.log(cur_hist / ref_hist))
        return float(psi)

    def compute_ks_test(self, reference: pd.Series, current: pd.Series) -> tuple[float, float]:
        """Kolmogorov-Smirnov test statistic and approximate p-value."""
        from scipy import stats
        stat, p_value = stats.ks_2samp(reference, current)
        return stat, p_value

    def check_drift(self, current_data: pd.DataFrame, features: list[str] | None = None) -> list[DriftReport]:
        features = features or list(current_data.columns)
        reports = []
        for feature in features:
            if feature not in self.reference_data.columns:
                continue
            ref = self.reference_data[feature].dropna()
            cur = current_data[feature].dropna()
            psi = self.compute_psi(ref, cur)
            ks_stat, p_value = self.ks_2samp(ref, cur) if len(ref) > 0 and len(cur) > 0 else (0.0, 1.0)
            drifted = psi > self.drift_threshold or p_value < 0.05

            report = DriftReport(
                feature=feature,
                psi_score=psi,
                ks_statistic=ks_stat,
                p_value=p_value,
                drifted=drifted,
            )
            reports.append(report)

            if drifted:
                self._create_alert(
                    AlertSeverity.WARNING,
                    f"drift:{feature}",
                    f"Feature '{feature}' drifted (PSI={psi:.4f}, KS={ks_stat:.4f})",
                    psi,
                    self.drift_threshold,
                )
        return reports

    def check_prediction_health(self, recent_predictions: list[dict]) -> dict:
        """Check prediction distribution health."""
        if not recent_predictions:
            return {"status": "no_data"}

        confidences = [p["confidence"] for p in recent_predictions]
        predictions = [p["prediction"] for p in recent_predictions]

        metrics = {
            "count": len(recent_predictions),
            "mean_confidence": np.mean(confidences),
            "std_confidence": np.std(confidences),
            "prediction_mean": np.mean(predictions),
            "prediction_std": np.std(predictions),
            "low_confidence_pct": np.mean([c < 0.5 for c in confidences]),
        }

        # Alert on low confidence spike
        if metrics["low_confidence_pct"] > 0.2:
            self._create_alert(
                AlertSeverity.WARNING,
                "low_confidence_spike",
                f"{metrics['low_confidence_pct']:.1%} of predictions have confidence < 0.5",
                metrics["low_confidence_pct"],
                0.2,
            )

        self.metrics_history.append({**metrics, "timestamp": datetime.utcnow().isoformat()})
        return metrics

    def _create_alert(self, severity: AlertSeverity, metric: str, message: str, value: float, threshold: float):
        alert = Alert(
            severity=severity,
            metric_name=metric,
            message=message,
            value=value,
            threshold=threshold,
            timestamp=datetime.utcnow().isoformat(),
        )
        self.alerts.append(alert)
        print(f"[{severity.value.upper()}] {message}")

    def get_alerts(self, severity: AlertSeverity | None = None) -> list[Alert]:
        if severity:
            return [a for a in self.alerts if a.severity == severity]
        return self.alerts

    def generate_summary(self) -> dict:
        return {
            "total_predictions": len(self.prediction_logs),
            "total_alerts": len(self.alerts),
            "critical_alerts": len(self.get_alerts(AlertSeverity.CRITICAL)),
            "warning_alerts": len(self.get_alerts(AlertSeverity.WARNING)),
            "metrics_snapshots": len(self.metrics_history),
        }


# Usage
# Reference data from training
reference = pd.DataFrame({
    "age": np.random.normal(35, 10, 10000),
    "income": np.random.normal(50000, 15000, 10000),
    "session_duration": np.random.exponential(300, 10000),
})

obs = MLObservabilitySystem(reference, drift_threshold=0.25)

# Simulate production data with drift
current = pd.DataFrame({
    "age": np.random.normal(42, 12, 1000),  # older users — drift!
    "income": np.random.normal(52000, 15000, 1000),  # similar
    "session_duration": np.random.exponential(280, 1000),  # similar
})

# Check drift
reports = obs.check_drift(current)
for r in reports:
    status = "DRIFTED" if r.drifted else "OK"
    print(f"{r.feature}: PSI={r.psi_score:.4f} ({status})")

# Log and check predictions
for i in range(100):
    obs.log_prediction(
        features={"age": current.iloc[i]["age"]},
        prediction=np.random.choice([0, 1]),
        confidence=np.random.uniform(0.3, 0.95),
    )

health = obs.check_prediction_health(obs.prediction_logs)
print(f"Prediction health: {health}")
print(f"Summary: {obs.generate_summary()}")
```

---

## Interview Angle

Observability questions test whether you can think beyond "does the model work in a notebook?" to "how do I know it is working in production?" Key talking points:

- **Three types of drift**: Data drift (inputs changed), concept drift (relationship changed), prediction drift (outputs changed). Each requires a different detection strategy.
- **Labels are delayed**: You often cannot measure accuracy immediately. Use proxy metrics (confidence, drift, agreement with heuristics) until labels arrive.
- **Alert fatigue**: Too many alerts = ignored alerts. Be surgical about thresholds and severity levels.

---

## Common Follow-Up Questions

1. **How do you detect concept drift without labels?**

   Use proxy signals: prediction confidence degradation, disagreement with a simpler heuristic model, or significant changes in feature-prediction correlations. These are indirect but often catch concept drift early.
2. **How do you handle monitoring for generative models?**

   Track output length, repetition rate, toxicity scores, and human feedback ratings. Use LLM-as-judge for quality scoring. Monitor prompt template changes separately from model behavior.
3. **What is the difference between monitoring and observability?**

   Monitoring is "is the system healthy?" (dashboards, alerts). Observability is "why is the system behaving this way?" (traces, root cause analysis, debugging). You monitor for known issues; you observe to investigate unknown issues.
4. **How do you set drift thresholds?**

   Start with statistical thresholds (PSI > 0.25, KS p-value < 0.05). Calibrate against historical data where you know the model performed well. Adjust based on alert-to-actionable ratio.

---

## Common Mistakes

- **Monitoring only system metrics**: CPU, memory, and latency are necessary but insufficient. A model can be fast and healthy while making terrible predictions.
- **No baseline**: Drift detection requires a reference distribution (usually training data). Without it, you can detect that something changed, but not whether it matters.
- **Alerting on everything**: If every minor fluctuation triggers an alert, the team ignores all alerts. Be selective: alert on things that require action.
- **Ignoring delayed labels**: If you never compare predictions to actual outcomes, you never know if the model is accurate. Build a pipeline to collect and evaluate delayed feedback.
- **No feedback loop**: Monitoring without action. When alerts fire, there should be a runbook: investigate drift → retrain if necessary → promote via CI/CD → verify fix.

---

## Connections

- **Data Pipelines** feed production data that observability systems monitor.
- **Feature Stores** provide the feature distributions used as drift baselines.
- **Experiment Tracking** records the training data and metrics that observability compares against.
- **CI/CD for ML** is triggered by observability alerts (drift detected → retrain → deploy).
- **Model Registry** provides the production model version that is being monitored.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the three types of drift in ML observability?", "options": ["Input drift, output drift, and system drift", "Data drift (inputs changed), concept drift (relationship changed), and prediction drift (outputs changed)", "Training drift, validation drift, and test drift", "Feature drift, label drift, and model drift"], "correct": 1, "explanation": "Data drift means P(X) changed (input distributions shifted). Concept drift means P(Y|X) changed (the relationship between inputs and outputs shifted — hardest to detect). Prediction drift means the model&#39;s output distribution changed (can indicate either data or concept drift)."}, {"question": "Why can&#39;t you always measure model accuracy immediately in production?", "options": ["Accuracy metrics are too expensive to compute", "Labels often arrive with significant delay — for churn prediction you only know if a user churned 30 days later, for loan defaults months later", "Production data doesn&#39;t have labels", "Accuracy is not a useful metric"], "correct": 1, "explanation": "Delayed labels are a fundamental challenge. For churn, you wait 30 days. For loan defaults, months. During this gap, use proxy metrics: prediction confidence, feature drift, agreement with heuristic models, and business metrics that correlate with accuracy."}, {"question": "What is the difference between monitoring and observability?", "options": ["They are the same thing", "Monitoring answers \\\"is the system healthy?\\\" (dashboards, alerts); observability answers \\\"why is the system behaving this way?\\\" (traces, root cause analysis)", "Observability is a subset of monitoring", "Monitoring is more expensive than observability"], "correct": 1, "explanation": "Monitoring uses known signals (dashboards, alerts) to detect known issues. Observability provides the ability to investigate unknown issues through traces, root cause analysis, and debugging. You monitor for known problems; you observe to investigate unknown ones."}, {"question": "How should you set drift thresholds to avoid alert fatigue?", "options": ["Alert on every minor fluctuation", "Start with statistical thresholds (PSI > 0.25, KS p-value < 0.05), calibrate against historical data, and adjust based on alert-to-actionable ratio to target fewer than 1 actionable alert per day", "Never alert — just log everything", "Only alert when accuracy drops below 50%"], "correct": 1, "explanation": "Effective thresholds balance sensitivity with actionability. Start with standard statistical thresholds, calibrate against periods of known good performance, and tune based on the ratio of alerts to actionable issues. If the team ignores alerts because there are too many, you have no monitoring."}, {"question": "What is a feedback loop in ML observability and why is it critical?", "options": ["A loop in the model architecture", "Monitoring without action is useless — when alerts fire, there should be a runbook: investigate drift → retrain if necessary → promote via CI/CD → verify fix", "A circular dependency in the data pipeline", "A type of data drift"], "correct": 1, "explanation": "Monitoring without action produces noise. A feedback loop connects alerts to responses: when drift is detected, investigate the root cause, retrain if necessary, promote via CI/CD pipeline, and verify the fix. This closes the loop from detection to resolution."}]'></div>

<div class="flashcard-deck" data-deck-id="observability" data-cards='[{"front": "What are the three types of drift in ML observability?", "back": "Data drift (inputs changed), concept drift (relationship changed), and prediction drift (outputs changed)."}, {"front": "What is the PSI formula and its thresholds?", "back": "PSI = \u03a3 (actual_pct - expected_pct) \u00d7 ln(actual_pct / expected_pct). Below 0.1 is stable, 0.1-0.25 moderate, above 0.25 significant."}, {"front": "Why can&#39;t you always measure model accuracy immediately in production?", "back": "Labels often arrive with significant delay \u2014 for churn prediction you only know if a user churned 30 days later."}, {"front": "What are the three pillars of observability adapted for ML?", "back": "Metrics (numerical time-series), logs (structured event records), and traces (end-to-end request tracking)."}, {"front": "What is the most common mistake in ML observability?", "back": "Monitoring only system metrics (CPU, memory, latency) \u2014 a model can be fast and healthy while making terrible predictions."}, {"front": "What is the difference between monitoring and observability?", "back": "Monitoring answers &#39;is the system healthy?&#39; (dashboards, alerts); observability answers &#39;why is the system behaving this way?&#39; (traces, root cause analysis)."}]'></div>
