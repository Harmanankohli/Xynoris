---
title: CI/CD for ML
tags:
  - ml-system-design
  - mlops
  - ci-cd
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# CI/CD for ML

## TL;DR

ML CI/CD is harder than software CI/CD because you're testing three things that can all break — code, data, and models. Traditional CI/CD tests only code; ML pipelines must also validate data quality and model performance before deploying. A code change, data shift, or both can trigger a new version, and any of them can silently degrade quality.

???+ eli5 "🧸 Explain Like I'm 5"
    Software CI/CD checks "does the code work?" before deploying. ML CI/CD has to check three things: does the code work, is the new training data clean, and is the newly trained model actually better? If your data pipeline silently started ingesting corrupted records, the code tests all pass but you'd be deploying a worse model. ML CI/CD adds automated data validation and model comparison gates so that all three have to pass before anything ships.

---

## Intuition

**Analogy: A pharmaceutical approval pipeline.** A new drug does not go from the lab directly to the pharmacy. It passes through clinical trials (testing), regulatory review (evaluation against safety thresholds), and manufacturing validation (reproducibility). If any stage fails, the drug does not advance. CI/CD for ML applies the same discipline: a model must pass data quality checks, training validation, performance benchmarks, and integration tests before it reaches production. The difference is that in pharma, the "code" (molecule) and the "data" (patient responses) both matter — same in ML.

---

```mermaid
stateDiagram-v2
    [*] --> CodeChange: Git push
    [*] --> DataChange: New data version
    [*] --> Schedule: Cron trigger
    CodeChange --> DataValidation
    DataChange --> DataValidation
    Schedule --> DataValidation
    DataValidation --> ModelTraining: Data passes
    DataValidation --> Failed: Data quality fails
    ModelTraining --> ModelEvaluation: Training completes
    ModelEvaluation --> Staging: Metrics pass
    ModelEvaluation --> Failed: Below threshold
    Staging --> Production: Manual approval
    Production --> [*]: Serving live
    Failed --> [*]: Alert sent
```

## How It Works

### The Three Triggers

Unlike traditional software where code changes are the primary trigger, ML CI/CD has three triggers:

1. **Code change** — A developer modifies training code, feature engineering, or model architecture. Trigger: pull request → run tests, train on sample data, evaluate.
2. **Data change** — Upstream data changes (schema update, new data source, data quality shift). Trigger: data pipeline completion → validate data, retrain, evaluate.
3. **Schedule** — Periodic retraining to combat data drift. Trigger: cron schedule → pull latest data, retrain, evaluate against current production model.

### CI Pipeline (Pre-merge)

When a pull request is opened against the training code:

1. **Unit tests** — Test individual functions (loss computation, data preprocessing, feature engineering).
2. **Integration tests** — Test the full training pipeline on a small data sample. Verify it runs end-to-end without errors.
3. **Data validation** — Run data quality checks on the test dataset.
4. **Model smoke test** — Train for a few epochs and verify loss decreases. Check that model architecture matches expectations (layer count, parameter count).
5. **Linting and formatting** — Standard code quality checks (ruff, mypy).

### CD Pipeline (Post-merge)

After code is merged to main:

1. **Full training** — Train on the complete dataset with the production configuration.
2. **Model evaluation** — Evaluate against held-out test set. Compute primary and secondary metrics.
3. **Comparison gate** — Compare against the current production model. Only promote if the new model meets or exceeds the baseline.
4. **Shadow deployment** — Deploy the new model alongside the production model. Serve real traffic to both, compare predictions, but only return production model results.
5. **Canary deployment** — Route a small percentage of traffic (1-5%) to the new model. Monitor metrics. Gradually increase if healthy.
6. **Full promotion** — Route all traffic to the new model. Archive the old model.

### Testing Pyramid for ML

```text
        /  E2E (shadow/canary)  \
       /  Integration (full pipeline)  \
      /  Component (data validation, training, evaluation)  \
     /  Unit (functions, transforms, metrics)  \
```

Each layer catches different classes of bugs. Unit tests catch logic errors. Integration tests catch pipeline wiring errors. E2E tests catch production-specific issues (latency, data drift, edge cases).

### Pipeline Orchestration

ML CI/CD pipelines are typically orchestrated with:

- **GitHub Actions / GitLab CI** — For the CI portion (tests, linting, smoke training).
- **Airflow / Dagster / Kubeflow Pipelines** — For the CD portion (full training, evaluation, deployment).
- **ArgoCD / Spinnaker** — For deployment orchestration (canary, rollback).

The CI system is lightweight (runs in minutes). The CD system is heavy (may run for hours for large models).

### Rollback

Every deployment must be reversible. Rollback triggers:

- Metric degradation detected by monitoring.
- Error rate spike in the serving layer.
- Data quality issue discovered post-deployment.

Rollback = route traffic back to the previous model version. This is why shadow and canary deployments are critical — they limit blast radius.

---

## Key Equations

**Canary traffic ratio**: canary_pct = canary_requests / total_requests. Start at 1-5%, increase to 25%, 50%, 100% if metrics hold.

**Evaluation gate**: promote if new_model_metric >= production_model_metric - tolerance. Tolerance accounts for evaluation noise (typically 0.1-0.5% for accuracy-based metrics).

**Training SLA**: training_time < retraining_frequency / 2. If you retrain daily, training should complete in < 12 hours to leave room for evaluation and deployment.

---

## Code Implementation

```python
"""ML CI/CD pipeline with validation, training, evaluation, and promotion gates."""
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path


@dataclass
class PipelineConfig:
    data_path: str
    model_output_dir: str
    metrics_output_dir: str
    primary_metric: str
    promotion_threshold: float  # minimum improvement over baseline
    max_training_time_hours: float = 12.0


@dataclass
class EvaluationResult:
    metrics: dict[str, float]
    passed: bool
    reason: str


class MLPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.metrics_dir = Path(config.metrics_output_dir)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)

    def validate_data(self, data_path: str) -> bool:
        """Check data quality before training."""
        import pandas as pd
        df = pd.read_csv(data_path)
        checks = [
            len(df) > 0,
            df.isna().mean().max() < 0.1,  # no column > 10% null
            "label" in df.columns,
        ]
        passed = all(checks)
        print(f"Data validation: {'PASSED' if passed else 'FAILED'}")
        return passed

    def train(self, data_path: str, params: dict) -> str:
        """Train model and return artifact path."""
        # Simplified: in practice this runs the actual training
        model_path = Path(self.config.model_output_dir) / f"model_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.pkl"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        # Simulate training
        model_path.write_text(json.dumps({"params": params, "trained_at": datetime.utcnow().isoformat()}))
        print(f"Training complete: {model_path}")
        return str(model_path)

    def evaluate(self, model_path: str, test_data_path: str) -> dict[str, float]:
        """Evaluate model on test data."""
        # Simplified: in practice this loads the model and runs inference
        import pandas as pd
        df = pd.read_csv(test_data_path)
        # Simulate evaluation
        metrics = {
            "accuracy": 0.85,
            "f1_score": 0.82,
            "auc_roc": 0.91,
            "latency_p99_ms": 45.0,
        }
        print(f"Evaluation metrics: {metrics}")
        return metrics

    def compare_with_baseline(self, new_metrics: dict, baseline_metrics: dict) -> EvaluationResult:
        """Gate: only promote if new model meets threshold."""
        primary = self.config.primary_metric
        new_val = new_metrics.get(primary, 0)
        baseline_val = baseline_metrics.get(primary, 0)
        improvement = new_val - baseline_val

        if improvement >= self.config.promotion_threshold:
            return EvaluationResult(
                metrics=new_metrics,
                passed=True,
                reason=f"{primary} improved by {improvement:.4f} (threshold: {self.config.promotion_threshold})",
            )
        else:
            return EvaluationResult(
                metrics=new_metrics,
                passed=False,
                reason=f"{primary} improvement {improvement:.4f} below threshold {self.config.promotion_threshold}",
            )

    def load_baseline_metrics(self) -> dict:
        """Load metrics from the current production model."""
        baseline_path = self.metrics_dir / "production_metrics.json"
        if baseline_path.exists():
            return json.loads(baseline_path.read_text())
        return {self.config.primary_metric: 0.0}

    def save_metrics(self, metrics: dict, label: str = "production"):
        path = self.metrics_dir / f"{label}_metrics.json"
        path.write_text(json.dumps(metrics, indent=2))

    def run(self, data_path: str, test_data_path: str, params: dict) -> bool:
        """Full CI/CD pipeline: validate → train → evaluate → gate → promote."""
        print("=== ML CI/CD Pipeline ===")

        # Step 1: Validate data
        if not self.validate_data(data_path):
            print("Pipeline FAILED at data validation")
            return False

        # Step 2: Train
        model_path = self.train(data_path, params)

        # Step 3: Evaluate
        new_metrics = self.evaluate(model_path, test_data_path)

        # Step 4: Compare with baseline
        baseline_metrics = self.load_baseline_metrics()
        result = self.compare_with_baseline(new_metrics, baseline_metrics)

        if result.passed:
            print(f"PROMOTED: {result.reason}")
            self.save_metrics(new_metrics)
            return True
        else:
            print(f"REJECTED: {result.reason}")
            return False


# Usage
config = PipelineConfig(
    data_path="data/training.csv",
    model_output_dir="models/",
    metrics_output_dir="metrics/",
    primary_metric="auc_roc",
    promotion_threshold=0.005,  # must improve AUC by at least 0.5%
)

pipeline = MLPipeline(config)
pipeline.run(
    data_path="data/training.csv",
    test_data_path="data/test.csv",
    params={"learning_rate": 0.01, "epochs": 50},
)
```

---

## Interview Angle

CI/CD for ML tests your understanding of **deployment risk management** and **automation maturity**. Key talking points:

- **Three triggers**: Code, data, and schedule. Traditional CI/CD only handles code.
- **Testing pyramid**: Unit → component → integration → E2E. ML adds data validation and model evaluation as test layers.
- **Deployment strategies**: Shadow (compare offline), canary (small traffic), full promotion. Each reduces blast radius.
- **Rollback**: Every deployment must be reversible. If metrics degrade, route traffic back to the previous model.

---

## Common Follow-Up Questions

1. **How do you handle data-triggered retraining?**

   The data pipeline emits an event on completion. The CI/CD system listens for this event, pulls the latest data, retrains, and runs the evaluation gate. If the new model passes, promote it.
2. **How do you test feature engineering changes?**

   Unit test individual feature transforms. Integration test the feature pipeline end-to-end on a sample. Compare feature distributions before and after the change.
3. **How do you handle expensive training (large models, long training times)?**

   Use a lightweight CI check (train on a small sample, verify loss decreases) for quick feedback. Full training happens post-merge. Consider distributed training to reduce wall-clock time.
4. **How do you manage multiple models in production?**

   Each model has its own CI/CD pipeline, but they share infrastructure (feature store, serving layer). Use a model registry to track versions and a metadata store to track dependencies between models.

---

## Common Mistakes

- **Testing only code, not data**: A perfectly tested training pipeline can produce a bad model if the input data is corrupted. Data validation is a first-class test.
- **No comparison gate**: Deploying every retrained model without comparing to the baseline. A retrained model can be worse due to data shifts or training instability.
- **Manual deployment**: Clicking buttons to deploy models. This is error-prone, not auditable, and not reproducible. Automate the entire pipeline.
- **No rollback plan**: Deploying a model without a way to revert. If the new model causes issues, you need to switch back in seconds, not hours.
- **Monolithic pipelines**: One giant script that does everything. Break into stages (validate, train, evaluate, deploy) so each stage can be tested, retried, and monitored independently.

---

## Connections

- **Experiment Tracking** provides the metrics and artifacts that CI/CD gates evaluate.
- **Model Registry** stores the production model version that CI/CD promotes and rolls back to.
- **Data Pipelines** trigger CI/CD when data changes and provide the training data.
- **Data Quality** checks are integrated into the CI pipeline as validation stages.
- **Observability** monitors deployed models and triggers rollback if metrics degrade.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the three triggers for ML CI/CD pipelines, and how do they differ from traditional software CI/CD?", "options": ["Only code changes trigger ML CI/CD", "Code changes, data changes, and scheduled retraining — traditional CI/CD only handles code triggers", "Only data changes trigger ML CI/CD", "Manual deployment is the only trigger"], "correct": 1, "explanation": "ML CI/CD has three triggers: (1) code changes (developer modifies training code), (2) data changes (upstream schema update, data quality shift), and (3) scheduled retraining (combat data drift). Traditional CI/CD only handles code. Data and schedule triggers are unique to ML."}, {"question": "What is the recommended promotion threshold for model evaluation gates?", "options": ["Any new model is automatically promoted", "New model must meet or exceed production model metric minus a tolerance (typically 0.1-0.5% for accuracy metrics)", "New model must be exactly equal to the production model", "Any model that trains without errors is promoted"], "correct": 1, "explanation": "The evaluation gate promotes if new_model_metric >= production_model_metric - tolerance. Tolerance accounts for evaluation noise (typically 0.1-0.5%). Without a comparison gate, retrained models can be worse due to data shifts or training instability — a retrained model is not automatically better."}, {"question": "Why should ML CI/CD use temporal train/test splits instead of random splits?", "options": ["Temporal splits are faster to compute", "Fraud patterns are temporal — random splits let the model see future patterns in training, producing overly optimistic evaluation results", "Random splits always produce better models", "Temporal splits require less data"], "correct": 1, "explanation": "Fraud, user behavior, and most ML data is temporal. Random splits leak future information into training — the model learns patterns that haven&#39;t happened yet. Temporal splits (train on months 1-5, test on month 6) simulate real deployment where the model only sees past data."}, {"question": "What is shadow deployment in ML CI/CD?", "options": ["Deploying the model to a backup server", "The new model receives real production traffic and makes predictions, but only the production model&#39;s results are returned to users — enabling comparison without risk", "Deploying without monitoring", "Deploying to a different region"], "correct": 1, "explanation": "Shadow deployment lets the new model score real traffic alongside the production model, but only the production model&#39;s results are served. This enables comparison of predictions on real data without any risk to users. If the shadow model performs better, it can be promoted to canary."}, {"question": "What is the training SLA guideline for retraining frequency?", "options": ["Training should take exactly 1 hour", "Training time should be less than half the retraining frequency — e.g., daily retraining requires training to complete in under 12 hours", "Training time doesn&#39;t matter as long as it completes", "Training should always take less than 1 minute"], "correct": 1, "explanation": "Training time < retraining_frequency / 2. If you retrain daily, training should complete in under 12 hours to leave room for evaluation and deployment. This ensures the pipeline can complete within the retraining window without cutting corners on validation."}]'></div>

<div class="flashcard-deck" data-deck-id="ci-cd-for-ml" data-cards='[{"front": "What are the three triggers for ML CI/CD pipelines?", "back": "Code changes, data changes, and scheduled retraining \u2014 traditional CI/CD only handles code triggers."}, {"front": "What is the evaluation gate formula for model promotion?", "back": "Promote if new_model_metric >= production_model_metric - tolerance, where tolerance accounts for evaluation noise (typically 0.1-0.5%)."}, {"front": "What is the training SLA formula?", "back": "training_time < retraining_frequency / 2 \u2014 if you retrain daily, training must complete in under 12 hours."}, {"front": "What are the stages of ML CD pipeline after code is merged?", "back": "Full training, model evaluation, comparison gate, shadow deployment, canary deployment, and full promotion."}, {"front": "What is the most common mistake in ML CI/CD?", "back": "Testing only code, not data \u2014 a perfectly tested pipeline can produce a bad model if input data is corrupted."}, {"front": "What is the testing pyramid for ML CI/CD?", "back": "Unit tests (functions/transforms), component tests (data validation/training), integration tests (full pipeline), and E2E tests (shadow/canary)."}]'></div>
