---
title: Experiment Tracking
tags:
  - ml-system-design
  - mlops
  - experiment-tracking
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Experiment Tracking

## TL;DR

"I tried that in a notebook somewhere" is not a reproducible experiment. Experiment tracking systematically records code, data, hyperparameters, environment, and metrics so results are reproducible, comparable, and auditable. It transforms ad-hoc exploration into structured science.

???+ eli5 "🧸 Explain Like I'm 5"
    Experiment tracking is like a lab notebook for ML: every time you try a new model configuration, it automatically records what you changed, what data you used, and what results you got — so you can compare runs side by side and reproduce the best one six months later. Without it, you end up with 50 model files named "model_v3_final_FINAL2.pkl" and no memory of which one worked or why.

---

## Intuition

**Analogy: A lab notebook in science.** A chemist does not run reactions from memory. They record the reagents (data), conditions (hyperparameters), procedure (code version), and results (metrics) in a lab notebook. When an experiment works, they can reproduce it. When it fails, they know what was tried. Experiment tracking is the ML equivalent: every training run is an experiment, and every experiment gets a structured record.

---

```mermaid
stateDiagram-v2
    [*] --> Draft: Notebook exploration
    Draft --> Running: Execute training
    Running --> Completed: Training finishes
    Running --> Failed: Error or timeout
    Completed --> Registered: Best metrics
    Completed --> Archived: Poor result
    Registered --> Deployed: Promoted to prod
    Deployed --> Monitored: Track live metrics
    Monitored --> Archived: Retired
    Archived --> [*]: End of life
```

## How It Works

### What to Track

An experiment record captures five categories of information:

1. **Code** — The exact version of the training code (git commit hash). Two runs with different code are different experiments, even if hyperparameters match.

2. **Data** — Which dataset was used, including version, date range, and any filters applied. Ideally a hash or snapshot ID so the exact data can be reproduced.

3. **Hyperparameters** — Learning rate, batch size, architecture choices, regularization, random seeds — every knob that was turned.

4. **Metrics** — Training loss, validation accuracy, F1 score, AUC, latency — whatever is relevant. Track both aggregate metrics and per-epoch curves.

5. **Environment** — Library versions, GPU type, OS, container image. Subtle version differences can change results.

### Tracking Workflow

1. **Before training**: Initialize a run with a unique ID. Log the code version, data version, and hyperparameters.
2. **During training**: Log metrics at each epoch or step. Log artifacts (model checkpoints, plots) as they are produced.
3. **After training**: Log final metrics, the trained model artifact, and any evaluation results. Tag the run with metadata (team, project, experiment group).

### Tools

**MLflow** — Open-source, widely adopted. Provides a tracking server, experiment UI, and model registry. Supports Python, R, Java. Can be self-hosted or used via Databricks.

**Weights & Biases (W&B)** — Cloud-first experiment tracking with rich visualization (plots, tables, media). Strong collaboration features. Sweeps for hyperparameter optimization.

**Neptune.ai** — Lightweight experiment tracking with a focus on logging and comparison. Good for teams that want minimal setup.

**TensorBoard** — Google's visualization toolkit. Originally for TensorFlow, now framework-agnostic. Good for visualizing training curves.

**Custom logging** — Many teams start with structured logging to files or a database. Works until you need comparison, search, or collaboration features.

### Experiment Organization

Structure experiments into a hierarchy:

```text
Project: churn-prediction
  Experiment: baseline-logistic-regression
    Run: lr-0.001-batch-32-20240115
    Run: lr-0.01-batch-64-20240115
  Experiment: xgboost-hyperparameter-search
    Run: xgb-depth-6-estimators-100
    Run: xgb-depth-8-estimators-200
```

**Experiments** group related runs (e.g., all runs for a hypothesis). **Runs** are individual training executions. **Tags** enable cross-cutting labels ("best-so-far", "production-candidate", "abandoned").

### Comparison and Analysis

The value of tracking is in comparison. Key analysis patterns:

- **Metric comparison table**: Side-by-side metrics across runs to identify the best performer.
- **Learning curves**: Plot training and validation loss over epochs to detect overfitting.
- **Hyperparameter importance**: Correlate hyperparameters with outcomes to understand what matters.
- **Parallel coordinates plot**: Visualize the relationship between multiple hyperparameters and metrics.

---

## Key Equations

**Reproducibility**: A run is reproducible if, given the same code + data + parameters + environment, you get the same metrics (within floating-point tolerance).

**Metric logging frequency**: log_interval = total_steps / desired_resolution. For 10K training steps and 100 logged points, log every 100 steps.

**Storage cost**: cost_per_run ≈ num_metrics × num_steps × bytes_per_entry + artifact_size. A run with 5 metrics logged every 100 steps for 10K steps ≈ 500 entries × 50 bytes = 25 KB (negligible compared to model artifacts).

---

## Code Implementation

```python
"""Minimal experiment tracker with structured logging and comparison."""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime


@dataclass
class Run:
    run_id: str
    experiment_name: str
    params: dict = field(default_factory=dict)
    metrics: dict[str, list[dict]] = field(default_factory=dict)  # metric_name -> [{step, value, timestamp}]
    tags: dict[str, str] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    status: str = "running"
    start_time: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    end_time: str | None = None

    def log_param(self, key: str, value):
        self.params[key] = value

    def log_params(self, params: dict):
        self.params.update(params)

    def log_metric(self, key: str, value: float, step: int = 0):
        if key not in self.metrics:
            self.metrics[key] = []
        self.metrics[key].append({
            "step": step,
            "value": value,
            "timestamp": datetime.utcnow().isoformat(),
        })

    def log_artifact(self, path: str):
        self.artifacts.append(path)

    def set_tag(self, key: str, value: str):
        self.tags[key] = value

    def finish(self, status: str = "completed"):
        self.status = status
        self.end_time = datetime.utcnow().isoformat()

    def get_final_metric(self, key: str) -> float | None:
        if key in self.metrics and self.metrics[key]:
            return self.metrics[key][-1]["value"]
        return None

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "experiment_name": self.experiment_name,
            "params": self.params,
            "metrics": self.metrics,
            "tags": self.tags,
            "artifacts": self.artifacts,
            "status": self.status,
            "start_time": self.start_time,
            "end_time": self.end_time,
        }


class ExperimentTracker:
    def __init__(self, tracking_dir: str = "mlruns"):
        self.tracking_dir = Path(tracking_dir)
        self.tracking_dir.mkdir(parents=True, exist_ok=True)
        self.active_run: Run | None = None

    def start_run(self, experiment_name: str, run_name: str | None = None) -> Run:
        run_id = run_name or f"run-{int(time.time())}"
        run = Run(run_id=run_id, experiment_name=experiment_name)
        self.active_run = run
        print(f"Started run: {run_id} (experiment: {experiment_name})")
        return run

    def end_run(self, status: str = "completed"):
        if self.active_run:
            self.active_run.finish(status)
            self._save_run(self.active_run)
            print(f"Ended run: {self.active_run.run_id} (status: {status})")
            self.active_run = None

    def _save_run(self, run: Run):
        exp_dir = self.tracking_dir / run.experiment_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        run_file = exp_dir / f"{run.run_id}.json"
        run_file.write_text(json.dumps(run.to_dict(), indent=2))

    def load_run(self, experiment_name: str, run_id: str) -> Run:
        run_file = self.tracking_dir / experiment_name / f"{run_id}.json"
        data = json.loads(run_file.read_text())
        run = Run(run_id=data["run_id"], experiment_name=data["experiment_name"])
        run.params = data["params"]
        run.metrics = data["metrics"]
        run.tags = data["tags"]
        run.artifacts = data["artifacts"]
        run.status = data["status"]
        run.start_time = data["start_time"]
        run.end_time = data["end_time"]
        return run

    def compare_runs(self, experiment_name: str, metric_key: str) -> list[dict]:
        exp_dir = self.tracking_dir / experiment_name
        if not exp_dir.exists():
            return []
        results = []
        for run_file in exp_dir.glob("*.json"):
            data = json.loads(run_file.read_text())
            final_metric = data["metrics"].get(metric_key, [{}])
            final_value = final_metric[-1]["value"] if final_metric else None
            results.append({
                "run_id": data["run_id"],
                "params": data["params"],
                f"final_{metric_key}": final_value,
                "status": data["status"],
            })
        return sorted(results, key=lambda x: x.get(f"final_{metric_key}") or 0, reverse=True)


# Usage
tracker = ExperimentTracker("mlruns")

# Run 1
run = tracker.start_run("churn-model", "baseline-lr")
run.log_params({"learning_rate": 0.001, "batch_size": 32, "epochs": 10})
for epoch in range(10):
    run.log_metric("train_loss", 1.0 / (epoch + 1), step=epoch)
    run.log_metric("val_auc", 0.6 + 0.03 * epoch, step=epoch)
run.set_tag("status", "baseline")
tracker.end_run("completed")

# Run 2
run = tracker.start_run("churn-model", "tuned-lr")
run.log_params({"learning_rate": 0.01, "batch_size": 64, "epochs": 10})
for epoch in range(10):
    run.log_metric("train_loss", 0.8 / (epoch + 1), step=epoch)
    run.log_metric("val_auc", 0.65 + 0.025 * epoch, step=epoch)
run.set_tag("status", "candidate")
tracker.end_run("completed")

# Compare
comparison = tracker.compare_runs("churn-model", "val_auc")
for r in comparison:
    print(f"{r['run_id']}: val_auc={r['final_val_auc']:.4f} | {r['params']}")
```

---

## Interview Angle

Experiment tracking comes up when discussing **reproducibility**, **collaboration**, or **ML platform design**. Key talking points:

- **Why**: Without tracking, you cannot reproduce results, compare approaches, or onboard new team members to ongoing experiments.
- **What to track**: Code version, data version, hyperparameters, metrics, environment. The goal is that any run can be reproduced from its record.
- **When to invest**: As soon as you have >2 people working on models, or >10 experiments to compare, structured tracking pays for itself.

---

## Common Follow-Up Questions

1. **How do you track data versions?**

   Hash the dataset (or a sample), store the hash alongside the run. For large datasets, track the pipeline run ID that produced the data. Tools like DVC provide data versioning.
2. **How do you handle distributed training?**

   Log from the rank-0 process only. Aggregate metrics across workers before logging. MLflow and W&B handle this natively.
3. **How do you compare experiments across different metrics?**

   Use parallel coordinates plots or a comparison table. Rank by primary metric, filter by secondary constraints (latency < 50ms, model size < 100MB).
4. **How do you prevent experiment bloat?**

   Tag runs with purpose (baseline, ablation, production-candidate). Archive or delete abandoned runs. Set retention policies.

---

## Common Mistakes

- **Tracking only final metrics**: You need per-epoch curves to diagnose overfitting, learning rate issues, and convergence problems. Log step-level metrics.
- **No data versioning**: Two runs with the same code and hyperparameters but different data snapshots are not comparable. Always record the data version.
- **Inconsistent naming**: Using "lr" in one run and "learning_rate" in another makes comparison painful. Standardize parameter names.
- **No environment capture**: A run that works with PyTorch 1.13 may fail with PyTorch 2.0. Record library versions.
- **Tracking too much**: Logging every batch loss for a 1M-step training run creates massive storage costs. Log at a reasonable interval (every N steps or every epoch).

---

## Connections

- **Data Pipelines** produce the datasets that experiments consume. Track the pipeline run ID alongside the experiment.
- **Feature Stores** define which features were used. Track the feature set version in the experiment record.
- **Model Registry** is where the best experiments are promoted. The tracking system informs which run to promote.
- **CI/CD for ML** uses experiment metrics to gate promotions (e.g., "only promote if val_auc > 0.85").
- **Observability** continues tracking after deployment, monitoring production metrics alongside training metrics.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What five categories of information should every experiment record capture?", "options": ["Accuracy, loss, F1, AUC, and latency", "Code version, data version, hyperparameters, metrics, and environment", "Training data, test data, validation data, predictions, and errors", "Model architecture, optimizer, learning rate, batch size, and epochs"], "correct": 1, "explanation": "The five categories are: (1) code — git commit hash, (2) data — dataset version/hash, (3) hyperparameters — every knob that was turned, (4) metrics — aggregate and per-epoch curves, (5) environment — library versions, GPU type, container image. All five are needed for reproducibility."}, {"question": "When should an organization invest in structured experiment tracking?", "options": ["Only when they have 100+ experiments", "As soon as they have more than 2 people working on models or more than 10 experiments to compare", "Only after deploying to production", "Never — notebooks are sufficient"], "correct": 1, "explanation": "Structured tracking pays for itself when you have >2 people (collaboration needs) or >10 experiments (comparison needs). Without tracking, results are scattered across notebooks, team members can&#39;t build on each other&#39;s work, and reproducing results becomes guesswork."}, {"question": "Why should you log per-epoch metrics rather than only final metrics?", "options": ["Per-epoch metrics use less storage", "Per-epoch curves are needed to diagnose overfitting, learning rate issues, and convergence problems — final metrics alone hide these failure modes", "Final metrics are always sufficient", "Per-epoch metrics are required by MLflow"], "correct": 1, "explanation": "Training and validation loss curves reveal overfitting (validation loss increases while training loss decreases), learning rate issues (loss oscillates or plateaus), and convergence problems. Final metrics alone can&#39;t diagnose these issues — a model with good final metrics might have been better at epoch 50."}, {"question": "How should you handle distributed training in experiment tracking?", "options": ["Log from every GPU independently", "Log from the rank-0 process only, aggregating metrics across workers before logging", "Don&#39;t track distributed training runs", "Log only the master node&#39;s metrics without aggregation"], "correct": 1, "explanation": "In distributed training, only the rank-0 process should log to avoid duplicate entries. Metrics should be aggregated across all workers (e.g., averaging loss across GPUs) before logging. MLflow and W&B handle this natively with distributed training integrations."}, {"question": "What is the most common mistake in experiment tracking?", "options": ["Tracking too many experiments", "Tracking only final metrics without per-epoch curves, and not versioning the training data", "Using the wrong tracking tool", "Logging too many hyperparameters"], "correct": 1, "explanation": "The two most common mistakes are: (1) tracking only final metrics — you need per-epoch curves to diagnose training issues, and (2) no data versioning — two runs with the same code and hyperparameters but different data snapshots are not comparable. Both undermine the core value of tracking."}]'></div>

<div class="flashcard-deck" data-deck-id="experiment-tracking" data-cards='[{"front": "What five categories of information should every experiment record capture?", "back": "Code version, data version, hyperparameters, metrics, and environment \u2014 all five are needed for reproducibility."}, {"front": "What is the storage cost formula for experiment tracking?", "back": "cost_per_run \u2248 num_metrics \u00d7 num_steps \u00d7 bytes_per_entry + artifact_size. A typical run with 5 metrics logged every 100 steps for 10K steps is about 25 KB."}, {"front": "When should an organization invest in structured experiment tracking?", "back": "As soon as you have more than 2 people working on models or more than 10 experiments to compare."}, {"front": "What are the five categories of information every experiment record should capture?", "back": "Code version, data version, hyperparameters, metrics, and environment."}, {"front": "What is the most common mistake in experiment tracking?", "back": "Tracking only final metrics \u2014 you need per-epoch curves to diagnose overfitting, learning rate issues, and convergence problems."}, {"front": "What is the difference between an experiment and a run in experiment tracking?", "back": "Experiments group related runs (e.g., all runs for a hypothesis). Runs are individual training executions."}]'></div>
