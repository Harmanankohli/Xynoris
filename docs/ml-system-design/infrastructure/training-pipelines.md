# Training Pipelines

## Orchestration Frameworks

Training pipelines need orchestration to manage dependencies, retries, and scheduling. Here are the major options:

| Framework | Language | Best For | Key Strength | Key Weakness |
|-----------|----------|----------|--------------|--------------|
| **Airflow** | Python | General data + ML pipelines | Massive ecosystem, battle-tested | Verbose DAGs, no native ML abstractions |
| **Kubeflow Pipelines** | Python/YAML | Kubernetes-native ML | K8s native, containerized steps | Complex setup, steep learning curve |
| **Metaflow** | Python | Data scientist-friendly ML | Python-native, versioned by default | Less ecosystem than Airflow |
| **Prefect** | Python | Modern data workflows | Clean API, hybrid execution | Smaller community |
| **Dagster** | Python | Data-aware pipelines | Strong typing, asset-based model | Newer, less ML-specific |

### Airflow

The workhorse of data orchestration. ML teams use Airflow when they need to integrate training with existing data pipelines.

```python
from airflow import DAG
from airflow.operators.python import PythonOperator

with DAG("churn_training", schedule="@daily") as dag:
    ingest = PythonOperator(task_id="ingest", python_callable=ingest_data)
    preprocess = PythonOperator(task_id="preprocess", python_callable=clean_data)
    train = PythonOperator(task_id="train", python_callable=train_model)
    evaluate = PythonOperator(task_id="evaluate", python_callable=evaluate_model)
    register = PythonOperator(task_id="register", python_callable=register_model)

    ingest >> preprocess >> train >> evaluate >> register
```

**Pros**: Mature, large community, many integrations (Spark, Kubernetes, cloud services).
**Cons**: Not designed for ML — no experiment tracking, no model versioning, no GPU scheduling out of the box.

### Kubeflow Pipelines

Kubeflow runs each pipeline step as a Kubernetes pod, providing isolation and resource control:

```yaml
# Kubeflow pipeline step
- name: train-model
  image: my-training-image:latest
  resources:
    limits:
      nvidia.com/gpu: 4
      memory: "64Gi"
  env:
    - name: MODEL_TYPE
      value: "transformer"
```

**Pros**: Native GPU support, container isolation, scales with Kubernetes.
**Cons**: Requires Kubernetes expertise, heavy infrastructure footprint.

### Metaflow

Netflix's answer to ML infrastructure — Python-native with versioning built in:

```python
from metaflow import FlowSpec, step, resources

class TrainingFlow(FlowSpec):
    @step
    def start(self):
        self.next(self.train)

    @resources(cpu=8, gpu=4)
    @step
    def train(self):
        self.model = train_model(self.data)
        self.next(self.end)

    @step
    def end(self):
        print(f"Done. Metrics: {self.metrics}")
```

**Pros**: Clean Python API, automatic versioning, seamless cloud execution.
**Cons**: Less ecosystem breadth than Airflow.

### Prefect / Dagster

Modern alternatives that improve on Airflow's developer experience:

| Feature | Prefect | Dagster |
|---------|---------|---------|
| **API** | Decorator-based | Asset-based |
| **Execution** | Hybrid (local + cloud) | Fully managed or self-hosted |
| **Type system** | Optional | First-class |
| **ML focus** | General-purpose | Data-aware, good for feature pipelines |

---

## Pipeline Components

Every training pipeline has the same fundamental stages:

```mermaid
graph LR
    A[Data Ingestion] --> B[Preprocessing]
    B --> C[Feature Computation]
    C --> D[Training]
    D --> E[Evaluation]
    E --> F{Passes<br/>Gates?}
    F -->|Yes| G[Register Model]
    F -->|No| H[Alert & Stop]
    G --> I[Deploy]
```

### Stage Details

| Stage | Purpose | Key Concerns |
|-------|---------|--------------|
| **Data Ingestion** | Pull from sources | Schema validation, freshness checks |
| **Preprocessing** | Clean, filter, normalize | Deduplication, outlier handling |
| **Feature Computation** | Transform raw data to features | Point-in-time correctness, consistency |
| **Training** | Fit model to data | Reproducibility, resource management |
| **Evaluation** | Assess model quality | Metric selection, comparison to baseline |
| **Registration** | Store model artifact | Versioning, metadata, lineage |

---

## Reproducibility

Reproducibility is the ability to re-run a training pipeline and get the same model. Three pillars:

### Data Versioning

| Approach | Tool | Pros | Cons |
|----------|------|------|------|
| **Snapshot entire dataset** | DVC, lakehouse time travel | Simple | Expensive storage |
| **Log data fingerprints** | SHA256 of input files | Cheap | Cannot reconstruct |
| **Version data transformations** | dbt, Delta Lake | Incremental | Requires discipline |

### Code Versioning

Every training run must record: git commit hash, dependency versions (`requirements.txt` lock file), and hyperparameters. Tools: MLflow, Weights & Biases, custom metadata logging.

### Environment Versioning

| Layer | Approach |
|-------|----------|
| **OS + System libs** | Docker image (tagged with SHA) |
| **Python packages** | `pip freeze` / `poetry.lock` / `uv.lock` |
| **CUDA / cuDNN** | Docker base image version |
| **Random seeds** | Set seeds for all libraries (Python, NumPy, PyTorch, TF) |

### The Reproducibility Checklist

```
[ ] Data version hash recorded
[ ] Code commit hash recorded
[ ] All hyperparameters logged
[ ] Random seeds set
[ ] Docker image tagged
[ ] Dependency lock file saved
[ ] Evaluation metrics computed on fixed test set
```

---

## Distributed Training Orchestration

Large models require distributed training across multiple GPUs and machines.

### Data Parallelism

Split data across GPUs, replicate the model on each GPU:

| Framework | Communication | Best For |
|-----------|--------------|----------|
| **PyTorch DDP** | NCCL (GPU-to-GPU) | Standard distributed training |
| **Horovod** | NCCL / Gloo | Framework-agnostic, Uber-origin |
| **DeepSpeed** | ZeRO optimizer | Massive models (billions of params) |
| **FSDP** | PyTorch native | PyTorch-native sharded training |

### Pipeline Parallelism

Split the model layers across GPUs:

```
GPU 0: Layers 1-8
GPU 1: Layers 9-16
GPU 2: Layers 17-24
GPU 3: Layers 25-32
```

Data flows through the pipeline; each GPU processes its layers and passes activations to the next.

### Tensor Parallelism

Split individual layers (matrices) across GPUs. Used for attention heads in transformers:

```
GPU 0: Attention heads 1-8
GPU 1: Attention heads 9-16
```

### Orchestrating Distributed Training

```mermaid
graph TB
    ORCH[Orchestrator<br/>Kubeflow / Ray / SLURM]
    ORCH --> W1[Worker 0<br/>GPU 0-3]
    ORCH --> W2[Worker 1<br/>GPU 4-7]
    ORCH --> W3[Worker 2<br/>GPU 8-11]
    ORCH --> W4[Worker 3<br/>GPU 12-15]

    W1 <-->|NCCL| W2
    W2 <-->|NCCL| W3
    W3 <-->|NCCL| W4

    W1 --> CKPT[Checkpoint Store]
    W2 --> CKPT
    W3 --> CKPT
    W4 --> CKPT
```

---

## Hyperparameter Tuning

### Methods Comparison

| Method | Sample Efficiency | Parallelism | Best For |
|--------|-------------------|-------------|----------|
| **Grid Search** | Low (exponential) | Embarrassingly parallel | Small search spaces (< 10 params) |
| **Random Search** | Medium | Embarrassingly parallel | Medium spaces, baseline |
| **Bayesian (Optuna)** | High | Moderate | Expensive training runs |
| **Population-based** | High | High | Large-scale, dynamic schedules |
| **Ray Tune** | Varies | High | Distributed, any method |

### Optuna Example

```python
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
    n_layers = trial.suggest_int("n_layers", 1, 5)
    model = build_model(n_layers=n_layers)
    return train_and_evaluate(model, lr=lr)["accuracy"]

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100)
```

### Ray Tune

For distributed hyperparameter tuning across a cluster, Ray Tune provides a similar API but distributes trials across multiple GPUs/machines automatically.

---

## Pipeline Testing

| Test Level | What to Test | How |
|------------|-------------|-----|
| **Unit tests** | Feature transforms, data cleaning | Test individual functions with synthetic data |
| **Integration tests** | Pipeline stages together | Run full pipeline with small dataset |
| **Data contract tests** | Schema, nullability, ranges | Assert on data at each stage boundary |
| **Model quality gates** | Metric thresholds | Compare against baseline model |
| **Regression tests** | Metrics do not degrade | Compare new run vs. previous run |

### Quality Gates

Every training pipeline should have automated gates that compare new model metrics against baseline and block deployment on regression (e.g., AUC drop > 0.01, latency SLA violation).

---

## Scheduling Patterns

| Pattern | When to Use | Example |
|---------|-------------|---------|
| **Periodic (cron)** | Features change slowly, data available daily | Daily churn model retrain |
| **Event-triggered** | Data arrives irregularly, freshness matters | Retrain when new labeled data arrives |
| **Performance-triggered** | Model degrades, need refresh | Retrain when drift detected |
| **Continuous** | Online learning, always updating | Streaming model updates |

---

## Interview Angle

Training pipelines come up when discussing **ML system architecture**, **reproducibility**, or **scaling ML**. Key talking points:

- **Orchestration**: Airflow for general pipelines, Kubeflow for K8s-native, Metaflow for data-scientist-friendly.
- **Reproducibility**: Three pillars — data versioning, code versioning, environment versioning.
- **Distributed training**: Data parallelism for most cases, pipeline/tensor parallelism for massive models.
- **Tuning**: Bayesian methods (Optuna) for expensive runs, Ray Tune for distributed tuning.
- **Testing**: Quality gates prevent bad models from reaching production.

---

## Common Follow-Up Questions

1. **How do you handle pipeline failures in production?** — Retry with exponential backoff, checkpoint long-running steps (training), alert on-call if retries exhausted.
2. **How often should you retrain?** — Depends on data drift rate. Weekly for stable distributions, daily for fast-changing (e.g., pricing), triggered by monitoring for adaptive.
3. **How do you version training data?** — DVC for file-based data, Delta Lake time-travel for warehouse data, or hash-based fingerprints for reproducibility without full snapshots.
4. **Airflow vs. Kubeflow — when to choose which?** — Airflow if your ML pipeline is part of a larger data ecosystem. Kubeflow if you need GPU scheduling, container isolation, and are already on Kubernetes.
