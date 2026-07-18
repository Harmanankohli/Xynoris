---
title: Model Management
tags:
  - ml-system-design
  - infrastructure
  - model-management
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Model Management

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Training Pipelines](training-pipelines.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Model management is the version control and deployment system for trained models. Without it, teams lose track of which model is serving production, can't roll back when a new model is worse, and have no record of what data or code produced each version. A model registry stores every trained model with its metadata, and the deployment system handles promoting a model from staging to production and rolling it back if metrics drop — the same way git handles code, but for model artifacts.

```mermaid
stateDiagram-v2
    [*] --> Development: Training in progress
    Development --> Staging: Candidate for review
    Staging --> Production: Approved & deployed
    Production --> Monitoring: Live with tracking
    Monitoring --> Rollback: Metrics degrade
    Monitoring --> Staging: Newer version
    Rollback --> Production: Previous version
    Production --> Archived: Superseded
    Archived --> [*]: Decommissioned
```

## Model Registry

A model registry is the central catalog for all production ML models. It stores model artifacts, metadata, and deployment status.

### What to Store

| Item | Purpose | Example |
|------|---------|---------|
| **Model artifact** | The trained weights/file | `model_v3.onnx` (2.3 GB) |
| **Framework** | Training framework | PyTorch 2.1, TensorFlow 2.15 |
| **Metrics** | Evaluation results | `{"accuracy": 0.94, "auc": 0.97}` |
| **Hyperparameters** | Training config | `{"lr": 0.001, "epochs": 50}` |
| **Feature list** | Required features | `["user_age", "purchase_count_7d", ...]` |
| **Training data** | Dataset version | `s3://data/events/2024-01-15/` |
| **Code version** | Git commit | `abc123` |
| **Owner** | Responsible team | `recommendations-team` |
| **Status** | Lifecycle stage | `staging`, `production`, `archived` |

### Registry Tools

| Tool | Type | Key Strength |
|------|------|--------------|
| **MLflow** | Open-source | Framework-agnostic, large ecosystem |
| **Weights & Biases** | Managed | Experiment tracking + registry |
| **SageMaker Model Registry** | AWS | Tight SageMaker integration |
| **Vertex AI Model Registry** | GCP | BigQuery integration |
| **Neptune.ai** | Managed | Metadata focus, team collaboration |

### MLflow Model Registry

The most popular open-source option:

```python
import mlflow

# Log model during training
with mlflow.start_run():
    model = train_model(data)
    mlflow.log_params({"lr": 0.001, "epochs": 50})
    mlflow.log_metrics({"accuracy": 0.94, "auc": 0.97})
    mlflow.pytorch.log_model(model, "model")

    # Register to model registry
    model_uri = f"runs:/{mlflow.active_run().info.run_id}/model"
    mlflow.register_model(model_uri, "churn-predictor")
```

---

## Model Versioning

### Semantic Versioning for Models

| Version | Meaning | Example Change |
|---------|---------|---------------|
| **Major (v2.0.0)** | Breaking change — new features required, different API | Added 5 new input features |
| **Minor (v1.1.0)** | Improvement — same API, better performance | Retrained on newer data |
| **Patch (v1.0.1)** | Fix — hotfix, no behavioral change | Fixed preprocessing bug |

### Linking to Data and Code

Every model version must link to:

```mermaid
graph LR
    M[Model v2.1.0] --> D[Training Data<br/>events_2024-01-15.parquet]
    M --> C[Code<br/>commit abc123]
    M --> E["Environment<br/>docker:train-v2.1@sha256:xyz"]
    M --> H[Hyperparams<br/>lr=0.001, epochs=50]
    M --> MET[Metrics<br/>auc=0.97, latency=12ms]

linkStyle default stroke:#888,stroke-width:1.5px;
```

This chain enables full reproducibility — given the same data, code, and environment, you should get the same model.

---

## Model Lineage

Lineage tracks the full chain from raw data to deployed prediction:

```mermaid
graph TB
    subgraph "Data Lineage"
        RAW[Raw Events] --> CLEAN[Cleaned Data]
        CLEAN --> FEATURES[Computed Features]
    end

    subgraph "Model Lineage"
        FEATURES --> TRAIN[Training Run #142]
        TRAIN --> MODEL[Model v2.1.0]
    end

    subgraph "Deployment Lineage"
        MODEL --> STAGING[Staging Deployment]
        STAGING --> PROD[Production Deployment]
        PROD --> PRED[Predictions]
    end

    subgraph "Feedback Loop"
        PRED --> LABELS[Ground Truth Labels]
        LABELS --> RAW
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Why Lineage Matters

1. **Debugging** — "Model v2.1.0 is producing bad predictions." Trace back: which data was it trained on? Which features changed?
2. **Compliance** — Regulators may ask: "What data trained this model that denied a loan?"
3. **Impact analysis** — "We need to change the events schema." Which models and deployments are affected?

---

## Approval Workflow

Production models need governance before deployment:

```mermaid
graph LR
    A[Data Scientist<br/>trains model] --> B[Auto Checks<br/>metrics, tests]
    B --> C{Passes?}
    C -->|Yes| D[Peer Review<br/>code + model review]
    C -->|No| A
    D --> E[ML Lead Approval<br/>business sign-off]
    E --> F[Staging Deploy<br/>shadow mode]
    F --> G{Staging OK?}
    G -->|Yes| H[Production Deploy<br/>canary rollout]
    G -->|No| A
    H --> I[Monitor<br/>24-48h soak]
    I --> J{Healthy?}
    J -->|Yes| K[Fully Promoted]
    J -->|No| L[Rollback]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Automated Checks

| Check | Threshold | Action |
|-------|-----------|--------|
| **Metric regression** | AUC drops > 0.01 vs. baseline | Block deployment |
| **Latency SLA** | p99 > 50ms | Block deployment |
| **Fairness check** | Demographic parity gap > 5% | Flag for human review |
| **Data quality** | > 1% null features | Block deployment |
| **Model size** | > 2x previous version | Flag for review |

---

## Rollback Strategies

### Instant Rollback

Keep the previous model version loaded and ready:

```mermaid
graph LR
    LB[Load Balancer] --> V2[Model v2.1.0<br/>CURRENT]
    LB -.->|fallback| V1[Model v2.0.0<br/>STANDBY]

linkStyle default stroke:#888,stroke-width:1.5px;
```

If monitoring detects degradation, switch traffic back to v2.0.0 in seconds.

### Blue-Green Deployment

```mermaid
graph TB
    LB[Load Balancer] --> BLUE[Blue Environment<br/>Model v2.0.0<br/>CURRENT]
    LB -.->|switch| GREEN[Green Environment<br/>Model v2.1.0<br/>NEW]

    MON[Monitor] --> BLUE
    MON --> GREEN

linkStyle default stroke:#888,stroke-width:1.5px;
```

Both versions run simultaneously. Traffic switches from blue to green after validation. Rollback is instant — switch back to blue.

### Canary Deployment

```mermaid
graph TB
    LB[Load Balancer] --> V1[Model v2.0.0<br/>90% traffic]
    LB --> V2[Model v2.1.0<br/>10% traffic]
    MON[Monitor] --> V1
    MON --> V2

linkStyle default stroke:#888,stroke-width:1.5px;
```

Gradually increase traffic to the new version (10% → 25% → 50% → 100%) while monitoring for issues.

---

## Multi-Model Management

At scale, organizations manage hundreds of models:

| Challenge | Solution |
|-----------|----------|
| **Model sprawl** | Central registry with ownership tags |
| **Dependency tracking** | Lineage graph (which models share features?) |
| **Resource management** | Model-to-GPU mapping, auto-scaling per model |
| **Cost tracking** | Per-model cost attribution (compute + storage) |
| **Stale models** | Automated freshness alerts (retrain if > N days old) |

### Model Inventory Dashboard

A production model inventory should answer:

- How many models are in production? (e.g., 247)
- Which models are stale (> 30 days since last retrain)?
- Which models are consuming the most resources?
- Which models share features (dependency risk)?
- What is the total infrastructure cost per team?

---

## LLM Model Management

LLMs introduce new management challenges:

### Version Layers

| Layer | Version Source | Change Frequency |
|-------|---------------|-----------------|
| **Base model** | Provider version (GPT-4-turbo, Claude 3) | Quarterly |
| **Fine-tuned model** | Your training run | Monthly |
| **Prompt template** | Your prompt engineering | Weekly |
| **System prompt** | Your instructions | Daily |
| **RAG context** | Your knowledge base | Continuous |

### Prompt Version Management

```yaml
# prompt_registry/purchase_classifier/v3.yaml
name: purchase_intent_classifier
version: 3
model: gpt-4-turbo
template: |
  Classify the user's purchase intent based on their message.
  Categories: {categories}

  User message: {message}

  Respond with JSON: {"intent": "...", "confidence": 0.0-1.0}
evaluation:
  accuracy: 0.92
  latency_p50: 340ms
  cost_per_1k: $2.10
changelog: "Added few-shot examples for ambiguous cases"
```

### Base Model Updates

When providers release new model versions:

1. **Regression test** — Run evaluation suite on new model version.
2. **A/B test** — Compare new vs. old with real traffic.
3. **Rollback plan** — Keep the previous model version available.
4. **Cost analysis** — New model may have different pricing.

---

## Interview Angle

Model management comes up when discussing **ML governance**, **production ML operations**, or **scaling ML teams**. Key talking points:

- **Registry**: Central catalog for all models with metadata, metrics, and deployment status.
- **Versioning**: Semantic versioning linking model to data, code, and environment.
- **Lineage**: Track from raw data → features → model → deployment → predictions.
- **Rollback**: Blue-green or canary deployments for instant rollback capability.
- **LLM management**: New challenges — prompt versioning, base model updates, multi-layer versioning.

---

## Common Follow-Up Questions

1. **How do you manage model dependencies?**

   Feature lineage shows which models share features. When changing a feature, check the impact graph before deploying.
2. **How do you handle model deprecation?**

   Mark as deprecated in registry, set a removal date, notify consumers, and archive after the grace period.
3. **What is the most important thing in a model registry?**

   The link between model artifact and training data + code. Without this, you cannot reproduce or debug.
4. **How do you manage LLM costs?**

   Track tokens per request, cache common responses, use smaller models for simple tasks, set budget alerts per team.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most important piece of information stored in a model registry?", "options": ["The model file size", "The link between model artifact and training data + code version, enabling full reproducibility", "The number of parameters in the model", "The training GPU type used"], "correct": 1, "explanation": "The link between model artifact and training data + code version is the most critical registry information. Without this chain, you cannot reproduce or debug the model. This enables full reproducibility — given the same data, code, and environment, you get the same model."}, {"question": "What does semantic versioning (major.minor.patch) mean for ML models?", "options": ["Major = new features required/different API, minor = same API/better performance, patch = hotfix/no behavioral change", "Major = retrain, minor = hyperparameter tuning, patch = code fix", "Major = new dataset, minor = new model architecture, patch = bug fix", "All versions are equivalent"], "correct": 0, "explanation": "Major version (v2.0.0) indicates breaking changes like new input features. Minor version (v1.1.0) indicates improvements with the same API, like retraining on newer data. Patch version (v1.0.1) indicates fixes with no behavioral change, like fixing a preprocessing bug."}, {"question": "What deployment strategy enables instant rollback if a new model causes issues?", "options": ["Direct deployment replacing the old model", "Blue-green deployment — both versions run simultaneously and traffic switches atomically", "Manual deployment with a 24-hour soak period", "Deploying to a single server first"], "correct": 1, "explanation": "Blue-green deployment runs both the old (blue) and new (green) versions simultaneously. Traffic switches from blue to green after validation. If issues are detected, switching back to blue provides instant rollback — no re-deployment needed."}, {"question": "What are the five version layers in LLM management?", "options": ["Input, processing, output, storage, and monitoring", "Base model, fine-tuned model, prompt template, system prompt, and RAG context", "Training, validation, testing, staging, and production", "Code, data, model, features, and metrics"], "correct": 1, "explanation": "LLM management has five version layers: base model (quarterly changes), fine-tuned model (monthly), prompt template (weekly), system prompt (daily), and RAG context (continuous). Each layer changes at a different frequency and requires different management strategies."}, {"question": "What automated checks should block model deployment?", "options": ["Only checking if the model file loads correctly", "Metric regression (AUC drop > 0.01), latency SLA violation (p99 > 50ms), fairness gap (> 5%), and data quality issues (> 1% null features)", "Only checking model accuracy against a test set", "Any check that finds any difference from the previous model"], "correct": 1, "explanation": "Automated deployment gates should check multiple dimensions: metric regression against baseline, latency SLA compliance, fairness constraints across demographic groups, and data quality of input features. These catch different failure modes before they reach production."}]'></div>

<div class="flashcard-deck" data-deck-id="model-management" data-cards='[{"front": "What is the most important piece of information stored in a model registry?", "back": "The link between model artifact and training data + code version. Without this chain, you cannot reproduce or debug the model. Given the same data, code, and environment, you must get the same model."}, {"front": "What does semantic versioning (major.minor.patch) mean for ML models?", "back": "Major (v2.0.0) = breaking change requiring new features or different API. Minor (v1.1.0) = same API with better performance, like retraining on newer data. Patch (v1.0.1) = hotfix with no behavioral change, like fixing a preprocessing bug."}, {"front": "What deployment strategy enables instant rollback if a new model causes issues?", "back": "Blue-green deployment - both old (blue) and new (green) versions run simultaneously. Traffic switches from blue to green after validation. Rollback is instant by switching back to blue with no re-deployment needed."}, {"front": "What are the five version layers in LLM model management?", "back": "Base model (provider version, changes quarterly), fine-tuned model (your training run, monthly), prompt template (your prompt engineering, weekly), system prompt (your instructions, daily), and RAG context (knowledge base, continuous)."}, {"front": "What automated checks should block model deployment?", "back": "Metric regression (AUC drops > 0.01 vs baseline), latency SLA (p99 > 50ms), fairness check (demographic parity gap > 5%), data quality (>1% null features), and model size (>2x previous version)."}, {"front": "Why does model lineage matter for debugging and compliance?", "back": "It enables tracing from raw data to deployed predictions: which data trained the model, which features changed, which deployments are affected by a schema change. Essential for debugging, regulatory compliance, and impact analysis."}]'></div>

