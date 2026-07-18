---
title: Model Registry
tags:
  - ml-system-design
  - mlops
  - model-registry
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Model Registry

## TL;DR

A model registry is a package manager + deployment board + audit log for ML models. It manages versions from experiment through staging to production to retirement, storing artifacts, metadata, lineage, and approval status. Without it, teams lose track of which model is live, what data it was trained on, and who approved it.

???+ eli5 "🧸 Explain Like I'm 5"
    A model registry is like a pharmacy's drug database: it tracks every version of every model, who approved it, when it was deployed, and what data it was trained on — so if a model starts behaving badly you can instantly see its history and roll back to the previous version. Without it, "which model is live right now?" becomes a detective question, and "roll back to last week's model" becomes a multi-hour fire drill.

---

## Intuition

**Analogy: A library catalog system.** A library does not just pile books on shelves. Each book has a catalog entry: title, author, edition, location, and status (available, checked out, archived). When you want the latest edition of a textbook, the catalog tells you exactly which shelf it is on. A model registry does the same for ML models: it tracks every version, knows which one is in production, and provides the metadata needed to reproduce, audit, or roll back any version.

---

```mermaid
stateDiagram-v2
    [*] --> Registered: Initial upload
    Registered --> Validation: Run tests
    Validation --> Staging: Tests pass
    Validation --> Rejected: Tests fail
    Staging --> Production: Approved rollout
    Production --> Shadow: Shadow deploy
    Shadow --> Production: Metrics match
    Shadow --> Staging: Rollback
    Production --> Archived: Superseded
    Archived --> [*]: Decommissioned
```

## How It Works

### Core Concepts

**Model** — A logical entity (e.g., "churn-prediction-model"). Represents the project, not a specific version.

**Model Version** — A specific trained artifact (weights, config, dependencies). Each training run that produces a promoted model creates a new version.

**Stages** — The lifecycle states a model version moves through:
- **None/Development** — Experimental, not deployed.
- **Staging** — Candidate for production. Under evaluation.
- **Production** — Currently serving live traffic.
- **Archived** — Retired. No longer serving.

**Artifact** — The serialized model file (pickle, ONNX, SavedModel, checkpoint). Stored in object storage (S3, GCS) with a reference in the registry.

**Metadata** — Training parameters, evaluation metrics, data version, code commit, approval history, deployment timestamp.

### Model Lifecycle

```text
Training Run → Register Version → Stage: None
                                    ↓
                              Evaluation Passes
                                    ↓
                              Stage: Staging
                                    ↓
                              Review & Approval
                                    ↓
                              Stage: Production (deploy)
                                    ↓
                              Next version promoted
                                    ↓
                              Stage: Archived
```

### Key Operations

**Register**: After a training run produces a satisfactory model, register it as a new version. Upload the artifact, record metadata, link to the experiment run.

**Transition**: Move a version between stages. Transition to production requires approval (manual or automated gate). Transitioning a new version to production automatically archives the previous production version.

**Fetch**: Retrieve a model by name and stage (e.g., "give me the production version of churn-model") or by version number. The serving layer uses this to load the correct model.

**Compare**: Side-by-side comparison of metrics, parameters, and lineage across versions. Used during review to decide which version to promote.

**Audit**: Who approved a version? When was it deployed? What data was it trained on? Required for compliance in regulated industries.

### Storage Architecture

A model registry typically has two components:

1. **Metadata store** — Database (PostgreSQL, MySQL) storing model metadata, version info, stage transitions, and approval records. This is queried for lookups, comparisons, and audits.

2. **Artifact store** — Object storage (S3, GCS, Azure Blob) storing the actual model files. The metadata store holds a reference (URI) to the artifact.

### Tools

**MLflow Model Registry** — Integrated with MLflow Tracking. Supports model stages, aliases, descriptions, and annotations. Widely adopted in the open-source ecosystem.

**Vertex AI Model Registry** (Google Cloud) — Managed registry with automatic evaluation, deployment to endpoints, and integration with Vertex Pipelines.

**SageMaker Model Registry** (AWS) — Supports model groups, approval workflows, and automatic deployment to SageMaker endpoints.

**Neptune.ai** — Lightweight registry with strong experiment tracking integration.

---

## Key Equations

**Version numbering**: Typically auto-incremented integers (v1, v2, v3). Some teams use semantic versioning (major.minor.patch) where major = architecture change, minor = retrain with new data, patch = hyperparameter tuning.

**Artifact size**: model_size = num_parameters × bytes_per_parameter. A 7B parameter model in FP16 ≈ 14 GB. Registry storage cost = model_size × num_versions × storage_price_per_gb.

**Retrieval latency**: time_to_load = artifact_download_time + deserialization_time. For a 1 GB model from S3 on the same region: ~seconds. Cross-region: ~10s of seconds. Cache locally to avoid repeated downloads.

---

## Code Implementation

```python
"""Minimal model registry with versioning, stages, and artifact management."""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import hashlib
from pathlib import Path


class Stage(Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


@dataclass
class ModelVersion:
    model_name: str
    version: int
    stage: Stage
    artifact_path: str
    metrics: dict[str, float]
    params: dict[str, str]
    tags: dict[str, str]
    description: str
    created_at: str
    created_by: str
    approved_by: str | None = None
    approval_note: str | None = None
    artifact_hash: str | None = None

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "version": self.version,
            "stage": self.stage.value,
            "artifact_path": self.artifact_path,
            "metrics": self.metrics,
            "params": self.params,
            "tags": self.tags,
            "description": self.description,
            "created_at": self.created_at,
            "created_by": self.created_by,
            "approved_by": self.approved_by,
            "approval_note": self.approval_note,
            "artifact_hash": self.artifact_hash,
        }


class ModelRegistry:
    def __init__(self, storage_dir: str = "model_registry"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.registry: dict[str, list[ModelVersion]] = {}  # model_name -> [versions]

    def register_model(
        self,
        model_name: str,
        artifact_path: str,
        metrics: dict[str, float],
        params: dict[str, str] | None = None,
        tags: dict[str, str] | None = None,
        description: str = "",
        created_by: str = "system",
    ) -> ModelVersion:
        versions = self.registry.get(model_name, [])
        version_num = len(versions) + 1

        # Compute artifact hash for integrity
        artifact_hash = self._hash_artifact(artifact_path)

        mv = ModelVersion(
            model_name=model_name,
            version=version_num,
            stage=Stage.DEVELOPMENT,
            artifact_path=artifact_path,
            metrics=metrics,
            params=params or {},
            tags=tags or {},
            description=description,
            created_at=datetime.utcnow().isoformat(),
            created_by=created_by,
            artifact_hash=artifact_hash,
        )

        versions.append(mv)
        self.registry[model_name] = versions
        print(f"Registered {model_name} v{version_num} (stage: {mv.stage.value})")
        return mv

    def transition_stage(
        self, model_name: str, version: int, new_stage: Stage, approved_by: str | None = None, note: str = ""
    ):
        mv = self.get_version(model_name, version)
        if not mv:
            raise ValueError(f"Version {version} not found for {model_name}")

        old_stage = mv.stage
        mv.stage = new_stage
        mv.approved_by = approved_by
        mv.approval_note = note

        # Auto-archive previous production version
        if new_stage == Stage.PRODUCTION:
            for v in self.registry[model_name]:
                if v.version != version and v.stage == Stage.PRODUCTION:
                    v.stage = Stage.ARCHIVED
                    print(f"Archived {model_name} v{v.version}")

        print(f"Transitioned {model_name} v{version}: {old_stage.value} → {new_stage.value}")

    def get_version(self, model_name: str, version: int) -> ModelVersion | None:
        for mv in self.registry.get(model_name, []):
            if mv.version == version:
                return mv
        return None

    def get_production_model(self, model_name: str) -> ModelVersion | None:
        for mv in reversed(self.registry.get(model_name, [])):
            if mv.stage == Stage.PRODUCTION:
                return mv
        return None

    def get_latest(self, model_name: str, stage: Stage | None = None) -> ModelVersion | None:
        versions = self.registry.get(model_name, [])
        if stage:
            versions = [v for v in versions if v.stage == stage]
        return versions[-1] if versions else None

    def compare_versions(self, model_name: str, v1: int, v2: int) -> dict:
        mv1 = self.get_version(model_name, v1)
        mv2 = self.get_version(model_name, v2)
        if not mv1 or not mv2:
            raise ValueError("One or both versions not found")
        return {
            "version_1": mv1.to_dict(),
            "version_2": mv2.to_dict(),
            "metric_diff": {
                k: mv2.metrics.get(k, 0) - mv1.metrics.get(k, 0) for k in set(mv1.metrics) | set(mv2.metrics)
            },
        }

    def list_models(self) -> list[str]:
        return list(self.registry.keys())

    def list_versions(self, model_name: str) -> list[dict]:
        return [mv.to_dict() for mv in self.registry.get(model_name, [])]

    def _hash_artifact(self, artifact_path: str) -> str:
        path = Path(artifact_path)
        if path.exists():
            return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        return "no-artifact"


# Usage
registry = ModelRegistry("models/registry")

# Register models
v1 = registry.register_model(
    "churn-prediction",
    artifact_path="models/churn_v1.pkl",
    metrics={"auc_roc": 0.87, "f1": 0.80},
    params={"model_type": "xgboost", "n_estimators": 100},
    description="Baseline XGBoost model",
)

v2 = registry.register_model(
    "churn-prediction",
    artifact_path="models/churn_v2.pkl",
    metrics={"auc_roc": 0.91, "f1": 0.85},
    params={"model_type": "xgboost", "n_estimators": 200},
    description="Increased estimators, added features",
)

# Promote v2 to production
registry.transition_stage("churn-prediction", 2, Stage.STAGING, approved_by="alice")
registry.transition_stage("churn-prediction", 2, Stage.PRODUCTION, approved_by="bob", note="AUC improved by 4%")

# Fetch production model
prod = registry.get_production_model("churn-prediction")
print(f"Production model: {prod.model_name} v{prod.version} (AUC: {prod.metrics['auc_roc']})")

# Compare versions
diff = registry.compare_versions("churn-prediction", 1, 2)
print(f"Metric diff: {diff['metric_diff']}")
```

---

## Interview Angle

The model registry comes up when discussing **deployment governance**, **reproducibility**, or **ML platform architecture**. Key talking points:

- **Problem**: Without a registry, you have model files scattered across notebooks, S3 buckets, and laptops. You don't know which version is in production, and rolling back requires guessing.
- **Solution**: A registry provides a single source of truth for model versions, their metadata, and their lifecycle stage.
- **Governance**: In regulated industries (finance, healthcare), you need to prove which model made which prediction, when it was approved, and what data it was trained on.

---

## Common Follow-Up Questions

1. **How is a model registry different from experiment tracking?**

   Experiment tracking records every training run (hundreds of trials). The registry only contains promoted candidates (a handful of versions). Tracking is for R&D; the registry is for deployment governance.
2. **How do you handle model dependencies?**

   Store the environment (requirements.txt, container image) alongside the artifact. On load, recreate the exact environment. Some registries support dependency validation on registration.
3. **How do you manage multiple models that depend on each other?**

   Use a deployment manifest or pipeline that specifies which versions of which models to deploy together. Treat the manifest as a versioned artifact.
4. **What happens to the registry when you roll back?**

   Transition the current production version back to staging (or archived) and re-transition the previous version to production. The serving layer fetches the new production version.

---

## Common Mistakes

- **Storing only the artifact, not metadata**: Without training params, metrics, and data version, you cannot reproduce or debug the model.
- **No approval workflow**: Deploying models without review. In regulated industries, this is a compliance violation. Even in non-regulated contexts, a second pair of eyes catches issues.
- **Version overwriting**: Replacing a model artifact in place instead of creating a new version. You lose the ability to compare, audit, or roll back.
- **No artifact integrity check**: A corrupted upload can produce a model that loads but makes garbage predictions. Hash artifacts on upload and verify on download.
- **Registry drift**: The registry says version 3 is in production, but the serving system loaded version 2. Integrate the serving layer's model loading with the registry API.

---

## Connections

- **Experiment Tracking** produces the candidate runs that feed into the model registry.
- **CI/CD for ML** automates the registration and stage transition process.
- **Model Serving** fetches the production model from the registry on deployment and reload.
- **Observability** monitors the production model and can trigger a rollback via the registry.
- **Data Pipelines** provide the training data version that is recorded in the model's metadata.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How is a model registry different from experiment tracking?", "options": ["They are the same thing", "Experiment tracking records every training run (hundreds of trials); the registry only contains promoted candidates (handful of versions) for deployment governance", "The registry tracks more experiments", "Experiment tracking handles deployment"], "correct": 1, "explanation": "Experiment tracking records every training run for R&D purposes. The model registry only contains promoted candidates — a handful of versions that passed evaluation gates. Tracking is for exploration; the registry is for deployment governance, audit trails, and rollback."}, {"question": "What are the four lifecycle stages a model version moves through?", "options": ["Train, test, validate, deploy", "Development, staging, production, and archived", "Draft, review, approved, rejected", "Create, evaluate, deploy, monitor"], "correct": 1, "explanation": "Model versions move through: Development (experimental), Staging (candidate under evaluation), Production (serving live traffic), and Archived (retired). Transitioning a new version to production automatically archives the previous production version."}, {"question": "What should be stored alongside every model artifact in the registry?", "options": ["Only the model file", "Training parameters, evaluation metrics, data version, code commit, approval history, and deployment timestamp", "Only the accuracy score", "Only the training date"], "correct": 1, "explanation": "Rich metadata is essential: training parameters enable reproduction, metrics enable comparison, data version enables debugging, code commit enables code traceability, approval history enables compliance, and deployment timestamp enables audit. Without this, you can&#39;t reproduce or debug the model."}, {"question": "What happens when you transition a new model version to production in a well-designed registry?", "options": ["The previous production version is deleted", "The previous production version is automatically archived, maintaining the ability to rollback", "Both versions serve traffic simultaneously", "Nothing happens to the previous version"], "correct": 1, "explanation": "Auto-archiving the previous production version maintains rollback capability. If the new model causes issues, the archived version can be re-transitioned to production instantly. Deleting old versions eliminates this safety net."}, {"question": "What is the most common mistake in model registry management?", "options": ["Having too many model versions", "Storing only the artifact without metadata — without training params, metrics, and data version, you cannot reproduce or debug the model", "Using the wrong storage backend", "Having too few model versions"], "correct": 1, "explanation": "Storing only the artifact without metadata is the most common and damaging mistake. Without training parameters, evaluation metrics, data version, and code commit, the model is a black box — you can&#39;t reproduce it, debug failures, or explain to regulators what data trained it."}]'></div>

<div class="flashcard-deck" data-deck-id="model-registry" data-cards='[{"front": "How is a model registry different from experiment tracking?", "back": "Experiment tracking records every training run (hundreds of trials); the registry only contains promoted candidates for deployment governance."}, {"front": "What is the artifact size formula for a model registry?", "back": "model_size = num_parameters \u00d7 bytes_per_parameter. A 7B parameter model in FP16 is about 14 GB."}, {"front": "What are the four lifecycle stages a model version moves through?", "back": "Development (experimental), staging (candidate under evaluation), production (serving live traffic), and archived (retired)."}, {"front": "What are the two components of a model registry storage architecture?", "back": "Metadata store (database for model metadata, version info, stage transitions) and artifact store (object storage for actual model files)."}, {"front": "What is the most common mistake in model registries?", "back": "Storing only the artifact without metadata \u2014 without training params, metrics, and data version, you cannot reproduce or debug the model."}, {"front": "What happens when you transition a new model version to production in a well-designed registry?", "back": "The previous production version is automatically archived, ensuring only one version is live at a time."}]'></div>
