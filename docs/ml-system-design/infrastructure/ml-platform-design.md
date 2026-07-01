# ML Platform Design

## Why Build Internal ML Platforms

Most organizations hit the same wall: data scientists build models in notebooks, engineers struggle to productionize them, and every team reinvents the same infrastructure. An internal ML platform solves this by:

1. **Standardizing the ML lifecycle** — From data to deployment, every model follows the same path.
2. **Enabling non-ML experts** — Product engineers can train and deploy models through abstractions.
3. **Reducing time-to-production** — From months to days for a new model.
4. **Enforcing governance** — Audit trails, access control, compliance checks built in.

> An ML platform is to machine learning what Kubernetes is to container orchestration — a layer that abstracts away infrastructure complexity.

---

## Platform Components

```mermaid
graph TB
    subgraph "Data Layer"
        FS[Feature Store]
        DQ[Data Quality]
        DP[Data Pipelines]
    end

    subgraph "Development Layer"
        NB[Notebooks / IDEs]
        EXP[Experiment Tracking]
        REG[Model Registry]
    end

    subgraph "Training Layer"
        TRAIN[Training Orchestration]
        HP[Hyperparameter Tuning]
        DIST[Distributed Training]
    end

    subgraph "Serving Layer"
        ONLINE[Online Inference]
        BATCH_INF[Batch Inference]
        EDGE[Edge Deployment]
    end

    subgraph "Operations Layer"
        MON[Monitoring & Alerting]
        DRIFT[Drift Detection]
        INCIDENT[Incident Management]
    end

    subgraph "Cross-Cutting"
        AUTH[Auth & Access Control]
        AUDIT[Audit Logging]
        COST[Cost Management]
    end

    DP --> FS
    DQ --> FS
    FS --> TRAIN
    NB --> EXP
    TRAIN --> REG
    REG --> ONLINE
    REG --> BATCH_INF
    REG --> EDGE
    ONLINE --> MON
    MON --> DRIFT
    DRIFT --> INCIDENT
```

---

## Company Platforms

### Uber — Michelangelo

Uber's ML platform handles 1000+ models in production:

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Feature Store | Palette | Feature computation and serving |
| Training | Spark + Horovod | Distributed model training |
| Model Store | Custom | Versioned model artifacts |
| Serving | Custom (C++) | Low-latency online inference |
| Monitoring | Custom | Real-time model performance |

**Key design decisions:**
- Standardized on Python for model definition, Java/C++ for serving.
- Every model must go through the platform — no shadow infrastructure.
- Built-in A/B testing integration for safe rollouts.

### Meta — FBLearner / Metamate

Meta's platform (now evolved into Metamate for GenAI) supports 1000s of models:

- **FBLearner Flow** — DAG-based workflow engine for training pipelines.
- **FBLearner Predict** — Online and batch prediction serving.
- **Metamate** — Newer platform for LLM fine-tuning, evaluation, and deployment.
- **Scale**: Trains models on thousands of GPUs, serves billions of predictions per second.

### Google — TFX (TensorFlow Extended)

Google's open-source ML platform:

| Component | Purpose |
|-----------|---------|
| **TFX Transform** | Feature engineering (TensorFlow graphs) |
| **TFX Trainer** | Model training |
| **TFX Evaluator** | Model validation |
| **TFX Pusher** | Model deployment |
| **TFX Data Validation** | Data quality checks |
| **ML Metadata** | Lineage tracking |

**Key insight**: TFX defines the pipeline as a DAG of components, each with a standard interface. This enables swapping implementations (e.g., local training vs. distributed training) without changing the pipeline definition.

### Netflix — Metaflow

Netflix open-sourced Metaflow for human-friendly ML infrastructure:

```python
from metaflow import FlowSpec, step

class ChurnFlow(FlowSpec):
    @step
    def start(self):
        self.raw_data = load_data()
        self.next(self.train)

    @step
    def train(self):
        self.model = train_model(self.raw_data)
        self.next(self.deploy)

    @step
    def deploy(self):
        deploy_model(self.model)
        self.next(self.end)
```

**Key design**: Python-native, versioned by default (every run snapshots code + data + environment), integrates with existing infrastructure (AWS, Kubernetes).

### Airbnb — Bighead

Airbnb's end-to-end ML platform:

- **Zipline** — Feature computation and serving.
- **Bighead** — Model training and serving.
- **UniForm** — Unified model format across frameworks.
- **Key focus**: Democratizing ML so non-ML engineers can build and deploy models.

---

## Abstraction Levels

ML platforms can operate at different abstraction levels:

```mermaid
graph LR
    LOW[Low-Level<br/>Raw GPUs + Docker<br/>Full control] --> MID[Mid-Level<br/>Kubeflow Pipelines<br/>Some abstractions]
    MID --> HIGH[High-Level<br/>Config-driven<br/>AutoML]
    HIGH --> SELF[Self-Serve<br/>UI-only<br/>No code required]
```

| Level | User | Interface | Flexibility | Speed |
|-------|------|-----------|-------------|-------|
| **Low-level** | ML Infra team | Terraform, K8s YAML | Maximum | Slow |
| **Mid-level** | ML Engineers | Python SDK, CLI | High | Medium |
| **High-level** | Data Scientists | Config files, notebooks | Medium | Fast |
| **Self-serve** | Product engineers | UI, drag-and-drop | Low | Fastest |

### The Self-Serve ML Dream

The ultimate goal: a product engineer with no ML background can:
1. Select a problem type (classification, regression, ranking).
2. Point to a data source.
3. Click "Train."
4. Get a deployed model with monitoring.

Reality: self-serve works for 80% of use cases. The remaining 20% (novel architectures, custom loss functions, large-scale training) still need ML engineers with low-level access.

---

## GenAI Platform Components

Modern ML platforms must also support GenAI/LLM workflows:

| Component | Purpose | Tools |
|-----------|---------|-------|
| **Prompt Management** | Version, test, deploy prompts | LangSmith, PromptLayer, internal |
| **Evaluation** | Automated quality assessment | LLM-as-judge, human eval, benchmarks |
| **Fine-Tuning** | Domain-specific model adaptation | OpenAI API, Axolotl, PEFT/LoRA |
| **RAG Pipeline** | Document retrieval + generation | LlamaIndex, LangChain, custom |
| **Guardrails** | Output filtering, safety | Guardrails AI, NeMo Guardrails |
| **Cost Management** | Token tracking, budget alerts | Custom dashboards, provider APIs |

### GenAI Platform Architecture

```mermaid
graph TB
    subgraph "Prompt Layer"
        PT[Prompt Templates]
        PV[Version Control]
        PE[Prompt Evaluation]
    end

    subgraph "Model Layer"
        LLM[LLM Gateway]
        FT[Fine-Tuning Pipeline]
        CACHE[Response Cache]
    end

    subgraph "Context Layer"
        RAG[RAG Pipeline]
        VDB[Vector Store]
        KG[Knowledge Graph]
    end

    subgraph "Safety Layer"
        GUARD[Guardrails]
        PII[PII Detection]
        TOXIC[Toxicity Filter]
    end

    PT --> LLM
    PV --> PT
    PE --> PT
    LLM --> CACHE
    RAG --> VDB
    RAG --> LLM
    LLM --> GUARD
    GUARD --> PII
    GUARD --> TOXIC
```

---

## Build vs. Buy

| Factor | Build | Buy |
|--------|-------|-----|
| **Cost** | High upfront, lower long-term | Subscription, predictable |
| **Customization** | Full control | Limited to vendor features |
| **Time to value** | 6-18 months | Days to weeks |
| **Maintenance** | Your team owns it | Vendor maintains |
| **Talent** | Needs ML infra engineers | Needs integration engineers |
| **Lock-in** | None | Vendor dependency |

### Decision Framework

**Build when:**
- ML is a core differentiator (not commodity).
- You have unique requirements (latency, scale, compliance).
- You have a dedicated ML platform team (5+ engineers).

**Buy when:**
- ML is one of many capabilities, not the core product.
- You need to move fast and iterate.
- Your team is small and wants to focus on models, not infrastructure.

**Hybrid approach (most common):**
- Use managed services for standard components (feature store, experiment tracking).
- Build custom for differentiating components (serving, monitoring).
- Use open-source as the foundation and customize.

---

## Platform Maturity Model

| Level | Characteristics | Examples |
|-------|----------------|---------|
| **L0: Ad-hoc** | Notebooks, manual scripts, no platform | Early-stage startups |
| **L1: Standardized** | Shared tools, basic pipeline templates | Growth-stage companies |
| **L2: Self-serve** | Engineers can train/deploy without ML infra team | Mid-size tech companies |
| **L3: Automated** | Auto-scaling, auto-monitoring, auto-rollback | Large tech companies |
| **L4: Intelligent** | Platform uses ML to optimize itself (auto-tuning, cost optimization) | FAANG-level |

---

## Interview Angle

ML platform design comes up when discussing **scaling ML teams**, **reducing time-to-production**, or **infrastructure architecture**. Key talking points:

- **Why**: Without a platform, every team reinvents infrastructure. With a platform, teams focus on models and features.
- **Components**: Feature store + training + registry + serving + monitoring + experimentation.
- **Build vs. buy**: Hybrid approach is most practical — use managed for standard, build custom for differentiating.
- **GenAI addition**: Modern platforms must support prompt management, evaluation, RAG, and guardrails alongside traditional ML.

---

## Common Follow-Up Questions

1. **How do you decide what to build vs. buy?** — Core differentiators (serving latency, custom monitoring) build. Commodity features (experiment tracking, basic feature store) buy or use open-source.
2. **How do you get buy-in for building an ML platform?** — Calculate the cost of NOT having one: duplicated infrastructure across teams, slow time-to-production, production incidents from manual processes.
3. **What is the most important component?** — The feature store for traditional ML (prevents training-serving skew). For GenAI, the evaluation/guardrails layer (prevents safety incidents).
4. **How do you handle framework diversity?** — Abstract at the serving layer (standard model format like ONNX) and let teams use whatever framework they prefer for training.
