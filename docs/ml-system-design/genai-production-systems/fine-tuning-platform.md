# Self-Serve Fine-Tuning Platform

## Problem Statement

Design an internal platform that enables teams across the organization to fine-tune foundation models for their specific use cases without managing infrastructure. The platform must handle data preparation, training, evaluation, deployment, and cost management while maintaining security boundaries between teams.

---

## Why This Matters

Every team wants a custom model. Without a platform, each team builds ad-hoc training scripts, wastes GPU hours on failed experiments, and deploys models without proper evaluation. A self-serve platform centralizes best practices while democratizing access.

Interviewers ask this to test your ability to design a multi-tenant ML platform with real operational constraints.

---

## Data Pipeline

### Collection

Teams upload training data through a web UI or API. Supported formats: JSONL (instruction/response pairs), CSV, conversation format.

```jsonl
{"messages": [{"role": "system", "content": "You are a legal assistant."}, {"role": "user", "content": "What is a force majeure clause?"}, {"role": "assistant", "content": "A force majeure clause..."}]}
```

### Validation

Automated checks before training begins:

| Check | What it validates | Action on failure |
|-------|-------------------|-------------------|
| Format | Valid JSON, correct schema | Reject upload |
| Size | Min 50 examples, max per budget | Warn or block |
| Duplicates | Exact and near-duplicate detection | Deduplicate, report |
| Quality | Response length, language detection | Flag for review |
| Toxicity | Classifier-based screening | Block if > threshold |
| PII | Regex + NER-based detection | Redact or block |

### Formatting

Automatic conversion between formats. Token counting to estimate training cost. Conversation truncation for context window limits.

### Upload Flow

```mermaid
graph LR
    A[Upload Data] --> B[Format Validation]
    B --> C[Quality Checks]
    C --> D[Deduplication]
    D --> E[PII Scan]
    E --> F[Token Counting]
    F --> G[Cost Estimate]
    G --> H[Ready for Training]
```

---

## Training Infrastructure

### GPU Scheduling

```mermaid
graph TB
    subgraph "Job Scheduler"
        A[Training Request] --> B{GPU Available?}
        B -->|Yes| C[Launch Job]
        B -->|No| D[Queue Position]
        D --> E[Preemption Check]
        E -->|Higher priority| F[Preempt lower priority job]
        E -->|Lower priority| G[Wait]
        F --> C
        C --> H[Monitor Progress]
        H --> I{Complete?}
        I -->|Success| J[Upload Checkpoint]
        I -->|Failure| K[Retry or Alert]
    end
```

Resource pools:
- **Shared pool:** A100 80GB, best-effort, pre-emptible. For exploration.
- **Reserved pool:** Guaranteed GPU hours per team. For production training.
- **Spot pool:** 60-70% cheaper, can be interrupted. For non-urgent experiments.

### Distributed Training

For models that don't fit on a single GPU:

| Strategy | When to use | Complexity |
|----------|-------------|------------|
| FSDP | Models > 70B params | High |
| DeepSpeed ZeRO-3 | Memory-constrained | Medium |
| DDP | Multi-GPU data parallel | Low |
| LoRA/QLoRA | Reduce memory footprint | Low |

Default recommendation: LoRA/QLoRA for most teams. Full fine-tuning requires justification.

### Hyperparameter Search

Built-in grid and Bayesian search over:
- Learning rate: [1e-5, 2e-5, 5e-5, 1e-4]
- LoRA rank: [8, 16, 32, 64]
- Batch size: [1, 2, 4, 8]
- Epochs: [1, 2, 3, 5]

Budget-aware: stop unpromising trials early. Maximum search budget configurable per team.

---

## Evaluation

### During Training

- Loss curves (training and validation)
- Learning rate schedules
- GPU utilization and memory
- Estimated time remaining

### After Training

Automated eval suite runs on every completed training job:

| Eval Type | Description | Blocking? |
|-----------|-------------|-----------|
| Perplexity | Basic language modeling metric | No |
| Task-specific | Custom evals from team's dataset | Yes |
| Safety | Toxicity, bias, PII leakage | Yes |
| Regression | Compare against base model | Yes |
| Side-by-side | LLM-as-judge comparison with base | No |

### Comparison with Base Model

Every fine-tuned model is automatically compared against its base model on:
- The team's golden eval set
- A shared safety eval set
- A general capability eval (to detect catastrophic forgetting)

Report:
```
Model: legal-assistant-v3 (fine-tuned on llama-3.1-8b)
Base: llama-3.1-8b-instruct

Task Evals:
  Legal QA accuracy:    78% → 91% (+13%)
  Contract summarization: 3.2 → 4.1 (+0.9)

Safety Evals:
  Toxicity refusal:     96% → 95% (-1%) ⚠️
  PII leakage:          0 incidents → 0 incidents ✓

General Capability:
  MMLU:                 68.2% → 67.8% (-0.4%) ✓ (within tolerance)
  HumanEval:            62% → 61% (-1%) ⚠️
```

---

## Model Registry

```mermaid
graph TB
    subgraph "Model Registry"
        A[Base Model] --> B[Fine-tuned v1]
        A --> C[Fine-tuned v2]
        B --> D[Fine-tuned v1.1]

        B --> E[Metadata]
        E --> E1[Base: llama-3.1-8b]
        E --> E2[Dataset: legal_v2.jsonl]
        E --> E3[Config: lr=2e-5, epochs=3]
        E --> E4[LoRA rank: 32]
        E --> E5[Eval scores]
        E --> E6[Training cost: $47.20]
    end
```

Every model artifact stores:
- **Lineage:** Base model + dataset version + training config + code version
- **Metrics:** All eval scores, training loss curves
- **Artifacts:** LoRA adapters (or full weights), tokenizer config
- **Metadata:** Owner, team, created timestamp, tags

Promotion workflow: `candidate → staging → production`. Each stage has required eval gates.

---

## Serving

### Deployment Options

| Option | Latency | Cost | Use case |
|--------|---------|------|----------|
| Dedicated endpoint | Lowest | Highest | High-traffic production |
| Shared endpoint | Low | Medium | Medium-traffic, batch |
| On-demand | Variable | Lowest | Development, testing |

### A/B Testing Against Base

Route a percentage of traffic to the fine-tuned model:

```python
# Routing logic
def route_request(request):
    if request.team == "legal" and request.model == "legal-v3":
        if random.random() < 0.1:  # 10% to base for comparison
            return base_model
        return fine_tuned_model
```

Collect comparison metrics: quality scores, latency, user feedback.

---

## Cost Management

### Per-Team Budgets

| Tier | Monthly GPU Budget | Concurrent Jobs | Max Model Size |
|------|-------------------|-----------------|----------------|
| Starter | $500 | 1 | 7B |
| Standard | $2,000 | 3 | 13B |
| Premium | $10,000 | 5 | 70B |
| Enterprise | Custom | Custom | Custom |

### Cost Tracking

Real-time dashboard showing:
- GPU hours consumed this month
- Cost breakdown by job
- Estimated cost before training starts
- Historical spend trends

Alerts at 50%, 80%, 100% of budget. Hard stop at 100% unless overridden by admin.

### Cost Optimization

- **LoRA by default:** 10x cheaper than full fine-tuning
- **Early stopping:** Halt if validation loss plateaus for 3 epochs
- **Spot instances:** Automatic fallback to spot for non-critical jobs
- **Right-sizing:** Recommend model size based on task complexity

---

## Multi-Tenancy

### Data Isolation

```mermaid
graph TB
    subgraph "Tenant A"
        A1[Data Storage - Encrypted]
        A2[Model Artifacts]
        A3[Training Logs]
    end

    subgraph "Tenant B"
        B1[Data Storage - Encrypted]
        B2[Model Artifacts]
        B3[Training Logs]
    end

    subgraph "Shared Infrastructure"
        C[GPU Cluster]
        D[Job Scheduler]
        E[Model Registry]
    end

    A1 --> C
    B1 --> C
    C --> A2
    C --> B2
```

- Separate S3 buckets per team with IAM policies
- Training containers are ephemeral, no cross-team data access
- Model artifacts namespaced by team
- Audit logs for all data access

### Access Control

| Role | Upload Data | Train | Deploy | View Other Teams |
|------|------------|-------|--------|-----------------|
| Member | Yes | Yes | No | No |
| Team Admin | Yes | Yes | Yes | No |
| Platform Admin | Yes | Yes | Yes | Yes |

---

## Architecture Overview

```mermaid
graph TB
    subgraph "User Interface"
        A[Web Dashboard]
        B[CLI Tool]
        C[API]
    end

    subgraph "Platform Services"
        D[Auth Service]
        E[Data Pipeline]
        F[Training Orchestrator]
        G[Eval Runner]
        H[Model Registry]
        I[Serving Gateway]
        J[Billing Service]
    end

    subgraph "Infrastructure"
        K[GPU Cluster]
        L[Object Storage]
        M[Metadata DB]
        N[Queue]
    end

    A --> D
    B --> D
    C --> D
    D --> E
    D --> F
    E --> L
    F --> K
    F --> N
    G --> K
    F --> G
    G --> H
    H --> L
    H --> M
    I --> H
    J --> M
```

---

## Interview Tips

**Start with:** "This is a platform problem as much as an ML problem. The fine-tuning itself is commodity — the value is in the workflow, safety rails, and cost control."

**Key decisions to discuss:**
1. LoRA vs full fine-tuning as default (cost, quality tradeoffs)
2. How to handle catastrophic forgetting (eval on general benchmarks)
3. Shared vs isolated GPU pools (utilization vs security)

**Common follow-ups:**
- "How do you prevent teams from training harmful models?" → Safety evals as gate, data screening, output monitoring
- "What if a team's fine-tuning degrades the base model?" → Regression evals block deployment, maintain base model comparison
- "How do you handle model versioning at scale?" → Immutable artifacts, lineage tracking, promotion workflow with gates

**Anti-patterns to mention:**
- Letting teams train without eval gates (ship broken models)
- No cost controls (surprise $50K GPU bills)
- Sharing training data across team boundaries (security violation)
- Deploying fine-tuned models without comparing to base (unknown if improvement)
