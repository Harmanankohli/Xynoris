---
title: GPU Infrastructure
tags:
  - ml-system-design
  - infrastructure
  - gpu
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# GPU Infrastructure

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Training Pipelines](training-pipelines.md)

???+ eli5 "🧸 Explain Like I'm 5"
    GPU infrastructure is the cluster of specialized chips — rented or owned — that trains large ML models. A single H100 GPU can do in a day what a CPU cluster would take months to do for a large model. The engineering challenge is keeping dozens or hundreds of GPUs busy and talking to each other efficiently: GPUs go idle if data doesn't arrive fast enough, and communication between GPUs across machines can easily become the bottleneck that limits training speed.

## GPU Cluster Management

Managing GPU clusters for ML training and inference requires specialized infrastructure beyond standard Kubernetes.

### Management Tools

| Tool | Type | Best For | Key Strength |
|------|------|----------|--------------|
| **SLURM** | HPC scheduler | Research, academic | Fair scheduling, job arrays |
| **Kubernetes + GPU Operator** | Container orchestration | Production, multi-tenant | Scalability, ecosystem |
| **Ray** | Distributed computing | Python-native ML | Easy distributed training |
| **NVIDIA Base Command** | Managed platform | DGX clusters | NVIDIA-optimized |
| **Run:ai** | GPU orchestration | Enterprise | Fractional GPU, scheduling |

### SLURM

The standard for HPC GPU clusters. Define jobs with resource requirements (nodes, GPUs, memory, time) and SLURM handles scheduling with fair-share allocation.

**Pros**: Mature, fair-share scheduling, job arrays, preemption support.
**Cons**: Not container-native, steep learning curve, less ecosystem than K8s.

### Kubernetes + GPU Operator

Production-grade GPU management on Kubernetes:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: model-training
spec:
  template:
    spec:
      containers:
      - name: trainer
        image: my-training:latest
        resources:
          limits:
            nvidia.com/gpu: 8
            memory: "256Gi"
            cpu: "32"
        env:
        - name: NVIDIA_VISIBLE_DEVICES
          value: "all"
```

**Pros**: Container-native, auto-scaling, rich ecosystem.
**Cons**: Complex setup, GPU scheduling can be tricky.

### Ray

Python-native distributed computing. Ray provides a simple API for distributing GPU workloads across a cluster:

```python
import ray

@ray.remote(num_gpus=4)
class GPUWorker:
    def train(self, config):
        return train_model(build_model(config))

workers = [GPUWorker.remote() for _ in range(4)]
results = ray.get([w.train.remote(config) for w in workers])
```

**Pros**: Python-native, easy to scale, integrates with PyTorch/TF.
**Cons**: Less mature than SLURM for HPC, overhead for small jobs.

---

## Multi-Tenancy

Sharing GPU clusters across teams requires careful resource management.

### Scheduling Strategies

| Strategy | Description | Fairness | Efficiency |
|----------|-------------|----------|------------|
| **Static partitioning** | Each team gets dedicated GPUs | High | Low — idle GPUs wasted |
| **Fair-share** | Teams share pool, fair allocation over time | High | Medium |
| **Priority queues** | High-priority jobs preempt low-priority | Low | High |
| **Bin packing** | Pack jobs tightly onto GPUs | Medium | High |

### Fair-Share Scheduling

Fair-share ensures no team monopolizes the cluster over time. Example: Team A allocated 40% but used 30% gets a priority boost; Team B allocated 40% but used 60% gets a penalty. This balances resource access across teams.

### Preemption

| Scenario | Preemption Strategy |
|----------|-------------------|
| **Training job** | Checkpoint and pause, resume later |
| **Inference pod** | Graceful drain, redirect traffic |
| **Jupyter notebook** | Save state, notify user |

---

## Cost Management

GPU costs are the largest ML infrastructure expense. Optimize aggressively.

### Pricing Models

| Model | Cost (A100 80GB) | Best For |
|-------|------------------|----------|
| **On-demand** | ~$3-4/hr | Unpredictable workloads |
| **Reserved (1yr)** | ~$2-3/hr | Stable, predictable workloads |
| **Spot/Preemptible** | ~$1-1.5/hr | Fault-tolerant training |
| **Spot + checkpoint** | ~$1-1.5/hr + checkpoint overhead | Long-running training |

### Cost Optimization Strategies

| Strategy | Savings | Risk |
|----------|---------|------|
| **Spot instances** | 60-70% | Preemption — use checkpointing |
| **Right-sizing** | 20-30% | None — match GPU to workload |
| **Auto-scaling** | 30-50% | Cold start latency |
| **GPU sharing** | 40-60% | Isolation concerns |
| **Reserved capacity** | 30-40% | Commitment risk |

### Spot Instance Training

Use frequent checkpointing (every epoch) and graceful shutdown handlers to make spot instances viable for long-running training jobs. This can reduce costs by 60-70%.

---

## GPU Monitoring

### Key Metrics

| Metric | What It Tells You | Healthy Range |
|--------|-------------------|---------------|
| **GPU Utilization** | Compute being used | 70-95% during training |
| **Memory Utilization** | VRAM being used | 80-95% during training |
| **SM Occupancy** | Warps per SM | > 50% |
| **Temperature** | Thermal state | < 80°C |
| **Power Draw** | Energy consumption | < TDP |
| **PCIe Throughput** | CPU-GPU data transfer | Should not be bottleneck |

### Common Issues

| Symmetric | Likely Cause | Solution |
|-----------|-------------|----------|
| **Low GPU util, high CPU util** | Data loading bottleneck | More workers, prefetching |
| **Low GPU util, low CPU util** | Small batch size | Increase batch size |
| **High memory util, low GPU util** | Large model, small batch | Gradient checkpointing |
| **Spiking utilization** | Variable input sizes | Padding, bucketing |

### Monitoring Tools

| Tool | Type | Key Feature |
|------|------|-------------|
| **nvidia-smi** | CLI | Quick status check |
| **DCGM** | Library | Enterprise-grade telemetry |
| **Grafana + Prometheus** | Dashboard | Custom dashboards |
| **Weights & Biases** | Managed | ML-specific GPU tracking |

---

## Hardware Selection

### Current GPU Lineup

| GPU | VRAM | FP16 TFLOPS | Best For | Price Range |
|-----|------|-------------|----------|-------------|
| **A100 80GB** | 80 GB HBM2e | 312 | Training, inference | $10K-$15K |
| **H100 80GB** | 80 GB HBM3 | 990 | Large model training | $25K-$35K |
| **H200 141GB** | 141 GB HBM3e | 990 | LLM training, inference | $30K-$40K |
| **B200 192GB** | 192 GB HBM3e | 2,250 | Next-gen LLM training | $40K+ |
| **L40S** | 48 GB GDDR6 | 362 | Inference | $7K-$10K |
| **T4** | 16 GB GDDR6 | 65 | Inference, fine-tuning | $2K-$3K |

### Selection Guide

| Workload | Recommended GPU | Why |
|----------|----------------|-----|
| **LLM training (> 10B params)** | H100/H200/B200 | Memory + compute |
| **LLM inference** | H100 or L40S | Memory for large models |
| **Vision model training** | A100 | Sufficient for most CV models |
| **Fine-tuning** | A100 or L40S | Memory + cost balance |
| **Inference (high QPS)** | T4 or L40S | Cost-effective |
| **Research/experimentation** | A100 | Versatile |

---

## Cloud vs. On-Premise

### TCO Comparison

| Factor | Cloud | On-Prem |
|--------|-------|---------|
| **Upfront cost** | $0 | $1M-$10M+ (hardware + facility) |
| **Monthly cost** | $50K-$500K | $10K-$50K (power + cooling + staff) |
| **Scaling** | Instant | Months to procure |
| **Availability** | Limited (GPU shortage) | Guaranteed |
| **Data sovereignty** | Regional limitations | Full control |
| **Break-even** | N/A | 18-36 months vs. cloud |

### When to Choose Cloud

- Unpredictable GPU demand (variable workloads).
- Need for instant scaling (experiment spikes).
- Small team, cannot manage infrastructure.
- Access to latest hardware without procurement delays.

### When to Choose On-Prem

- Stable, predictable GPU demand (always-on training).
- Data sovereignty requirements (healthcare, finance).
- Break-even point reached (18+ months of heavy usage).
- Need for guaranteed availability (cloud GPU shortage is real).

### Hybrid Approach

```mermaid
graph TB
    subgraph "On-Prem (Baseline)"
        TRAIN_BASE[Base Training Load]
        INF_BASE[Base Inference]
    end

    subgraph "Cloud (Burst)"
        TRAIN_SPIKE[Training Spikes]
        INF_SPIKE[Inference Spikes]
    end

    SCHEDULER[Workload Scheduler] --> TRAIN_BASE
    SCHEDULER --> INF_BASE
    SCHEDULER -->|burst| TRAIN_SPIKE
    SCHEDULER -->|burst| INF_SPIKE

linkStyle default stroke:#888,stroke-width:1.5px;
```

Run baseline workloads on-prem for cost efficiency. Burst to cloud for spikes.

---

## Inference GPU Management

### Right-Sizing

Match GPU type to inference workload:

| Model Size | Latency Target | Recommended GPU |
|------------|---------------|-----------------|
| < 1B params | < 50ms | T4 |
| 1B-7B params | < 100ms | L40S or A100 |
| 7B-70B params | < 200ms | H100 |
| > 70B params | < 500ms | H100 × 2+ |

### Auto-Scaling

```yaml
# Kubernetes HPA for GPU inference
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: model-server
  minReplicas: 2
  maxReplicas: 50
  metrics:
  - type: Pods
    pods:
      metric:
        name: gpu_utilization
      target:
        type: AverageValue
        averageValue: "70"
```

### Multi-Cloud GPU Strategy

Most organizations use multiple providers: AWS (largest ecosystem), GCP (TPU option), Azure (OpenAI partnership), and specialized providers like Lambda Labs and CoreWeave for ML-focused GPU clusters.

---

## Interview Angle

GPU infrastructure comes up when discussing **training at scale**, **cost optimization**, or **infrastructure design**. Key talking points:

- **Cluster management**: SLURM for HPC, Kubernetes for production, Ray for Python-native.
- **Cost**: Spot instances (60-70% savings) + checkpointing for training, auto-scaling for inference.
- **Multi-tenancy**: Fair-share scheduling prevents team monopolization.
- **Hardware**: H100/H200 for training, T4/L40S for inference, A100 as versatile workhorse.
- **Cloud vs. on-prem**: Hybrid approach — baseline on-prem, burst to cloud.

---

## Common Follow-Up Questions

1. **How do you handle GPU memory limitations?**

   Gradient checkpointing, mixed precision (FP16/BF16), model parallelism, ZeRO optimizer (DeepSpeed).
2. **How do you debug slow GPU training?**

   Check GPU utilization (should be > 80%), profile with PyTorch Profiler or Nsight, identify data loading bottlenecks.
3. **How do you share GPUs across teams?**

   Time-sharing with fair-share scheduling, GPU partitioning (MIG on A100/H100), or fractional GPU with NVIDIA MPS.
4. **When should you use TPUs vs. GPUs?**

   TPUs for TensorFlow/JAX workloads on GCP, especially large-scale training. GPUs for PyTorch, broader ecosystem, multi-cloud.

See also: [Training Infrastructure](../../genai/pretraining/training-infrastructure.md)

See also: [AI Inference Hardware Landscape](../../genai/inference-optimization/inference-hardware-landscape.md) — GPU vs TPU vs LPU comparison for inference workloads, and the decision framework for hardware selection.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the most effective GPU cost optimization strategy for long-running training jobs?", "options": ["Using only on-demand instances", "Spot instances with frequent checkpointing — achieves 60-70% savings while handling preemption gracefully", "Reducing model size to use fewer GPUs", "Training on CPUs instead"], "correct": 1, "explanation": "Spot/preemptible instances cost 60-70% less than on-demand. With frequent checkpointing (every epoch) and graceful shutdown handlers, preemption becomes a minor inconvenience rather than a disaster. This is the single biggest cost optimization for training workloads."}, {"question": "What does low GPU utilization with high CPU utilization typically indicate?", "options": ["The model is too large for the GPU", "A data loading bottleneck — the GPU is waiting for the CPU to prepare batches", "The GPU is defective", "The batch size is too large"], "correct": 1, "explanation": "When GPU utilization is low but CPU utilization is high, the GPU is starved for data. The CPU can&#39;t prepare batches fast enough. Solutions include increasing the number of data loading workers, using prefetching, or switching to faster storage (NVMe SSDs)."}, {"question": "What is the break-even point for choosing on-premise GPU infrastructure over cloud?", "options": ["6 months", "12 months", "18-36 months of heavy usage", "Never — cloud is always cheaper"], "correct": 2, "explanation": "On-premise break-even is typically 18-36 months of heavy usage. Before that, cloud is more cost-effective due to zero upfront cost and instant scaling. After break-even, on-premise has lower monthly costs (just power, cooling, and staff vs. ongoing cloud fees)."}, {"question": "What GPU is recommended for LLM training with more than 10 billion parameters?", "options": ["NVIDIA T4", "NVIDIA A100", "NVIDIA H100/H200/B200", "NVIDIA L40S"], "correct": 2, "explanation": "LLM training with 10B+ parameters requires GPUs with large VRAM (80GB+) and high compute (FP16 TFLOPS). H100 (80GB, 990 TFLOPS), H200 (141GB), and B200 (192GB, 2250 TFLOPS) are designed for this workload. T4 and L40S are suited for inference, not large-scale training."}, {"question": "What is fair-share scheduling in GPU cluster management?", "options": ["Each team gets the same number of GPUs permanently", "Teams share a pool with allocation proportional to their needs, with priority adjustments over time to prevent monopolization", "All jobs are processed in FIFO order", "GPUs are allocated randomly to teams"], "correct": 1, "explanation": "Fair-share scheduling ensures no team monopolizes the cluster. A team allocated 40% but using only 30% gets a priority boost, while a team allocated 40% but using 60% gets a penalty. This balances resource access across teams over time."}]'></div>

<div class="flashcard-deck" data-deck-id="gpu-infrastructure" data-cards='[{"front": "What is the most effective GPU cost optimization strategy for long-running training jobs?", "back": "Spot instances with frequent checkpointing - achieves 60-70% savings. With checkpointing every epoch and graceful shutdown handlers, preemption becomes a minor inconvenience rather than a disaster."}, {"front": "What does low GPU utilization with high CPU utilization typically indicate?", "back": "A data loading bottleneck - the GPU is starved for data because the CPU can’t prepare batches fast enough. Solutions: increase data loading workers, use prefetching, or switch to faster NVMe SSDs."}, {"front": "What is the break-even point for choosing on-premise over cloud GPU infrastructure?", "back": "18-36 months of heavy usage. Before that, cloud is more cost-effective due to zero upfront and instant scaling. After break-even, on-prem has lower monthly costs (just power, cooling, and staff)."}, {"front": "What GPU is recommended for LLM training with 10B+ parameters?", "back": "NVIDIA H100/H200/B200 with large VRAM (80-192GB) and high FP16 TFLOPS (990-2250). These provide the memory capacity and compute throughput needed for large model training."}, {"front": "What are the main GPU cluster management tools and when do you use each?", "back": "SLURM for HPC/research (fair scheduling), Kubernetes + GPU Operator for production/container-native workloads, and Ray for Python-native distributed ML with easy scaling."}, {"front": "What is the hybrid approach to cloud vs on-premise GPU deployment?", "back": "Run baseline workloads on-premise for cost efficiency. Burst to cloud for training spikes, experiment peaks, or inference traffic surges. The workload scheduler distributes jobs dynamically between both."}]'></div>

