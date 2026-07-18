---
title: Distributed Training
tags:
  - training-practices
  - "difficulty: advanced"
  - "company: google"
  - "company: meta"
  - "company: nvidia"
last_reviewed: 2026-07
---

# Distributed Training

!!! info "Content organization"
    Advanced training infrastructure concepts — including 3D parallelism (data, tensor, pipeline), cluster topology, activation checkpointing, mixed precision training, and production failure recovery — are covered in [Training Infrastructure](../../genai/pretraining/training-infrastructure.md). This page focuses on the fundamentals of distributed training strategies.

## TL;DR

Training a large neural network on a single GPU is impossible — distributed training splits the workload across multiple devices. The two main strategies are **data parallelism** (replicate the model, split the data) and **model parallelism** (split the model across devices). Modern large-scale training combines both, along with pipeline parallelism and optimizer sharding, to train models far beyond the capacity of any single device.

## Intuition

Imagine painting a fence. With data parallelism, you hire 4 painters and give each of them 1/4 of the fence to paint with the same brush technique. They each work independently, then compare notes to refine the technique. With model parallelism, the fence is too wide for one painter to reach, so each painter handles a different section of the width — they must coordinate because each painter's section connects to the next.

In deep learning, data parallelism is the simpler and more common approach: every GPU has a full copy of the model but processes different batches of data. Model parallelism is necessary when the model is so large it cannot fit on a single GPU.

!!! tip "Analogy"
    Data parallelism = multiple chefs each making the same dish with different ingredients, then averaging their recipes. Model parallelism = one dish so complex that different chefs handle different courses.

## How It Works

### Data Parallelism (DP / DDP)

**Standard DataParallel (DP):**
- Single process, multiple GPUs
- Master GPU holds the model, scatters data to all GPUs
- Gathers results back to master for the update
- Limited by master GPU memory and GIL; does not scale well

**DistributedDataParallel (DDP):**
- One process per GPU, typically one GPU per node
- Each process has a full model copy
- Each processes a different mini-batch
- Gradients are synchronized via all-reduce after each backward pass
- Much more efficient than DP; scales to multiple nodes

### Model Parallelism (Tensor Parallelism)

Split individual layers (typically large matrix multiplications) across GPUs. For a linear layer $Y = XW$, the weight matrix $W$ is partitioned column-wise or row-wise across devices, and partial results are combined via all-reduce or all-gather.

### Pipeline Parallelism

Split the model into sequential stages, each placed on a different GPU. A mini-batch is divided into micro-batches that flow through the pipeline. This reduces the idle time (bubble) compared to naive sequential execution.

### Optimizer Sharding (FSDP / ZeRO)

ZeRO (Zero Redundancy Optimizer) shards optimizer states, gradients, and optionally parameters across data-parallel workers. Each GPU only stores 1/N of the optimizer states, dramatically reducing memory per GPU.

## Visual Explanation

```mermaid
graph TD
    subgraph "Data Parallelism"
        D[Training Data] -->|Split| G1["GPU 0: Model Copy + Batch 0"]
        D -->|Split| G2["GPU 1: Model Copy + Batch 1"]
        D -->|Split| G3["GPU 2: Model Copy + Batch 2"]
        G1 -->|All-Reduce Gradients| G2
        G2 -->|All-Reduce Gradients| G3
        G1 --> UP[Update Weights]
        G2 --> UP
        G3 --> UP
    end
    subgraph "Pipeline Parallelism (4 stages)"
        IN[Input] --> S1["GPU 0: Layers 0-3"]
        S1 --> S2["GPU 1: Layers 4-7"]
        S2 --> S3["GPU 2: Layers 8-11"]
        S3 --> S4["GPU 3: Layers 12-15"]
        S4 --> OUT[Output]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **Data Parallelism — Gradient All-Reduce:**

$$\nabla_\theta L = \frac{1}{N} \sum_{i=1}^{N} \nabla_\theta L_i$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **N** is the number of GPUs. Each GPU **i** trains on its own mini-batch and computes a local gradient **∇_θL_i**. All-reduce synchronizes these gradients: every GPU sends its gradient to all others, and all get back the average **∇_θL = (1/N) ∑ ∇_θL_i**. Every GPU then takes the exact same gradient step, so all replicas stay in sync. The benefit: you effectively use a batch that's **N × B_local** large, with no extra communication beyond the gradient sync.

   - $N$: number of GPUs (workers)
   - $L_i$: loss computed on the $i$-th GPU's mini-batch
   - All-reduce computes the average gradient across all GPUs

2. **Effective Batch Size:**

$$B_{\text{eff}} = B_{\text{local}} \times N \times G_{\text{accum}}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **B_local** is how many examples one GPU can hold in memory. **N** is the number of GPUs. **G_accum** is gradient accumulation steps — how many mini-batches you run before updating. Multiplying gives the total effective batch size: the number of examples that collectively contribute to one gradient update. Larger **B_eff** means more stable gradient estimates but requires linear scaling of the learning rate to maintain training dynamics.

   - $B_{\text{local}}$: per-GPU batch size
   - $N$: number of GPUs
   - $G_{\text{accum}}$: gradient accumulation steps

3. **Communication Volume (All-Reduce):**

$$V_{\text{all-reduce}} = 2 \cdot \frac{N-1}{N} \cdot |\theta| \cdot \text{sizeof(dtype)}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **|θ|** is the number of model parameters. **sizeof(dtype)** is bytes per parameter (4 for FP32, 2 for FP16). A ring all-reduce sends each parameter around a ring of **N** GPUs, with each of the **N−1** hops receiving and forwarding. The factor **(N−1)/N** captures the efficiency of the ring (not 1.0 because there are N−1 hops, not N). The factor of **2** accounts for two phases: reduce-scatter (aggregate) and all-gather (distribute). For large models this can be GB of data per step, making network bandwidth a key bottleneck.

   - $|\theta|$: number of model parameters
   - Factor of 2: reduce-scatter + all-gather phases
   - $\frac{N-1}{N}$: ring all-reduce communication efficiency

4. **ZeRO Memory Savings (Stage 3):**

$$\text{Memory per GPU} = \frac{|\theta| \cdot (2 + 2 + K)}{N}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **|θ|** is the parameter count. Each parameter needs: 2 bytes for FP16 weights, 2 bytes for FP16 gradients, and **K** bytes for optimizer states (**K = 8** for Adam: 4 bytes for FP32 momentum + 4 bytes for FP32 variance). Without ZeRO, every GPU stores all of this. ZeRO Stage 3 shards everything across **N** GPUs, so each GPU only holds **1/N** of the total. For 64 GPUs, each GPU uses **1/64** of the memory — making it possible to train models that don't fit on a single GPU.

   - $2$: bytes for FP16 parameters
   - $2$: bytes for FP16 gradients
   - $K$: bytes for optimizer states (e.g., 8 for Adam: FP32 momentum + variance)
   - $N$: number of GPUs
   - Without ZeRO: each GPU stores the full $|\theta| \cdot (2 + 2 + K)$ bytes

5. **Pipeline Bubble Fraction:**

$$\text{Bubble} \approx \frac{p - 1}{m + p - 1}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **p** is the number of pipeline stages (GPUs in the pipeline). **m** is the number of micro-batches per batch. In pipeline parallelism, the first stage must finish before stage 2 can start — there's a startup delay of **(p−1)** idle steps at the beginning and end. The "bubble" is that wasted time as a fraction of total time. With **m** micro-batches, useful work fills **(m + p − 1)** slots and waste fills **(p − 1)**. Making **m ≫ p** drives the bubble fraction toward zero — the pipeline stays full.

   - $p$: number of pipeline stages
   - $m$: number of micro-batches
   - Minimize bubble by making $m \gg p$

## Code Implementation

### PyTorch DDP (DistributedDataParallel)

```python
import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

def train_ddp(rank, world_size):
    setup(rank, world_size)

    model = nn.Sequential(
        nn.Linear(784, 512), nn.ReLU(),
        nn.Linear(512, 10),
    ).to(rank)
    model = DDP(model, device_ids=[rank])

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # DistributedSampler ensures each GPU sees different data
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler)

    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)  # Shuffle differently each epoch
        for x, y in loader:
            x, y = x.to(rank), y.to(rank)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()  # Gradients are all-reduced automatically
            optimizer.step()

    cleanup()

# Launch: torchrun --nproc_per_node=4 train_script.py
```

### PyTorch FSDP (Fully Sharded Data Parallel)

```python
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision

model = LargeModel().to(rank)

# Sharding policy: wrap each transformer block
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
auto_wrap_policy = transformer_auto_wrap_policy(
    transformer_layer_cls={TransformerBlock},
)

mp_policy = MixedPrecision(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.bfloat16,
    buffer_dtype=torch.bfloat16,
)

model = FSDP(
    model,
    auto_wrap_policy=auto_wrap_policy,
    mixed_precision=mp_policy,
    device_id=rank,
)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
```

### From Scratch (NumPy — Gradient All-Reduce Simulation)

```python
import numpy as np

def simulate_all_reduce(gradients, world_size):
    """
    Simulate ring all-reduce across workers.
    Each worker has a gradient array; result is the average.
    """
    # In a real system, this happens in two phases:
    # 1. Reduce-scatter: each worker gets a chunk of the sum
    # 2. All-gather: each worker broadcasts its chunk

    # Simplified: just average all gradients
    avg_gradient = np.mean(gradients, axis=0)
    return [avg_gradient.copy() for _ in range(world_size)]


class SimulatedDDP:
    """Simulate distributed data parallel training."""
    def __init__(self, model_fn, world_size):
        self.world_size = world_size
        self.models = [model_fn() for _ in range(world_size)]

    def train_step(self, data_batches, targets_batches, lr=1e-3):
        # Each worker computes gradients on its own data
        all_grads = []
        for i, (model, X, y) in enumerate(
            zip(self.models, data_batches, targets_batches)
        ):
            grad = model.compute_gradient(X, y)
            all_grads.append(grad)

        # All-reduce: average gradients across workers
        avg_grads = simulate_all_reduce(all_grads, self.world_size)

        # Each worker updates with the averaged gradient
        for model, grad in zip(self.models, avg_grads):
            model.update_weights(grad, lr)


def compute_communication_volume(num_params, world_size, dtype_bytes=2):
    """Estimate bytes transferred in one all-reduce."""
    param_bytes = num_params * dtype_bytes
    # Ring all-reduce: 2 * (N-1)/N * param_bytes
    volume = 2 * (world_size - 1) / world_size * param_bytes
    return volume
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - The difference between DP (slow, single-process) and DDP (fast, multi-process)
    - Why all-reduce is the communication primitive of choice for data parallelism
    - When you need model parallelism vs. data parallelism (model too large for one GPU)
    - How ZeRO/FSDP reduces memory by sharding optimizer states
    - The pipeline parallelism bubble problem and how micro-batches reduce it
    - Practical scaling: linear scaling rule for learning rate when scaling batch size

**Common question phrasings:**

- "How would you train a model that does not fit on a single GPU?"
- "Explain the difference between data parallelism and model parallelism."
- "What is ZeRO and why does it help?"
- "How do you scale learning rate when increasing batch size?"

## Common Follow-Up Questions

- **Q: Why not just use bigger GPUs?**
  A: GPU memory is finite and expensive. Even the largest GPUs (80GB H100) cannot hold models with hundreds of billions of parameters plus their optimizer states. Distributed training is a necessity, not just an optimization.

- **Q: What is the linear scaling rule for learning rate?**
  A: When you multiply the batch size by $k$, multiply the learning rate by $k$ as well. This keeps the gradient signal per sample roughly constant. It works up to a point; very large batch sizes may need a warmup period.

- **Q: How does gradient accumulation relate to distributed training?**
  A: Gradient accumulation simulates a larger batch size by accumulating gradients over multiple forward-backward passes before calling optimizer.step(). It is useful when the desired batch size exceeds GPU memory, even on a single GPU.

- **Q: What communication primitives are used in distributed training?**
  A: All-reduce (for gradient averaging), all-gather (for collecting sharded parameters), reduce-scatter (for distributing reduced results), and point-to-point send/receive (for pipeline parallelism).

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Using `nn.DataParallel` instead of `DistributedDataParallel`. DP is bottlenecked by the master GPU and the Python GIL. DDP is strictly better for multi-GPU training.
    - **Mistake:** Forgetting `sampler.set_epoch(epoch)` with DDP. Without this, each epoch shuffles data the same way, and different GPUs may see the same ordering across epochs.
    - **Mistake:** Not adjusting learning rate when scaling batch size. The effective batch size grows with the number of GPUs; failing to scale the LR leads to underfitting.
    - **Mistake:** Assuming linear speedup with more GPUs. Communication overhead, pipeline bubbles, and load imbalance mean you rarely get N× speedup with N GPUs. A 3-4x speedup on 4 GPUs is typical.
    - **Mistake:** Mixing model parallelism and data parallelism without understanding the communication patterns. This can lead to deadlocks or excessive communication.

## Connections

- **Prerequisite:** [Backpropagation](../neural-network-basics/backpropagation.md), [SGD Variants](../optimization/sgd-variants.md)
- **Related:** [Mixed Precision Training](./mixed-precision.md), [Batch Normalization](../optimization/batch-normalization.md)
- **Next:** [Transfer Learning](./transfer-learning.md), [Debugging Deep Learning Models](../debugging-dl-models.md)

## References

- [PyTorch Distributed Overview](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html) — PyTorch Tutorials
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — Rajbhandari et al., 2020
- [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965) — Huang et al., 2019
- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) — Shoeybi et al., 2020
- [Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677) — Goyal et al., 2017

## Where to Go Next

- **→ [Training Infrastructure](../../genai/pretraining/training-infrastructure.md)**: Advanced distributed training concepts — 3D parallelism (data, tensor, pipeline), FSDP/DeepSpeed ZeRO internals, cluster topology, activation checkpointing, mixed precision training, and failure recovery at scale.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary reason DistributedDataParallel (DDP) outperforms DataParallel (DP) in PyTorch?", "options": ["DDP uses faster GPUs than DP", "DDP uses one process per GPU, avoiding the GIL bottleneck and master GPU memory limit that constrain DP", "DDP does not require gradient synchronization between GPUs", "DDP automatically scales the learning rate while DP does not"], "correct": 1, "explanation": "DP runs in a single process with the Python GIL, scatters data from a master GPU, and gathers results back — creating a communication bottleneck. DDP spawns one process per GPU and uses NCCL all-reduce for gradient synchronization, which scales much better across multiple GPUs and nodes."}, {"question": "In ZeRO Stage 3 (FSDP), what exactly is sharded across data-parallel workers to reduce per-GPU memory?", "options": ["Only the optimizer states (momentum and variance)", "Only the gradients", "Optimizer states, gradients, and model parameters are all sharded", "Only the activations during the forward pass"], "correct": 2, "explanation": "ZeRO has three stages: Stage 1 shards optimizer states, Stage 2 adds gradient sharding, and Stage 3 shards everything including model parameters. Stage 3 gives the maximum memory savings (each GPU stores only 1/N of all states) but requires all-gather operations before each forward/backward pass."}, {"question": "What is the pipeline parallelism bubble fraction, and how can it be minimized?", "options": ["Bubble = (p-1)/(m+p-1); minimize by making micro-batches m much larger than pipeline stages p", "Bubble = p/m; minimize by using fewer pipeline stages", "Bubble = 1/N where N is the number of GPUs; cannot be reduced", "Bubble = m/p; minimize by using more micro-batches than stages"], "correct": 0, "explanation": "The bubble fraction is approximately (p-1)/(m+p-1), where p is the number of pipeline stages and m is the number of micro-batches. When m >> p, the bubble approaches zero because the pipeline stays full. However, too many micro-batches increase communication overhead per step."}, {"question": "You scale from 1 GPU to 8 GPUs, keeping per-GPU batch size constant. Using the linear scaling rule, what should happen to the learning rate?", "options": ["Keep it the same since per-GPU batch size is unchanged", "Multiply it by 8 to match the 8x increase in effective batch size", "Divide it by 8 to reduce gradient noise", "Multiply it by sqrt(8) for a moderate adjustment"], "correct": 1, "explanation": "The linear scaling rule states that when you multiply the effective batch size by k, you should also multiply the learning rate by k. With 8 GPUs and the same per-GPU batch size, effective batch size is 8x larger, so LR should be multiplied by 8. This often requires a warmup period to stabilize early training."}, {"question": "Why does the communication volume formula for ring all-reduce include a factor of 2 * (N-1)/N?", "options": ["It accounts for bidirectional communication on each ring link", "Ring all-reduce has two phases (reduce-scatter and all-gather), each transferring (N-1)/N of the data across the ring", "It doubles the volume to account for error correction", "The factor of 2 comes from sending both gradients and activations"], "correct": 1, "explanation": "Ring all-reduce operates in two phases: reduce-scatter (each worker sends chunks around the ring to accumulate partial sums) and all-gather (distribute the final results back). Each phase transfers (N-1)/N of the total parameter bytes, giving the combined factor of 2*(N-1)/N. As N grows, this approaches 2x the parameter size."}]'></div>

<div class="flashcard-deck" data-deck-id="distributed-training" data-cards='[
  {"front": "Why does DDP outperform DataParallel?", "back": "DDP uses one process per GPU, avoiding Python GIL and master GPU memory limit. Uses NCCL all-reduce for gradient sync instead of DP’s bottlenecked scatter/gather from a single process."},
  {"front": "What does ZeRO Stage 3 (FSDP) shard?", "back": "All three: optimizer states, gradients, and model parameters. Each GPU stores only 1/N of total state. Requires all-gather before forward/backward passes to materialize the full parameters."},
  {"front": "What is the pipeline parallelism bubble?", "back": "Idle time when later stages wait for earlier stages to produce inputs. Bubble fraction ≈ (p-1)/(m+p-1); minimize by making micro-batches m much larger than stages p."},
  {"front": "What is the linear scaling rule for learning rate?", "back": "When multiplying effective batch size by k, multiply learning rate by k. Requires warmup to stabilize early training. Empirical rule from Goyal et al. 2017."},
  {"front": "What is the communication volume for ring all-reduce?", "back": "2*(N-1)/N times the parameter size for N workers. Two phases: reduce-scatter and all-gather, each transferring (N-1)/N of data. Approaches 2x the parameter size as N grows."},
  {"front": "What is gradient accumulation?", "back": "Accumulate gradients over multiple micro-batches before performing an optimizer step. Simulates larger batch sizes without requiring more GPU memory. Increases effective batch size without increasing per-GPU memory."},
  {"front": "What is the difference between synchronous and asynchronous SGD?", "back": "Sync SGD waits for all workers to complete before updating, preserving single-GPU training semantics. Async SGD updates immediately per worker, increasing throughput but risking stale gradient issues."}
]'></div>

