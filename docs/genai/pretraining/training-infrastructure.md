---
title: "Training Infrastructure"
tags:
  - genai
  - pretraining
  - infrastructure
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Training Infrastructure

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Model Parallelism](../inference-optimization/model-parallelism.md)

## TL;DR

Training LLMs at scale requires orchestrating thousands of GPUs with high-bandwidth interconnects. **3D parallelism** distributes computation across clusters; **FSDP** and **DeepSpeed ZeRO** reduce memory by sharding optimizer states. **Activation checkpointing** trades compute for memory; **mixed precision training** halves memory and doubles throughput. Failure recovery depends on periodic checkpointing and elastic training. A single 70B model run costs $2-10M on modern hardware.

## Intuition

Think of building a skyscraper. One worker can't do it alone — you need a construction crew with specialized roles. But coordinating 1000 workers is itself a hard problem: they need clear communication (interconnect bandwidth), they can't all work on the same floor (parallelism strategy), and if one falls, the project shouldn't halt (fault tolerance).

GPU clusters face the same challenge. A single H100 has 80GB of memory — not enough for a 70B model's parameters, gradients, optimizer states, and activations. So we split the work across many GPUs. The art is in *how* we split it to maximize GPU utilization while minimizing communication overhead.

## How It Works

### GPU Cluster Topology

```mermaid
graph TD
    subgraph "Node (8 GPUs)"
        GPU0["GPU 0"] <-->|"NVLink\n900 GB/s"| GPU1["GPU 1"]
        GPU0 <-->|"NVLink"| GPU2["GPU 2"]
        GPU1 <-->|"NVLink"| GPU3["GPU 3"]
        GPU2 <-->|"NVLink"| GPU3
    end
    subgraph "Node (8 GPUs)"
        GPU4["GPU 4"] <-->|"NVLink"| GPU5["GPU 5"]
        GPU4 <-->|"NVLink"| GPU6["GPU 6"]
        GPU5 <-->|"NVLink"| GPU7["GPU 7"]
        GPU6 <-->|"NVLink"| GPU7
    end
    GPU3 <-->|"InfiniBand\n400 Gb/s"| GPU4
    style GPU0 fill:#e0f0ff
    style GPU1 fill:#e0f0ff
    style GPU2 fill:#e0f0ff
    style GPU3 fill:#e0f0ff
    style GPU4 fill:#ffe0e0
    style GPU5 fill:#ffe0e0
    style GPU6 fill:#ffe0e0
    style GPU7 fill:#ffe0e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Interconnect hierarchy:**
| Level | Bandwidth | Latency | Connects |
|-------|-----------|---------|----------|
| NVLink (within node) | 900 GB/s (H100) | ~1 μs | GPU ↔ GPU on same motherboard |
| NVSwitch | 900 GB/s | ~1 μs | All GPUs in a node (full crossbar) |
| InfiniBand NDR (across nodes) | 400 Gb/s (~50 GB/s) | ~2 μs | Node ↔ Node |
| InfiniBand NDR4 (multi-rail) | 1600 Gb/s | ~2 μs | 4 rail-optimized links per node |
| Ethernet | 100-400 Gb/s | ~10 μs | Cloud fallback, slower |

**Key insight:** Put communication-heavy operations (tensor parallelism) within NVLink-connected nodes. Put communication-light operations (data parallelism, pipeline parallelism) across InfiniBand-connected nodes.

### 3D Parallelism

Modern training combines three orthogonal parallelism strategies:

**1. Data Parallelism (DP)**
- Each GPU holds a full copy of the model
- Different GPUs process different data batches
- Gradients are synchronized via all-reduce after each step
- **Scales well** when the model fits on a single GPU

**2. Tensor Parallelism (TP)**
- Split individual layers (attention heads, FFN) across GPUs within a node
- Each GPU computes a shard of the matrix multiplications
- Requires high-bandwidth communication (NVLink) per forward/backward pass
- **Best within a single node** (8 GPUs with NVLink)

**3. Pipeline Parallelism (PP)**
- Split the model into stages (groups of layers), each stage on a different GPU
- Micro-batches flow through the pipeline like an assembly line
- **Pipeline bubble**: some GPUs are idle while the pipeline fills/drains
- **Best across nodes** (only communicates activation tensors between stages)

```mermaid
graph LR
    subgraph "Node 1: TP=8"
        A["Layer 0-3\n(8-way TP split)"]
    end
    subgraph "Node 2: TP=8"
        B["Layer 4-7\n(8-way TP split)"]
    end
    subgraph "Node 3: TP=8"
        C["Layer 8-11\n(8-way TP split)"]
    end
    A -->|"activations"| B
    B -->|"activations"| C
    style A fill:#e0f0ff
    style B fill:#ffe0e0
    style C fill:#d0ffd0

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Example configuration (LLaMA 2 70B on 256 GPUs = 32 nodes):**
- TP = 8 (within each node, uses NVLink)
- PP = 4 (4 pipeline stages across 4 nodes)
- DP = 8 (8 data-parallel replicas)
- Total: 8 × 4 × 8 = 256 GPUs

### FSDP (Fully Sharded Data Parallelism)

PyTorch's native solution for memory-efficient data parallelism. Unlike standard DDP (where each GPU holds the full model), FSDP shards parameters, gradients, and optimizer states across the data-parallel group.

**What gets sharded:**
| Component | DDP (per GPU) | FSDP (per GPU) | Savings |
|-----------|---------------|----------------|---------|
| Parameters (BF16) | 140 GB | 140/N GB | N× |
| Gradients (BF16) | 140 GB | 140/N GB | N× |
| Optimizer states (Adam, FP32) | 560 GB | 560/N GB | N× |

For a 70B model with N=8 GPUs: DDP needs ~840 GB per GPU (impossible), FSDP needs ~105 GB per GPU (fits on 80GB with activation checkpointing).

**Communication pattern:**
1. Before forward pass: all-gather parameters for the current layer
2. After forward pass: discard non-local shards
3. Before backward pass: all-gather parameters again
4. After backward pass: reduce-scatter gradients, each GPU keeps its shard

### DeepSpeed ZeRO

Microsoft's ZeRO (Zero Redundancy Optimizer) reduces memory by partitioning states across GPUs. Three stages with increasing memory savings:

| Stage | Shards | Memory per GPU | Communication Overhead |
|-------|--------|---------------|----------------------|
| ZeRO-1 | Optimizer states | ~Baseline / 4 | Same as DDP |
| ZeRO-2 | + Gradients | ~Baseline / 8 | Same as DDP |
| ZeRO-3 | + Parameters | ~Baseline / N | 1.5× DDP |
| ZeRO-Infinity | + CPU/NVMe offload | ~Baseline / (N × layers) | Variable |

**ZeRO-3** is functionally equivalent to FSDP — both shard all three components. DeepSpeed adds ZeRO-Infinity for offloading to CPU memory and NVMe SSDs, enabling training models larger than GPU memory permits (with significant throughput penalty).

### Megatron-LM

NVIDIA's library for efficient large-model training. Core innovations:

- **Tensor parallelism for transformers**: Splits attention heads and MLP columns/rows across GPUs with minimal communication (two all-reduces per layer)
- **Sequence parallelism**: Shards LayerNorm and Dropout along the sequence dimension to reduce activation memory
- **Pipeline parallelism with interleaved schedules**: Reduces pipeline bubble by allowing each GPU to process non-consecutive micro-batches (1F1B schedule)
- **Fused kernels**: Combines operations (e.g., LayerNorm + residual add) into single GPU kernels

### Activation Checkpointing

Activations (intermediate tensors stored during the forward pass for the backward pass) consume significant memory. Activation checkpointing selectively drops some activations and recomputes them during the backward pass.

**Strategy:**
- **Full checkpointing**: Recompute everything. Memory: O(√L) layers instead of O(L). Compute: ~33% overhead.
- **Selective checkpointing**: Keep cheap-to-store activations (output of attention), recompute expensive ones (attention scores, softmax). Memory/compute trade-off is more favorable.
- **Per-layer checkpointing**: Checkpoint every N-th layer.

```python
# PyTorch activation checkpointing
from torch.utils.checkpoint import checkpoint

class TransformerBlock(torch.nn.Module):
    def forward(self, x):
        # checkpoint wraps the expensive part
        return checkpoint(self._forward_impl, x, use_reentrant=False)

    def _forward_impl(self, x):
        x = self.attention(x)
        x = self.ffn(x)
        return x
```

### Mixed Precision Training

| Precision | Memory per Param | Throughput | Range | Used For |
|-----------|-----------------|------------|-------|----------|
| FP32 | 4 bytes | 1× | ±3.4e38 | Optimizer states |
| FP16 | 2 bytes | 2× | ±65504 | Gradients (with loss scaling) |
| BF16 | 2 bytes | 2× | ±3.4e38 | Parameters, activations (preferred) |
| FP8 | 1 byte | 4× | ±448 | Forward pass (H100+ only) |

**BF16 > FP16** for training: BF16 has the same exponent range as FP32 (8 bits), so it rarely overflows. FP16's narrow range (5-bit exponent) requires loss scaling to avoid underflow/overflow, adding complexity.

**Mixed precision recipe:**
1. Store master weights in FP32
2. Cast to BF16 for forward/backward
3. Compute gradients in BF16, accumulate in FP32
4. Update FP32 master weights with FP32 gradients
5. Adam optimizer states (m, v) in FP32

### Checkpointing and Failure Recovery

At 10,000+ GPU scale, hardware failures are *expected*, not exceptional. A 70B training run on 256 GPUs might see 1-2 failures per day.

**Checkpoint strategy:**
- Save full training state (model, optimizer, RNG, dataloader position) every N minutes (typically 15-30)
- Async checkpointing: copy state to CPU memory in background, then write to storage — avoids blocking training
- Distributed checkpointing: each rank saves its own shard in parallel (FSDP/ZeRO compatible)
- Keep rolling checkpoints: last 3-5 checkpoints to handle corrupted saves

**Failure detection and recovery:**
- NCCL watchdog detects hangs (timeout after 10-30 minutes)
- Elastic training (PyTorch Elastic / torchrun) can re-launch with fewer GPUs if a node dies
- Some systems implement node health checks and preemptively migrate from unhealthy nodes

### Training Cost Estimates

| Model | Params | GPUs | Training Time | Estimated Cost |
|-------|--------|------|---------------|---------------|
| GPT-3 | 175B | ~10K V100s | ~34 days | ~$4.6M |
| LLaMA 2 70B | 70B | 2K A100 (80GB) | ~25 days | ~$2-4M |
| LLaMA 3 405B | 405B | 16K H100s | ~54 days | ~$60-100M |
| Mistral 7B | 7B | ~few hundred A100s | ~few weeks | ~$200-500K |
| DeepSeek-V3 | 671B | 2K H800s | ~2 months | ~$5.6M |

**Cost formula:**

$$\text{Cost} = \frac{6 \times N \times D}{\text{FLOPS}_{\text{GPU}} \times T_{\text{util}} \times N_{\text{GPU}}} \times \text{Price}_{\text{GPU/hour}}$$

<!-- eli5-skip: explained in prose above -->

where $N$ is parameters, $D$ is tokens, $T_{\text{util}}$ is MFU (typically 30-50%), and the factor of 6 accounts for forward + backward + parameter update.

???+ eli5 "🧸 Explain Like I'm 5"
    Training cost is total compute divided by total throughput, multiplied by price per hour. The total compute is 6 × (number of parameters) × (number of training tokens) — the "6" accounts for three passes per token (forward, backward, optimizer update), each touching every parameter. The throughput is GPU count × GPU speed × utilization efficiency (typically 30–50% because GPUs spend time waiting for communication and data). Divide total work by combined throughput to get training time; multiply by GPU hourly cost to get total price. A 405B model on 15T tokens is such a huge mountain of work that even thousands of GPUs take months and cost tens of millions of dollars.

## Key Equations

**MFU (Model FLOPs Utilization):**

$$\text{MFU} = \frac{6 \cdot N \cdot D}{T \cdot N_{\text{GPU}} \cdot \text{PeakFLOPS}_{\text{GPU}}}$$

<!-- eli5-skip: explained in prose above -->

where $N$ is parameters, $D$ is tokens processed in time $T$, and the factor 6 comes from each token requiring ~6 FLOPs per parameter (2 for forward, 4 for backward). Typical MFU: 30-50% for large-scale training.

???+ eli5 "🧸 Explain Like I'm 5"
    MFU (Model FLOPs Utilization) is what fraction of the GPU's theoretical maximum compute you're actually using. A factory with 1,000 machines rated at 1,000 widgets/hour theoretically makes 1 million widgets/hour; in practice it makes 400,000 because machines sit idle waiting for parts or handoffs. MFU = actual throughput ÷ peak theoretical throughput. For training: actual throughput = total compute done (6 × parameters × tokens trained) ÷ wall-clock time; peak = GPU count × peak FLOPS per GPU. An MFU of 40% means 60% of GPU cycles are spent waiting — on communication between GPUs, data loading, or synchronization barriers.

**Communication volume for all-reduce (DP):**

$$V_{\text{all-reduce}} = 2 \cdot \frac{N-1}{N} \cdot |G|$$

<!-- eli5-skip: notation restatement -->

where $|G|$ is the gradient size in bytes and $N$ is the number of GPUs. The factor 2 accounts for reduce-scatter + all-gather phases.

**Pipeline parallelism bubble fraction:**

$$\text{Bubble} = \frac{p - 1}{m + p - 1}$$

<!-- eli5-skip: explained in prose above -->

where $p$ is the number of pipeline stages and $m$ is the number of micro-batches. With $m \gg p$, the bubble becomes negligible.

???+ eli5 "🧸 Explain Like I'm 5"
    A pipeline assembly line is idle at its ends: the first station works while the rest wait for work to arrive; the last station works while the others wait for it to finish. That idle gap is the "bubble." The bubble fraction is (pipeline stages − 1) ÷ (micro-batches + stages − 1). With 4 stages and only 4 micro-batches, the bubble is 3/7 = 43% wasted time. With 32 micro-batches, it's 3/35 = 8.6%. The fix: flood the pipeline with many small batches so stations are always busy. The more micro-batches you send through, the smaller the idle fraction at the ends.

## Code Implementation

### FSDP Training Loop (PyTorch)

```python
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy

def setup_fsdp_model(model, rank):
    """Wrap model with FSDP."""
    mixed_precision = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )

    model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3
        mixed_precision=mixed_precision,
        use_orig_params=True,  # required for optimizer compatibility
        device_id=rank,
    )
    return model

def train_step(model, optimizer, batch):
    """Single FSDP training step."""
    model.train()
    input_ids, labels = batch

    logits = model(input_ids).logits
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)),
        labels.view(-1),
    )

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss.item()
```

### DeepSpeed ZeRO-3 Configuration

```json
{
  "train_batch_size": 256,
  "gradient_accumulation_steps": 8,
  "fp16": {"enabled": false},
  "bf16": {"enabled": true},
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {"device": "cpu"},
    "offload_param": {"device": "none"},
    "overlap_comm": true,
    "contiguous_gradients": true,
    "reduce_bucket_size": 5e8,
    "stage3_prefetch_bucket_size": 5e8,
    "stage3_param_persistence_threshold": 1e6
  },
  "activation_checkpointing": {
    "partition_activations": true,
    "cpu_checkpointing": false
  }
}
```

### Distributed Checkpointing

```python
import torch.distributed.checkpoint as dcp

def save_checkpoint(model, optimizer, step, path):
    """Save distributed checkpoint (each rank writes its shard)."""
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
    }
    dcp.save(state, checkpoint_id=path)

def load_checkpoint(model, optimizer, path):
    """Load distributed checkpoint."""
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    dcp.load(state, checkpoint_id=path)
    return state["step"]
```

## Interview Angle

- **"Explain the trade-offs between data, tensor, and pipeline parallelism."** — Data parallelism is simple but requires the model to fit on one GPU. Tensor parallelism splits layers within a node (needs NVLink). Pipeline parallelism splits across nodes (lower bandwidth needed but introduces pipeline bubble). Real deployments combine all three: TP within a node, PP across nodes, DP for the rest.
- **"Why is BF16 preferred over FP16 for training?"** — BF16 has the same exponent range as FP32 (8 bits vs FP16's 5 bits), so it doesn't need loss scaling. FP16's narrow range causes frequent underflow/overflow, requiring careful tuning of loss scaling factors. BF16 trades mantissa precision (7 bits vs FP16's 10) for range, which is acceptable for training.
- **"What's MFU and what's a good number?"** — Model FLOPs Utilization measures how close to theoretical peak the training runs. 40-50% is good for large-scale training. Losses come from communication, pipeline bubbles, memory bandwidth, and kernel launch overhead. Below 30% indicates a configuration problem.
- **"How do you handle GPU failures during a multi-week training run?"** — Periodic checkpointing (every 15-30 min), elastic training to handle node removal, async checkpointing to avoid blocking, and rolling checkpoint retention. At 10K+ GPU scale, failures are daily — the system must recover in minutes, not hours.

## Common Follow-Up Questions

- **Q: What's the difference between FSDP and DeepSpeed ZeRO-3?**
  A: Functionally equivalent — both shard parameters, gradients, and optimizer states. FSDP is PyTorch-native; DeepSpeed is a separate library with additional features (ZeRO-Infinity offloading, custom kernels). FSDP has better PyTorch ecosystem integration; DeepSpeed has more configuration knobs.

- **Q: How does sequence parallelism interact with tensor parallelism?**
  A: Megatron-LM's sequence parallelism shards LayerNorm and Dropout activations along the sequence dimension within the tensor-parallel group. This reduces activation memory without additional communication — it reuses the existing TP all-reduce communication.

- **Q: Why not just use more GPUs?**
  A: Communication overhead grows with GPU count. Diminishing returns set in when all-reduce time exceeds compute time. Also, more GPUs = more frequent failures, larger pipeline bubbles, and higher cost. The optimal GPU count balances throughput against overhead.

- **Q: What about FP8 training?**
  A: FP8 (on H100+) uses 1 byte per parameter, doubling throughput vs BF16. Currently used for forward pass only (not gradients). NVIDIA's Transformer Engine handles the FP8/BF16 mixed-precision automatically. Requires careful scaling to avoid accuracy loss.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Using tensor parallelism across nodes. TP requires two all-reduces per layer — at InfiniBand bandwidth, this dominates compute time. Always keep TP within NVLink-connected nodes.
    - **Mistake:** Not using activation checkpointing for large models. Without it, a 70B model's activations consume ~60% of GPU memory. Activation checkpointing trades ~33% more compute for 3-4× less memory.
    - **Mistake:** Saving checkpoints synchronously. Writing a 70B checkpoint (~140GB) blocks training for minutes. Use async checkpointing: copy to CPU memory in background, write to storage while training continues.
    - **Mistake:** Setting gradient accumulation steps too low. Each step has a fixed communication cost (all-reduce). Accumulating more micro-batches before syncing amortizes this cost. 8-16 accumulation steps is typical.
    - **Mistake:** Ignoring pipeline bubble ratio. With 4 pipeline stages and only 4 micro-batches, the bubble is 43%. Use $m \geq 4p$ micro-batches to keep bubble under 20%.

## Where to Go Next

- **→ [Distributed Training](../../deep-learning/training-practices/distributed-training.md)**: Fundamentals of distributed training — DDP, model parallelism, pipeline parallelism, and ZeRO basics with code examples. Start here if you need an introduction to the core concepts before diving into production infrastructure.

## Connections

- **→ [Training Dynamics](training-dynamics.md)**: Infrastructure choices affect training stability. Mixed precision can cause loss spikes; gradient clipping thresholds depend on sharding strategy; learning rate schedules must account for effective batch size across parallelism dimensions.
- **→ [Scaling Laws](training-dynamics.md)**: Scaling laws determine how many parameters and tokens you need. Infrastructure determines whether you can afford it. A compute-optimal 70B model needs ~1.4T tokens — infrastructure makes or breaks whether that's feasible.
- **→ [Data Curation](data-curation.md)**: Data pipeline efficiency (loading, preprocessing, tokenization) must match GPU throughput. A slow data pipeline starves the GPUs — data loading is often the first bottleneck in practice.
- **→ [KV-Cache & Inference](../llm-internals/kv-cache.md)**: Training infrastructure and inference infrastructure have very different constraints. Training maximizes throughput (batch processing); inference minimizes latency (single-request serving).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why should tensor parallelism (TP) always be kept within a single NVLink-connected node rather than across InfiniBand-connected nodes?", "options": ["Tensor parallelism requires shared memory which is only available within a node", "TP requires two all-reduces per layer at every forward and backward pass — at InfiniBand bandwidth (~50 GB/s vs NVLink&#39;s 900 GB/s), this communication dominates compute time", "Tensor parallelism is not supported across nodes by any framework", "NVLink has lower latency which is only important for TP, not other parallelism types"], "correct": 1, "explanation": "Tensor parallelism splits individual matrix multiplications across GPUs, requiring an all-reduce after each layer in both forward and backward passes. With dozens of layers, this means hundreds of all-reduces per step. NVLink provides 900 GB/s within a node (latency ~1μs), while InfiniBand provides ~50 GB/s across nodes (latency ~2μs). Running TP across nodes would make communication the bottleneck, dramatically reducing MFU."}, {"question": "What is the pipeline bubble fraction formula, and how do you minimize it?", "options": ["Bubble = p/(m+p); minimize by using fewer pipeline stages", "Bubble = (p-1)/(m+p-1); minimize by using many more micro-batches (m) than pipeline stages (p)", "Bubble = 1/m; minimize by using larger micro-batches", "Bubble = m/p; minimize by balancing stages equally"], "correct": 1, "explanation": "The bubble fraction is (p-1)/(m+p-1) where p is the number of pipeline stages and m is the number of micro-batches. With 4 stages and 4 micro-batches, the bubble is 3/7 ≈ 43%. To minimize, use m >> p — for example, 32 micro-batches with 4 stages gives 3/35 ≈ 8.6% bubble. The pipeline fills and drains at the boundaries, and more micro-batches amortize this idle time."}, {"question": "Why is BF16 preferred over FP16 for LLM training?", "options": ["BF16 has higher mantissa precision than FP16, giving more accurate gradients", "BF16 has the same exponent range as FP32 (8 bits), so it rarely overflows; FP16&#39;s narrow 5-bit exponent requires loss scaling to avoid underflow/overflow", "BF16 is faster on all GPU hardware while FP16 requires special tensor cores", "BF16 uses less memory per parameter than FP16"], "correct": 1, "explanation": "BF16 allocates 8 bits to the exponent (same as FP32) and 7 bits to the mantissa, while FP16 uses 5 bits for exponent and 10 for mantissa. BF16&#39;s wide exponent range means it can represent the same dynamic range as FP32 without overflow. FP16&#39;s narrow range frequently causes gradient underflow/overflow, requiring careful loss scaling — an extra hyperparameter to tune. BF16 trades mantissa precision for range, which is acceptable for training."}, {"question": "In the MFU formula MFU = 6·N·D / (T · N_GPU · PeakFLOPS), where does the factor of 6 come from?", "options": ["6 bytes per parameter in mixed precision training", "Each token requires approximately 6 FLOPs per parameter: 2 for the forward pass and 4 for the backward pass (computing gradients with respect to both activations and weights)", "6 represents the number of layers in a transformer block", "6 is the average number of GPUs in a training node"], "correct": 1, "explanation": "The factor of 6 accounts for the total arithmetic per token per parameter during training. The forward pass requires 2 FLOPs per parameter (one multiply and one add for each matrix element). The backward pass requires 4 FLOPs: 2 for computing gradients with respect to the input activations and 2 for gradients with respect to the weights. This gives 6 total FLOPs per token per parameter."}, {"question": "What is the key advantage of async checkpointing over synchronous checkpointing for large model training?", "options": ["Async checkpointing produces smaller checkpoint files", "Async checkpointing copies state to CPU memory in the background and writes to storage while training continues, avoiding blocking the training loop for minutes", "Async checkpointing eliminates the need for distributed checkpointing", "Async checkpointing automatically validates checkpoint integrity"], "correct": 1, "explanation": "A 70B model checkpoint is ~140GB. Synchronous checkpointing blocks training while this data is written to storage — taking several minutes each time. Async checkpointing first copies the state to CPU memory (which is fast), then writes to persistent storage in the background while training resumes. This eliminates the multi-minute stall, though there is a small risk of data loss if the process crashes during the background write."}]'></div>

<div class="flashcard-deck" data-deck-id="training-infrastructure" data-cards='[
  {"front": "Why must tensor parallelism stay within a single NVLink node?", "back": "TP requires two all-reduces per layer. NVLink provides 900 GB/s within a node; InfiniBand provides ~50 GB/s across nodes. Cross-node TP would make communication the bottleneck."},
  {"front": "What is the pipeline bubble fraction and how do you minimize it?", "back": "Bubble = (p-1)/(m+p-1). Minimize by using many more micro-batches (m) than pipeline stages (p). Example: 32 micro-batches with 4 stages gives ~8.6% bubble."},
  {"front": "Why is BF16 preferred over FP16 for LLM training?", "back": "BF16 has the same exponent range as FP32 (8 bits), so it rarely overflows. FP16&#39;s 5-bit exponent requires loss scaling to avoid underflow/overflow."},
  {"front": "Where does the factor of 6 come from in the MFU formula?", "back": "2 FLOPs per parameter for forward pass + 4 for backward pass (gradients w.r.t. activations and weights) = 6 FLOPs per token per parameter."},
  {"front": "What is the advantage of async checkpointing?", "back": "Copies state to CPU memory in the background and writes to storage while training continues, avoiding multi-minute blocking for large model checkpoints."},
  {"front": "What is ZeRO-3 and how does it reduce memory?", "back": "ZeRO-3 shards optimizer states, gradients, AND parameters across GPUs. Parameters are AllGathered on-demand per layer, using less memory but more communication."}
]'></div>

