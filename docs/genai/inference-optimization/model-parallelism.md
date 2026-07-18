---
title: Model Parallelism
tags: [parallelism, distributed, FSDP, ZeRO, tensor-parallel, pipeline-parallel, Megatron]
last_reviewed: 2026-07
---

# Model Parallelism

Distributing a model across multiple GPUs when it's too large to fit on a single device — the foundational technique for training and serving frontier LLMs.

## TL;DR

Model parallelism splits a model across GPUs using complementary strategies. **Tensor parallelism** shards individual weight matrices within a layer; **pipeline parallelism** assigns different layers to different GPUs. **FSDP (ZeRO)** shards optimizer states, gradients, and parameters across data-parallel ranks. The key tradeoff: more parallelism means more communication — TP needs fast intra-node links, while PP and FSDP tolerate slower connections.

## Intuition

Think of a factory assembly line. **Pipeline parallelism** is assigning different stations to different workers — one cuts, one welds, one paints. The product flows through stations in sequence. **Tensor parallelism** is having three workers collaborate on the same station simultaneously — one holds the piece, one welds, one inspects. **Data parallelism** is running multiple identical assembly lines in parallel, each handling different orders, then averaging the quality metrics.

The bottleneck in all cases is communication. Workers at the same station (TP) need fast handoffs (NVLink). Workers at different stations (PP) can tolerate slower communication (network). Independent lines (DP) only sync periodically.

## How It Works

### Parallelism Landscape

```mermaid
graph TD
    A[Distributed Training/Serving] --> B[Data Parallelism]
    A --> C[Model Parallelism]
    B --> B1[Classic DP<br/>AllReduce gradients]
    B --> B2[FSDP / ZeRO<br/>Shard states]
    C --> C1[Tensor Parallelism<br/>Shard within layer]
    C --> C2[Pipeline Parallelism<br/>Shard across layers]
    C --> C3[Sequence Parallelism<br/>Shard along seq dim]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Data Parallelism (DP)

Each GPU holds a full copy of the model. A batch is split across GPUs; each computes local gradients; gradients are averaged via **AllReduce** before the optimizer step.

**Communication:** One AllReduce per step = $2 \cdot |\text{params}|$ bytes (allgather + reduce-scatter).

**Limitation:** Each GPU needs enough memory for the full model + optimizer states. For a 70B model in FP16 with Adam, that's ~140 GB (params) + ~280 GB (optimizer) = ~420 GB per GPU — impossible on current hardware.

### FSDP / ZeRO Stages

ZeRO (Zero Redundancy Optimizer) progressively shards data-parallel state:

| Stage | What's Sharded | Memory per GPU | Communication |
|-------|---------------|----------------|---------------|
| DP (baseline) | Nothing | Full model + opt | AllReduce |
| ZeRO-1 | Optimizer states | Params + grads + opt/N | AllReduce |
| ZeRO-2 | + Gradients | Params + grads/N | Reduce-scatter + allgather |
| ZeRO-3 (FSDP) | + Parameters | Params/N | Allgather per layer |

For a 7B model with Adam in BF16:
- DP: ~56 GB per GPU (7B × 2 bytes × 4 for params+grads+optimizer)
- ZeRO-1: ~28 GB per GPU
- ZeRO-2: ~21 GB per GPU
- ZeRO-3: ~14 GB per GPU (with 4 GPUs)

**FSDP (Fully Sharded Data Parallelism)** is PyTorch's implementation of ZeRO-3. It allgathers parameters before each layer's forward/backward pass, then releases the full parameters after. This trades communication for memory.

```python
# PyTorch FSDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3
    mixed_precision=MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
    ),
)
```

### Tensor Parallelism (TP)

Shards individual weight matrices across GPUs. For a linear layer $Y = XW$, split $W$ column-wise:

$$W = [W_1 | W_2], \quad Y = X[W_1 | W_2] = [XW_1 | XW_2]$$


???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is to split one weight matrix into vertical slices that different GPUs compute at once. Picture two students each holding half of a long multiplication worksheet — student 1 does columns 1–6, student 2 does columns 7–12. Both get the same input, finish their half independently, then tape the answers together into the full result. That is tensor parallelism: slice a big matrix, compute in parallel, recombine.

Each GPU computes its shard independently, then results are concatenated. For attention, the heads are naturally parallel — each GPU handles a subset of attention heads.

**Megatron-LM style TP for a Transformer block:**

```mermaid
graph LR
    subgraph GPU 0
        X --> QKV0[QKV Split 0]
        QKV0 --> Attn0["Attention Heads 0:h/2"]
        Attn0 --> Proj0[Output Proj Col 0]
        X --> MLP0[MLP Col 0]
    end
    subgraph GPU 1
        X --> QKV1[QKV Split 1]
        QKV1 --> Attn1["Attention Heads h/2:h"]
        Attn1 --> Proj1[Output Proj Col 1]
        X --> MLP1[MLP Col 1]
    end
    Proj0 --> AllReduce1[AllReduce]
    Proj1 --> AllReduce1
    MLP0 --> AllReduce2[AllReduce]
    MLP1 --> AllReduce2

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Communication:** 2 AllReduce operations per transformer layer (after attention projection, after MLP). Requires high-bandwidth interconnect (NVLink: 600-900 GB/s on H100).

**When to use:** Intra-node (within a single machine). TP degree is typically 2, 4, or 8 — matching the number of GPUs with fast interconnect.

### Pipeline Parallelism (PP)

Assigns consecutive layers to different GPUs. GPU 0 gets layers 0-7, GPU 1 gets layers 8-15, etc.

**The bubble problem:** Naive PP has GPUs idle while waiting for the previous stage. Micro-batching reduces the bubble:

$$\text{Pipeline efficiency} = \frac{m}{m + p - 1}$$


where $m$ is the number of micro-batches and $p$ is the number of pipeline stages. With $m=32$ and $p=4$: efficiency = $32/(32+3) = 91\%$.

???+ eli5 "🧸 Explain Like I'm 5"
    The core problem is idle GPUs waiting on the previous stage; micro-batches shrink that gap. Think of a four-station assembly line where the first worker starts while workers 2, 3, 4 stand idle — that idle stretch is the bubble. Feeding many small micro-batches instead of one big one fills the line quickly, so efficiency climbs toward 1. With 32 micro-batches across 4 pipeline stages, efficiency is 32/35 ≈ 91% — like pouring 32 small cups so every station stays busy.

**When to use:** Inter-node (across machines). PP tolerates lower bandwidth since each stage only sends activations (not gradients) to the next stage. One forward pass sends ~$B \times S \times d$ bytes per layer transition.

### Sequence Parallelism (SP)

Shards the sequence dimension for operations that TP can't parallelize — LayerNorm, Dropout, and residual connections. In standard Megatron-TP, these operations redundantly run on every GPU with the full sequence. SP partitions the sequence so each GPU handles $S/N$ tokens:

- During TP compute: each GPU has a shard of the hidden dimension, full sequence
- During LayerNorm/Dropout: AllGather to recover full hidden dim, then scatter along sequence
- Net effect: reduces activation memory by $1/\text{TP degree}$ for non-TP operations

### Combined Parallelism: 3D Parallelism

Production training typically combines TP + PP + DP:

```text
Example: 256 GPUs, 70B model
- TP = 8 (within node, NVLink)
- PP = 4 (across 4 nodes)
- DP = 8 (across 8 node groups)

Total: 8 × 4 × 8 = 256 GPUs
```

```mermaid
graph TD
    subgraph "Node Group 1 (DP rank 0)"
        subgraph "PP Stage 0-3"
            subgraph "TP 0-7"
                G0["GPU 0-7:<br/>Layers 0-17"]
            end
            G1["GPU 8-15:<br/>Layers 18-35"]
            G2["GPU 16-23:<br/>Layers 36-53"]
            G3["GPU 24-31:<br/>Layers 54-71"]
        end
    end
    subgraph "Node Group 2 (DP rank 1)"
        G4[Same model,<br/>different batch]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

**AllReduce communication volume:** Each AllReduce over $N$ GPUs sends data twice (reduce-scatter then all-gather), and the ring algorithm routes $(N-1)/N$ of the total data through each link:

$$\text{Volume}_{\text{AllReduce}} = 2 \cdot \frac{N-1}{N} \cdot |\text{params}| \cdot \text{bytes per param}$$


**ZeRO-3 memory per GPU (N GPUs):**

$$M_{\text{ZeRO-3}} = \frac{M_{\text{param}} + M_{\text{grad}} + M_{\text{opt}}}{N} + M_{\text{activation}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that no single GPU needs the whole set of training state — each holds a slice and borrows the rest on demand. Imagine a class project where every student used to print the full textbook. With ZeRO-3, each student prints only their equal share of the parameters, gradients, and optimizer state and borrows the rest from neighbours when needed. The only thing fully kept on every desk is the activation workspace — the notebook where each student does their own scratch work.

**Pipeline bubble fraction:** The fraction of GPU time wasted waiting (the "bubble") falls as the number of micro-batches $m$ grows relative to pipeline depth $p$:

$$\text{Bubble} = \frac{p - 1}{m + p - 1}$$


**Tensor parallelism AllReduce per layer:** Communication per layer scales with batch size $B$, sequence length $S$, and hidden dimension $D$ — one AllReduce in each direction:

$$\text{Comm}_{\text{TP}} = 2 \cdot \frac{N-1}{N} \cdot 2BSD$$


where $B$ = batch size, $S$ = sequence length, $D$ = hidden dimension, factor 2 for bidirectional.

**Effective FLOPS with parallelism (simplified):** Model FLOPs Utilization (MFU) expresses actual throughput as a fraction of the hardware's theoretical peak — it accounts for parallelism overhead and is the standard efficiency metric:

$$\text{MFU} = \frac{\text{Actual tokens/sec} \cdot 6 \cdot \text{params}}{\text{Peak FLOPS} \cdot \text{num GPUs}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    MFU (Model FLOP Utilization) answers: "what fraction of the GPU's raw compute power are we
    actually using?" The numerator is actual throughput: tokens per second times 6×params, which
    is the theoretical minimum FLOPs to process one token through the model. The denominator is
    what the hardware can do at peak. MFU = 1.0 would mean perfect efficiency — impossible in
    practice due to communication overhead, memory transfers, and scheduling gaps. Good systems
    reach MFU ≈ 0.4–0.6 (40–60%). MFU is the standard way to compare training efficiency across
    different cluster sizes, parallelism strategies, and batch sizes.

MFU measures the effective utilization of hardware across parallelized training or inference.

## Code Implementation

```python
# --- Megatron-LM style Tensor Parallel (conceptual) ---
class ColumnParallelLinear(nn.Module):
    """Shard weight matrix by columns across TP ranks."""
    def __init__(self, in_dim, out_dim, tp_size, tp_rank):
        super().__init__()
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        assert out_dim % tp_size == 0
        self.local_out = out_dim // tp_size
        self.weight = nn.Parameter(torch.randn(in_dim, self.local_out))

    def forward(self, x):
        return F.linear(x, self.weight)  # local matmul, no comm yet

class RowParallelLinear(nn.Module):
    """Shard weight matrix by rows, AllReduce output."""
    def __init__(self, in_dim, out_dim, tp_size, tp_rank):
        super().__init__()
        self.tp_size = tp_size
        assert in_dim % tp_size == 0
        self.local_in = in_dim // tp_size
        self.weight = nn.Parameter(torch.randn(self.local_in, out_dim))

    def forward(self, x):
        local_out = F.linear(x, self.weight)
        dist.all_reduce(local_out)  # sum across all TP ranks
        return local_out

# --- PyTorch FSDP ---
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy

dist.init_process_group("nccl")
model = build_model().bfloat16().cuda()

fsdp_model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # ZeRO-3
    auto_wrap_policy=transformer_auto_wrap_policy,
    device_id=torch.cuda.current_device(),
)

for batch in dataloader:
    loss = fsdp_model(batch)
    loss.backward()   # gradients synced automatically
    optimizer.step()
    optimizer.zero_grad()

# --- DeepSpeed ZeRO-3 (YAML config) ---
# ds_config.json:
{
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {"device": "cpu"},
        "offload_param": {"device": "cpu"},
        "overlap_comm": true,
        "contiguous_gradients": true,
        "reduce_bucket_size": 5e8
    },
    "bf16": {"enabled": true},
    "train_batch_size": 64,
    "train_micro_batch_size_per_gpu": 2
}
```

## Interview Angle

**What interviewers ask:**
- "When would you use tensor parallelism vs pipeline parallelism?" — TP within a node (needs NVLink bandwidth), PP across nodes (tolerates slower network). TP has lower latency but higher communication; PP has a bubble but scales to more GPUs.
- "Explain ZeRO stages and their tradeoffs" — ZeRO-1 shards optimizer states (easy, ~2x memory savings). ZeRO-2 adds gradient sharding (~3x). ZeRO-3 shards everything (~Nx with N GPUs) but adds AllGather per layer. Each stage trades communication for memory.
- "How does FSDP differ from DDP?" — DDP replicates the full model and AllReduces gradients. FSDP shards the model parameters and AllGathers them on-demand. FSDP uses less memory but more communication.
- "What's the pipeline bubble and how do you minimize it?" — The fraction of time GPUs are idle waiting for the previous stage. Minimize by increasing micro-batches (m >> p) or using interleaved schedules (1F1B).

**What they look for:**
- Clear mental model of which parallelism dimension handles what
- Ability to sketch a parallelism strategy for a given model size and GPU count
- Understanding that communication is the bottleneck, and different methods tolerate different bandwidths

## Common Follow-Up Questions

1. **Can you combine TP, PP, and DP?**

   Yes, this is standard "3D parallelism." TP within a node, PP across nodes, DP across node groups. The product of all degrees equals total GPU count.
2. **What about expert parallelism for MoE models?**

   MoE models add a fourth dimension: experts are sharded across GPUs (EP). Each token routes to 1-2 experts on specific GPUs via AllToAll communication. TP is typically reduced or eliminated for MoE layers. For the single-machine counterpart — paging experts from disk — see [MoE Offloading & Expert Streaming](moe-inference-offloading.md).
3. **How does context parallelism work?**

   For very long sequences (>128K tokens), the sequence dimension is split across GPUs. Each GPU processes a chunk of the sequence, and Ring Attention or similar protocols exchange KV blocks. This is orthogonal to TP/PP.
4. **Why not always use ZeRO-3?**

   Communication overhead. AllGather per layer adds latency. For inference (where you don't need gradients), simple model-parallel sharding or quantization is more efficient.

## Common Mistakes

- **Using TP across nodes**: TP does AllReduce per layer, which requires high bandwidth. Across nodes with InfiniBand (~400 Gbps), TP becomes communication-bound. Keep TP within NVLink-connected nodes.
- **Ignoring the pipeline bubble**: With PP=8 and only 8 micro-batches, efficiency is 50%. Always ensure $m \gg p$.
- **Sharding without overlap**: Modern frameworks overlap communication with computation. Naive implementations serialize communication, losing 30-50% throughput.
- **Confusing FSDP with model parallelism**: FSDP is data parallelism with sharded state — every GPU processes different data. Model parallelism (TP/PP) splits a single forward pass across GPUs.
- **Not accounting for activation memory**: Sharding parameters reduces weight memory, but activations (stored for backward pass) may still dominate. Gradient checkpointing (recompute activations) is often needed alongside ZeRO-3.

## Connections

- **[GPU Memory Management](gpu-memory-management.md)**: Parallelism is needed when a model exceeds single-GPU memory. Understanding memory anatomy determines which parallelism strategy to use.
- **[Quantization](quantization.md)**: Quantization and parallelism are complementary — quantize to fit on fewer GPUs, or parallelize when quantization alone isn't sufficient.
- **[Continuous Batching](continuous-batching.md)**: Parallelism interacts with batching — TP degree affects the maximum batch size, and pipeline parallelism constrains how batches flow through the system.
- **[Serving Frameworks](serving-frameworks.md)**: vLLM, TGI, and TensorRT-LLM each implement different parallelism strategies. Framework choice constrains your parallelism options.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "When should you use tensor parallelism (TP) vs pipeline parallelism (PP)?", "options": ["TP across nodes, PP within nodes", "TP within nodes (needs NVLink bandwidth for per-layer AllReduce), PP across nodes (tolerates slower interconnect since only activations are sent between stages)", "TP for training, PP for inference only", "TP and PP are interchangeable and the choice doesn&#39;t matter"], "correct": 1, "explanation": "TP performs AllReduce after every transformer layer, requiring high-bandwidth interconnect (NVLink: 600-900 GB/s). PP only sends activations between stages, which is much smaller and tolerates lower bandwidth (InfiniBand). This makes TP ideal for intra-node and PP for inter-node parallelism."}, {"question": "What is the pipeline bubble and how do you minimize it?", "options": ["The memory overhead of storing activations between pipeline stages; minimized with gradient checkpointing", "The fraction of time GPUs are idle waiting for the previous stage to finish; minimized by increasing micro-batches so m >> p", "The communication latency between pipeline stages; minimized by using faster interconnect", "The memory wasted by padding micro-batches to equal size; minimized by using continuous batching"], "correct": 1, "explanation": "The pipeline bubble = (p-1)/(m+p-1) where p is the number of pipeline stages and m is micro-batches. With p=4 and m=32, efficiency is 32/35 = 91%. With m=8 and p=8, efficiency drops to 50%. The key is ensuring m >> p to amortize the startup/drain overhead."}, {"question": "What does ZeRO-3 (FSDP) shard that ZeRO-1 does not?", "options": ["ZeRO-3 shards the model architecture across GPUs while ZeRO-1 keeps it intact", "ZeRO-3 shards optimizer states, gradients, AND parameters, while ZeRO-1 only shards optimizer states", "ZeRO-3 shards the training data while ZeRO-1 replicates it", "ZeRO-3 shards attention heads while ZeRO-1 shards FFN layers"], "correct": 1, "explanation": "ZeRO progressively shards data-parallel state: ZeRO-1 shards optimizer states (~2x savings). ZeRO-2 adds gradient sharding (~3x). ZeRO-3 shards everything including parameters (~Nx savings with N GPUs) but requires AllGather before each layer. This is why ZeRO-3 uses more communication but dramatically less memory per GPU."}, {"question": "How does FSDP differ from classic DDP (Distributed Data Parallel)?", "options": ["FSDP uses different training data on each GPU while DDP uses the same data", "DDP replicates the full model and AllReduces gradients, while FSDP shards model parameters and AllGathers them on-demand for each layer", "FSDP is only for inference while DDP is for training", "FSDP uses pipeline parallelism while DDP uses tensor parallelism"], "correct": 1, "explanation": "In DDP, each GPU holds a complete copy of the model and synchronizes gradients via AllReduce. In FSDP (ZeRO-3), parameters are sharded across GPUs and AllGathered before each layer&#39;s forward/backward pass, then released. FSDP uses less memory but more communication per step."}, {"question": "What is the key difference between tensor parallelism and expert parallelism for MoE models?", "options": ["They are the same technique with different names", "TP shards weight matrices within a layer using AllReduce, while EP shards experts across GPUs using AllToAll communication to route tokens to the correct expert GPU", "TP splits the sequence dimension while EP splits the batch dimension", "TP requires NVLink while EP works over any network"], "correct": 1, "explanation": "TP splits individual weight matrices column-wise or row-wise within each layer and uses AllReduce to combine results. EP assigns different experts to different GPUs and uses AllToAll communication to send each token to whichever GPU holds its routed expert, then collect results. They serve different purposes and can be combined."}]'></div>

<div class="flashcard-deck" data-deck-id="model-parallelism" data-cards='[
  {"front": "What is the difference between tensor parallelism and pipeline parallelism?", "back": "TP shards weight matrices within a layer using AllReduce (needs high bandwidth like NVLink). PP assigns different layers to different GPUs, sending only activations between stages (tolerates slower interconnects)."},
  {"front": "What is the pipeline bubble and how do you minimize it?", "back": "The fraction of time GPUs are idle waiting for the previous stage. Minimized by increasing micro-batches so m >> p. Formula: (p-1)/(m+p-1)."},
  {"front": "What does ZeRO-3 shard that ZeRO-1 does not?", "back": "ZeRO-1 shards optimizer states. ZeRO-2 adds gradients. ZeRO-3 shards everything including parameters, requiring AllGather before each layer but using dramatically less memory per GPU."},
  {"front": "How does FSDP differ from classic DDP?", "back": "DDP replicates the full model and AllReduces gradients. FSDP shards parameters and AllGathers them on-demand per layer, using less memory but more communication."},
  {"front": "What is the difference between tensor parallelism and expert parallelism for MoE?", "back": "TP shards weight matrices within a layer using AllReduce. EP shards experts across GPUs using AllToAll to route tokens to the correct expert GPU."},
  {"front": "When should you use TP vs PP?", "back": "TP within nodes (needs NVLink for per-layer AllReduce). PP across nodes (tolerates slower interconnect since only activations are sent between stages)."}
]'></div>

