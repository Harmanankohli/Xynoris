---
title: GPU Memory Management
tags: [GPU, memory, A100, H100, H200, B200, MFU, compute-bound, memory-bound]
last_reviewed: 2026-07
---

# GPU Memory Management

Understanding where every byte goes in a GPU during LLM inference — the foundation for capacity planning, batch sizing, and cost estimation.

## TL;DR

GPU memory during inference is split between: **model weights** (the static parameters, fixed in size), **KV cache** (a growing buffer that stores the attention keys and values for all previous tokens in a conversation), **activations** (intermediate computation results), and **framework overhead**. The KV cache is the main bottleneck: it grows with the number of active requests, the length of each conversation, and the model's depth — which is why long conversations on large models are expensive. Two operational phases: **prefill** (processing the entire prompt in parallel, computation-intensive) and **decode** (generating tokens one at a time, memory-bandwidth-intensive). Efficient serving means keeping the GPU busy during prefill and minimizing memory reads during decode.

## Intuition

A GPU is like a kitchen with limited counter space (HBM) and a fast chef (compute). The ingredients (model weights) permanently occupy most of the counter. Each dish being prepared (request) needs its own workspace (KV cache). More dishes = more throughput, but at some point the counter is full and you can't add more dishes without removing completed ones.

The chef has two modes: prep (prefill) — chopping lots of ingredients at once, compute-intensive. Plating (decode) — adding one garnish at a time, but constantly reaching across the counter for ingredients (memory bandwidth-bound). The chef's speed is limited by how fast they can move things around the counter, not how fast they can chop.

## How It Works

### GPU Memory Anatomy

```mermaid
graph TD
    subgraph "GPU HBM (e.g., A100: 80 GB)"
        A[Model Weights<br/>2B bytes in FP16<br/>B bytes in INT8]
        B[KV Cache<br/>grows with batch × seq_len]
        C[Activations<br/>stored for backward pass]
        D[Framework Overhead<br/>CUDA context, buffers]
        E[Free Memory<br/>headroom for peaks]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Memory Breakdown for a 70B Model (FP16)

| Component | Formula | Size (FP16) | Size (INT8) | Size (INT4) |
|-----------|---------|-------------|-------------|-------------|
| Model weights | $2B$ bytes | 140 GB | 70 GB | 35 GB |
| KV cache (per token, all layers) | $2 \times L \times h_{kv} \times d_{head} \times \text{bytes}$ | 0.32 MB | 0.32 MB | 0.32 MB |
| KV cache (batch=64, seq=4096) | $\text{per token} \times 64 \times 4096$ | ~84 GB | ~84 GB | ~84 GB |
| Activations (prefill) | $O(B \times S \times d)$ | ~2-4 GB | ~2-4 GB | ~2-4 GB |
| Framework overhead | Fixed | ~2-4 GB | ~2-4 GB | ~2-4 GB |

**KV cache is the dominant variable cost.** Weights are fixed; KV cache scales with batch size and sequence length.

```mermaid
pie title GPU Memory Allocation (70B Model, FP16)
    "Model weights" : 140
    "KV cache (batch=64)" : 84
    "Activations" : 3
    "Framework overhead" : 3
    "Free memory" : 30
```

### KV Cache Size Calculation

For a transformer with $L$ layers, $h_{kv}$ KV heads, and head dimension $d_{head}$:

$$\text{KV cache per token} = 2 \times L \times h_{kv} \times d_{head} \times \text{bytes per element}$$


The factor of 2 is for K and V. For MHA ($h_{kv} = h_q$), this equals $4 \times L \times d \times \text{bytes}$. For GQA models, $h_{kv} \ll h_q$ and the KV cache is much smaller.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that every token you keep in context needs a fixed, small amount of memory for its attention notes. Imagine a hotel where each guest (token) gets a filing cabinet. The cabinet has one drawer per model layer, and each drawer holds two folders — keys and values — each sized by the attention head dimension; factor 2 is for both folders. Multiply it out and that is one guest's cabinet size. On a 70B model with 80 layers it is about 0.32 MB per token. Host 32 guests with 2048-token stays and you need 21 GB of cabinets — often more than the building's own structure (the model weights).

**Concrete example — Llama-3-70B (GQA: $h_q=64$, $h_{kv}=8$, $d_{head}=128$):**
- $L = 80$ layers, $h_{kv} = 8$, $d_{head} = 128$, FP16
- Per token: $2 \times 80 \times 8 \times 128 \times 2 = 327{,}680$ bytes $\approx 0.32$ MB
- Batch=32, seq=2048: $0.32 \times 32 \times 2048 \approx 21$ GB

This is why KV cache quantization (FP8 or INT8 KV cache) and PagedAttention matter so much.

### Compute vs Memory Bound

A GPU operation is **compute-bound** if it's limited by FLOPS, or **memory-bound** if it's limited by HBM bandwidth. The **arithmetic intensity** (FLOPs / bytes loaded) determines which:

$$\text{If } \frac{\text{FLOPs}}{\text{bytes}} > \frac{\text{Peak FLOPS}}{\text{HBM bandwidth}} \rightarrow \text{compute-bound}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Compute vs Memory Bound, this formula estimates resource use. It helps predict memory, time, or capacity needs before deployment, so bottlenecks show up during design instead of production.


**For an A100-80GB:**
- Peak FLOPS: 312 TFLOPS (FP16)
- HBM bandwidth: 2 TB/s
- Ridge point: $312 / 2 = 156$ FLOPs/byte

**Prefill (GEMM):** Processes $B \times S$ tokens in parallel.

$$\text{Intensity} = \frac{2 \times B \times S \times d^2}{B \times S \times d \times 2} = d \approx 8192 \gg 156$$

**Compute-bound.** GPU utilization is high.

**Decode (GEMV):** Processes 1 token at a time.

$$\text{Intensity} = \frac{2 \times d^2}{d \times 2} = d \approx 8192 \text{ (for weight load, but KV cache load dominates)}$$

With KV cache: loads $O(L \times d \times B)$ bytes for $O(L \times d \times B)$ FLOPs → intensity ≈ 1-2 FLOPs/byte $\ll 156$.
**Memory-bound.** GPU utilization is low (~5-15%).

### MFU (Model FLOPs Utilization)

MFU measures how efficiently the hardware is utilized relative to its theoretical peak.

$$\text{MFU} = \frac{\text{Achieved tokens/sec} \times 6 \times \text{params}}{\text{Peak FLOPS} \times \text{num GPUs}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The arithmetic intensity = FLOPs / bytes loaded tells you whether the GPU is spending
    its time computing or waiting on memory. A100 does 156 FLOPs for every byte before
    becoming "memory-starved." Prefill runs many tokens in parallel (batch × seq), so
    the intensity = d ≈ 8192 — far above 156, GPU is busy computing. Decode processes
    one token at a time, but still loads the entire KV cache; intensity drops to ~1-2,
    far below 156 — GPU spends most of its time waiting for memory reads. MFU measures
    what fraction of peak FLOPS you actually use: (tokens/sec × 6 × params) is the
    approximate FLOPs your model really did; dividing by (peak FLOPS × GPUs) gives the
    efficiency ratio. Training achieves 40-60% MFU; decode inference often only 5-15%.

The factor of 6 comes from the approximation that each token requires ~2 FLOPs per parameter for forward pass (multiply by 3 for forward+backward during training, but inference is forward-only, so factor varies by context).

**Typical MFU ranges:**
| Scenario | MFU |
|----------|-----|
| Training (large scale) | 40-60% |
| Prefill (long sequences) | 30-50% |
| Decode (single request) | 5-15% |
| Decode (large batch) | 15-30% |

### Prefill vs Decode Characteristics

```mermaid
graph LR
    subgraph Prefill
        P1["Input: Full prompt<br/>hundreds-thousands of tokens"]
        P2["Operation: GEMM<br/>matrix × matrix"]
        P3["Bottleneck: Compute<br/>high GPU utilization"]
        P4["Metric: TTFT"]
    end
    subgraph Decode
        D1["Input: 1 token<br/>+ KV cache"]
        D2["Operation: GEMV<br/>matrix × vector"]
        D3["Bottleneck: Memory BW<br/>low GPU utilization"]
        D4["Metric: TBT"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Batch Size Selection

The maximum batch size is constrained by:

$$B_{\max} = \frac{M_{\text{GPU}} - M_{\text{weights}} - M_{\text{overhead}}}{M_{\text{KV per token}} \times S_{\max}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The constraint is simple: the GPU's memory is fixed, so once weights and overhead take their cut, the rest is shared by KV-cache trays. Think of the GPU's memory as a fridge. The model weights occupy a fixed shelf; framework overhead is the door seal and bulb — small but permanent. What is left is free shelf for KV-cache trays, one per request, each growing with the maximum sequence length. Divide free space by one tray's footprint and you get the maximum batch size — the number of concurrent requests you can serve. Longer sequences mean bigger trays and fewer guests.

**Example — Llama-3-70B on A100-80GB (INT4 weights):**
- GPU memory: 80 GB
- Weights: 35 GB
- Overhead: 4 GB
- Available for KV cache: 41 GB
- KV per token (INT8 cache): ~2.6 MB
- Max tokens: $41 \times 1024^3 / 2.6 \times 10^6 \approx 16,384$ tokens
- At seq_len=2048: max batch = 8

**At seq_len=4096:** max batch = 4. Longer sequences drastically reduce batch size.

### GPU Comparison

| GPU | HBM | Bandwidth | FP16 TFLOPS | FP8 TFLOPS | Price (cloud/hr) |
|-----|-----|-----------|-------------|------------|-----------------|
| A100-80GB | 80 GB | 2 TB/s | 312 | N/A | ~$3-4 |
| H100-80GB SXM | 80 GB | 3.35 TB/s | 989 | 1979 | ~$6-8 |
| H200-141GB | 141 GB | 4.8 TB/s | 989 | 1979 | ~$8-12 |
| B200-192GB | 192 GB | 8 TB/s | ~2250 | ~4500 | ~$15-20 (est.) |

**H200 advantage:** 76% more memory + 43% more bandwidth → larger batches, longer contexts, higher throughput.

**B200 advantage:** 2.4x more memory, 2.4x bandwidth, 2.3x FP16 compute vs H100.

## Key Equations

**KV cache memory (total):** Total KV cache is 2 tensors (K and V) × layers × model dimension × total tokens across all requests × bytes per value:

$$M_{\text{KV}} = 2 \times L \times d \times S_{\text{total}} \times B_{\text{bytes}}$$


where $S_{\text{total}} = \sum_{i=1}^{B} s_i$ is the sum of sequence lengths across all active requests.

**Max batch size:** The maximum number of concurrent requests is the free GPU memory divided by the KV cost per token times the average sequence length:

$$B_{\max} = \left\lfloor \frac{M_{\text{free}}}{\text{KV per token} \times S_{\text{avg}}} \right\rfloor$$

???+ eli5 "🧸 Explain Like I'm 5"
    KV cache memory M_KV = 2 × L × d × S_total × bytes: the "2" is one K tensor plus one V
    tensor per layer, L layers, d numbers per token, S_total total tokens across all requests,
    and bytes per number (2 for FP16). The max batch size B_max is just "how much free GPU
    memory is left divided by the cost of one request." Each request needs KV-per-token × avg
    sequence length bytes of KV cache — divide available memory by that cost and floor it
    to get the most concurrent requests you can fit. This is why longer sequences shrink
    your batch size: each request eats more KV cache.

**Arithmetic intensity:** The number of FLOPs performed per byte loaded from memory — the key ratio that determines whether an operation is compute-bound or memory-bound:

$$I = \frac{\text{FLOPs}}{\text{Bytes loaded}} = \frac{2MNK}{(MN + NK + MK) \times \text{bytes}}$$


For GEMM ($M \times K$ times $K \times N$):

$$I \approx \frac{2}{\frac{1}{N} + \frac{1}{M}} \times \frac{1}{\text{bytes}}$$


When $M$ (batch tokens) is large, $I$ approaches $\frac{2N}{\text{bytes}}$ — compute-bound.
When $M=1$ (decode), $I \approx \frac{2}{\text{bytes}}$ — memory-bound.

**Decode throughput bound:** Token generation speed is capped by how fast the GPU can stream the KV cache from HBM — memory bandwidth, not compute, is the bottleneck during decode:

$$\text{Tokens/sec} \leq \frac{\text{HBM bandwidth}}{\text{Bytes per token per layer} \times L}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The GEMM intensity I = 2MNK / ((MN+NK+MK)×bytes) counts FLOPs (2MNK multiplications)
    divided by bytes moved (the three matrices together). The simplified form I ≈ 2/(1/N+1/M)/bytes
    shows what matters: when batch M is large, 1/M → 0 and intensity → 2N/bytes — the GPU
    is doing lots of compute per byte read (compute-bound). When M=1 (single-token decode),
    intensity collapses to 2/bytes — nearly no reuse, every FLOP costs a separate memory read.
    The decode throughput ceiling Tokens/sec ≤ HBM_bandwidth / (bytes_per_token_per_layer × L)
    is the hard wall: to generate one token you must stream all L layers' KV cache from HBM,
    and the memory bus is the bottleneck, not the ALUs.

Decode throughput is fundamentally limited by memory bandwidth rather than compute.

## Code Implementation

```python
import torch

def estimate_memory(
    params_billions: float,
    dtype: str = "fp16",
    num_layers: int = 80,
    hidden_dim: int = 8192,
    batch_size: int = 32,
    seq_len: int = 2048,
    kv_dtype_bytes: int = 2,  # 2 for FP16, 1 for INT8
):
    """Estimate GPU memory requirements for LLM inference."""
    bytes_per_param = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}
    param_bytes = bytes_per_param[dtype]

    # Model weights
    weight_mem = params_billions * 1e9 * param_bytes

    # KV cache: 2 (K,V) × layers × hidden_dim × total_tokens × bytes
    total_tokens = batch_size * seq_len
    kv_cache_mem = 2 * num_layers * hidden_dim * total_tokens * kv_dtype_bytes

    # Activations (rough estimate, peaks during prefill)
    activation_mem = batch_size * seq_len * hidden_dim * 4 * 2  # ~4 tensors, FP16

    # Framework overhead (CUDA context, buffers)
    overhead_gb = 3.0

    total = weight_mem + kv_cache_mem + activation_mem + overhead_gb * 1e9

    print(f"Weights:      {weight_mem / 1e9:.1f} GB")
    print(f"KV Cache:     {kv_cache_mem / 1e9:.1f} GB")
    print(f"Activations:  {activation_mem / 1e9:.1f} GB")
    print(f"Overhead:     {overhead_gb:.1f} GB")
    print(f"Total:        {total / 1e9:.1f} GB")
    return total

# Llama-3-70B on A100-80GB
estimate_memory(70, dtype="int4", batch_size=32, seq_len=2048)
# → ~45 GB total → fits on A100-80GB with room

# Same model, longer context
estimate_memory(70, dtype="int4", batch_size=32, seq_len=8192)
# → ~140 GB total → needs 2x A100 or quantize KV cache

def max_batch_size(
    gpu_memory_gb: float,
    params_billions: float,
    dtype: str = "int4",
    seq_len: int = 2048,
    num_layers: int = 80,
    hidden_dim: int = 8192,
    kv_dtype_bytes: int = 2,
):
    """Calculate max batch size for given GPU memory."""
    bytes_per_param = {"fp16": 2, "int8": 1, "int4": 0.5}
    weight_mem = params_billions * 1e9 * bytes_per_param[dtype]
    overhead = 4e9  # 4 GB
    available = gpu_memory_gb * 1e9 - weight_mem - overhead

    # KV per token per batch element
    kv_per_token = 2 * num_layers * hidden_dim * kv_dtype_bytes
    kv_per_sample = kv_per_token * seq_len

    max_b = int(available / kv_per_sample)
    print(f"Max batch size: {max_b}")
    return max_b

max_batch_size(80, 70, dtype="int4", seq_len=2048)
# → ~8
max_batch_size(80, 70, dtype="int4", seq_len=4096)
# → ~4
```

## Interview Angle

**What interviewers ask:**
- "Walk me through the memory breakdown for serving a 70B model" — Weights (35-140 GB depending on quantization), KV cache (scales with batch × seq_len), activations (small during decode), overhead (~3 GB). KV cache is the bottleneck for batch size.
- "Why is decode memory-bound while prefill is compute-bound?" — Prefill processes many tokens via GEMM (high arithmetic intensity). Decode processes one token, loading the entire KV cache from HBM (low arithmetic intensity). The ridge point on A100 is ~156 FLOPs/byte.
- "How do you choose batch size?" — Start with the memory equation: batch = (GPU_mem - weights - overhead) / (KV_per_token × seq_len). Then benchmark: increase batch until throughput plateaus or latency exceeds SLO.
- "What's MFU and what's a good number?" — Model FLOPs Utilization = achieved FLOPs / peak FLOPs. Training: 40-60%. Prefill: 30-50%. Decode: 5-30%. Low decode MFU is expected — it's memory-bound.

**What they look for:**
- Ability to do back-of-envelope memory calculations
- Understanding of the compute vs memory-bound distinction
- Practical knowledge of GPU specs and their implications

## Common Follow-Up Questions

1. **How does PagedAttention affect memory?**

   It eliminates internal fragmentation from variable-length sequences. Without it, you allocate max_seq_len per request, wasting 60-80%. With PagedAttention, memory is allocated in fixed pages, and only used pages consume memory.
2. **Can you quantize the KV cache?**

   Yes. FP8 or INT8 KV cache halves the cache memory with minimal quality loss. This effectively doubles max batch size. vLLM and TensorRT-LLM support this.
3. **What about gradient checkpointing during inference?**

   Not needed — inference doesn't store activations for backward. However, during fine-tuning, gradient checkpointing trades compute for memory by recomputing activations during backward pass.
4. **How do you profile GPU memory?**

   `torch.cuda.memory_summary()` shows allocation breakdown. `nvidia-smi` shows total utilization. For per-tensor tracking, use `torch.cuda.memory._record_memory_history()`.

## Common Mistakes

- **Forgetting KV cache in memory calculations**: Many people calculate only weight memory and are surprised when batch size is tiny. KV cache often exceeds weight memory at moderate batch sizes.
- **Using peak memory instead of steady-state**: During prefill, activation memory spikes. During decode, it's minimal. Size for steady-state (decode), and handle prefill spikes with chunking or lower batch during prefill.
- **Ignoring CUDA context overhead**: CUDA itself uses ~1-3 GB. Driver version, framework, and compilation flags affect this. Always subtract overhead from available memory.
- **Assuming linear scaling with quantization**: INT4 weights are 0.5 bytes/param, but group scales and zero-points add ~0.5-1% overhead. Actual savings are slightly less than theoretical.
- **Confusing HBM capacity with bandwidth**: A GPU with 80 GB HBM but low bandwidth will bottleneck on decode. Memory bandwidth, not capacity, limits decode throughput.

## Connections

- **[Quantization](quantization.md)**: Quantization directly reduces the weight memory term. INT4 cuts it by 4x vs FP16, freeing memory for larger batches.
- **[Continuous Batching](continuous-batching.md)**: Batch size is the primary throughput lever, constrained by KV cache memory. Understanding memory determines optimal batch configuration.
- **[Model Parallelism](model-parallelism.md)**: When a model doesn't fit on one GPU, parallelism splits weights and KV cache across devices.
- **[Cost Optimization](cost-optimization.md)**: GPU memory determines which hardware tier you need. Fitting a model on fewer or cheaper GPUs directly reduces cost.

## Knowledge Check

<div class="quiz" data-questions='[{"question":"For a 70B parameter model in FP16 on an A100-80GB GPU, why does the KV cache — not model weights — become the primary constraint on batch size?","options":["Model weights can be offloaded to CPU memory, but KV cache cannot","Model weights are fixed at ~140GB (requiring multi-GPU or quantization regardless), while KV cache scales linearly with batch size and sequence length, consuming available memory dynamically","KV cache uses higher precision storage than model weights","The KV cache must be stored in GPU registers rather than HBM"],"correct":1,"explanation":"For a 70B FP16 model, weights alone require 140GB — already exceeding a single A100&#39;s 80GB, requiring quantization or parallelism. Once weights fit (e.g., 35GB at INT4), the remaining ~41GB is consumed by KV cache which scales as 2 × L × d × batch × seq_len × bytes. This is why batch size selection is fundamentally a KV cache memory budgeting problem."},{"question":"Why is the decode phase of LLM inference memory-bandwidth-bound while prefill is compute-bound?","options":["Decode uses a different attention mechanism than prefill","During decode, one token is generated at a time, requiring the entire KV cache to be loaded from HBM for minimal computation — resulting in very low arithmetic intensity (1-2 FLOPs/byte vs. the A100 ridge point of 156)","Decode cannot use tensor parallelism unlike prefill","The GPU clock speed decreases during the decode phase"],"correct":1,"explanation":"Prefill processes all input tokens in parallel via GEMM operations with high arithmetic intensity (~8192 FLOPs/byte for typical hidden dims), making it compute-bound. Decode generates one token at a time, loading the full KV cache from HBM for minimal computation, yielding ~1-2 FLOPs/byte — far below the A100&#39;s ridge point of 156 FLOPs/byte. This makes decode fundamentally memory-bandwidth-limited."},{"question":"What does PagedAttention solve in GPU memory management for LLM serving?","options":["It compresses model weights to fit larger models on smaller GPUs","It eliminates internal memory fragmentation from variable-length sequence allocation by storing KV cache in fixed-size non-contiguous pages, similar to OS virtual memory","It moves KV cache from GPU HBM to CPU RAM to free up GPU memory","It reduces the precision of KV cache entries from FP16 to INT4"],"correct":1,"explanation":"Without PagedAttention, serving frameworks allocate the maximum sequence length for each request&#39;s KV cache contiguously, wasting 60-80% of allocated memory for shorter sequences. PagedAttention stores KV cache in fixed-size pages that can be non-contiguous, eliminating internal fragmentation and enabling 2-4x more concurrent requests with the same GPU memory."},{"question":"For the Llama-3-70B model (L=80 layers, d=8192, FP16), what is the KV cache memory required per token across all layers?","options":["~0.5 MB","~1.3 MB","~5.24 MB","~10.5 MB"],"correct":2,"explanation":"Using the formula: KV cache per token = 4 × L × d × bytes = 4 × 80 × 8192 × 2 = 5,242,880 bytes ≈ 5.24 MB. The factor of 4 accounts for 2 (K and V) × 2 (bytes per FP16 element). This per-token cost multiplied by batch size and sequence length determines total KV cache memory requirements."},{"question":"What is the typical MFU (Model FLOPs Utilization) range for single-request decode, and why is it expected to be low?","options":["40-60%, same as training, because the same GPU kernels are used","30-50%, matching prefill since both use the same model weights","5-15%, because decode is memory-bandwidth-bound with very low arithmetic intensity, leaving most compute units idle","80-90%, but only achievable with optimized serving frameworks like TensorRT-LLM"],"correct":2,"explanation":"Single-request decode achieves only 5-15% MFU because generating one token at a time has extremely low arithmetic intensity (~1-2 FLOPs/byte). The GPU spends most of its time waiting for KV cache data to arrive from HBM rather than performing computation. Increasing batch size improves decode MFU to 15-30% by amortizing the memory load across more tokens."}]'></div>

<div class="flashcard-deck" data-deck-id="gpu-memory-management" data-cards='[
  {"front": "What are the four components consuming GPU memory during inference?", "back": "Model weights, KV cache, activations, and framework overhead. For a B-parameter model in FP16, weights alone take 2B bytes."},
  {"front": "What is MFU and what&#39;s a typical value for well-optimized serving?", "back": "Model FLOPs Utilization measures how close you get to peak GPU throughput. 40-60% is typical for well-optimized LLM serving."},
  {"front": "How does KV cache memory scale?", "back": "KV cache = 2 x L x n_kv_heads x d_head x seq_len x batch_size x bytes. It grows linearly with batch size and sequence length."},
  {"front": "Why is batch size selection fundamentally a KV cache budget problem?", "back": "After loading model weights, remaining GPU memory determines max KV cache size, which constrains batch size at target sequence length."},
  {"front": "What is the arithmetic intensity of decode vs prefill?", "back": "Prefill achieves ~8192 FLOPs/byte (compute-bound). Decode achieves ~1-2 FLOPs/byte (memory-bound), far below the A100 ridge point of 156."},
  {"front": "How does PagedAttention eliminate memory fragmentation?", "back": "By storing KV cache in fixed-size non-contiguous pages, eliminating the 60-80% waste from contiguous allocation for variable-length sequences."}
]'></div>

