---
title: "Disaggregated Serving"
tags:
  - genai
  - inference-optimization
  - disaggregated-serving
  - prefill-decode
  - kv-cache-transfer
  - prefix-caching
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Disaggregated Serving

## TL;DR

LLM inference has two fundamentally different phases: **prefill** (processing the prompt — compute-bound, parallelizable) and **decode** (generating tokens one at a time — memory-bandwidth-bound, sequential). When both phases share the same GPU, they interfere: prefill saturates compute and delays in-flight decode requests (increasing inter-token latency), while decode's small-batch memory-bound work underutilizes the GPU during prefill. **Disaggregated serving** splits these phases onto separate fleets — a **prefill cluster** and a **decode cluster** — connected by a high-bandwidth KV-cache transfer mechanism. This eliminates interference, allows each fleet to be independently scaled and optimized, and enables SLO-aware routing that balances throughput and latency. The KV cache is the critical data dependency: it must be transferred from prefill nodes to decode nodes efficiently, which is where prefix caching and fast interconnects become essential.

## Intuition

Think of a restaurant kitchen. The prep cook (prefill) chops all ingredients at once — fast, parallel, heavy work. The line cook (decode) plates dishes one at a time — sequential, delicate, timing-sensitive. If they share the same station, the prep cook's bulk work blocks the line cook from plating on time. The solution: give them separate stations. The prep cook finishes mise en place, hands the bowls over, and the line cook plates without interference. The "handoff" (KV cache transfer) needs to be fast, or you lose the benefit.

## How It Works

### Prefill vs Decode: Two Different Beasts

| Aspect | Prefill | Decode |
|--------|---------|--------|
| Operation | Process entire prompt in parallel | Generate one token at a time |
| Bottleneck | **Compute-bound** (FLOPS) | **Memory-bandwidth-bound** (HBM reads) |
| Batch behavior | Large matrix multiplications | Small, memory-latency-sensitive |
| Latency metric | Time to first token (TTFT) | Inter-token latency (ITL) |
| GPU utilization | High (saturates compute) | Low (memory-bound, many idle cycles) |

When colocated, prefill's heavy compute blocks decode's time-sensitive token generation. A long prompt prefilling can stall all in-flight decode requests for hundreds of milliseconds, violating ITL SLOs.

### The Interference Problem

```mermaid
flowchart TD
    subgraph Colocated["Colocated (Traditional)"]
        R1["Request A: prefill 4K tokens"] --> GPU["Shared GPU"]
        R2["Request B: decoding token 5"] --> GPU
        GPU -->|prefill blocks decode| SLOW["B's ITL spikes to 500ms"]
    end
    subgraph Disaggregated["Disaggregated"]
        PF["Prefill Fleet\n(compute-optimized)"]
        DF["Decode Fleet\n(memory-optimized)"]
        PF -->|"KV cache transfer"| DF
        PF -->|fast TTFT| U1["Request A: first token ready"]
        DF -->|smooth ITL| U2["Request B: token 5 on time"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Disaggregated Architecture

```mermaid
flowchart LR
    Client["Client Request"] --> Router["SLO-Aware Router"]
    Router -->|"prompt tokens"| PF1["Prefill Node 1"]
    Router -->|"prompt tokens"| PF2["Prefill Node 2"]
    PF1 -->|"KV cache"| KV["KV Transfer Layer\n(NVLink / RDMA / TCP)"]
    PF2 -->|"KV cache"| KV
    KV --> DF1["Decode Node 1"]
    KV --> DF2["Decode Node 2"]
    KV --> DF3["Decode Node 3"]
    DF1 -->|"generated tokens"| Client
    DF2 -->|"generated tokens"| Client
    DF3 -->|"generated tokens"| Client

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Prefill fleet**: Optimized for compute throughput. Uses GPUs with high FLOPS (H100, A100). Can use tensor parallelism for large models. Batches multiple prompts together to maximize utilization.

**Decode fleet**: Optimized for memory bandwidth. Can use smaller batch sizes per GPU. Often uses more GPUs with model parallelism to fit the model, since individual decode requests are memory-latency-bound.

**KV transfer layer**: The critical bottleneck. Options include:
- **NVLink** (same node): ~900 GB/s, near-zero latency
- **RDMA** (cross-node): ~100-400 GB/s, sub-millisecond latency
- **TCP/IP** (cross-rack): ~10-25 GB/s, higher latency — often infeasible for large KV caches

### KV Cache Transfer Optimization

The KV cache for a single request can be large. For a 70B model with 80 layers, 64 heads, head dim 128, and 4K context length:

$$\text{KV cache size} = 2 \times 80 \times 64 \times 128 \times 4096 \times 2 \text{ bytes (FP16)} \approx 10.7 \text{ GB}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The KV cache stores a key and value vector for every token at every layer and every attention
    head. The formula multiplies: 2 (key + value) × 80 layers × 64 heads × 128 head dimension
    × 4096 context length × 2 bytes per FP16 number. Each factor is a different dimension of the
    cache cube. The result, ~10.7 GB, is what must be transferred from the prefill GPU to the
    decode GPU after processing each prompt. That's why network bandwidth between nodes is the
    bottleneck in disaggregated serving — you're shipping a small hard drive's worth of data
    per request, per prefill.

Strategies to reduce transfer cost:

1. **Prefix caching**: If the prompt shares a prefix with a previous request (e.g., system prompt), the KV cache for that prefix is already on the decode node. Only new tokens' KV states need transfer.
2. **KV compression**: Quantize KV cache to FP8 or INT4 during transfer (2-4× reduction). Decompress on the decode node.
3. **Pipeline the transfer**: Start transferring KV layers as they're computed, rather than waiting for the full prefill to complete. The decode node can begin generating as soon as the last layer's KV arrives.

### Prefix Caching Tie-In

Prefix caching stores KV caches for common prompt prefixes (system prompts, few-shot examples, RAG contexts) on decode nodes. When a new request shares a prefix:

1. The router detects the shared prefix (via hash matching)
2. The prefill node only processes the *new* tokens (suffix)
3. The partial KV cache is transferred to the decode node
4. The decode node prepends the cached prefix KV and begins decoding

This dramatically reduces both TTFT (less prefill work) and transfer cost (smaller KV payload). Systems like SGLang implement radix-tree-based prefix caching that handles arbitrary prefix overlaps.

### Scheduling Policies

| Policy | Strategy | Best For |
|--------|----------|----------|
| **TTFT-priority** | Route to prefill node with shortest queue | Latency-sensitive, short prompts |
| **ITL-priority** | Route to decode node with fewest active requests | Latency-sensitive, long generations |
| **Throughput** | Batch as many prefills as possible, decode in large batches | Cost-optimized, offline workloads |
| **SLO-aware** | Monitor TTFT/ITL distributions, dynamically balance | Production serving with mixed SLOs |

SLO-aware routing maintains a feedback loop: the router tracks p50/p99 TTFT and ITL across the fleet, and adjusts routing to keep both within target bounds. When prefill nodes are overloaded, it may shed load (return 429) or route to decode nodes with spare capacity (at the cost of interference).

### Ecosystem Status

**vLLM**: Added disaggregated prefill support via `--distributed-executor-backend`. KV cache transfer uses NCCL/RDMA. Prefix caching via automatic prefix detection.

**SGLang**: First-class disaggregated mode with `--prefill-partition` and `--decode-partition`. Radix-tree prefix caching. Supports cross-node KV transfer.

**NVIDIA TensorRT-LLM**: Disaggregated serving via MPI-based orchestration. Tight integration with NVLink/NVSwitch for fast KV transfer.

**Research systems**: Splitwise (Microsoft), DistServe (UCSD), and Mooncake (DeepSeek) explore various disaggregation strategies including prefill-decode co-location on the same node with GPU partitioning.

### Request Lifecycle in a Disaggregated System

A complete request flows through these stages:

1. **Arrival**: Client sends prompt to the router
2. **Routing**: Router selects a prefill node based on SLO policy and queue depth
3. **Prefill**: Prefill node processes the prompt, computes KV cache for all layers
4. **KV transfer**: KV cache is streamed to a decode node (can overlap with later prefill layers)
5. **Decode scheduling**: Decode node inserts the request into its continuous batching loop
6. **Decode**: Tokens are generated one at a time, streamed back to the client
7. **Completion**: KV cache is evicted from the decode node when the request finishes

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Router
    participant P as Prefill Node
    participant D as Decode Node
    C->>R: Send prompt
    R->>P: Route to prefill
    P->>P: Process prompt (compute-bound)
    P->>D: Stream KV cache
    D->>D: Insert into decode batch
    loop Token generation
        D->>C: Stream token
    end
    D->>D: Evict KV cache
```

### Chunked Prefill as a Middle Ground

Full disaggregation isn't always necessary. **Chunked prefill** is a lighter alternative that works within a colocated serving system:

- Split long prompts into chunks (e.g., 512 tokens each)
- Interleave prefill chunks with decode batches in the same GPU scheduler
- This prevents a single long prefill from blocking all in-flight decode requests

| Approach | TTFT | ITL | Complexity | Best For |
|----------|------|-----|------------|----------|
| Colocated (no chunking) | High for long prompts | High during prefill | Low | Simple workloads |
| Chunked prefill | Moderate | Low | Medium | Most production workloads |
| Full disaggregation | Low (scalable) | Low | High | High-scale, mixed workloads |

Chunked prefill is often the pragmatic first step — it captures most of the ITL benefit without the operational complexity of managing separate fleets.

### Hardware Heterogeneity

Disaggregation enables hardware heterogeneity — different GPU types for different phases:

| Phase | Ideal Hardware | Why |
|-------|---------------|-----|
| Prefill | H100 SXM (high FLOPS) | Compute-bound; needs maximum arithmetic throughput |
| Decode | H100 NVL (high memory bandwidth) | Bandwidth-bound; needs maximum HBM read speed |
| KV transfer | Nodes with NVLink/NVSwitch | Minimize transfer latency between prefill and decode |

This is a key cost advantage: you don't need the same GPU type for both phases. A cost-optimal deployment might use 2 prefill nodes (H100 SXM) feeding 8 decode nodes (cheaper, bandwidth-optimized GPUs).

## Key Equations

**Prefill FLOPS for a prompt of length $n$**:

$$\text{FLOPS}_{\text{prefill}} \approx 2 \times n \times d_{\text{model}}^2 \times L \times 3$$


where $d_{\text{model}}$ is the hidden dimension, $L$ is the number of layers, and the factor of 3 accounts for QKV projections, attention, and FFN.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that prefill does one big parallel crunch over the whole prompt, so it is limited by raw math speed. Imagine a restaurant kitchen preparing every dish at once. For a long prompt, each model layer multiplies every token's embedding through three big matrices — QKV projection, attention, FFN. That math adds up to trillions of operations for a 4K-token prompt on a 70B model — which is why prefill saturates the GPU's arithmetic units and is compute-bound.

**Decode memory bandwidth per token**:

$$\text{Bytes}_{\text{decode}} = 2 \times \text{params} \times \text{bytes per param}$$


Every parameter must be read from HBM for each decoded token (no reuse across tokens in the batch dimension — each token's computation reads the full weight matrix).

**KV cache transfer time**:

$$t_{\text{transfer}} = \frac{2 \times L \times n_{\text{heads}} \times d_{\text{head}} \times n_{\text{tokens}} \times \text{bytes}}{\text{bandwidth}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The point is that shipping the KV cache between machines takes time proportional to its raw size divided by link speed. Think of moving a library between buildings: the KV cache is the books and the interconnect is the truck. Total cargo is proportional to the number of layers × number of attention heads × head width × number of tokens × bytes per element. Divide that by the truck's speed (bandwidth) and you get the transfer time. A fat pipe (RDMA at 400 Gbps) moves the library far faster than a slow van (TCP at 10 Gbps).

**Prefill-decode interference (colocated)**:

$$\text{ITL}_{\text{colocated}} = \text{ITL}_{\text{base}} + \frac{\text{FLOPS}_{\text{prefill}}}{\text{GPU FLOPS}} \times \text{prefill duration}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


The second term is the stall time imposed on in-flight decode requests by a concurrent prefill.

**Optimal fleet ratio**:

$$\frac{N_{\text{prefill}}}{N_{\text{decode}}} \approx \frac{\text{avg prefill time}}{\text{avg decode time}} \times \frac{\text{prefill throughput}}{\text{decode throughput}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


This balances prefill and decode capacity so neither fleet becomes a bottleneck.

## Code Implementation

### Simulating Prefill vs Decode Latency

```python
import time
import torch
import torch.nn as nn

class ToyTransformerLayer(nn.Module):
    """Minimal transformer layer to demonstrate prefill vs decode."""
    def __init__(self, d_model: int = 512, n_heads: int = 8):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, kv_cache=None):
        # Self-attention
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        # FFN
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


def benchmark_prefill_vs_decode(d_model=512, n_layers=4, prompt_len=2048):
    """Compare prefill (parallel) vs decode (sequential) latency."""
    layers = [ToyTransformerLayer(d_model) for _ in range(n_layers)]
    model = nn.Sequential(*layers)

    # Prefill: process entire prompt at once
    prompt = torch.randn(1, prompt_len, d_model)
    start = time.perf_counter()
    _ = model(prompt)
    prefill_time = time.perf_counter() - start

    # Decode: generate 50 tokens one at a time
    hidden = torch.randn(1, 1, d_model)
    start = time.perf_counter()
    for _ in range(50):
        hidden = model(hidden)
    decode_time = time.perf_counter() - start

    print(f"Prefill ({prompt_len} tokens): {prefill_time*1000:.1f}ms")
    print(f"Decode (50 tokens): {decode_time*1000:.1f}ms")
    print(f"Decode per-token: {decode_time/50*1000:.2f}ms")
    print(f"Prefill throughput: {prompt_len/prefill_time:.0f} tokens/s")
    print(f"Decode throughput: {50/decode_time:.0f} tokens/s")
```

### KV Cache Size Calculator

```python
def kv_cache_size_bytes(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    bytes_per_element: int = 2,  # FP16
) -> int:
    """Calculate KV cache memory requirement in bytes."""
    # 2 for K and V
    return 2 * n_layers * n_kv_heads * head_dim * seq_len * batch_size * bytes_per_element

# Example: Llama 3 70B
size = kv_cache_size_bytes(
    n_layers=80,
    n_kv_heads=8,  # GQA
    head_dim=128,
    seq_len=4096,
    batch_size=1,
)
print(f"KV cache for 1 request, 4K context: {size / 1e9:.2f} GB")

# Transfer time at different bandwidths
for bw_gbps in [10, 100, 400, 900]:
    transfer_ms = (size * 8) / (bw_gbps * 1e9) * 1000
    print(f"  Transfer at {bw_gbps} Gbps: {transfer_ms:.1f} ms")
```

## Interview Angle

- **"Why separate prefill and decode?"** — They have fundamentally different compute profiles. Prefill is compute-bound (large matrix multiplications over the full prompt), while decode is memory-bandwidth-bound (reading all model weights for each single token). When colocated, prefill's heavy compute stalls in-flight decode requests, spiking inter-token latency. Separation eliminates this interference.
- **"Design a serving system for 100K concurrent users"** — Disaggregated prefill/decode clusters with SLO-aware routing. Prefill fleet scaled for throughput (batch prompts aggressively). Decode fleet scaled for latency (small batches, low ITL). KV cache transfer via RDMA with prefix caching for common system prompts. Autoscaling based on queue depth and SLO compliance. Rate limiting and request prioritization at the router.
- **"What's the KV cache transfer bottleneck and how do you mitigate it?"** — For a 70B model with 4K context, the KV cache is ~10 GB. At 100 Gbps RDMA, that's ~800ms transfer — comparable to the prefill itself. Mitigations: prefix caching (skip shared prefix transfer), KV quantization (FP8 halves the size), layer pipelining (transfer as layers complete), and co-locating prefill/decode on the same node when possible (NVLink at 900 GB/s).
- **"How does prefix caching interact with disaggregation?"** — Prefix caching reduces both prefill compute and KV transfer. If the decode node already has the KV cache for the system prompt (shared across requests), only the user query's KV states need to be computed and transferred. This can reduce transfer size by 50-90% for applications with long shared prompts.
- **"When would you NOT disaggregate?"** — When your workload is uniformly short prompts with short generations (e.g., classification, short Q&A). The overhead of KV transfer and the complexity of managing two fleets isn't worth it when prefill and decode latencies are both small. Also when interconnect bandwidth is limited (cross-rack TCP), KV transfer becomes the bottleneck.

## Common Mistakes

- **Ignoring KV transfer overhead**: Disaggregation only helps if KV transfer time < interference savings. If the interconnect is slow (TCP across racks), the transfer time can exceed the latency you're trying to save.
- **Over-provisioning the prefill fleet**: Prefill is bursty — a batch of prompts finishes, then there's idle time. Without enough decode capacity to absorb the KV transfers, prefill nodes sit idle. Balance the fleets based on prompt-to-generation length ratios.
- **Forgetting prefix caching**: Without prefix caching, every request transfers its full KV cache, even if 90% of the prompt (system prompt, few-shot examples) is shared. This is a massive waste of bandwidth and compute.
- **Static partitioning**: The ratio of prefill to decode load changes with traffic patterns (e.g., longer prompts at certain times). Static GPU allocation between fleets leads to underutilization. Dynamic partitioning or elastic scaling is needed.
- **Treating disaggregation as a silver bullet**: It adds operational complexity (two fleets, KV transfer networking, prefix cache management). For many workloads, good continuous batching with chunked prefill in a colocated setup is sufficient.

## Connections

- **→ [Continuous Batching](continuous-batching.md)**: Disaggregated serving and continuous batching are complementary — continuous batching manages requests within each fleet, while disaggregation separates the fleets.
- **→ [Prefix Caching](serving-frameworks.md)**: Prefix caching is a key enabler for efficient disaggregated serving, reducing KV transfer volume.
- **→ [Speculative Decoding](speculative-decoding.md)**: Speculative decoding complicates disaggregated serving — the draft model must be on the decode node, and variable acceptance rates affect scheduling.
- **→ [Cost Optimization](cost-optimization.md)**: Disaggregation enables cost-optimal fleet sizing: prefill fleets can use compute-optimized instances, decode fleets can use memory-optimized instances.
- **→ [GPU Memory Management](gpu-memory-management.md)**: KV cache sizing directly determines transfer time and memory budget on decode nodes.

## Knowledge Check

??? question "Why is prefill compute-bound while decode is memory-bandwidth-bound?"
    Prefill processes all prompt tokens in parallel — the computation involves large matrix multiplications (batch size = sequence length), which saturates GPU compute units (FLOPS). Decode generates one token at a time — the computation involves multiplying each weight matrix by a single vector, which is dominated by the time to read weights from HBM (memory bandwidth), not the arithmetic.

??? question "What is the KV cache transfer bottleneck for a 70B model with 4K context at 100 Gbps RDMA?"
    The KV cache is approximately $2 \times 80 \times 8 \times 128 \times 4096 \times 2 = 1.34$ GB (with GQA, 8 KV heads). At 100 Gbps = 12.5 GB/s, transfer takes ~107ms. For full multi-head attention (64 heads), it would be ~10.7 GB and ~856ms — which is significant. This shows why GQA and KV compression are critical for disaggregated serving.

??? question "How does chunked prefill help in a colocated serving system?"
    Chunked prefill breaks a long prompt into chunks and interleaves prefill chunks with decode batches in the same GPU. This prevents a single long prefill from monopolizing the GPU and stalling all in-flight decode requests. It's a middle ground between full colocation and full disaggregation.

??? question "Name two strategies to reduce KV cache transfer volume in disaggregated serving."
    (1) Prefix caching — detect shared prompt prefixes and only transfer the KV cache for new tokens. (2) KV quantization — compress the KV cache to FP8 or INT4 during transfer, reducing size by 2-4× with minimal quality impact. Additionally, layer pipelining (transfer layers as they complete) reduces end-to-end latency.

??? question "When is disaggregated serving NOT worth the complexity?"
    For workloads with uniformly short prompts and short generations (classification, short Q&A), the prefill and decode phases are both fast and the interference is minimal. The overhead of managing two fleets, KV transfer networking, and prefix cache coordination outweighs the latency benefits. Also infeasible when cross-node interconnect bandwidth is too low for practical KV transfer.

<div class="flashcard-deck" data-deck-id="disaggregated-serving" data-cards='[
  {"front": "What is disaggregated serving?", "back": "Splitting prefill (compute-bound) and decode (memory-bound) onto separate GPU fleets to eliminate phase interference and allow independent scaling of each fleet."},
  {"front": "Why do prefill and decode interfere when sharing the same GPU?", "back": "Prefill saturates compute and delays in-flight decode requests (increasing inter-token latency). Decode&#39;s small-batch memory-bound work underutilizes the GPU during prefill."},
  {"front": "What is the critical data dependency in disaggregated serving?", "back": "The KV cache must be transferred from prefill nodes to decode nodes efficiently. This is where prefix caching and fast interconnects become essential."},
  {"front": "How does disaggregation enable SLO-aware routing?", "back": "Each fleet can be independently optimized for its phase&#39;s bottleneck, and requests can be routed based on latency requirements and current load on each fleet."},
  {"front": "What happens to prefix caching in a disaggregated architecture?", "back": "The cached prefix must be transferred from prefill to decode cluster, or independently cached on each cluster. LMCache solves this with local decode caches and proactive transfer."},
  {"front": "How does disaggregation affect cost?", "back": "Allows matching hardware to workload: fewer, compute-optimized GPUs for prefill; many, memory-bandwidth-optimized GPUs for decode. Can reduce total cost by 30-50%."}
]'></div>

