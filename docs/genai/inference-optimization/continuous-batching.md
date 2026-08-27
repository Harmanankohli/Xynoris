---
title: Continuous Batching
tags: [batching, scheduling, inference, Orca, vLLM, prefill, decode, throughput]
last_reviewed: 2026-07
---

# Continuous Batching

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [KV-Cache](../llm-internals/kv-cache.md)
    - [Serving Frameworks](serving-frameworks.md)

Dynamically scheduling requests at the iteration level rather than the request level — the key innovation that made LLM serving 10-23x more efficient.

## TL;DR

**Static batching** waits for all requests in a batch to complete before starting new ones, wasting GPU cycles on finished sequences. **Continuous batching** (introduced by the **Orca** paper) operates at the iteration level: after each forward pass, completed sequences are removed and new requests are inserted. This eliminates padding waste and GPU idle time. **Prefill** (processing the input prompt) is compute-bound; **decode** (generating tokens autoregressively) is memory-bound. Separating these phases — **chunked prefill** and **prefill-decode disaggregation** — further optimizes throughput by running them on resources matched to their bottleneck.

## Intuition

Imagine a restaurant kitchen. **Static batching** is like waiting for every dish at a table to be ready before serving any of them, even if some dishes take 5 minutes and others take 30. The 5-minute dishes sit under a heat lamp getting cold while the kitchen wastes time.

**Continuous batching** is like a revolving kitchen: as soon as one dish is done, it goes out, and a new order takes its place on the grill. The kitchen is always full, never idle. The throughput (dishes per hour) goes up dramatically because there's no wasted capacity.

The twist: LLMs have two very different "cooking phases." Prefill (reading the recipe) is CPU-intensive — it takes a lot of work upfront. Decode (plating the dish step by step) is memory-intensive — it's slow but doesn't use much compute. Mixing them on the same GPU is like having a chef who's either overloaded or bored. Separating prefill and decode onto different resources keeps everyone busy.

## How It Works

### Static Batching

```mermaid
sequenceDiagram
    participant R1 as Request 1 (short)
    participant R2 as Request 2 (long)
    participant R3 as Request 3 (short)
    participant GPU

    GPU->>R1: Process (done at step 5)
    Note over GPU: R1 finished, but GPU idle<br/>waiting for R2 and R3
    GPU->>R2: Process (done at step 20)
    GPU->>R3: Process (done at step 8)
    Note over GPU: Batch complete.<br/>Now start next batch.
    GPU->>R4: Process next batch...
```

**Problems:**
- GPU is idle whenever a sequence finishes early (padding waste)
- All sequences in a batch must complete before new ones start
- Long sequences block short sequences from being served
- Effective throughput ≈ bottlenecked by longest sequence

### Continuous Batching (Iteration-Level Scheduling)

```mermaid
sequenceDiagram
    participant R1 as Request 1 (short)
    participant R2 as Request 2 (long)
    participant R3 as Request 3 (short)
    participant GPU

    loop Every iteration (token gen step)
        GPU->>R1: Generate token
        GPU->>R2: Generate token
        GPU->>R3: Generate token
        Note over GPU: Step 5: R1 done → remove, insert R4
        Note over GPU: Step 8: R3 done → remove, insert R5
        Note over GPU: R2 continues with new neighbors
    end
```

**Key insight:** Each forward pass processes a batch of tokens, not a batch of requests. Requests enter and leave the batch independently at each iteration.

**Implementation (Orca's scheduling loop):**

```text
while has_pending_requests():
    # Select which requests to process this iteration
    batch = scheduler.get_next_batch()

    # One forward pass for all requests in batch
    output = model.forward(batch.input_ids, batch.kv_cache)

    # Check each request independently
    for req in batch:
        if req.generated_eos or req.max_tokens:
            scheduler.complete(req)     # remove from batch
        else:
            req.kv_cache.update(output) # keep in batch

    # Insert new requests into freed slots
    scheduler.fill_batch()
```

### Prefill vs Decode

These are fundamentally different computation phases:

| Characteristic | Prefill | Decode |
|---------------|---------|--------|
| Input | Full prompt (hundreds-thousands of tokens) | Single token |
| Compute | Matrix-matrix (GEMM) | Matrix-vector (GEMV) |
| Bottleneck | **Compute-bound** | **Memory-bound** |
| Latency metric | TTFT (Time to First Token) | TBT (Time Between Tokens) |
| KV cache | Created | Read + appended |
| GPU utilization | High | Low (~5-15% on large models) |

**Why decode is memory-bound:** Each decode step loads the full KV cache from HBM to compute attention, but only does a tiny matrix-vector multiplication. The arithmetic intensity (FLOPs / bytes loaded) is very low:

$$\text{Arithmetic intensity}_{\text{decode}} = \frac{2BS \cdot d}{B \cdot S \cdot d \cdot 2 \text{ bytes}} \approx \frac{1}{\text{bytes}} \ll \text{GPU peak ratio}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The core problem is that decoding one token forces the GPU to reload everything from memory for a tiny bit of math. Picture a chef who must open the entire pantry (GPU high-bandwidth memory) to grab one ingredient, chop it once, then put it all back — and repeat for the next ingredient. That is decode: every generated token re-reads the full KV cache and weights from memory but does only a small matrix-vector multiply. The ratio of useful chopping (floating-point operations) to pantry trips (bytes loaded) is about 1–2, far under the GPU's sweet spot near 150. So decode is memory-bound: the GPU waits on the pantry door, not its knives.

This low arithmetic intensity is why decode is memory-bound — the GPU spends most of its time waiting for data, not computing.

### Chunked Prefill

When a long prompt arrives, naive prefill blocks all decode requests for potentially seconds. **Chunked prefill** splits the prompt into fixed-size chunks and interleaves them with decode iterations:

```mermaid
gantt
    title Chunked Prefill Schedule
    dateFormat X
    axisFormat %s

    section Request A (long prompt)
    Prefill chunk 1  :a1, 0, 1
    Prefill chunk 2  :a2, 2, 3
    Prefill chunk 3  :a3, 4, 5
    Decode           :a4, 6, 10

    section Request B (short, arrived mid-prefill)
    Prefill          :b1, 1, 2
    Decode           :b2, 3, 8
```

Benefits:
- Decode requests aren't starved during long prefills
- TTFT becomes proportional to chunk size, not total prompt length
- GPU utilization stays higher (compute-bound prefill fills gaps in memory-bound decode)

### Prefill-Decode Disaggregation

The most aggressive optimization: run prefill and decode on **separate GPU clusters**.

```mermaid
graph LR
    subgraph Prefill Cluster
        P1[GPU 0] 
        P2[GPU 1]
    end
    subgraph Decode Cluster
        D1[GPU 2]
        D2[GPU 3]
        D3[GPU 4]
        D4[GPU 5]
    end
    P1 -->|KV Cache Transfer| D1
    P1 -->|KV Cache Transfer| D2
    P2 -->|KV Cache Transfer| D3
    P2 -->|KV Cache Transfer| D4

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Rationale:**
- Prefill is compute-bound → use compute-optimized GPUs (H100 SXM)
- Decode is memory-bound → use memory-optimized GPUs (H200, or more GPUs with less compute each)
- Each cluster can scale independently based on traffic patterns
- Tradeoff: KV cache transfer between clusters adds latency (typically <10ms on fast interconnect)

### The Orca Paper (2022)

Orca introduced iteration-level scheduling and proved its impact:

**Key results:**
- 10-23x throughput improvement over static batching
- Sub-second P99 latency for interactive workloads
- Fair scheduling: no request is starved indefinitely

**Scheduling policies in Orca:**
- **FCFS (First Come First Served)**: Simple, predictable, may not maximize throughput
- **Shortest Job First (SJF)**: Maximize throughput by prioritizing shorter requests (but requires length prediction)
- **Virtual batch**: Group requests into virtual batches to reduce scheduling overhead

## Key Equations

**Throughput (tokens/sec):** Total tokens produced divided by iteration time — summed across all active requests in the batch:

$$\text{Throughput} = \frac{\sum_{i=1}^{B} \text{tokens}_i}{\text{time per iteration}}$$


With continuous batching, $B$ (batch size) is dynamic and fills available GPU memory.

**Static batching efficiency:** The fraction of compute spent on real tokens vs. padding — ratio of average to maximum sequence length in the batch:

$$\eta_{\text{static}} = \frac{\text{avg sequence length}}{\text{max sequence length in batch}} \leq 1$$


With high variance in sequence lengths, $\eta$ can be as low as 0.2-0.3.

**Time to First Token (TTFT):**

$$\text{TTFT} = \frac{P \cdot 2 \cdot \text{params}}{C_{\text{GPU}}} + \text{queueing delay}$$


where $P$ is prompt length in tokens. Chunked prefill reduces the first term by processing $P$ in chunks.

???+ eli5 "🧸 Explain Like I'm 5"
    The thing users feel first is TTFT — the wait for the very first word — and a long prompt makes that wait long. Think of it like a reader waiting for the writer to hand over the first page: the longer the prompt, the more math the GPU must finish before any output appears. On a 70B model, prefilling a 2000-token prompt can take seconds. Chunked prefill breaks that prompt into smaller slices — say 512 tokens each — and interleaves them with other requests, so no single user waits forever for their first page.

**Decode throughput (memory-bound):** The ceiling on generation speed — how fast the GPU can stream KV data from HBM to compute one attention step per layer:

$$\text{Decode tokens/sec} = \frac{\text{HBM bandwidth}}{\text{bytes loaded per token per layer} \times \text{num layers}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


For a 70B model on A100-80GB:
- Bytes per token per layer ≈ $2 \times d \times \text{bytes} \approx 16$ KB
- 80 layers × 16 KB = 1.28 MB per token
- HBM bandwidth: 2 TB/s
- Decode throughput: ~1.5M tokens/sec (single request) → batch to amortize KV cache loads

## Code Implementation

```python
# --- Minimal continuous batching scheduler (pseudocode) ---
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Request:
    prompt_tokens: list[int]
    generated_tokens: list[int] = field(default_factory=list)
    kv_cache: Optional[object] = None
    is_complete: bool = False
    max_tokens: int = 512

class ContinuousBatchScheduler:
    def __init__(self, model, max_batch_size: int = 64):
        self.model = model
        self.max_batch = max_batch_size
        self.active: list[Request] = []
        self.pending: list[Request] = []

    def add_request(self, req: Request):
        self.pending.append(req)

    def step(self):
        # Fill empty slots with pending requests
        while len(self.active) < self.max_batch and self.pending:
            req = self.pending.pop(0)
            # Prefill: process full prompt
            req.kv_cache = self.model.prefill(req.prompt_tokens)
            first_token = self.model.decode_one(req.kv_cache)
            req.generated_tokens.append(first_token)
            self.active.append(req)

        if not self.active:
            return

        # Decode step for all active requests
        batch_tokens = self.model.decode_batch(
            [r.kv_cache for r in self.active],
            [r.generated_tokens[-1] for r in self.active]
        )

        # Update each request independently
        still_active = []
        for req, token in zip(self.active, batch_tokens):
            req.generated_tokens.append(token)
            if token == self.model.eos_token or len(req.generated_tokens) >= req.max_tokens:
                req.is_complete = True
                # Yield completed request
            else:
                still_active.append(req)
        self.active = still_active

# --- Chunked Prefill (conceptual) ---
def chunked_prefill(model, prompt_tokens, chunk_size=512):
    kv_cache = None
    for i in range(0, len(prompt_tokens), chunk_size):
        chunk = prompt_tokens[i : i + chunk_size]
        kv_cache = model.prefill_chunk(chunk, existing_kv=kv_cache)
        # Could interleave decode steps here for active requests
    return kv_cache

# --- vLLM continuous batching (actual API) ---
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-3-8B-Instruct",
    max_num_seqs=64,          # max batch size
    enable_chunked_prefill=True,
    max_num_batched_tokens=8192,  # chunk budget per iteration
)

# Requests are automatically batched continuously
outputs = llm.generate(
    prompts=["What is ML?", "Explain quantum computing.", ...],
    sampling_params=SamplingParams(temperature=0.7, max_tokens=256)
)
```

## Interview Angle

**What interviewers ask:**
- "What problem does continuous batching solve?" — Static batching wastes GPU cycles on padding and idle time. Continuous batching dynamically fills the batch at each iteration, achieving 10-23x throughput improvement.
- "Why is decode memory-bound while prefill is compute-bound?" — Prefill processes many tokens in parallel (matrix-matrix multiply), saturating compute. Decode processes one token at a time (matrix-vector multiply), which is bottlenecked by loading the KV cache and weights from HBM.
- "What is chunked prefill and why does it matter?" — Splitting long prompts into chunks and interleaving with decode. Prevents long prefills from starving decode requests, improving P99 latency and overall throughput.
- "Explain prefill-decode disaggregation" — Running prefill on compute-optimized hardware and decode on memory-optimized hardware. Enables independent scaling and better resource utilization, at the cost of KV cache transfer latency.

**What they look for:**
- Clear distinction between prefill and decode characteristics
- Understanding that batching strategy is the #1 lever for serving throughput
- Ability to reason about scheduling tradeoffs (fairness vs throughput)

## Common Follow-Up Questions

1. **How does continuous batching interact with KV cache?**

   Each request maintains its own KV cache. When a request enters the batch, its KV cache is allocated. When it leaves, the cache is freed. vLLM's PagedAttention manages this efficiently.
2. **Can you batch requests with different sampling parameters?**

   Yes. Temperature, top-p, and top-k are applied per-request after the forward pass. The forward pass is parameter-agnostic.
3. **What about prefix caching?**

   If multiple requests share a prefix (e.g., system prompt), the KV cache for the shared prefix can be computed once and reused. This is a prefill optimization that works naturally with continuous batching.
4. **How do you prevent starvation of long requests?**

   Use priority scheduling with aging. Requests that wait too long get priority. Or cap the number of decode iterations a request can monopolize before yielding.

## Common Mistakes

- **Confusing batching with parallelism**: Batching improves GPU utilization by running multiple requests through the same model copy. Parallelism splits a model across GPUs. They're orthogonal — you use both.
- **Ignoring queueing theory**: With continuous batching, requests arrive stochastically. If arrival rate > service rate, latency grows unboundedly. Set `max_batch_size` based on GPU memory, not just throughput targets.
- **Not separating prefill and decode metrics**: TTFT and TBT have different optimization strategies. A system with great TBT but terrible TTFT (or vice versa) is poorly configured.
- **Setting chunk size too small for chunked prefill**: Very small chunks add scheduling overhead and reduce GPU utilization. Typical chunk sizes are 512-2048 tokens.
- **Assuming disaggregation always helps**: The KV cache transfer between prefill and decode clusters adds latency. For short prompts, the transfer cost may exceed the resource-matching benefit.

## Connections

- **[Serving Frameworks](serving-frameworks.md)**: vLLM pioneered PagedAttention + continuous batching. TGI, SGLang, and TensorRT-LLM all implement variants. Framework choice determines which batching features are available.
- **[GPU Memory Management](gpu-memory-management.md)**: Batch size is limited by KV cache memory. Understanding memory anatomy determines the maximum batch size and thus throughput.
- **[Quantization](quantization.md)**: Quantization reduces per-request memory, allowing larger batch sizes and higher throughput.
- **[Model Parallelism](model-parallelism.md)**: TP degree affects the effective batch size per GPU. PP constrains how micro-batches flow through pipeline stages.
- **[Speculative Decoding](speculative-decoding.md)** — Uses a small draft model to propose tokens that the target model verifies in a single batched forward pass, reducing decode iterations.
- **[Disaggregated Serving](disaggregated-serving.md)** — Splits prefill and decode onto separate GPU clusters; pairs with continuous batching for optimal resource utilization.
- **[KV Cache Optimization](kv-cache-optimization.md)** — PagedAttention and continuous batching are deeply connected; both were pioneered in vLLM and together enable 2-4× throughput improvement.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What problem does continuous batching solve compared to static batching?", "options": ["Static batching uses more GPU memory than continuous batching", "Static batching waits for all requests in a batch to complete before starting new ones, wasting GPU cycles on finished sequences while continuous batching swaps requests at each iteration", "Continuous batching eliminates the need for KV-cache management", "Static batching cannot handle variable-length inputs at all"], "correct": 1, "explanation": "In static batching, once a sequence finishes (hits EOS or max tokens), its GPU slot sits idle until the entire batch completes. Continuous batching (from the Orca paper) removes completed sequences and inserts new requests after each forward pass, achieving 10-23x throughput improvement by keeping GPU utilization high."}, {"question": "Why is the decode phase memory-bound while prefill is compute-bound?", "options": ["Decode uses larger batch sizes than prefill", "Decode processes one token at a time (matrix-vector multiply) and must load the full KV-cache from HBM, while prefill processes many tokens in parallel (matrix-matrix multiply) that saturates compute", "Decode requires more attention heads than prefill", "Prefill skips the attention computation entirely"], "correct": 1, "explanation": "Prefill processes all prompt tokens simultaneously as a matrix multiplication (GEMM), saturating GPU compute units. Decode generates one token at a time as a matrix-vector product (GEMV), which is tiny compute but requires loading the entire KV-cache and model weights from HBM. The arithmetic intensity is very low, making it memory-bandwidth bound."}, {"question": "What is chunked prefill and why does it matter?", "options": ["Splitting the model into chunks for pipeline parallelism during prefill", "Splitting long prompts into fixed-size chunks and interleaving them with decode iterations to prevent long prefills from starving decode requests", "Processing the prompt in chunks to reduce activation memory during prefill", "Caching prompt chunks for prefix reuse across requests"], "correct": 1, "explanation": "When a long prompt arrives, naive prefill blocks all active decode requests for potentially seconds. Chunked prefill splits the prompt into chunks (typically 512-2048 tokens) and interleaves prefill chunks with decode iterations, maintaining low TBT for decode requests and keeping GPU utilization high."}, {"question": "What is the primary tradeoff of prefill-decode disaggregation?", "options": ["It requires twice as many GPUs as standard serving", "It reduces model quality due to KV-cache precision loss during transfer", "KV-cache transfer between prefill and decode clusters adds latency, but enables independent scaling and hardware matching for each phase", "It eliminates the ability to use continuous batching"], "correct": 2, "explanation": "Disaggregation runs prefill on compute-optimized GPUs and decode on memory-optimized GPUs, enabling independent scaling. The cost is KV-cache transfer between clusters (typically <10ms on fast interconnect). For short prompts, this transfer cost may exceed the resource-matching benefit."}, {"question": "In continuous batching, what determines when a request leaves the batch?", "options": ["When the batch reaches its maximum size limit", "When the request generates an EOS token or reaches its max_tokens limit, checked independently after each forward pass", "When a higher-priority request arrives in the queue", "When the KV-cache for that request exceeds a memory threshold"], "correct": 1, "explanation": "Each request is evaluated independently after every iteration. If it has generated an EOS token or reached its configured max_tokens limit, it is removed from the batch and its KV-cache is freed. New requests from the pending queue fill the freed slots at the start of the next iteration."}]'></div>

<div class="flashcard-deck" data-deck-id="continuous-batching" data-cards='[
  {"front": "What is continuous batching and how does it differ from static batching?", "back": "Static batching waits for all requests to finish. Continuous batching operates per-iteration: completed sequences are removed and new ones inserted after each forward pass, eliminating GPU idle time."},
  {"front": "Why is prefill compute-bound while decode is memory-bound?", "back": "Prefill processes many tokens in parallel (matrix-matrix multiply, high arithmetic intensity). Decode generates one token at a time (memory-bandwidth-bound, loading KV cache for minimal compute)."},
  {"front": "What is chunked prefill?", "back": "A technique that splits a long prompt into smaller chunks, processing each independently to prevent long prefills from blocking decode iterations in continuous batching."},
  {"front": "What is prefill-decode disaggregation?", "back": "Running prefill and decode on separate GPU fleets matched to their bottleneck: compute-optimized for prefill, memory-bandwidth-optimized for decode, eliminating interference."},
  {"front": "What paper introduced continuous batching?", "back": "The Orca paper introduced iteration-level scheduling for LLM inference, enabling continuous batching as we know it."},
  {"front": "How does continuous batching improve GPU utilization?", "back": "By filling empty compute slots from finished sequences with new requests, ensuring GPU compute cores are always busy processing tokens from active sequences."}
]'></div>

