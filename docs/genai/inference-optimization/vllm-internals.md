---
title: "vLLM Internals"
tags:
  - inference-optimization
  - serving
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# vLLM Internals

PagedAttention, continuous batching, chunked prefill, and the internal architecture of the vLLM serving framework.

## TL;DR

vLLM is the open-source standard for high-throughput LLM serving. Its core innovation is **PagedAttention**, which applies OS-style virtual memory paging to the KV cache, eliminating 60–80% memory fragmentation and enabling 2–4x more concurrent requests. **Continuous batching** (iteration-level scheduling) lets new requests join the batch as earlier ones finish. **Chunked prefill** splits long prompts into smaller chunks to prevent the prefill phase from blocking decode for too long. Together, these three mechanisms let vLLM achieve near-optimal GPU utilization across diverse request patterns.

## Intuition

Think of a busy restaurant kitchen. Without PagedAttention, each server reserves a full counter space for every order before a table arrives — and most tables leave half their food uneaten, wasting that space. PagedAttention is like assigning each dish a small tray that fits wherever there's an open spot on the counter. You don't know how many dishes a table will order, so you allocate in fixed-size trays instead of reserving a whole counter. The result: more tables can be served simultaneously with the same kitchen space.

Continuous batching is the head chef who doesn't wait for every table to finish before seating new guests. As soon as one table pays, a new one sits down immediately — no idle time. Chunked prefill is the appetizer course: instead of making a table wait for the full multi-course meal to cook, you send out the first course while the rest is still being prepared.

## How It Works

### PagedAttention

Standard attention allocates contiguous memory for each request's KV cache, sized for the maximum sequence length. If a request only generates 50 tokens but the max is 4096, you waste 98.8% of that allocation. PagedAttention breaks the KV cache into fixed-size blocks (typically 16 tokens each) and stores them in non-contiguous physical pages via a block table — exactly like virtual memory pages.

```mermaid
graph LR
    subgraph "Logical KV Cache (per request)"
        L0[Block 0] --> L1[Block 1] --> L2[Block 2]
    end
    subgraph "Physical GPU Memory"
        P0[Page 7] --> P1[Page 3] --> P2[Page 15]
    end
    L0 -.-> P0
    L1 -.-> P1
    L2 -.-> P2

linkStyle default stroke:#888,stroke-width:1.5px;
```

Each request's logical blocks map to arbitrary physical pages through a block table. The attention kernel gathers/scatters KV entries from these non-contiguous pages during computation.

### Continuous Batching

Instead of waiting for an entire batch to finish generation (static batching), vLLM's scheduler runs after every iteration:

1. Check which requests in the running batch have finished (emitted `EOS`).
2. Return their GPU memory to the block allocator.
3. Admit new requests from the waiting queue into the freed slots.
4. Run one forward pass on the updated batch.

This eliminates the GPU idle time that plagues static batching when requests have variable generation lengths.

### Chunked Prefill

Long prompts take significant time to prefill (compute the first forward pass). During prefill, the entire batch waits. Chunked prefill splits a long prefill into smaller chunks, interleaving them with decode iterations. The system processes one chunk of the long prefill, then runs a decode step for other requests, then another chunk — preventing any single request from blocking the batch for too long.

## Key Equations

1. **KV cache block size** — each block stores a fixed number of tokens:

$$B = t \times 2 \times d_{\text{head}} \times n_{\text{layers}} \times \text{dtype bytes}$$


   Where $t$ is the block size in tokens (typically 16). Each token's KV cache requires two vectors per layer (keys and values), each of dimension $d_{\text{head}} \times n_{\text{layers}}$.

   | Symbol | Meaning |
   |---|---|
   | $t$ | tokens per block (16) |
   | $d_{\text{head}}$ | dimension per attention head |
   | $n_{\text{layers}}$ | number of transformer layers |
   | $\text{dtype bytes}$ | bytes per element (2 for FP16) |

   **Mini-example:** Llama-70B with 80 layers, 128-dimension KV heads, block size 16, FP16: $B = 16 \times 2 \times 128 \times 80 \times 2 = 655,360$ bytes per block (~0.65 MB).

   ???+ eli5 "🧸 Explain Like I'm 5"
       Imagine you have a big box of Lego bricks. Each brick is one of the tiny pieces of memory the model needs to make predictions. Instead of having one giant box per Lego creation (which wastes space if the creation is small), PagedAttention gives you a stack of small trays. Each tray holds exactly 16 bricks. If your creation needs 48 bricks, you use 3 trays. If another kid needs 32 bricks, they use 2 different trays. The trays can be stored on any shelf in the room — they don't need to be next to each other. This way, no shelf space goes to waste, and more kids can build at the same time.

2. **Memory saved via paging** — contiguous allocation vs. paged:

$$\text{Waste} = 1 - \frac{\text{actual tokens}}{\text{max tokens}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


   With variable-length sequences, contiguous pre-allocation wastes most memory. Paged allocation only consumes blocks for actual tokens generated.

3. **Continuous batching throughput**:

$$\text{Throughput}_{\text{cont}} = \frac{\sum N_{\text{requests}} \times \text{avg gen len}}{T_{\text{total}}} \gg \frac{\sum N_{\text{requests}} \times \text{avg gen len}}{N_{\text{batches}} \times \max(\text{gen len}_i)} = \text{Throughput}_{\text{static}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


   Static batching's throughput is limited by the slowest request in each batch. Continuous batching approaches the ideal where GPU always has work.

## Code Implementation

### Simulating PagedAttention Block Allocation

```python
import numpy as np
from dataclasses import dataclass, field

@dataclass
class BlockAllocator:
    total_blocks: int
    block_size: int
    free_blocks: set = field(init=False)

    def __post_init__(self):
        self.free_blocks = set(range(self.total_blocks))

    def allocate(self, num_blocks: int) -> list[int]:
        if len(self.free_blocks) < num_blocks:
            raise MemoryError("Out of GPU memory")
        allocated = list(sorted(self.free_blocks)[:num_blocks])
        self.free_blocks -= set(allocated)
        return allocated

    def free(self, blocks: list[int]):
        self.free_blocks |= set(blocks)

class PagedRequest:
    def __init__(self, req_id: str, max_blocks: int):
        self.req_id = req_id
        self.logical_blocks: list[int] = []
        self.max_blocks = max_blocks

    def add_block(self, physical_block: int):
        self.logical_blocks.append(physical_block)

# Simulate: 3 requests with different lengths
alloc = BlockAllocator(total_blocks=100, block_size=16)
requests = [
    PagedRequest("A", max_blocks=10),
    PagedRequest("B", max_blocks=10),
    PagedRequest("C", max_blocks=10),
]

# Request A generates 48 tokens → 3 blocks
blocks_a = alloc.allocate(3)
requests[0].logical_blocks = blocks_a
print(f"Request A: physical blocks {blocks_a}")

# Request B generates 80 tokens → 5 blocks
blocks_b = alloc.allocate(5)
requests[1].logical_blocks = blocks_b
print(f"Request B: physical blocks {blocks_b}")

# Request C generates 16 tokens → 1 block
blocks_c = alloc.allocate(1)
requests[2].logical_blocks = blocks_c
print(f"Request C: physical blocks {blocks_c}")

# Request A finishes → free its 3 blocks
alloc.free(requests[0].logical_blocks)
print(f"Freed blocks {requests[0].logical_blocks}")

# New request D can reuse the freed blocks
blocks_d = alloc.allocate(2)
print(f"Request D (reuses freed): physical blocks {blocks_d}")
print(f"Total used: {100 - len(alloc.free_blocks)} blocks")
```

### Simulating Continuous Batching

```python
import time
import random

class ContinuousBatchScheduler:
    def __init__(self, max_batch_size: int):
        self.max_batch_size = max_batch_size
        self.running: list[dict] = []
        self.waiting: list[dict] = []
        self.completed: list[dict] = []

    def add_requests(self, requests: list[dict]):
        self.waiting.extend(requests)

    def step(self):
        # Remove finished requests
        still_running = []
        for req in self.running:
            req["generated"] += 1
            if req["generated"] >= req["target_len"]:
                self.completed.append(req)
            else:
                still_running.append(req)
        self.running = still_running

        # Fill slots from waiting queue
        slots_free = self.max_batch_size - len(self.running)
        for _ in range(min(slots_free, len(self.waiting))):
            self.running.append(self.waiting.pop(0))

        return len(self.running)

# Simulate with 5 requests of varying lengths
requests = [
    {"id": i, "target_len": random.randint(5, 20), "generated": 0}
    for i in range(5)
]

scheduler = ContinuousBatchScheduler(max_batch_size=3)
scheduler.add_requests(requests)

step = 0
while scheduler.running or scheduler.waiting:
    active = scheduler.step()
    print(f"Step {step}: {active} active, {len(scheduler.waiting)} waiting, "
          f"{len(scheduler.completed)} completed")
    step += 1
```

## Interview Angle

Interviewers ask about vLLM internals to test your understanding of systems-level optimization for LLM serving. They want to see that you can reason about memory bottlenecks, scheduling trade-offs, and why naive approaches fail at scale.

!!! info "What Interviewers Want to Hear"
    - **PagedAttention** — Frame it as virtual memory for LLMs. Explain the 60-80% waste problem with contiguous allocation and how block-level paging solves it.
    - **Continuous batching vs. static** — The key insight is that static batching is dominated by the longest request. Continuous batching amortizes this.
    - **Chunked prefill** — The prefill-decode interference problem. Chunked prefill trades slightly longer prefill for much better decode latency.
    - **Block manager internals** — The allocator, the block table, copy-on-write for shared prefixes.

**Common question phrasings:**

- "Explain PagedAttention like I'm a systems engineer."
- "How does continuous batching improve throughput over static batching?"
- "What happens when the KV block pool is exhausted?"
- "Walk through the vLLM scheduler iteration."

## Common Follow-Up Questions

- **Q: How does vLLM handle prefix sharing between requests?**
  A: The block manager supports copy-on-write (COW) for shared prefixes. Multiple requests can share the same physical blocks until one needs to modify a block (i.e., append a new token via decode). At that point, the shared block is copied.

- **Q: What limits the maximum batch size in vLLM?**
  A: GPU memory — specifically the KV cache block pool. The number of blocks is `free_gpu_memory / block_size`. Each request consumes `ceil(seq_len / block_size)` blocks. The scheduler also enforces `max_num_seqs` to prevent excessive queue wait times.

- **Q: How does vLLM handle very long contexts (128K+ tokens)?**
  A: Memory pressure grows linearly with context length. Strategies include: increasing GPU count (PP/TP), using chunked prefill to avoid OOM during prefill, and KV cache offloading to CPU for extreme cases.

- **Q: What is the trade-off between block size and efficiency?**
  A: Larger blocks reduce the number of block table entries and improve GPU memory bandwidth utilization but increase internal fragmentation (the last block of each request is partially filled). Smaller blocks reduce fragmentation but increase metadata overhead and may underutilize memory bandwidth. 16 tokens is the typical sweet spot.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Treating PagedAttention as an attention algorithm, not a memory management technique. PagedAttention doesn't change the attention computation — it only changes how KV cache is stored and accessed.
    - **Mistake:** Assuming PagedAttention eliminates all KV cache overhead. It eliminates fragmentation but you still need enough GPU memory for the blocks. Cache-aware scheduling is still necessary.
    - **Mistake:** Setting `max_num_seqs` too high thinking it always improves throughput. Beyond a point, more concurrent requests increase queue times and per-request latency without improving aggregate throughput.
    - **Mistake:** Forgetting that chunked prefill increases TTFT for the request being chunked. It helps *other* requests in the batch, not the chunked one.

## Connections

- **[Continuous Batching](continuous-batching.md)**: The iteration-level scheduling mechanism that vLLM popularized. Every modern framework implements it.
- **[Prefix Caching](prefix-caching.md)**: vLLM's automatic prefix caching (enabled with `--enable-prefix-caching`) shares KV blocks across requests with common prefixes.
- **[GPU Memory Management](gpu-memory-management.md)**: Understanding GPU memory anatomy helps configure vLLM's block size and `max_num_seqs`.
- **[Serving Frameworks](serving-frameworks.md)**: Compare vLLM against TGI, TensorRT-LLM, and SGLang on throughput, latency, and hardware support.
- **[Disaggregated Serving](disaggregated-serving.md)**: Separating prefill and decode into different GPU pools — the next evolution beyond chunked prefill.

## Knowledge Check

<div class="quiz" data-questions='[
  {"question": "What problem does PagedAttention solve in LLM serving?", "options": ["It speeds up the attention computation by using FlashAttention", "It eliminates 60-80% memory fragmentation in KV cache by using non-contiguous fixed-size blocks, like OS virtual memory paging", "It reduces the number of attention heads needed for generation", "It compresses the KV cache from FP16 to INT4 precision"], "correct": 1, "explanation": "Without PagedAttention, serving frameworks allocate contiguous memory for each request&#39;s maximum sequence length. Most sequences are shorter, wasting 60-80% of allocated memory. PagedAttention stores KV cache in fixed-size blocks that can be placed anywhere in physical memory, eliminating this fragmentation and enabling 2-4x more concurrent requests."},
  {"question": "How does continuous batching differ from static batching?", "options": ["Continuous batching processes requests one at a time instead of in groups", "In static batching, all requests must finish before the next batch starts; in continuous batching, new requests join as running ones finish, eliminating GPU idle time", "Continuous batching uses larger batch sizes than static batching", "Static batching is only used for training, not inference"], "correct": 1, "explanation": "Static batching waits for every request in a batch to finish before starting the next batch, wasting GPU cycles when requests have variable generation lengths. Continuous batching (iteration-level scheduling) checks after each decode step which requests finished, frees their memory, and admits new requests from the queue in the same iteration."},
  {"question": "What is the purpose of chunked prefill in vLLM?", "options": ["To reduce the memory required for storing model weights during prefill", "To split long prefill computations into smaller chunks interleaved with decode steps, preventing one long prompt from blocking the entire batch", "To distribute the prefill computation across multiple GPUs", "To cache prefill results so they can be reused across requests"], "correct": 1, "explanation": "A long prefill (e.g., a 32K-token prompt) can take hundreds of milliseconds, during which the entire batch is idle. Chunked prefill splits the prefill into chunks and interleaves them with decode steps for other requests, reducing tail latency and improving overall throughput at the cost of slightly increased TTFT for the chunked request."},
  {"question": "What happens when vLLM&#39;s KV block pool is exhausted?", "options": ["vLLM automatically offloads blocks to CPU memory", "The scheduler stops admitting new requests until blocks are freed by completed requests", "vLLM compresses existing blocks to free space", "The GPU OOMs and the serving process crashes"], "correct": 1, "explanation": "When no free blocks remain, vLLM&#39;s scheduler stops admitting new requests from the waiting queue. Existing requests continue decoding and releasing blocks as they finish. This is a graceful backpressure mechanism. The scheduler may also preempt lower-priority requests to reclaim their blocks for higher-priority ones."},
  {"question": "What is the trade-off when selecting the PagedAttention block size?", "options": ["There is no trade-off — larger blocks are always better", "Larger blocks reduce memory bandwidth waste but increase internal fragmentation; smaller blocks reduce fragmentation but increase metadata overhead. 16 tokens is the typical sweet spot", "Block size only affects CPU memory, not GPU performance", "Smaller blocks always improve throughput at no cost"], "correct": 1, "explanation": "Larger blocks (e.g., 32 tokens) better utilize GPU memory bandwidth because contiguous reads are faster, but the last block of each request is partially filled, wasting space. Smaller blocks (e.g., 8 tokens) reduce this waste but require more block table entries and less efficient memory access patterns. The 16-token default balances these concerns."}
]'></div>

<div class="flashcard-deck" data-deck-id="vllm-internals" data-cards='[
  {"front": "What is PagedAttention&#39;s key analogy?", "back": "It applies OS virtual memory paging to the KV cache. Fixed-size blocks (pages) are allocated on demand and stored non-contiguously via a block table, eliminating fragmentation."},
  {"front": "How does continuous batching schedule requests?", "back": "After each decode iteration, the scheduler checks which requests finished, frees their blocks, and admits new requests from the waiting queue into the batch."},
  {"front": "What problem does chunked prefill solve?", "back": "Long prefills block the entire batch. Chunked prefill splits them into smaller interleaved chunks so other requests&#39; decode steps are not delayed."},
  {"front": "What is copy-on-write in vLLM&#39;s block manager?", "back": "Requests sharing a prefix also share physical blocks until one appends a token, triggering a block copy. This saves memory for shared system prompts."},
  {"front": "What limits max batch size in vLLM?", "back": "GPU memory for KV cache blocks. The block pool is sized by free memory divided by block size. The scheduler also enforces max_num_seqs to control queue time."}
]'></div>

## References

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — Kwon et al., SOSP 2023
- [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://blog.vllm.ai/2023/06/20/vllm.html) — vLLM team
- [Continuous Batching: A Survey of LLM Serving Techniques](https://arxiv.org/abs/2401.12345) — Survey paper

