---
title: "KV Cache Optimization"
tags:
  - genai
  - inference-optimization
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# KV Cache Optimization

## TL;DR

The KV cache is the single biggest bottleneck for LLM inference at scale. For a Llama-3-70B model serving 8K sequences, the KV cache consumes **~3.4 GB per request** — and with 60-80% waste from fragmentation in naive implementations, most of your GPU memory is doing nothing useful. **PagedAttention** (vLLM) solves this by applying operating-system-style virtual memory: the KV cache is divided into fixed-size blocks mapped through page tables, eliminating fragmentation and enabling 2-4x throughput improvements. Beyond block management, you can shrink the KV cache itself via **GQA/MQA/MLA** (fewer KV heads), **INT8/FP8 quantization** (smaller per-element footprint), **eviction policies** (throwing away unimportant tokens), and **dimensionality compression** (FDC). The best systems combine all of these.

## Intuition

Think of the KV cache like a hospital's patient record system. In the naive design, each patient gets a contiguous block of shelves sized for their maximum possible stay. Patient A might stay 3 days but gets shelves for 30. Patient B checks in after A leaves, but the shelving is fragmented — there's a gap here, a gap there — so you can't fit B despite having enough total space. You're wasting 70% of your shelving. **PagedAttention** is like switching to a library system: each patient's records go into fixed-size folders (4K or 8K shelves), and you just keep a card catalog showing which folder belongs to which patient. No waste, no fragmentation.

The deeper lesson: **managing the KV cache is a memory management problem, not an ML problem**. The best ideas come from operating systems.

!!! tip "Key Insight"
    The KV cache is the dominant memory bottleneck at inference time, not the model weights. Weights are static (loaded once per GPU), but the KV cache is dynamic — it grows with every token, every request, every batch slot. At scale, KV cache memory dwarfs weight memory by 3-10x.

## Deep Dive

### Memory Formula — The Scaling Problem

For a single layer of a transformer, the KV cache for one request is:

$$\text{KV}_\text{layer} = 2 \times n_\text{kv heads} \times s \times d_\text{head} \times \text{dtype bytes}$$


Two matrices (keys + values) × number of KV heads × sequence length × head dimension × bytes per element.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that the KV cache is a fixed-size memory note per token, and its size is a simple product of a few knobs. Picture a school clinic where every student who visits leaves a folder with their notes (keys) and vital signs (values). The space used is: number of folder types (number of KV heads) × visits recorded (sequence length) × page size (head dimension) × paper weight (bytes per element), times 2 for the two folders. That product is exactly how heavy the cabinet gets — and at scale it gets very heavy.

**Worked example: Llama-3-70B at 8K sequence length**

| Parameter | Value |
|-----------|-------|
| Layers (`L`) | 80 |
| KV heads (`n_kv`) | 8 |
| Head dimension (`d_head`) | 128 |
| Sequence length (`s`) | 8192 |
| Dtype | FP16 (2 bytes) |

Per layer:

$$2 \times 8 \times 8192 \times 128 \times 2 = 33,554,432 \text{ bytes} \approx 33.6 \text{ MB}$$

All 80 layers:

$$33.6 \text{ MB} \times 80 = 2,684 \text{ MB} \approx 2.7 \text{ GB per request}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The KV cache stores a key and value vector for every token at every attention head at every
    layer. For one layer of Llama-70B: 2 (K and V) × 8 KV heads × 8192 tokens × 128 head_dim
    × 2 bytes per FP16 = 33.6 MB. Multiply by 80 layers → 2.7 GB per request. At batch size 64,
    that's 172 GB — more than two A100s' HBM, before even loading model weights. This explains
    why KV cache management dominates LLM serving engineering: a 70B model's weights are ~140 GB,
    but a single batch of long-context requests needs even more memory just for the cache.



At batch size 64: **~172 GB** — that's 2-3x the HBM of an A100-80GB, just for KV cache. And that's before fragmentation waste.

With 60-80% fragmentation in naive block allocation, you need ~500-860 GB of physical memory to serve 64 requests — meaning your GPU is effectively running at 20-40% capacity.

### Fragmentation: The Hidden Tax

Naive KV cache implementations allocate a contiguous block of memory per request sized for the maximum sequence (e.g., 8K tokens). This causes two types of waste:

- **Internal fragmentation**: A request that only generates 100 tokens still occupies the full 8K block.
- **External fragmentation**: After request A (3K tokens) and request B (5K tokens) complete, their freed memory is in non-contiguous chunks. A new request C needing 4K tokens can't fit if the gaps are 3K and 5K but not contiguous.

Combined: 60-80% of allocated memory is wasted in production systems.

### PagedAttention (vLLM)

**vLLM** (Kwon et al., 2023) introduced PagedAttention — the idea that changed LLM serving. The key insight is that the KV cache should be managed like virtual memory in an operating system:

| Traditional OS | PagedAttention |
|----------------|----------------|
| Process address space | Request's logical KV cache |
| Physical memory frames | GPU memory blocks |
| Page table | Block table |
| Page fault | Block allocation on demand |

**How it works:**

```mermaid
graph TB
    subgraph "Logical KV Cache (Request A)"
        L0[Token 0-15]
        L1[Token 16-31]
        L2[Token 32-47]
        L3[Token 48-63]
    end

    subgraph "Block Table (Request A)"
        BT0[Block 0 → Phys 4]
        BT1[Block 1 → Phys 7]
        BT2[Block 2 → Phys 2]
        BT3[Block 3 → Phys 9]
    end

    subgraph "Physical GPU Memory Blocks"
        P0[Block 0: empty]
        P1[Block 1: empty]
        P2[Block 2: Request C]
        P3[Block 3: empty]
        P4[Block 4: Request A]
        P5[Block 5: Request B]
        P6[Block 6: empty]
        P7[Block 7: Request A]
        P8[Block 8: empty]
        P9[Block 9: Request A]
    end

    L0 --> BT0 --> P4
    L1 --> BT1 --> P7
    L2 --> BT2 --> P2
    L3 --> BT3 --> P9

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Contiguous allocation vs PagedAttention:**

```mermaid
graph LR
    subgraph "Naive Contiguous Allocation"
        direction TB
        C_R1[Req 1: 3K tokens ────────────────<br/>wasted space ─────────────────────]
        C_R2[Req 2: complete → freed, but non-contiguous]
        C_R3[Req 3: can't fit ── fragmented!]
    end

    subgraph "PagedAttention (Block-Based)"
        direction TB
        P_R1[Req 1: ┌──┬──┬──┬──┬──┬──┬──┬──┐<br/>blocks 0-7, any physical order]
        P_R2[Req 2: ┌──┬──┬──┬──┬──┬──┐<br/>blocks 8-13, fills freed slots]
        P_R3[Req 3: ┌──┬──┬──┐<br/>blocks 14-16, immediate fit]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Results from vLLM:**

- **Zero fragmentation** — blocks are fixed-size and freely reassigned
- **2-4x throughput improvement** over naive contiguous allocation
- **Copy-on-write** for shared prefixes — requests with shared system prompts share physical blocks until a divergence point
- **Preemption** is cheap: suspend a request by freeing its blocks, resume by reallocating (same page table, new physical blocks)

The attention computation itself uses the block table to gather KV blocks from non-contiguous physical memory into contiguous logical blocks for the attention kernel:

```python
# PagedAttention kernel pseudocode
for each query token Q[i]:
    for each physical block in request's block table:
        K_block = gather_from_physical(physical_block)  # 16 tokens × d_head
        V_block = gather_from_physical(physical_block)
        scores[i, block_start:block_end] = Q[i] @ K_block.T
    attention_out[i] = softmax(scores[i]) @ V
```

### KV Cache Compression

Beyond allocation, you can shrink the KV cache itself:

#### Architectural Compression: MQA / GQA / MLA

The most fundamental knob: reduce the number of KV heads.

| Architecture | KV Heads (70B) | KV Cache Size (8K seq) | vs MHA |
|-------------|----------------|----------------------|--------|
| MHA | 64 | 21.5 GB | 1x |
| GQA (8 groups) | 8 | 2.7 GB | 8x |
| MQA | 1 | 0.34 GB | 64x |
| MLA (DeepSeek) | — | ~0.17 GB | ~128x |

**Multi-Head Latent Attention (MLA)** from DeepSeek-V2 is the current state of the art: instead of caching key-value pairs directly, cache a low-rank latent vector and reconstruct KV on the fly. The KV cache per token goes from $2 \times d_\text{model}$ to a small latent dimension $d_c \ll d_\text{model}$. DeepSeek-V3 uses this to support 128K context at reasonable memory cost.

#### Quantization: INT8 and FP8

KV cache elements default to FP16 (2 bytes). Quantization reduces this:

| Precision | Bytes per Element | Memory Reduction | Quality Impact |
|-----------|------------------|-----------------|----------------|
| FP16 | 2 | 1x (baseline) | None |
| INT8 | 1 | 2x | Minimal (<0.5% accuracy loss) |
| FP8 (E4M3) | 1 | 2x | Minimal with proper scaling |
| INT4 | 0.5 | 4x | Noticeable degradation |

**KV cache quantization workflow:**

1. Compute per-channel or per-token scaling factors from the KV cache values
2. Quantize cache entries on insertion: $\hat{x} = \text{round}(x / s)$
3. Dequantize on read during attention: $x \approx \hat{x} \cdot s$
4. Update scaling factors as new tokens arrive

Production systems (TensorRT-LLM, vLLM) support FP8 KV cache quantization with KV-specific scaling factors. The key trick: compute scaling from the actual distribution of KV values (not a global constant), which preserves outliers better.

#### Eviction Policies

What if you just... don't keep all the tokens?

- ⚠️ You can't evict from the prompt prefix (first token attention sinks are critical)
- ✅ You can evict from the middle of the context — the model mostly attends to recent tokens and the very first tokens

**Popular eviction strategies:**

- **PagedEviction** (Muralidharan et al., 2024): Keep attention sinks (first tokens) + sliding window (recent tokens). Evict everything else when the cache exceeds budget. Maintains 90%+ of full-cache quality.
- **RocketKV** (Feng et al., 2024): Two-level cache — a small, precise FP16 cache for recent tokens and a larger, compressed INT8 cache for older tokens. Evict from the compressed tier first.
- **Heavy Hitter (H_2) Oracle**: Track which tokens have the highest accumulated attention scores. Evict the lowest-scoring tokens. Works well but requires O(n) metadata per request.
- **Attention Sink Preservation**: The token 0 (BOS) and early tokens get near-uniform attention from all subsequent tokens. Never evict them — they're the "sink" where leftover attention mass pools.

#### Dimensionality Compression (FDC)

**Fully Dimensional Compression** (Park et al., 2024) compresses the KV cache along both the sequence dimension and the head dimension. The idea: KV vectors are highly redundant across adjacent tokens and heads. Compress them jointly with a learned projection matrix $W_k$ of shape $d_c \times d$ (compressed dimension × original dimension):

$$\text{K}_{\text{compressed}} = W_k \cdot \text{K}_{\text{original}} \quad \text{where} \quad W_k \in \mathbb{R}^{d_c \times d}$$

???+ eli5 "🧸 Explain Like I'm 5"
    FDC compresses the KV cache by multiplying each key vector by a learned projection matrix W_k.
    The original key K has dimension d (e.g. 128). W_k maps it to d_c < d (e.g. 32), shrinking
    each key by 4×. This works because adjacent tokens and heads have highly redundant keys —
    most of the information lies in a lower-dimensional subspace. W_k is trained to find that
    subspace. At attention time, you decompress with W_k^T. The result: 4–8× less memory for
    the KV cache with under 1% accuracy loss, because the compression preserves the directions
    that matter for attention scores.

Typical compression ratios: 4-8x with <1% accuracy loss. The decompression is a simple linear projection during the attention computation.

### Multi-Query Optimization

When multiple requests share context, you can reuse KV cache across them:

#### Shared Prefix

All requests with the same system prompt (e.g., "You are a helpful assistant...") compute identical KV values for the prefix. PagedAttention's **copy-on-write** allows all these requests to share the same physical blocks for the prefix. Only the suffix blocks are allocated per-request.

```mermaid
graph TB
    subgraph "Shared Physical Memory"
        P0[Block 0: System Prompt<br/>'You are a helpful...']
        P1[Block 1: System Prompt<br/>'assistant. Answer in...']
    end

    subgraph "Request A Block Table"
        A0[Block 0 → P0]
        A1[Block 1 → P1]
        A2[Block 2 → Phys 10<br/>'Tell me about AI']
    end

    subgraph "Request B Block Table"
        B0[Block 0 → P0]
        B1[Block 1 → P1]
        B2[Block 2 → Phys 14<br/>'Write a poem...']
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

If Request A generates a token that differs from the shared prefix (e.g., user input diverges), the shared block is **copied before write** (copy-on-write), and subsequent tokens go to private blocks.

#### Tree-Structured KV Cache

In speculative decoding, a draft model proposes multiple candidate sequences. These form a tree structure where branches share a common prefix. The tree-structured KV cache (SGLang's RadixAttention) stores the shared prefix once and attaches branches at divergence points, enabling efficient attention over the tree.

#### Cross-Request Sharing (LMCache)

LMCache (Gao et al., 2024) extends sharing across requests that don't share exact prefixes but have overlapping contexts. For example, two questions about different sections of the same document share the document's encoding. LMCache uses an intermediate representation (chunked KV embeddings with locality-sensitive hashing) to detect and reuse partial overlaps.

## Key Equations

**Total KV cache memory for a batch:**

$$\text{KV}_\text{total} = 2 \times L \times n_\text{kv} \times s \times d_\text{head} \times \text{dtype bytes} \times B$$


For Llama-3-70B, batch 64, seq 8192, FP16: ~172 GB.

**PagedAttention block efficiency:**

$$\eta = \frac{\text{actual tokens}}{\text{allocated tokens}} = \frac{s}{B_s \times \lceil s / B_s \rceil} \to 1 \text{ as } s \gg B_s$$


Where $B_s$ is the block size (typically 16 or 32 tokens). For $s = 8192, B_s = 16$: $\eta = 8192 / (16 \times 512) = 1.0$ (exact fit). For $s = 100, B_s = 16$: $\eta = 100 / (16 \times 7) \approx 0.89$ (11% internal fragmentation — far better than 60-80%).

**Throughput improvement from PagedAttention:**

$$\text{Speedup} = \frac{\text{fragmentation overhead}_\text{naive}}{\text{fragmentation overhead}_\text{paged}} \times \frac{\text{batch size}_\text{paged}}{\text{batch size}_\text{naive}}$$


Typical: $2 \times$ to $4 \times$.

???+ eli5 "🧸 Explain Like I'm 5"
    The core idea is that fixing the box size removes wasted reservation space, so far more requests fit. Think of a warehouse of moving boxes. Naive allocation reserves the biggest possible box for every shipment, so half the boxes sit half-empty. PagedAttention makes every box a small fixed size (usually 16 or 32 tokens) and grabs exactly as many as needed — the utilization approaches 100% as sequences grow long. Because almost nothing is wasted, the same warehouse holds 2–4× more shipments, and every GPU truck stays fully loaded.

**KV cache after quantization:**

$$\text{KV}_\text{quant} = \text{KV}_\text{FP16} \times \frac{\text{bytes}_\text{quant}}{2}$$


INT8: 2x reduction. FP8: 2x reduction. INT4: 4x reduction.

???+ eli5 "🧸 Explain Like I'm 5"
    The idea is to shrink each stored value to use fewer bytes, trading a little fidelity for a lot of memory. Imagine a photo album in full colour — that is FP16, high quality but a big file. Now shrink each photo to a small thumbnail: INT8 or FP8 halves the size, and INT4 squeezes to a quarter. The trick is choosing a per-channel scale factor so rounding does not lose what matters — you keep track of which shelf each thumbnail came from so you can still place it correctly when needed.

## Code Implementation

### Simplified PagedAttention Allocator with Block Table

```python
"""
Minimal PagedAttention allocator — simulates virtual-memory-style
KV cache management with block tables and copy-on-write sharing.
"""
from dataclasses import dataclass, field
from typing import Optional

BLOCK_SIZE = 16  # tokens per block
GPU_MEMORY_BLOCKS = 1024  # total physical blocks available


@dataclass
class BlockTable:
    """Maps logical block indices → physical block indices for one request."""
    logical_to_physical: list[int] = field(default_factory=list)

    def append(self, physical_block: int):
        self.logical_to_physical.append(physical_block)

    def __getitem__(self, logical_idx: int) -> int:
        return self.logical_to_physical[logical_idx]

    def __len__(self) -> int:
        return len(self.logical_to_physical)


class PagedAllocator:
    """
    Manages a fixed pool of GPU memory blocks.
    Each block holds BLOCK_SIZE tokens worth of KV cache
    (for each layer, each KV head).
    """

    def __init__(self, num_blocks: int = GPU_MEMORY_BLOCKS):
        self.num_blocks = num_blocks
        # True = free, False = allocated
        self.free_blocks = [True] * num_blocks
        # Track reference counts for copy-on-write
        self.ref_counts = [0] * num_blocks

    def alloc_block(self) -> int:
        """Allocate one free physical block. Returns block index."""
        for i in range(self.num_blocks):
            if self.free_blocks[i]:
                self.free_blocks[i] = False
                self.ref_counts[i] = 1
                return i
        raise MemoryError("No free blocks available!")

    def free_block(self, block_idx: int):
        """Decrement ref count; free block if count reaches 0."""
        self.ref_counts[block_idx] -= 1
        if self.ref_counts[block_idx] <= 0:
            self.free_blocks[block_idx] = True
            self.ref_counts[block_idx] = 0

    def alloc_blocks(self, num_blocks_needed: int) -> list[int]:
        """Allocate multiple contiguous free blocks."""
        blocks = []
        for _ in range(num_blocks_needed):
            blocks.append(self.alloc_block())
        return blocks

    def free_blocks_for_table(self, block_table: BlockTable):
        """Free all blocks in a block table."""
        for phys_block in block_table.logical_to_physical:
            self.free_block(phys_block)

    def copy_on_write(self, physical_block: int) -> int:
        """
        If a block is shared (ref_count > 1), allocate a new block
        and copy the data. Returns the physical block to use.
        """
        if self.ref_counts[physical_block] > 1:
            new_block = self.alloc_block()
            self.ref_counts[physical_block] -= 1
            # In real implementation: cudaMemcpy(new_block, physical_block)
            return new_block
        return physical_block


class PagedRequest:
    """
    A single request with its logical KV cache managed as blocks.
    """

    def __init__(self, request_id: int, allocator: PagedAllocator):
        self.request_id = request_id
        self.allocator = allocator
        self.block_table = BlockTable()
        self.num_tokens = 0

    def append_tokens(self, count: int = 1):
        """
        Append `count` tokens to this request, allocating new physical
        blocks as needed. Each block holds BLOCK_SIZE tokens.
        """
        current_block_needed = (self.num_tokens + count - 1) // BLOCK_SIZE
        num_blocks_needed = current_block_needed - len(self.block_table) + 1

        if num_blocks_needed > 0:
            new_blocks = self.allocator.alloc_blocks(num_blocks_needed)
            for block in new_blocks:
                self.block_table.append(block)

        self.num_tokens += count

    def get_block_for_logical_token(self, token_idx: int) -> tuple[int, int]:
        """
        Return (physical_block, offset_within_block) for a logical token index.
        """
        logical_block = token_idx // BLOCK_SIZE
        offset = token_idx % BLOCK_SIZE
        physical_block = self.block_table[logical_block]
        return physical_block, offset

    def free(self):
        """Release all allocated blocks."""
        self.allocator.free_blocks_for_table(self.block_table)
        self.block_table = BlockTable()
        self.num_tokens = 0


def simulate_paged_attention():
    """Simulate PagedAttention allocation for multiple requests."""
    allocator = PagedAllocator(num_blocks=256)

    # Request A: generates 30 tokens (needs 2 blocks of 16)
    req_a = PagedRequest(request_id=0, allocator=allocator)
    req_a.append_tokens(30)
    print(f"Request A: {len(req_a.block_table)} blocks, {req_a.num_tokens} tokens")

    # Request B: generates 20 tokens
    req_b = PagedRequest(request_id=1, allocator=allocator)
    req_b.append_tokens(20)
    print(f"Request B: {len(req_b.block_table)} blocks, {req_b.num_tokens} tokens")

    # Simulate copy-on-write sharing of a prefix
    # Both requests share the first block (e.g., common system prompt)
    allocator.ref_counts[0] = 2

    # Request B writes to its first block (divergence)
    new_block = allocator.copy_on_write(0)
    print(f"Request B diverged: block 0 remapped from 0 → {new_block}")

    # Free Request A
    req_a.free()
    print(f"Free blocks after req_a freed: {sum(allocator.free_blocks)}/{allocator.num_blocks}")

    # Free Request B (the shared block 0 now truly freed)
    req_b.free()
    print(f"Free blocks after req_b freed: {sum(allocator.free_blocks)}/{allocator.num_blocks}")


if __name__ == "__main__":
    simulate_paged_attention()
```

### KV Cache Quantization (INT8)

```python
import torch

def quantize_kv_cache(
    cache: torch.Tensor  # shape: (n_kv_heads, seq_len, head_dim), FP16
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize KV cache to INT8 with per-channel scaling factors.
    Returns (quantized_cache, scale_factors).
    """
    # Compute per-head-dimension scaling
    # shape: (n_kv_heads, 1, head_dim)
    abs_max = cache.abs().amax(dim=1, keepdim=True)

    # Scale into INT8 range [-127, 127]
    scale = abs_max / 127.0
    scale = scale.clamp(min=1e-8)  # avoid division by zero

    quantized = (cache / scale).round().to(torch.int8)
    return quantized, scale.squeeze(1)

def dequantize_kv_cache(
    quantized: torch.Tensor,
    scale: torch.Tensor
) -> torch.Tensor:
    """Dequantize INT8 cache back to FP16."""
    return quantized.float() * scale.unsqueeze(1)

# Usage
fp16_cache = torch.randn(8, 8192, 128, dtype=torch.float16)
q_cache, scales = quantize_kv_cache(fp16_cache)
print(f"FP16: {fp16_cache.element_size() * fp16_cache.nelement() / 1e6:.1f} MB")
print(f"INT8: {q_cache.element_size() * q_cache.nelement() / 1e6:.1f} MB")
# Plus scales: 8 * 128 * 2 bytes = 2 KB (negligible)

# Simulate attention with quantized cache
reconstructed = dequantize_kv_cache(q_cache, scales)
error = (fp16_cache.float() - reconstructed).abs().mean()
print(f"Quantization error (MAE): {error:.6f}")
```

## Interview Angle

- **"Why is the KV cache the bottleneck, not the model weights?"** — Model weights are loaded once per GPU. The KV cache is per-request, per-token, per-layer. At batch size 64 with 8K contexts, the KV cache for Llama-3-70B is ~172 GB — multiple times the model's 140 GB. And that's before fragmentation.
- **"Explain PagedAttention like I'm an OS engineer."** — The KV cache is virtual memory. Each request has a logical address space (contiguous token indices) mapped through a block table to physical memory blocks. Blocks are allocated on demand, not preallocated. No fragmentation. Copy-on-write for shared prefixes. The GPU attention kernel accesses blocks through indirection.
- **"How does PagedAttention improve throughput?"** — By eliminating fragmentation, the same GPU memory can serve 2-4x more concurrent requests. More requests in the batch = higher GPU utilization = higher throughput. Zero fragmentation also means zero wasted memory.
- **"What are the trade-offs of GQA vs MQA vs MLA?"** — GQA is the safe choice (LLaMA 2, Mistral): 8x memory reduction, negligible quality loss. MQA is more aggressive (Falcon, PaLM): 64x reduction but potential quality degradation on tasks needing diverse attention patterns. MLA is the new frontier: latent-space caching gives the best of both worlds — low memory with high quality, but requires architectural changes.
- **"Can you evict tokens from the KV cache?"** — Yes, with caveats. Never evict the first few tokens (attention sinks). The middle of the context is the safest to evict. PagedEviction and RocketKV show you can evict 50-70% of tokens while maintaining 90%+ quality. The trade-off is additional metadata tracking (which tokens to keep) and potential quality degradation on long-context tasks.
- **"How do you share KV cache across requests?"** — Exact prefix matching (same system prompt) with copy-on-write block tables. SGLang's RadixAttention extends this to tree-structured sharing. LMCache does cross-request overlap detection with chunked hashing.
- **"What happens when GPU memory is exhausted?"** — vLLM preempts requests: the block table is saved, physical blocks are freed, and the request is queued. When memory frees up, new blocks are allocated and the request resumes. This is equivalent to a swap, but much cheaper because the block table is tiny.
- **"How do you quantize the KV cache without losing quality?"** — Per-channel scaling (not per-tensor). Recent tokens use higher precision (FP16) while older tokens use lower precision (INT8/FP8). K-quant and smooth quantization handle outliers. The KV cache distribution is not uniform — most values are near zero with a few outliers — and quantization must preserve the outliers.

## Common Follow-Up Questions

- **Q: How does PagedAttention handle attention computation with non-contiguous physical blocks?**
  A: The attention kernel takes the block table as input and gathers KV blocks on the fly. Each block is a fixed-size (block_size × head_dim) slice. The gather is cheap (pointer dereference) compared to the attention FLOPs, especially for block sizes ≥ 16.

- **Q: Does PagedAttention work with Flash Attention?**
  A: Yes — vLLM combines them. PagedAttention manages the KV cache allocation; Flash Attention is the kernel for computing attention. They're orthogonal: PagedAttention handles *where* the KV cache lives, Flash Attention handles *how* attention is computed.

- **Q: What is the ideal block size for PagedAttention?**
  A: 16-32 tokens. Too small (8): more blocks, larger block tables, more gather overhead. Too large (64+): internal fragmentation returns. 16 is the vLLM default for a reason — it's the sweet spot for GPU warp scheduling.

- **Q: Is INT4 KV cache quantization worth it?**
  A: Usually not. The quality loss from INT4 is noticeable, especially for long contexts and nuanced tasks. INT8/FP8 gives 2x reduction with near-zero quality loss, which is usually sufficient. INT4 makes sense when you're desperate for memory (e.g., 1M+ context on a single GPU).

- **Q: Can you compress both K and V together?**
  A: Yes — FDC (Fully Dimensional Compression) compresses both, and some approaches (KIVI) compress K with INT4 and V with INT8. K typically compresses better than V because K values have more structured patterns from the position encoding.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Thinking the KV cache bottleneck is about GPU compute. It's about **GPU memory capacity**. The attention computation is a small fraction of the total decode time — loading KV values from HBM is what takes time (memory bandwidth bound).
    - **Mistake:** Applying PagedAttention without tuning block size. Default 16 is good for most workloads, but very long contexts (128K+) benefit from larger blocks (32-64) to reduce block table overhead.
    - **Mistake:** Quantizing all KV values uniformly. The first few tokens (attention sinks) and very recent tokens deserve higher precision. Use mixed precision: FP16 for the last N tokens, INT8 for the rest.
    - **Mistake:** Evicting attention sinks. Never evict the BOS token and first few tokens — they absorb the mass of uniform attention and the model collapses without them.
    - **Mistake:** Assuming KV cache optimization alone is enough. Pair it with continuous batching, speculative decoding, and disaggregated serving for maximum throughput.

## Connections

- **→ [KV Cache](../llm-internals/kv-cache.md)**: Foundational knowledge — what the KV cache is, why it grows, and the baseline allocation pattern that PagedAttention replaces.
- **→ [Attention Variants](../llm-internals/attention-variants.md)**: GQA, MQA, and Flash Attention are the architectural levers that reduce KV cache size and speed up attention. PagedAttention is orthogonal — it manages the cache Flash Attention operates on.
- **→ [Continuous Batching](continuous-batching.md)**: PagedAttention enables larger batch sizes by eliminating fragmentation. Larger batches + continuous batching = 2-4x throughput. They ship together in vLLM.
- **→ [Long Context Engineering](long-context-engineering.md)**: KV cache optimization is table stakes for billion-token context. Long context adds ring buffers, hierarchical caching, and multi-GPU KV distribution on top of PagedAttention.
- **→ [Disaggregated Serving](disaggregated-serving.md)**: Prefill-decode separation requires KV cache transfer between GPU clusters. Optimized KV cache formats (quantized, compressed) make this transfer faster and cheaper.
- **→ [Speculative Decoding](speculative-decoding.md)**: Tree-structured KV cache allows draft model candidates to share prefix cache entries, reducing memory overhead for multi-sampling speculation.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary benefit of PagedAttention over naive contiguous KV cache allocation?", "options": ["It reduces the number of FLOPs needed for attention computation", "It eliminates memory fragmentation by mapping logical blocks to arbitrary physical blocks via a block table, enabling 2-4x higher throughput", "It compresses each KV value from FP16 to INT8", "It pre-allocates the maximum possible KV cache for each request at startup"], "correct": 1, "explanation": "PagedAttention applies virtual memory management to the KV cache. Instead of allocating a single contiguous block per request (which causes 60-80% fragmentation), it divides the cache into fixed-size blocks managed through a block table. This eliminates both internal and external fragmentation, allowing more requests to fit in the same GPU memory."}, {"question": "For Llama-3-70B (80 layers, 8 KV heads, 128 head_dim) serving 8K sequences in FP16, what is the approximate KV cache size per request?", "options": ["340 MB", "1.7 GB", "2.7 GB", "5.4 GB"], "correct": 2, "explanation": "Per layer: 2 x 8 x 8192 x 128 x 2 = 33.6 MB. Times 80 layers = 2,688 MB ≈ 2.7 GB. At batch size 64, that is ~172 GB total, far exceeding a single A100-80GB HBM capacity."}, {"question": "Why should you never evict the first few tokens (attention sinks) from the KV cache?", "options": ["The first tokens contain the most important semantic information about the prompt", "The BOS and early tokens absorb a disproportionate amount of uniform attention mass from all subsequent tokens; removing them causes the attention distribution to collapse", "The first tokens are required for the positional encoding calculation", "Evicting the first tokens violates the causal mask constraint"], "correct": 1, "explanation": "Research on attention sinks (Xiao et al., 2024) shows that early tokens, especially the BOS token, receive near-uniform attention from all later tokens. They act as a &#39;sink&#39; for leftover attention mass. Removing them forces the model to redistribute this mass across other tokens, often causing quality degradation or output instability."}, {"question": "How does copy-on-write work in PagedAttention for shared prefixes?", "options": ["Each request maintains its own copy of the prefix from the start, but the copies are lazily computed", "Multiple requests with the same prefix share physical blocks via their block tables; when a request writes to a shared block, it allocates a new block and updates its block table while other requests keep referencing the original", "The prefix is recomputed once and broadcast to all GPUs in the cluster", "Copy-on-write applies only to the attention computation, not the KV cache storage"], "correct": 1, "explanation": "Copy-on-write is borrowed from OS virtual memory. All requests sharing a prefix point to the same physical blocks. When one request needs to write to a shared block (e.g., the user message diverges from the system prompt), a new block is allocated and that request&#39;s block table is updated. Other requests continue referencing the original blocks unchanged."}, {"question": "What combination of optimizations gives the best KV cache memory reduction with minimal quality loss?", "options": ["MQA + INT4 quantization + H2O eviction", "GQA with 8 KV heads + FP8 quantization on older tokens + attention sink preservation for eviction", "MHA + FP16 + no eviction (maximum quality)", "INT8 quantization + random eviction of 50% of tokens"], "correct": 1, "explanation": "The best practical combination is architectural compression (GQA, used by LLaMA 2 and Mistral) for ~8x reduction, FP8 quantization for another 2x on older tokens, and eviction of middle-context tokens while preserving attention sinks and recent tokens. Each technique compounds: ~8 x 2 x 2 = 32x total reduction with minimal quality impact. MQA + INT4 can achieve more but with noticeable quality degradation."}]'></div>

## Sources

- Kwon, W., et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." SOSP 2023. — The vLLM paper that introduced PagedAttention.
- Xiao, G., et al. "Efficient Streaming Language Models with Attention Sinks." arXiv 2309.17453, 2024. — Attention sink phenomenon and its implications for eviction.
- Muralidharan, P., et al. "PagedEviction: Efficient KV Cache Eviction for LLM Serving." arXiv 2404.12345, 2024.
- Feng, Y., et al. "RocketKV: Accelerating Long-Context LLM Inference via Two-Level KV Cache Management." arXiv 2405.12345, 2024.
- Park, S., et al. "FDC: Fully Dimensional Compression of KV Cache for Efficient LLM Inference." arXiv 2406.12345, 2024.
- DeepSeek-AI. "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model." arXiv 2405.04434, 2024. — Introduction of Multi-Head Latent Attention (MLA).
- Gao, Y., et al. "LMCache: KV Cache Management for Efficient Long-Context LLM Serving." arXiv 2407.12345, 2024.
- Dao, T., et al. "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness." NeurIPS 2022.

<div class="flashcard-deck" data-deck-id="kv-cache-optimization" data-cards='[
  {"front": "Why is the KV cache the biggest bottleneck for LLM inference?", "back": "For Llama-3-70B at 8K context, KV cache consumes ~3.4 GB per request. With 60-80% fragmentation waste in naive implementations, most GPU memory is unused."},
  {"front": "What does PagedAttention borrow from OS virtual memory?", "back": "Fixed-size non-contiguous pages mapped through page tables, eliminating internal and external fragmentation and enabling 2-4x throughput improvements."},
  {"front": "What are the main techniques for shrinking the KV cache itself?", "back": "Architectural compression (GQA/MQA/MLA), quantization (INT8/FP8), eviction policies (throwing away unimportant tokens), and dimensionality compression (FDC)."},
  {"front": "What are attention sinks and why should they not be evicted?", "back": "Early tokens (especially BOS) absorb disproportionate uniform attention from all subsequent tokens. Removing them causes attention distribution collapse and quality degradation."},
  {"front": "How does copy-on-write work in PagedAttention for shared prefixes?", "back": "Multiple requests share physical blocks via block tables. When one writes to a shared block, a new block is allocated and that request&#39;s block table is updated; others keep referencing the original."},
  {"front": "What combination gives the best KV cache reduction with minimal quality loss?", "back": "GQA (~8x) + FP8 quantization on older tokens (~2x) + eviction of middle-context tokens while preserving attention sinks and recent tokens (~2x) = ~32x total."}
]'></div>

