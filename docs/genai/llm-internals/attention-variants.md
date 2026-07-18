---
title: "Attention Variants"
tags:
  - genai
  - llm-internals
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Attention Variants

## TL;DR

Standard attention has multiple parallel "heads" — each with its own set of stored keys and values that grow with every new token in a conversation. This KV cache becomes the dominant memory cost during inference. Modern variants reduce this: **Multi-Query Attention (MQA)** makes all heads share a single key-value store instead of each having their own — drastically cheaper but potentially less expressive. **Grouped-Query Attention (GQA)** is the middle ground: small groups of heads share a key-value store (used by LLaMA 2, Mistral). **FlashAttention** is a speed optimization that doesn't change the outputs at all — just rewrites the computation to minimize how much data gets shuffled to slow memory. **Sliding Window Attention** limits each token to attending only to nearby tokens, so memory stays constant no matter how long the sequence gets — but you lose the ability to connect very distant tokens directly.

## Intuition

Attention is like a library lookup: each token (query) searches through all other tokens (keys) to find relevant information (values). MHA gives each query its own lookup table (KV head), which is flexible but expensive. MQA makes all queries share one table — fast but potentially less expressive. GQA is the Goldilocks: groups of queries share tables. Flash Attention doesn't change *what* you compute — it changes *how* you compute it by keeping data in fast memory (SRAM) instead of constantly shuttling to slow memory (HBM).

!!! tip "Key Insight"
    The KV-cache is the dominant memory bottleneck for inference. GQA reduces it by 8x compared to MHA (LLaMA 2 70B: 8 KV heads instead of 64). Flash Attention reduces the *training* memory footprint by eliminating the $O(N^2)$ attention matrix from HBM.

## How It Works

### MHA (Multi-Head Attention) Recap

For input $X$ — a matrix of $N$ token embeddings, each of size $d$:

$$Q_i = XW_i^Q, \quad K_i = XW_i^K, \quad V_i = XW_i^V$$

<!-- eli5-skip: notation restatement -->

Each head computes scaled dot-product attention independently.

$$\text{head}_i = \text{softmax}\left(\frac{Q_i K_i^T}{\sqrt{d_k}}\right) V_i$$

<!-- eli5-skip: notation restatement -->

The outputs of all heads are concatenated and projected back to the model dimension.

$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O$$

<!-- eli5-skip: explained in prose above -->
Each of the $h$ heads has independent $Q, K, V$ projections. For $d = 4096$ and $h = 32$, each head has $d_k = 128$.

???+ eli5 "🧸 Explain Like I'm 5"
    Attention lets every word in a sentence glance at every other word and decide what to borrow from each. Picture a classroom where each student is a token. Every attention head is a different study circle looking for a different kind of relationship — grammar, facts, tone. Inside each circle, every student generates three things from their notes: a *question* ("who's relevant to me?"), an *advertisement* ("here's what I'm about"), and a *message* ("here's what I'd actually say"). The circle scores every question against every advertisement to find matches. Dividing scores by the square root of the head size prevents the scores from growing so large that softmax collapses into picking just one person — it keeps attention spread across several relevant classmates. Finally each student collects a blend of messages weighted by how relevant each classmate was. Multiple circles run in parallel, each hunting different relationships, and their results get merged at the end — that's one full multi-head attention step.

### MQA (Multi-Query Attention)

All query heads share the same key and value:

$$Q_i = XW_i^Q, \quad K = XW^K, \quad V = XW^V$$

<!-- eli5-skip: notation restatement -->

The shared key-value projection means all query heads attend to the same representation.

$$\text{head}_i = \text{softmax}\left(\frac{Q_i K^T}{\sqrt{d_k}}\right) V$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    MQA is the cheaper cousin: all study circles share a single set of advertisements and messages (one key vector and one value vector for the whole layer). Each circle still writes its own questions, so they can each hunt for different relationships — but when they look up answers, they all consult the same shared textbook. The memory payoff is huge: instead of storing a separate key-value cache per attention head, you only store one. With 32 heads, that's a 32× reduction in cache size. Quality barely drops because the diversity in attention mostly comes from asking different questions, not from having different answer sources.

**KV-cache reduction**: From $2 \times h \times N \times d_k$ to $2 \times 1 \times N \times d_k$. For $h = 32$, that's a **32x reduction** in KV-cache size.

**Used by**: Falcon, PaLM, StarCoder.

**Trade-off**: Slight quality degradation, especially on tasks requiring diverse attention patterns. The shared KV head limits the model's ability to attend differently from different perspectives.

### GQA (Grouped-Query Attention)

The middle ground: divide $h$ query heads into $g$ groups, each group sharing one KV head:

$$Q_i = XW_i^Q, \quad K_{\lfloor i \cdot g/h \rfloor} = XW_{\lfloor i \cdot g/h \rfloor}^K, \quad V_{\lfloor i \cdot g/h \rfloor} = XW_{\lfloor i \cdot g/h \rfloor}^V$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    GQA is the compromise between MHA (every circle has its own textbook — expensive) and MQA (one textbook for everyone — cheap but limited). You split the query heads into groups; heads in the same group share one key-value pair, but different groups get their own. It's like a classroom split into clusters of four desks — desks in the same cluster share reference materials, but different clusters have their own. LLaMA 2 70B uses 64 query heads but only 8 key-value heads, so four query heads share each key-value — an 8× memory saving while preserving 8 different viewpoints. That's why GQA is now the default in almost every major model.

**Common configurations**:

| Model | Query Heads | KV Heads | Groups | KV-Cache Reduction |
|-------|-------------|----------|--------|-------------------|
| LLaMA 2 7B | 32 | 32 | 32 | 1x (standard MHA) |
| LLaMA 2 70B | 64 | 8 | 8 | 8x |
| Mistral 7B | 32 | 8 | 8 | 4x |
| Qwen 2.5 72B | 64 | 8 | 8 | 8x |
| Gemma 2 27B | 32 | 16 | 16 | 2x |

### Flash Attention (IO-Aware)

Standard attention materializes the full $N \times N$ attention matrix in HBM (high-bandwidth memory), which is slow. Flash Attention tiles the computation to run entirely in SRAM (fast on-chip memory):

**Key idea**: Instead of computing $QK^T$ for all pairs at once, process blocks of $Q$ and blocks of $K, V$:

1. Divide $Q$ into blocks $Q_1, Q_2, \ldots$ of size $B_r$.
2. For each $Q$ block, iterate over $K, V$ blocks of size $B_c$.
3. Compute the partial attention for this tile in SRAM.
4. Accumulate results using the online softmax trick (maintain running max and sum).

**Online softmax trick**: For numerical stability, track the running maximum $m$ and sum $l$:

$$m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}})$$

<!-- eli5-skip: notation restatement -->

The denominator sum is updated with the appropriate exponential scaling factors.

$$l_{\text{new}} = l_{\text{old}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + l_{\text{tile}} \cdot e^{m_{\text{tile}} - m_{\text{new}}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Softmax needs to divide each score by the sum of all scores — but you can't compute that sum until you've seen every score. Normally you'd store all scores in slow GPU memory (HBM) first, then read them back for the division — an expensive round-trip. The online trick avoids this by processing small tiles and maintaining just two running notes: the highest score seen so far, and a running total that gets re-anchored whenever a new high score appears. When a new tile arrives you update both notes on the spot, then immediately compute a partial result and discard the tile. At the end you have the exact same softmax output — but you never stored the massive score table in slow memory. Flash Attention uses this trick to process attention in fast on-chip memory (SRAM), cutting slow-memory trips by 10–20×.

**Complexity**: Same $O(N^2 d)$ FLOPs, but HBM accesses drop from $O(N^2 + Nd)$ to $O(N^2 d^2 / M)$ where $M$ is SRAM size.

### Flash Attention 2 & 3

**Flash Attention 2** improvements:
- Better parallelism: parallelize over sequence length instead of batch/head dimensions.
- Reduce non-matmul FLOPs (softmax rescaling) by 50%.
- ~2x speedup over Flash Attention 1.

**Flash Attention 3** (Hopper GPUs):
- Exploits FP8 tensor cores and asynchronous execution.
- Overlaps GEMM (matrix multiply) with softmax computation.
- Targets near-peak throughput on H100 GPUs.

### Ring Attention

Distributes attention computation across multiple GPUs for very long sequences:

1. Partition the sequence across $P$ GPUs, each holding $N/P$ tokens.
2. Each GPU computes attention for its local $Q$ block against all $K, V$ blocks.
3. Pass $K, V$ blocks in a ring: GPU $i$ sends its block to GPU $i+1$ while computing with the received block from GPU $i-1$.
4. Overlap communication with computation — no idle time.

**Result**: Linear memory scaling — each GPU holds $O(N/P)$ of the KV-cache. Enables training on sequences of 1M+ tokens.

### Sliding Window Attention

Each token attends only to a fixed window of $w$ neighboring tokens:

$$\text{Attention}(q_i) = \text{softmax}\left(\frac{q_i K_{[i-w:i]}^T}{\sqrt{d_k}}\right) V_{[i-w:i]}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of letting every token look at every other token (which costs quadratic memory and time), sliding window restricts each token to only its nearest neighbors — a fixed window on each side. The attention math is identical, just applied to a smaller local crowd. The clever part is that distant information still gets through, just indirectly: at layer 1 a token hears its window of neighbors; at layer 2 those neighbors have already absorbed their own neighbors, so information has propagated further. With 32 layers and a 4,096-token window, a token effectively has access to over 130,000 positions worth of context — all without the quadratic cost of full attention.

Information propagates across layers: layer $l$ can access tokens within $l \times w$ positions. With 32 layers and $w = 4096$, effective context is $32 \times 4096 = 131072$ tokens.

**Used by**: Mistral 7B ($w = 4096$), Gemma 2 (interleaved sliding + global).

## Key Equations

**Standard attention**:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

<!-- eli5-skip: notation restatement of the per-head attention formula above -->

**KV-cache memory** (for one layer):

$$\text{KV-cache} = 2 \times n_{\text{kv heads}} \times N \times d_{\text{head}} \times \text{bytes}$$

<!-- eli5-skip: notation restatement -->

For GQA with 8 KV heads, head dimension 128, sequence length 4096, FP16:

$$2 \times 8 \times 4096 \times 128 \times 2 \text{ bytes} = 16 \text{ MB per layer}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Think of it as counting file folders in a cabinet. For each token you've processed, you need two folders per key-value group (one for keys, one for values), and each folder holds a vector of a fixed size. Multiply: number of key-value groups × tokens processed × vector size × bytes per number × 2. GQA's whole win is shrinking "number of key-value groups" from 64 to 8 — an 8× reduction in folder count. A worked example: 8 KV groups × 4,096 tokens × 128 numbers per vector × 2 bytes = 16 MB for one layer. Across 32 layers that's 512 MB per conversation — that's why GQA matters so much for serving many users at once.

For a 32-layer model: **512 MB total KV-cache per sequence**.

**Flash Attention HBM accesses**:

$$\text{Standard: } O(N^2 + Nd) \quad \text{Flash: } O\left(\frac{N^2 d^2}{M}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Standard attention writes the entire score table (one score per pair of tokens) to slow GPU memory (HBM), then reads it back for the value-weighted sum. At 4,096 tokens that's 16 million scores shuffling through a slow pipe. Flash Attention never stores that table. It works in small tiles that fit in fast on-chip memory (SRAM, about 20 MB on an A100). The key insight: a bigger on-chip cache means fewer slow round-trips. The total number of multiplications is unchanged — Flash doesn't skip any math — it's faster purely because the data never needs to travel to slow memory. Newer chips like the H100 gain even more because their larger on-chip cache allows bigger tiles and fewer trips.

where $M$ is SRAM size (~20 MB on A100).

## Code Implementation

### GQA Implementation

```python
import torch
import torch.nn as nn

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_groups = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.W_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape

        Q = self.W_q(x).view(B, N, self.n_heads, self.head_dim)
        K = self.W_k(x).view(B, N, self.n_kv_heads, self.head_dim)
        V = self.W_v(x).view(B, N, self.n_kv_heads, self.head_dim)

        # Repeat KV heads to match query heads
        K = K.repeat_interleave(self.n_groups, dim=2)
        V = V.repeat_interleave(self.n_groups, dim=2)

        # Transpose to (B, n_heads, N, head_dim)
        Q, K, V = Q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2)

        # Standard attention
        scores = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)
        attn = scores.softmax(dim=-1)
        out = (attn @ V).transpose(1, 2).reshape(B, N, -1)
        return self.W_o(out)
```

### Flash Attention with PyTorch

```python
import torch
import torch.nn.functional as F

# PyTorch 2.0+ has built-in Flash Attention
def efficient_attention(Q, K, V, is_causal=True):
    """Use PyTorch's memory-efficient attention (dispatches to Flash Attention)."""
    return F.scaled_dot_product_attention(
        Q, K, V,
        is_causal=is_causal,
        # PyTorch auto-selects: Flash Attention, memory-efficient, or math backend
    )

# Usage
B, H, N, D = 2, 32, 4096, 128
Q = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
K = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
V = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)

out = efficient_attention(Q, K, V)  # 2-4x faster, O(N) memory for attention
```

### KV-Cache for Autoregressive Generation

```python
import torch

class KVCache:
    def __init__(self, max_len: int, n_kv_heads: int, head_dim: int, device="cuda"):
        self.max_len = max_len
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        # Pre-allocate cache
        self.key_cache = torch.zeros(1, n_kv_heads, max_len, head_dim, device=device)
        self.value_cache = torch.zeros(1, n_kv_heads, max_len, head_dim, device=device)
        self.current_len = 0

    def update(self, new_k: torch.Tensor, new_v: torch.Tensor):
        """Append new KV pairs to cache."""
        seq_len = new_k.shape[2]
        self.key_cache[:, :, self.current_len:self.current_len + seq_len] = new_k
        self.value_cache[:, :, self.current_len:self.current_len + seq_len] = new_v
        self.current_len += seq_len

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached KV up to current length."""
        return (
            self.key_cache[:, :, :self.current_len],
            self.value_cache[:, :, :self.current_len],
        )

# Memory calculation
def kv_cache_memory(n_layers, n_kv_heads, head_dim, seq_len, dtype_bytes=2):
    """Calculate total KV-cache memory in bytes."""
    per_layer = 2 * n_kv_heads * seq_len * head_dim * dtype_bytes
    return n_layers * per_layer

# LLaMA 2 70B: 80 layers, 8 KV heads, 128 head_dim, 4096 seq_len
mem = kv_cache_memory(80, 8, 128, 4096)
print(f"KV-cache memory: {mem / 1e9:.2f} GB")  # ~1.34 GB per sequence
```

## Interview Angle

- **"What is GQA and why is it better than MHA?"** — GQA groups query heads to share KV heads, reducing KV-cache memory by a factor of (n_heads / n_kv_heads) with minimal quality loss. LLaMA 2 70B uses 8 KV heads instead of 64, cutting KV-cache by 8x.
- **"How does Flash Attention work?"** — It tiles the attention computation to run in SRAM instead of HBM. Uses online softmax to accumulate results across tiles. Same FLOPs, fewer memory accesses, 2-4x wall-clock speedup.
- **"MQA vs GQA vs MHA?"** — MHA is most expressive (each head has its own KV). MQA is most memory-efficient (shared KV) but loses quality. GQA is the sweet spot — 8-16 KV heads for 32-64 query heads.

## Common Follow-Up Questions

- **Q: How does GQA affect model quality compared to MHA?**
  A: Minimal. LLaMA 2 70B with GQA matches or slightly outperforms MHA variants on most benchmarks. The key insight: different query heads don't need fully independent KV perspectives — groups can share effectively.

- **Q: Does Flash Attention change the output of attention?**
  A: No — it's mathematically identical (up to floating-point ordering). The difference is purely in how memory is accessed. It's an exact algorithm, not an approximation.

- **Q: When would you choose sliding window over full attention?**
  A: When you need to handle very long sequences with limited memory. Mistral's sliding window (4096 tokens) with 32 layers gives effective context of 131K tokens while each layer's attention is constant-memory.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Thinking Flash Attention reduces FLOPs. It doesn't — it reduces HBM accesses. The total computation is identical to standard attention.
    - **Mistake:** Confusing KV-heads with query-heads in GQA. In GQA, you have many query heads (e.g., 64) but few KV heads (e.g., 8). The KV-cache size depends on KV heads, not query heads.
    - **Mistake:** Assuming MQA always degrades quality. For many practical tasks, MQA performs nearly as well as MHA while being significantly faster. The degradation is task-dependent.

## Connections

- **→ [KV-Cache](kv-cache.md)**: GQA and MQA directly reduce KV-cache size. Flash Attention optimizes the compute path. The KV-cache is the primary memory bottleneck during inference.
- **→ [Positional Encodings](positional-encodings.md)**: RoPE is applied to Q and K before attention. GQA groups affect how RoPE is applied across heads.
- **→ [Context Windows](context-windows.md)**: Sliding window and Ring Attention enable longer context by modifying the attention pattern.
- **→ [Mixture of Experts](mixture-of-experts.md)**: MoE replaces the FFN layer, not attention. But combined with GQA, it creates models that are both memory-efficient in attention (GQA) and compute-efficient in FFN (MoE).
- **→ [Attention Engineering](../inference-optimization/attention-engineering.md)**: Deep dive into FlashAttention tiling, Ring Attention, and the attention kernel engineering stack.
- **→ [Test-Time Training](test-time-training.md)**: TTT layers share architectural patterns with attention — the KV-binding formulation reveals TTT is secretly linear attention.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between GQA and MQA?", "options": ["GQA uses grouped normalization while MQA uses layer normalization", "MQA shares a single KV head across all query heads, while GQA divides query heads into groups that each share one KV head", "GQA applies attention in groups of layers while MQA applies it across all layers", "MQA is more memory-efficient than GQA but produces lower quality outputs"], "correct": 1, "explanation": "MQA takes the extreme of sharing one KV head for all query heads (maximum compression, some quality loss). GQA is the middle ground: query heads are divided into g groups, each sharing one KV head. For example, LLaMA 2 70B has 64 query heads in 8 groups, giving 8x KV-cache reduction with minimal quality impact."}, {"question": "How does Flash Attention achieve its speedup without changing the mathematical output?", "options": ["It approximates the attention matrix using low-rank decomposition", "It tiles the computation to run entirely in SRAM instead of HBM, using online softmax to accumulate results across tiles", "It skips attention computation for tokens with low attention scores", "It uses FP8 precision to double throughput"], "correct": 1, "explanation": "Flash Attention computes attention in blocks that fit in fast SRAM, avoiding the expensive round-trips to HBM for the full N×N attention matrix. The online softmax trick maintains running max and sum to correctly accumulate results across tiles. The output is mathematically identical to standard attention—only memory access patterns change."}, {"question": "Why is the KV-cache size determined by n_kv_heads rather than n_query_heads in GQA?", "options": ["The query heads share a single output projection so only KV heads matter", "Each KV head is stored independently in the cache regardless of how many query heads attend to it", "Query heads are computed on-the-fly while KV heads must be cached", "The cache stores only the final attention output, not the query projections"], "correct": 1, "explanation": "The KV-cache stores key and value tensors for each KV head. In GQA, multiple query heads share a KV head by repeating its K/V during computation, but the cache only stores one copy per KV head. So cache size = 2 × n_kv_heads × seq_len × head_dim, not n_query_heads."}, {"question": "What is the effective context length for sliding window attention with 32 layers and window size w=4096?", "options": ["4,096 tokens", "131,072 tokens", "32,768 tokens", "8,192 tokens"], "correct": 1, "explanation": "Each layer can attend to w=4096 neighboring tokens. Through layer stacking, information propagates: layer l can access tokens within l×w positions. With 32 layers: effective context = 32 × 4096 = 131,072 tokens. The trade-off is that long-range dependencies must propagate through layers rather than being directly attended to."}, {"question": "What communication pattern does Ring Attention use to distribute attention across GPUs?", "options": ["AllReduce to synchronize attention scores across all GPUs", "Each GPU passes KV blocks in a ring to the next GPU while computing with received blocks from the previous GPU, overlapping communication with computation", "Broadcasting the full KV-cache from one GPU to all others", "Point-to-point transfers of completed attention outputs to a central GPU"], "correct": 1, "explanation": "Ring Attention partitions the sequence across GPUs. Each GPU computes attention for its local Q block against all KV blocks by passing KV data around the ring. Communication and computation overlap—each GPU sends its KV block to the next GPU while simultaneously computing with the block received from the previous one."}]'></div>

<div class="flashcard-deck" data-deck-id="attention-variants" data-cards='[
  {"front": "What is the difference between MHA, MQA, and GQA?", "back": "MHA has separate KV heads per query head (most expressive, most memory). MQA shares one KV head across all query heads (most efficient, some quality loss). GQA groups query heads to share KV heads (practical middle ground)."},
  {"front": "Does Flash Attention change the mathematical output of attention?", "back": "No. Flash Attention is mathematically identical to standard attention. The speedup comes entirely from tiling computation to run in SRAM instead of HBM, reducing memory accesses."},
  {"front": "How does sliding window attention achieve constant memory per layer?", "back": "Each layer only attends to a fixed window of w neighboring tokens. Through layer stacking, effective context grows to l x w, but each layer&#39;s attention cost stays constant."},
  {"front": "How does Ring Attention distribute computation across GPUs?", "back": "It partitions the sequence across GPUs and passes KV blocks in a ring. Each GPU computes attention for its local Q block against all KV blocks, overlapping communication with computation."},
  {"front": "What is the most common mistake about Flash Attention?", "back": "Thinking it reduces FLOPs. Flash Attention reduces HBM accesses, not total computation. The same number of operations is performed, just more efficiently."},
  {"front": "In GQA, does the KV-cache size depend on n_kv_heads or n_query_heads?", "back": "It depends on n_kv_heads. The cache stores one copy per KV head regardless of how many query heads share it."}
]'></div>

