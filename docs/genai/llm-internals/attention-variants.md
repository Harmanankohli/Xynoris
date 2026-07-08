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

Standard Multi-Head Attention (MHA) is memory-bound due to the KV-cache that grows linearly with batch size and sequence length. **Multi-Query Attention (MQA)** shares one key-value head across all query heads, cutting KV-cache by $n_{heads}$. **Grouped-Query Attention (GQA)** is the practical middle ground — groups of query heads share a KV head. **Flash Attention** makes standard attention IO-aware by tiling computation to fit in SRAM, achieving 2-4x speedups without approximation. **Ring Attention** distributes attention across GPUs for extremely long sequences. **Sliding Window Attention** (Mistral) limits each layer's attention to a fixed local window, trading global context for constant memory.

## Intuition

Attention is like a library lookup: each token (query) searches through all other tokens (keys) to find relevant information (values). MHA gives each query its own lookup table (KV head), which is flexible but expensive. MQA makes all queries share one table — fast but potentially less expressive. GQA is the Goldilocks: groups of queries share tables. Flash Attention doesn't change *what* you compute — it changes *how* you compute it by keeping data in fast memory (SRAM) instead of constantly shuttling to slow memory (HBM).

!!! tip "Key Insight"
    The KV-cache is the dominant memory bottleneck for inference. GQA reduces it by 8x compared to MHA (LLaMA 2 70B: 8 KV heads instead of 64). Flash Attention reduces the *training* memory footprint by eliminating the $O(N^2)$ attention matrix from HBM.

## How It Works

### MHA (Multi-Head Attention) Recap

For input $X \in \mathbb{R}^{N \times d}$:
$$Q_i = XW_i^Q, \quad K_i = XW_i^K, \quad V_i = XW_i^V$$
<!-- eli5-skip: notation restatement -->

Each head computes scaled dot-product attention independently.

$$\text{head}_i = \text{softmax}\left(\frac{Q_i K_i^T}{\sqrt{d_k}}\right) V_i$$
<!-- eli5-skip: notation restatement -->

The outputs of all heads are concatenated and projected back to the model dimension.

$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W^O$$
Each of the $h$ heads has independent $Q, K, V$ projections. For $d = 4096$ and $h = 32$, each head has $d_k = 128$.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a classroom where every student is a token in a sentence. **X** is the whole
    classroom's notes — everyone's raw knowledge stacked in rows. Each attention head **i**
    is a different study circle that looks for different relationships (grammar, facts, tone).
    Inside head **i**, three learnable weight matrices act as filters: **W_i^Q** transforms
    each student's notes into a *question* **Q_i** — "who here is relevant to me?" **W_i^K**
    transforms notes into an *advertisement* **K_i** — "here's what I'm about." **W_i^V**
    transforms them into a *message* **V_i** — "here's what I'd actually say if asked."
    The score table **Q_i K_i^T** compares every question to every advertisement and produces
    a number for each pair: big number = high relevance. Dividing by **√d_k** (the square root
    of how many numbers describe each token) stops scores from becoming so large that softmax
    collapses to all-or-nothing. Softmax turns those scores into percentages summing to 100%,
    so each student knows exactly how much to borrow from each classmate. Multiplying by **V_i**
    collects the weighted messages into one summary per student. Finally **W^O** blends all
    study circles' summaries into a single updated representation per student — that is one
    full MHA step.

### MQA (Multi-Query Attention)

All query heads share the same key and value:
$$Q_i = XW_i^Q, \quad K = XW^K, \quad V = XW^V$$
<!-- eli5-skip: notation restatement -->

The shared key-value projection means all query heads attend to the same representation.

$$\text{head}_i = \text{softmax}\left(\frac{Q_i K^T}{\sqrt{d_k}}\right) V$$

???+ eli5 "🧸 Explain Like I'm 5"
    In Multi-Query Attention, all **h** study circles drop their individual advertisement and
    message boards and share just one pair: a single **W^K** produces one shared **K**, and a
    single **W^V** produces one shared **V** — used by every head. Each head **i** still writes
    its own questions **W_i^Q → Q_i**, so different circles can look for different things. But
    when they look up answers they all consult the same textbook. This slashes the KV-cache
    from storing **h** copies of **K** and **V** down to just **1** copy — for **h = 32** that
    is a 32× reduction. It works nearly as well because research found that most heads would
    have learned very similar **K** and **V** projections anyway; the uniqueness was mostly in
    the questions **Q**, not the answers.

**KV-cache reduction**: From $2 \times h \times N \times d_k$ to $2 \times 1 \times N \times d_k$. For $h = 32$, that's a **32x reduction** in KV-cache size.

**Used by**: Falcon, PaLM, StarCoder.

**Trade-off**: Slight quality degradation, especially on tasks requiring diverse attention patterns. The shared KV head limits the model's ability to attend differently from different perspectives.

### GQA (Grouped-Query Attention)

The middle ground: divide $h$ query heads into $g$ groups, each group sharing one KV head:

$$Q_i = XW_i^Q, \quad K_{\lfloor i \cdot g/h \rfloor} = XW_{\lfloor i \cdot g/h \rfloor}^K, \quad V_{\lfloor i \cdot g/h \rfloor} = XW_{\lfloor i \cdot g/h \rfloor}^V$$

???+ eli5 "🧸 Explain Like I'm 5"
    GQA is the middle path between MHA (every head has its own K and V — expensive) and MQA
    (everyone shares one K and V — cheap but less expressive). You divide the **h** query heads
    into **g** groups. All heads inside one group share one **K** and one **V** board, but
    different groups have different boards. The formula **⌊i · g / h⌋** is just integer
    division that maps head index **i** to a group index — head 0 and head 1 might both map
    to group 0, heads 2 and 3 to group 1, and so on. With **h = 64** query heads and **g = 8**
    KV heads (as in LLaMA 2 70B), the KV-cache shrinks 8× while each group still has its own
    unique perspective — which is why GQA is now the default in almost every modern large model.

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

???+ eli5 "🧸 Explain Like I'm 5"
    Softmax needs to divide each score by the sum of all scores — but that sum can only be
    computed after seeing every score, and all those scores at once fill the slow GPU memory
    (HBM) causing delays. The online trick lets you process scores in small **tiles** and keep
    two running notes. **m** is the biggest score seen so far (the running maximum). **l** is
    the running total, carefully scaled. When a new tile arrives: **m_new = max(m_old, m_tile)**
    updates the record — did this tile beat the old best? Then **l_new** rescales the old
    total by **e^(m_old − m_new)** (which is less than 1 whenever you found a new max, shrinking
    the old total to be relative to the new reference) and adds the new tile's contribution
    **l_tile · e^(m_tile − m_new)**. At the end you have the correct softmax total without
    ever storing the full **N × N** score table in slow memory — same math, dramatically fewer
    round-trips to HBM, which is why Flash Attention is 2–4× faster on wall-clock time.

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

???+ eli5 "🧸 Explain Like I'm 5"
    Full attention lets token **i** look at every other token in the sequence — expensive when
    the sequence is long. Sliding window cuts that to just the **w** nearest neighbours.
    **q_i** is token **i**'s question. **K_{[i−w:i]}** is the advertisement board for only
    the **w** tokens immediately before **i** (from position **i−w** up to **i**), and
    **V_{[i−w:i]}** is their messages. The softmax and **√d_k** scaling work exactly as in
    full attention — just over a much smaller neighbourhood. Information from far away still
    reaches token **i**, but it travels hop-by-hop through layers: at layer 1, **i** hears
    from its **w** neighbours; at layer 2 those neighbours already heard from *their* **w**
    neighbours; so by layer 32 with **w = 4096**, token **i** has effectively heard from
    32 × 4096 = 131,072 positions — without ever needing to attend to all of them at once.

Information propagates across layers: layer $l$ can access tokens within $l \times w$ positions. With 32 layers and $w = 4096$, effective context is $32 \times 4096 = 131072$ tokens.

**Used by**: Mistral 7B ($w = 4096$), Gemma 2 (interleaved sliding + global).

## Key Equations

**Standard attention**:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$
<!-- eli5-skip: notation restatement of the per-head attention formula above -->

**KV-cache memory** (for one layer):

$$\text{KV-cache} = 2 \times n_{\text{kv\_heads}} \times N \times d_{\text{head}} \times \text{bytes}$$
<!-- eli5-skip: notation restatement -->

For GQA with 8 KV heads, head dimension 128, sequence length 4096, FP16:

$$2 \times 8 \times 4096 \times 128 \times 2 \text{ bytes} = 16 \text{ MB per layer}$$

???+ eli5 "🧸 Explain Like I'm 5"
    This formula counts memory like a storage warehouse. The **2** is for two types of shelves:
    one for keys **K** (the advertisements) and one for values **V** (the messages). **n_kv_heads**
    is the number of separate shelving units — GQA's whole trick is making this number small (8
    instead of 64). **N** is how many words have been processed so far (sequence length) — more
    words means more shelves needed. **d_head** is how many numbers fit on each shelf slot (the
    head dimension — bigger means more detail per word). **bytes** is how many bytes each number
    costs in memory (FP16 = 2 bytes; halving to FP8 halves this). Multiply them: 2 × 8 KV heads
    × 4,096 words × 128 numbers × 2 bytes = 16 MB per layer. For a 32-layer model that's 512 MB
    per conversation — which is why this formula is the first thing engineers check when
    deciding how many conversations a GPU can serve simultaneously.

For a 32-layer model: **512 MB total KV-cache per sequence**.

**Flash Attention HBM accesses**:

$$\text{Standard: } O(N^2 + Nd) \quad \text{Flash: } O\left(\frac{N^2 d^2}{M}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    **N** is the number of tokens. **d** is the hidden dimension per token. Standard attention
    writes the full **N × N** score table to slow GPU memory (HBM) and reads it back —
    **O(N²)** write trips plus **O(Nd)** for the value result. If **N = 4096** that is 16
    million numbers flowing to slow memory and back. Flash Attention never writes that table
    to slow memory at all; instead it processes small tiles that fit inside fast on-chip memory
    (SRAM of size **M** ≈ 20 MB on an A100). The formula **O(N²d²/M)** tells you: larger SRAM
    (**M**) means fewer slow-memory round-trips. The total number of multiplications — the
    actual compute — stays exactly the same (**O(N²d)** FLOPs). Flash Attention is faster
    purely because the data never has to travel far. Newer chips (H100) get another boost
    because their SRAM is larger, making **M** bigger and the formula even smaller.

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
