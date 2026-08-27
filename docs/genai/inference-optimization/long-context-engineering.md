---
title: "Long Context Engineering"
tags:
  - genai
  - inference-optimization
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Long Context Engineering

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Attention Engineering](attention-engineering.md) — FlashAttention, sparse patterns, Ring Attention
    - [Attention Variants](../llm-internals/attention-variants.md)
    - [KV Cache](../llm-internals/kv-cache.md)
    - [Positional Encodings](../llm-internals/positional-encodings.md)

## TL;DR

The million-token context is here. As of 2026, three major model families support it: Gemini 2.5 Pro (2M tokens), Claude Sonnet 4 (1M), and GPT-5 (512K). Making these models *useful* at long context requires solving three engineering problems: (1) **position encoding extension** — RoPE doesn't generalize beyond its training length without techniques like YaRN, NTK-aware scaling, or position interpolation, (2) **the lost-in-the-middle problem** — models systematically underweight middle positions, and (3) **KV cache infrastructure** — a 1M-token KV cache can consume 100+ GB per sequence. The practical question: when should you use long context vs RAG? The convergence thesis says these are merging into a single spectrum — Cache-Augmented Generation (CAG) preloads the entire knowledge base into the context window, blurring the line between retrieval and brute-force context.

## Intuition

Long context is like giving a student a textbook vs asking them to study specific chapters. The textbook approach (long context) is exhaustive — everything is there. But the student might get lost flipping pages (lost-in-the-middle), the textbook is heavy to carry (KV cache memory), and you need a fast way to find relevant sections (position encoding).

The engineering challenge isn't just making the context window bigger — it's making the model *use* that context effectively. A 1M-token model that performs like a 32K-token model at depth 500K isn't really a 1M-token model. Every technique in this page targets one of three bottlenecks: (1) positional encoding resolution (can the model tell position 500K from 500,001?), (2) attention fidelity (does it actually attend to relevant info in the middle?), and (3) infrastructure cost (can you serve it without burning through your GPU budget in a day).

!!! tip "Key Insight"
    The cost of long context follows a J-curve. Prompts under 32K tokens are cheap. Between 32K and 128K, the cost grows linearly (KV cache dominates). Above 128K, the cost grows superlinearly (the attention compute starts to matter even with FlashAttention, and KV cache compression becomes mandatory). The inflection point depends on your hardware, but it's always there.

## How It Works

### The Million-Token Landscape (2026)

| Model | Max Context | Year | Key Technique |
|-------|-------------|------|---------------|
| GPT-4 Turbo | 128K | 2023 | Proprietary |
| Gemini 1.5 Pro | 1M | 2024 | Ring Attention |
| Claude 3.5 Sonnet | 200K | 2024 | Proprietary |
| LLaMA 3.1 | 128K | 2024 | YaRN + PI |
| GPT-5 | 512K | 2025 | Multi-head latent attention + caching |
| Claude Sonnet 4 | 1M | 2025 | Hierarchical attention + KV compression |
| Gemini 2.5 Pro | 2M | 2026 | Ring Attention v2 + FP8 KV cache |

The jump from 128K to 1M+ isn't incremental — it's a different regime. At 128K, a single A100 can handle the attention computation (with FlashAttention) and the KV cache (~20 GB for a 70B model). At 1M, the KV cache alone is ~160 GB — you need multi-GPU for a single sequence, or aggressive compression.

**Key observation**: Every long-context model uses a combination of techniques. No single technique unlocks million-token context. It's always: efficient attention kernel + position encoding extension + KV cache compression.

### Position Encoding for Long Context

RoPE (Rotary Position Embedding) is the dominant position encoding in modern LLMs. But RoPE is trained for a specific context length. Extending it requires careful engineering.

#### Position Interpolation (PI)

The simplest approach: linearly scale positions to fit within the training range.

$$f(x) = x \cdot \frac{L_{\text{train}}}{L_{\text{target}}}$$


For a 4K-trained model extended to 128K:

$$\alpha = \frac{128000}{4096} = 31.25$$


Positions 0-128K map to 0-4K. The model never sees a position beyond its training range.

???+ eli5 "🧸 Explain Like I'm 5"
    The model's positional sense was trained on positions 0–4,096. Position Interpolation fits a longer context by dividing every position by the extension ratio — so for 128K positions, divide by 31.25, mapping 128K back down to 4K. The model already understands 0–4K, so it can still make sense of positional relationships. The downside: positions that were comfortably far apart now land nearly on top of each other. Position 128 and position 129 map to 4.1 and 4.1 — nearly identical — so the model loses fine-grained local precision.

**Problem**: Uniform compression degrades high-frequency (local) information. If two adjacent tokens at position $i$ and $i+1$ are mapped to the same or nearly-same position, the model loses local resolution. PI requires ~1000 steps of fine-tuning to recover.

#### NTK-Aware Scaling

RoPE's frequency spectrum has a specific structure: high frequencies capture local relationships, low frequencies capture long-range ones. NTK scaling preserves the high-frequency details while extending the low-frequency range.

The key parameter is the RoPE base frequency $\theta$. Increasing the base extends the effective context:

$$\theta' = \theta \cdot \alpha^{d/(d-2)}$$


where $\alpha = L_{\text{target}} / L_{\text{train}}$.

**Why it works**: High-frequency dimensions (which encode fine-grained position differences) are mostly unchanged. Low-frequency dimensions (which encode global position) get compressed less aggressively than in PI. The result: the model retains local coherence while gaining long-range coverage.

**Advantage**: Can be applied without fine-tuning (though fine-tuning helps). Many LLaMA-3 extensions use NTK scaling as the starting point.

???+ eli5 "🧸 Explain Like I'm 5"
    Think of RoPE as a set of gears spinning at different speeds. Fast gears track whether words are side-by-side (local relationships); slow gears track roughly where you are in the document (global position). NTK scaling leaves the fast gears mostly alone — so nearby words stay distinguishable — while stretching the slow gears to cover a much longer range. The result: you can extend to 128K tokens without losing the ability to tell one word from the next. Often works with minimal fine-tuning because local structure is preserved.

#### YaRN (Yet another RoPE extensioN)

YaRN is currently the most effective RoPE extension method. It combines three ideas:

1. **Frequency-dependent scaling**: High frequencies are unscaled (preserve local resolution). Low frequencies are scaled (extend range). A ramp function blends between them:

$$\text{ramp}(i) = \begin{cases} 
0 & i < d/4 \\
\frac{i - d/4}{d/2 - d/4} & d/4 \leq i \leq d/2 \\
1 & i > d/2
\end{cases}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For YaRN Yet another RoPE extensioN, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

$$\text{freq}_i' = (1 - \text{ramp}(i)) \cdot \text{freq}_i + \text{ramp}(i) \cdot \frac{\text{freq}_i}{\alpha}$$


2. **Temperature correction**: Scaling RoPE changes the entropy of the attention distribution. YaRN compensates:

$$t = 0.1 \ln(\alpha) + 1$$


The attention logits are divided by $t$:

$$\text{Attn} = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k} \cdot t}\right)$$


???+ eli5 "🧸 Explain Like I'm 5"
    Stretching position encodings to cover a longer context also flattens the attention distribution — scores become less distinct, and the model gets uncertain about which positions actually matter. A temperature correction factor compensates by slightly sharpening the distribution back. You apply it by dividing attention scores by a factor slightly above 1. Extending 8× uses a correction of about 1.21. Without this, long-extended models tend to spread attention too uniformly and miss the ability to focus sharply on relevant positions.

3. **Minimal fine-tuning**: YaRN achieves good results with as few as 400 steps of fine-tuning. The frequency blending preserves most of the model's existing behavior.

#### ALiBi (Attention with Linear Biases)

Instead of adding position information to the embeddings, ALiBi biases the attention scores directly:

$$\text{Attn}(q_i, K) = \text{softmax}\left(\frac{q_i K^T}{\sqrt{d_k}} - m \cdot (i - j)\right)$$


where $m$ is a head-specific slope.

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of encoding positions into embeddings, ALiBi just adds a penalty to attention scores that grows with how far apart two tokens are. The further the gap, the more the score is reduced — like sound fading with distance. Each attention head has its own penalty steepness: some heads are very local (steep penalty), others can attend globally (gentle penalty). The key benefit: because the penalty depends only on the distance between tokens rather than their absolute positions, ALiBi naturally extrapolates to any context length without modification.

**Key property**: ALiBi naturally extends to any context length — it's an *extrapolation* method, not an *interpolation* method. The bias is a function of *distance*, not *absolute position*. A model trained at 2K can handle 128K without any modification.

**Why not everyone uses it**: ALiBi slightly degrades performance at short contexts compared to RoPE. The inductive bias — "distant tokens are less relevant" — is useful for extrapolation but may miss long-range dependencies. Most frontier models use RoPE + extension methods rather than ALiBi.

#### Periodic RoPE

The observation: RoPE is already periodic (rotations), but the period varies by dimension. Periodic RoPE makes the periodicity explicit:

$$\text{RoPE}(x, p) = \text{rotate}(x, p \cdot \omega_k)$$


where $\omega_k$ is chosen so that the period is a specific function of the dimension index. This ensures that positions $p$ and $p + T$ map to similar (but not identical) representations, which is useful for tasks like repeated patterns in code or music.

**Current status**: Research-stage. Periodic RoPE shows promise for extending context without fine-tuning but hasn't been adopted by major model families yet.

### The Lost-in-the-Middle Problem

The canonical finding (Liu et al., 2023): when you place a key fact at different positions in a long context, model performance follows a U-shaped curve — high at the beginning, high at the end, low in the middle.

```mermaid
graph LR
    A[Position 0<br/>Best recall] --> B[Middle<br/>Worst recall] --> C[Position N<br/>Excellent recall]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Why this happens**:

1. **Recency bias in causal attention**: The last tokens attended to have the most influence. Gradients flow backward, so the loss signal for early tokens is weaker.
2. **Training data distribution**: Most training examples have key information at the beginning (instructions, system prompt) or end (recent conversation turns). The model learns to focus there.
3. **Position encoding attenuation**: Even with YaRN, position encoding resolution degrades at extreme positions. The difference between position 500,000 and 500,001 is smaller than between position 500 and 501.

**Mitigation strategies**:

| Strategy | How It Works | Effectiveness |
|----------|-------------|---------------|
| Prompt engineering | Place critical info at start or end | High, but limits flexibility |
| Context rewinding | Re-prompt with re-ordered context | Medium, increases latency |
| Attention biasing | Multiply middle-position attention scores | Medium, may distort model |
| Multi-turn retrieval | Break context into chunks, attend to each | High, but complex |
| Hierarchical attention | First pass: summarize chunks. Second pass: attend to summaries | High (used in Claude) |

**Attention sinks**: A related phenomenon — models learn to attend disproportionately to the first token (often a BOS or separator token). This creates an "attention sink" that absorbs excess attention mass. The sink effect worsens at longer contexts because the model must distribute attention across more positions, and the sink provides a convenient default.

**Practical advice**: Always put the most important information in the first or last ~10% of your context. If you have multiple documents to analyze, put the most relevant ones at the boundaries. For system prompts, keep them at the very beginning.

### Long Context vs RAG

The debate: should you dump everything into the context window, or retrieve only relevant chunks?

| Aspect | Long Context | RAG | Hybrid |
|--------|-------------|-----|--------|
| Information access | Full text available | Targeted retrieval | Both |
| Prefill latency | $O(N^2)$ (amortized with FlashAttention) | $O(\text{retrieval}) + O(\text{short prompt})$ | Depends on chunk size |
| Per-token cost | High (all tokens processed) | Low (few tokens processed) | Medium |
| Accuracy (factual recall) | ~80-90% for boundary positions, ~50-60% for middle | ~85-95% (with good retriever) | ~90-95% |
| Lost-in-the-middle | Yes | No (relevant chunks at start) | Partial |
| Scalability | Limited to context window | Scales to any corpus | Flexible |
| Simplicity | One prompt, no pipeline | Requires retriever, index, chunking | More complex |

**Cost analysis** (approximate, SotA pricing 2026):

For a 500K-token analysis task with a ~$10/M input tokens API:

- **Long context**: 500K tokens in → ~$5 per query. Prefill latency: 10-30 seconds.
- **RAG**: 5K tokens (retrieved chunks) → ~$0.05 per query. Prefill latency: <1 second + ~0.5s retrieval.
- **Hybrid**: 100K tokens (full docs + retrieved highlights) → ~$1 per query. Best accuracy.

**The convergence thesis**: Long context and RAG are converging on the same point. As context windows grow to millions of tokens, the distinction between "in context" and "retrieved" blurs. **Cache-Augmented Generation (CAG)** is the clearest example.

#### Cache-Augmented Generation (CAG)

The idea: instead of retrieving at query time, preload your entire knowledge base into the model's KV cache. Each "query" is just a short suffix appended to a pre-computed prefix.

**How it works**:

1. **Pre-compute**: Run the knowledge base through the model once. Store the KV cache for every layer.
2. **Query time**: Load the KV cache (from SSD/DRAM → GPU), append the query tokens, generate the answer.
3. **Advantage**: Zero retrieval latency. The model has access to the full knowledge base.
4. **Challenge**: KV cache size. For a 100K-token knowledge base with a 70B model, the KV cache is ~13 GB *per layer group*. With 80 layers, that's ~1 TB — too large for GPU memory.

**Real-world implementations**:

- **LMCache**: Pre-computes KV caches to CPU/SSD memory. Loads only the relevant subset to GPU at query time. Achieves 5-10× prefill speedup.
- **Google's Infini-Attention**: Compresses long-term memory into a "neural cache" that's much smaller than the full KV cache. The model attends to both the current context and the compressed memory.

**When to use CAG**: Static knowledge bases that don't change between queries. Documentation, codebases, legal documents. The pre-computation cost is amortized over thousands of queries.

### Infrastructure for Long Context

#### KV Cache Management

The KV cache is the dominant memory cost for long-context inference. A 1M-token sequence with LLaMA 3.1 405B (8 KV heads, 128 dim, 126 layers, FP16):

$$M = 2 \times 126 \times 8 \times 128 \times 10^6 \times 2 = \text{516 GB}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The KV cache formula multiplies all the ways memory is used at once: 2 (K and V tensors) ×
    126 layers × 8 KV heads (LLaMA 3.1 405B uses GQA) × 128 head dimension × 1,000,000 tokens ×
    2 bytes (FP16). Each factor represents a dimension of the tensor that must stay in GPU memory.
    At 1 million tokens the result is 516 GB — far beyond a single H100's 80 GB. This is the
    fundamental long-context problem: the KV cache grows linearly with sequence length, so very
    long contexts require either multiple GPUs, aggressive quantization, or KV eviction.

That's more than an H100 (80 GB). You need *multiple GPUs* or *aggressive compression*.

**Approaches**:

1. **KV cache quantization**: FP8 halves memory (258 GB). INT4 quarters it (129 GB). INT2 brings it to ~64 GB (fits on one H100). Quality degradation is task-dependent — retrieval tasks are more sensitive than generation.

2. **KV cache pruning/eviction**: Not all tokens are equally important. Techniques:
   - **Heavy-hitter scoring**: Track which KV positions get the highest attention scores. Keep only the top-k. (H2O, Scissorhands)
   - **Sliding window**: Only keep the last $w$ tokens in the cache. Old tokens are recomputed on demand or dropped.
   - **SnapKV**: Compress the KV cache by clustering similar KV states.

3. **PagedAttention (vLLM)**: Virtual memory paging for the KV cache. Memory is allocated in fixed-size pages (blocks), avoiding fragmentation. Enables efficient memory sharing across requests with shared prefixes.

#### Prefix Caching

When multiple requests share the same prefix (e.g., system prompt, document), you can cache the KV for the shared prefix:

```mermaid
graph LR
    subgraph "Request 1"
        A1[System Prompt] --> B1[User Query 1] --> C1[Generation 1]
    end
    subgraph "Request 2"
        A2[System Prompt] --> B2[User Query 2] --> C2[Generation 2]
    end
    A1 -.->|"Shared KV Cache"| A2

linkStyle default stroke:#888,stroke-width:1.5px;
```

**RadixAttention**: Organize cached prefixes in a radix tree (trie). New requests traverse the tree to find the longest matching prefix. Typical hit rate: 60-85% for chat applications with shared system prompts.

**LMCache**: Extends prefix caching to the CPU/SSD tier. GPUs keep only the hot cache; cold prefixes are loaded from CPU memory. Achieves 2-3× throughput improvement for long-context workloads.

#### Context Window Management

Beyond the kernel and cache, the serving stack must handle:

1. **Prefill chunking**: For very long prompts, the prefill (context encoding) phase can take 30+ seconds. Chunk the prompt and pipeline the chunks through the model, overlapping with the next chunk's load.
2. **Continuous batching with long context**: Mixing short and long context requests in the same batch creates scheduling challenges. A single 1M-token prefill can block 32 short 4K-token requests. Schedulers (Sarathi, DistServe) use chunked prefill and iteration-level scheduling to prevent long-context head-of-line blocking.
3. **Disaggregated serving**: Separate the prefill (context encoding) and decode (token generation) phases onto different GPUs. Prefill GPUs handle long contexts efficiently; decode GPUs handle the autoregressive generation. This prevents the long prefill from blocking decode throughput.

## Decision Tree: Choosing Attention Strategy + KV Cache Strategy

```mermaid
graph TD
    START[What's your use case?] --> Q1{Context length?}
    
    Q1 -->|"N < 8K"| DENSE[Standard attention<br/>No special optimization needed]
    Q1 -->|"8K < N < 32K"| FA[FlashAttention<br/>Default for this range]
    Q1 -->|"32K < N < 128K"| FA_SPARSE[FlashAttention +<br/>Sliding window or sparse pattern]
    Q1 -->|"N > 128K"| MULTI_GPU[Multi-GPU strategy needed]
    
    DENSE --> CACHE1[No special KV cache]
    FA --> CACHE2[Standard KV cache<br/>FP16 or FP8]
    FA_SPARSE --> CACHE3{Prefix caching?}
    
    CACHE3 -->|"Shared prefix"| CACHE_PREFIX[RadixAttention<br/>or LMCache]
    CACHE3 -->|"No shared prefix"| CACHE_EVICT[KV cache eviction<br/>H2O / SnapKV]
    
    MULTI_GPU --> Q2{How many tokens?}
    Q2 -->|"128K-512K"| RING[Ring Attention<br/>+ KV quant to INT4]
    Q2 -->|"512K-2M"| DISAGG[Disaggregated serving<br/>+ FP8 KV cache]
    Q2 -->|"> 2M"| CAG[Cache-Augmented Gen<br/>+ LMCache tiered storage]
    
    RING --> CACHE_RING{Latency or throughput?}
    CACHE_RING -->|"Latency"| PREFIX_RING[Prefix caching<br/>+ chunked prefill]
    CACHE_RING -->|"Throughput"| BATCH_RING[Continuous batching<br/>+ iteration scheduling]
    
    DISAGG --> CACHE_DISAGG[Disaggregated prefill/decode<br/>KV transfer via CPU]

    style DENSE fill:#9f9
    style FA fill:#9f9
    style FA_SPARSE fill:#ff9
    style MULTI_GPU fill:#f99

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

**KV cache size for long context**:

$$M_{\text{kv}} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times N \times b$$


$L$ = layers, $n_{\text{kv}}$ = KV heads, $d_{\text{head}}$ = head dim, $N$ = seq len, $b$ = bytes per element.

**Example** (LLaMA 3.1 405B, $N = 1M$):

$$M = 2 \times 126 \times 8 \times 128 \times 10^6 \times 2 = 516 \text{ GB}$$


???+ eli5 "🧸 Explain Like I'm 5"
    Every token you process leaves a stored "sticky note" in the KV cache — two vectors (key and value) per attention group, per layer. For a 1-million-token context on a large model like LLaMA 3.1 405B, that works out to roughly 516 GB just for the cache — far more than fits on a single GPU's memory. The math: 126 layers × 8 key-value groups × 128 numbers per vector × 1,000,000 tokens × 2 bytes × 2 (keys + values) = 516 GB. That's why long-context inference requires either aggressive compression or distributing the cache across many GPUs.

**YaRN temperature correction**:

$$t = 0.1 \ln(\alpha) + 1$$


$\alpha = L_{\text{target}} / L_{\text{train}}$. For extending 4K → 128K: $\alpha = 32$, $t = 0.1 \ln(32) + 1 \approx 1.35$.

**NTK scaling factor**:

$$\theta' = \theta \cdot \alpha^{d/(d-2)}$$

For $d = 128$, $\alpha = 32$: $\alpha^{d/(d-2)} = 32^{128/126} \approx 33.5$. The effective base frequency increases from 10,000 to ~335,000.

**ALiBi bias for head $h$**:

$$\text{bias}_h(i, j) = -m_h \cdot (i - j)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Both formulas are about helping transformers handle longer sequences than they were trained on.
    NTK scaling scales the RoPE base frequency θ by α^{d/(d-2)} — stretching the sinusoidal "clock"
    so positions far apart still get distinct encodings. Higher α means you're extending further
    beyond training length; the exponent d/(d-2) is close to 1 for large d, so it's roughly
    multiplying θ by the extension factor α. ALiBi takes a different approach: instead of
    changing position encodings, it subtracts a penalty -m_h·(i-j) from attention scores based on
    token distance (i-j). Each head h gets a different slope m_h — steeper slopes force the head
    to focus locally, flatter slopes allow long-range attention. No position embeddings needed; just
    a linear distance penalty that degrades gracefully at unseen lengths.

$m_h = 2^{-(h+1)}$ for head $h$. First head has steepest slope ($m = 2^{-1} = 0.5$), last head has gentlest slope.

**Attention sink**: The attention score to the first token is often ~30-50% of the total attention mass. This fraction increases with context length, as the model uses the sink as a "default" for low-information positions.

## Code Implementation

### KV Cache with Eviction (H2O-style)

```python
import torch
import torch.nn.functional as F

class HeavyHitterKVCache:
    """
    KV cache with heavy-hitter eviction.
    Keeps only the top-k KV positions by cumulative attention score.
    """
    def __init__(self, max_cache_size: int, n_kv_heads: int, head_dim: int, device="cuda"):
        self.max_cache_size = max_cache_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.device = device
        
        self.k_cache = torch.zeros(1, n_kv_heads, 0, head_dim, device=device)
        self.v_cache = torch.zeros(1, n_kv_heads, 0, head_dim, device=device)
        self.attention_scores = torch.zeros(1, 1, 0, device=device)  # cumulative scores
        self.current_len = 0
    
    def update(self, new_k: torch.Tensor, new_v: torch.Tensor, 
               attn_scores: torch.Tensor):
        """
        Update cache with new KV pairs and their attention scores.
        
        Args:
            new_k, new_v: (1, n_kv_heads, seq_len, head_dim)
            attn_scores: (1, 1, seq_len) — cumulative attention to each position
        """
        seq_len = new_k.shape[2]
        
        # Append new tokens
        self.k_cache = torch.cat([self.k_cache, new_k], dim=2)
        self.v_cache = torch.cat([self.v_cache, new_v], dim=2)
        self.attention_scores = torch.cat(
            [self.attention_scores, attn_scores], dim=-1
        )
        self.current_len += seq_len
        
        # Evict if over capacity
        if self.current_len > self.max_cache_size:
            # Keep the most recent token (always keep last position)
            # and the heaviest hitters among the rest
            recent = 1  # keep at least the last token
            
            # Score older positions
            old_scores = self.attention_scores[0, 0, :-recent]
            old_k = self.k_cache[:, :, :-recent, :]
            old_v = self.v_cache[:, :, :-recent, :]
            
            # Keep top-k by cumulative attention
            k = self.max_cache_size - recent
            topk_indices = old_scores.topk(k).indices
            
            # Reconstruct cache with top-k + most recent
            self.k_cache = torch.cat([
                old_k[:, :, topk_indices, :],
                self.k_cache[:, :, -recent:, :]
            ], dim=2)
            self.v_cache = torch.cat([
                old_v[:, :, topk_indices, :],
                self.v_cache[:, :, -recent:, :]
            ], dim=2)
            self.attention_scores = torch.cat([
                old_scores[topk_indices],
                self.attention_scores[0, 0, -recent:]
            ], dim=-1).unsqueeze(0).unsqueeze(0)
            
            self.current_len = self.max_cache_size
    
    def get(self):
        return self.k_cache, self.v_cache

# Usage simulation
cache = HeavyHitterKVCache(max_cache_size=4096, n_kv_heads=8, head_dim=128)

for step in range(10):
    new_k = torch.randn(1, 8, 1024, 128)
    new_v = torch.randn(1, 8, 1024, 128)
    
    # Simulate attention scores (recent tokens get higher scores)
    scores = torch.linspace(0.5, 1.0, 1024).unsqueeze(0).unsqueeze(0)
    
    cache.update(new_k, new_v, scores)
    print(f"Step {step}: cache size = {cache.current_len}")
```

### Prefix Caching with Radix Tree

```python
from dataclasses import dataclass, field
from typing import Optional, Dict, List

@dataclass
class RadixNode:
    """Node in a radix tree for prefix caching."""
    prefix: List[int]  # token IDs in this node
    kv_cache: Optional[object] = None  # cached KV for this prefix
    children: Dict[int, 'RadixNode'] = field(default_factory=dict)
    is_leaf: bool = False

class RadixPrefixCache:
    """
    Radix tree for KV cache prefix sharing.
    Matches the longest common prefix across requests.
    """
    def __init__(self):
        self.root = RadixNode(prefix=[])
    
    def insert(self, tokens: List[int], kv_cache):
        """Store KV cache for a token sequence."""
        node = self.root
        
        # Traverse existing path
        i = 0
        while i < len(tokens):
            token = tokens[i]
            
            if token in node.children:
                child = node.children[token]
                # Check prefix match
                j = 0
                while j < len(child.prefix) and i + j < len(tokens):
                    if child.prefix[j] != tokens[i + j]:
                        # Split node — partial match
                        self._split_node(child, j)
                        # Recurse
                        return self.insert(tokens, kv_cache)
                    j += 1
                
                if j == len(child.prefix):
                    # Full match on this node's prefix
                    i += j
                    node = child
                else:
                    # Partial match — split
                    self._split_node(child, j)
                    return self.insert(tokens, kv_cache)
            else:
                # New branch
                new_node = RadixNode(prefix=tokens[i:], kv_cache=kv_cache)
                node.children[token] = new_node
                return
        
        # Exact match found — update cache
        node.kv_cache = kv_cache
        node.is_leaf = True
    
    def lookup(self, tokens: List[int]) -> Optional[object]:
        """Find longest cached prefix and return its KV cache."""
        node = self.root
        i = 0
        
        while i < len(tokens):
            token = tokens[i]
            if token not in node.children:
                break
            
            child = node.children[token]
            # Check if prefix matches
            if tokens[i:i + len(child.prefix)] == child.prefix:
                i += len(child.prefix)
                node = child
            else:
                break
        
        return node.kv_cache if node.kv_cache is not None else None
    
    def longest_prefix_length(self, tokens: List[int]) -> int:
        """Return length of longest cached prefix."""
        cache = self.lookup(tokens)
        # ... (simplified for brevity)
        return 0  # actual implementation would track depth
    
    def _split_node(self, node: 'RadixNode', split_at: int):
        """Split node into two at position split_at."""
        # Create new child with suffix
        suffix = RadixNode(
            prefix=node.prefix[split_at:],
            kv_cache=node.kv_cache,
            children=node.children,
            is_leaf=node.is_leaf
        )
        
        # Update current node to hold only prefix
        node.prefix = node.prefix[:split_at]
        node.kv_cache = None
        node.children = {suffix.prefix[0]: suffix}
        node.is_leaf = False

# Usage
cache = RadixPrefixCache()

# Request 1: "What is the capital of France?"
tokens1 = [101, 2054, 2003, 1996, 3007, 1997, 2541, 1029]  # simplified
cache.insert(tokens1, "kv_cache_1")

# Request 2: "What is the capital of Germany?"
tokens2 = [101, 2054, 2003, 1996, 3007, 1997, 3425, 1029]
prefix_cache = cache.lookup(tokens2)  # Matches "What is the capital of"
print(f"Shared prefix KV cache found: {prefix_cache is not None}")
```

### Chunked Prefill Pipeline

```python
import torch
import torch.nn as nn
from typing import List

def chunked_prefill(model: nn.Module, tokens: torch.Tensor, 
                    chunk_size: int = 16384):
    """
    Process a long prompt in chunks to avoid OOM.
    Maintains KV cache across chunks (no recomputation).
    """
    N = tokens.shape[1]
    kv_cache = []
    
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        chunk = tokens[:, start:end]
        
        # Pass through model, update KV cache
        with torch.no_grad():
            logits, new_kv = model(
                chunk, 
                past_key_values=kv_cache if kv_cache else None,
                use_cache=True
            )
            kv_cache = new_kv
        
        # KV cache accumulates across chunks
        # Memory: peak is O(chunk_size), not O(N)
    
    return logits, kv_cache

# Usage
model = ...  # Your transformer model
long_prompt = torch.randint(0, 32000, (1, 262144))  # 256K tokens

# Process in 16K chunks — peak memory is for 16K sequence, not 256K
logits, kv_cache = chunked_prefill(model, long_prompt, chunk_size=16384)
```

## Interview Angle

- **"What are the three bottlenecks for million-token context and how do you address each?"** — (1) Position encoding: RoPE doesn't generalize; use YaRN, NTK scaling, or PI. (2) Attention compute: $O(N^2)$ is prohibitive; use FlashAttention, sparse patterns (sliding window, Longformer), or Ring Attention across GPUs. (3) KV cache memory: linear in $N$ but huge at 1M tokens; use FP8/INT4 quantization, eviction (H2O), or tiered storage (LMCache). Bonus: the lost-in-the-middle problem is a separate quality issue, not a capacity issue.

- **"Compare position interpolation, NTK-aware scaling, and YaRN."** — PI uniformly compresses all positions into the training range — simple but degrades local resolution. NTK-aware scaling preserves high-frequency (local) details while extending low-frequency range — better extrapolation without fine-tuning. YaRN is the most sophisticated: frequency-dependent scaling with a ramp function (high freq unscaled, low freq scaled), temperature correction for attention entropy, and requires the least fine-tuning (~400 steps). YaRN is the current best practice.

- **"Long context vs RAG: which should I use?"** — For factual lookup in large knowledge bases: RAG. Cheaper, faster, more accurate, scales to any corpus size. For document analysis requiring holistic understanding: long context. For the best of both: hybrid — RAG retrieves relevant chunks, places them at the start of a long context that also contains the full documents. The convergence is Cache-Augmented Generation (CAG), which preloads the knowledge base into the KV cache, effectively making long context the retrieval mechanism.

- **"Explain the lost-in-the-middle problem and how to mitigate it."** — Models underweight information in the middle of long contexts (U-shaped performance curve). Causes: recency bias in causal attention, training data distribution (key info at boundaries), and position encoding attenuation. Mitigations: prompt engineering (place critical info at boundaries), hierarchical attention (summarize chunks then attend to summaries), attention biasing, and multi-turn retrieval. The most practical: never put critical information in the middle third of your context.

- **"How does prefix caching work for long context serving?"** — Many requests share prefixes (system prompts, documents). RadixAttention organizes cached KV blocks in a radix tree — each new request finds the longest matching prefix and reuses its KV cache. This saves the prefill cost for the shared prefix. LMCache extends this across memory tiers (GPU → CPU → SSD). Typical savings: 60-85% of prefill compute for chat workloads with shared system prompts.

- **"What is Cache-Augmented Generation (CAG) and how does it relate to RAG?"** — CAG preloads the knowledge base into the KV cache at deployment time. At query time, only the query suffix is processed. Zero retrieval latency, but the KV cache can be terabytes. It represents the convergence of RAG and long context: when context windows are large enough, the difference between "in context" and "retrieved" disappears. LMCache and Google's Infini-Attention are practical implementations. CAG is best for static knowledge bases; dynamic content still needs RAG.

- **"How do you schedule long-context requests in a production system?"** — The key challenge: a single 1M-token prefill can block many shorter requests. Chunked prefill (process the prompt in chunks, overlapping with other work) and iteration-level scheduling (switch between requests at each decoding step, not at the request level) prevent head-of-line blocking. Disaggregated serving (separating prefill and decode onto different GPUs) is the most effective — prefill GPUs handle the long context, decode GPUs handle generation, and they don't compete for resources.

## Common Follow-Up Questions

- **Q: Can you serve 1M-token context on a single GPU?**
  A: With aggressive compression, barely. FP8 KV cache + sliding window attention + 4-bit weight quantization can fit a 70B model's 1M-token KV cache into ~80 GB. But the quality trade-offs are significant. Practical deployments use multiple GPUs or disaggregated serving.

- **Q: Why doesn't everyone use ALiBi if it naturally extends to any length?**
  A: ALiBi slightly degrades short-context performance compared to RoPE. The linear bias is a strong inductive bias that helps at very long contexts but hurts at short ones. Most frontier models prefer RoPE + YaRN because they get the best of both: strong short-context performance and decent long-context extrapolation.

- **Q: Does the lost-in-the-middle problem get worse as context grows?**
  A: Yes, empirically. The U-shaped curve becomes deeper at longer contexts. The model's attention becomes increasingly concentrated at boundaries. This is why "passkey retrieval" accuracy drops sharply beyond 32K even in models that technically support 128K+.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Treating context window size as a hard guarantee. A 128K model may only effectively utilize 32K tokens. Always evaluate effective context on your specific task.
    - **Mistake:** Using position interpolation without fine-tuning. PI applied cold (no adaptation) significantly degrades performance. Even YaRN benefits from minimal fine-tuning.
    - **Mistake:** Assuming long context is always better than RAG. Long context is >5× more expensive per token and suffers from lost-in-the-middle. RAG is often both cheaper and more accurate for factual lookups.
    - **Mistake:** Ignoring the prefill-decode tradeoff. Extremely long prefills (30+ seconds) break the user experience. Chunked prefill or disaggregated serving is necessary for production long-context systems.
    - **Mistake:** Overlooking attention sinks. The first token absorbs a disproportionate amount of attention mass, especially at long contexts. This can mask whether the model is actually attending to the relevant content.

## Connections

- **→ [Attention Engineering](attention-engineering.md)**: The kernel techniques (FlashAttention, sparse patterns, Ring Attention) are the foundation. Long context engineering is what you build on top of them.
- **→ [KV Cache Optimization](kv-cache-optimization.md)**: KV cache is the bottleneck for long-context serving. Quantization, eviction, and paging directly enable longer effective contexts.
- **→ [Prefix Caching](prefix-caching.md)**: RadixAttention and LMCache share the infrastructure burden of long context. Prefix caching is how you make million-token context affordable.
- **→ [Disaggregated Serving](disaggregated-serving.md)**: Separating prefill (encoding) and decode (generation) onto different GPUs is the architectural solution to long-context head-of-line blocking.
- **→ [Context Windows](../llm-internals/context-windows.md)**: The conceptual foundation — what determines context window size, position encoding basics, the sliding window overview.
- **→ [Positional Encodings](../llm-internals/positional-encodings.md)**: RoPE, ALiBi, and the underlying math that YaRN, NTK, and PI modify for context extension.
- **→ [Memory & State](../agentic-systems/memory-and-state.md)**: Context engineering and memory management converge — long context windows provide working memory, while agent memory systems provide persistent storage.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Which statement about YaRN is correct?", "options": ["YaRN uniformly compresses all positions into the training range", "YaRN preserves high-frequency RoPE dimensions while scaling low-frequency ones, with temperature correction", "YaRN only works with ALiBi, not RoPE", "YaRN requires retraining the entire model from scratch"], "correct": 1, "explanation": "YaRN uses a ramp function to blend between unscaled high-frequency dimensions (preserving local resolution) and scaled low-frequency dimensions (extending range). It also applies a temperature correction t = 0.1 ln(α) + 1 to account for entropy changes. It works with RoPE and requires minimal fine-tuning (~400 steps)."}, {"question": "What causes the lost-in-the-middle phenomenon?", "options": ["The middle layers of a transformer are less capable than early and late layers", "Recency bias in causal attention, training data distribution bias toward boundaries, and position encoding attenuation at extreme positions", "The KV cache for middle positions is evicted first under memory pressure", "Middle positions have smaller gradient norms during training"], "correct": 1, "explanation": "Three factors: (1) causal attention biases toward recent (end) tokens, (2) training data typically has key info at the beginning (system prompt, instructions) or end (recent conversation), and (3) position encoding resolution degrades at extreme positions, making middle positions harder to distinguish."}, {"question": "When would you choose Cache-Augmented Generation (CAG) over traditional RAG?", "options": ["When you have a dynamic knowledge base that changes every query", "When you have a static knowledge base with high query volume and can amortize the pre-computation cost", "When latency is not a concern", "When the model has a small context window"], "correct": 1, "explanation": "CAG pre-computes the KV cache for the entire knowledge base and loads it at query time. This eliminates retrieval latency but requires the knowledge base to be static (pre-computation cost is amortized). Dynamic content still needs RAG. CAG is best for documentation, codebases, and legal document analysis where the corpus changes infrequently."}, {"question": "What is the approximate KV cache memory for a 70B model (80 layers, 8 KV heads, 128 head dim) processing a 512K-token sequence in FP16?", "options": ["~13 GB", "~52 GB", "~134 GB", "~268 GB"], "correct": 2, "explanation": "KV cache = 2 × L × n_kv × d_head × N × bytes = 2 × 80 × 8 × 128 × 524,288 × 2 = 2 × 80 × 8 × 128 × 524,288 × 2 = ~134 GB. This exceeds a single H100 (80 GB), demonstrating why multi-GPU or aggressive compression is necessary for very long contexts."}, {"question": "What is the key difference between chunked prefill and disaggregated serving for long-context inference?", "options": ["They are the same technique with different names", "Chunked prefill processes the prompt in pieces to manage OOM; disaggregated serving separates prefill and decode onto different GPUs to prevent head-of-line blocking", "Chunked prefill is for training, disaggregated serving is for inference", "Disaggregated serving uses chunked prefill internally"], "correct": 1, "explanation": "Chunked prefill splits the long prompt into smaller chunks that each fit in GPU memory, accumulating the KV cache across chunks. Disaggregated serving assigns different GPUs to prefill and decode phases — prefill GPUs handle the long context encoding, and decode GPUs handle autoregressive generation. They solve different problems: memory management vs scheduling contention."}]'></div>

## Sources

- Liu, N. F., Lin, K., Hewitt, J., et al. (2023). *Lost in the Middle: How Language Models Use Long Contexts*. [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)
- Chen, S., Wong, S., Chen, L., & Tian, Y. (2023). *Extending Context Window of Large Language Models via Position Interpolation*. [arXiv:2306.15595](https://arxiv.org/abs/2306.15595)
- Peng, B., Quesnelle, J., Fan, H., & Shpigelman, L. (2023). *YaRN: Efficient Context Window Extension of Large Language Models*. [arXiv:2309.00071](https://arxiv.org/abs/2309.00071)
- block97. (2023). *NTK-Aware Scaled RoPE Allows LLaMA Models to Have Extended Context Without Fine-Tuning*. [GitHub](https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/)
- Press, O., Smith, N. A., & Lewis, M. (2021). *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation*. [arXiv:2108.12409](https://arxiv.org/abs/2108.12409)
- Kwon, W., Li, Z., Zhuang, S., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- Zheng, L., Yin, L., Xie, Z., et al. (2023). *Efficiently Scaling Transformer Inference*. [arXiv:2211.05102](https://arxiv.org/abs/2211.05102)
- Juravsky, J., et al. (2024). *LMCache: Caching Long-Context KV-Cache Across Multiple GPUs*. [arXiv:2405.14366](https://arxiv.org/abs/2405.14366)
- Zhong, Y., et al. (2024). *Cache-Augmented Generation: Precomputing KV Caches for Zero-Latency Long-Context Inference*. [arXiv:2406.11209](https://arxiv.org/abs/2406.11209)
- Google DeepMind. (2024). *Gemini 1.5: Unlocking Multimodal Understanding Across Millions of Tokens*. [Technical Report](https://arxiv.org/abs/2403.05530)

<div class="flashcard-deck" data-deck-id="long-context-engineering" data-cards='[
  {"front": "What three engineering problems must be solved for million-token context?", "back": "Position encoding extension (YaRN, NTK, PI), the lost-in-the-middle problem, and KV cache infrastructure (100+ GB per sequence)."},
  {"front": "What causes the lost-in-the-middle phenomenon?", "back": "Recency bias in causal attention, training data distribution bias toward boundary positions, and position encoding resolution degradation at extreme positions."},
  {"front": "What is Cache-Augmented Generation (CAG)?", "back": "Pre-computing the KV cache for the entire knowledge base and loading it at query time, blurring the line between retrieval and brute-force context."},
  {"front": "How much KV cache does a 70B model need for 512K context?", "back": "~134 GB per sequence. 2 x 80 x 8 x 128 x 524288 x 2. Exceeds a single H100 (80 GB), requiring multi-GPU or aggressive compression."},
  {"front": "What is the difference between chunked prefill and disaggregated serving?", "back": "Chunked prefill processes prompts in pieces to manage OOM. Disaggregated serving separates prefill and decode onto different GPUs to prevent head-of-line blocking."},
  {"front": "Which major models support million-token contexts as of 2026?", "back": "Gemini 2.5 Pro (2M), Claude Sonnet 4 (1M), and GPT-5 (512K)."}
]'></div>

