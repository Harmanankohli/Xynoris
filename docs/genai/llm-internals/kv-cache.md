---
title: "KV-Cache"
tags:
  - genai
  - llm-internals
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# KV-Cache

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Attention Variants](attention-variants.md)
    - [Transformers](../../deep-learning/architectures/transformers.md)

## TL;DR

When a language model generates text, each new token it produces needs to look back at every previous token in the conversation. Without a cache, the model would have to **recompute** all those lookups from scratch every time — so generating the 1,000th token would be 1,000 times the work of generating the 1st. The **KV-cache** stores the intermediate "lookup results" for all previous tokens in memory, so each new token only adds its own computation rather than repeating everyone else's. This makes generation fast at constant cost per token, but the cache grows with every new token — long conversations consume massive amounts of GPU memory, which is why serving many simultaneous users with long context windows is so expensive.

## Intuition

Imagine writing an essay where you need to reference everything you've already written. Without a KV-cache, you'd re-read your entire essay from the beginning for every new sentence. With a KV-cache, you keep a running summary (the cached K/V tensors) and only need to compare your new sentence against the summary. The trade-off: the summary takes up memory, and the longer your essay, the bigger the summary.

!!! tip "Key Insight"
    The KV-cache is why LLM inference is memory-bound, not compute-bound. A 70B model's weights are ~140 GB (FP16), but a single sequence's KV-cache can be ~1 GB. At batch size 128, that's 128 GB of KV-cache alone. This is why KV-cache optimization is the #1 lever for inference throughput.

## How It Works

### Prefill vs Decode

LLM inference has two distinct phases:

**Prefill (prompt processing)**:

- Process all prompt tokens in parallel (one forward pass).
- Compute K and V for every prompt token.
- Store them in the KV-cache.
- Compute-bound (large matrix multiplications).
- Latency scales with prompt length.

**Decode (token generation)**:

- Generate one token at a time, autoregressively.
- For each new token: compute its Q, K, V. Concatenate new K/V with cached K/V. Compute attention. Sample next token.
- Memory-bound (small compute, large KV-cache reads).
- Latency scales with number of generated tokens.

```mermaid
graph LR
    A[Prompt Tokens] -->|Prefill| B[Full KV-Cache]
    B -->|Decode Step 1| C[Token 1 + Cache]
    C -->|Decode Step 2| D[Token 2 + Cache]
    D -->|...| E[Token N + Cache]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Memory Math

**Per-layer KV-cache for one sequence**:

$$\text{KV}_{\text{layer}} = 2 \times H_{\text{kv}} \times N \times d_h \times B$$

where:
- $2$ = keys and values
- $H_{\text{kv}}$ = number of KV heads (after GQA/MQA)
- $N$ = sequence length
- $d_h$ = head dimension
- $B$ = batch size

**Total KV-cache across all layers**:

$$\text{KV}_{\text{total}} = 2 \times L \times H_{\text{kv}} \times N \times d_h \times B \times p$$

???+ eli5 "🧸 Explain Like I'm 5"
    The KV cache stores two tensors per attention head per layer: keys (K) and values (V) — hence
    the factor of 2. Per-layer size scales with the number of KV heads (H_kv, reduced by GQA/MQA
    relative to full MHA), sequence length N, head dimension d_h, and batch size B. Total cache
    multiplies by the number of layers L and bytes per element p (2 for FP16, 1 for INT8). For
    LLaMA-2-70B (L=80, H_kv=8, d_h=128, FP16) at batch=32 and N=4096: 2×80×8×4096×128×32×2 ≈
    43 GB — comparable to the model weights themselves. This is why KV cache is the primary memory
    bottleneck in production serving.

where $p$ = bytes per element (e.g. $p=2$ for FP16).

**Example — LLaMA 2 70B** ($L=80$, $H_{\text{kv}}=8$, $d_h=128$, FP16):

| Sequence Length | Batch=1 | Batch=32 | Batch=128 |
|----------------|---------|----------|-----------|
| 2048 | 0.67 GB | 21.5 GB | 85.9 GB |
| 4096 | 1.34 GB | 42.9 GB | 171.8 GB |
| 8192 | 2.68 GB | 85.9 GB | 343.6 GB |
| 32768 | 10.7 GB | 343.4 GB | — |

!!! warning "The Bottleneck"
    Model weights for LLaMA 2 70B in FP16 are ~140 GB. At batch=32 and seq_len=4096, the KV-cache is 42.9 GB — already 31% of model weight memory. At batch=128, it's 171.8 GB — exceeding the model itself. This is why KV-cache management is critical for serving.

### Why It's the Bottleneck

1. **Linear growth**: KV-cache grows linearly with batch size and sequence length. Model weights are fixed.
2. **Memory bandwidth**: Each decode step reads the entire KV-cache from HBM to compute attention. This is bandwidth-bound, not compute-bound.
3. **Batch size limits**: More KV-cache per sequence = smaller batch sizes = lower throughput = higher cost per token.

### PagedAttention (vLLM)

Standard KV-cache allocation wastes memory due to fragmentation (each sequence pre-allocates for max length). PagedAttention borrows virtual memory concepts:

1. Divide KV-cache into fixed-size **pages** (e.g., 16 tokens per page).
2. Maintain a **page table** mapping logical positions to physical pages.
3. Allocate pages on demand as the sequence grows.
4. Pages can be non-contiguous in physical memory.

**Benefits**:
- Near-zero memory waste (only allocate what's needed).
- Enables higher batch sizes (2-4x throughput improvement).
- Pages can be shared across sequences (for beam search, parallel sampling).

```python
# Conceptual PagedAttention
class PagedKVCache:
    def __init__(self, page_size=16, num_pages=1000):
        self.page_size = page_size
        self.pages = torch.zeros(num_pages, 2, n_kv_heads, page_size, head_dim)
        self.page_tables = {}  # seq_id -> list of page indices

    def allocate_page(self, seq_id):
        free_page = self.find_free_page()
        self.page_tables[seq_id].append(free_page)
        return free_page

    def append(self, seq_id, new_k, new_v):
        if self.current_offset(seq_id) % self.page_size == 0:
            self.allocate_page(seq_id)
        page_idx = self.page_tables[seq_id][-1]
        offset = self.current_offset(seq_id) % self.page_size
        self.pages[page_idx, 0, :, offset] = new_k
        self.pages[page_idx, 1, :, offset] = new_v
```

### KV-Cache Compression

Reduce KV-cache memory without losing quality:

**Quantization**: Store KV-cache in INT8 or INT4 instead of FP16.

$$\text{KV}_{\text{INT8}} = \text{round}\left(\frac{\text{KV} - \text{zero point}}{\text{scale}}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    INT8 quantization maps floating-point KV values to 8-bit integers. First subtract the zero
    point (shifts the range so zero maps to integer zero), then divide by a scale factor (stretches
    the range to fit the -128 to 127 window), then round to the nearest integer. You store the
    integer plus the two small numbers (scale, zero_point) per tensor. On decode, multiply back by
    scale and add zero_point to recover approximate floats. Result: 2× memory reduction vs FP16,
    with minimal quality loss because KV cache values tend to cluster in a small range.

- INT8: 2x memory reduction, minimal quality loss.
- INT4: 4x memory reduction, some quality loss on long sequences.

**Eviction policies**: Remove less important KV entries:
- **H2O (Heavy-Hitter Oracle)**: Keep tokens with highest attention scores.
- **StreamingLLM**: Keep first few tokens (attention sink) + recent window.
- **Scissorhands**: Prune based on attention pattern history.

**Cross-layer sharing**: Share KV-cache between adjacent layers (e.g., every other layer reuses the previous layer's cache). 2x reduction with some quality trade-off.

### Prefix Caching

When multiple requests share the same prefix (system prompt, common instructions), cache the KV for that prefix and reuse it:

```text
Request 1: [system_prompt] + [user_query_A]
Request 2: [system_prompt] + [user_query_B]
Request 3: [system_prompt] + [user_query_C]
```

Compute KV for `system_prompt` once, share across all three requests. This is especially powerful for:
- Chat applications (shared system prompt).
- RAG (shared retrieved context prefix).
- Few-shot prompting (shared examples).

**vLLM's automatic prefix caching**: Hash the token IDs of each prefix and store KV-cache in a global cache. If a new request has a matching prefix hash, reuse the cached KV.

## Key Equations

**KV-cache memory per sequence**:

$$M_{\text{kv}} = 2 \times L \times H_{\text{kv}} \times d_h \times N \times B \times p$$


???+ eli5 "🧸 Explain Like I'm 5"
    Think of a filing cabinet — one drawer for each attention group, at every layer of the model. Every token you process leaves a card in every drawer, and each card stores two things: a "key" (what this token is about) and a "value" (what it would say if asked). So the total space is: 2 × (number of model layers) × (number of key-value groups per layer) × (how many numbers per group) × (how many tokens so far) × (bytes per number). Every new token adds another card to every drawer in every layer — that's why the cache grows linearly and eventually dwarfs even the model's weights.

**Prefill FLOPs** (one forward pass for all prompt tokens):

$$\text{FLOPs}_{\text{prefill}} \approx 2 \times N_{\text{prompt}} \times d_{\text{model}}^2 \times L \times 3$$


???+ eli5 "🧸 Explain Like I'm 5"
    Prefill processes every prompt token at once rather than one at a time. For each token, the model runs three separate projections (the query, key, and value transforms) — each is a square matrix multiplication whose size scales with the model's hidden width. Do that across every layer, for every prompt token, and you get the total work. Longer prompts and wider models mean more work, but it all happens in one big parallel pass — which is why you see a pause before the first generated word. The pause length tells you how much work prefill had to do.

(factor of 3 for Q, K, V projections)

**Decode FLOPs** (per token, after prefill):

$$\text{FLOPs}_{\text{decode}} \approx 2 \times d_{\text{model}}^2 \times L \times 3 + 2 \times N \times d_{\text{model}} \times L$$


???+ eli5 "🧸 Explain Like I'm 5"
    Each generated token has two costs. The first — running the new token through the query/key/value projections — is a fixed cost that doesn't change with context length. The second — attending to every previously cached token — grows with how much you've already generated. Short contexts are dominated by the first cost (math-heavy), long contexts by the second (reading-heavy, because you're fetching more cached data). That's why generating token 5,000 feels slower than generating token 5: most of the time is spent reading the accumulated cache, not doing computation.

**Time-to-first-token (TTFT)**:

$$\text{TTFT} \propto \frac{N_{\text{prompt}} \times d_{\text{model}}^2}{\text{GPU TFLOPS}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    Time-to-first-token is just the prefill bill converted to seconds. The bill grows with two things: how many tokens are in your prompt and how wide the model is (since each projection is width × width). Divide that total work by how fast the GPU can do math and you get the wait time. An 8K-token prompt on a 70B model might make you wait ~200 ms before the first word appears. It's a one-time upfront cost — once the KV cache is built, tokens start flowing at the inter-token rate.

**Inter-token latency (ITL)**:

$$\text{ITL} \propto \frac{d_{\text{model}}^2 + N \times d_{\text{model}}}{\text{GPU bandwidth}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    Every token after the first must read the entire KV cache out of GPU memory. The time has two parts: the cost of projecting the new token (fixed, based on model width), plus the cost of reading all stored past tokens (grows with how many tokens you've already generated). Divide both by how fast the GPU can move data from memory. At long sequences, reading the cache dominates — the GPU is mostly ferrying data, not doing math. That's the memory-bandwidth bottleneck: you can't make tokens faster by adding more compute; you need faster memory.

## Code Implementation

### Minimal KV-Cache

```python
import torch

class SimpleKVCache:
    """Per-layer KV-cache for a single sequence."""

    def __init__(self):
        self.key = None
        self.value = None

    def update(self, new_k: torch.Tensor, new_v: torch.Tensor) -> tuple:
        """
        new_k, new_v: (batch, n_kv_heads, 1, head_dim) for decode step
        Returns: full K, V for attention computation
        """
        if self.key is None:
            self.key = new_k
            self.value = new_v
        else:
            self.key = torch.cat([self.key, new_k], dim=2)
            self.value = torch.cat([self.value, new_v], dim=2)
        return self.key, self.value

    def length(self) -> int:
        return 0 if self.key is None else self.key.shape[2]
```

### Full Inference Loop with KV-Cache

```python
import torch
import torch.nn.functional as F

def generate_with_cache(model, prompt_ids, max_new_tokens=100):
    """Autoregressive generation with KV-cache."""
    device = prompt_ids.device
    batch_size, prompt_len = prompt_ids.shape

    # Initialize KV-cache for each layer
    n_layers = len(model.layers)
    kv_caches = [SimpleKVCache() for _ in range(n_layers)]

    # --- Prefill ---
    # Process all prompt tokens in one forward pass
    hidden = model.embed(prompt_ids)  # (batch, prompt_len, d_model)

    for i, layer in enumerate(model.layers):
        hidden, kv = layer(hidden, use_cache=True)
        kv_caches[i].key = kv[0]
        kv_caches[i].value = kv[1]

    # Get logits for the last prompt token
    logits = model.lm_head(hidden[:, -1:, :])  # (batch, 1, vocab_size)
    next_token = logits.argmax(dim=-1)  # (batch, 1)

    generated = [next_token]

    # --- Decode ---
    for _ in range(max_new_tokens - 1):
        hidden = model.embed(next_token)  # (batch, 1, d_model)

        for i, layer in enumerate(model.layers):
            # Pass full KV-cache; layer only computes new Q/K/V
            hidden, new_kv = layer(hidden, kv_cache=kv_caches[i], use_cache=True)
            kv_caches[i].update(new_kv[0], new_kv[1])

        logits = model.lm_head(hidden)
        next_token = logits.argmax(dim=-1)
        generated.append(next_token)

        if next_token.item() == model.eos_token_id:
            break

    return torch.cat(generated, dim=1)
```

### KV-Cache Memory Calculator

```python
def estimate_kv_cache_memory(
    model_name: str,
    seq_len: int,
    batch_size: int = 1,
    dtype_bytes: int = 2,  # FP16
) -> dict:
    """Estimate KV-cache memory for common models."""

    configs = {
        "llama-7b":      {"layers": 32, "kv_heads": 32, "head_dim": 128},
        "llama-13b":     {"layers": 40, "kv_heads": 40, "head_dim": 128},
        "llama-70b":     {"layers": 80, "kv_heads": 8,  "head_dim": 128},
        "mistral-7b":    {"layers": 32, "kv_heads": 8,  "head_dim": 128},
        "mixtral-8x7b":  {"layers": 32, "kv_heads": 8,  "head_dim": 128},
        "qwen-72b":      {"layers": 80, "kv_heads": 8,  "head_dim": 128},
    }

    cfg = configs[model_name]
    # Per-sequence, per-layer
    per_layer = 2 * cfg["kv_heads"] * seq_len * cfg["head_dim"] * dtype_bytes
    total = cfg["layers"] * per_layer * batch_size

    return {
        "per_layer_mb": per_layer / 1e6,
        "per_sequence_mb": (cfg["layers"] * per_layer) / 1e6,
        "total_gb": total / 1e9,
        "batch_size": batch_size,
        "seq_len": seq_len,
    }

# Example
result = estimate_kv_cache_memory("llama-70b", seq_len=4096, batch_size=32)
print(f"Total KV-cache: {result['total_gb']:.1f} GB")
# Total KV-cache: 26.8 GB
```

## Interview Angle

- **"What is the KV-cache and why is it important?"** — It stores previously computed keys and values so we don't recompute them at each decode step. Without it, generation would be $O(N^2)$ per token. With it, generation is $O(N)$ per token (linear in sequence length, for attention).
- **"Why is LLM inference memory-bound?"** — The KV-cache. At each decode step, we read the entire KV-cache from HBM to compute attention, but only do a small amount of computation. The bottleneck is memory bandwidth, not FLOPs.
- **"How does vLLM improve throughput?"** — PagedAttention eliminates KV-cache memory waste by allocating fixed-size pages on demand. This enables 2-4x larger batch sizes, directly improving throughput.

## Common Follow-Up Questions

- **Q: What happens when the KV-cache exceeds GPU memory?**
  A: You can offload KV-cache to CPU memory (slower but functional), use KV-cache compression (quantization, eviction), reduce batch size, or truncate sequences. Some systems (FlexGen, DeepSpeed) do hierarchical KV-cache management across GPU/CPU/disk.

- **Q: How does prefix caching work with streaming?**
  A: The shared prefix (system prompt) is cached once. As new requests arrive, they reference the same cached KV. In streaming, the KV-cache for generated tokens is per-request and not shared.

- **Q: Can you share KV-cache across different requests?**
  A: Yes, for shared prefixes (prefix caching). In beam search, multiple beams sharing a prefix can share that prefix's KV-cache pages (PagedAttention supports this via copy-on-write).

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Confusing KV-cache size with model weight size. A 70B model has ~140 GB weights, but the KV-cache for a single 4K sequence is only ~0.8 GB. The issue is batch size — at batch=128, KV-cache hits 107 GB.
    - **Mistake:** Forgetting that KV-cache scales with $H_{\text{kv}}$, not $H_{\text{q}}$ (query heads). GQA with 8 KV heads has 8x less KV-cache than MHA with 64 KV heads.
    - **Mistake:** Not accounting for KV-cache in memory planning. When estimating max batch size, you must subtract KV-cache memory from available GPU memory after loading model weights.

## Connections

- **→ [Attention Variants](attention-variants.md)**: GQA and MQA directly reduce KV-cache size. Flash Attention optimizes the attention compute path but doesn't change cache size.
- **→ [Decoding Strategies](decoding-strategies.md)**: Beam search multiplies KV-cache by beam width. Speculative decoding shares KV-cache between draft and target models.
- **→ [Context Windows](context-windows.md)**: Longer context = larger KV-cache. KV-cache compression techniques enable practical long-context serving.
- **→ [Tokenization Deep Dive](tokenization-deep-dive.md)**: More tokens per sequence = more KV-cache. Efficient tokenization (larger vocab) reduces cache pressure.
- **[Speculative Decoding](../inference-optimization/speculative-decoding.md)** — Uses a draft model to generate candidate tokens, sharing KV-cache management techniques.
- **[Disaggregated Serving](../inference-optimization/disaggregated-serving.md)** — Separates prefill and decode onto different hardware, directly impacting KV-cache placement.
- **Company interview relevance**: KV-cache mechanics are a core topic at [NVIDIA](../../company-guides/nvidia.md) (inference optimization) and [TikTok/ByteDance](../../company-guides/tiktok-bytedance.md) (LLM architecture interviews). See each guide for company-specific KV-cache interview questions.
- **→ [KV Cache Optimization](../inference-optimization/kv-cache-optimization.md)**: Production-grade PagedAttention, quantization, and eviction strategies that build on the KV-cache concept.
- **→ [Prefix Caching](../inference-optimization/prefix-caching.md)**: Reusing KV-cache across requests with shared prefixes — 85-95% cost savings on repeated prompts.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is LLM inference memory-bound rather than compute-bound during the decode phase?", "options": ["The model weights are too large to fit in GPU SRAM", "Each decode step reads the entire KV-cache from HBM to compute attention, but performs minimal computation", "The softmax operation requires expensive exponential computations", "Token embedding lookups bottleneck memory bandwidth"], "correct": 1, "explanation": "During decode, each new token must attend to all cached keys and values, reading the entire KV-cache from HBM. The actual computation (matrix-vector products) is tiny compared to the data transfer, making the bottleneck memory bandwidth, not FLOPs."}, {"question": "What is the primary advantage of PagedAttention in vLLM?", "options": ["It reduces the number of attention heads needed", "It eliminates KV-cache memory waste by allocating fixed-size pages on demand, enabling 2-4x larger batch sizes", "It compresses the KV-cache to INT8 precision", "It caches attention outputs instead of keys and values"], "correct": 1, "explanation": "PagedAttention borrows virtual memory concepts to divide KV-cache into fixed-size pages allocated on demand. This eliminates fragmentation from pre-allocating for max sequence length, allowing near-zero memory waste and significantly larger batch sizes."}, {"question": "How does GQA (Grouped-Query Attention) reduce KV-cache memory compared to MHA?", "options": ["By sharing key-value heads across groups of query heads, reducing the number of stored KV tensors", "By caching only keys and recomputing values on the fly", "By using smaller head dimensions for KV projections", "By skipping KV-cache for early transformer layers"], "correct": 0, "explanation": "GQA groups multiple query heads to share a single KV head. For example, LLaMA 2 70B uses 8 KV heads instead of 64 query heads, reducing KV-cache size by 8x. The KV-cache size depends on H_kv (KV heads), not H_q (query heads)."}, {"question": "What is prefix caching and when is it most beneficial?", "options": ["Caching the final layer output to skip the LM head computation", "Caching KV tensors for shared prompt prefixes across multiple requests, saving computation for chat, RAG, and few-shot applications", "Caching the tokenized input to avoid re-tokenization", "Storing previous model outputs to avoid regeneration"], "correct": 1, "explanation": "Prefix caching stores the KV-cache for common prefixes (like system prompts) and reuses them across requests. This is especially powerful for chat apps with shared system prompts, RAG with shared retrieved context, and few-shot prompting with shared examples."}, {"question": "For LLaMA 2 70B (L=80, H_kv=8, d_h=128, FP16), approximately how much KV-cache memory does a single sequence of length 4096 consume?", "options": ["~0.42 GB", "~0.84 GB", "~1.68 GB", "~6.7 GB"], "correct": 1, "explanation": "Using the formula 2 × L × H_kv × N × d_h × p: 2 × 80 × 8 × 4096 × 128 × 2 bytes ≈ 0.84 GB. This is small for a single sequence, but scales linearly with batch size—reaching 107 GB at batch=128."}]'></div>

<div class="flashcard-deck" data-deck-id="kv-cache" data-cards='[
  {"front": "What is the KV-cache and why is it needed?", "back": "It stores previously computed key and value tensors during autoregressive generation so each decode step only computes the new token&#39;s Q/K/V, avoiding O(N^2) recomputation."},
  {"front": "Why is LLM decode phase memory-bound?", "back": "Each step reads the entire KV-cache from HBM but does minimal computation. The bottleneck is memory bandwidth, not FLOPs."},
  {"front": "How does PagedAttention improve throughput?", "back": "It eliminates KV-cache memory waste by allocating fixed-size pages on demand, enabling 2-4x larger batch sizes without fragmentation."},
  {"front": "What is prefix caching and when is it useful?", "back": "It caches KV tensors for shared prompt prefixes (like system prompts) across requests, saving computation for chat, RAG, and few-shot applications."},
  {"front": "How does KV-cache memory scale with batch size?", "back": "Linearly. A single 4K sequence for LLaMA 2 70B uses ~0.84 GB, but batch=128 pushes it to ~107 GB, often exceeding model weight size."},
  {"front": "What happens when the KV-cache exceeds GPU memory?", "back": "Options include offloading to CPU memory, KV-cache compression (quantization, eviction), reducing batch size, or truncating sequences."}
]'></div>

