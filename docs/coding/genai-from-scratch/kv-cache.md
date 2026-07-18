---
title: "KV Cache for Transformer Inference"
tags:
  - genai
  - inference
  - "difficulty: medium"
last_reviewed: 2026-07
---

# KV Cache for Transformer Inference

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [KV-Cache Concept](../../genai/llm-internals/kv-cache.md)

## TL;DR

We implement a KV cache — the single most important optimization for making language model inference fast. During generation, each new token needs to compute attention over every previous token. Without a cache, generating the 500th token requires reprocessing all 499 previous tokens from scratch — computationally very expensive. A KV cache stores the intermediate "keys" and "values" computed for each past token, so generating each new token only does fresh computation for that one new token and reuses everything already cached. The cost per new token stays roughly constant instead of growing with sequence length.

## Intuition

When generating text one token at a time, each new token needs to attend to all previous tokens. Recomputing all keys and values from scratch for every new token is enormously wasteful — the keys and values for past tokens don't change. The KV cache stores them once and reuses them.

!!! tip "Analogy"
    Imagine reading a book and taking notes on each page. Without a notebook (no cache), you'd re-read every previous page each time you turn to a new one. With a notebook (KV cache), you just glance at your notes and read the new page.

## Architecture

```mermaid
flowchart LR
    Input["Input Tokens"] --> Attn["Self-Attention"]
    Attn --> KV["K, V Tensors"]
    KV --> Cache["KV Cache<br>(Store K, V)"]
    Cache --> Cache
    Next["Next Token"] --> AttnNew["Attention"]
    Next --> Cache
    AttnNew --> Result["Output<br>O(T) per token"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Prefill Phase

Process the entire prompt in one forward pass. Store all key and value tensors:

$$K_{\text{cache}} = K_{\text{prompt}}, \quad V_{\text{cache}} = V_{\text{prompt}}$$


The cache starts with the full prompt's keys and values, so decoding can begin with context.

### Decode Phase

For each new token, compute only the new token's query, key, and value. Append the new key and value to the cache, then attend against the full cached context:

$$q_t = x_t W_Q, \quad k_t = x_t W_K, \quad v_t = x_t W_V$$

???+ eli5 "🧸 Explain Like I'm 5"
    These two startup formulas capture the whole split between prefill and decode. During prefill, **K_cache = K_prompt** and **V_cache = V_prompt** — the model processes every prompt token once and saves the result. During decode, each new token **t** computes its own query, key, and value from the embedding **x_t**: the query **q_t** goes out to ask questions against the cache, while the key **k_t** and value **v_t** go into the cache to answer future questions. The query is used immediately and discarded; the key and value are stored and reused by every future token. That asymmetry — query ephemeral, K/V persistent — is the entire KV cache idea in one sentence.

Append the new key to the cache:

$$K_{\text{cache}} = \text{concat}(K_{\text{cache}}, k_t)$$


Append the new value in the same way:

$$V_{\text{cache}} = \text{concat}(V_{\text{cache}}, v_t)$$


Then compute the attention output using the full cached context:

$$\text{output}_t = \text{softmax}\left(\frac{q_t K_{\text{cache}}^T}{\sqrt{d_k}}\right) V_{\text{cache}}$$


The new query attends to all cached keys, producing a context-aware output vector.

???+ eli5 "🧸 Explain Like I'm 5"
    Each new token only needs to attend to what came before, so recomputing everything from scratch is wasteful. The **KV cache** stores the **key** and **value** tensors from every token already processed, so the next token computes just its own **query** and looks up the stored keys and values. Concretely, **K_cache** holds all previous keys and **V_cache** holds all previous values; the new query **q_t** multiplies against the full **K_cache** to get attention weights and then mixes the **V_cache** accordingly. Without the cache you would recompute all keys and values at every step — pointless repetition. The cache trades a chunk of GPU memory for a large speedup: each new token costs **O(t · d)** instead of rerunning the whole sequence.

## Key Equations

**Without KV cache** — total attention compute for $T$ tokens:

$$\sum_{t=1}^{T} O(t \cdot d) = O(T^2 \cdot d)$$


**With KV cache** — prefill + decode:

$$O(P^2 \cdot d) + \sum_{t=1}^{T} O(t \cdot d) = O(P^2 \cdot d + T \cdot P \cdot d)$$


where $P$ is the prompt length and $T$ is the number of generated tokens.

**Memory per layer** for the KV cache:

$$\text{bytes} = 2 \times n_{\text{heads}} \times d_k \times \text{seq len} \times \text{precision bytes}$$


The factor of 2 is for both K and V.

???+ eli5 "🧸 Explain Like I'm 5"
    Without a cache, every new token forces the model to recompute all previous keys and values — **O(T²·d)** total work. With the cache you compute everything once up front (**O(P²·d)** for the prompt) and each new token just reuses the saved results (**O(T·P·d)** for generation). The memory cost is plain to tally: per attention head you store **K** and **V** arrays that grow with sequence length. Multiply by 2 (one for K, one for V), by the number of heads, by the dimension per head, by the sequence length, and by the bytes per number. That is why very long conversations fill the GPU — the cache grows until the sequence ends. In short, the cache trades a growing pile of memory for a huge speed win, turning quadratic recomputation into one prefill plus fast lookups.

=== "Full Implementation"

    ```python
    import numpy as np
    
    
    def softmax(x, axis=-1):
        """Numerically stable softmax."""
        shifted = x - np.max(x, axis=axis, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    
    
    def attention_full(Q, K, V):
        """
        Full (non-cached) scaled dot-product attention.
        Q, K, V: (seq_len, d_k)
        Returns: (seq_len, d_k)
        """
        d_k = Q.shape[-1]
        scores = Q @ K.T / np.sqrt(d_k)       # (seq_len, seq_len)
        weights = softmax(scores, axis=-1)     # (seq_len, seq_len)
        return weights @ V                     # (seq_len, d_k)
    
    
    class KVCache:
        """
        Key-Value cache for a single attention layer.
    
        Stores keys and values from previous tokens so that each new token
        only needs to compute its own Q, K, V and attend against the cache.
        """
    
        def __init__(self, n_heads, d_k, max_seq_len):
            """
            Args:
                n_heads: number of attention heads
                d_k: dimension per head
                max_seq_len: maximum sequence length (for pre-allocation)
            """
            self.n_heads = n_heads
            self.d_k = d_k
            self.max_seq_len = max_seq_len
            self.cur_len = 0
    
            # Pre-allocate contiguous memory for K and V
            # Shape: (n_heads, max_seq_len, d_k)
            self.k = np.zeros((n_heads, max_seq_len, d_k), dtype=np.float32)
            self.v = np.zeros((n_heads, max_seq_len, d_k), dtype=np.float32)
    
        def append(self, k_new, v_new):
            """
            Append new key/value vectors to the cache.
    
            Args:
                k_new: (n_heads, 1, d_k) or (n_heads, d_k) -- new key(s)
                v_new: (n_heads, 1, d_k) or (n_heads, d_k) -- new value(s)
            """
            if k_new.ndim == 2:
                k_new = k_new[:, np.newaxis, :]  # (n_heads, 1, d_k)
            if v_new.ndim == 2:
                v_new = v_new[:, np.newaxis, :]
    
            n_new = k_new.shape[1]
            assert self.cur_len + n_new <= self.max_seq_len, \
                f"Cache overflow: {self.cur_len} + {n_new} > {self.max_seq_len}"
    
            self.k[:, self.cur_len:self.cur_len + n_new, :] = k_new
            self.v[:, self.cur_len:self.cur_len + n_new, :] = v_new
            self.cur_len += n_new
    
        def get(self):
            """
            Return all cached keys and values up to current length.
    
            Returns:
                k: (n_heads, cur_len, d_k)
                v: (n_heads, cur_len, d_k)
            """
            return self.k[:, :self.cur_len, :], self.v[:, :self.cur_len, :]
    
    
    class CachedAttention:
        """
        Multi-head attention with KV cache support.
    
        Supports two modes:
        1. Prefill: process the full prompt at once (cache everything)
        2. Decode: process one token at a time (append to cache)
        """
    
        def __init__(self, d_model, n_heads, max_seq_len=512):
            assert d_model % n_heads == 0
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_k = d_model // n_heads
            self.max_seq_len = max_seq_len
    
            # Projection weights (random init for demo)
            scale = np.sqrt(2.0 / d_model)
            self.W_Q = np.random.randn(d_model, d_model) * scale
            self.W_K = np.random.randn(d_model, d_model) * scale
            self.W_V = np.random.randn(d_model, d_model) * scale
            self.W_O = np.random.randn(d_model, d_model) * scale
    
            # One KV cache per head
            self.cache = KVCache(n_heads, self.d_k, max_seq_len)
    
        def _split_heads(self, X):
            """(seq_len, d_model) -> (n_heads, seq_len, d_k)"""
            seq_len = X.shape[0]
            X = X.reshape(seq_len, self.n_heads, self.d_k)
            return X.transpose(1, 0, 2)
    
        def _merge_heads(self, X):
            """(n_heads, seq_len, d_k) -> (seq_len, d_model)"""
            X = X.transpose(1, 0, 2)
            return X.reshape(X.shape[0], self.d_model)
    
        def _attention_with_cache(self, Q_h, K_h, V_h):
            """
            Compute attention for one head using cached K, V.
    
            Q_h: (1, d_k) -- single query token
            K_h: (cur_len, d_k) -- all cached keys
            V_h: (cur_len, d_k) -- all cached values
    
            Returns: (1, d_k)
            """
            d_k = Q_h.shape[-1]
            scores = Q_h @ K_h.T / np.sqrt(d_k)   # (1, cur_len)
            weights = softmax(scores, axis=-1)      # (1, cur_len)
            return weights @ V_h                    # (1, d_k)
    
        def forward_prefill(self, X):
            """
            Prefill phase: process the entire prompt, populate the cache.
    
            X: (prompt_len, d_model)
    
            Returns: (prompt_len, d_model) -- attention output
            """
            seq_len = X.shape[0]
    
            # Compute Q, K, V for all tokens
            Q = X @ self.W_Q  # (prompt_len, d_model)
            K = X @ self.W_K
            V = X @ self.W_V
    
            # Split heads
            Q_h = self._split_heads(Q)  # (n_heads, prompt_len, d_k)
            K_h = self._split_heads(K)
            V_h = self._split_heads(V)
    
            # Populate cache with all prompt keys/values
            self.cache.append(K_h, V_h)
    
            # Compute full attention (all tokens attend to each other)
            outputs = []
            for i in range(self.n_heads):
                d_k = Q_h[i].shape[-1]
                scores = Q_h[i] @ K_h[i].T / np.sqrt(d_k)
                weights = softmax(scores, axis=-1)
                outputs.append(weights @ V_h[i])
    
            output = self._merge_heads(np.stack(outputs, axis=0))
            return output @ self.W_O
    
        def forward_decode(self, x):
            """
            Decode phase: process a single new token, append to cache.
    
            x: (d_model,) -- single token embedding
    
            Returns: (d_model,) -- attention output for this token
            """
            # Compute Q, K, V for just this one token
            q = x @ self.W_Q   # (d_model,)
            k = x @ self.W_K
            v = x @ self.W_V
    
            # Split into heads: (n_heads, d_k)
            q_h = q.reshape(self.n_heads, self.d_k)
            k_h = k.reshape(self.n_heads, self.d_k)
            v_h = v.reshape(self.n_heads, self.d_k)
    
            # Append new K, V to cache
            self.cache.append(k_h, v_h)
    
            # Get all cached K, V
            K_cached, V_cached = self.cache.get()  # (n_heads, cur_len, d_k)
    
            # Compute attention for each head
            outputs = []
            for i in range(self.n_heads):
                out = self._attention_with_cache(q_h[i], K_cached[i], V_cached[i])
                outputs.append(out)
    
            output = np.concatenate(outputs)  # (d_model,)
            return output @ self.W_O
    
        def reset(self):
            """Clear the cache for a new sequence."""
            self.cache.cur_len = 0
    
    
    # --- Demo ---
    if __name__ == "__main__":
        d_model, n_heads, max_len = 64, 4, 128
        attn = CachedAttention(d_model, n_heads, max_len)
    
        # Simulate a prompt of 5 tokens
        prompt = np.random.randn(5, d_model).astype(np.float32)
    
        # Prefill: process entire prompt
        out_prefill = attn.forward_prefill(prompt)
        print(f"Prefill output shape: {out_prefill.shape}")
        print(f"Cache length after prefill: {attn.cache.cur_len}")
    
        # Decode: generate 3 tokens one at a time
        for step in range(3):
            new_token = np.random.randn(d_model).astype(np.float32)
            out_decode = attn.forward_decode(new_token)
            print(f"Decode step {step + 1}: output shape {out_decode.shape}, "
                  f"cache length {attn.cache.cur_len}")
    
    ```

=== "Step-by-Step"

    ### 1. Pre-allocation

    The `KVCache` allocates arrays of shape `(n_heads, max_seq_len, d_k)` upfront. This avoids repeated memory allocation during generation, which would cause latency spikes. The `cur_len` pointer tracks how much of the buffer is used.

    ### 2. Prefill

    The entire prompt is processed in one forward pass. All keys and values are computed and appended to the cache. This is the only time we compute K, V for the prompt tokens — they're never recomputed.

    ```python
        def forward_prefill(self, X):
            """
            Prefill phase: process the entire prompt, populate the cache.
            X: (prompt_len, d_model)
            Returns: (prompt_len, d_model) -- attention output
            """
            seq_len = X.shape[0]
            # Compute Q, K, V for all tokens
            Q = X @ self.W_Q  # (prompt_len, d_model)
            K = X @ self.W_K
            V = X @ self.W_V
            # Split heads
            Q_h = self._split_heads(Q)  # (n_heads, prompt_len, d_k)
            K_h = self._split_heads(K)
            V_h = self._split_heads(V)
            # Populate cache with all prompt keys/values
            self.cache.append(K_h, V_h)
            # Compute full attention (all tokens attend to each other)
            outputs = []
            for i in range(self.n_heads):
                d_k = Q_h[i].shape[-1]
                scores = Q_h[i] @ K_h[i].T / np.sqrt(d_k)
                weights = softmax(scores, axis=-1)
                outputs.append(weights @ V_h[i])
            output = self._merge_heads(np.stack(outputs, axis=0))
            return output @ self.W_O
    ```

    ### 3. Decode

    For each new token, we compute only its Q, K, V (a single row, not a matrix). The new K, V get appended to the cache. The query attends against the full cache (all previous tokens plus the new one).

    ```python
        def forward_decode(self, x):
            """
            Decode phase: process a single new token, append to cache.
            x: (d_model,) -- single token embedding
            Returns: (d_model,) -- attention output for this token
            """
            # Compute Q, K, V for just this one token
            q = x @ self.W_Q   # (d_model,)
            k = x @ self.W_K
            v = x @ self.W_V
            # Split into heads: (n_heads, d_k)
            q_h = q.reshape(self.n_heads, self.d_k)
            k_h = k.reshape(self.n_heads, self.d_k)
            v_h = v.reshape(self.n_heads, self.d_k)
            # Append new K, V to cache
            self.cache.append(k_h, v_h)
            # Get all cached K, V
            K_cached, V_cached = self.cache.get()  # (n_heads, cur_len, d_k)
            # Compute attention for each head
            outputs = []
            for i in range(self.n_heads):
                out = self._attention_with_cache(q_h[i], K_cached[i], V_cached[i])
                outputs.append(out)
            output = np.concatenate(outputs)  # (d_model,)
            return output @ self.W_O
    ```

    ### 4. Why This Works

    In causal (autoregressive) attention, token $t$ only attends to tokens $1, \ldots, t$. The keys and values for tokens $1, \ldots, t-1$ are identical whether we compute them from scratch or read them from the cache. The cache just avoids the redundant work.



## Complexity Analysis

| Metric | Without Cache | With Cache |
|--------|---------------|------------|
| Prefill compute | $O(P^2 d)$ | $O(P^2 d)$ |
| Decode per token | $O(t \cdot d)$ | $O(t \cdot d)$ |
| Total decode ($T$ tokens) | $O(T^2 d)$ (recompute all) | $O(T \cdot P \cdot d)$ |
| Memory per layer | $O(1)$ | $O(P + T) \cdot n_h \cdot d_k$ |

!!! warning "Memory is the Bottleneck"
    For a 70B model with 80 layers, 64 heads, $d_k = 128$, sequence length 4096, FP16: $80 \times 2 \times 64 \times 128 \times 4096 \times 2 \text{ bytes} \approx 10.7 \text{ GB}$. This is why techniques like GQA (Grouped Query Attention) and MQA (Multi-Query Attention) exist — they reduce the number of KV heads.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - The KV cache trades memory for compute — a classic space-time tradeoff
    - Without it, generation is $O(T^3)$ total; with it, $O(T^2)$
    - Preffill is compute-bound (matrix ops); decode is memory-bound (bandwidth to read cache)
    - Memory grows linearly with sequence length, which is why long-context models need special handling
    - GQA/MQA reduce KV heads to shrink cache size

**Common question phrasings:**

- "Explain the KV cache and why it matters for inference."
- "What's the difference between the prefill and decode phases?"
- "How much memory does the KV cache use for a given model?"

## Common Follow-Up Questions

- **Q: What happens when the cache fills up?**
  A: You either truncate (drop oldest tokens), use sliding window attention, or implement more complex eviction strategies (e.g., H2O, StreamingLLM).

- **Q: Can you use the KV cache during training?**
  A: Not for standard training — all tokens are processed in parallel. But during RLHF/online RL where you generate sequences and then score them, you can cache KVs during generation.

- **Q: What is paged attention (vLLM)?**
  A: PagedAttention divides the KV cache into fixed-size blocks (like OS pages) and uses a block table for indirection. This eliminates memory fragmentation and enables dynamic memory sharing across requests.

## Common Mistakes & Bugs

!!! warning "Watch Out"
    - **Wrong dimension for append**: K, V should be `(n_heads, seq_len, d_k)`, not `(seq_len, n_heads, d_k)`. The head dimension must be first for per-head indexing.
    - **Forgetting to append before attend**: The new token's K, V must be appended to the cache BEFORE computing attention, so it can attend to itself (in non-causal setups) or so the next token can attend to it.
    - **Not resetting between sequences**: If you reuse the cache object across different prompts without resetting `cur_len`, you get cross-contamination.
    - **Cache memory blowup**: For long sequences, the cache can exceed GPU memory. Always calculate the expected cache size: $2 \times L \times n_h \times d_k \times S \times 2$ bytes (FP16).
    - **Inconsistent causal mask**: With a cache, the mask shape changes each step. Token $t$ attends to positions $0, \ldots, t$ (length $t+1$), not the full sequence length.

## Connections

- **Prerequisite:** [Attention Mechanism](../../coding/implement-from-scratch/attention-mechanism.md) — KV cache is an optimization of standard attention
- **Related:** [BPE Tokenizer](bpe-tokenizer.md) — tokenization feeds into the model that uses the KV cache
- **Next:** [RoPE Encoding](rope-encoding.md) — position encoding must be applied correctly with cached keys

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the main purpose of the KV cache during autoregressive text generation?", "options": ["To store the model weights for faster loading", "To avoid recomputing key and value tensors for previous tokens at each generation step, reducing total compute from O(T³) to O(T²)", "To compress the output sequence for memory efficiency", "To parallelize the generation of multiple tokens simultaneously"], "correct": 1, "explanation": "Without a KV cache, generating T tokens requires recomputing all keys and values from scratch at each step, resulting in O(T³) total attention compute. The cache stores previously computed K and V tensors so each new token only computes its own Q, K, V and attends against the cached context, reducing total to O(T²)."}, {"question": "What is the difference between the prefill and decode phases of LLM inference?", "options": ["Prefill processes the prompt in one forward pass, populating the KV cache; decode generates one token at a time, appending to the cache", "Prefill is for training and decode is for inference", "Prefill handles short prompts and decode handles long prompts", "Prefill runs on CPU and decode runs on GPU"], "correct": 1, "explanation": "The prefill phase processes the entire prompt in one forward pass, computing and caching all keys and values. The decode phase generates tokens one at a time — each step computes Q, K, V for only the new token, appends K and V to the cache, and attends against the full cached context. Prefill is compute-bound; decode is memory-bound."}, {"question": "For a 70B parameter model with 80 layers, 64 KV heads, d_k=128, sequence length 4096, and FP16 precision, approximately how much memory does the KV cache require?", "options": ["~1 GB", "~5 GB", "~10.7 GB", "~50 GB"], "correct": 2, "explanation": "Memory = 2 (K and V) × 80 layers × 64 heads × 128 (d_k) × 4096 (seq_len) × 2 bytes (FP16) = 2 × 80 × 64 × 128 × 4096 × 2 ≈ 10.7 GB. This is why techniques like GQA and MQA exist — they reduce the number of KV heads to shrink cache size."}, {"question": "Why must the new token&#39;s key and value be appended to the KV cache before computing attention during the decode step?", "options": ["It is a bug — they should be appended after attention", "So the new token can attend to itself in non-causal setups, and so the next token can attend to it", "To maintain the correct sequence length for matrix dimensions", "To satisfy the memory alignment requirements of the cache"], "correct": 1, "explanation": "The new token&#39;s K and V must be in the cache before computing attention so that (1) in non-causal setups, the token can attend to itself, and (2) the next decode step can attend to this token. If appended after, the attention computation would miss the current token&#39;s contribution."}, {"question": "What is PagedAttention and what problem does it solve?", "options": ["A technique that pages the model weights between CPU and GPU memory", "A method that divides the KV cache into fixed-size blocks with a block table for indirection, eliminating memory fragmentation from variable-length sequences", "An attention mechanism that only attends to a paged subset of tokens", "A compression algorithm for reducing KV cache precision"], "correct": 1, "explanation": "PagedAttention (used in vLLM) manages KV cache memory like OS virtual memory — it divides the cache into fixed-size blocks and uses a block table for address translation. This eliminates internal and external fragmentation from variable-length sequences and enables dynamic memory sharing across requests, significantly improving GPU memory utilization."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q.dot(K.T) / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    weights = softmax(scores)
    return weights.dot(V), weights

# Simple transformer layer
np.random.seed(42)
d_model = 8
seq_len = 5

# Random weights
W_Q = np.random.randn(d_model, d_model) * 0.1
W_K = np.random.randn(d_model, d_model) * 0.1
W_V = np.random.randn(d_model, d_model) * 0.1

# Input sequence
X = np.random.randn(seq_len, d_model)

print('=== WITHOUT KV CACHE ===')
print(f'Processing all {seq_len} tokens at once')
output_full, _ = attention(X.dot(W_Q), X.dot(W_K), X.dot(W_V))
print(f'Output shape: {output_full.shape}')
print()

print('=== WITH KV CACHE ===')
# Prefill: process all tokens
K_cache = X.dot(W_K)
V_cache = X.dot(W_V)
print(f'Prefill: cached K shape = {K_cache.shape}, V shape = {V_cache.shape}')

# Decode: new token attends to cache
new_token = np.random.randn(1, d_model)
q_new = new_token.dot(W_Q)
k_new = new_token.dot(W_K)
v_new = new_token.dot(W_V)

# Append to cache
K_cache = np.vstack([K_cache, k_new])
V_cache = np.vstack([V_cache, v_new])

# Attend against full cache
output_new, _ = attention(q_new, K_cache, V_cache)
print(f'Decode: new output shape = {output_new.shape}')
print(f'Cache size after decode: K={K_cache.shape}, V={V_cache.shape}')
print()

print('=== COMPUTE COMPARISON ===')
print(f'Without cache: {seq_len} tokens processed together')
print(f'With cache: {seq_len} tokens prefill + 1 token decode')
print(f'For T tokens: without cache = O(T^2), with cache = O(T) per step')
"></div>

<div class="flashcard-deck" data-deck-id="kv-cache" data-cards='[{"front": "What is the main purpose of the KV cache during autoregressive generation?", "back": "To avoid recomputing key and value tensors for previous tokens at each step, reducing total compute from O(T^3) to O(T^2)."}, {"front": "What is the difference between prefill and decode phases?", "back": "Prefill processes the entire prompt in one forward pass, populating the cache. Decode generates one token at a time, appending to the cache."}, {"front": "How much GPU memory does a KV cache use for a 70B model with 80 layers, 64 heads, d_k=128, seq_len=4096 in FP16?", "back": "Approximately 10.7 GB: 2 x 80 x 64 x 128 x 4096 x 2 bytes. This is why GQA and MQA exist to reduce KV heads."}, {"front": "Why must cached keys already have RoPE applied?", "back": "Cached keys retain their RoPE encoding from their original position. New queries get RoPE at the current position, and the dot product naturally produces the correct relative distance."}, {"front": "What is the memory-to-compute tradeoff of the KV cache?", "back": "Memory grows linearly with sequence length (O(T) per layer). Compute drops from O(T^2) to O(T) per decode step since K,V are not recomputed."}, {"front": "What happens when the KV cache fills up?", "back": "Strategies include truncation (drop oldest tokens), sliding window attention, or advanced eviction (H2O, StreamingLLM)."}, {"front": "What is paged attention as used in vLLM?", "back": "PagedAttention divides the KV cache into fixed-size blocks (like OS pages) with a block table for indirection, eliminating memory fragmentation."}]'></div>

