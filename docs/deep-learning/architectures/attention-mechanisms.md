---
title: Attention Mechanisms
tags:
  - deep-learning
  - architectures
  - attention
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Attention Mechanisms

Attention allows models to dynamically focus on relevant parts of the input when producing each element of the output, replacing fixed-size bottleneck representations with flexible, content-dependent information retrieval.

## TL;DR

Attention replaces the fixed-size bottleneck — instead of compressing everything into one vector, it lets every token dynamically retrieve from every other token. It computes a weighted sum of values, where the weights come from compatibility between queries and keys. Self-attention lets a sequence attend to itself; cross-attention bridges between sequences. Multi-head attention runs multiple independent operations in parallel, capturing different relationship types simultaneously.

## Intuition

When you translate a sentence, you don't compress the entire source into one fixed vector and then translate from that. Instead, for each word you generate, you look back at the source and "attend" to the most relevant words. Attention is a soft dictionary lookup: given a query ("what am I looking for?"), you compute similarity with all keys ("what's available?"), and retrieve a weighted combination of values ("the actual content").

Think of it like a search engine: the query is your search term, keys are document titles, values are document contents, and attention weights are the relevance scores. Unlike a hard lookup that returns one result, attention softly retrieves from all entries, weighted by relevance.

## How It Works

### General Framework

All attention mechanisms share a common structure. Given:
- **Queries** $Q$: what we're looking for
- **Keys** $K$: what we're matching against
- **Values** $V$: what we want to retrieve

Attention computes a weighted sum over all positions — the weight each position gets depends on how relevant it is to the current query. The output is:

$$\text{Attention}(Q, K, V) = \sum_i \alpha_i v_i$$

The weights $\alpha_i$ come from comparing each query against each key, and the sum blends the values accordingly. Different attention variants compute this compatibility differently.

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a librarian helping you find information. You hand over a search query **Q** describing what you need. The library has books labeled with subject keys **K**, and inside each book are the actual pages of content **V**. The librarian compares your query to every book's subject label, figures out how relevant each book is, and then hands you a blended summary pulled from all the books — weighted by relevance. The formula **Attention(Q, K, V)** = sum of **αᵢvᵢ** does exactly this: **αᵢ** measures how well your query matches each key, and **vᵢ** is the content you retrieve from that position. This is why attention beats a single summary vector — you get a custom blend every time.

### Dot-Product Attention

The most common variant, used in Transformers:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

???+ eli5 "🧸 Explain Like I'm 5"
    Two people at a party try to find out who has what they need. Each person holds a name tag **Q** (what they want) and a label **K** (what they offer). They walk around comparing name tags: each pair shakes hands and gets a handshake score — that is **QKᵀ**. But when there are many people, these scores can get really big, so we divide by the square root of the key dimension **√dₖ** to keep things balanced. Then **softmax** turns those scores into percentages that add up to 1. Finally, you take a weighted blend of what each person actually has (**V**), and that is the result. The division by **√dₖ** prevents the percentages from becoming too extreme, which would make learning stuck.

**Matrix dimension walkthrough** for a single head:

```text
Input:  X ∈ ℝ^(n × d_model)  — sequence of n tokens, each d_model dimensional

Project:
  Q = X @ W_Q    W_Q ∈ ℝ^(d_model × d_k)   →  Q ∈ ℝ^(n × d_k)
  K = X @ W_K    W_K ∈ ℝ^(d_model × d_k)   →  K ∈ ℝ^(n × d_k)
  V = X @ W_V    W_V ∈ ℝ^(d_model × d_v)   →  V ∈ ℝ^(n × d_v)

Compute scores:
  Q @ K^T       (n × d_k) @ (d_k × n)       →  S ∈ ℝ^(n × n)
  S / √d_k                                    →  S' ∈ ℝ^(n × n)

Mask (optional):
  Add -∞ to positions that should be ignored (e.g., future tokens in decoder)

Softmax:
  softmax(S', axis=-1)                        →  A ∈ ℝ^(n × n)
  Each row sums to 1. A[i,j] = how much position i attends to position j.

Weighted sum:
  A @ V           (n × n) @ (n × d_v)        →  Output ∈ ℝ^(n × d_v)
```

**Why scale by $\sqrt{d_k}$?** If $q$ and $k$ are independent random vectors with mean 0 and variance 1, then $q \cdot k$ has mean 0 and variance $d_k$. Dividing by $\sqrt{d_k}$ normalizes the variance to 1, preventing the softmax from saturating.

### Additive Attention (Bahdanau Attention)

Used in the original seq2seq attention paper. Computes compatibility with a small feed-forward network:

$$e_{ij} = v^T \tanh(W_a s_{i-1} + U_a h_j)$$

We normalize these scores across all encoder positions with a softmax to get the attention weights:

$$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_k \exp(e_{ik})}$$

???+ eli5 "/tiny Explain Like I'm 5"
    Instead of a simple handshake, think of a judge scoring a talent show. The decoder holds a question **s_{i-1}** about what it needs. Each encoder position holds a candidate answer **h_j**. The judge runs both through a small neural network — that is **W_a** and **U_a** — and squashes the result with **tanh** to get a raw score **e_{ij}**. Then **softmax** turns those scores into percentages that add up to 1, giving you **α_{ij}**, the attention weight. The bigger the weight, the more the decoder borrows from that encoder position.

**Variables:**
- $s_{i-1}$: Decoder state at step $i-1$ (the query)
- $h_j$: Encoder state at position $j$ (the key)
- $W_a, U_a$: Learnable projection matrices
- $v$: Learnable vector
- $e_{ij}$: Raw compatibility score (scalar)
- $\alpha_{ij}$: Attention weight

Additive attention is more expensive than dot-product attention (requires a forward pass through a small network per pair), but can handle keys and queries of different dimensions.

### Scaled Dot-Product vs Additive

| Aspect | Dot-Product | Additive |
|---|---|---|
| Computation | Matrix multiply (highly optimized) | Per-pair feed-forward |
| Dimensions | Requires $d_k = d_q$ | Can handle different dims |
| Speed | Much faster on GPU | Slower |
| Performance | Nearly identical in practice | Slightly better in some cases |
| Usage | Transformers (standard) | Seq2seq with attention (legacy) |

### Self-Attention

Self-attention is when $Q$, $K$, and $V$ all come from the same sequence:

$$Q = XW^Q, \quad K = XW^K, \quad V = XW^V$$

???+ eli5 "🧸 Explain Like I'm 5"
    A classroom of students all sit in a circle. Each student has a question **Q**, a label **K**, and something to share **V**. Everyone compares their question to everyone else's label — including their own. The projection matrices **W^Q**, **W^K**, and **W^V** are like three different pairs of glasses: they let the same input **X** be viewed as a question, a label, or a contribution. Because all three come from the same sentence, every word can look at every other word and pull in relevant context — that is the power of self-attention.

Each position in the sequence attends to every other position (including itself). This allows the model to capture long-range dependencies directly, without passing information through intermediate positions.

**Self-attention in the encoder**: Bidirectional — every position can attend to every other position.

**Self-attention in the decoder**: Causal (masked) — position $i$ can only attend to positions $\leq i$. This prevents information leakage during autoregressive generation.

### Cross-Attention

Cross-attention is when $Q$ comes from one sequence and $K$, $V$ come from another:

$$Q = YW^Q \quad (\text{from decoder}), \quad K = XW^K, \quad V = XW^V \quad (\text{from encoder})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine two teams on a game show. The decoder team has questions **Q** generated from the output it is building, projected through **W^Q**. The encoder team holds the answers **K** and **V** from the input it already processed, projected through **W^K** and **W^V**. Cross-attention lets the decoder's questions query the encoder's answers directly — that is how a translator decides which source word matters when generating each target word.

This is how the decoder "reads" the encoder output. The decoder queries the encoder's key-value pairs, retrieving relevant information for each generation step.

**Cross-attention dimensions:**
```text
Decoder output:  Y ∈ ℝ^(m × d_model)   — m decoder tokens
Encoder output:  X ∈ ℝ^(n × d_model)   — n encoder tokens

Q = Y @ W_Q    →  Q ∈ ℝ^(m × d_k)     — m queries
K = X @ W_K    →  K ∈ ℝ^(n × d_k)     — n keys
V = X @ W_V    →  V ∈ ℝ^(n × d_v)     — n values

Scores: Q @ K^T   (m × d_k) @ (d_k × n)  →  ℝ^(m × n)
Output: A @ V     (m × n) @ (n × d_v)     →  ℝ^(m × d_v)
```

### Multi-Head Attention

Instead of one attention operation with dimension $d_{\text{model}}$, run $h$ parallel operations with dimension $d_k = d_{\text{model}} / h$:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$$

Each head computes its own attention using separate learned projections:

$$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of one person doing all the analysis, imagine a panel of **h** specialists. Each specialist gets their own view of the problem through their personal projection matrices **W_i^Q**, **W_i^K**, and **W_i^V** — like different reading glasses. Each head computes attention independently and produces a different slice of insight. Then **Concat** stacks all those slices together, and a final projection **W^O** blends them into one unified answer. This lets the model track syntax, meaning, and position all at once, rather than forcing everything through a single lens.

**Multi-head dimensions:**
```text
d_model = 512, h = 8, d_k = d_v = 64

Per head:
  Q_i = Q @ W_i^Q   (n × 512) @ (512 × 64)  →  (n × 64)
  K_i = K @ W_i^K   (n × 512) @ (512 × 64)  →  (n × 64)
  V_i = V @ W_i^V   (n × 512) @ (512 × 64)  →  (n × 64)
  head_i = softmax(Q_i @ K_i^T / 8) @ V_i    →  (n × 64)

Concat:
  [head_1; ...; head_8]                        →  (n × 512)

Output projection:
  Concat @ W^O   (n × 512) @ (512 × 512)     →  (n × 512)
```

**Grouped-Query Attention (GQA)**: A modern optimization where multiple query heads share the same key-value head. Used in LLaMA 2/3 and Mistral. Reduces KV-cache size and speeds inference.

$$\text{GQA: } h_q \text{ query heads, } h_{kv} \text{ key-value heads (} h_{kv} < h_q \text{)}$$

This reduces memory and speeds inference while preserving most of the expressivity of full multi-head attention.

### Attention Patterns

Different heads learn different attention patterns:
- **Diagonal**: Attending to the same position (self-attention to current token)
- **Vertical**: Attending to a specific position regardless of query (e.g., [CLS] token, sentence separator)
- **Block-diagonal**: Attending within local blocks (phrase-level attention)
- **Band-diagonal**: Attending to nearby positions (local/n-gram patterns)
- **Global**: Attending to all positions equally (averaging)

## Key Equations

### Scaled Dot-Product Attention

The core attention equation computes a weighted sum where the weights come from scaled dot-product similarity:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a radio dial and many stations. Your query **Q** is the frequency you tune to, each key **K** is a station's frequency, and each value **V** is the song that station plays. You measure how close your frequency is to each station's — that is **QKᵀ** — and divide by **√dₖ** so no station dominates just because the signal is loud. **softmax** turns those closeness scores into dial positions between 0 and 1, and you mix the songs accordingly. The result is a custom playlist built from the most relevant stations.

In per-position form, this gives the attention weight from query position $i$ to key position $j$:

### Attention Score Computation

This computes the normalized similarity between each query and every key:

$$\alpha_{ij} = \frac{\exp(q_i^T k_j / \sqrt{d_k})}{\sum_{l=1}^{n} \exp(q_i^T k_l / \sqrt{d_k})}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Zoom into one person in the crowd. That person's query **qᵢ** shakes hands with every other person's key **kⱼ**, and each handshake produces a raw score **qᵢᵀkⱼ / √dₖ**. We push each score through **exp** to make negatives vanish and positives pop, then divide by the sum of all **exp** scores so the weights **αᵢⱼ** add up to exactly 1. The result is a neat percentage: how much attention position **i** pays to position **j**.

**Variables:**
- $q_i$: Query vector for position $i$
- $k_j$: Key vector for position $j$
- $\alpha_{ij}$: Attention weight from position $i$ to position $j$
- $n$: Sequence length
- $d_k$: Key dimension

### Cross-Attention Output

Each output position is the weighted combination of all encoder values:

$$o_i = \sum_{j=1}^{n} \alpha_{ij} v_j$$

where $\alpha_{ij}$ depends on the query from the decoder position $i$ and all encoder keys.

???+ eli5 "🧸 Explain Like I'm 5"
    After the percentages are set, you blend the actual content. Each value **vⱼ** is a piece of information, and its weight **αᵢⱼ** says how much to include. The output **oᵢ** is the final cocktail: every ingredient contributes in proportion to how relevant it is. That is why cross-attention lets the decoder cherry-pick the right pieces from the encoder — the weights decide who gets poured in and how much.

### Number of Attention Parameters

The total parameter count comes from all the projection matrices:

$$\text{Params} = h \times (d_{\text{model}} \times d_k + d_{\text{model}} \times d_k + d_{\text{model}} \times d_v) + d_{\text{model}}^2$$

???+ eli5 "🧸 Explain Like I'm 5"
    Every head needs three projection matrices — one each for **Q**, **K**, and **V** — plus a final output matrix **W^O** that stitches the heads back together. With **h** heads and model dimension **d_model**, the count is **h** copies of three small matrices, plus one big square matrix. When **d_k = d_v = d_model / h**, this simplifies to about **4 × d_model²** parameters — a compact footprint for a mechanism that lets every token talk to every other token.

For $d_k = d_v = d_{\text{model}} / h$: simplifies to $4 d_{\text{model}}^2$ (three input projections + one output projection).

## Code Implementation

### PyTorch

```python
import torch
import torch.nn as nn
import math

class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super().__init__()
        self.scale = math.sqrt(d_k)

    def forward(self, Q, K, V, mask=None):
        """
        Q: (batch, heads, n, d_k)
        K: (batch, heads, m, d_k)
        V: (batch, heads, m, d_v)
        mask: (batch, 1, n, m) or (batch, 1, 1, m) broadcastable
        """
        scores = (Q @ K.transpose(-2, -1)) / self.scale  # (B, h, n, m)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = torch.softmax(scores, dim=-1)  # (B, h, n, m)
        return attn_weights @ V, attn_weights          # (B, h, n, d_v)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attention = ScaledDotProductAttention(self.d_k)

    def forward(self, query, key, value, mask=None):
        """
        query: (B, n, d_model) — in self-attention, same as key/value
        key:   (B, m, d_model)
        value: (B, m, d_model)
        """
        B = query.size(0)

        # Project and reshape to (B, heads, seq_len, d_k)
        Q = self.W_q(query).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(B, -1, self.num_heads, self.d_v).transpose(1, 2)

        out, attn_weights = self.attention(Q, K, V, mask)

        # Concatenate heads and project
        out = out.transpose(1, 2).contiguous().view(B, -1, self.num_heads * self.d_v)
        return self.W_o(out), attn_weights


def create_causal_mask(seq_len, device=None):
    """Creates a lower-triangular causal mask."""
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)
```

### From Scratch (NumPy)

```python
import numpy as np

def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q: (heads, n, d_k)
    K: (heads, m, d_k)
    V: (heads, m, d_v)
    mask: (1, n, m) or broadcastable
    Returns: (heads, n, d_v), (heads, n, m)
    """
    d_k = Q.shape[-1]
    scores = Q @ np.swapaxes(K, -2, -1) / np.sqrt(d_k)  # (heads, n, m)

    if mask is not None:
        scores = np.where(mask, scores, -1e9)

    weights = softmax(scores, axis=-1)   # (heads, n, m)
    output = weights @ V                  # (heads, n, d_v)
    return output, weights


def multi_head_attention(x, W_q, W_k, W_v, W_o, num_heads):
    """
    Self-attention: Q, K, V all from x.
    x: (batch, seq_len, d_model)
    W_q, W_k, W_v: (d_model, d_model)
    W_o: (d_model, d_model)
    """
    B, N, D = x.shape
    d_k = D // num_heads

    # Project
    Q = x @ W_q  # (B, N, D)
    K = x @ W_k
    V = x @ W_v

    # Reshape: (B, N, D) → (B, N, h, d_k) → (B, h, N, d_k)
    Q = Q.reshape(B, N, num_heads, d_k).transpose(0, 2, 1, 3)
    K = K.reshape(B, N, num_heads, d_k).transpose(0, 2, 1, 3)
    V = V.reshape(B, N, num_heads, d_k).transpose(0, 2, 1, 3)

    # Attention per head (batched)
    out, weights = scaled_dot_product_attention(Q, K, V)

    # Concatenate heads: (B, h, N, d_k) → (B, N, h*d_k) = (B, N, D)
    out = out.transpose(0, 2, 1, 3).reshape(B, N, D)
    return out @ W_o, weights


def cross_attention(decoder_out, encoder_out, W_q, W_k, W_v, W_o, num_heads):
    """
    Cross-attention: Q from decoder, K/V from encoder.
    decoder_out: (B, m, d_model)
    encoder_out: (B, n, d_model)
    """
    B, M, D = decoder_out.shape
    N = encoder_out.shape[1]
    d_k = D // num_heads

    Q = (decoder_out @ W_q).reshape(B, M, num_heads, d_k).transpose(0, 2, 1, 3)
    K = (encoder_out @ W_k).reshape(B, N, num_heads, d_k).transpose(0, 2, 1, 3)
    V = (encoder_out @ W_v).reshape(B, N, num_heads, d_k).transpose(0, 2, 1, 3)

    out, weights = scaled_dot_product_attention(Q, K, V)
    out = out.transpose(0, 2, 1, 3).reshape(B, M, D)
    return out @ W_o, weights
```

## Interview Angle

**What interviewers ask:**
- "Walk me through the matrix dimensions in multi-head attention." — This is the most common question. You should be able to trace from input $(n, d_{\text{model}})$ through projections, reshaping, attention scores, softmax, weighted sum, concatenation, and output projection.
- "Why do we need the $\sqrt{d_k}$ scaling?" — Variance of dot product grows with $d_k$; scaling keeps softmax in a regime with useful gradients.
- "What's the difference between self-attention and cross-attention?" — Self: Q, K, V from same sequence. Cross: Q from one sequence, K, V from another. Self-attention captures intra-sequence dependencies; cross-attention links two sequences.
- "How does causal masking work?" — Set future positions to $-\infty$ before softmax. After softmax, those positions get zero weight. This ensures autoregressive generation doesn't peek ahead.

**What they look for:**
- Precise matrix dimension tracking (this is how interviewers verify you truly understand the mechanism)
- Understanding of why attention is a soft lookup, not a weighted average
- Knowledge of computational complexity and its implications
- Awareness of modern variants (GQA, flash attention, sliding window)

## Common Follow-Up Questions

1. **Can attention weights be interpreted as importance?** — Partially. High weights indicate the model found that connection useful, but attention is not explanation. A position can have high attention weight and still contribute little to the output (if the value vector is small).
2. **What is flash attention?** — An IO-aware exact attention algorithm that tiles the computation to avoid materializing the full $n \times n$ attention matrix in HBM. Uses online softmax to compute attention in blocks. Same result, 2-4x faster, $O(n)$ memory.
3. **What happens if you remove the output projection $W^O$?** — The heads' outputs are concatenated but never mixed. Each head operates independently, and the model can't learn cross-head interactions. $W^O$ is essential for combining head outputs.
4. **How does attention handle padding?** — Apply a padding mask: set attention scores to $-\infty$ for positions where the key is a padding token. This ensures padding tokens receive zero attention weight.

## Common Mistakes & Misconceptions

- **Confusing attention weights with feature importance**: Attention weights show which positions the model "looks at," not which positions are causally important. Gradient-based methods are more reliable for attribution.
- **Forgetting the mask before softmax**: The mask must be applied **before** softmax (setting values to $-\infty$), not after. Applying after softmax doesn't zero out the weights properly.
- **Not handling the batch dimension correctly**: A common implementation bug is forgetting to broadcast the mask across the batch and head dimensions.
- **Thinking attention replaces the feed-forward layer**: Attention mixes information across positions; the FFN processes each position independently. Both are necessary — attention for context, FFN for transformation.
- **Assuming more heads always helps**: With fixed $d_{\text{model}}$, more heads means smaller $d_k$ per head. Very small $d_k$ limits each head's capacity. There's a sweet spot (typically $d_k = 64$).

## Connections

- **[Transformers](transformers.md)**: The full Transformer architecture built from attention, FFN, and residual connections.
- **[RNNs/LSTMs/GRUs](rnns-lstms-grus.md)**: Attention was originally developed to help RNNs handle long sequences. Understanding the seq2seq bottleneck motivates why attention was invented.
- **[CNNs](cnns.md)**: Convolution is a restricted form of attention with a fixed local window. Deformable attention bridges the gap.
- **[Graph Neural Networks](graph-neural-networks.md)**: Graph attention networks (GAT) use attention to weight messages from neighboring nodes.
- **[State Space Models](state-space-models.md)** — Replaces the quadratic attention mechanism with linear-time state-space layers, trading global context for efficiency.

## Where to go next

- Continue your journey with [Transformers](transformers.md)
- Explore [RNNs, LSTMs & GRUs](rnns-lstms-grus.md)
- See [Attention Variants](../../genai/llm-internals/attention-variants.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In cross-attention, where do Q, K, and V come from?", "options": ["Q, K, V all come from the same sequence", "Q comes from the decoder, K and V come from the encoder", "K comes from the decoder, Q and V come from the encoder", "Q comes from the encoder, K and V come from the decoder"], "correct": 1, "explanation": "Cross-attention lets one sequence attend to another. The queries come from the decoder (the sequence generating output), while the keys and values come from the encoder (the sequence being read). This is how the decoder retrieves relevant information from the input."}, {"question": "What happens if you remove the output projection W^O from multi-head attention?", "options": ["The model runs faster with identical quality", "The heads are concatenated but never mixed, preventing cross-head interactions", "The attention weights no longer sum to 1", "The model can no longer use causal masking"], "correct": 1, "explanation": "Without W^O, each head operates independently and their outputs are simply concatenated. The model cannot learn cross-head interactions to combine different perspectives (e.g., syntactic and semantic patterns) into a unified representation."}, {"question": "What is the key difference between dot-product and additive attention?", "options": ["Dot-product attention uses softmax while additive does not", "Additive attention can handle keys and queries of different dimensions, while dot-product requires d_k = d_q", "Dot-product attention is always more accurate", "Additive attention does not use learned parameters"], "correct": 1, "explanation": "Additive attention computes compatibility via a small feed-forward network, which can project keys and queries of different dimensions into a shared space. Dot-product attention requires d_k = d_q for the matrix multiplication to work, but is much faster on GPUs due to optimized matrix operations."}, {"question": "In Grouped-Query Attention (GQA), how does it reduce computation compared to standard multi-head attention?", "options": ["It removes the softmax computation entirely", "Multiple query heads share the same key-value heads, reducing KV-cache size", "It uses fewer attention layers overall", "It applies attention only to a random subset of tokens"], "correct": 1, "explanation": "GQA reduces the number of distinct key-value heads (h_kv < h_q), with multiple query heads sharing each KV head. This reduces the KV-cache size during inference and speeds up generation while maintaining most of the representational capacity of full multi-head attention."}, {"question": "Why must the mask be applied before softmax, not after?", "options": ["Applying before softmax is computationally cheaper", "Setting masked positions to -∞ before softmax ensures they receive exactly zero weight after normalization", "Softmax requires all inputs to be non-negative", "Applying after softmax would make the weights sum to more than 1"], "correct": 1, "explanation": "Applying the mask before softmax (adding -∞ to masked positions) ensures that after the exponential in softmax, those positions contribute zero to the normalization. Applying after softmax would require manually setting weights to zero and renormalizing, which breaks gradient flow."}]'></div>
