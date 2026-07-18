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

```mermaid
flowchart LR
    ROOT["Deep Learning Architectures"]

    subgraph SG0["Core Architectures"]
        N0_0["Attention Mechanisms"]
        N0_1["Transformers"]
        N0_2["CNNs"]
        N0_3["RNNs and LSTMs"]
    end

    subgraph SG1["Generative Models"]
        N1_0["Autoencoders and VAEs"]
        N1_1["GANs"]
        N1_2["Normalizing Flows"]
        N1_3["State Space Models"]
    end

    subgraph SG2["Advanced Topics"]
        N2_0["Modern Vision Backbones"]
        N2_1["Graph Neural Networks"]
        N2_2["Neuro-Symbolic AI"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Attention is a mechanism that lets one piece of information look up and pull in other relevant pieces of information. When generating the word "it" in a sentence, attention lets the model look back at all previous words and figure out what "it" refers to. The key idea: each position broadcasts a "question" (query), all other positions broadcast "what I contain" (key), and the model computes how well each key matches the question to decide how much to pull from each position's content (value). **Multi-head attention** runs this lookup multiple times in parallel with different learned question types, so the model can simultaneously track syntax, semantics, coreference, and other relationships.

## Intuition

When you translate a sentence, you don't compress the entire source into one fixed vector and then translate from that. Instead, for each word you generate, you look back at the source and "attend" to the most relevant words. Attention is a soft dictionary lookup: given a query ("what am I looking for?"), you compute similarity with all keys ("what's available?"), and retrieve a weighted combination of values ("the actual content").

Think of it like a search engine: the query is your search term, keys are document titles, values are document contents, and attention weights are the relevance scores. Unlike a hard lookup that returns one result, attention softly retrieves from all entries, weighted by relevance.

## Architecture & Equations & Code

=== "Architecture"

    ### General Framework

    All attention mechanisms share a common structure. Given:
    - **Queries** $Q$: what we're looking for
    - **Keys** $K$: what we're matching against
    - **Values** $V$: what we want to retrieve

    Attention computes a weighted sum over all positions — the weight each position gets depends on how relevant it is to the current query. The output is:

    $$\text{Attention}(Q, K, V) = \sum_i \alpha_i v_i$$

    <!-- eli5-skip: explained in prose above -->

    The weights $\alpha_i$ come from comparing each query against each key, and the sum blends the values accordingly. Different attention variants compute this compatibility differently.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Writing an essay using a stack of reference books. Instead of quoting just one book (hard lookup), you skim all books, highlight the most relevant passages, and blend them together. **Q** (query) = "What caused World War I?" Each book has a **K** (key) = its topic, and **V** (value) = its actual content. You score each book's relevance (αᵢ), then mix their content proportionally: 40% from the European history book, 35% from the political science book, 25% from the economics book. Output = weighted blend of all relevant sources. Different queries produce different blends from the same library.
    ### Dot-Product Attention

    The most common variant, used in Transformers:

    $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Attention is a matching game between a question and its options. Each token carries a query **Q** (what it wants) and a key **K** (what it offers), and their dot product **QKᵀ** is the raw compatibility score — bigger means better match. With many tokens those scores grow large and lopsided, so we divide by **√dₖ** (the key dimension) to keep them sane. **Softmax** turns the scores into percentages that sum to 1, and we take a weighted blend of the actual contents **V**. Skipping the **√dₖ** scale lets one huge score dominate and push every other weight toward zero, stalling learning.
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

    <!-- eli5-skip: explained in prose above -->

    We normalize these scores across all encoder positions with a softmax to get the attention weights:

    $$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_k \exp(e_{ik})}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Bahdanau attention is a judge scoring how much each source word matters. The decoder holds what it still needs, a query **s_{i-1}**, and each encoder position offers a candidate **h_j**. The judge feeds both through a tiny network — the learned matrices **W_a** and **U_a** — and squashes the result with **tanh** to produce a raw score **e_{ij}**. A **softmax** then converts those scores into percentages that add to 1, giving the attention weight **α_{ij}**. The bigger **α_{ij}**, the more the decoder borrows from that encoder position; because a small network computes the match, keys and queries can even differ in dimension.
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

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Self-attention lets every word look at every other word at once. A classroom of students sits in a circle, each holding a question **Q**, a label **K**, and something to share **V**. Everyone compares their question to every label — including their own — and pulls in relevant context. The three projection matrices **W^Q**, **W^K**, **W^V** are like three pairs of glasses: the same input **X** is viewed once as a question, once as a label, and once as a contribution. Because **Q**, **K**, and **V** all come from the same sentence, every word can directly attend to every other — including itself — gathering long-range context without passing notes through the middle.
    Each position in the sequence attends to every other position (including itself). This allows the model to capture long-range dependencies directly, without passing information through intermediate positions.

    **Self-attention in the encoder**: Bidirectional — every position can attend to every other position.

    **Self-attention in the decoder**: Causal (masked) — position $i$ can only attend to positions $\leq i$. This prevents information leakage during autoregressive generation.

    ### Cross-Attention

    Cross-attention is when $Q$ comes from one sequence and $K$, $V$ come from another:

    $$Q = YW^Q \quad (\text{from decoder}), \quad K = XW^K, \quad V = XW^V \quad (\text{from encoder})$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Cross-attention is the translator's bridge between two sentences. The decoder team formulates questions **Q** from the output it is building, projected through **W^Q**. The encoder team holds the answers as keys **K** and values **V** from the input it already processed, projected through **W^K** and **W^V**. Cross-attention lets the decoder's questions query the encoder's answers directly — that is how a translator decides which source word matters when generating each target word. The queries travel one way (decoder → encoder) while the retrieved content comes back, stitching the two sequences together.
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

    <!-- eli5-skip: explained in prose above -->

    Each head computes its own attention using separate learned projections:

    $$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Multi-head attention runs several analysts in parallel, then merges their views. Rather than lean on one, picture a panel of **h** specialists, each viewing the problem through its own projection matrices **W_i^Q**, **W_i^K**, **W_i^V** and computing attention independently for a distinct slice of insight. **Concat** then stacks all those slices side by side, and a final projection **W^O** blends them into one unified answer. Running heads in parallel lets the model track several relationship types at once — syntax, meaning, position — instead of forcing every signal through a single lens.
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

    <!-- eli5-skip: explained in prose above -->

    This reduces memory and speeds inference while preserving most of the expressivity of full multi-head attention.

    ### Attention Patterns

    Different heads learn different attention patterns:
    - **Diagonal**: Attending to the same position (self-attention to current token)
    - **Vertical**: Attending to a specific position regardless of query (e.g., [CLS] token, sentence separator)
    - **Block-diagonal**: Attending within local blocks (phrase-level attention)
    - **Band-diagonal**: Attending to nearby positions (local/n-gram patterns)
    - **Global**: Attending to all positions equally (averaging)

=== "Key Equations"

    ### Scaled Dot-Product Attention

    The core attention equation computes a weighted sum where the weights come from scaled dot-product similarity:

    $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Tuning a radio finds the stations you actually want. Your query **Q** is the frequency you dial, each key **K** is a station's frequency, and each value **V** is the song it plays. The closeness **QKᵀ** says how near your dial is to each station; dividing by **√dₖ** stops a loud signal from drowning out the rest. **Softmax** turns those closeness scores into dial positions between 0 and 1, and you mix the songs in that proportion. The outcome is a custom playlist assembled from the most relevant stations — exactly the weighted blend attention produces.
    In per-position form, this gives the attention weight from query position $i$ to key position $j$:

    ### Attention Score Computation

    This computes the normalized similarity between each query and every key:

    $$\alpha_{ij} = \frac{\exp(q_i^T k_j / \sqrt{d_k})}{\sum_{l=1}^{n} \exp(q_i^T k_l / \sqrt{d_k})}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Each query scores every key, then those scores become clean percentages. Zoom into one token: its query **qᵢ** shakes hands with every other token's key **kⱼ**, and each handshake yields a raw score **qᵢᵀkⱼ / √dₖ**. We pass each score through **exp** (negatives vanish, big positives pop), then divide by the sum of all **exp** scores so the weights **αᵢⱼ** add to exactly 1. The result is a clean percentage: how much attention position **i** pays to position **j**. Do that for every query and you get the full attention map.
    **Variables:**
    - $q_i$: Query vector for position $i$
    - $k_j$: Key vector for position $j$
    - $\alpha_{ij}$: Attention weight from position $i$ to position $j$
    - $n$: Sequence length
    - $d_k$: Key dimension

    ### Cross-Attention Output

    Each output position is the weighted combination of all encoder values:

    $$o_i = \sum_{j=1}^{n} \alpha_{ij} v_j$$

    <!-- eli5-skip: explained in prose above -->

    where $\alpha_{ij}$ depends on the query from the decoder position $i$ and all encoder keys.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Once the weights are set, it's time to actually mix the content. Each value **vⱼ** is a piece of information, and its weight **αᵢⱼ** says how much to pour in. The output **oᵢ** is the final cocktail: every ingredient contributes in proportion to its relevance. That is why cross-attention lets the decoder cherry-pick the right pieces from the encoder — the weights decide who gets included and how strongly, blending many source positions into one targeted result.
    ### Number of Attention Parameters

    The total parameter count comes from all the projection matrices:

    $$\text{Params} = h \times (d_{\text{model}} \times d_k + d_{\text{model}} \times d_k + d_{\text{model}} \times d_v) + d_{\text{model}}^2$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Each head is cheap, and the whole attention layer's budget is easy to tally. Every head needs three projection matrices — for **Q**, **K**, and **V** — plus a fourth, **W^O**, that stitches the heads back together. With **h** heads and model dimension **d_model**, the total is **h** copies of three small matrices (each **d_model × d_k**) plus one big square output matrix (**d_model × d_model**). When **d_k = d_v = d_model / h**, this collapses to about **4 × d_model²** parameters — a compact budget for a mechanism that lets every token talk to every other token.
    For $d_k = d_v = d_{\text{model}} / h$: simplifies to $4 d_{\text{model}}^2$ (three input projections + one output projection).

=== "Implementation"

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

<div class="equation-explorer" data-fn="Math.exp(x/Math.sqrt(d))/(Math.exp(x/Math.sqrt(d))+1)" data-label="Attention probability = softmax(q·k/√d_k): P(top token) vs score gap x, with 1/√d_k scaling" data-xmin="-10" data-xmax="10" data-ymin="-0.05" data-ymax="1.05" data-params='[{"name":"d","min":1,"max":512,"default":64,"step":1,"label":"d_k (key dimension)"}]'></div>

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

1. **Can attention weights be interpreted as importance?**

   Partially. High weights indicate the model found that connection useful, but attention is not explanation. A position can have high attention weight and still contribute little to the output (if the value vector is small).
2. **What is flash attention?**

   An IO-aware exact attention algorithm that tiles the computation to avoid materializing the full $n \times n$ attention matrix in HBM. Uses online softmax to compute attention in blocks. Same result, 2-4x faster, $O(n)$ memory.
3. **What happens if you remove the output projection $W^O$?**

   The heads' outputs are concatenated but never mixed. Each head operates independently, and the model can't learn cross-head interactions. $W^O$ is essential for combining head outputs.
4. **How does attention handle padding?**

   Apply a padding mask: set attention scores to $-\infty$ for positions where the key is a padding token. This ensures padding tokens receive zero attention weight.

## Common Mistakes & Misconceptions

- **Confusing attention weights with feature importance**: Attention weights show which positions the model "looks at," not which positions are causally important. Gradient-based methods are more reliable for attribution.
- **Forgetting the mask before softmax**: The mask must be applied **before** softmax (setting values to $-\infty$), not after. Applying after softmax doesn't zero out the weights properly.
- **Not handling the batch dimension correctly**: A common implementation bug is forgetting to broadcast the mask across the batch and head dimensions.
- **Thinking attention replaces the feed-forward layer**: Attention mixes information across positions; the FFN processes each position independently. Both are necessary — attention for context, FFN for transformation.
- **Assuming more heads always helps**: With fixed $d_{\text{model}}$, more heads means smaller $d_k$ per head. Very small $d_k$ limits each head's capacity. There's a sweet spot (typically $d_k = 64$).

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"attention-mechanisms","label":"Attention Mechanisms","url":"./"},"next":[{"id":"transformers","label":"Transformers","url":"transformers.md"},{"id":"attention-variants","label":"Attention Variants","url":"../../genai/llm-internals/attention-variants.md"}],"prereqs":[{"id":"rnns-lstms-grus","label":"RNNs/LSTMs/GRUs","url":"rnns-lstms-grus.md","desc":"Seq2seq bottleneck motivates attention"}],"related":[{"id":"cnns","label":"CNNs","url":"cnns.md","desc":"Convolution as restricted attention"},{"id":"graph-neural-networks","label":"Graph Neural Networks","url":"graph-neural-networks.md","desc":"Graph attention networks"},{"id":"state-space-models","label":"State Space Models","url":"state-space-models.md","desc":"Linear-time alternative to attention"}]}'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In cross-attention, where do Q, K, and V come from?", "options": ["Q, K, V all come from the same sequence", "Q comes from the decoder, K and V come from the encoder", "K comes from the decoder, Q and V come from the encoder", "Q comes from the encoder, K and V come from the decoder"], "correct": 1, "explanation": "Cross-attention lets one sequence attend to another. The queries come from the decoder (the sequence generating output), while the keys and values come from the encoder (the sequence being read). This is how the decoder retrieves relevant information from the input."}, {"question": "What happens if you remove the output projection W^O from multi-head attention?", "options": ["The model runs faster with identical quality", "The heads are concatenated but never mixed, preventing cross-head interactions", "The attention weights no longer sum to 1", "The model can no longer use causal masking"], "correct": 1, "explanation": "Without W^O, each head operates independently and their outputs are simply concatenated. The model cannot learn cross-head interactions to combine different perspectives (e.g., syntactic and semantic patterns) into a unified representation."}, {"question": "What is the key difference between dot-product and additive attention?", "options": ["Dot-product attention uses softmax while additive does not", "Additive attention can handle keys and queries of different dimensions, while dot-product requires d_k = d_q", "Dot-product attention is always more accurate", "Additive attention does not use learned parameters"], "correct": 1, "explanation": "Additive attention computes compatibility via a small feed-forward network, which can project keys and queries of different dimensions into a shared space. Dot-product attention requires d_k = d_q for the matrix multiplication to work, but is much faster on GPUs due to optimized matrix operations."}, {"question": "In Grouped-Query Attention (GQA), how does it reduce computation compared to standard multi-head attention?", "options": ["It removes the softmax computation entirely", "Multiple query heads share the same key-value heads, reducing KV-cache size", "It uses fewer attention layers overall", "It applies attention only to a random subset of tokens"], "correct": 1, "explanation": "GQA reduces the number of distinct key-value heads (h_kv < h_q), with multiple query heads sharing each KV head. This reduces the KV-cache size during inference and speeds up generation while maintaining most of the representational capacity of full multi-head attention."}, {"question": "Why must the mask be applied before softmax, not after?", "options": ["Applying before softmax is computationally cheaper", "Setting masked positions to -∞ before softmax ensures they receive exactly zero weight after normalization", "Softmax requires all inputs to be non-negative", "Applying after softmax would make the weights sum to more than 1"], "correct": 1, "explanation": "Applying the mask before softmax (adding -∞ to masked positions) ensures that after the exponential in softmax, those positions contribute zero to the normalization. Applying after softmax would require manually setting weights to zero and renormalizing, which breaks gradient flow."}]'></div>

<div class="flashcard-deck" data-deck-id="attention-mechanisms" data-cards='[
  {"front": "In cross-attention, where do Q, K, and V come from?", "back": "Queries come from the decoder, while keys and values come from the encoder. This allows the decoder to retrieve relevant information from the input sequence while generating each output."},
  {"front": "What happens if you remove the output projection W^O from multi-head attention?", "back": "Heads outputs are concatenated but never mixed, preventing cross-head interactions. The model cannot combine different perspectives into a unified representation."},
  {"front": "What is the key difference between dot-product and additive attention?", "back": "Additive attention uses a feed-forward network for compatibility and can handle different query and key dimensions. Dot-product requires equal dimensions but is much faster on GPUs."},
  {"front": "How does Grouped-Query Attention reduce computation compared to standard MHA?", "back": "GQA uses fewer key-value heads than query heads, with multiple query heads sharing each KV head. This reduces KV-cache size and speeds generation while maintaining most capacity."},
  {"front": "Why must the mask be applied before softmax in attention?", "back": "Setting masked positions to negative infinity before softmax ensures they contribute exactly zero after normalization. Applying after softmax would require renormalization and breaks gradient flow."},
  {"front": "Can attention weights be interpreted as feature importance?", "back": "Only partially. High weights indicate the model found that connection useful, but attention is not explanation. A position can have high weight while contributing little via a small value vector."},
  {"front": "What attention patterns do different heads typically learn?", "back": "Patterns include diagonal (self-attention to current token), vertical (fixed token like CLS), block-diagonal (phrase-level), band-diagonal (local n-gram), and global (all positions equally)."}
]'></div>

