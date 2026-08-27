---
title: Transformers
tags:
  - deep-learning
  - architectures
  - transformers
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Transformers

The attention-based architecture that replaced recurrent networks for sequence processing, enabling parallel computation over all positions and scaling to billions of parameters.

## Architecture Overview

```mermaid
flowchart TB
    Input["Input Tokens"] --> Embed["Embedding + Position"]
    Embed --> Encoder["Encoder Stack"]
    subgraph Encoder["Encoder (N layers)"]
        SA["Self-Attention<br/>Multi-Head"] --> FF["Feed-Forward"]
        SA --> Residual["Residual + Norm"]
        FF --> Residual2["Residual + Norm"]
    end
    Encoder --> Output["Output"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

In older sequence models (like RNNs), to understand word 100 you had to process words 1 through 99 one at a time — slow and forgetful. Transformers instead let every word look directly at every other word at once, like a roundtable where everyone can hear everyone simultaneously. Each word "asks" all other words: "how relevant are you to me right now?" and gets weighted answers. These weights are called **attention scores**. Stacking many layers of this attention + simple arithmetic gives you the architecture behind GPT, Claude, BERT, Llama — all transformers.

## Intuition

Imagine a cocktail party where everyone can hear everyone else simultaneously. Each person (token) decides how much attention to pay to every other person based on relevance — asking "who here has information useful for what I'm trying to understand?" This is self-attention: every position directly queries every other position, with no sequential bottleneck.

Contrast this with an RNN, where information from position 1 must pass through every intermediate position to reach position 100. The Transformer creates direct connections between all positions in a single layer. Stacking layers builds increasingly abstract representations, just like in CNNs, but with global context from the very first layer.

## Architecture & Equations & Code

=== "Architecture"

    ### Architecture Overview

    ```mermaid
    graph TD
        subgraph Input
            A[Input Tokens] --> B[Token Embedding]
            A --> C[Positional Encoding]
            B --> D["Add & Norm"]
            C --> D
        end

        subgraph "Encoder Block ×N"
            D --> E[Multi-Head Self-Attention]
            E --> F["Add & Norm"]
            F --> G[Feed-Forward Network]
            G --> H["Add & Norm"]
        end

        subgraph Output
            H --> I[Encoder Output]
        end

        subgraph "Decoder Block ×N"
            J[Masked Multi-Head Self-Attention] --> K["Add & Norm"]
            K --> L[Multi-Head Cross-Attention]
            L --> M["Add & Norm"]
            M --> N[Feed-Forward Network]
            N --> O["Add & Norm"]
        end

        I --> L
        P[Output Tokens] --> Q[Token Embedding]
        P --> R[Positional Encoding]
        Q --> S["Add & Norm"]
        R --> S
        S --> J
        O --> T[Linear + Softmax]
        T --> U[Output Probabilities]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    The linear and softmax layers convert the decoder's final hidden states into token probabilities. The output distribution is a categorical distribution over the vocabulary.

    The original Transformer has an encoder-decoder structure. The encoder processes the input sequence; the decoder generates the output sequence autoregressively, attending to both the encoder output and previously generated tokens.

    ### Positional Encoding

    Since self-attention is permutation-invariant (it treats the input as a set, not a sequence), we must inject position information. The original Transformer uses sinusoidal encodings:

    $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$


    The odd dimensions use the cosine function at the same frequency.

    $$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Attention sees a bag of words, not a sequence. "cat sat mat" and "mat sat cat" look identical! Positional encoding stamps each word with its location. Imagine a barcode made of clock hands—one hand completes a full rotation every 2 words, another every 10 words, another every 100 words. Word #47 gets a unique barcode pattern that no other position produces. This way "sat" at position 2 has a different identity than "sat" at position 5, even though they're the same word.
    **Variables:**
    - $pos$: Position in the sequence (0, 1, 2, ...)
    - $i$: Dimension index (0, 1, ..., $d_{\text{model}}/2 - 1$)
    - $d_{\text{model}}$: Model dimension

    **Sinusoidal property.** Each dimension oscillates at a different frequency, so each position gets a unique encoding. Relative positions are encoded linearly: $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$, allowing the model to learn relative position patterns.

    **Modern alternative**: Learned positional embeddings (used in GPT, BERT) simply learn an embedding table $P$ with $L$ rows (one per position, up to the max sequence length) and $d_{\text{model}}$ columns. These work equally well in practice.

    **Rotary Position Embeddings (RoPE)**: Used in LLaMA and modern LLMs. Encodes position by rotating query and key vectors in 2D subspaces, making attention scores naturally depend on relative positions.

    ### Multi-Head Self-Attention

    This is the core mechanism. For input $X$ — a matrix of $n$ token embeddings, each $d_{\text{model}}$-dimensional — the three projection steps are:

    **Step 1 — Project to Q, K, V:**

    $$Q = XW^Q, \quad K = XW^K, \quad V = XW^V$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Every token starts as a vector **x** in the input. Three projection matrices — **W^Q**, **W^K**, **W^V** — each give that token a different identity: what it is looking for (**Q**), what it has to offer (**K**), and what it actually contains (**V**). Think of the same person wearing three name tags at a conference — one says 'looking for,' one says 'offering,' one says 'content.' The projections are learned so the model discovers the best way to match queries to keys.
    where $W^Q$ and $W^K$ project from $d_{\text{model}}$ to $d_k$ dimensions, and $W^V$ projects from $d_{\text{model}}$ to $d_v$ dimensions.

    **Step 2 — Compute scaled dot-product attention:**

    $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Each query scores every key, then those scores become a blend of values. Each query **Q** compares itself to every key **K** by dot product — that is **QKᵀ**, an n-by-n matrix of raw scores. Divide by **√dₖ** so the scores don't blow up in magnitude. **softmax** turns each row into percentages adding to 1, and those percentages weight the values **V** to produce the output. The whole thing is one giant soft lookup table built from the sequence itself.
    **Step 3 — Multi-head attention runs $h$ parallel attention operations:**

    $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Multi-head attention runs h copies of attention simultaneously, each with its own learnable
        projections W_i^Q, W_i^K, W_i^V. Each "head" is a smaller attention operation in a reduced
        dimension d_k = d_model/h. Think of it as h experts each asking a different question about
        the same sentence — one tracks who said what, another tracks what relates to what, a third
        tracks time. After each head computes its answer, you stack all the answers side-by-side
        (Concat) and apply W^O to mix them back into a single d_model-dimensional vector. More
        heads = more diverse relationship types, at the same total compute as one full attention.

    where each $\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$

    **Variables:**
    - $n$: Sequence length
    - $d_{\text{model}}$: Model dimension (e.g., 512)
    - $d_k = d_v = d_{\text{model}} / h$: Dimension per head
    - $h$: Number of heads (e.g., 8)
    - $W^O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$: Output projection

    **Multiple heads.** Each head can attend to different types of relationships — one head might track syntactic dependencies, another semantic similarity, another positional patterns. The concatenated output combines all these perspectives.

    **Scale by $\sqrt{d_k}$.** Without scaling, when $d_k$ is large, the dot products grow in magnitude, pushing the softmax into regions with extremely small gradients. Dividing by $\sqrt{d_k}$ keeps the variance of the dot products at approximately 1.

    ### Feed-Forward Network

    After attention, each position is independently processed by a two-layer MLP.

    $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        After tokens exchange information, each gets individually polished. Attention mixes across positions, but the feed-forward network then processes each position on its own — the same MLP applied independently to every token. The first layer **W₁** expands the dimension from **d_model** up to **d_ff** (usually 4× bigger), **ReLU** adds nonlinearity, and **W₂** squashes it back down. It's a per-word refinement step: after the tokens have talked, each one gets individually polished.
    Typically $W_1$ maps from $d_{\text{model}}$ to $d_{\text{ff}} = 4 \cdot d_{\text{model}}$ — expanding to a wider intermediate layer before $W_2$ projects back down. This expand-then-contract pattern is where most of the FFN's capacity lives.

    Modern variants use **SwiGLU** (LLaMA, PaLM) instead of ReLU:

    $$\text{SwiGLU}(x) = (\text{Swish}(xW_1) \odot xW_3)\, W_2$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        SwiGLU is a smarter feed-forward layer that gates each dimension. Instead of a hard on/off switch like **ReLU**, **Swish** applies a smooth curve that keeps a tiny signal even for negative inputs. The gate **⊙ xW₃** is a learned valve: for each dimension it decides how much of the **Swish** output to let through. Then **W₂** projects back to the original size. This gating lets the network selectively amplify or suppress features, which is why modern LLMs prefer SwiGLU over plain ReLU.
    Modern LLMs favor gated variants like SwiGLU over the original ReLU activation.

    ### Layer Normalization & Residual Connections

    Each sub-layer (attention, FFN) has a residual connection and layer normalization.

    $$\text{output} = \text{LayerNorm}(x + \text{SubLayer}(x))$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        A residual connection is a highway that lets the original signal skip the sub-layer. After each sub-layer (attention or feed-forward), the output is the input **x** plus whatever the sub-layer produced — that is **x + SubLayer(x)**. Then **LayerNorm** is applied to keep values well-behaved. The residual is a highway: if the sub-layer has nothing useful to add, the signal passes through unchanged, and LayerNorm prevents the values from drifting into unstable territory.
    **LayerNorm** normalizes across the feature dimension for each token independently:

    $$\text{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

    where $\mu$ and $\sigma^2$ are computed per token over the $d_{\text{model}}$ dimensions.

    **Pre-norm vs Post-norm**: The original Transformer uses post-norm (LayerNorm after the residual). Modern LLMs use **pre-norm** (LayerNorm before the sub-layer), which stabilizes training for very deep models.

    $$\text{output} = x + \text{SubLayer}(\text{LayerNorm}(x))$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        LayerNorm rescales each token's features to have mean 0 and variance 1, then applies learned
        scale γ and shift β. μ and σ² are computed across the d_model features of ONE token at a
        time — so each token is independently normalized regardless of the batch. This prevents
        any single feature from dominating. Post-norm (original Transformer): add the sub-layer
        output to x first, then normalize. Pre-norm (modern LLMs): normalize x before the sub-layer,
        then add back. Pre-norm stabilizes gradients in deep networks because the residual stream
        x stays unnormalized — gradients flow through it cleanly all the way to early layers.

    Pre-norm places the normalization inside the residual branch, improving gradient flow in deep networks.

    ### Decoder Masking

    In the decoder, each position can only attend to previous positions (and the encoder output). This is enforced with a causal mask applied before softmax.

    $$\text{MaskedAttention}(Q, K, V) = \text{softmax}\left(\frac{QK^T + M}{\sqrt{d_k}}\right) V$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        A decoder must never peek at future words, so we mask them out. The mask **M** adds zero to allowed positions and negative infinity to future ones. After dividing by **√dₖ** and passing through **softmax**, those −∞ values become exactly 0 — future words get zero attention. The formula **softmax((QKᵀ + M)/√dₖ)** is the same attention as before, but with the mask baked in. This ensures the model only uses information from words it has already generated.
    where $M_{ij} = 0$ if $i \geq j$ (allowed) and $M_{ij} = -\infty$ if $i < j$ (masked). The $-\infty$ values become 0 after softmax, preventing information leakage from future tokens.

    ### Encoder-Decoder Cross-Attention

    In the decoder, cross-attention layers attend to the encoder output:
    - **Q** comes from the decoder (previous layer)
    - **K, V** come from the encoder output

    This is how the decoder "reads" the input sequence while generating the output.

    ### KV-Cache for Inference

    During autoregressive generation, re-computing keys and values for all previous tokens at each step is wasteful. The **KV-cache** stores previously computed K and V tensors, so each new token only needs to compute its own Q, K, V and attend to the cached K, V. This reduces inference from $O(n^2)$ to $O(n)$ per token.

=== "Key Equations"

    ### Scaled Dot-Product Attention

    Attention computes a weighted sum of values, with weights determined by the similarity between queries and keys.

    $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$


    **Matrix dimensions:**
    - $Q \in \mathbb{R}^{n \times d_k}$: $n$ queries (one per position)
    - $K \in \mathbb{R}^{m \times d_k}$: $m$ keys (in self-attention, $m = n$; in cross-attention, $m$ = encoder length)
    - $V \in \mathbb{R}^{m \times d_v}$: $m$ values
    - $QK^T \in \mathbb{R}^{n \times m}$: attention scores
    - $\text{softmax}(\cdot) \in \mathbb{R}^{n \times m}$: attention weights (each row sums to 1)
    - Output $\in \mathbb{R}^{n \times d_v}$: weighted combination of values

    ### Complexity Analysis

    | Operation | Time Complexity | Space Complexity |
    |---|---|---|
    | Self-attention | $O(n^2 \cdot d)$ | $O(n^2 + n \cdot d)$ |
    | Recurrent (RNN) | $O(n \cdot d^2)$ | $O(d)$ |
    | FFN layer | $O(n \cdot d^2)$ | $O(n \cdot d)$ |

    Self-attention is quadratic in sequence length — the main bottleneck for long sequences. This motivates efficient attention variants (sparse, linear, sliding window).

    ### Total Parameters per Transformer Layer

    The parameter count per layer includes attention, feed-forward, and normalization weights.

    $$\text{Params} = \underbrace{4d^2}_{\text{attention (Q,K,V,O)}} + \underbrace{2 \cdot d \cdot d_{\text{ff}}}_{\text{FFN}} + \underbrace{4d}_{\text{LayerNorm (2 layers)}}$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        A single Transformer layer has three cost centers you can add up. The attention mechanism needs four matrices — **Q**, **K**, **V**, and output **O** — each **d × d**, totaling **4d²**. The feed-forward network has two matrices of size **d × d_ff**, giving **2 · d · d_ff**. Each of the two **LayerNorm** layers has a scale **γ** and shift **β**, totaling **4d**. For a typical model with **d = 512** and **d_ff = 2048**, that works out to roughly 3 million parameters per layer — and a 96-layer model balloons to about 300 million before embeddings.
    For $d = 512$, $d_{\text{ff}} = 2048$: approximately $4 \cdot 512^2 + 2 \cdot 512 \cdot 2048 + 4 \cdot 512 \approx 3.1\text{M}$ parameters per layer.

=== "Implementation"

    ### PyTorch

    ```python
    import torch
    import torch.nn as nn
    import math

    class MultiHeadAttention(nn.Module):
        def __init__(self, d_model, num_heads):
            super().__init__()
            assert d_model % num_heads == 0
            self.d_k = d_model // num_heads
            self.num_heads = num_heads

            self.W_q = nn.Linear(d_model, d_model, bias=False)
            self.W_k = nn.Linear(d_model, d_model, bias=False)
            self.W_v = nn.Linear(d_model, d_model, bias=False)
            self.W_o = nn.Linear(d_model, d_model, bias=False)

        def forward(self, x, mask=None):
            B, N, D = x.shape

            Q = self.W_q(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
            K = self.W_k(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
            V = self.W_v(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
            # Q, K, V: (B, heads, N, d_k)

            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
            if mask is not None:
                scores = scores.masked_fill(mask == 0, float('-inf'))
            attn = torch.softmax(scores, dim=-1)  # (B, heads, N, N)

            out = attn @ V  # (B, heads, N, d_k)
            out = out.transpose(1, 2).contiguous().view(B, N, D)
            return self.W_o(out)

    class TransformerBlock(nn.Module):
        def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
            super().__init__()
            self.attn = MultiHeadAttention(d_model, num_heads)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.ReLU(),
                nn.Linear(d_ff, d_model),
            )
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x, mask=None):
            # Pre-norm style
            x = x + self.dropout(self.attn(self.norm1(x), mask))
            x = x + self.dropout(self.ffn(self.norm2(x)))
            return x

    class PositionalEncoding(nn.Module):
        def __init__(self, d_model, max_len=5000):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len).unsqueeze(1).float()
            div_term = torch.exp(
                torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

        def forward(self, x):
            return x + self.pe[:, :x.size(1)]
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
        Returns: (heads, n, d_v), (heads, n, m) — output and attention weights
        """
        d_k = Q.shape[-1]
        scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)

        if mask is not None:
            scores = np.where(mask, scores, -1e9)

        attn_weights = softmax(scores, axis=-1)
        output = attn_weights @ V
        return output, attn_weights

    def multi_head_attention(x, W_q, W_k, W_v, W_o, num_heads):
        """
        x: (batch, seq_len, d_model)
        W_q, W_k, W_v: (d_model, d_model)
        W_o: (d_model, d_model)
        """
        B, N, D = x.shape
        d_k = D // num_heads

        Q = x @ W_q  # (B, N, D)
        K = x @ W_k
        V = x @ W_v

        # Reshape to (B, heads, N, d_k)
        Q = Q.reshape(B, N, num_heads, d_k).transpose(0, 2, 1, 3)
        K = K.reshape(B, N, num_heads, d_k).transpose(0, 2, 1, 3)
        V = V.reshape(B, N, num_heads, d_k).transpose(0, 2, 1, 3)

        out, _ = scaled_dot_product_attention(Q, K, V)

        # Reshape back: (B, N, D)
        out = out.transpose(0, 2, 1, 3).reshape(B, N, D)
        return out @ W_o

    def layer_norm(x, gamma, beta, eps=1e-5):
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return gamma * (x - mean) / np.sqrt(var + eps) + beta

    def positional_encoding(seq_len, d_model):
        pe = np.zeros((seq_len, d_model))
        for pos in range(seq_len):
            for i in range(0, d_model, 2):
                pe[pos, i] = np.sin(pos / (10000 ** (i / d_model)))
                if i + 1 < d_model:
                    pe[pos, i + 1] = np.cos(pos / (10000 ** (i / d_model)))
        return pe
    ```

## Interview Angle

**What interviewers ask:**
- "Why does attention use $\sqrt{d_k}$ scaling?" — Without it, dot products grow with $d_k$, causing softmax to saturate and gradients to vanish. Scaling keeps variance at 1.
- "What's the complexity of self-attention?" — $O(n^2 d)$ in time, $O(n^2)$ in space. This is the bottleneck for long sequences.
- "Why does the Transformer need positional encoding?" — Self-attention is permutation-equivariant. Without position information, the model cannot distinguish "the cat sat on the mat" from "the mat sat on the cat."
- "Explain the difference between encoder-only, decoder-only, and encoder-decoder models." — Encoder-only (BERT): bidirectional, for understanding. Decoder-only (GPT): causal, for generation. Encoder-decoder (T5): for sequence-to-sequence tasks.

**What they look for:**
- Deep understanding of why scaling is necessary (not just "it works better")
- Ability to trace data flow through the full architecture
- Knowledge of the computational trade-offs vs RNNs
- Understanding of pre-norm vs post-norm and its impact on training stability

## Common Follow-Up Questions

1. **Why does multi-head attention help?**

   Different heads can specialize in different relationship types (syntactic, semantic, positional). A single head with the same total dimension would be forced to average these.
2. **What is flash attention?**

   An IO-aware algorithm that computes exact attention by tiling the computation to fit in GPU SRAM, avoiding the $O(n^2)$ memory cost of materializing the full attention matrix. Same result, much faster.
3. **How does BERT's attention differ from GPT's?**

   BERT uses bidirectional self-attention (no mask). GPT uses causal (left-to-right) masking. This makes BERT better for understanding tasks and GPT for generation.
4. **What are efficient attention variants?**

   Linear attention ($O(n)$ via kernel approximation), sparse attention (fixed patterns like Longformer), sliding window attention (Mistral), and grouped-query attention (GQA in LLaMA).

## Common Mistakes & Misconceptions

- **Forgetting that self-attention is permutation-equivariant**: Without positional encoding, the model treats the input as a bag of tokens. The positional encoding is not optional — it's what gives the model sequence awareness.
- **Confusing the mask in the encoder vs decoder**: The encoder typically has no causal mask (bidirectional). The decoder uses a causal mask to prevent attending to future tokens. Both use padding masks.
- **Thinking attention weights are probabilities**: They are softmax-normalized weights, but they don't have the semantic meaning of probabilities. They're better understood as "how much does position $i$ care about position $j$."
- **Not understanding why $QK^T$ and not $QKV$**: Attention is a soft lookup mechanism. $QK^T$ computes relevance scores; these scores then weight the values $V$. The query asks "what do I need?", keys answer "what do I have?", values are "here's the actual content."
- **Assuming more heads is always better**: There are diminishing returns. Beyond a point, individual heads become redundant. The total dimension $d_{\text{model}}$ matters more than the number of heads.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"transformers","label":"Transformers","url":"./"},"next":[{"id":"attention-mechanisms","label":"Attention Mechanisms","url":"attention-mechanisms.md","desc":"Types of attention with matrix dimension walkthroughs"},{"id":"attention-variants","label":"Attention Variants","url":"../../genai/llm-internals/attention-variants.md","desc":"MHA, MQA, GQA, Flash Attention"},{"id":"llm-internals","label":"LLM Internals","url":"../../genai/llm-internals/index.md","desc":"KV-cache, decoding, MoE, context windows"}],"related":[{"id":"rnns","label":"RNNs/LSTMs/GRUs","url":"rnns-lstms-grus.md","desc":"Predecessor architectures"},{"id":"cnns","label":"CNNs","url":"cnns.md","desc":"Vision Transformers (ViT)"},{"id":"distributed-training","label":"Distributed Training","url":"../training-practices/distributed-training.md","desc":"Model parallelism for large Transformers"},{"id":"ssm","label":"State Space Models","url":"state-space-models.md","desc":"Linear attention alternative, O(n) scaling"}]}'></div>

## Walkthrough

???+ example "Step 1: Setup — single attention head"
    
    Sequence length **n = 4** tokens, embedding dimension **d = 8**, single head.
    
    Input $X \in \mathbb{R}^{4 \times 8}$.
    
    $$X = \begin{bmatrix} 1 & 0 & 1 & 0 & 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 & 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 & 1 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 & 0 & 0 & 1 & 1 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Weight matrices $W_Q, W_K, W_V \in \mathbb{R}^{8 \times 8}$ initialized as identity.

??? example "Step 2: Compute Q, K, V matrices"
    
    $$Q = X W_Q = X, \quad K = X W_K = X, \quad V = X W_V = X$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Attention scores: $S = \frac{Q K^T}{\sqrt{d_k}} = \frac{X X^T}{\sqrt{8}}$
    
    $$X X^T = \begin{bmatrix} 4 & 0 & 4 & 0 \\ 0 & 4 & 2 & 2 \\ 4 & 2 & 4 & 2 \\ 0 & 2 & 2 & 4 \end{bmatrix}, \quad S = \frac{1}{2.828} X X^T = \begin{bmatrix} 1.41 & 0 & 1.41 & 0 \\ 0 & 1.41 & 0.71 & 0.71 \\ 1.41 & 0.71 & 1.41 & 0.71 \\ 0 & 0.71 & 0.71 & 1.41 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


??? example "Step 3: Softmax attention weights"
    
    Row-wise softmax: $A_{ij} = \frac{\exp(S_{ij})}{\sum_k \exp(S_{ik})}$
    
    Row 1: $\exp([1.41, 0, 1.41, 0]) = [4.10, 1.0, 4.10, 1.0]$, sum = 10.20
    $A_{1,:} = [0.402, 0.098, 0.402, 0.098]$
    
    Full attention matrix:

    $$A = \begin{bmatrix} 0.402 & 0.098 & 0.402 & 0.098 \\ 0.109 & 0.391 & 0.195 & 0.305 \\ 0.302 & 0.151 & 0.302 & 0.245 \\ 0.098 & 0.195 & 0.195 & 0.512 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Token 1 attends mostly to itself and token 3 (weights 0.402 each).

??? example "Step 4: Multi-head attention (2 heads)"
    
    Split $d=8$ into 2 heads of $d_k=4$ each.
    
    Head 1 processes first 4 dimensions, Head 2 processes last 4 dimensions.
    
    Head 1 attention output: $Z_1 = A^{(1)} V^{(1)} \in \mathbb{R}^{4 \times 4}$
    
    Concatenate heads: $Z = [Z_1, Z_2] \in \mathbb{R}^{4 \times 8}$
    Project with $W_O \in \mathbb{R}^{8 \times 8}$: $\text{Output} = Z W_O$
    
    Multi-head allows each head to specialize (e.g., Head 1 on semantics, Head 2 on position).

??? example "Step 5: Full encoder block dimensions"
    
    Through one encoder block: $\mathbb{R}^{4 \times 8} \to \mathbb{R}^{4 \times 8}$ (residual connections preserve shape).
    
    | Component | Input Shape | Output Shape | Parameters |
    |-----------|-------------|--------------|------------|
    | MHA ($h=2$) | $4\times8$ | $4\times8$ | $3 \times 8 \times 8 + 8 \times 8 = 256$ |
    | Add & Norm | $4\times8$ | $4\times8$ | $2 \times 8 = 16$ |
    | FFN (8→32→8) | $4\times8$ | $4\times8$ | $8\times32 + 32 + 32\times8 + 8 = 552$ |
    | Add & Norm | $4\times8$ | $4\times8$ | 16 |
    
    Total: **840 parameters** per encoder block. A 12-layer encoder (BERT-base): $12 \times 840 = 10,080$ per dimension group.


## Walkthrough

???+ example "Step 1: Setup — single attention head"
    
    Sequence length **n = 4** tokens, embedding dimension **d = 8**, single head.
    
    Input $X \in \mathbb{R}^{4 \times 8}$.
    
    $$X = \begin{bmatrix} 1 & 0 & 1 & 0 & 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 & 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 & 1 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 & 0 & 0 & 1 & 1 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Weight matrices $W_Q, W_K, W_V \in \mathbb{R}^{8 \times 8}$ initialized as identity.

??? example "Step 2: Compute Q, K, V matrices"
    
    $$Q = X W_Q = X, \quad K = X W_K = X, \quad V = X W_V = X$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Attention scores: $S = \frac{Q K^T}{\sqrt{d_k}} = \frac{X X^T}{\sqrt{8}}$
    
    $$X X^T = \begin{bmatrix} 4 & 0 & 4 & 0 \\ 0 & 4 & 2 & 2 \\ 4 & 2 & 4 & 2 \\ 0 & 2 & 2 & 4 \end{bmatrix}, \quad S = \frac{1}{2.828} X X^T = \begin{bmatrix} 1.41 & 0 & 1.41 & 0 \\ 0 & 1.41 & 0.71 & 0.71 \\ 1.41 & 0.71 & 1.41 & 0.71 \\ 0 & 0.71 & 0.71 & 1.41 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


??? example "Step 3: Softmax attention weights"
    
    Row-wise softmax: $A_{ij} = \frac{\exp(S_{ij})}{\sum_k \exp(S_{ik})}$
    
    Row 1: $\exp([1.41, 0, 1.41, 0]) = [4.10, 1.0, 4.10, 1.0]$, sum = 10.20
    $A_{1,:} = [0.402, 0.098, 0.402, 0.098]$
    
    Full attention matrix:

    $$A = \begin{bmatrix} 0.402 & 0.098 & 0.402 & 0.098 \\ 0.109 & 0.391 & 0.195 & 0.305 \\ 0.302 & 0.151 & 0.302 & 0.245 \\ 0.098 & 0.195 & 0.195 & 0.512 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Token 1 attends mostly to itself and token 3 (weights 0.402 each).

??? example "Step 4: Multi-head attention (2 heads)"
    
    Split $d=8$ into 2 heads of $d_k=4$ each.
    
    Head 1 processes first 4 dimensions, Head 2 processes last 4 dimensions.
    
    Head 1 attention output: $Z_1 = A^{(1)} V^{(1)} \in \mathbb{R}^{4 \times 4}$
    
    Concatenate heads: $Z = [Z_1, Z_2] \in \mathbb{R}^{4 \times 8}$
    Project with $W_O \in \mathbb{R}^{8 \times 8}$: $\text{Output} = Z W_O$
    
    Multi-head allows each head to specialize (e.g., Head 1 on semantics, Head 2 on position).

??? example "Step 5: Full encoder block dimensions"
    
    Through one encoder block: $\mathbb{R}^{4 \times 8} \to \mathbb{R}^{4 \times 8}$ (residual connections preserve shape).
    
    | Component | Input Shape | Output Shape | Parameters |
    |-----------|-------------|--------------|------------|
    | MHA ($h=2$) | $4\times8$ | $4\times8$ | $3 \times 8 \times 8 + 8 \times 8 = 256$ |
    | Add & Norm | $4\times8$ | $4\times8$ | $2 \times 8 = 16$ |
    | FFN (8→32→8) | $4\times8$ | $4\times8$ | $8\times32 + 32 + 32\times8 + 8 = 552$ |
    | Add & Norm | $4\times8$ | $4\times8$ | 16 |
    
    Total: **840 parameters** per encoder block. A 12-layer encoder (BERT-base): $12 \times 840 = 10,080$ per dimension group.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is the dot-product attention scaled by √d_k?", "options": ["To reduce memory usage during computation", "To prevent softmax from saturating due to large dot-product magnitudes", "To normalize the output values to the range [0,1]", "To make the attention weights sum to 1"], "correct": 1, "explanation": "Without scaling, when d_k is large, the dot products grow in magnitude, pushing softmax into regions with extremely small gradients. Dividing by √d_k keeps the variance of the dot products at approximately 1, ensuring useful gradient flow during training."}, {"question": "What is the time complexity of self-attention with respect to sequence length n?", "options": ["O(n)", "O(n log n)", "O(n²·d)", "O(n·d²)"], "correct": 2, "explanation": "Self-attention computes QK^T, which is an (n×d) @ (d×n) matrix multiplication producing an n×n attention matrix. This makes it O(n²·d) in time, quadratic in sequence length. This is the main bottleneck that motivates efficient attention variants."}, {"question": "In the Transformer decoder, what does the causal mask do?", "options": ["Prevents the model from attending to padding tokens", "Sets attention scores to -∞ for future positions so they get zero weight after softmax", "Removes the positional encoding from future tokens", "Drops out attention connections randomly during training"], "correct": 1, "explanation": "The causal mask adds -∞ to attention scores where i < j (future positions). After softmax, these positions receive zero weight, preventing information leakage during autoregressive generation. This ensures each token can only attend to itself and previous tokens."}, {"question": "What is the purpose of the KV-cache during Transformer inference?", "options": ["It stores the loss gradients from previous tokens for faster backpropagation", "It caches previously computed keys and values so each new token only computes its own Q, K, V", "It compresses the attention matrix to reduce memory usage", "It stores the positional encodings to avoid recomputation"], "correct": 1, "explanation": "During autoregressive generation, re-computing keys and values for all previous tokens at each step is wasteful. The KV-cache stores previously computed K and V tensors, reducing per-token inference from O(n²) to O(n) by avoiding redundant computation."}, {"question": "What is the difference between pre-norm and post-norm Transformers?", "options": ["Pre-norm applies LayerNorm before the sub-layer input; post-norm applies it after the residual connection", "Pre-norm uses BatchNorm instead of LayerNorm", "Pre-norm removes residual connections entirely", "There is no meaningful difference between the two"], "correct": 0, "explanation": "Post-norm (original Transformer) computes LayerNorm(x + SubLayer(x)), while pre-norm computes x + SubLayer(LayerNorm(x)). Pre-norm stabilizes training for very deep models because gradients flow directly through the residual path without passing through LayerNorm first."}]'></div>

<div class="flashcard-deck" data-deck-id="transformers" data-cards='[
  {"front": "Why is dot-product attention scaled by sqrt(d_k)?", "back": "Without scaling, dot-product variance grows with d_k, pushing softmax into regions with extremely small gradients. Dividing by sqrt(d_k) keeps variance at approximately 1 for useful gradient flow."},
  {"front": "What is the time complexity of self-attention with respect to sequence length?", "back": "Self-attention is O(n^2 * d) in time because it computes an n x n attention matrix via QK^T. This quadratic scaling is the main bottleneck for long sequences."},
  {"front": "What does the causal mask in a Transformer decoder do?", "back": "It adds negative infinity to attention scores for future positions before softmax, ensuring those positions receive zero weight. This prevents information leakage during autoregressive generation."},
  {"front": "What is the purpose of the KV-cache during Transformer inference?", "back": "It stores previously computed keys and values for all previous tokens. Each new token only computes its own Q, K, V, reducing per-token inference from O(n^2) to O(n)."},
  {"front": "What is the difference between pre-norm and post-norm Transformers?", "back": "Pre-norm applies LayerNorm before the sub-layer, allowing gradients to flow directly through the residual path. Post-norm applies it after the residual connection. Pre-norm stabilizes deeper models."},
  {"front": "Why does multi-head attention help compared to a single attention head?", "back": "Different heads specialize in different relationship types such as syntactic, semantic, and positional patterns. A single head with the same total dimension would average these perspectives."},
  {"front": "Why must positional encoding be used in Transformers?", "back": "Self-attention is permutation-equivariant and treats input as a set of tokens without order. Without position information, the model cannot distinguish different orderings of the same tokens."}
]'></div>

