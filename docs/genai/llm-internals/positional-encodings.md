---
title: "Positional Encodings"
tags:
  - genai
  - llm-internals
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Positional Encodings

## TL;DR

Transformers process tokens in parallel — they have no inherent notion of order. Positional encodings inject sequence position information so the model knows that "the cat sat" differs from "sat the cat." Four main approaches: **sinusoidal** (fixed, original Transformer), **learned embeddings** (trainable position vectors), **RoPE** (rotary, encodes relative position via rotation matrices — dominant in modern LLMs), and **ALiBi** (attention bias proportional to distance). Modern long-context models use **position interpolation**, **NTK-aware scaling**, and **YaRN** to extend RoPE beyond its training length.

## Intuition

Imagine reading a sentence with all word positions scrambled — you'd lose meaning entirely. Self-attention computes pairwise similarity between all tokens, but without positional information, "dog bites man" and "man bites dog" produce identical representations. Positional encodings are like invisible numbered labels on each word that tell the model where each token sits in the sequence.

!!! tip "Analogy"
    Think of sinusoidal encoding as a clock: each position gets a unique "time signature" using sine waves of different frequencies. RoPE is more like a compass — it encodes the *relative angle* between two tokens, so the model directly knows "how far apart" they are without computing absolute positions.

## How It Works

### Sinusoidal Encoding (Original Transformer)

Each position $p$ gets a $d$-dimensional vector where each dimension uses a sine or cosine at a different frequency. The even indices use sine and odd indices use cosine.
$$PE_{(p, 2i)} = \sin\left(\frac{p}{10000^{2i/d}}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that each position gets a unique blend of waves whose relative pattern depends only on distance. Think of a row of clocks, each ticking at a different speed. Position **p** is the elapsed time; each dimension **i** uses a different frequency — low ones tick fast (a stopwatch), high ones slow (a calendar). The sine wave **sin(p / 10000^{2i/d})** gives every position its own 'time signature.' Because two positions **k** apart always produce the same relative pattern, the model can learn 'these tokens are 3 apart' without memorizing absolute spots. It is elegant and parameter-free, though weaker than learned or rotary encodings.

The odd-indexed dimensions are encoded with the cosine function.

$$PE_{(p, 2i+1)} = \cos\left(\frac{p}{10000^{2i/d}}\right)$$
<!-- eli5-skip: notation restatement -->

where $i$ is the dimension index and $d$ is the model dimension. The key property: $PE_{p+k}$ can be expressed as a linear function of $PE_p$, so the model can learn to attend to relative positions.

**Pros**: No parameters, generalizes to unseen lengths (in theory), simple.

**Cons**: Not learned, doesn't perform as well as learned/rotary on most tasks.

### Learned Positional Embeddings

A trainable embedding matrix $E_{pos} \in \mathbb{R}^{L \times d}$ where $L$ is the max sequence length. Each position $p$ gets its embedding from row $p$:

$$h_p = E_{token}[x_p] + E_{pos}[p]$$

???+ eli5 "🧸 Explain Like I'm 5"
    The core idea is to stamp each token with both its identity and its seat number. Imagine every word carries two ID cards: one **E_token[x_p]** saying what the word is ('cat', 'dog'), the other **E_pos[p]** saying where it sits (position 0, 1, ...). The model simply adds the two cards to form **h_p** — a vector that knows the word and its place, like labeling a photo with both 'who' and 'where.' The catch: **E_pos** is a fixed table of **L** rows, so a sentence longer than **L** has no card for position **L+1** — the model literally lacks a label for it.

**Used by**: BERT, GPT-2, OPT.

**Limitation**: Cannot generalize beyond the maximum training length. A model trained with $L = 2048$ has no embedding for position 2049.

### RoPE (Rotary Position Embedding)

Instead of adding positional information, RoPE **rotates** the query and key vectors by an angle proportional to their position. For position $m$, apply rotation $R(m)$ to the query; for position $n$, apply $R(n)$ to the key. The attention dot product then depends only on the *relative* position $m - n$.

For a 2D subspace $(q_{2i}, q_{2i+1})$:

$$R(m, \theta_i) = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The intuition is that rotating a query and a key by their positions makes distance fall out for free. Take a point — like a clock hand tip — and spin it by angle **m × θ_i**. That is exactly what the rotation matrix does to the pair **(q_{2i}, q_{2i+1})**, with the angle set by position **m** and frequency **θ_i**. Low dimensions spin fast, high ones slow. When you later dot a rotated query against a rotated key, the absolute spins cancel and only the relative angle **(n − m) × θ_i** survives. So the model 'feels' 'these tokens are 5 apart' without ever storing absolute positions — like two clocks whose hands always show the same difference.

where $\theta_i = 10000^{-2i/d}$. The full rotation is block-diagonal across all $d/2$ 2D subspaces.

**Key property**: $\langle R(m)q, R(n)k \rangle = \langle q, R(n-m)k \rangle$ — the dot product depends only on relative distance $n - m$.

**Used by**: LLaMA, Mistral, Qwen, Gemma, Phi, most modern open-weight LLMs.

### ALiBi (Attention with Linear Biases)

Instead of modifying embeddings, ALiBi adds a **bias** to attention scores that is linear in the distance between query and key:

$$\text{Attention}(q_i, k_j) = q_i^T k_j - m \cdot |i - j|$$

???+ eli5 "🧸 Explain Like I'm 5"
    The idea is to tax attention by distance instead of using fancy rotations. A query at position **i** looking at a key at **j** first computes the usual dot product **q_iᵀ k_j**, then subtracts a penalty **m × |i − j|** — a flat cost growing with separation. Each head has its own slope **m**, drawn from a geometric sequence, so some heads penalize distance steeply (nearby-only focus) while others barely penalize (global reach). No learned positional embeddings are needed; the penalty is baked into the formula. It is like a phone signal that fades linearly with distance: close tokens are loud, distant ones drop out.

where $m$ is a head-specific slope (predefined as geometric sequence $2^{-8/n}, 2^{-16/n}, \ldots$ for $n$ heads). No positional embeddings at all — just a penalty for attending to distant tokens.

**Used by**: BLOOM, MPT, Falcon.

### Position Interpolation & YaRN (Extending RoPE)

When you want to extend a RoPE model beyond its training length:

**Position Interpolation (PI)**: Scale positions by a factor $\alpha = L_{new}/L_{old}$:

$$\theta'_i = \frac{\theta_i}{\alpha}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The move is to slow every positional clock so the longer range fits the trained one. PI is the 'divide by 8' trick: if you trained on positions 0–4K but need 0–32K, you divide every frequency **θ_i** by **α = 8**, making all the clocks tick 8× slower. Now position 32K occupies the same angular space position 4K once did. The model's learned patterns still apply because relative structure is preserved — just denser. The downside is that neighboring positions once easy to tell apart are now squished together, degrading local precision.

This "compresses" the position encoding so positions up to $L_{new}$ fit in the same angular range the model saw during training.

**NTK-aware Scaling**: Adjust the base frequency instead:

$$\theta'_i = \theta_i \cdot \alpha^{d/(d-2)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The improvement over PI is to slow clocks non-uniformly, protecting local detail. NTK-aware scaling speeds the base frequency by **α^{d/(d-2)}**, which mostly affects high-frequency dimensions (local detail) while leaving low-frequency ones (long-range structure) nearly intact. The exponent **d/(d-2)** makes the adjustment dimension-aware — in a 128-dim head the scaling is almost exactly **α**. The result: local context stays sharp (you can still separate neighboring positions) while the effective range extends to the new, longer context. No fine-tuning needed, though a short adaptation helps.

This preserves high-frequency detail (important for local context) while extending the effective range.

**YaRN (Yet another RoPE extensioN)**: Combines NTK scaling with temperature adjustment on attention logits and a ramp function that blends scaled and unscaled frequencies:

$$\theta'_i = \theta_i \cdot \left(1 - \gamma(r_i)\right) + \gamma(r_i) \cdot \theta_i / \alpha$$

???+ eli5 "🧸 Explain Like I'm 5"
    The best of both is to choose, per dimension, whether to scale. YaRN uses a ramp function **γ(r_i)** that decides dimension by dimension whether to apply full PI-style scaling (**θ_i / α**) or none (**θ_i**). Low-frequency dimensions (long-range) scale fully; high-frequency ones (local detail) stay untouched; middle ones get a smooth blend. On top, YaRN adds a temperature correction to the attention logits so the distribution stays calibrated after stretching. It is like a zoom lens that magnifies the background without blurring the foreground — extended range and preserved local detail at once.

where $\gamma$ is a ramp function that applies full scaling to low-frequency dimensions and no scaling to high-frequency ones.

## Key Equations

**RoPE rotation for position $m$, dimension pair $(2i, 2i+1)$**:

$$\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The picture is a point on paper that you spin by an angle tied to its position. Picture the pair **(q_{2i}, q_{2i+1})** as a point on a flat sheet. RoPE rotates that point by **m × θ_i** around the origin, where **m** is the token's position and **θ_i** is a per-dimension frequency, via the standard 2D spin formula. The magic: when you later dot a query at **m** with a key at **n**, the rotation angles subtract, leaving only the relative distance **n − m**. So the model never needs absolute positions — it directly 'feels' how far apart two tokens are.

**RoPE attention with relative position**:

$$\text{Attention}(m, n) = \text{softmax}\left(\frac{q_m^T R(n-m) k_n}{\sqrt{d_k}}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    The mechanism is to pre-rotate the key by the relative angle before the dot product. Instead of using raw queries and keys, RoPE rotates the key **k_n** by **R(n−m)** first. It is like aligning two compasses — the query at **m** and key at **n** are oriented by their distance apart. Softmax and **√d_k** scaling work as in standard attention, but the scores now reflect positional distance: close tokens get high attention (small rotation difference), distant ones low attention (large difference) — with no explicit position bias.

**ALiBi bias**:

$$b_{ij} = -m_h \cdot |i - j|$$

???+ eli5 "🧸 Explain Like I'm 5"
    The shortcut is a distance penalty whose steepness varies per head. ALiBi subtracts **−m_h × |i − j|** from the score for token **i** attending to **j**, where **|i − j|** is their separation. Each head has its own slope **m_h** — some care a lot about distance (steep), others barely (gentle) — following a geometric sequence **2^{-8h/H}**, so head 1 penalizes heavily and head **H** softly. That gives different heads different 'attention spans': some local, some global.

**Position Interpolation scaling**:

$$\theta'_i = \frac{1}{10000^{2i/d} \cdot (L_{new}/L_{old})}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The reminder is that each dimension **i** ticks at frequency **θ_i**, and interpolation slows all clocks by **L_new / L_old**. Extending 4K → 32K makes every clock run 8× slower, so the full 32K of positions fits the angular space the model trained on. It is like stretching a rubber band — the same marks now cover a longer distance. Learned patterns still work because relative structure is preserved; everything is just proportionally denser. The trade-off is slight blurring of local positional distinctions.

## Code Implementation

### RoPE from Scratch

```python
import torch

def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta_base: float = 10000.0) -> torch.Tensor:
    """
    Apply Rotary Position Embedding to input tensor.
    x: (batch, seq_len, n_heads, head_dim)
    positions: (seq_len,) integer positions
    """
    batch, seq_len, n_heads, head_dim = x.shape
    assert head_dim % 2 == 0, "head_dim must be even"

    # Compute theta for each dimension pair
    i = torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32)
    theta = 1.0 / (theta_base ** (i / head_dim))  # (head_dim/2,)

    # Compute angles: (seq_len, head_dim/2)
    angles = positions.unsqueeze(1).float() * theta.unsqueeze(0)

    # Rotation components
    cos = angles.cos()  # (seq_len, head_dim/2)
    sin = angles.sin()  # (seq_len, head_dim/2)

    # Split x into pairs and rotate
    x_even = x[..., 0::2]  # (batch, seq_len, n_heads, head_dim/2)
    x_odd = x[..., 1::2]   # (batch, seq_len, n_heads, head_dim/2)

    # Broadcast cos/sin
    cos = cos.unsqueeze(0).unsqueeze(2)  # (1, seq_len, 1, head_dim/2)
    sin = sin.unsqueeze(0).unsqueeze(2)

    # Apply rotation
    x_rotated_even = x_even * cos - x_odd * sin
    x_rotated_odd = x_even * sin + x_odd * cos

    # Interleave back
    x_rotated = torch.stack([x_rotated_even, x_rotated_odd], dim=-1)
    return x_rotated.flatten(-2)  # (batch, seq_len, n_heads, head_dim)

# Usage
batch, seq_len, n_heads, head_dim = 2, 128, 32, 128
x = torch.randn(batch, seq_len, n_heads, head_dim)
positions = torch.arange(seq_len)
x_with_rope = apply_rope(x, positions)
```

### ALiBi Bias Matrix

```python
import torch

def alibi_bias(n_heads: int, seq_len: int) -> torch.Tensor:
    """Generate ALiBi attention bias matrix."""
    # Head-specific slopes (geometric sequence)
    slopes = 2 ** (-8 * torch.arange(1, n_heads + 1) / n_heads)  # (n_heads,)

    # Distance matrix
    positions = torch.arange(seq_len)
    distance = (positions.unsqueeze(0) - positions.unsqueeze(1)).abs()  # (seq_len, seq_len)

    # Bias: (n_heads, seq_len, seq_len)
    bias = -slopes.unsqueeze(1).unsqueeze(2) * distance.unsqueeze(0)
    return bias

# Usage
bias = alibi_bias(n_heads=32, seq_len=2048)  # (32, 2048, 2048)
# Add to attention scores: attn_scores + bias
```

## Comparison Table

| Encoding | Type | Relative? | Generalizes Beyond Training? | Used By |
|----------|------|-----------|------------------------------|---------|
| Sinusoidal | Fixed | Implicit | Yes (but quality degrades) | Original Transformer |
| Learned | Learned | No | No | BERT, GPT-2, OPT |
| RoPE | Fixed (rotation) | Yes | With PI/NTK/YaRN | LLaMA, Mistral, Qwen, Gemma |
| ALiBi | Fixed (bias) | Yes | Yes (limited quality) | BLOOM, MPT, Falcon |

## Interview Angle

- **"Why can't we just use absolute position embeddings?"** — They can't generalize beyond training length and don't encode relative position directly. If the model sees "A before B" at positions 5,6, it doesn't inherently know that the same relationship at positions 100,101 is equivalent.
- **"Walk me through RoPE."** — It rotates query and key vectors by angles proportional to position. The dot product between rotated vectors depends only on relative distance. This is a continuous, parameter-free encoding that naturally captures relative position.
- **"How do you extend a model's context window?"** — Position interpolation (scale positions), NTK-aware scaling (adjust base frequency), or YaRN (hybrid). PI is simplest; YaRN is most effective. All require some fine-tuning to adapt the model.

## Common Follow-Up Questions

- **Q: Why does RoPE use rotation matrices instead of just adding position information?**
  A: Rotation preserves vector norms (no magnitude distortion) and the dot product between rotated vectors naturally depends on relative angle (position difference), not absolute position. This is a stronger inductive bias for relative position.

- **Q: What's the difference between PI and NTK scaling?**
  A: PI uniformly compresses all frequencies, which hurts high-frequency (local) information. NTK adjusts the base frequency, preserving local detail while extending range. YaRN combines both with a ramp function.

- **Q: Can ALiBi handle positions it hasn't seen?**
  A: Yes, the bias formula $-m \cdot |i-j|$ is defined for any distance. But quality degrades for very long distances since the bias becomes very negative, effectively zeroing out attention to distant tokens.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Confusing absolute and relative position encoding. RoPE encodes relative position in the attention computation, not absolute position in the embedding.
    - **Mistake:** Assuming position interpolation works without fine-tuning. PI requires at least a short fine-tuning phase (~1000 steps) to adapt the model to the new position scale.
    - **Mistake:** Ignoring that ALiBi implicitly limits context — distant tokens get near-zero attention regardless of content relevance.

## Connections

- **→ [Tokenization Deep Dive](tokenization-deep-dive.md)**: Token IDs are the input to the embedding + positional encoding pipeline.
- **→ [Attention Variants](attention-variants.md)**: Positional encoding interacts directly with the attention mechanism — RoPE modifies Q/K, ALiBi modifies attention scores.
- **→ [Context Windows](context-windows.md)**: Positional encoding is the primary bottleneck for context extension. All long-context techniques modify positional encodings.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does RoPE encode relative position rather than absolute position?", "options": ["It adds learned embeddings at each position like BERT", "It rotates query and key vectors by angles proportional to position, so their dot product depends only on the relative distance m-n", "It uses a fixed sinusoidal function added to the token embeddings", "It applies a learned bias matrix to attention scores based on distance"], "correct": 1, "explanation": "RoPE applies rotation matrices R(m) and R(n) to queries and keys respectively. The dot product <R(m)q, R(n)k> = <q, R(n-m)k> depends only on the relative distance n-m, not absolute positions. This is a parameter-free encoding that naturally captures relative position through rotation."}, {"question": "What is the key limitation of learned positional embeddings (as used in BERT and GPT-2)?", "options": ["They require more compute than sinusoidal encodings", "They cannot generalize beyond the maximum sequence length seen during training", "They only encode absolute position, not relative position", "They add significant parameters that slow down training"], "correct": 1, "explanation": "Learned positional embeddings are rows in a fixed-size matrix E_pos of shape (L_max, d). Positions beyond L_max simply don&#39;t have corresponding embeddings, making it impossible to process longer sequences without retraining or modification."}, {"question": "How does Position Interpolation extend a RoPE model&#39;s context window?", "options": ["It adds new sinusoidal dimensions for longer positions", "It scales all positions by L_train/L_target, compressing the position encoding so new positions fit within the trained angular range", "It trains new position embeddings for the extended range", "It uses extrapolation to generate embeddings for unseen positions"], "correct": 1, "explanation": "Position Interpolation divides all position indices by the ratio alpha = L_target/L_train. This maps positions 0-L_target into the 0-L_train range the model was trained on, so all angular rotations stay within the distribution seen during training. It requires ~1000 steps of fine-tuning to adapt."}, {"question": "Why does ALiBi implicitly limit the effective context window?", "options": ["The attention bias becomes increasingly negative for distant tokens, effectively zeroing out attention beyond a certain distance", "ALiBi requires a fixed maximum sequence length at initialization", "The linear bias formula only works for positions within the training range", "ALiBi uses learned embeddings that don&#39;t generalize"], "correct": 0, "explanation": "ALiBi adds a bias of -m*|i-j| to attention scores. As distance |i-j| grows, the bias becomes very negative, driving attention weights to near zero. This means distant tokens receive negligible attention regardless of their content relevance, implicitly capping effective context."}, {"question": "What problem does NTK-aware scaling solve that Position Interpolation does not?", "options": ["NTK scaling works without any fine-tuning while PI always requires it", "NTK scaling preserves high-frequency (local) detail while extending range, whereas PI uniformly compresses all frequencies and degrades local information", "NTK scaling is computationally cheaper than PI", "NTK scaling extends the vocabulary while PI only extends context length"], "correct": 1, "explanation": "PI uniformly scales all frequencies, which compresses high-frequency dimensions important for local context. NTK-aware scaling adjusts the base frequency instead, preserving high-frequency detail for local token relationships while extending the effective range for long-distance dependencies."}]'></div>
