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

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Think of a row of clocks, each ticking at a different speed. Each position in a sentence is assigned its own "time signature" — a blend of readings from all these clocks. The early dimensions in the vector tick fast (like a stopwatch), the later ones tick slow (like a calendar). The key magic: two positions that are the same distance apart always produce the same relative clock pattern, so the model can learn "these tokens are 3 apart" without needing to memorize exactly where they are in the sentence. No learned parameters needed — the encoding is computed from a mathematical formula and stays fixed.

The odd-indexed dimensions are encoded with the cosine function.

$$PE_{(p, 2i+1)} = \cos\left(\frac{p}{10000^{2i/d}}\right)$$

<!-- eli5-skip: notation restatement -->

where $i$ is the dimension index and $d$ is the model dimension. The key property: $PE_{p+k}$ can be expressed as a linear function of $PE_p$, so the model can learn to attend to relative positions.

**Pros**: No parameters, generalizes to unseen lengths (in theory), simple.

**Cons**: Not learned, doesn't perform as well as learned/rotary on most tasks.

### Learned Positional Embeddings

A trainable embedding table $E_{pos}$ with $L$ rows (one per position, up to the max sequence length) and $d$ columns (one per model dimension). Each position $p$ gets its embedding from row $p$:

$$h_p = E_{token}[x_p] + E_{pos}[p]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Every word gets two ID cards: one says what the word is ("cat", "dog"), the other says where it sits in the sentence (seat 0, seat 1, ...). The model adds them together so the final representation knows both "who" and "where." These seat-number cards are learned during training — the model figures out the best position signal for each slot. The catch: the table of seat cards has a fixed number of rows equal to the maximum training length. A sentence with more tokens than that runs out of cards — the model has no idea where to put them.

**Used by**: BERT, GPT-2, OPT.

**Limitation**: Cannot generalize beyond the maximum training length. A model trained with $L = 2048$ has no embedding for position 2049.

### RoPE (Rotary Position Embedding)

Instead of adding positional information, RoPE **rotates** the query and key vectors by an angle proportional to their position. For position $m$, apply rotation $R(m)$ to the query; for position $n$, apply $R(n)$ to the key. The attention dot product then depends only on the *relative* position $m - n$.

For a 2D subspace $(q_{2i}, q_{2i+1})$:

$$R(m, \theta_i) = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine spinning a clock hand by an angle that grows with position. Every query and every key gets rotated by an angle tied to where they sit in the sequence. The early vector dimensions spin fast (large angle per position step), the later ones spin slow. Here's the magic: when you compute the dot product between a query and a key, the absolute spin angles cancel out and only the *difference* in positions survives. So the model automatically "feels" how far apart two tokens are, without ever needing to know their absolute positions — like two compasses that always show the same relative bearing.

where $\theta_i = 10000^{-2i/d}$. The full rotation is block-diagonal across all $d/2$ 2D subspaces.

**Key property**: $\langle R(m)q, R(n)k \rangle = \langle q, R(n-m)k \rangle$ — the dot product depends only on relative distance $n - m$.

**Used by**: LLaMA, Mistral, Qwen, Gemma, Phi, most modern open-weight LLMs.

### ALiBi (Attention with Linear Biases)

Instead of modifying embeddings, ALiBi adds a **bias** to attention scores that is linear in the distance between query and key:

$$\text{Attention}(q_i, k_j) = q_i^T k_j - m \cdot |i - j|$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of encoding position into the vectors, ALiBi just adds a penalty to attention scores based on distance. The further apart two tokens are, the more the score is reduced. Each attention head has a different penalty steepness — some heads care a lot about distance (they only pay attention to nearby tokens), others barely penalize distance (they can attend globally). No learned position embeddings at all; just a distance fee baked directly into the attention formula. Like a phone signal that fades with distance: close tokens are loud and clear, distant ones get quieter.

where $m$ is a head-specific slope (predefined as geometric sequence $2^{-8/n}, 2^{-16/n}, \ldots$ for $n$ heads). No positional embeddings at all — just a penalty for attending to distant tokens.

**Used by**: BLOOM, MPT, Falcon.

### Position Interpolation & YaRN (Extending RoPE)

When you want to extend a RoPE model beyond its training length:

**Position Interpolation (PI)**: Scale positions by a factor $\alpha = L_{new}/L_{old}$:

$$\theta'_i = \frac{\theta_i}{\alpha}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    If you trained on positions 0–4K but now need 0–32K, the trick is to slow every rotation clock down by a factor of 8. Position 32,000 then occupies the same angular slot that position 4,000 used to — the model's learned sense of "where am I?" still works because the relative structure is preserved, just denser. The downside: neighboring positions that were easy to tell apart get squeezed together, blurring local precision. A short fine-tuning run (around a thousand steps) helps the model re-learn the denser spacing.

This "compresses" the position encoding so positions up to $L_{new}$ fit in the same angular range the model saw during training.

**NTK-aware Scaling**: Adjust the base frequency instead:

$$\theta'_i = \theta_i \cdot \alpha^{d/(d-2)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Position Interpolation slows all clocks equally — but that blurs nearby tokens together. NTK-aware scaling is smarter: it slows the clocks non-uniformly. The fast-spinning dimensions (which track local, nearby relationships) are left mostly alone, while the slow-spinning ones (which track long-range structure) get stretched. The result: you can still tell "this word" from "the next word" (local precision intact) while the model gains the ability to reach much further back in context. Often works with no fine-tuning, though a short adaptation pass helps.

This preserves high-frequency detail (important for local context) while extending the effective range.

**YaRN (Yet another RoPE extensioN)**: Combines NTK scaling with temperature adjustment on attention logits and a ramp function that blends scaled and unscaled frequencies:

$$\theta'_i = \theta_i \cdot \left(1 - \gamma(r_i)\right) + \gamma(r_i) \cdot \theta_i / \alpha$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    YaRN asks dimension by dimension: "should I scale this clock or leave it alone?" Dimensions that capture long-range relationships get fully scaled to cover the new longer context. Dimensions that track local, fine-grained relationships stay untouched so nearby tokens stay distinguishable. The middle dimensions get a smooth blend between the two. On top of that, YaRN applies a temperature correction to the attention scores to keep the model from becoming over- or under-confident after the stretch. Think of it like a camera zoom lens that magnifies the background without blurring what's close up.

where $\gamma$ is a ramp function that applies full scaling to low-frequency dimensions and no scaling to high-frequency ones.

## Key Equations

**RoPE rotation for position $m$, dimension pair $(2i, 2i+1)$**:

$$\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Take the query vector's first two numbers and treat them as a point on a flat sheet of paper. RoPE spins that point by an angle that grows with the token's position — the further along the sentence, the bigger the spin. Each pair of dimensions spins at its own frequency (early pairs fast, later pairs slow). When you dot a rotated query against a rotated key, the absolute spin angles cancel out and only the difference survives. So the model never needs to know "I'm at position 847" — it just automatically knows "I'm 5 steps away from that other token."

**RoPE attention with relative position**:

$$\text{Attention}(m, n) = \text{softmax}\left(\frac{q_m^T R(n-m) k_n}{\sqrt{d_k}}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    After the rotation, the dot product between a query and a key automatically encodes how far apart they are. Close tokens have nearly the same rotation angle — they dot together strongly. Far-apart tokens have very different rotations — their dot product is smaller. The softmax and scaling work exactly as in standard attention, but now position information is embedded for free inside the similarity scores, with no extra embedding lookup needed.

**ALiBi bias**:

$$b_{ij} = -m_h \cdot |i - j|$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The penalty is simple: the further two tokens are, the more you subtract from their attention score. The subtraction grows linearly with the gap between positions. Each attention head has its own steepness for this penalty — the first head penalizes distance heavily (mostly local attention), the last head barely penalizes at all (near-global reach). This range of "attention spans" across heads lets the model have both short-range and long-range heads, all without any learned position embeddings.

**Position Interpolation scaling**:

$$\theta'_i = \frac{1}{10000^{2i/d} \cdot (L_{new}/L_{old})}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    To fit a longer context into the same angular space the model trained on, divide every position by the extension ratio. Extending 4K to 32K means dividing every position by 8, so all 32,000 positions fit into the slot that 4,000 used to occupy. Like stretching a rubber band — the same markings now cover more distance. The model's learned positional intuitions still work because relative spacing is preserved; it's just proportionally denser. The trade-off: nearby positions get closer together in the representation, slightly blurring fine-grained local distinctions.

<div class="equation-explorer" data-fn="Math.sin(x/Math.pow(10000,2*i/512))" data-label="Sinusoidal PE: sin(pos / 10000^(2i/d))" data-xmin="0" data-xmax="100" data-ymin="-1.1" data-ymax="1.1" data-params='[{"name":"i","min":0,"max":255,"default":0,"step":1,"label":"dimension i"}]'></div>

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

<div class="flashcard-deck" data-deck-id="positional-encodings" data-cards='[
  {"front": "Why do transformers need positional encodings?", "back": "Transformers process tokens in parallel with no inherent notion of order. Positional encodings inject sequence position so the model knows token order matters."},
  {"front": "What are the four main positional encoding approaches?", "back": "Sinusoidal (fixed, original Transformer), learned embeddings (trainable position vectors), RoPE (rotary, dominant in modern LLMs), and ALiBi (attention bias proportional to distance)."},
  {"front": "How does RoPE work in simple terms?", "back": "RoPE rotates query and key vectors by angles proportional to position. The dot product between rotated vectors depends only on the relative distance between tokens, not absolute positions."},
  {"front": "How do you extend a model&#39;s context window beyond its training length?", "back": "Position Interpolation scales positions to fit within the trained range, NTK-aware scaling adjusts the base frequency, and YaRN combines both. All require some fine-tuning."},
  {"front": "What is the key limitation of learned positional embeddings?", "back": "They cannot generalize beyond the maximum sequence length seen during training because embeddings are stored in a fixed-size matrix with no entries for unseen positions."},
  {"front": "Why does ALiBi limit effective context?", "back": "ALiBi adds a negative bias proportional to distance to attention scores, causing distant tokens to receive near-zero attention regardless of content relevance."}
]'></div>

