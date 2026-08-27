---
title: "Rotary Position Encoding (RoPE) from Scratch"
tags:
  - genai
  - positional-encoding
  - "difficulty: hard"
last_reviewed: 2026-07
---

# Rotary Position Encoding (RoPE) from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Positional Encodings](../../genai/llm-internals/positional-encodings.md)

## TL;DR

We implement RoPE (Rotary Position Embeddings) — the position encoding used by LLaMA, Mistral, Qwen, and most modern open-weight LLMs. A language model needs to know the position of each token in a sequence (word 1, word 2, etc.). RoPE encodes position by literally rotating the query and key vectors by an angle that depends on their position — word at position 5 gets rotated more than word at position 1. The elegant property: when two tokens compute their attention score (via dot product), the result naturally depends on the *gap* between their positions, not their absolute positions. This makes the model naturally good at generalizing to positions it hasn't seen during training, which is why RoPE is the standard approach for extending context windows.

## Intuition

Instead of adding position embeddings to token embeddings (like sinusoidal encoding), RoPE *rotates* the query and key vectors by an angle that depends on their position. The key insight: when you compute the dot product of two rotated vectors, the result depends only on the *relative* rotation (i.e., the distance between positions), not on absolute positions.

!!! tip "Analogy"
    Imagine two clocks. The angle of each clock hand represents a token's position. When you compare two clocks (dot product), what matters is the *difference* in their angles, not where each hand points individually. RoPE is like giving each dimension of Q and K its own "clock" running at a different speed.

## Architecture

```mermaid
flowchart LR
    Q["Query Vector"] --> RotQ["Rotate by θ(m)"]
    K["Key Vector"] --> RotK["Rotate by θ(n)"]
    RotQ --> Dot["Dot Product"]
    RotK --> Dot
    Dot --> Rel["Relative Position<br>R(n-m)"]
    subgraph Per Dimension Pair
        RotQ
        RotK
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Rotation in 2D

For a 2D vector $[x_1, x_2]$ at position $m$, RoPE applies:

$$R_m \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix}$$


???+ eli5 "🧸 Explain Like I'm 5"
    RoPE's basic move is a spin: it turns each 2D pair of vector components by an angle set by its position. Picture a 2D arrow with components **x_1** and **x_2** at position **m**; RoPE spins it by the angle **m·θ** — the further along the sequence, the more it turns. The rotation matrix **R_m** is the standard 2D spinner: its top row mixes **x_1·cos(mθ)** and **−x_2·sin(mθ)** to produce the new first component, and its bottom row mixes **x_1·sin(mθ)** and **x_2·cos(mθ)** for the second — spinning the pair like clock hands at a speed tied to position **m**. Spinning every dimension pair while keeping the vector's length unchanged gives each position a unique spin fingerprint. When two tokens later compare their spun vectors by dot product, only the *difference* in their spins matters — which is exactly their relative distance.

The rotation matrix pairs dimensions and rotates them by $m\theta$.

### Extending to d dimensions

For a vector of dimension $d$, we split it into $d/2$ pairs and rotate each pair independently with a different frequency $\theta_i$:

$$\theta_i = 10000^{-2i/d}, \quad i = 0, 1, \ldots, d/2 - 1$$


Each dimension pair rotates at a different frequency, giving a unique rotation pattern per position.

### Relative Position Property

The dot product of rotated queries and keys:

$$(R_m q)^T (R_n k) = q^T R_m^T R_n k = q^T R_{n-m} k$$

???+ eli5 "🧸 Explain Like I'm 5"
    When two rotated vectors meet in a dot product, the position spins cancel except for the gap. Imagine two clock hands: one spun by angle m·θ and one spun by angle n·θ. When you compute their dot product, the R_m spin and the R_n spin almost cancel each other — what remains is R_{n-m}, the relative rotation between them. So the attention score between token m and token n depends only on how far apart they are (n−m), not on where either sits in absolute terms. This is what makes RoPE powerful for long contexts: the model generalizes to position gaps it has never seen, because relative distance — not absolute position — drives attention.

The result depends only on the relative position $n - m$, not on $m$ or $n$ individually.

## Key Equations

**Frequency base:** Each dimension pair $i$ rotates at a different speed — lower pairs spin fast (short-range position signals), higher pairs spin slow (long-range). The base-10000 geometric spacing ensures unique angle signatures across positions:

$$\theta_i = \text{base}^{-2i/d}, \quad \text{base} = 10000$$


**Rotation matrix (block diagonal):** The full rotation applies independently to each pair of dimensions. The block-diagonal structure means no mixing between dimension pairs — each 2×2 block rotates its pair by angle $m\theta_i$:

$$R_m = \begin{bmatrix} \cos(m\theta_0) & -\sin(m\theta_0) & & \\ \sin(m\theta_0) & \cos(m\theta_0) & & \\ & & \cos(m\theta_1) & -\sin(m\theta_1) \\ & & \sin(m\theta_1) & \cos(m\theta_1) \\ & & & & \ddots \end{bmatrix}$$


**Complex number formulation** (equivalent but more efficient):

$$f(x, m) = x \cdot e^{im\theta}$$


treating each pair $(x_{2i}, x_{2i+1})$ as a complex number $x_{2i} + x_{2i+1} \cdot j$.

???+ eli5 "🧸 Explain Like I'm 5"
    RoPE makes position *relative* for free. Think of each dimension pair in a query or key as a little clock hand; **RoPE** rotates the hand by an angle tied to the token's position **m** and a base frequency **θ_i** — low-index pairs spin fast, high-index pairs spin slowly, together giving each position a unique time signature. The frequency **θ_i = base^{−2i/d}** spreads these speeds geometrically; with **base = 10000**, the slowest pair needs about 10,000 positions for one full turn. In practice this rotation is computed as **f(x, m) = x · e^{imθ}** by treating each dimension pair as a complex number — a faster, numerically cleaner operation than the full matrix multiply. When you take the dot product **(R_m q)^T (R_n k)**, every absolute spin cancels except the *difference* **n − m**, so the attention score naturally encodes relative distance — no extra position bias needed.

=== "Full Implementation"

    ```python
    import numpy as np
    
    
    def precompute_freqs(dim, max_seq_len, base=10000.0):
        """
        Precompute the rotation frequencies for RoPE.
    
        Args:
            dim: model dimension (must be even)
            max_seq_len: maximum sequence length
            base: frequency base (default 10000)
    
        Returns:
            freqs: (max_seq_len, dim // 2) rotation angles
        """
        assert dim % 2 == 0, "Dimension must be even"
    
        # θ_i = base^(-2i/d) for i = 0, 1, ..., d/2 - 1
        i = np.arange(0, dim, 2, dtype=np.float64)
        theta = 1.0 / (base ** (i / dim))  # (dim // 2,)
    
        # Position indices: m = 0, 1, ..., max_seq_len - 1
        m = np.arange(max_seq_len, dtype=np.float64)  # (max_seq_len,)
    
        # Outer product: freqs[m, i] = m * θ_i
        freqs = np.outer(m, theta)  # (max_seq_len, dim // 2)
    
        return freqs.astype(np.float32)
    
    
    def apply_rope(x, freqs):
        """
        Apply rotary position encoding to a tensor.
    
        Using the real-valued formulation:
        For each pair (x[2i], x[2i+1]):
            x'[2i]   = x[2i] * cos(freq) - x[2i+1] * sin(freq)
            x'[2i+1] = x[2i] * sin(freq) + x[2i+1] * cos(freq)
    
        Args:
            x: (..., seq_len, dim) -- input tensor (Q or K)
            freqs: (seq_len, dim // 2) -- precomputed frequencies
    
        Returns:
            (..., seq_len, dim) -- rotated tensor
        """
        dim = x.shape[-1]
        seq_len = x.shape[-2]
    
        # Reshape x to separate pairs: (..., seq_len, dim//2, 2)
        x_pairs = x.reshape(*x.shape[:-1], dim // 2, 2)
    
        # Split into even and odd components
        x_even = x_pairs[..., 0]  # (..., seq_len, dim//2)
        x_odd = x_pairs[..., 1]   # (..., seq_len, dim//2)
    
        # Get cos and sin of frequencies
        cos_freqs = np.cos(freqs[:seq_len])  # (seq_len, dim//2)
        sin_freqs = np.sin(freqs[:seq_len])  # (seq_len, dim//2)
    
        # Broadcast: add dimensions for batch/heads
        while cos_freqs.ndim < x_even.ndim:
            cos_freqs = np.expand_dims(cos_freqs, axis=0)
            sin_freqs = np.expand_dims(sin_freqs, axis=0)
    
        # Apply rotation
        x_even_rot = x_even * cos_freqs - x_odd * sin_freqs
        x_odd_rot = x_even * sin_freqs + x_odd * cos_freqs
    
        # Interleave back: (..., seq_len, dim//2, 2) -> (..., seq_len, dim)
        x_rot = np.stack([x_even_rot, x_odd_rot], axis=-1)
        x_rot = x_rot.reshape(*x_rot.shape[:-2], dim)
    
        return x_rot
    
    
    def apply_rope_complex(x, freqs):
        """
        Apply RoPE using the complex number formulation.
        Equivalent to the real version but cleaner math.
    
        Treats pairs (x[2i], x[2i+1]) as complex numbers and multiplies
        by e^(i*m*θ).
        """
        dim = x.shape[-1]
        seq_len = x.shape[-2]
    
        # Split into pairs and form complex numbers
        x_complex = x[..., 0::2] + 1j * x[..., 1::2]  # (..., seq_len, dim//2)
    
        # Rotation: e^(i*m*θ)
        cos_freqs = np.cos(freqs[:seq_len])
        sin_freqs = np.sin(freqs[:seq_len])
        rotation = cos_freqs + 1j * sin_freqs  # (seq_len, dim//2)
    
        # Broadcast
        while rotation.ndim < x_complex.ndim:
            rotation = np.expand_dims(rotation, axis=0)
    
        # Apply rotation
        x_rotated = x_complex * rotation
    
        # Convert back to real: interleave real and imaginary parts
        x_out = np.zeros_like(x)
        x_out[..., 0::2] = x_rotated.real
        x_out[..., 1::2] = x_rotated.imag
    
        return x_out
    
    
    def verify_relative_position(dim=64, max_len=128):
        """
        Verify that the dot product after RoPE depends only on
        relative position, not absolute position.
        """
        freqs = precompute_freqs(dim, max_len)
    
        np.random.seed(42)
        q = np.random.randn(dim).astype(np.float32)
        k = np.random.randn(dim).astype(np.float32)
    
        # Compute dot product at different absolute positions
        # but same relative distance
        rel_dist = 5
        results = []
    
        for pos in range(10, 50):
            q_pos = apply_rope(q[np.newaxis, np.newaxis, :],
                               freqs[pos:pos+1, :])[0, 0, :]
            k_pos_plus = apply_rope(k[np.newaxis, np.newaxis, :],
                                    freqs[pos + rel_dist:pos + rel_dist + 1, :])[0, 0, :]
            dot = np.dot(q_pos, k_pos_plus)
            results.append(dot)
    
        # All should be approximately equal
        results = np.array(results)
        max_diff = np.max(np.abs(results - results[0]))
        print(f"Relative distance = {rel_dist}")
        print(f"Dot products across positions: min={results.min():.6f}, "
              f"max={results.max():.6f}, max_diff={max_diff:.2e}")
        assert max_diff < 1e-5, f"Dot products differ by {max_diff}!"
        print("✓ RoPE relative position property verified!")
    
    
    # --- Demo ---
    if __name__ == "__main__":
        dim, seq_len, n_heads = 64, 32, 8
    
        # Precompute frequencies
        freqs = precompute_freqs(dim, seq_len, base=10000)
        print(f"Frequencies shape: {freqs.shape}")
        print(f"First 5 θ values: {1.0 / (10000 ** (np.arange(5) * 2 / dim))}")
    
        # Apply to random Q, K
        np.random.seed(42)
        Q = np.random.randn(n_heads, seq_len, dim).astype(np.float32)
        K = np.random.randn(n_heads, seq_len, dim).astype(np.float32)
    
        Q_rot = apply_rope(Q, freqs)
        K_rot = apply_rope(K, freqs)
    
        print(f"\nQ shape: {Q.shape} -> Q_rot shape: {Q_rot.shape}")
        print(f"K shape: {K.shape} -> K_rot shape: {K_rot.shape}")
    
        # Verify: norm should be preserved (rotation is orthogonal)
        q_norm_before = np.linalg.norm(Q[0, 0])
        q_norm_after = np.linalg.norm(Q_rot[0, 0])
        print(f"\nNorm preservation: before={q_norm_before:.6f}, "
              f"after={q_norm_after:.6f}")
    
        # Verify: relative position property
        print("\n=== Verifying Relative Position Property ===")
        verify_relative_position(dim=64, max_len=128)
    
        # Compare real vs complex implementations
        print("\n=== Real vs Complex Implementation ===")
        Q_rot_complex = apply_rope_complex(Q, freqs)
        diff = np.max(np.abs(Q_rot - Q_rot_complex))
        print(f"Max difference between real and complex: {diff:.2e}")
    
        # Show frequency spectrum
        print("\n=== Frequency Spectrum ===")
        for i in [0, dim // 8, dim // 4, dim // 2 - 1]:
            theta = 1.0 / (10000 ** (2 * i / dim))
            wavelength = 2 * np.pi / theta
            print(f"  dim pair {i:2d}: θ={theta:.6f}, wavelength={wavelength:.1f}")
    
    ```

=== "Step-by-Step"

    ### 1. Frequency Computation

    The frequencies $\theta_i = 10000^{-2i/d}$ form a geometric sequence from high frequency (near 1) to low frequency (near 0). Low-index dimensions rotate quickly (capturing fine-grained position), high-index dimensions rotate slowly (capturing coarse position). This mirrors the multi-scale nature of sinusoidal encoding.

    ### 2. Pairwise Rotation

    Each pair of dimensions $(x_{2i}, x_{2i+1})$ is treated as a 2D vector and rotated by angle $m \cdot \theta_i$. This is a standard 2D rotation matrix application. The rotation angle is linear in position $m$.

    ### 3. Why It Works for Attention

    When we compute $q^T k$ after RoPE, the rotation matrices cancel except for the relative rotation:

    $$(R_m q)^T (R_n k) = q^T R_m^T R_n k = q^T R_{n-m} k$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For attention with RoPE, the score depends on how far apart two tokens are, not just their absolute positions. That lets the model reuse the same attention pattern at different places in the sequence.


    This means the attention score naturally encodes relative distance without any explicit position bias.

    ### 4. Complex Number Formulation

    The real-valued rotation is mathematically equivalent to multiplying a complex number by $e^{im\theta}$. The complex version is often more efficient in practice (fewer operations) and is what libraries like PyTorch use internally.

    ```python
    def apply_rope_complex(x, freqs):
        """
        Apply RoPE using the complex number formulation.
        Equivalent to the real version but cleaner math.
        Treats pairs (x[2i], x[2i+1]) as complex numbers and multiplies
        by e^(i*m*θ).
        """
        dim = x.shape[-1]
        seq_len = x.shape[-2]
        # Split into pairs and form complex numbers
        x_complex = x[..., 0::2] + 1j * x[..., 1::2]  # (..., seq_len, dim//2)
        # Rotation: e^(i*m*θ)
        cos_freqs = np.cos(freqs[:seq_len])
        sin_freqs = np.sin(freqs[:seq_len])
        rotation = cos_freqs + 1j * sin_freqs  # (seq_len, dim//2)
        # Broadcast
        while rotation.ndim < x_complex.ndim:
            rotation = np.expand_dims(rotation, axis=0)
        # Apply rotation
        x_rotated = x_complex * rotation
        # Convert back to real: interleave real and imaginary parts
        x_out = np.zeros_like(x)
        x_out[..., 0::2] = x_rotated.real
        x_out[..., 1::2] = x_rotated.imag
        return x_out
    ```



## Complex Formulation

The rotation can be written compactly using complex arithmetic. Treating each pair as $z = x_{2i} + x_{2i+1}j$:

$$z' = z \cdot e^{im\theta_i} = z \cdot (\cos(m\theta_i) + j\sin(m\theta_i))$$


Expanding:

$$\text{Re}(z') = x_{2i}\cos(m\theta_i) - x_{2i+1}\sin(m\theta_i)$$


The imaginary part follows the same structure with swapped signs:

$$\text{Im}(z') = x_{2i}\sin(m\theta_i) + x_{2i+1}\cos(m\theta_i)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The same rotation can be written more compactly with complex numbers. Treat each pair **(x_{2i}, x_{2i+1})** as a single complex number **z**; multiplying by **e^{imθ_i}** — which is just **cos(mθ_i) + j·sin(mθ_i)** — rotates that number by angle **m·θ_i** in one step. Expanding shows it is identical to the 2×2 matrix: the real part **Re(z')** is **x_{2i}·cos − x_{2i+1}·sin** (the top row), and the imaginary part **Im(z')** is **x_{2i}·sin + x_{2i+1}·cos** (the bottom row). Same rotation, same result, just tidier notation that libraries like PyTorch actually use.

This matches the matrix rotation exactly.

## Position Interpolation

When extending to longer sequences than training, we can interpolate positions:

$$\theta_i' = \theta_i \cdot \frac{L_{\text{train}}}{L_{\text{target}}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Position Interpolation, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


This "squeezes" the position encoding into the range the model was trained on. For example, a model trained on 4K context can be extended to 16K by scaling frequencies by 4x.

!!! info "Position Interpolation vs. NTK-aware Scaling"
    PI scales all frequencies uniformly. NTK-aware scaling modifies the base instead: $\text{base}' = \text{base} \cdot (L_{\text{target}} / L_{\text{train}})^{d/(d-2)}$. This preserves high-frequency components better.

## Comparison: Sinusoidal vs. RoPE

| Property | Sinusoidal | RoPE |
|----------|-----------|------|
| Application | Added to embeddings | Multiplied into Q, K |
| Relative position | Requires extra computation | Built into dot product |
| Extrapolation | Poor | Better with interpolation |
| Parameters | None | None |
| Used by | Original Transformer, BERT | LLaMA, Mistral, Qwen |

## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Precompute frequencies | $O(d \cdot S)$ | $O(d \cdot S)$ |
| Apply RoPE | $O(n \cdot S \cdot d)$ | $O(n \cdot S \cdot d)$ |

where $n$ = batch/heads, $S$ = sequence length, $d$ = dimension. The apply step is element-wise, so it's very fast — no matrix multiplications.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - RoPE rotates Q and K rather than adding position embeddings
    - The dot product of rotated vectors naturally gives relative position
    - Each dimension pair has a different frequency (multi-scale)
    - It's equivalent to complex multiplication by $e^{im\theta}$
    - Position interpolation enables context extension beyond training length
    - Sinusoidal encoding adds to embeddings; RoPE applies to Q/K only

**Common question phrasings:**

- "How does RoPE encode position information?"
- "Why is relative position important for attention?"
- "How do you extend a model to longer contexts?"

## Common Follow-Up Questions

- **Q: Why not apply RoPE to V as well?**
  A: V is used in the weighted sum (not the dot product), so position encoding on V wouldn't contribute to the relative position property. Only Q and K participate in the score computation.

- **Q: What about ALiBi?**
  A: ALiBi adds a position-dependent bias directly to attention scores: $\text{score}_{ij} = q_i^T k_j - m \cdot |i - j|$. It's simpler but less expressive. LLaMA-style models prefer RoPE; some BLOOM models use ALiBi.

- **Q: How does RoPE interact with KV cache?**
  A: Cached keys already have RoPE applied at their original positions. New queries get RoPE at the current position. The dot product naturally produces the correct relative distance.

## Common Mistakes & Bugs

!!! warning "Watch Out"
    - **Applying RoPE to V**: RoPE should only be applied to Q and K. Applying it to V corrupts the values without any benefit.
    - **Wrong frequency formula**: The exponent should be $-2i/d$, not $-i/d$. Forgetting the factor of 2 means you compute too many or too few frequencies.
    - **Not handling even/odd correctly**: The pairs are $(x_0, x_1), (x_2, x_3), \ldots$ — consecutive dimensions, not alternating even/odd indices. `x[..., 0::2]` and `x[..., 1::2]` correctly select these.
    - **Re-applying RoPE with KV cache**: During decode, the cached keys already have RoPE applied. Don't re-apply RoPE to cached keys — only apply to the new key.
    - **Position index off by one**: Position 0 is the first token. If your code starts at position 1, all rotations are off by one frequency step.
    - **Not preserving norms**: Rotation is orthogonal, so $\|R_m x\| = \|x\|$. If your implementation changes the norm, there's a bug in the rotation formula.

## Connections

- **Prerequisite:** [Attention Mechanism](../../coding/implement-from-scratch/attention-mechanism.md) — RoPE modifies how Q, K interact in attention
- **Related:** [KV Cache](kv-cache.md) — cached keys retain their RoPE encoding
- **Next:** [LoRA Layer](lora-layer.md) — fine-tuning with RoPE-aware models

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What key property does RoPE provide when computing the dot product of rotated query and key vectors?", "options": ["The dot product depends on absolute positions of both Q and K", "The dot product depends only on the relative position (n - m) between Q and K", "The dot product is always equal to 1 regardless of position", "The dot product eliminates the need for attention scores"], "correct": 1, "explanation": "RoPE is designed so that (R_m q)^T (R_n k) = q^T R_{n-m} k. The rotation matrices cancel out except for the relative rotation, meaning the attention score naturally encodes relative distance without explicit position bias."}, {"question": "Why is RoPE applied only to Q and K, and not to the value vector V?", "options": ["V vectors are too large to rotate efficiently", "V is used in a weighted sum, not a dot product, so position encoding on V would not contribute the relative position property", "Applying RoPE to V would cause numerical overflow", "V already has its own sinusoidal encoding built in"], "correct": 1, "explanation": "The relative position property of RoPE emerges from the dot product Q^T K. Since V participates in a weighted sum (not a dot product with position-dependent scores), applying RoPE to V would corrupt the values without providing any position-awareness benefit."}, {"question": "What is the formula for computing the frequency θ_i in RoPE, and what does the base value of 10000 control?", "options": ["θ_i = 10000^(2i/d); base controls the maximum sequence length", "θ_i = 10000^(-2i/d); base controls the geometric decay rate of frequencies across dimension pairs", "θ_i = 10000^(-i/d); base controls the number of attention heads", "θ_i = 2π/10000; base controls the rotation speed of all dimensions equally"], "correct": 1, "explanation": "The frequency formula is θ_i = base^(-2i/d) where base defaults to 10000. This creates a geometric sequence from high frequency (near 1 for small i) to low frequency (near 0 for large i). The factor of 2 in the exponent is critical — forgetting it computes too many or too few frequencies."}, {"question": "How does position interpolation extend a RoPE-based model to longer sequences than it was trained on?", "options": ["It adds new frequency components for the extra positions", "It scales all frequencies by L_train/L_target to squeeze positions into the trained range", "It doubles the base frequency value", "It applies RoPE twice at each position"], "correct": 1, "explanation": "Position interpolation multiplies all frequencies by L_train/L_target, effectively compressing the position encoding into the range the model saw during training. For example, a 4K-trained model extended to 16K uses frequencies scaled by 4x, so position 16K appears as position 4K to the model."}, {"question": "What happens if you re-apply RoPE to cached keys during autoregressive decoding?", "options": ["Nothing — RoPE is idempotent", "The keys would be rotated twice, producing incorrect attention scores and corrupted relative positions", "The model would run faster due to double rotation", "Only the most recent key would be affected"], "correct": 1, "explanation": "Cached keys already had RoPE applied at their original positions during the prefill phase. Re-applying RoPE would rotate them again by their position angle, double-encoding the position and breaking the relative position property. Only the new key at the current position should get RoPE applied."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

def rope_encoding(x, position, base=10000):
    \"\"\"Apply Rotary Position Encoding to a vector.\"\"\"
    d = x.shape[-1]
    freqs = base ** (-np.arange(0, d, 2) / d)  # theta_i
    angles = position * freqs  # m * theta_i
    
    # Split into pairs and rotate
    x1 = x[..., 0::2]  # even indices
    x2 = x[..., 1::2]  # odd indices
    
    cos_angles = np.cos(angles)
    sin_angles = np.sin(angles)
    
    # Apply rotation
    x_rotated = np.zeros_like(x)
    x_rotated[..., 0::2] = x1 * cos_angles - x2 * sin_angles
    x_rotated[..., 1::2] = x1 * sin_angles + x2 * cos_angles
    
    return x_rotated

# Example
np.random.seed(42)
d_model = 8
positions = [0, 1, 2, 3]

# Random query/key vectors
q = np.random.randn(d_model)
k = np.random.randn(d_model)

print('Original vectors:')
print(f'  q: {np.round(q, 3)}')
print(f'  k: {np.round(k, 3)}')
print()

# Apply RoPE at different positions
print('Applying RoPE at different positions:')
q_rotated = {}
k_rotated = {}
for pos in positions:
    q_rotated[pos] = rope_encoding(q, pos)
    k_rotated[pos] = rope_encoding(k, pos)
    print(f'  Position {pos} - q_rotated: {np.round(q_rotated[pos][:4], 3)}...')

print()

# Compute dot products (relative position matters!)
print('Dot products (showing relative position property):')
for i in range(len(positions)):
    for j in range(len(positions)):
        dot = np.dot(q_rotated[i], k_rotated[j])
        print(f'  q@pos{i} . k@pos{j} = {dot:.3f}  (relative distance: {j-i})')

print()
print('Key insight: dot product depends on relative position (j-i), not absolute positions!')
print('For example, q@pos0 . k@pos2 ≈ q@pos1 . k@pos3 (both have relative distance 2)')
"></div>

<div class="flashcard-deck" data-deck-id="rope-encoding" data-cards='[{"front": "What key property does RoPE provide when computing the dot product of rotated query and key vectors?", "back": "The dot product depends only on the relative position (n - m) between Q and K, not absolute positions. (R_m q)^T (R_n k) = q^T R_{n-m} k."}, {"front": "Why is RoPE applied only to Q and K, and not to V?", "back": "V is used in a weighted sum, not a dot product, so position encoding on V would not contribute to the relative position property."}, {"front": "What is the formula for computing the frequency theta_i in RoPE?", "back": "theta_i = base^(-2i/d) where base = 10000. This creates a geometric sequence from high frequency (near 1) to low frequency (near 0)."}, {"front": "How does position interpolation extend RoPE to longer contexts?", "back": "Scaling frequencies by L_train/L_target squeezes the encoding into the trained range. For example, scaling frequencies by 4x extends 4K context to 16K."}, {"front": "Why should you not apply RoPE to cached keys again during decode?", "back": "Cached keys already have RoPE applied at their original positions. Re-applying RoPE would corrupt the position information."}, {"front": "What is the complex number formulation of RoPE?", "back": "Treat each dimension pair as a complex number z = x_{2i} + x_{2i+1}*j and rotate by multiplying by e^{i*m*theta_i}. Mathematically equivalent to the matrix rotation."}]'></div>

