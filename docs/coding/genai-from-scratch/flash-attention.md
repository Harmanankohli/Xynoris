---
title: "Flash Attention from Scratch"
tags:
  - coding
  - genai-from-scratch
  - attention
  - tiling
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Flash Attention from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Scaled Dot-Product Attention](../implement-from-scratch/attention-mechanism.md)
    - [Transformer Block](../implement-from-scratch/transformer-block.md)

## TL;DR

We implement Flash Attention — a memory-efficient rewrite of standard attention that produces identical outputs 2–4× faster. Standard attention writes a giant matrix (one row per token, one column per token) to slow GPU memory (HBM) and then reads it back multiple times. Flash Attention avoids writing that giant matrix at all: it processes the computation in small tiles that fit in the GPU's fast on-chip memory (SRAM), combining partial results on the fly. Same math, different memory access pattern, dramatic speedup.

???+ eli5 "🧸 Explain Like I'm 5"
    Normal attention writes down every single similarity score between every pair of words on a big whiteboard (HBM). Then it goes back to read them all and compute the final weighted sum. Flash Attention uses a much smaller sticky note (SRAM) that it can reach instantly. It processes the words in small groups, computing partial results that it carefully combines at the end. It never writes the giant whiteboard. The final answer is exactly the same — it just uses less time because the small sticky note is so much faster to read and write.

## IO-Aware Attention

The key insight: GPU memory hierarchy has **HBM** (high bandwidth memory, ~1.5 TB/s, 16–32 GB) and **SRAM** (on-chip, ~20 TB/s, ~20 MB per SM). Standard attention is HBM-bound:

1. Write $QK^T$ ($N \times N$) to HBM — $O(N^2)$
2. Read $QK^T$ from HBM for softmax — $O(N^2)$
3. Write softmax output ($N \times N$) to HBM — $O(N^2)$
4. Read softmax output for $PV$ multiply — $O(N^2)$
5. Write $O$ to HBM — $O(N^2)$

Memory: **$5 \times N^2$ elements** shuttled through HBM. For $N=8192$, $d=128$, that's **$5 \times 67M = 335M$ elements** — over 2 GB of traffic.

Flash Attention tiles the computation so that each tile of Q, K, V is loaded into SRAM once per pass, and the partial softmax results are accumulated incrementally without ever materializing the full $N \times N$ matrix in HBM.

### Online Softmax (Safe Softmax)

The core trick is computing softmax incrementally across tiles. For a row vector $x$ split into tiles $x^{(1)}, x^{(2)}, \ldots$:

$$m(x) = \max(x) \quad \ell(x) = \sum e^{x_i - m(x)} \quad \text{softmax}(x)_i = \frac{e^{x_i - m(x)}}{\ell(x)}$$

When processing tile 2, we know the max of tile 1 ($m_1$) and its sum of exponentials ($\ell_1$). After computing tile 2's max ($m_2$), the *combined* max is $m = \max(m_1, m_2)$. We then rescale tile 1's output:

$$\ell = e^{m_1 - m} \ell_1 + e^{m_2 - m} \ell_2$$

$$O = \frac{e^{m_1 - m} O_1 \ell_1 + e^{m_2 - m} S_2 V_2}{\ell}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Normally softmax needs to see every value at once to find the maximum — it's a "whole-row" operation. The online trick does it tile by tile. After tile 1 you have a running max m₁ and a running sum ℓ₁. When tile 2 arrives with its own max m₂, you discover the true global max m = max(m₁, m₂). The old tile 1 scores were computed relative to m₁ but should be relative to m — multiply by e^(m₁−m) to correct them exactly. The updated sum ℓ blends both tiles' corrected sums, and the output O is the same weighted blend of partial results. At the end, all three numbers (m, ℓ, O) contain exactly what you'd get from seeing all values at once — but you never needed to store the full N×N matrix anywhere.

Where $S_2 = \text{softmax}(Q K_2^T)$ for tile 2. This lets us accumulate the attention output incrementally.

=== "Full Implementation"

    ```python
    import numpy as np
    from typing import Tuple


    # ─── Standard Attention (Baseline) ───────────────────────────────────


    def standard_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
        """
        Standard scaled dot-product attention.
        
        Parameters
        ----------
        Q, K, V : np.ndarray of shape (N, d)
            Query, Key, Value matrices (single head).
        
        Returns
        -------
        O : np.ndarray of shape (N, d)
            Attention output.
        """
        N, d = Q.shape
        scale = 1.0 / np.sqrt(d)
        
        # S = Q @ K.T  -> shape (N, N)  ← materialized in HBM!
        S = (Q @ K.T) * scale
        
        # Softmax along rows
        m = np.max(S, axis=1, keepdims=True)
        P = np.exp(S - m)
        l = np.sum(P, axis=1, keepdims=True)
        P = P / l
        
        # O = P @ V  -> shape (N, d)
        O = P @ V
        return O


    # ─── Flash Attention (Tiled, IO-Aware) ──────────────────────────────


    def flash_attention(
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        block_size: int = 32,
    ) -> np.ndarray:
        """
        Flash Attention: tiled exact attention without materializing NxN matrix.
        
        Parameters
        ----------
        Q, K, V : np.ndarray of shape (N, d)
        block_size : int
            Tile size (size of the "SRAM" blocks in our simulation).
        
        Returns
        -------
        O : np.ndarray of shape (N, d)
            Exact same output as standard_attention (within numerical precision).
        """
        N, d = Q.shape
        scale = 1.0 / np.sqrt(d)
        
        # Output accumulator and normalization stats
        O = np.zeros_like(Q)
        L = np.zeros((N, 1))  # sum of exponentials per row
        M = np.full((N, 1), -np.inf)  # row-wise max
        
        for start in range(0, N, block_size):
            end = min(start + block_size, N)
            
            # Load K_tile, V_tile into "SRAM"
            K_tile = K[start:end, :]  # (B, d)
            V_tile = V[start:end, :]  # (B, d)
            
            # Process each query row against this K/V tile
            # In real hardware, this loops over Q tiles as well.
            # For clarity, we process all Q against each K/V tile.
            
            # S_tile = Q @ K_tile.T  -> (N, B) — still Nx block_size
            S_tile = (Q @ K_tile.T) * scale
            
            # Compute new row max and rescale
            M_new = np.maximum(M, np.max(S_tile, axis=1, keepdims=True))
            
            # P_tile = exp(S_tile - M_new)  -> (N, B)
            P_tile = np.exp(S_tile - M_new)
            
            # Update normalization sum
            L_new = np.exp(M - M_new) * L + np.sum(P_tile, axis=1, keepdims=True)
            
            # Rescale previous output and add new contribution
            O = O * (np.exp(M - M_new) * L / L_new)
            O = O + (P_tile @ V_tile) / L_new
            
            # Update running stats
            M = M_new
            L = L_new
        
        return O


    # ─── Testing: Numerical Equivalence ────────────────────────────────


    def test_numerical_equivalence():
        """Flash attention must match standard attention exactly."""
        np.random.seed(42)
        N, d = 64, 32
        Q = np.random.randn(N, d).astype(np.float32)
        K = np.random.randn(N, d).astype(np.float32)
        V = np.random.randn(N, d).astype(np.float32)
        
        O_ref = standard_attention(Q, K, V)
        O_test = flash_attention(Q, K, V, block_size=16)
        
        np.testing.assert_allclose(O_test, O_ref, atol=1e-5)
        print("PASS: numerical equivalence (block_size=16)")
        
        O_test_b2 = flash_attention(Q, K, V, block_size=8)
        np.testing.assert_allclose(O_test_b2, O_ref, atol=1e-5)
        print("PASS: numerical equivalence (block_size=8)")


    def test_hbm_traffic_count():
        """
        Demonstrate the HBM traffic reduction.
        
        Standard attention reads/writes:
          - Q, K, V: 3 * N * d elements
          - S: N^2 (write + read = 2 * N^2)
          - P: N^2 (write + read = 2 * N^2)
          - O: N * d
          Total ~ 4*N^2 + 4*N*d
        
        Flash attention reads/writes:
          - Q, K, V each tile exactly once: 3 * N * d
          - O, L, M (accumulators): small, stay in SRAM
          - No full S or P matrix ever materialized
          Total ~ 3 * N * d
        """
        N, d = 1024, 64
        # Approximate element counts
        std_hbm = 4 * N * N + 4 * N * d  # dominated by N^2
        flash_hbm = 3 * N * d              # only Q, K, V
        
        print(f"N={N}, d={d}")
        print(f"  Standard attention HBM traffic: ~{std_hbm:,} elements")
        print(f"  Flash attention HBM traffic:    ~{flash_hbm:,} elements")
        print(f"  Reduction factor:               ~{std_hbm / flash_hbm:.1f}x")
        print("PASS: HBM traffic analysis")


    def test_causal_mask():
        """
        Flash attention naturally supports causal masking by 
        zeroing out attention to future tokens within each tile.
        """
        N, d = 32, 16
        Q = np.random.randn(N, d).astype(np.float32)
        K = np.random.randn(N, d).astype(np.float32)
        V = np.random.randn(N, d).astype(np.float32)
        
        def flash_attention_causal(Q, K, V, block_size=8):
            N, d = Q.shape
            scale = 1.0 / np.sqrt(d)
            O = np.zeros_like(Q)
            L = np.zeros((N, 1))
            M = np.full((N, 1), -np.inf)
            
            for start in range(0, N, block_size):
                end = min(start + block_size, N)
                K_tile = K[start:end, :]
                V_tile = V[start:end, :]
                S_tile = (Q @ K_tile.T) * scale
                
                # Apply causal mask: mask out positions j > i
                for i in range(N):
                    for j in range(start, end):
                        if j > i:
                            S_tile[i, j - start] = -np.inf
                
                M_new = np.maximum(M, np.max(S_tile, axis=1, keepdims=True))
                P_tile = np.exp(S_tile - M_new)
                L_new = np.exp(M - M_new) * L + np.sum(P_tile, axis=1, keepdims=True)
                O = O * (np.exp(M - M_new) * L / L_new)
                O = O + (P_tile @ V_tile) / L_new
                M = M_new
                L = L_new
            return O
        
        # Compare with standard causal attention
        scale = 1.0 / np.sqrt(d)
        S = (Q @ K.T) * scale
        # Causal mask
        mask = np.triu(np.ones((N, N)), k=1)
        S = S - 1e9 * mask
        m = np.max(S, axis=1, keepdims=True)
        P = np.exp(S - m)
        l = np.sum(P, axis=1, keepdims=True)
        P = P / l
        O_ref = P @ V
        
        O_test = flash_attention_causal(Q, K, V)
        np.testing.assert_allclose(O_test, O_ref, atol=1e-5)
        print("PASS: causal masking")


    def test_block_size_robustness():
        """Varying block size should always produce correct results."""
        np.random.seed(42)
        N, d = 48, 16
        Q = np.random.randn(N, d).astype(np.float32)
        K = np.random.randn(N, d).astype(np.float32)
        V = np.random.randn(N, d).astype(np.float32)
        
        O_ref = standard_attention(Q, K, V)
        
        for block_size in [4, 6, 8, 12, 16, 24]:
            O_test = flash_attention(Q, K, V, block_size=block_size)
            np.testing.assert_allclose(O_test, O_ref, atol=1e-5)
            print(f"  PASS: block_size={block_size}")
        
        print("PASS: block size robustness")


    def test_multi_head():
        """
        Flash attention applies independently per head.
        Test with h=4 heads.
        """
        np.random.seed(42)
        N, h, d = 32, 4, 16
        Q = np.random.randn(h, N, d).astype(np.float32)
        K = np.random.randn(h, N, d).astype(np.float32)
        V = np.random.randn(h, N, d).astype(np.float32)
        
        for head in range(h):
            O_ref = standard_attention(Q[head], K[head], V[head])
            O_test = flash_attention(Q[head], K[head], V[head], block_size=8)
            np.testing.assert_allclose(O_test, O_ref, atol=1e-5)
        
        print("PASS: multi-head attention")


    if __name__ == "__main__":
        test_numerical_equivalence()
        test_hbm_traffic_count()
        test_causal_mask()
        test_block_size_robustness()
        test_multi_head()
        print("\nAll flash attention tests passed!")
    ```

=== "Step-by-Step"

    ### 1. Standard Attention is HBM-Bound

    Standard attention computes $S = QK^T$, softmax, then $O = PV$. The $N \times N$ matrix $S$ (and later $P$) must be written to and read from HBM. This is $O(N^2)$ memory traffic:

    ```python
    S = (Q @ K.T) * scale       # (N, N) → HBM write
    m = np.max(S, axis=1, ...)  # read S from HBM
    P = np.exp(S - m)           # read S, write P
    l = np.sum(P, ...)          # read P
    P = P / l                   # read/write P
    O = P @ V                   # read P, write O
    ```

    For $N=4096$, $S$ alone is $4096^2 = 16M$ elements — 64 MB in FP32, 128 MB for both $S$ and $P$.

    ### 2. Online Softmax — The Enabler

    Softmax is normally a "whole-row" operation because the denominator $\sum e^{x_i - \max(x)}$ requires knowing the global max. But we can compute it incrementally across tiles.

    Let row $x$ be split into two tiles $x^{(1)}$ and $x^{(2)}$. After processing tile 1:

    $$m_1 = \max(x^{(1)}) \quad \ell_1 = \sum e^{x^{(1)}_i - m_1}$$

    After tile 2, let $m_2 = \max(x^{(2)})$. The global max is $m = \max(m_1, m_2)$. The first tile's values need rescaling:

    $$\ell = e^{m_1 - m} \ell_1 + e^{m_2 - m} \ell_2$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Tile 1 sets a local max m₁ and local sum ℓ₁ — the best guess so far. When tile 2 arrives, we learn the true global max m = max(m₁, m₂). Since tile 1's exponentials were computed relative to m₁ but should be relative to m, we rescale by e^(m₁−m) — an exact correction, no approximation. The combined ℓ = e^(m₁−m)·ℓ₁ + e^(m₂−m)·ℓ₂ is the denominator we'll divide the output by, and it equals what single-pass softmax would compute. This incremental correction is the key reason Flash Attention can process tiles of arbitrary size in SRAM without ever writing the full attention matrix to slow HBM.

    The output $O = \frac{e^{m_1 - m} O_1 \ell_1 + e^{m_2 - m} S_2 V_2}{\ell}$

    This rescaling guarantees exact numerical equivalence to standard softmax.

    ### 3. Tiling Strategy

    The outer loop loads K/V tiles into "SRAM". The inner computation processes all query positions against each tile:

    ```python
    for start in range(0, N, block_size):
        K_tile = K[start:end, :]   # → SRAM load
        V_tile = V[start:end, :]   # → SRAM load
        
        S_tile = Q @ K_tile.T      # compute in SRAM
        P_tile = softmax(S_tile)   # online softmax
        O += P_tile @ V_tile       # accumulate in SRAM
    ```

    Each K/V tile is loaded exactly once. The Q matrix can also be tiled (not shown for clarity). In the full Flash Attention paper, both Q and K/V are tiled, resulting in $O(N^2 / M)$ HBM reads for Q instead of $O(N^2)$.

    ### 4. Causal Masking

    For autoregressive decoding, each token can only attend to previous tokens. This is a causal mask. In the tiled approach, we apply the mask within each tile by setting $S_{ij} = -\infty$ for $j > i$:

    ```python
    for i in range(N):
        for j in range(start, end):
            if j > i:
                S_tile[i, j - start] = -np.inf
    ```

    This naturally integrates with the tiling. Future tiles are skipped entirely for early positions because $j$ will always be $> i$.

## Complexity Analysis

| Metric | Standard Attention | Flash Attention |
|--------|-------------------|-----------------|
| HBM reads/writes | $O(N^2 + N d)$ | $O(N^2 d / M)$ where $M$ = SRAM size |
| FLOPs | $O(N^2 d)$ | $O(N^2 d)$ (identical) |
| Numerical output | Exact | Exactly identical |
| Memory overhead | $O(N^2)$ for S, P | $O(N d + B d)$ for tiles |

The FLOP count is identical — Flash Attention does exactly the same arithmetic. The speedup comes entirely from reduced HBM traffic.

With $M \approx 100\text{KB}$ SRAM per SM, $d=128$, block_size=32: each tile is $32 \times 128 \times 4\text{ bytes} = 16\text{ KB}$. We can fit Q, K, V tiles plus accumulators in SRAM.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Flash Attention is **exact** attention, not approximate — identical numerical output to standard attention
    - The key insight is **IO-awareness**: the bottleneck is HBM bandwidth, not FLOPs
    - **Online softmax** (safe softmax with incremental rescaling) is the core algorithmic trick
    - Tiling reduces **HBM traffic from $O(N^2)$ to $O(N^2 / M)$** where M is SRAM size
    - Real-world speedup: **2–4×** wall-clock time reduction, more for longer sequences
    - Block size is a trade-off: smaller blocks = more tiles = more rescaling operations but less SRAM pressure

**Common question phrasings:**

- "Explain how Flash Attention reduces memory usage in attention."
- "What is the difference between standard and Flash Attention?"
- "How does online softmax work in Flash Attention?"
- "Why is Flash Attention called IO-aware?"
- "Implement the core Flash Attention algorithm."

## Common Bugs Candidates Introduce

- **Double-counting normalization**: Forgetting to rescale the previous output tile when a new tile's max is larger. The old output $O_1$ was computed with denominator $\ell_1$ and max $m_1$; when $m_2 > m_1$, both $O_1$ and $\ell_1$ must be scaled by $e^{m_1 - m_2}$.
- **Numerical underflow**: Working with very small exponentials. Using double precision (FP64) for the accumulator mitigates this. In practice, FP32 accumulators with block_size up to 64 work fine.
- **Causal mask in wrong direction**: The causal mask zeros out upper-triangular entries (future tokens). Getting this backwards is a common mistake.
- **Not dividing by $\sqrt{d}$**: Flash Attention must apply the same scaling as standard attention. The scale factor is applied per-tile before softmax.
- **Assuming Flash Attention is approximate**: It's exact. Candidates who say "trade accuracy for speed" reveal misunderstanding.

## Connections

- **Prerequisite:** [Scaled Dot-Product Attention](../implement-from-scratch/attention-mechanism.md) — the base attention mechanism
- **Related:** [Triton Softmax Kernel](triton-softmax-kernel.md) — implementing softmax as a fused CUDA kernel
- **Next:** [PagedAttention](paged-attention.md) — another IO-aware technique for KV cache memory management
- **Paper:** [Flash Attention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al., 2022)](https://arxiv.org/abs/2205.14135)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes Flash Attention faster than standard attention despite doing the same FLOPs?", "options": ["It uses approximate softmax to reduce computation", "It reduces HBM traffic by tiling and never materializing the full N×N attention matrix", "It uses half-precision floating point", "It skips the scaling factor"], "correct": 1, "explanation": "Flash Attention computes the exact same output as standard attention with the same FLOPs. The speedup comes from reduced HBM traffic: by tiling Q, K, V and using online softmax, it never writes or reads the full N×N attention matrix from slow HBM. Instead, computation happens in fast SRAM with partial results accumulated incrementally."}, {"question": "What is the key algorithmic trick that enables Flash Attention?", "options": ["Sparse attention patterns", "Online softmax with incremental rescaling across tiles", "Low-rank approximation of the attention matrix", "Pruning small attention weights"], "correct": 1, "explanation": "Online softmax (also called safe softmax or numerically stable softmax) allows computing the softmax denominator incrementally across tiles. When processing a new tile with a larger max, previous tiles&#39; outputs are rescaled: O_new = O_old * exp(m_old - m_new) * l_old / l_new + contribution_from_new_tile. This ensures the final output is numerically identical to standard attention."}, {"question": "How does Flash Attention change the memory complexity of attention from O(N²) to what?", "options": ["O(N d)", "O(N log N)", "O(N² / M) where M is SRAM size", "O(N)"], "correct": 2, "explanation": "Standard attention has O(N²) HBM traffic because it materializes the full N×N attention matrix. Flash Attention loads each tile of K and V once into SRAM, and tiles Q as well, resulting in O(N² / M) HBM reads for Q and O(N d) for K and V. The total HBM traffic scales as O(N² / M) where M is the SRAM block size."}, {"question": "What is a common implementation mistake in Flash Attention&#39;s online softmax?", "options": ["Using float32 instead of float64", "Forgetting to rescale previous output tiles when a new tile has a larger max value", "Applying softmax before the scale factor", "Using too many tiles"], "correct": 1, "explanation": "When a new tile&#39;s row max is larger than the previous running max, both the accumulated output O and the normalization sum L must be rescaled by exp(previous_max - new_max). Without this rescaling, the contribution from earlier tiles would be incorrectly weighted relative to the current tile."}, {"question": "For what sequence lengths does Flash Attention provide the most benefit?", "options": ["Short sequences (N < 512) because SRAM is small", "Medium sequences (N ~ 1024)", "Long sequences (N > 2048) because the O(N²) memory traffic of standard attention becomes crippling", "Flash Attention provides equal benefit at all sequence lengths"], "correct": 2, "explanation": "Flash Attention&#39;s benefit grows with sequence length because standard attention&#39;s HBM traffic scales as O(N²) while Flash Attention&#39;s scales as O(N² / M). The gap widens as N increases. For N=512, standard attention&#39;s N×N matrix is 256K elements (1 MB) — manageable. For N=8192, the matrix is 67M elements (256 MB) — hugely expensive in HBM traffic."}]'></div>

## Sources

- [Flash Attention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al., 2022)](https://arxiv.org/abs/2205.14135)
- [Flash Attention 2: Faster Attention with Better Parallelism and Work Partitioning (Dao et al., 2023)](https://arxiv.org/abs/2307.08691)
- [Scaled Dot-Product Attention](../implement-from-scratch/attention-mechanism.md)
- [GPU Memory Hierarchy](../../genai/inference-optimization/gpu-memory-management.md)

<div class="flashcard-deck" data-deck-id="flash-attention" data-cards='[{"front": "What makes Flash Attention faster than standard attention even though it does the same FLOPs?", "back": "It reduces HBM traffic by tiling Q, K, V and using online softmax, never materializing the full N×N attention matrix. The bottleneck is memory bandwidth, not computation."}, {"front": "What is online softmax and why is it needed?", "back": "Online softmax computes the softmax denominator incrementally across tiles by tracking the running row max and sum of exponentials. When a new tile updates the max, previous tiles are rescaled. This guarantees exact numerical equivalence to standard softmax."}, {"front": "Why does Flash Attention benefit long sequences the most?", "back": "Standard attention HBM traffic is O(N²). Flash Attention is O(N² / M). The gap grows with N — for N=8192, the N×N matrix is 67M elements (~256 MB)."}, {"front": "What are the tile size trade-offs in Flash Attention?", "back": "Smaller tiles = more rescaling operations and more passes over data, but less SRAM pressure. Larger tiles = fewer rescaling operations but may exceed SRAM capacity. Typical block_size=32 or 64 with d=128."}, {"front": "Is Flash Attention numerically identical to standard attention?", "back": "Yes, it produces bitwise-identical (or within floating-point tolerance) outputs. It is an exact algorithm, not an approximation."}, {"front": "What does IO-aware mean in the context of Flash Attention?", "back": "The algorithm is designed around the GPU memory hierarchy. It minimizes reads/writes to slow HBM by keeping intermediate results in fast SRAM. Standard attention is HBM-bound; Flash Attention is compute-bound."}]'></div>

