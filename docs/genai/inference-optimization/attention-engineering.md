---
title: "Attention Engineering"
tags:
  - genai
  - inference-optimization
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Attention Engineering

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Attention Variants](../llm-internals/attention-variants.md) — MHA, GQA, MQA
    - [KV Cache](../llm-internals/kv-cache.md)
    - [GPU Memory Management](gpu-memory-management.md)

## TL;DR

Standard attention is the biggest computational bottleneck in Transformers: every token must attend to every other token, so doubling the sequence length quadruples the computation and memory. **FlashAttention** is a hardware-aware rewrite that achieves the same result while keeping data in the GPU's fast on-chip memory (SRAM) rather than writing it back to slow GPU memory (HBM) at each step. This 2-4x speedup comes from better memory access patterns, not mathematical shortcuts — the output is identical. **Sparse attention** (used in Mistral, Longformer) limits each token to attending only to a local window of nearby tokens, making the computation grow linearly instead of quadratically with sequence length — at the cost of losing long-range connections. **Ring Attention** distributes the attention computation across multiple GPUs to handle sequences of millions of tokens.

## Intuition

Standard attention computes an $N \times N$ matrix. For $N = 128K$, that's 16 billion values — you can't fit it in fast memory. The traditional approach writes it to HBM (slow), then reads it back for softmax, then writes again. It's like emptying your entire bookshelf onto the floor every time you want to find a quote.

FlashAttention says: keep only what fits on your desk (SRAM), process it in blocks, and pass results between blocks without ever dumping everything to the floor. The online softmax trick makes this possible — you maintain running statistics across tiles and correct at the end. Same math, different memory access pattern.

Sparse attention says: you don't need to look at every book. Just look at nearby shelves (local window), plus occasionally scan the room (dilated/global tokens). Good enough for most purposes, and much faster.

Ring Attention says: if one desk isn't big enough, pass the books around a circle of desks. Overlap the passing with the reading — no idle time.

!!! tip "Key Insight"
    The bottleneck isn't FLOPs — it's memory bandwidth. FlashAttention doesn't reduce FLOPs; it reduces HBM accesses by 10-40×. On modern GPUs, attention is memory-bound, not compute-bound. Making attention IO-aware is the single biggest optimization in the transformer stack.

## How It Works

### FlashAttention Lineage

#### FA-1: IO-Aware Tiling

The core idea: divide $Q$, $K$, $V$ into blocks that fit in SRAM (~20 MB on A100, ~50 MB on H100). Compute attention for each tile, accumulate with online softmax.

**The online softmax trick**:

Standard softmax requires the full vector to compute the denominator. FlashAttention processes tiles sequentially while maintaining:

$$m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}})$$

This line isolates the intermediate quantity that the next equation solves or substitutes.



$$l_{\text{new}} = l_{\text{old}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + l_{\text{tile}} \cdot e^{m_{\text{tile}} - m_{\text{new}}}$$

This line isolates the intermediate quantity that the next equation solves or substitutes.



$$P_{\text{new}} = \text{diag}(l_{\text{old}} / l_{\text{new}})^{-1} P_{\text{old}} + \text{diag}(l_{\text{tile}} / l_{\text{new}})^{-1} P_{\text{tile}}$$


where $m$ is the running max and $l$ is the running sum of exponentials. This guarantees numerical stability and exact (up to floating-point) results.

???+ eli5 "🧸 Explain Like I'm 5"
    The core idea is that you can compute a softmax in pieces and still get the exact answer, as long as you keep the right running totals. Picture a teacher grading papers one pile at a time instead of spreading all 500 across the floor. She tracks two numbers on a clipboard: the highest score seen so far and the running sum of exponentiated scores. Each new pile updates those two numbers, rescaling the old totals so the final grade matches grading everything at once. That is the online softmax trick: it lets FlashAttention process queries, keys, and values in small SRAM tiles without ever writing the full sequence-length-squared score grid to slow HBM — same math, about 40× fewer round-trips.

**HBM access reduction**:

$$\text{Standard: } O(N^2 + Nd) \quad \text{FA-1: } O\left(\frac{N^2 d^2}{M}\right)$$


For $d = 128$, $M = 20\text{ MB}$, $N = 4096$:
- Standard: ~67M HBM accesses for attention matrix
- FA-1: ~1.6M HBM accesses — **40× reduction**

#### FA-2: Better Work Partitioning

FA-2 improves on FA-1 in three ways:

1. **Parallelize over sequence length**: FA-1 parallelizes over batch and head dimensions. FA-2 adds parallelism over the sequence length dimension — multiple threadblocks process different $Q$ blocks simultaneously.
2. **Reduce non-matmul FLOPs**: The rescaling operations (online softmax correction) account for ~40% of runtime in FA-1. FA-2 reduces this by ~50% by fusing more operations and reducing warp synchronization.
3. **Better warp partitioning**: Each tile uses 4 warps instead of 8, reducing shared memory conflicts.

**Result**: ~2× speedup over FA-1. For $N = 4096$, $d = 128$, FA-2 achieves ~75% of theoretical peak memory bandwidth on A100.

#### FA-3: Asynchronous Execution on H100

FA-3 exploits Hopper architecture features:

1. **WGMMA (Warp Group Matrix Multiply-Accumulate)**: New H100 instruction that lets tensor cores run GEMM asynchronously — the GPU can overlap GEMM with other operations.
2. **FP8 tensor cores**: Half the data movement for the same compute. FA-3 uses FP8 for the $QK^T$ matmul and maintains FP32 accumulators.
3. **Producer-consumer async**: Overlap the $QK^T$ matmul (producer) with softmax scaling (consumer) using Hopper's tensor memory accelerator (TMA).

**Result**: Near-peak H100 throughput — ~1.5× over FA-2 on H100. FA-3 hits 335 TFLOPS on H100 for attention (out of ~400 TFLOPS theoretical peak for dense matmuls).

| Feature | FA-1 | FA-2 | FA-3 |
|---------|------|------|------|
| Tiling | Block-level | Block-level + seq-parallel | Block + async |
| Softmax Algorithm | Online softmax | Online + reduced rescaling | Async softmax pipelining |
| Precision | FP16/BF16 | FP16/BF16 | FP8/FP16/BF16 |
| Async Execution | — | — | WGMMA + TMA |
| Speedup vs Baseline | 2-4× | 4-8× | 6-12× |
| Hardware | A100 | A100 | H100 |

### SageAttention: INT8 Quantized Attention

SageAttention pushes quantization into the attention kernel itself. Instead of quantizing weights (standard quantization), it quantizes the *attention computation* — the $QK^T$ product and the softmax output.

**How it works**:

1. **INT8 $QK^T$**: Quantize $Q$ and $K$ to INT8 before the matmul. Use INT8 tensor cores for the $QK^T$ product. The result is accumulated in INT32.
2. **INT8 Softmax Output**: Quantize the softmax output $P$ to INT8 before the $PV$ matmul.
3. **Per-token scaling**: Each token has its own quantization scale, computed from the running max (reuses the online softmax max).

**Key insight**: The attention matrix $P = \text{softmax}(QK^T / \sqrt{d})$ is naturally bounded (values in $[0, 1]$) and often sparse (many near-zero values). INT8 quantization has minimal accuracy impact because:

- Values near zero lose precision but contribute little to the output.
- The softmax normalization ensures the dynamic range is well-controlled.
- Per-token scaling adapts to each token's distribution.

**Performance**: ~2× over FA-2 on A100 for attention-heavy workloads. INT8 matmuls are ~2× faster than FP16 on tensor cores, and the reduced memory bandwidth compounds this.

**Limitation**: Applies to inference only. Training requires FP32 accumulators for gradient precision.

### Sparse Attention Patterns

Full attention is $O(N^2)$. Sparse patterns reduce this by only computing a subset of pairs.

#### Local / Sliding Window

Each token attends to a fixed window of $w$ neighbors:

$$\text{Attn}(q_i) = \text{softmax}\left(\frac{q_i K_{[i-w:i+w]}^T}{\sqrt{d_k}}\right) V_{[i-w:i+w]}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is to cap how far each word looks back, trading a little context for a huge speedup. Imagine reading a very long sentence but only ever glancing at the five words to your left and five to your right, skipping everything else. That is sliding window attention: each query attends only to keys inside a nearby window, not the whole sequence. The cost drops from quadratic to linear in sequence length. With 32 layers and a window of 4096 tokens, information still reaches 131K tokens because it hops one window per layer — like a message passed down a long chain of people.

- **Complexity**: $O(N \cdot w)$ — linear in $N$ for fixed $w$.
- **Effective context**: Information propagates across layers. With 32 layers and $w = 4096$, effective context is $32 \times 4096 = 131K$ tokens.
- **Used by**: Mistral 7B, Gemma 2.
- **Trade-off**: Direct attention is local. Long-range dependencies must propagate through layers, diluting information.

#### Dilated / Strided Attention

Attend to every $k$-th token within a window:

$$\text{Attn}(q_i) = \text{softmax}\left(\frac{q_i K_{[i-w:i+w:\,k]}^T}{\sqrt{d_k}}\right) V_{[i-w:i+w:\,k]}$$


- Captures long-range structure without $O(N^2)$ cost.
- Often combined with local attention for fine-grained + long-range coverage.

#### Mixture Patterns (Longformer, BigBird)

**Longformer**: Combines local sliding window + global anchor tokens.

- Each token attends to $w$ local neighbors (typically $w = 512$).
- Designated global tokens (e.g., `[CLS]`) attend to the entire sequence.
- Global tokens are task-specific — classification uses `[CLS]`, QA uses question tokens.

**BigBird**: Local + global + random.

- Adds random attention edges (each token attends to $r$ random tokens).
- Proven: attention with local, global, and random connections is a universal approximator (Turing-complete).
- Total complexity: $O(N \cdot (w + g + r))$ where $g$ is number of global tokens.

| Model | Pattern | Complexity | Global Reach |
|-------|---------|------------|--------------|
| Full Attention | Dense | $O(N^2)$ | All-to-all |
| Sliding Window | Local | $O(N \cdot w)$ | $l \times w$ (layered) |
| Longformer | Local + Global | $O(N \cdot (w + g))$ | Yes (via global tokens) |
| BigBird | Local + Global + Random | $O(N \cdot (w + g + r))$ | Yes (proven complete) |

#### Radial Attention ($O(N \log N)$)

A newer approach: organize tokens in a tree or graph structure. Each token attends to its nearest neighbors in the learned embedding space, not position space.

- **Idea**: Build a kNN graph of tokens. Each token attends to its $k$ nearest neighbors (by query-key similarity).
- **Complexity**: $O(N \log N)$ for graph construction + $O(N k)$ for attention.
- **Challenge**: Graph construction itself needs to be efficient. Current approaches use locality-sensitive hashing (LSH) or learned index structures.
- **Status**: Research-stage. Promising for tasks where relevant information isn't local in position space (e.g., code, long-form reasoning).

### Ring Attention

Distributes attention across $P$ GPUs for sequences longer than any single GPU can handle.

**Algorithm**:

1. **Partition**: Split the sequence across $P$ GPUs. GPU $i$ holds $Q_i, K_i, V_i$ (size $N/P$ each).
2. **Compute**: Each GPU computes attention for its $Q_i$ block against its local $K_i, V_i$.
3. **Rotate**: GPU $i$ sends $K_i, V_i$ to GPU $i+1$ (ring topology).
4. **Repeat**: Each GPU computes attention for $Q_i$ against the received $K_{i+1}, V_{i+1}$.
5. **Accumulate**: Maintain running softmax statistics (online softmax) across rotations.

**Overlap**: The send operation is overlapped with computation. While GPU $i$ computes attention against the current $(K_j, V_j)$, it simultaneously sends the previous $(K_{j-1}, V_{j-1})$ to the next GPU.

```mermaid
graph LR
    subgraph GPU0
        Q0[Q₀]
        K0[K₀]
        V0[V₀]
    end
    subgraph GPU1
        Q1[Q₁]
        K1[K₁]
        V1[V₁]
    end
    subgraph GPU2
        Q2[Q₂]
        K2[K₂]
        V2[V₂]
    end

    GPU0 -- "K₀,V₀ →" --> GPU1
    GPU1 -- "K₁,V₁ →" --> GPU2
    GPU2 -- "K₂,V₂ →" --> GPU0

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Memory per GPU**: $O(N/P)$ — linear scaling. For $N = 1M$ and $P = 8$, each GPU holds $125K$ tokens worth of KV-cache.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is to split one giant sequence across GPUs so no single chip holds it all, passing KV notes around a circle. Picture a relay race where eight runners each carry part of a huge story. Each runner writes its own chapter, then hands its reference notes (keys and values) to the next runner. Each time a runner gets new notes, they fold them into their running summary using attention. Once the notes circle back, every runner has seen every chapter — yet no one ever held the whole story. With 8 GPUs, each stores just one-eighth of the tokens, which is how you serve a million-token context.

**Used by**: Gemini 1.5 Pro (1M context), internal Google infrastructure.

### Connection to Linear Attention and SSMs

Attention engineering and architecture design are converging. The techniques above optimize *within* the attention paradigm. Linear attention and state space models (SSMs) replace it entirely.

**Why this matters here**:

- **Linear attention** (Performer, Linformer) uses kernel tricks to rewrite attention as $O(N)$: $\text{Attn} = \phi(Q)(\phi(K)^T V)$ where $\phi$ is a feature map. No $N \times N$ matrix ever exists.
- **SSMs** (Mamba, Mamba-2) replace attention with a recurrent state update: $h_t = A h_{t-1} + B x_t$. $O(N)$ compute, $O(1)$ memory per layer.
- **Hybrid models** (Jamba, Samba, Griffin) interleave attention layers with SSM layers — attention for content lookup, SSM for long-range compression.

**The engineering insight**: Even as architectures evolve, the attention *engine* still matters. FlashAttention's IO-awareness carries over to SSM kernels. The tiling, memory management, and async execution techniques are architecture-agnostic. Mamba-2's SSD (state space duality) kernel is essentially a FlashAttention-style tiled computation for SSMs.

## FlashAttention Tiling Strategy

```mermaid
graph TD
    subgraph "HBM (Slow, ~2TB/s)"
        Q[Q Matrix<br/>N × d]
        K[K Matrix<br/>N × d]
        V[V Matrix<br/>N × d]
        O[O Output<br/>N × d]
    end

    subgraph "SRAM (Fast, ~20MB)"
        Qi[Q Block<br/>Br × d]
        Kj[K Block<br/>Bc × d]
        Vj[V Block<br/>Bc × d]
        Stats[Running<br/>m, l, P]
    end

    Q -->|"Load block by block"| Qi
    K -->|"Load block by block"| Kj
    V -->|"Load block by block"| Vj

    Qi -->|"Matmul"| S[Scores<br/>Br × Bc]
    Kj --> S
    S -->|"Online Softmax"| P[PV Partial<br/>Br × Bc]
    Vj -->|"Matmul"| P
    P -->|"Accumulate<br/>with rescaling"| Stats
    Stats -->|"Write after<br/>all tiles"| O

    style Q fill:#f66,color:#fff
    style K fill:#f66,color:#fff
    style V fill:#f66,color:#fff
    style O fill:#f66,color:#fff
    style Qi fill:#6f6,color:#000
    style Kj fill:#6f6,color:#000
    style Vj fill:#6f6,color:#000
    style Stats fill:#6f6,color:#000

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

**Online softmax (per-tile update)**: Each tile updates the running max $m$, the running denominator sum $l$, and the partial output $o$ so that the final result equals exact softmax over all tiles:

$$m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}})$$

This line isolates the intermediate quantity that the next equation solves or substitutes.



$$l_{\text{new}} = l_{\text{old}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + l_{\text{tile}} \cdot e^{m_{\text{tile}} - m_{\text{new}}}$$

This line isolates the intermediate quantity that the next equation solves or substitutes.



$$o_{\text{new}} = o_{\text{old}} \cdot \frac{l_{\text{old}}}{l_{\text{new}}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + o_{\text{tile}} \cdot \frac{l_{\text{tile}}}{l_{\text{new}}} \cdot e^{m_{\text{tile}} - m_{\text{new}}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Online softmax processes the sequence in tiles so the full N×N score matrix never has to
    leave fast SRAM. After seeing each tile, update three running statistics: m_new = the new
    running maximum (if the tile has a larger max, shift the old running sum). l_new = the
    rescaled running denominator — the old sum is multiplied by e^(m_old−m_new) to adjust for
    the new max, then the tile's sum is added similarly. o_new = the rescaled partial output —
    blend the old accumulated output (reweighted for the new max) with the current tile's
    contribution. When all tiles are done, o_new is exactly equal to the correct full-sequence
    softmax output, computed entirely without materializing the N×N matrix in HBM.

**HBM access reduction**: FlashAttention's tiling reduces HBM reads/writes from $O(N^2)$ (standard) to a fraction proportional to $N^2 d / M$ — the SRAM size $M$ acts as a divisor, so larger on-chip cache means fewer round-trips to slow memory:

$$\text{HBM accesses} = O\left(N + \frac{N^2 d}{M}\right)$$


where $M$ is the SRAM size.

**Block sizes**: The tile dimensions $B_r$ (rows of Q) and $B_c$ (columns of K/V) must be small enough that the Q block, K block, and score matrix all fit in SRAM at the same time:

$$B_r \times B_c \leq \frac{M}{2d + 1}$$

???+ eli5 "🧸 Explain Like I'm 5"
    HBM accesses = O(N + N²d/M): standard attention reads/writes the N×N score matrix twice
    (O(N²)) for each of d attention dimensions, but FlashAttention tiles it so each tile fits
    in SRAM of size M — you only visit each pair once. The N²d/M term shows that bigger SRAM
    M means fewer HBM round-trips. The block size constraint Br×Bc ≤ M/(2d+1) is the tile-fits-
    in-SRAM requirement: the Q block (Br×d) + K block (Bc×d) + scores (Br×Bc) must all fit at
    once, so Br×Bc ≤ (M - Br·d - Bc·d) — roughly M/(2d+1) for equal Br,Bc. Violate it and
    tiles don't fit in SRAM, forcing expensive HBM reads.

Block dimensions must satisfy $(B_r \cdot d) + (B_c \cdot d) + (B_r \cdot B_c) \leq M$ (Qi, Kj, and scores must all fit in SRAM simultaneously).

**Ring Attention communication volume**: At each rotation step, each GPU sends its local KV slice (both K and V) to the next GPU — $2 \times (N/P) \times d$ values per step:

$$\text{Comm per step} = 2 \cdot \frac{N}{P} \cdot d \cdot \text{bytes}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Ring Attention splits a very long sequence across P GPUs: each GPU holds N/P tokens'
    worth of Q, K, and V. In each rotation step, every GPU sends its local KV slice to the
    next GPU in the ring while computing attention between its Q block and the K/V block it
    currently holds. The communication per step = 2 × (N/P) × d × bytes: the "2" is K and V,
    N/P is the local slice size, d is the head dimension, and bytes is the element size.
    With P GPUs you do P rotation steps total, so the total communication is 2×N×d×bytes —
    the same as if you passed the full KV once. This lets attention over million-token sequences
    run across a GPU cluster without any single GPU needing to hold the full N×N matrix.

Each GPU sends/receives its local KV block per rotation step.

**Sparse attention complexity**:

| Pattern | Complexity | Memory |
|---------|------------|--------|
| Full | $O(N^2 d)$ | $O(N^2)$ |
| Sliding Window ($w$) | $O(N w d)$ | $O(N w)$ |
| Longformer | $O(N (w + g) d)$ | $O(N (w + g))$ |
| BigBird | $O(N (w + g + r) d)$ | $O(N (w + g + r))$ |
| Ring ($P$ GPUs) | $O(N^2 d / P)$ | $O(N / P)$ per GPU |

## Code Implementation

### Simplified Tiled Attention (Conceptual PyTorch)

This is not CUDA — it's a pedagogical PyTorch implementation that demonstrates the tiling + online softmax logic. Real FlashAttention uses custom CUDA kernels.

```python
import torch
import math

def tiled_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                    block_size: int = 128, device: str = "cpu"):
    """
    Simplified 1-head tiled attention with online softmax.
    Demonstrates the FlashAttention algorithm conceptually.
    
    Args:
        Q, K, V: (N, d) tensors
        block_size: tile dimension (Br = Bc = block_size)
    Returns:
        O: (N, d) output tensor
    """
    N, d = Q.shape
    O = torch.zeros(N, d, device=device)
    
    # Running max and sum for online softmax
    m = torch.full((N,), -float('inf'), device=device)  # running max per row
    l = torch.zeros(N, device=device)  # running sum
    
    scale = 1.0 / math.sqrt(d)
    
    # Iterate over K,V blocks (outer loop)
    for start_k in range(0, N, block_size):
        end_k = min(start_k + block_size, N)
        K_block = K[start_k:end_k]  # (Bc, d)
        V_block = V[start_k:end_k]  # (Bc, d)
        
        # Iterate over Q blocks (inner loop)
        for start_q in range(0, N, block_size):
            end_q = min(start_q + block_size, N)
            Q_block = Q[start_q:end_q]  # (Br, d)
            Br = end_q - start_q
            Bc = end_k - start_k
            
            # Compute scores for this tile
            S = (Q_block @ K_block.T) * scale  # (Br, Bc)
            
            # Tile-wise softmax
            m_tile = S.max(dim=-1, keepdim=True).values  # (Br, 1)
            P_tile = torch.exp(S - m_tile)  # (Br, Bc)
            l_tile = P_tile.sum(dim=-1, keepdim=True)  # (Br, 1)
            P_tile = P_tile / l_tile  # proper softmax for this tile
            
            # Online softmax: update running max and sum
            m_new = torch.maximum(
                m[start_q:end_q], 
                m_tile.squeeze(-1)
            )
            
            # Rescale old output
            rescale_old = torch.exp(m[start_q:end_q] - m_new)
            rescale_tile = torch.exp(m_tile.squeeze(-1) - m_new)
            
            # Update running sum
            l_new = l[start_q:end_q] * rescale_old + l_tile.squeeze(-1)
            
            # Update output: rescale old output and add tile contribution
            O[start_q:end_q] *= (rescale_old / l_new * l[start_q:end_q]).unsqueeze(-1)
            O[start_q:end_q] += (P_tile @ V_block) * (rescale_tile / l_new).unsqueeze(-1)
            
            # Save updated statistics
            m[start_q:end_q] = m_new
            l[start_q:end_q] = l_new
    
    return O

# Verification: matches standard attention
torch.manual_seed(42)
N, d = 512, 64
Q = torch.randn(N, d)
K = torch.randn(N, d)
V = torch.randn(N, d)

# Standard attention
scale = 1.0 / math.sqrt(d)
S = (Q @ K.T) * scale
P = torch.softmax(S, dim=-1)
O_standard = P @ V

# Tiled attention
O_tiled = tiled_attention(Q, K, V, block_size=64)

# Should match closely
print(f"Max diff: {(O_standard - O_tiled).abs().max().item():.2e}")
print(f"Mean diff: {(O_standard - O_tiled).abs().mean().item():.2e}")
```

### Sparse Sliding Window Attention

```python
import torch
import torch.nn.functional as F

def sliding_window_attention(Q, K, V, window_size=512, causal=True):
    """
    Sliding window attention.
    
    Args:
        Q, K, V: (B, H, N, d_head) tensors
        window_size: tokens on each side (total window = 2*window_size)
    Returns:
        Output: (B, H, N, d_head)
    """
    B, H, N, D = Q.shape
    O = torch.zeros_like(Q)
    
    for i in range(N):
        if causal:
            start = max(0, i - window_size)
            end = i + 1
        else:
            start = max(0, i - window_size)
            end = min(N, i + window_size + 1)
        
        q = Q[:, :, i:i+1, :]  # (B, H, 1, D)
        k = K[:, :, start:end, :]  # (B, H, W, D)
        v = V[:, :, start:end, :]  # (B, H, W, D)
        
        scores = q @ k.transpose(-2, -1) / (D ** 0.5)
        attn = F.softmax(scores, dim=-1)
        O[:, :, i:i+1, :] = attn @ v
    
    return O

# Usage
B, H, N, D = 2, 8, 4096, 128
Q = torch.randn(B, H, N, D)
K = torch.randn(B, H, N, D)
V = torch.randn(B, H, N, D)

out = sliding_window_attention(Q, K, V, window_size=256)
```

### Ring Attention (Conceptual — Single Process)

```python
import torch
import torch.nn.functional as F
import math

def ring_attention_simulated(Q, K, V, n_gpus=4):
    """
    Simulate Ring Attention across P GPUs.
    In practice, each GPU runs this independently with NCCL collectives.
    
    Here we simulate by splitting Q, K, V and computing in sequence.
    """
    N, d = Q.shape
    chunk_size = N // n_gpus
    
    # Split across "GPUs"
    Q_chunks = [Q[i*chunk_size:(i+1)*chunk_size] for i in range(n_gpus)]
    K_chunks = [K[i*chunk_size:(i+1)*chunk_size] for i in range(n_gpus)]
    V_chunks = [V[i*chunk_size:(i+1)*chunk_size] for i in range(n_gpus)]
    
    O_chunks = []
    scale = 1.0 / math.sqrt(d)
    
    for gpu_id in range(n_gpus):
        Q_local = Q_chunks[gpu_id]
        m = torch.full((chunk_size,), -float('inf'))
        l = torch.zeros(chunk_size)
        O_local = torch.zeros(chunk_size, d)
        
        # Rotate through all K,V chunks
        for step in range(n_gpus):
            kv_id = (gpu_id + step) % n_gpus
            K_gpu = K_chunks[kv_id]
            V_gpu = V_chunks[kv_id]
            
            # Compute attention against this KV chunk
            S = (Q_local @ K_gpu.T) * scale
            m_tile = S.max(dim=-1).values
            P_tile = torch.exp(S - m_tile.unsqueeze(-1))
            l_tile = P_tile.sum(dim=-1)
            P_tile /= l_tile.unsqueeze(-1)
            
            # Online softmax update
            m_new = torch.maximum(m, m_tile)
            rescale_old = torch.exp(m - m_new)
            rescale_new = torch.exp(m_tile - m_new)
            l_new = l * rescale_old + l_tile * rescale_new
            
            O_local *= (rescale_old / l_new * l).unsqueeze(-1)
            O_local += (P_tile @ V_gpu) * (rescale_new / l_new).unsqueeze(-1)
            
            m, l = m_new, l_new
        
        O_chunks.append(O_local)
    
    return torch.cat(O_chunks, dim=0)

# Verify
N, d = 1024, 64
Q = torch.randn(N, d)
K = torch.randn(N, d)
V = torch.randn(N, d)

O_ring = ring_attention_simulated(Q, K, V, n_gpus=4)

# Compare with standard attention
S = (Q @ K.T) / math.sqrt(d)
P = torch.softmax(S, dim=-1)
O_standard = P @ V

print(f"Ring vs Standard max diff: {(O_ring - O_standard).abs().max().item():.2e}")
```

## Interview Angle

- **"Explain FlashAttention's tiling strategy and why it's faster."** — FlashAttention splits Q, K, V into blocks that fit in SRAM. For each Q block, it streams through all K, V blocks, computing attention tiles and accumulating with online softmax. The key is avoiding HBM writes of the $O(N^2)$ attention matrix. Same math, but HBM accesses drop from $O(N^2 + Nd)$ to $O(N^2 d^2 / M)$. The speedup is 2-4× for typical sizes, purely from memory efficiency.

- **"What's new in FlashAttention-3?"** — Three advances: (1) FP8 tensor cores for the matmul, (2) asynchronous WGMMA instructions that let GEMM overlap with softmax, and (3) Hopper's TMA for producer-consumer pipelining. Together they push attention throughput to near H100 peak (~335 TFLOPS).

- **"Compare sliding window, dilated, and mixture attention patterns."** — Sliding window is local only ($O(N w)$), good for local coherence. Dilated adds strided access for long-range structure. Mixture (Longformer/BigBird) combines local with global anchor tokens — local for fine detail, global for long-range context. BigBird adds random edges for theoretical completeness. The denser the pattern, the more expressive but the more expensive.

- **"How does Ring Attention scale across GPUs?"** — Partition sequence across P GPUs. Each GPU computes attention for its Q block against all KV blocks by rotating KV blocks through a ring topology. Communication (send KV to next GPU) overlaps with computation (attend against current KV). Memory per GPU is $O(N/P)$. Total compute is $O(N^2 d / P)$ — perfect linear scaling modulo communication overhead.

- **"What's the relationship between FlashAttention and linear attention / SSMs?"** — FlashAttention optimizes the dense attention *algorithm* without changing the *operation*. Linear attention (Performer) changes the operation to avoid the $N \times N$ matrix entirely. SSMs (Mamba) replace attention with recurrence. The convergence: FlashAttention's tiling techniques carry over to SSM kernels (Mamba-2's SSD kernel is essentially FlashAttention for state space models). The engineering insight — IO-aware tiling — is architecture-agnostic.

## Common Follow-Up Questions

- **Q: Does FlashAttention change the model output?**
  A: No — it's mathematically identical to standard attention (up to floating-point associativity differences). The online softman trick guarantees exactness.

- **Q: Why not always use FlashAttention?**
  A: You should, for dense attention. PyTorch 2.0+ dispatches to FlashAttention automatically via `scaled_dot_product_attention`. The limitation is that FlashAttention requires specific head dimensions (multiples of 32 or 64) and doesn't support all attention patterns (e.g., sparse masks).

- **Q: When would you use sparse attention instead of FlashAttention?**
  A: When the sequence is long enough that even IO-aware dense attention is too expensive. For $N > 32K$, sparse patterns with $O(N w)$ may be faster than dense $O(N^2)$ even with optimal tiling. The cross-over point depends on hardware and window size.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Thinking FlashAttention reduces FLOPs. It doesn't — it reduces HBM accesses. The total computation is identical.
    - **Mistake:** Confusing causal masking with sparsity. FlashAttention handles causal masking efficiently by skipping unnecessary tiles. This isn't sparsity — it's exploiting the triangular structure.
    - **Mistake:** Assuming all sparse patterns are equally expressive. BigBird (local + global + random) is theoretically complete. Sliding window alone cannot capture arbitrary long-range dependencies.
    - **Mistake:** Neglecting the online softmax rescaling in Ring Attention. Each GPU accumulates partial attention results that must be correctly rescaled when merging — exactly like FA-1's tile accumulation.
    - **Mistake:** Using SageAttention during training. INT8 quantization of the attention computation loses precision needed for gradient backpropagation. It's an inference-only optimization.

## Connections

- **→ [Attention Variants](../llm-internals/attention-variants.md)**: GQA, MQA, and the standard attention framework that FlashAttention optimizes. The techniques here build on those concepts.
- **→ [KV Cache Optimization](kv-cache-optimization.md)**: FlashAttention reduces the memory *bandwidth* bottleneck for attention computation. KV cache optimization addresses the *storage* bottleneck for the cached keys and values.
- **→ [Long Context Engineering](long-context-engineering.md)**: Sparse patterns and Ring Attention are the core techniques enabling million-token context windows. Page builds on the kernels described here.
- **→ [GPU Memory Management](gpu-memory-management.md)**: FlashAttention's tiling strategy is a form of memory management — the SRAM/HBM hierarchy determines the tiling parameters.
- **→ [Mixture of Experts](../llm-internals/mixture-of-experts.md)**: MoE addresses the FFN compute bottleneck while attention engineering addresses the attention memory bottleneck. Combined, they enable very large, very efficient models.
- **→ [Hardware-Aware Optimization](hardware-aware-optimization.md)**: Operator fusion and kernel optimization are the system-level counterpart to the attention kernel techniques described here.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary reason FlashAttention is faster than standard attention?", "options": ["It reduces the total number of FLOPs required for attention", "It uses FP8 precision to double throughput", "It reduces HBM accesses by tiling computation to run in SRAM", "It skips attention computation for positions with low scores"], "correct": 2, "explanation": "FlashAttention performs the same number of FLOPs as standard attention. Its speedup comes from IO-awareness: by tiling Q, K, V into blocks that fit in on-chip SRAM and using online softmax to accumulate results, it avoids writing the full N×N attention matrix to HBM. This reduces HBM accesses from O(N² + Nd) to O(N²d²/M)."}, {"question": "Which of the following is a key improvement in FlashAttention-3 over FlashAttention-2?", "options": ["Parallelization over the sequence length dimension", "Support for INT8 quantization of the attention computation", "Asynchronous execution using WGMMA instructions on H100 GPUs", "Reduction of non-matmul FLOPs by 50%"], "correct": 2, "explanation": "FA-3 exploits Hopper-specific features: WGMMA (Warp Group Matrix Multiply-Accumulate) for asynchronous GEMM, FP8 tensor cores, and TMA for producer-consumer pipelining. These enable overlapping the QKᵀ matmul with softmax computation. FA-2&#39;s improvements were parallelizing over sequence length and reducing non-matmul FLOPs."}, {"question": "In BigBird attention, what three types of attention patterns are combined?", "options": ["Local, global, and causal", "Local, global, and random", "Sliding window, dilated, and full", "Causal, bidirectional, and cross-attention"], "correct": 1, "explanation": "BigBird combines local (sliding window) attention for fine-grained context, global attention for anchor tokens that see everything, and random attention edges (each token attends to r random tokens). The random edges are proven necessary for the attention pattern to be a universal approximator (Turing-complete)."}, {"question": "How does Ring Attention achieve linear memory scaling across GPUs?", "options": ["Each GPU compresses its KV cache using quantization before communicating", "The sequence is partitioned across GPUs, and each GPU only stores O(N/P) of the KV cache, rotating blocks through a ring topology", "Ring Attention uses sparse attention patterns so each GPU only computes a subset of pairs", "Each GPU independently computes attention for the full sequence and averages results"], "correct": 1, "explanation": "Ring Attention partitions the sequence across P GPUs (each holds N/P tokens). GPUs rotate K and V blocks in a ring while computing attention for their local Q block against each received KV block. Memory per GPU is O(N/P), and communication is overlapped with computation for zero idle time."}, {"question": "Why is SageAttention unsuitable for training?", "options": ["INT8 quantization doesn&#39;t provide enough throughput for training", "SageAttention only works on CPU, not GPU", "INT8 quantization of the attention computation loses precision needed for gradient backpropagation", "SageAttention requires the full N×N attention matrix which doesn&#39;t fit in memory during training"], "correct": 2, "explanation": "SageAttention quantizes QKᵀ and the softmax output to INT8. While this is fast for inference (INT8 tensor cores are ~2× faster than FP16), the quantization error disrupts gradient flow during backpropagation. Training requires higher precision (FP16/BF32/FP32) for accurate gradients."}]'></div>

## Sources

- Dao, T., Fu, D., Ermon, S., Rudra, A., & Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
- Dao, T. (2023). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
- Shah, J., Bikshandi, G., Zhang, Y., et al. (2024). *FlashAttention-3: Fast and Accurate Attention with Asynchronous Execution on H100 GPUs*. [arXiv:2407.08608](https://arxiv.org/abs/2407.08608)
- Beltagy, I., Peters, M. E., & Cohan, A. (2020). *Longformer: The Long-Document Transformer*. [arXiv:2004.05150](https://arxiv.org/abs/2004.05150)
- Zaheer, M., Guruganesh, G., Dubey, K. A., et al. (2020). *Big Bird: Transformers for Longer Sequences*. NeurIPS. [arXiv:2007.14062](https://arxiv.org/abs/2007.14062)
- Liu, H., Zaharia, M., & Stoica, I. (2023). *Ring Attention with Blockwise Transformers for Near-Infinite Context*. [arXiv:2310.01889](https://arxiv.org/abs/2310.01889)
- Zhang, Y., et al. (2024). *SageAttention: Accurate 8-Bit Attention for Fast Transformer Inference*. [arXiv:2410.02367](https://arxiv.org/abs/2410.02367)
- Gu, A., & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752)

<div class="flashcard-deck" data-deck-id="attention-engineering" data-cards='[
  {"front": "What is FlashAttention&#39;s key insight?", "back": "Making attention IO-aware by tiling the O(N^2) computation into on-chip SRAM instead of materializing the full attention matrix in HBM."},
  {"front": "How does FlashAttention-3 improve on FA-2?", "back": "FA-3 adds async execution on H100 and leverages FP8 tensor cores for further speedups, building on FA-2&#39;s better work partitioning (2x over FA-1)."},
  {"front": "What is SageAttention?", "back": "A technique that extends attention optimization to INT8 quantization of the attention computation itself, reducing memory and compute further."},
  {"front": "How do sparse attention patterns reduce complexity?", "back": "Sliding window, dilated, and mixture-of-attention patterns trade global context for O(N) or O(N log N) complexity by computing attention only on selected token pairs."},
  {"front": "How does Ring Attention enable million-token sequences?", "back": "It distributes attention computation across multiple GPUs by partitioning the sequence and passing KV blocks in a ring, with communication-computation overlap."},
  {"front": "Are these attention optimization techniques mutually exclusive?", "back": "No. They combine: FlashAttention for the dense kernel, sparse patterns for the algorithm, and Ring Attention for multi-GPU scope."}
]'></div>

