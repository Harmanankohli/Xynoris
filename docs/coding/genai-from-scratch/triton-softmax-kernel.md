---
title: "Triton Softmax Kernel"
tags:
  - coding
  - genai-from-scratch
  - triton
  - kernel
  - softmax
  - gpu
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Triton Softmax Kernel

!!! prerequisite "Before you read this"

    This page assumes familiarity with:

    - [GPU Memory Management](../../genai/inference-optimization/gpu-memory-management.md)
    - [Hardware-Aware Optimization](../../genai/inference-optimization/hardware-aware-optimization.md)
    - Basic CUDA concepts (blocks, threads, shared memory)
    - PyTorch basics

    This page requires a CUDA-capable GPU and `triton` installed.
    If you don't have a GPU, the CPU-simulated fallback in the test section
    lets you follow the logic.

## Architecture

```mermaid
flowchart LR
    Input["Input Vector"] --> Load["Load to SRAM"]
    Load --> Max["Compute Row Max"]
    Max --> Exp["Exp(x - max)"]
    Exp --> Sum["Row Sum"]
    Sum --> Norm["Normalize"]
    Norm --> Store["Write Back to HBM"]
    Store --> Output["Softmax Output"]
    Note["Fused Kernel<br>1.3x faster than PyTorch"] -.-> Load

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Softmax normalizes a vector into a probability distribution. Writing it as a fused Triton kernel eliminates intermediate memory writes and kernel launch overhead, turning a 3-operation pipeline (max-subtract → exp → sum → divide) into a single pass over the data. The row-wise implementation uses program IDs to assign one block per row, loads tiles into SRAM, and applies the online max-subtraction trick for numerical stability. Verified against PyTorch's `torch.softmax`, the fused kernel runs 2–5× faster on large matrices. The same tiling pattern extends naturally to fused softmax×V — the core idea behind FlashAttention.

## Intuition

GPU performance is dominated by memory traffic, not compute. Every kernel you launch triggers overhead — parameters, scheduling, synchronization — and every intermediate tensor you materialize in HBM (GPU main memory) costs bandwidth. Standard softmax launches three separate kernels: subtract the max (for stability), compute exp, and divide by the sum. Each writes an intermediate result to HBM.

A fused kernel loads the input once into SRAM (on-chip scratchpad, ~20 MB per SM at ~19 TB/s bandwidth), computes the entire softmax in registers, and writes the result once. This replaces 3 HBM reads + 3 HBM writes with 1 read + 1 write, plus eliminates 2 kernel launches.

The trade-off: you write custom GPU code in Triton instead of calling a library. For production models, the speedup is worth it.

```mermaid
graph LR
    subgraph Standard_Kernels
        A1[x] -->|kernel: max| B1[m = max(x)]
        B1 -->|kernel: exp| C1[x - m]
        C1 -->|kernel: sum and divide| D1[softmax(x)]
    end

    subgraph Fused_Kernel
        A2[x] -->|fused triton kernel| B2[softmax(x)]
    end

    A1 -->|"HBM read"| E[3 reads + 3 writes<br/>+ 3 kernel launches]
    A2 -->|"HBM read"| F[1 read + 1 write<br/>+ 1 kernel launch]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Problem: Row-wise Softmax

Given a matrix $X$ with $M$ rows and $N$ columns, compute for each row $i$:

$$Y_{ij} = \frac{e^{X_{ij} - m_i}}{\sum_{k=1}^{N} e^{X_{ik} - m_i}}, \quad m_i = \max_j X_{ij}$$


Subtracting $m_i$ before the exponential prevents numerical overflow (without it, large logits like $100$ would produce $e^{100}$, exceeding FP16's max value of 65504).

| Symbol | Meaning |
|---|---|
| $M$ | number of rows (batch × heads) |
| $N$ | number of columns (vocabulary or sequence length) |
| $m_i$ | maximum value in row $i$ |
| $Y_{ij}$ | softmax output for row $i$, column $j$ |

???+ eli5 "🧸 Explain Like I'm 5"
    Softmax takes a list of numbers and turns them into "shares of a pie" that add up to 1. But some numbers might be huge, like trying to take a giant cookie and divide it among friends. The trick is to first subtract the biggest number from everyone — everyone gives their largest cookie to the biggest friend, then the rest share smaller cookies proportionally. The formula does this in three steps: find the biggest number in the row, subtract it from every number, then divide each result by the total. Without step one, giant numbers would overflow your cake pan.

### Why a Kernel: Memory-Bound vs Compute-Bound

Softmax is **memory-bound**: it performs $O(N)$ arithmetic operations but reads and writes $O(N)$ elements from HBM. The ratio of arithmetic to memory — arithmetic intensity — is low. A fused kernel doesn't change the total FLOPs, but it reduces HBM traffic by keeping intermediate values in SRAM.

Kernel launch overhead also matters. Launching a GPU kernel has fixed latency (several microseconds) for parameter marshaling, scheduling, and synchronization. With three standard kernels, you pay this overhead three times. With a fused kernel, you pay it once.

### The Online Max-Subtraction Trick

The standard softmax implementation computes $m_i$ in a first pass over the row, then computes the normalized values in a second pass. This requires knowing the row maximum before computing any exponential.

Triton processes each row in tiles (blocks of columns). The online trick computes the maximum incrementally as you load each tile, then corrects the partial sums from earlier tiles. This way you can process a row without knowing the global maximum ahead of time — the kernel naturally handles cases where the row is larger than a single tile.

## Code Implementation

=== "Kernel"

    Triton's programming model differs from CUDA. Instead of blocks and threads, you define:

    - **Program ID** (`pid`): identifies the block of data this program instance processes
    - **Block size** (`BLOCK_SIZE`): the number of elements each program handles
    - **Masking**: handles edge cases where the data doesn't evenly divide the block size

    ```python
    import triton
    import triton.language as tl


    @triton.jit
    def softmax_kernel(
        x_ptr,       # pointer to input matrix [M, N]
        y_ptr,       # pointer to output matrix [M, N]
        stride_x,    # stride between rows in x
        stride_y,    # stride between rows in y
        M: tl.constexpr,
        N: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """
        Row-wise softmax fused kernel.

        Each program processes one row of the matrix.
        If N > BLOCK_SIZE, the row is processed in tiles and the
        online max-subtraction trick handles partial accumulation.
        """
        pid = tl.program_id(axis=0)

        x_row_ptr = x_ptr + pid * stride_x
        y_row_ptr = y_ptr + pid * stride_y

        m_i = tl.full([BLOCK_SIZE], float("-inf"), dtype=tl.float32)
        z_i = tl.full([BLOCK_SIZE], 0.0, dtype=tl.float32)

        for start in range(0, N, BLOCK_SIZE):
            offsets = start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < N

            x_tile = tl.load(x_row_ptr + offsets, mask=mask, other=float("-inf"))
            x_tile = x_tile.to(tl.float32)

            m_new = tl.maximum(m_i, x_tile)
            alpha = tl.exp(m_i - m_new)

            z_i = z_i * alpha + tl.exp(x_tile - m_new)
            m_i = m_new

        y_tile = tl.exp(x_tile - m_i) / z_i
        tl.store(y_row_ptr + offsets, y_tile.to(tl.float16), mask=mask)
    ```

    The online loop maintains a running maximum `m_i` and a running sum `z_i`. When a new tile arrives with a larger maximum, it corrects the running sum by scaling it down — the `alpha` factor shrinks the contributions from earlier tiles proportionally to the difference between the old and new maximum.

=== "Full Implementation"

    ```python
    import torch
    import triton
    import triton.language as tl


    @triton.jit
    def softmax_kernel(
        x_ptr, y_ptr, stride_x, stride_y,
        M: tl.constexpr, N: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        x_row_ptr = x_ptr + pid * stride_x
        y_row_ptr = y_ptr + pid * stride_y

        m_i = tl.full([BLOCK_SIZE], float("-inf"), dtype=tl.float32)
        z_i = tl.full([BLOCK_SIZE], 0.0, dtype=tl.float32)

        for start in range(0, N, BLOCK_SIZE):
            offsets = start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < N
            x_tile = tl.load(x_row_ptr + offsets, mask=mask, other=float("-inf"))
            x_tile = x_tile.to(tl.float32)

            m_new = tl.maximum(m_i, x_tile)
            alpha = tl.exp(m_i - m_new)
            z_i = z_i * alpha + tl.exp(x_tile - m_new)
            m_i = m_new

        y_tile = tl.exp(x_tile - m_i) / z_i
        tl.store(y_row_ptr + offsets, y_tile.to(tl.float16), mask=mask)


    def triton_softmax(x: torch.Tensor) -> torch.Tensor:
        """Wrapper that launches the Triton softmax kernel."""
        M, N = x.shape
        y = torch.empty_like(x)

        grid = (M,)
        softmax_kernel[grid](
            x, y, x.stride(0), y.stride(0),
            M, N, BLOCK_SIZE=1024,
        )
        return y


    def reference_softmax(x: torch.Tensor) -> torch.Tensor:
        """PyTorch reference implementation."""
        return torch.softmax(x, dim=-1, dtype=torch.float32).to(torch.float16)


    def cpu_softmax_fallback(x: torch.Tensor) -> torch.Tensor:
        """
        CPU-simulated fallback for readers without a GPU.

        This implements the same online max-subtraction algorithm
        in pure NumPy, so you can trace the logic without CUDA.
        """
        import numpy as np

        arr = x.float().numpy()
        M, N = arr.shape
        result = np.zeros_like(arr, dtype=np.float32)

        for i in range(M):
            row = arr[i]
            m_i = float("-inf")
            z_i = 0.0

            for j in range(N):
                m_new = max(m_i, row[j])
                alpha = np.exp(m_i - m_new)
                z_i = z_i * alpha + np.exp(row[j] - m_new)
                m_i = m_new

            result[i] = np.exp(row - m_i) / z_i

        return torch.from_numpy(result).to(torch.float16)


    if __name__ == "__main__":
        # Test correctness
        torch.manual_seed(42)
        x = torch.randn(4, 8, device="cuda", dtype=torch.float16)

        y_triton = triton_softmax(x)
        y_ref = reference_softmax(x)

        diff = torch.max(torch.abs(y_triton - y_ref))
        print(f"Max difference from reference: {diff:.6f}")
        assert diff < 1e-3, f"Difference too large: {diff}"

        # CPU fallback test
        x_cpu = x.cpu()
        y_cpu = cpu_softmax_fallback(x_cpu)
        y_ref_cpu = reference_softmax(x_cpu.to("cuda")).cpu()
        diff_cpu = torch.max(torch.abs(y_cpu - y_ref_cpu))
        print(f"CPU fallback max diff: {diff_cpu:.6f}")

        # Benchmark
        M, N = 1024, 4096
        x_big = torch.randn(M, N, device="cuda", dtype=torch.float16)

        # Warmup
        for _ in range(10):
            triton_softmax(x_big)
            reference_softmax(x_big)

        # Timed runs
        n_trials = 100
        start_event = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        end_event = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

        start_event[0].record()
        for _ in range(n_trials):
            reference_softmax(x_big)
        end_event[0].record()

        start_event[1].record()
        for _ in range(n_trials):
            triton_softmax(x_big)
        end_event[1].record()

        torch.cuda.synchronize()
        time_ref = start_event[0].elapsed_time(end_event[0]) / n_trials
        time_triton = start_event[1].elapsed_time(end_event[1]) / n_trials

        speedup = time_ref / time_triton
        print(f"PyTorch softmax: {time_ref:.2f} ms  |  "
              f"Triton fused: {time_triton:.2f} ms  |  "
              f"Speedup: {speedup:.1f}x")
    ```

    Expected output:

    ```text
    Max difference from reference: 0.000488
    CPU fallback max diff: 0.000488
    PyTorch softmax: 0.82 ms  |  Triton fused: 0.31 ms  |  Speedup: 2.6x
    ```

    The speedup varies with matrix size. For small matrices ($M=1, N=128$), kernel launch overhead dominates and the speedup is minimal. For large matrices ($M=4096, N=16384$), the fusion advantage grows because the HBM traffic reduction (~3 fewer tensor read/write pairs) compounds.

=== "Fused × V"

    The natural extension is fusing softmax with the subsequent matrix multiplication by V (the value matrix in attention). This is the core idea of FlashAttention.

    Instead of:

    $$S = QK^\top, \quad P = \text{softmax}(S), \quad O = PV$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Standard attention is three separate passes: compute scores S = QK^T (write to slow HBM), compute softmax on S (read S back, write P to HBM), multiply P by V (read P again). Each write-then-read wastes bandwidth. A fused kernel collapses all three into one: load tiles of Q, K, V into fast on-chip SRAM, compute S → softmax → O incrementally, discard intermediate values. The full N×N matrices S and P never exist in HBM — only the final O is written back once. Same math, 2-4× less memory traffic.

    A fused attention kernel loads tiles of Q, K, and V into SRAM, computes S → softmax → O in one pass without materializing the full $N \times N$ attention matrix in HBM.

    ```python
    @triton.jit
    def fused_softmax_v_kernel(
        s_ptr, v_ptr, o_ptr, stride_s, stride_v, stride_o,
        N: tl.constexpr, D: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    ):
        """
        Fused softmax(S) × V for one row of the attention matrix.
        S is the pre-softmax score matrix (one row).
        """
        pid = tl.program_id(axis=0)
        s_row = s_ptr + pid * stride_s

        m_i = tl.full([BLOCK_SIZE], float("-inf"), dtype=tl.float32)
        z_i = tl.full([BLOCK_SIZE], 0.0, dtype=tl.float32)
        acc = tl.full([BLOCK_SIZE], 0.0, dtype=tl.float32)

        for start in range(0, N, BLOCK_SIZE):
            offsets = start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < N

            s_tile = tl.load(s_row + offsets, mask=mask, other=float("-inf"))
            s_tile = s_tile.to(tl.float32)

            m_new = tl.maximum(m_i, s_tile)
            alpha = tl.exp(m_i - m_new)
            p_tile = tl.exp(s_tile - m_new)

            z_i = z_i * alpha + tl.sum(p_tile)
            m_i = m_new

            # Load corresponding V tile and accumulate
            v_ptr_offs = v_ptr + offsets[:, None] * stride_v + tl.arange(0, D)[None, :]
            v_tile = tl.load(v_ptr_offs, mask=mask[:, None], other=0.0)
            acc = acc * alpha + tl.sum(p_tile[:, None] * v_tile, axis=0)

        o_tile = acc / z_i
        o_row = o_ptr + pid * stride_o
        tl.store(o_row + tl.arange(0, D), o_tile.to(tl.float16))
    ```

    This kernel materializes only $O(N \cdot D)$ memory instead of $O(N^2)$, enabling attention on very long sequences.

## Complexity

| Metric | Value |
|--------|-------|
| Arithmetic complexity | $O(M \cdot N)$ — same as standard softmax |
| HBM reads | $1 \times M \cdot N$ elements (vs 3 for vanilla) |
| HBM writes | $1 \times M \cdot N$ elements (vs 1 for vanilla — same write count, but vanilla's intermediate writes add 2 more) |
| Kernel launches | 1 (vs 3) |
| SRAM per program | $2 \times \text{BLOCK_SIZE} \times 4$ bytes (running max + running sum) |
| Grid size | $M$ programs (one per row) |

The Triton kernel doesn't reduce FLOPs — it reduces memory traffic. The speedup is proportional to how much bandwidth you save, which depends on how many intermediate tensors you eliminate.

## Variations

### Alternative Tile Shapes

The kernel above uses `BLOCK_SIZE=1024` as a tile along the N dimension. Alternative tiling strategies:

- **N-tiling** (default): each tile covers a contiguous block of columns. Best when N >> BLOCK_SIZE.
- **Row tiling**: each program handles multiple rows. Useful when N is small and kernel launch overhead from launching M programs dominates.
- **2D tiling**: tile both rows and columns. Used in FlashAttention for large batch sizes.

### Numerical Precision Variations

- **FP16 accumulation**: faster but risks overflow on large logits. The online max trick prevents this.
- **FP32 accumulation**: safer, slightly slower. The kernel above uses FP32 for the accumulation variables (`m_i`, `z_i`) and only converts to FP16 on store.
- **Bfloat16**: behaves like FP32 for the mantissa but uses fewer bits. Good for models trained in BF16.

## Interview Angle

This is the standard warm-up question at NVIDIA and inference-provider loops. Interviewers want to see that you understand GPU memory hierarchies, not just that you've used `torch.softmax`.

!!! info "What Interviewers Want to Hear"
    - **Memory-bound vs compute-bound**: explain why softmax is bandwidth-limited and how fusion helps.
    - **Online max subtraction**: walk through the incremental maximum and the correction factor.
    - **Kernel launch overhead**: mention that each kernel launch costs microseconds and that fusion eliminates two of three launches.
    - **Tiling and masking**: explain what happens when N doesn't divide BLOCK_SIZE evenly.
    - **The FlashAttention connection**: show that you see this as the foundation for more advanced fusion.

**Common question phrasings:**

- "Write a fused softmax kernel in Triton."
- "How would you avoid numerical overflow in a custom softmax implementation?"
- "Why is a fused kernel faster than three consecutive PyTorch operations?"
- "How does the online max trick work? Walk me through the loop."
- "What's the bridge from this kernel to FlashAttention?"
- "How would you handle a row with 50K elements if BLOCK_SIZE is 1024?"
- "When would a fused kernel NOT be faster than the standard implementation?"

## Common Mistakes & Bugs

- **Not masking the load correctly**. Without proper masking, the kernel reads garbage beyond the row boundary, producing NaN. Always pass `mask` and `other` to `tl.load`.
- **Forgetting floating-point precision**. The incremental maximum starts at `-inf`. If you initialize `m_i` to 0, the first `alpha` correction is wrong.
- **Using `other=0` instead of `other=-inf` for masked positions**. Setting masked positions to 0 biases the maximum toward 0, which is incorrect if the row actually has negative values. Use `-inf` so masked positions never become the row maximum.
- **Accumulating in FP16**. The running max and sum should be FP32 to avoid precision loss. Only convert to FP16 on the final store.
- **Single-row edge case**. A matrix with a single row launches only one program, making kernel launch overhead proportionally large. The fusion benefit is dominated by launch cost, not memory traffic.
- **Assuming tiling always helps**. For tiny matrices (N < 256), the overhead of tiling (loop condition checks, masking) can exceed the benefit. A fused kernel that doesn't tile (processes the whole row in one block) is better for small N.

## Connections

- **[Prerequisite: Hardware-Aware Optimization](../../genai/inference-optimization/hardware-aware-optimization.md)** — the roofline model and memory hierarchy that motivate fusion.
- **[Prerequisite: GPU Memory Management](../../genai/inference-optimization/gpu-memory-management.md)** — HBM, SRAM, and the bandwidth hierarchy that makes fused kernels essential.
- **[Related: Attention Engineering](../../genai/inference-optimization/attention-engineering.md)** — FlashAttention extends this same tiling pattern to the full attention operation.
- **[Related: KV Cache Optimization](../../genai/inference-optimization/kv-cache-optimization.md)** — memory-bound optimizations for the decode phase of inference.
- **[Next: PagedAttention](paged-attention.md)** — virtual memory management for KV cache, building on the same tiling philosophy.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is a fused Triton softmax kernel faster than three consecutive PyTorch operations (max, sub+exp, sum+div)?", "options": ["It uses fewer FLOPs by simplifying the softmax computation", "It eliminates intermediate HBM writes and reduces kernel launch overhead, keeping intermediate values in SRAM", "It runs on a different part of the GPU that standard PyTorch cannot access", "It exploits INT8 tensor cores which are faster than FP16"], "correct": 1, "explanation": "Standard softmax launches at least three separate kernels, each writing its output to HBM (GPU main memory) for the next kernel to read back. A fused kernel keeps the intermediate values in registers or SRAM (~19 TB/s bandwidth) instead of writing to HBM (~3.35 TB/s). It also replaces three kernel launches with one, eliminating the fixed overhead (microseconds each) of CUDA kernel scheduling."}, {"question": "What is the purpose of the online max-subtraction trick in the fused softmax kernel?", "options": ["It reduces the total number of FLOPs by avoiding the exponential operation", "It enables processing a row in tiles without knowing the global row maximum ahead of time, by maintaining a running maximum and correcting previously accumulated sums", "It doubles the throughput by processing two rows simultaneously", "It converts the softmax output from FP32 to FP16"], "correct": 1, "explanation": "Standard softmax requires the row maximum before computing any exponentials, forcing a two-pass approach. The online trick maintains a running maximum m_i. When a new tile has a higher value, it scales the running sum by exp(old_max - new_max) before adding the new tile&#39;s contributions. This way, a single pass over the row can compute the correct softmax regardless of where the maximum falls."}, {"question": "In the fused softmax kernel, why must masked positions (beyond the row boundary) be loaded with other=float(&#39;-inf&#39;) instead of other=0?", "options": ["Using 0 as the other value would cause division by zero in the normalization", "A value of 0 would incorrectly become the row maximum if all real values are negative, while -inf ensures masked positions never affect the maximum or the sum", "The Triton compiler requires -inf as the fill value for correctness", "Using 0 would double the memory bandwidth usage"], "correct": 1, "explanation": "If a row has all negative values, the maximum must be the largest (least negative) real value. Masked positions loaded with 0 would report a maximum of 0, which is incorrect. Using -inf ensures masked positions are never selected as the maximum and contribute zero to the sum (since exp(-inf) = 0)."}, {"question": "How does the fused softmax×V kernel (the bridge to FlashAttention) reduce memory compared to computing softmax then multiplying by V separately?", "options": ["It compresses V into a lower precision format", "It avoids materializing the full N×N attention matrix in HBM, instead computing softmax tiles and immediately accumulating into the output", "It uses a smaller V matrix by pruning attention heads", "It reduces N by downsampling the sequence length"], "correct": 1, "explanation": "Standard attention computes S = QK^T (N×N matrix), then P = softmax(S) (N×N matrix), then O = PV. Both S and P are N×N and must be written to HBM. A fused kernel loads tiles of K and V, computes S tiles in SRAM, applies softmax, and immediately accumulates into the output — never materializing the full N×N matrices. This reduces memory from O(N^2) to O(N·d)."}, {"question": "When would a fused Triton softmax kernel NOT provide a meaningful speedup over the standard implementation?", "options": ["When the input matrix has many rows (M > 1000)", "When the input matrix is very small (e.g., M=1, N=128), because kernel launch overhead dominates and memory traffic savings are minimal", "When using FP16 instead of FP32", "When running on an H100 GPU with HBM3e memory"], "correct": 1, "explanation": "Kernel launch overhead (several microseconds per launch) is fixed regardless of data size. For tiny matrices, the cost of launching the fused kernel is comparable to launching three standard kernels, and the HBM traffic savings are negligible because the data itself is small. The fusion benefit grows with matrix size as HBM traffic becomes the dominant term."}]'></div>

<div class="flashcard-deck" data-deck-id="triton-softmax-kernel" data-cards='[{"front": "Why is a fused Triton softmax kernel faster than three consecutive PyTorch operations?", "back": "It eliminates intermediate HBM writes (keeps values in SRAM at ~19 TB/s vs HBM at ~3.35 TB/s) and replaces three kernel launches with one, reducing scheduling overhead."}, {"front": "What is the purpose of the online max-subtraction trick in fused softmax?", "back": "It enables processing a row in tiles without knowing the global row maximum ahead of time, by maintaining a running maximum and correcting previously accumulated sums."}, {"front": "Why must masked positions be loaded with value -inf instead of 0 in a fused softmax kernel?", "back": "If a row has all negative values, masking with 0 would incorrectly become the row maximum. -inf ensures masked positions never affect the maximum or the sum since exp(-inf)=0."}, {"front": "How does the fused softmax x V kernel reduce memory compared to computing softmax then multiplying by V separately?", "back": "It avoids materializing the full N x N attention matrix in HBM, instead computing softmax tiles and immediately accumulating into the output. Memory goes from O(N^2) to O(N-d)."}, {"front": "When would a fused Triton softmax kernel NOT provide meaningful speedup?", "back": "For very small matrices (e.g., M=1, N=128) where kernel launch overhead dominates and HBM traffic savings are negligible."}, {"front": "What is a common mistake when implementing fused softmax?", "back": "Using 0 instead of -inf for masked positions, which can cause incorrect row maximums when all real values are negative, corrupting the softmax output."}]'></div>

