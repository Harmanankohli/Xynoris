---
title: "Hardware-Aware Optimization"
tags:
  - genai
  - inference-optimization
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Hardware-Aware Optimization

The software you write doesn't run in isolation — it runs on specific hardware with specific memory hierarchies, compute units, and bandwidth constraints. Hardware-aware optimization is about matching your inference strategy to the characteristics of the chip.

## TL;DR

**Matching software to hardware is the difference between 50% and 95% of peak utilization.** The key strategies: **operator fusion** (combine adjacent operations to reduce kernel launch overhead and memory traffic), **memory planning** (allocate KV-cache and activations to optimal memory hierarchy levels), and **tensor placement** (keep frequently accessed data in SRAM/cache). Batch size must be tuned to the compute-bound vs memory-bound crossover point. Profiling identifies the bottleneck — and the bottleneck is almost always memory bandwidth for decode, not compute. The `nsys` profiler and custom PyTorch profiling are the most useful tools. On H100, FP8 inference achieves ~2x throughput over FP16 with minimal quality loss. On CPU, INT4 via `llama.cpp` with quantization-aware kernels is optimal.

## Intuition

Hardware-aware optimization is like packing a suitcase for a flight. The cargo hold (HBM) is huge but slow to access. The overhead bin (L2 cache) is smaller but faster. The seat pocket (SRAM/shared memory) is tiny but instant. If you put your passport (frequently accessed KV-cache) in the cargo hold, you'll spend the whole flight waiting for it.

Operator fusion is like combining multiple small packing cubes into one big cube — fewer trips, less wasted space. Memory planning is deciding what goes where based on how often you need it. Tensor placement is where you actually put things.

The fundamental insight: GPU inference is not about peak FLOPS. It's about how efficiently you can stream weights and KV-cache through the memory hierarchy.

## Memory Hierarchy Awareness

### The GPU Memory Pyramid

```text
SRAM (shared memory):   ~20 MB per SM,   ~19 TB/s bandwidth
L2 Cache:               ~40-60 MB,       ~4 TB/s
HBM:                    80-192 GB,        3.35-8 TB/s
System RAM (CPU):       Effectively unlimited, ~50 GB/s
```

**Key insight**: A single SM reading from HBM achieves ~1/500th the bandwidth of reading from SRAM. The roofline model tells you where you are:

$$\text{Arithmetic Intensity} = \frac{\text{FLOPs}}{\text{Bytes moved}}$$


When intensity is low (decode: ~1-2 FLOP/byte), you're on the memory-bound slope. When high (prefill: >100 FLOP/byte), you approach the compute-bound plateau.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that performance is limited by whichever resource you run out of first — compute or memory bandwidth. Imagine a craftsman who does useful cuts (**FLOPs**) but must walk to the supply shelf for materials (**bytes moved**). **Arithmetic intensity** is how many cuts she makes per trip. One cut per trip means she is always walking — that is **memory-bound** (decode). Hundreds of cuts per trip means walking is negligible — that is **compute-bound** (prefill). The GPU's ridge point is the ratio where walking time equals cutting time; below it, a faster shelf (**more bandwidth**) helps more than a sharper saw (**more FLOPS**).

```mermaid
graph TD
    subgraph Memory_Hierarchy
        A[SRAM / Shared Memory<br/>~20 MB, ~19 TB/s] --> B[L1 Cache<br/>~128 KB per SM]
        B --> C[L2 Cache<br/>~40-60 MB, ~4 TB/s]
        C --> D[HBM<br/>80-192 GB, 3.35-8 TB/s]
        D --> E[CPU System RAM<br/>~50 GB/s]
    end

    subgraph What_Goes_Where
        F[Frequently accessed KV-cache<br/>hot tiles] --> A
        G[Less frequent activations] --> C
        H[Model weights] --> D
        I[Prefill-prefixed KV<br/>(offloaded)] --> E
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Operator Fusion

Operator fusion combines multiple consecutive operations into a single kernel, eliminating intermediate memory writes and kernel launch overhead.

### Why Fusion Matters

Without fusion, each operation writes its result to HBM and the next operation reads it back:

```python
# Unfused: 3 HBM round-trips
h = x @ W1  # write h to HBM
h = relu(h)  # read h, write h
y = h @ W2  # read h, write y
```

With fusion, the intermediate `h` stays in registers/SRAM:

```python
# Fused: 1 HBM read (x), 2 weight reads, 1 HBM write (y)
y = (x @ W1).relu() @ W2  # h never touches HBM
```

### Common Fusion Patterns

| Pattern | Operations | Memory Savings |
|---------|------------|----------------|
| QKV projection | 3 separate matmuls → 1 fused matmul | 2 intermediate writes eliminated |
| LayerNorm + residual | `LayerNorm(x) + x` → fused kernel | 1 intermediate write eliminated |
| GEMM + bias + activation | `matmul(x, W) + bias + relu` | 1 intermediate write, 1 kernel launch |
| Attention + softmax | `QK^T + softmax` → online softmax in SRAM | Full attention matrix never written to HBM |
| FFN fusion | `silu(x @ W1) * (x @ W3) @ W2` → 3 matmuls fused | 2 intermediate writes eliminated |

### Implementation: Fused FFN in pure PyTorch

```python
import torch
import torch.nn as nn

class FusedSwiGLUFFN(nn.Module):
    """Fused SwiGLU FFN layer that minimizes HBM round-trips.

    Standard unfused: gate = silu(x @ W_gate), up = x @ W_up, hidden = gate * up, out = hidden @ W_down
    Fused: compute gate and up in one matmul, apply activation, project down.

    This is the core FFN pattern in LLaMA / Mistral architectures.
    """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        # Fused gate + up projection
        self.W_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.W_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Single matmul computes both gate and up in one HBM read of weights
        gate_up = self.W_gate_up(x)  # (B, N, 2*d_ff)

        # Split in registers (no HBM write of full tensor)
        gate, up = gate_up.chunk(2, dim=-1)

        # Fused activation + element-wise multiply (no intermediate write)
        hidden = torch.nn.functional.silu(gate) * up

        # Down projection
        return self.W_down(hidden)

    def flop_count(self, B: int, N: int) -> dict:
        d = self.W_gate_up.in_features
        d_ff = self.W_down.in_features
        return {
            "gate_up_gemm": 2 * B * N * d * 2 * d_ff,
            "down_gemm": 2 * B * N * d_ff * d,
            "total": 2 * B * N * d * (2 * d_ff + d_ff),
        }

    def hbm_access(self, B: int, N: int, dtype_bytes: int = 2) -> dict:
        d = self.W_gate_up.in_features
        d_ff = self.W_down.in_features

        unfused_bytes = (
            # weight reads: W_gate (d*(d_ff)) + W_up (d*d_ff) + W_down (d_ff*d)
            2 * d * d_ff * dtype_bytes + d_ff * d * dtype_bytes
            # intermediate writes: gate (B*N*d_ff) + up (B*N*d_ff) + hidden (B*N*d_ff)
            + 3 * B * N * d_ff * dtype_bytes
            # input read, output write
            + B * N * d * dtype_bytes + B * N * d * dtype_bytes
        )

        fused_bytes = (
            2 * d * 2 * d_ff * dtype_bytes  # W_gate_up read (twice as wide)
            + d_ff * d * dtype_bytes  # W_down read
            + B * N * d * dtype_bytes  # x read
            + B * N * d * dtype_bytes  # y write
            # No intermediate writes!
        )

        return {
            "unfused_bytes": unfused_bytes,
            "fused_bytes": fused_bytes,
            "savings": unfused_bytes - fused_bytes,
            "savings_pct": (1 - fused_bytes / unfused_bytes) * 100,
        }
```

**Why this matters**: For a 70B model with `d=8192, d_ff=28672, B=1, N=1` (single-token decode), the fused FFN saves ~6 MB of HBM traffic per layer — and there are 80 layers. That's ~500 MB saved per decode step. On H100 (3.35 TB/s), that's ~0.15ms saved per token.

## Memory Planning

Memory planning is about placing tensors at the optimal level in the memory hierarchy. The key divisions:

### Static vs Dynamic Allocation

- **Static** (model weights, KV-cache pre-allocation): Allocated once, persists for the entire inference session. Use the highest-bandwidth memory available.
- **Dynamic** (intermediate activations, temporary buffers): Allocated per-request, freed after the forward pass. Can be placed in lower-bandwidth memory or even CPU if bandwidth-limited.

### KV-Cache Memory Planning

KV-cache is the dominant dynamic memory consumer. Planning involves:

1. **Pre-allocate a pool** in HBM (contiguous, page-aligned)
2. **Use PagedAttention** (or similar) to allocate in fixed-size blocks
3. **Offload cold KV-cache** to CPU for very long sequences

```python
class MemoryPlanner:
    """Plan KV-cache placement across memory hierarchy."""

    def __init__(self, hbm_gb: float, cpu_gb: float = 128):
        self.hbm_budget = hbm_gb * 1e9  # bytes
        self.cpu_budget = cpu_gb * 1e9

    def plan_kv_cache(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        max_seq_len: int,
        max_batch: int,
        dtype_bytes: int = 2,
    ) -> dict:
        """Compute KV-cache memory requirements and suggest placement strategy."""

        kv_per_sequence = 2 * n_layers * n_kv_heads * max_seq_len * head_dim * dtype_bytes
        total_for_max_batch = kv_per_sequence * max_batch

        strategy = {}
        if total_for_max_batch <= self.hbm_budget * 0.8:
            strategy["placement"] = "HBM only"
            strategy["max_sequences"] = max_batch
            strategy["notes"] = "All KV-cache fits in HBM with margin"
        elif total_for_max_batch <= self.hbm_budget * 1.5:
            strategy["placement"] = "HBM + selective offload"
            strategy["max_sequences"] = int(self.hbm_budget * 0.8 / kv_per_sequence)
            strategy["offload"] = "Earlier layers' KV to CPU, keep recent layers in HBM"
            strategy["notes"] = "Offload ~20% of layers to CPU for 2x max batch"
        else:
            strategy["placement"] = "Hybrid HBM + CPU"
            strategy["max_sequences"] = max_batch
            strategy["offload"] = "Paged offload: active KV tiles in HBM, cold tiles to CPU"
            strategy["notes"] = "Requires async HBM↔CPU transfer overlap with compute"

        strategy["kv_per_sequence_mb"] = kv_per_sequence / 1e6
        strategy["total_for_max_batch_mb"] = total_for_max_batch / 1e6
        strategy["hbm_budget_mb"] = self.hbm_budget / 1e6
        return strategy

    def estimate_bandwidth_required(
        self,
        tokens_per_sec: int,
        kv_per_token_bytes: float,
        weight_bytes: float,
    ) -> dict:
        """Estimate bandwidth needed to sustain a given token rate."""
        kv_bw = kv_per_token_bytes * tokens_per_sec
        weight_bw = weight_bytes * tokens_per_sec
        return {
            "kv_bw_gbps": kv_bw / 1e9,
            "weight_bw_gbps": weight_bw / 1e9,
            "total_bw_gbps": (kv_bw + weight_bw) / 1e9,
            "recommended_gpu": "H200" if (kv_bw + weight_bw) / 1e9 < 4800 else "B200",
        }


# Example: Llama 3 70B memory plan
planner = MemoryPlanner(hbm_gb=80)  # Single H100
plan = planner.plan_kv_cache(
    n_layers=80, n_kv_heads=8, head_dim=128,
    max_seq_len=8192, max_batch=64,
)
print(f"KV per seq: {plan['kv_per_sequence_mb']:.0f} MB")
print(f"Total (batch 64): {plan['total_for_max_batch_mb']:.0f} MB")
print(f"Strategy: {plan['placement']}")
```

## Tensor Placement

Tensor placement decides which data lives where. The key principle: **keep frequently accessed tensors in the fastest memory**.

### Placement Rules

| Tensor Type | Access Pattern | Optimal Placement |
|-------------|---------------|-------------------|
| Model weights | Read every decode step | HBM (must fit; DRAM is too slow) |
| KV-cache (active) | Read/write every step | HBM (or SRAM if <20 MB total) |
| KV-cache (cold, early layers) | Read infrequently | CPU DRAM (offloaded) |
| Input embeddings | Read once per request | HBM |
| Position encodings (RoPE) | Read every step | SRAM or constant memory |
| Intermediate activations | Read/write once per layer | L1/L2 cache (don't let them spill to HBM) |
| Softmax statistics | Read/write once per head | SRAM (Flash Attention keeps these in registers) |

### SRAM Utilization for Attention

Flash Attention is the canonical example of optimal tensor placement: the Q, K, V tiles and softmax statistics stay in SRAM; only the output ever touches HBM.

```python
def flash_attention_profile(SRAM_BYTES: int = 192 * 1024):
    """Calculate optimal tile sizes for Flash Attention given SRAM budget."""
    HEAD_DIM = 128
    DTYPE_BYTES = 2

    # Flash Attention needs: Q tile + K tile + V tile + output tile + softmax stats
    bytes_per_tile = 4 * HEAD_DIM * DTYPE_BYTES  # Q, K, V, O at minimum block size

    # Plus softmax running statistics (2 floats per row)
    stats_bytes = 2 * 4 * HEAD_DIM

    usable = SRAM_BYTES - stats_bytes
    tile_size = usable // (4 * HEAD_DIM * DTYPE_BYTES)

    return {
        "tile_size": tile_size,
        "hbm_access_saved_per_layer": f"~{2 * (8192 // tile_size) * HEAD_DIM * 8192 * DTYPE_BYTES / 1e6:.0f} MB",
        "note": f"Larger tiles = fewer HBM round-trips. Limited by ~{SRAM_BYTES // 1024}KB SRAM.",
    }
```

## Batch Size Optimization

Batch size is the single most impactful knob. The key: finding the crossover where a workload transitions from memory-bound to compute-bound.

### The Crossover Point

At batch_size=1 (decode), arithmetic intensity is ~1-2 FLOP/byte — memory bound. As batch size increases, the same weights serve multiple tokens, increasing arithmetic intensity:

$$\text{Arithmetic Intensity}(B) \approx \frac{2 \times d \times B}{d \times \text{bytes per param}} = \frac{2B}{\text{bytes per param}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Arithmetic intensity is FLOPs done per byte loaded from memory. For a matrix-vector multiply
    (single token, batch 1), you load each weight once and do 2 FLOPs per weight — so intensity
    ≈ 2/2 = 1 FLOP/byte in FP16. If you process B tokens in a batch, each weight is reused B
    times while only being loaded once: intensity ≈ 2B/2 = B FLOP/byte. When B exceeds the GPU's
    FLOP/byte ratio (~590 for H100), the workload crosses from memory-bound to compute-bound.
    Below that crossover, adding compute doesn't help — you're waiting on memory bandwidth.
    Above it, adding memory bandwidth doesn't help — you're waiting on compute.

For FP16 (2 bytes/param): $\text{Intensity} \approx B$

The crossover to compute-bound happens when intensity exceeds the GPU's FLOP/byte ratio:

| GPU | Peak FLOP/s (FP16) | HBM BW | FLOP/byte ratio | Crossover batch |
|-----|-------------------|--------|-----------------|-----------------|
| H100 | 1979 TFLOPS | 3.35 TB/s | ~590 FLOP/byte | $B > 590$ |
| H200 | 1979 TFLOPS | 4.8 TB/s | ~412 FLOP/byte | $B > 412$ |
| B200 | ~4500 TFLOPS | 8.0 TB/s | ~562 FLOP/byte | $B > 562$ |

**Practical reality**: Crossover batch sizes are 400-600 — you'll rarely reach them in interactive serving (latency SLOs constrain batch size). For offline batch processing, you *want* to exceed crossover.

```python
def batch_size_crossover(
    d_model: int = 8192,
    dtype_bits: int = 16,
    gpu_flops: float = 1979e12,  # H100 FP16 TFLOPS
    gpu_bw: float = 3.35e12,  # H100 HBM bytes/sec
) -> dict:
    """Find the batch size where inference transitions from memory-bound to compute-bound."""
    bytes_per_param = dtype_bits / 8
    flops_per_token_per_layer = 2 * d_model * (4 * d_model)  # rough: 2 matmuls per FFN

    crossover = (gpu_bw * bytes_per_param * flops_per_token_per_layer) / (gpu_flops * flops_per_token_per_layer)
    crossover = int(gpu_bw * bytes_per_param * 2 / gpu_flops * d_model)
    # Simplified: intensity = 2*B / bytes_per_param; crossover when intensity = gpu_flops / gpu_bw
    crossover_batch = int((gpu_flops / gpu_bw) * (bytes_per_param / 2))

    # Realistic batch sizes given practical transformer dimensions
    intensity_at_batch = lambda b: 2 * b / bytes_per_param
    compute_roof = gpu_flops / gpu_bw

    return {
        "crossover_batch": crossover_batch,
        "compute_roof_flop_byte": compute_roof,
        "intensity_at_batch_1": intensity_at_batch(1),
        "intensity_at_batch_64": intensity_at_batch(64),
        "regime_at_batch_1": "MEMORY BOUND",
        "regime_at_batch_64": "MEMORY BOUND" if intensity_at_batch(64) < compute_roof else "COMPUTE BOUND",
        "regime_at_crossover": "TRANSITION",
    }

# Example
result = batch_size_crossover()
print(f"Crossover batch: {result['crossover_batch']}")
print(f"Batch 64 intensity: {result['intensity_at_batch_64']:.0f} vs roof {result['compute_roof_flop_byte']:.0f}")
print(f"Regime at batch 64: {result['regime_at_batch_64']}")
```

### Practical Batch Size Selection

```mermaid
graph TD
    A[Latency SLO: <100ms TBT?] -->|Yes| B[B=1, focus on single-token optimization]
    A -->|No, 100-500ms| C[Small batch 2-8, Flash Attention]
    A -->|No, batch processing| D[Maximize batch to crossover point]

    D --> E{Memory capacity limit?}
    E -->|KV-cache fills HBM| F[Reduce batch or increase quantization]
    E -->|KV-cache OK| G[Increase batch, measure TBT]
    G --> H{TBT still within SLO?}
    H -->|Yes| J[Keep increasing batch]
    H -->|No, TBT exceeded| K[Crossover found. Optimal batch = current - 1]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Profiling and Bottleneck Identification

You cannot optimize what you cannot measure. The standard inference profiling toolkit:

### Tool Stack

| Tool | Use Case | Key Metrics |
|------|----------|-------------|
| `torch.cuda.Event` | Python-level kernel timing | Kernel duration, GPU idle time |
| `nsys` (NVIDIA Nsight Systems) | Timeline visualization | Kernel execution, data transfers, API calls |
| `ncu` (Nsight Compute) | Per-kernel analysis | Roofline chart, memory throughput, compute throughput |
| `py-spy` / `pyflame` | Python CPU profiling | Framework overhead (scheduling, Python loops) |
| `nvidia-smi` + `dcgm` | GPU-level monitoring | Memory usage, power, temperature, PCIe bandwidth |

### Custom Inference Profiler

```python
import torch
import time
import numpy as np
from dataclasses import dataclass
from typing import Optional

@dataclass
class ProfiledLayer:
    name: str
    compute_time_ms: float
    memory_time_ms: float
    flops: int
    bytes_moved: int
    arithmetic_intensity: float  # FLOP/byte

class HardwareAwareProfiler:
    """Profile individual layers to identify compute vs memory bottlenecks."""

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        self.events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    def profile_layer(
        self,
        fn,
        name: str,
        *args,
        flops: int,
        bytes_moved: int,
        warmup: int = 10,
        iters: int = 100,
    ) -> ProfiledLayer:
        """Profile a single layer, measuring total time with CUDA events."""

        # Warmup
        for _ in range(warmup):
            fn(*args)
        torch.cuda.synchronize()

        # Timing with CUDA events (GPU-accurate)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for _ in range(iters):
            fn(*args)
        end_event.record()

        torch.cuda.synchronize()
        total_time_ms = start_event.elapsed_time(end_event) / iters

        # Estimate memory time: bytes / peak bandwidth
        # This is the MINIMUM time for memory transfer at peak BW
        peak_bw = self._peak_bandwidth_gbps()
        memory_time_no_overlap = (bytes_moved / 1e9) / peak_bw * 1000  # ms

        return ProfiledLayer(
            name=name,
            compute_time_ms=total_time_ms,
            memory_time_ms=memory_time_no_overlap,
            flops=flops // iters,
            bytes_moved=bytes_moved // iters,
            arithmetic_intensity=(flops // iters) / (bytes_moved // iters + 1),
        )

    def _peak_bandwidth_gbps(self) -> float:
        if not torch.cuda.is_available():
            return 50  # CPU DRAM
        props = torch.cuda.get_device_properties(self.device)
        bw = 2 * props.memory_clock_rate * (props.memory_bus_width // 8) / 1e6
        return bw  # ~3350 for H100, ~4800 for H200

    def profile_transformer_block(
        self,
        d_model: int = 8192,
        d_ff: int = 28672,
        n_heads: int = 64,
        seq_len: int = 1,
        batch: int = 1,
    ) -> list[ProfiledLayer]:
        """Profile a full transformer block layer by layer."""

        head_dim = d_model // n_heads
        x = torch.randn(batch, seq_len, d_model, device=self.device, dtype=torch.float16)
        results = []

        # --- Attention QKV projection ---
        w_qkv = torch.randn(3 * n_heads * head_dim, d_model, device=self.device, dtype=torch.float16)
        qkv_flops = 2 * batch * seq_len * d_model * 3 * n_heads * head_dim
        qkv_bytes = w_qkv.numel() * w_qkv.element_size() + x.numel() * x.element_size()

        def qkv_fn(x):
            return x @ w_qkv.T

        r = self.profile_layer(
            qkv_fn, "QKV Projection", x,
            flops=qkv_flops, bytes_moved=qkv_bytes,
        )
        results.append(r)

        # --- Attention (simplified: single head) ---
        q = torch.randn(batch, n_heads, seq_len, head_dim, device=self.device, dtype=torch.float16)
        k = torch.randn(batch, n_heads, seq_len, head_dim, device=self.device, dtype=torch.float16)
        v = torch.randn(batch, n_heads, seq_len, head_dim, device=self.device, dtype=torch.float16)

        def attn_fn(q, k, v):
            scores = q @ k.transpose(-2, -1) / (head_dim ** 0.5)
            return scores.softmax(dim=-1) @ v

        attn_flops = 2 * batch * n_heads * seq_len * (seq_len * head_dim + head_dim * seq_len)
        attn_bytes = (q.numel() + k.numel() + v.numel() + batch * n_heads * seq_len * head_dim) * 2

        r = self.profile_layer(
            attn_fn, "Attention", q, k, v,
            flops=attn_flops, bytes_moved=attn_bytes,
        )
        results.append(r)

        # --- Fused FFN (gate + up + down) ---
        w_gate_up = torch.randn(2 * d_ff, d_model, device=self.device, dtype=torch.float16)
        w_down = torch.randn(d_model, d_ff, device=self.device, dtype=torch.float16)

        def fused_ffn(x):
            gate_up = x @ w_gate_up.T
            gate, up = gate_up.chunk(2, dim=-1)
            hidden = torch.nn.functional.silu(gate) * up
            return hidden @ w_down.T

        ffn_flops = 2 * batch * seq_len * d_model * (2 * d_ff + d_ff)
        ffn_bytes = (w_gate_up.numel() + w_down.numel()) * 2 + x.numel() * 2

        r = self.profile_layer(
            fused_ffn, "Fused FFN (SwiGLU)", x,
            flops=ffn_flops, bytes_moved=ffn_bytes,
        )
        results.append(r)

        return results

    def print_report(self, results: list[ProfiledLayer]):
        print(f"{'Layer':<25} {'Compute (ms)':<15} {'Mem (ms)':<12} {'AI (FLOP/B)':<12} {'Bound By':<12}")
        print("-" * 76)
        for r in results:
            bound = "Compute" if r.arithmetic_intensity > 100 else "Memory"
            print(
                f"{r.name:<25} {r.compute_time_ms:<15.3f} {r.memory_time_ms:<12.3f} "
                f"{r.arithmetic_intensity:<12.1f} {bound:<12}"
            )
        total_compute = sum(r.compute_time_ms for r in results)
        total_mem = sum(r.memory_time_ms for r in results)
        print("-" * 76)
        print(f"{'TOTAL':<25} {total_compute:<15.3f} {total_mem:<12.3f}")


if __name__ == "__main__":
    profiler = HardwareAwareProfiler()
    results = profiler.profile_transformer_block(seq_len=1, batch=1)
    profiler.print_report(results)

    print("\n--- Analysis ---")
    for r in results:
        if r.arithmetic_intensity < 10:
            print(f"  {r.name}: MEMORY BOUND (AI={r.arithmetic_intensity:.1f})")
            print(f"    Data moved: {r.bytes_moved / 1e6:.1f} MB")
            print(f"    Potential speedup with higher BW: {(r.memory_time_ms - r.compute_time_ms) / r.compute_time_ms * 100:.0f}%")
        else:
            print(f"  {r.name}: COMPUTE BOUND (AI={r.arithmetic_intensity:.1f})")
```

**Output interpretation**: For batch_size=1 (decode), every layer will show AI <10 — memory bound throughout. The profiler reveals exactly how much time is spent moving data vs computing, and what speedup you'd get from higher bandwidth.

### Bottleneck Diagnosis Checklist

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| GPU utilization < 50% | Framework overhead or kernel launch latency | Increase batch size, fuse small kernels, reduce Python-level scheduling overhead |
| High `memcpy` time | Data transfer between CPU/GPU or PCIe bottleneck | Pin memory, overlap transfer with compute, reduce host-device communication |
| Low SM occupancy | Register pressure or shared memory limit | Reduce thread block size, check for bank conflicts |
| Memory bandwidth not saturated | Small batch, poor memory coalescing | Increase batch, use fused kernels with better access patterns |
| Compute utilization not saturated | Arithmetic intensity too low | Increase batch size (this is the universal fix) |
| KV-cache growth causing OOM | Memory planning failure | Quantize to FP8/INT4, offload cold layers to CPU, reduce batch |

## Quantization-Aware Hardware Matching

Different hardware supports different quantization formats. Match format to hardware for optimal throughput:

| Format | H100 | H200 | B200 | CPU | INT8 Speedup |
|--------|------|------|------|-----|-------------|
| FP16 | Native | Native | Native | Emulated (slow) | 1x (baseline) |
| FP8 (E4M3/E5M2) | Tensor Core | Tensor Core | Tensor Core | No | ~2x |
| INT8 | No native | No native | No native | VNNI instructions | ~3-4x on CPU |
| INT4 | No native | No native | FP4 Tensor Cores | No native | ~4x on CPU (GGUF) |
| NF4 | No native | No native | No native | QLoRA format | ~4x on CPU (llama.cpp) |

**Decision rule**: On NVIDIA datacenter GPUs, use FP8 for the best throughput/quality tradeoff. On CPU, use INT4 via `llama.cpp`/GGUF with quantization-aware kernels. On B200, explore FP4 for massive memory savings.

```python
def quantization_bandwidth_speedup(
    model_params_b: float = 70,
    baseline_bits: int = 16,
    target_bits: int = 8,
    bandwidth_tbps: float = 3.35,
    kv_cache_overhead_pct: float = 0.3,
) -> dict:
    """Compute the expected speedup from quantization on a bandwidth-bound workload."""
    baseline_bytes = model_params_b * 1e9 * (baseline_bits / 8)
    target_bytes = model_params_b * 1e9 * (target_bits / 8)

    # Bandwidth time is proportional to bytes moved (for memory-bound decode)
    weight_speedup = baseline_bytes / target_bytes

    kv_bytes_baseline = baseline_bytes * kv_cache_overhead_pct
    kv_bytes_target = target_bytes * kv_cache_overhead_pct

    total_baseline_bw_time = (baseline_bytes + kv_bytes_baseline) / (bandwidth_tbps * 1e12)
    total_target_bw_time = (target_bytes + kv_bytes_target) / (bandwidth_tbps * 1e12)

    return {
        "baseline_format": f"FP{baseline_bits}",
        "target_format": f"FP{target_bits}",
        "weight_bytes_before": baseline_bytes / 1e9,
        "weight_bytes_after": target_bytes / 1e9,
        "min_time_per_token_before_ms": total_baseline_bw_time * 1000,
        "min_time_per_token_after_ms": total_target_bw_time * 1000,
        "expected_speedup": round(weight_speedup, 2),
        "note": "Speedup assumes 100% bandwidth utilization. Real: 60-80% of theoretical.",
    }

# FP16 vs FP8 for 70B on H100
print(quantization_bandwidth_speedup(70, 16, 8, 3.35))
```

## Interview Angle

**What interviewers ask:**

- "What is the memory hierarchy in a GPU and how does it affect inference optimization?" — SRAM (~20 MB, 19 TB/s), L2 cache (~40-60 MB, 4 TB/s), HBM (80-192 GB, 3.35-8 TB/s). Inference optimization is about keeping frequently accessed data (KV-cache tiles, QKV projections) in SRAM/cache and minimizing HBM round-trips. Flash Attention and operator fusion are about exactly this.

- "How do you find the optimal batch size for inference?" — The crossover from memory-bound to compute-bound happens when arithmetic intensity > FLOP/byte ratio of the GPU. For H100 FP16, crossover is ~400-600 batch size. Below crossover, latency is proportional to batch size (memory-bound). Above crossover, throughput scales linearly with FLOPS. In practice, latency SLOs limit batch to much smaller sizes.

- "Describe operator fusion and give an example." — Combining consecutive operations into one kernel to eliminate intermediate HBM writes. Example: SwiGLU FFN — without fusion, `gate = x @ W_gate`, `up = x @ W_up` are two matmuls with two intermediate writes. With fusion, `x @ W_gate_up` computes both in one kernel, and `silu(gate) * up` stays in registers. Saves ~500 MB HBM traffic per decode step for a 70B model.

- "How would you profile an inference workload to find the bottleneck?" — Use `torch.cuda.Event` for Python-level timing, `nsys` for timeline visualization, `ncu` for per-kernel roofline analysis. Key metric: arithmetic intensity per kernel. If <10 FLOP/byte, it's memory-bound — increase batch or fuse kernels. If SM utilization is low, check launch overhead and kernel occupancy.

- "You have an H100 and need to serve Llama 3 70B with <200ms TBT at peak traffic. Walk me through the optimization decisions." — (1) Quantize to FP8 (70 GB weights, fits on single H100 with KV-cache room). (2) Use TensorRT-LLM or vLLM with continuous batching. (3) Profile: decode step will be memory-bound (AI ~1-2). (4) Tune batch size: start at 1, increase until TBT hits 200ms. At H100 BW (3.35 TB/s), each decode step needs ~70 GB / 3.35 TB/s = 21ms minimum for weights alone. With KV-cache overhead and non-ideal utilization, ~40-50ms per token at B=1. You can batch 2-4 requests before TBT exceeds 200ms.

**What they look for:**

- Quantitative reasoning about bandwidth vs compute
- Practical profiling experience
- Understanding that the memory hierarchy is the key constraint
- Ability to quantify optimization impact (e.g., "fusion saves X MB per step")

## Common Mistakes

- **Fusing everything.** Not all fusions help. If an intermediate tensor is reused by multiple downstream operations, writing it to HBM once and reading it twice can be faster than recomputing it. Profile before fusing.
- **Ignoring kernel launch overhead.** 100 tiny fused kernels can be slower than 10 larger ones. Launch overhead on H100 is ~5-10μs per kernel. For a 50-layer model with 200 kernels each, that's 10ms of pure overhead per decode step.
- **Setting batch size without measuring TBT.** Maximum throughput happens at crossover (B=400+), but TBT at that batch is >1s. Interactive apps need <100ms TBT. Choose batch based on latency SLO, not throughput.
- **Assuming CPU and GPU profiling give the same signal.** CPU inference bottlenecks are different: memory bandwidth (DDR5 ~50 GB/s), cache line effects, and lack of SIMD for attention. What's optimal on GPU (large batch, fused kernels) may be terrible on CPU.
- **Not accounting for KV-cache in bandwidth calculations.** A 70B model at FP8 is 70 GB of weights. But KV-cache at batch 64, 32K context adds ~50 GB of reads per step. Total bandwidth: 120 GB / step. Plan for the total, not just weights.
- **Over-optimizing prefill when decode is the bottleneck.** Prefill is compute-bound with high arithmetic intensity. Decode is memory-bound. Optimize the bottleneck first — for interactive serving, that's always decode.

## Connections

- **[Inference Hardware Landscape](inference-hardware-landscape.md)**: Hardware-aware optimization requires understanding the specific GPU's memory hierarchy, bandwidth, and quantization support. H100, H200, and B200 have different optimal operator fusion and batch size strategies due to different bandwidth-to-compute ratios.
- **[Quantization](quantization.md)**: Quantization directly changes the bandwidth equation — halving the bits halves the weight transfer time. FP8 on H100 is the standard; INT4 on CPU requires different optimization strategies (GGUF kernels, batch size tuning).
- **[GPU Memory Management](gpu-memory-management.md)**: Memory planning and tensor placement decisions depend on GPU memory anatomy — HBM capacity, cache sizes, and the cost of CPU offload.
- **[Serving Frameworks](serving-frameworks.md)**: Frameworks implement fusion, memory planning, and continuous batching. TensorRT-LLM is the most aggressive with kernel fusion; vLLM focuses on memory efficiency through PagedAttention.
- **[Continuous Batching](continuous-batching.md)**: Batch size optimization interacts directly with continuous batching scheduling. The optimal batch size changes with every iteration as requests enter and leave.
- **[Attention Engineering](attention-engineering.md)**: FlashAttention's tiling strategy is the canonical example of hardware-aware kernel design — operator fusion for the attention bottleneck.
- **[MoE Offloading & Expert Streaming](moe-inference-offloading.md)**: Extends the memory hierarchy one level below HBM — expert weights live on NVMe and stream on demand. The bandwidth/capacity trade-offs from this page apply directly to the NVMe tier.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does operator fusion improve inference throughput on GPUs?", "options": ["It reduces the total number of FLOPs by eliminating redundant computations", "It eliminates intermediate HBM writes and kernel launch overhead by combining multiple operations into a single kernel, keeping intermediate data in registers/SRAM", "It allows the GPU to use INT8 precision instead of FP16 through fused quantization kernels", "It enables the GPU to parallelize operations across different SMs more efficiently"], "correct": 1, "explanation": "Without fusion, each operation writes its output to HBM and the next operation reads it back. A fused kernel keeps intermediate results in registers or SRAM, eliminating these HBM round-trips. For example, a fused QKV projection eliminates 2 intermediate writes per layer, saving significant bandwidth — and for bandwidth-bound decode, this directly translates to lower latency."}, {"question": "What is the practical crossover batch size where Llama 3 70B inference on an H100 transitions from memory-bound to compute-bound?", "options": ["Batch size ~4-8, where attention computation begins to dominate", "Batch size ~400-600, where arithmetic intensity (2*B/bytes_per_param) exceeds the H100&#39;s FLOP/byte ratio of ~590", "Batch size ~16-32, where the KV-cache fills HBM and forces CPU offload", "Batch size ~1000, where the model weights no longer fit in GPU memory"], "correct": 1, "explanation": "Arithmetic intensity scales as 2*B / bytes_per_param. For FP16 (2 bytes/param), intensity = B FLOP/byte. H100&#39;s FLOP/byte ratio is ~590 (1979 TFLOPS / 3.35 TB/s). Below crossover, each added request adds latency proportionally (memory-bound); above crossover, throughput scales with FLOPS. In practice, interactive latency SLOs limit batch to well below crossover."}, {"question": "You profile a transformer decode step and find arithmetic intensity of 1.5 FLOP/byte for every layer. What does this tell you?", "options": ["The GPU is fully utilized and operating at peak efficiency", "The workload is memory-bandwidth-bound, and performance will improve linearly with higher memory bandwidth — increasing FLOPS or adding more tensor cores will not help", "The model needs to be re-quantized to INT4 immediately", "The batch size is too large and should be reduced"], "correct": 1, "explanation": "Arithmetic intensity of 1.5 FLOP/byte is well below the H100&#39;s FLOP/byte ratio of ~590. This means every operation is bottlenecked by moving data from HBM to compute units, not by the computation itself. The only optimizations that help are: (1) increase batch size (raises intensity), (2) fuse operators (reduces bytes moved), (3) quantize (reduces bytes moved). Adding more CUDA cores or increasing clock speed will show zero improvement."}, {"question": "Where should the KV-cache for recently accessed tokens be placed in the memory hierarchy for optimal performance?", "options": ["CPU DRAM, since KV-cache is too large for GPU memory", "HBM, since KV-cache is too large for SRAM but must be read every decode step", "L2 cache, since it provides the best balance of capacity and bandwidth", "Registers, since registers are the fastest memory on the GPU"], "correct": 1, "explanation": "KV-cache for a 70B model with 32K context is ~1.3 GB per sequence — far too large for SRAM (~20 MB) or L2 cache (~40-60 MB). HBM is the only practical location. However, Flash Attention keeps the currently processed KV-cache tile (a small block) in SRAM during computation, minimizing the bandwidth impact. For very long sequences, cold KV-cache tiles can be offloaded to CPU DRAM with async prefetching."}, {"question": "A team serves Llama 3 70B on H100 with FP16 and achieves 20 tok/s per user with batch size 1. They switch to FP8. What speedup should they expect for decode, assuming bandwidth is the bottleneck?", "options": ["~2x speedup, since FP8 halves the weight transfer (140 GB to 70 GB) and the workload is bandwidth-bound", "~4x speedup, since FP8 uses half the bits and doubles tensor core throughput", "~1.2x speedup, since the H100&#39;s tensor cores are 2x faster at FP8 but the memory hierarchy negates the gain", "No speedup, since FP8 requires additional dequantization overhead that offsets bandwidth gains"], "correct": 0, "explanation": "Inference decode is memory-bandwidth-bound. Switching from FP16 (2 bytes/param) to FP8 (1 byte/param) halves the weight transfer from HBM. With weights being the dominant bandwidth consumer, time-per-token drops from ~42ms minimum to ~21ms minimum on H100 bandwidth — a ~2x speedup. FP8 tensor core throughput is irrelevant for decode because the bottleneck is weight delivery, not computation."}]'></div>

## Sources

- NVIDIA H100 Tensor Core GPU Architecture Whitepaper (2022)
- NVIDIA H200 Product Brief and GTC 2024 presentation
- NVIDIA Blackwell Architecture Whitepaper (2025)
- Horace He, "Making Deep Learning Go Brrrr" — operator fusion and kernel optimization (2023)
- Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (NeurIPS 2022)
- Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model" (CACM 2009)
- PyTorch Performance Tuning Guide (pytorch.org)
- NVIDIA Nsight Compute Documentation — per-kernel roofline analysis
- Hugging Face Optimum and ONNX Runtime — hardware-aware optimization documentation
- llama.cpp and GGUF documentation — CPU quantization and inference optimization
- SemiAnalysis, "The AI Inference Chip Market" (2025)

<div class="flashcard-deck" data-deck-id="hardware-aware-optimization" data-cards='[
  {"front": "Why does operator fusion improve inference throughput?", "back": "It eliminates intermediate HBM writes and kernel launch overhead by combining operations into a single kernel, keeping intermediate data in registers or SRAM."},
  {"front": "What is the crossover batch size for H100 where inference becomes compute-bound?", "back": "~400-600. Arithmetic intensity = 2*B/bytes_per_param. Below crossover: memory-bound (latency scales with each added request). Above: throughput scales with FLOPS."},
  {"front": "What does arithmetic intensity of 1.5 FLOP/byte tell you about a workload?", "back": "The workload is memory-bandwidth-bound. Performance improves with higher memory bandwidth, not more FLOPS. Fuse operators, increase batch size, or quantize to improve it."},
  {"front": "Where should the KV cache reside in the memory hierarchy?", "back": "HBM is the only practical location (~1.3 GB per sequence for 70B/32K). Flash Attention keeps the currently processed tile in SRAM during computation."},
  {"front": "What speedup does FP8 give over FP16 for decode, and why?", "back": "~2x speedup. Decode is memory-bandwidth-bound, so halving the weight transfer (FP8 = 1 byte vs FP16 = 2 bytes) directly halves time-per-token."},
  {"front": "What is the roofline model used for?", "back": "It visualizes performance as limited by either memory bandwidth (left of ridge) or compute FLOPS (right of ridge), identifying which bottleneck to optimize."}
]'></div>

