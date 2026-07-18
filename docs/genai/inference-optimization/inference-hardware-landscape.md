---
title: "AI Inference Hardware Landscape"
tags:
  - genai
  - inference-optimization
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# AI Inference Hardware Landscape

Training is compute-bound; inference is memory-bandwidth-bound. The hardware that dominates training doesn't necessarily win at inference — and the gap is widening.

## TL;DR

**Training is FLOPS-bound; inference is memory-bandwidth-bound.** Inference is dominated by moving model weights and KV-cache from HBM to compute units, not by the matmul arithmetic itself. **NVIDIA holds ~92% market share** across training and inference, but the inference-only ASIC market is heating up: Groq LPU ($20B acquisition), AWS Inferentia, Google TPU, Intel Gaudi 3, Cerebras. The key metric is **tokens/second/dollar**. H100 (3.35 TB/s), H200 (4.8 TB/s), B200 (8 TB/s) lead on raw bandwidth. Decision framework: model size + latency SLO + budget → hardware. For sub-7B models, on-prem CPU inference with quantization is viable; for 70B+ deployments, you want NVIDIA datacenter GPUs or a custom ASIC at scale.

## Intuition

Think of inference like a restaurant. Training is the kitchen renovation — you need raw power (FLOPS) to cook every recipe from scratch. Inference is the dinner rush — the dishes are already prepped (weights are fixed), and the bottleneck is how fast the waiters (memory bandwidth) can carry plates from kitchen to table.

A GPU doing inference spends most of its time moving weights across the memory bus, not computing. A 70B model at FP16 is 140 GB of weights. On an H100 with 3.35 TB/s bandwidth, the minimum time to stream all weights through is 140/3350 ≈ 42 ms. That's your lower bound on time-per-token regardless of how fast your matmul units are. The compute-to-memory ratio (arithmetic intensity) is the fundamental constraint.

NVIDIA dominates because CUDA is the platform every framework targets, and their HBM (HBM3/HBM3e) is best-in-class. But the inference-only market has different incentives: you don't need general-purpose compute, so you can strip out tensor core flexibility, pruning, and training support to build a chip that's just a weight-delivery machine.

## The Roofline Model: Why Inference Is Different

The roofline model plots FLOP/s against arithmetic intensity (FLOP/byte):

$$\text{Arithmetic Intensity} = \frac{\text{FLOPs}}{\text{Bytes transferred}}$$

<!-- eli5-skip: explained in prose above -->

**Training**: Large matmuls ($d_{model} \times N \times d_{ff}$) have high arithmetic intensity — each byte is re-used many times. You're on the "compute roof" (FLOPS-limited).

???+ eli5 "🧸 Explain Like I'm 5"
    The **roofline model** is a speed-limit diagram for a GPU. The flat roof is the maximum FLOPS it can hit; the sloping part is capped by how fast data crosses the memory bus. During **training**, huge matmuls reuse each weight byte thousands of times, so you sit on the flat roof — compute-bound. During **inference decode**, a single token vector touches each weight exactly once, so you ride the slope — memory-bound. If your arithmetic intensity is 1 FLOP/byte but the ridge sits at 150, you are on the steep ramp and the bus, not the math units, is the bottleneck.

**Inference (decode)**: Weight matrix × single token vector — every byte of weight is used exactly once per token generation step. Arithmetic intensity is ~1 for the weight-loading matmul. You're on the "memory roof" (bandwidth-limited).

```mermaid
graph LR
    subgraph Training
        A[Large Batch Matmul<br/>High Arithmetic Intensity] --> B[Compute Roof<br/>FLOPS Bound]
    end
    subgraph Inference
        C[Weight × Single Token<br/>Low Arithmetic Intensity] --> D[Memory Roof<br/>Bandwidth Bound]
    end
    E[Prefill Phase] --> F[Moderate Arithmetic Intensity<br/>Between Roofs]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Key implication**: Doubling FLOPS barely helps inference. Doubling memory bandwidth directly improves tokens/second. This is why H200 (4.8 TB/s) sees ~40% faster inference than H100 (3.35 TB/s) despite similar FLOPS — the extra HBM3e bandwidth is the only difference.

## GPU Landscape

### NVIDIA Dominance

| GPU | HBM | Memory (GB) | Bandwidth (TB/s) | Year | Key Use |
|-----|-----|-------------|-------------------|------|---------|
| H100 | HBM3 | 80 | 3.35 | 2022 | Standard LLM inference, 70B models with FP8 |
| H200 | HBM3e | 141 | 4.8 | 2024 | 70B+ models in a single GPU, KV-cache headroom |
| B200 | HBM3e | 192 | 8.0 | 2025 | Ultra-large models, disaggregated prefill/decode |
| B300 | HBM3e | 288 | ~12 | 2026 | Frontier-scale inference (rumored) |

**H100 vs H200**: The H200 is an H100 with HBM3e memory — same compute die, better memory. This is the strongest evidence that inference is memory-bound: NVIDIA swapped the memory stack and got 40% more inference throughput.

**B200 (Blackwell)**: Next-gen architecture with 8.0 TB/s bandwidth and 192 GB HBM3e. Adds FP4/FP6 tensor cores and second-gen transformer engine. B200 is designed for 1T+ parameter model inference with disaggregated serving patterns.

**Market share**: NVIDIA holds ~92% of the AI accelerator market (both training and inference). The remaining 8% is split between AMD, Intel, and custom ASICs.

### AMD MI300X

| Metric | MI300X |
|--------|--------|
| HBM | HBM3 |
| Memory | 192 GB |
| Bandwidth | 5.3 TB/s |
| Interconnect | Infinity Fabric (896 GB/s) |
| Software | ROCm (improving, still behind CUDA) |

The MI300X matches the H200 on memory (192 GB) and beats it on bandwidth (5.3 vs 4.8 TB/s). But software is the Achilles' heel: ROCm has fewer optimized kernels, and major frameworks (vLLM, TensorRT-LLM) are CUDA-first. MI300X can be 10-30% slower than H200 on the same workload due to kernel optimization gaps, not hardware. The gap narrows each quarter.

### Intel Gaudi 3

| Metric | Gaudi 3 |
|--------|---------|
| Memory | 144 GB HBM2e |
| Bandwidth | 3.7 TB/s |
| Interconnect | RoCE (100 GB/s per link) |
| Price | ~$15K (vs $25K+ for H100) |

Gaudi 3 targets the cost-conscious inference market. It lacks tensor cores and relies on standard matrix engines. Performance is competitive for INT8 inference but lags on FP8. The cost advantage is real ($15K vs $25K+ for H100), but the TCO calculation depends on framework support — most optimization is still CUDA-first.

## Custom Inference Accelerators

### Groq LPU (Language Processing Unit)

Groq's LPU is the most dramatic inference accelerator. It eschews HBM entirely — no off-chip memory. Instead, it uses **SRAM distributed across the chip** with a deterministic mesh network topology.

**Specs**: Groq LPU achieves >460 tokens/second on Llama 4 Scout (a 109B parameter model), with sub-1ms TTFT. No batching needed per accelerator — each LPU delivers these numbers for a single request.

**How it works**: The LPU uses a wide SIMD architecture with a software-defined network. Instead of fetching weights from HBM, weights are stored in distributed SRAM and streamed through the compute units via the mesh. The compile-time scheduling of data movement eliminates all memory contention.

**Tradeoff**: SRAM is expensive (~$100/MB vs ~$5/GB for HBM). An LPU die is enormous and yields are low. Groq was acquired by NeuReality in 2025 for ~$20B. The approach works best for models that fit in SRAM — extremely large models require multiple LPUs, and the cost curve is steep.

**Practical implication**: For latency-critical applications (real-time AI, voice, coding autocomplete), Groq LPU is unmatched. For bulk throughput, traditional GPUs with high bandwidth win on cost/token.

### Google TPU (v5e, v6)

| Generation | Memory | BW per chip | Interconnect | Use Case |
|------------|--------|-------------|--------------|----------|
| TPU v5e | 16 GB HBM2e | 819 GB/s | 1600 GB/s | Cost-effective inference |
| TPU v6 (Trillium) | 32 GB HBM | 1.2 TB/s | 3200 GB/s | Mid-range inference |
| TPU v6e | ~64 GB HBM | 1.8 TB/s | 4800 GB/s | High-end inference |

TPUs are available only through Google Cloud (GKE). They require model compilation via XLA, which adds deployment complexity but enables aggressive fusion optimizations. TPU v6 (Trillium) introduces FP8 support and 3x bandwidth improvement over v5e.

**When TPU wins**: At Google-scale (Gemini, Search), where massive TPU pods with custom interconnect (ICI) outperform NVIDIA's NVLink at multi-hundred-chip scale. The TPU's systolic array design is harder to optimize for irregular attention workloads but excels at dense matmuls.

### AWS Inferentia / Trainium

| Chip | Memory | BW | Use |
|------|--------|----|-----|
| Inferentia 2 | 32 GB HBM2e | ? | Inference (Neuron Core) |
| Trainium 2 | 64 GB HBM2e | ? | Training & Inference |

Inferentia uses **NeuronCores** — custom systolic arrays with embedded SRAM. The Neuron runtime compiles models (PyTorch, TensorFlow) to the chip via XLA-style compilation.

**When Inferentia wins**: AWS-native deployments with existing EKS/SageMaker pipelines. Lower cost per inference than equivalent NVIDIA instances. The Neuron SDK lags behind CUDA in model support — you can't always run the latest model architecture day-0.

### Cerebras WSE (Wafer-Scale Engine)

Cerebras takes the opposite approach from Groq: instead of SRAM everywhere, put **as much compute as physically possible** on a single wafer. The CS-3 packs 4 trillion transistors and 44 GB of SRAM on a single wafer-sized processor.

**Inference advantage**: No model parallelism needed — the entire model fits on one chip. Communication cost between chips is eliminated. For models that fit in 44 GB of SRAM (~22B at FP16), throughput is deterministic and latency is minimal.

**Tradeoff**: The CS-3 consumes ~15 kW and costs millions. It's a datacenter-scale appliance, not an accelerator card. Cerebras shines for scientific computing with very large sparse models; for standard LLM inference, the form factor and power budget limit adoption.

## Emerging Architectures

### In-Memory Compute (IMC)

Instead of moving data to the compute unit, IMC performs computation directly where the data lives — in memory cells. Analog IMC stores weights as conductance levels in resistive memory (ReRAM, PCM) and performs matmul as Kirchhoff's current law: $I = V \times G$ (current = voltage × conductance).

**Companies**: Mythic AI, **Witmem**, **SiliconBox**.

**Status**: Pre-production for NLP. 10-100x power efficiency potential, but analog noise, ADC overhead, and limited precision (4-6 bits) constrain practical deployment. IMC is most promising for always-on edge inference (smart speakers, wearables).

### Photonic Computing

Light propagates at $c/n$ in silicon photonics waveguides. Photonic accelerators use interferometers (MZI meshes) to implement matmul via coherent interference — $y = Wx$ becomes a photonic interference pattern.

**Companies**: **Lightmatter** (Envise), **Lightelligence** (Hummingbird), **Celestial AI**.

**Status**: Prototype stage. Lightmatter's Envie uses photonic compute for matmul with electronic memory. Latency at speed-of-light is unbeatable, but analog precision (6-8 effective bits) and thermal sensitivity are open challenges. Energy efficiency claims: 10x over NVIDIA at same throughput.

### Analog Compute

True analog computing uses continuous voltages instead of digital bits. GPT-4 sized models at analog precision would consume ~100W instead of ~1000W.

**Companies**: **Anabrid**, **Mythic** (mixed-signal).

**Fundamental challenge**: Analog noise scales with area. A single analog multiplier is >10,000x more efficient than digital, but you can't scale to H100-level throughput without noise accumulation degrading model quality.

```mermaid
graph TD
    subgraph Current_Market
        A[NVIDIA ~92%] --> B[H100 / H200 / B200]
        C[AMD ~4%] --> D[MI300X]
        E[Intel ~2%] --> F[Gaudi 3]
        G[Others ~2%] --> H[TPU / Inferentia / Groq / Cerebras]
    end

    subgraph Decision_Framework
        I[Model Size & Latency SLO & Budget] --> J{Model <7B?}
        J -->|Yes, <100ms| K[Groq LPU / CPU + Quant]
        J -->|Yes, bulk| L[MI300X / Gaudi 3 / Inferentia]
        J -->|No, <70B| M{H200 or B200}
        J -->|No, >70B| N[Multi-GPU B200 / TPU Pod]
    end

    subgraph Emerging
        O[In-Memory Compute] --> P[10x efficiency, low precision]
        Q[Photonic] --> R[Speed-of-light, prototype stage]
        S[Analog] --> T[Ultimate efficiency, noise-limited]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Decision Framework

### Model Size → Hardware

| Model Scale | Example | Recommended HW | Cost/Tok (est.) |
|-------------|---------|----------------|-----------------|
| <1B | SmolLM, Phi-3 | CPU + INT4 (Ollama) | $0.01/M tok |
| 1-8B | Llama 3.1 8B, Mistral 7B | Single GPU (L40S, RTX 6000) or Groq LPU | $0.05-0.10/M tok |
| 8-30B | Llama 3 70B (distilled), CodeLlama 34B | H100 (FP8) or MI300X | $0.15-0.30/M tok |
| 70B | Llama 3 70B, Qwen 2.5 72B | H200 (FP8) or 2x H100 (TP) | $0.30-0.60/M tok |
| 120B+ | Llama 4 Scout, Mixtral 8x22B | 4x B200, TPU v6e pod, Groq LPU array | $0.60-1.50/M tok |
| 400B+ | Llama 4, GPT-4 class | 8+ GPUs (TP + PP), TPU pod | $2.00+/M tok |

### Cloud vs On-Prem

| Factor | Cloud | On-Prem |
|--------|-------|---------|
| **Capex** | $0 upfront | $30K-300K per node |
| **Opex** | $2-20/hr per GPU | Power + cooling + maintenance |
| **Flexibility** | Scale up/down instantly | Fixed capacity |
| **Latency** | Network overhead | Deterministic, no queueing |
| **Security** | Data leaves your network | Full control |
| **Break-even** | ~18-24 months of continuous usage | After break-even, cost is 1/3 of cloud |

**Rule of thumb**: If you need <100 QPS on a 70B model, cloud is cheaper. At 100+ QPS sustained, on-prem pays off in 12-18 months. At 1000+ QPS, you should also consider custom ASICs.

## Code: Inference Profiler

This profiler measures the memory-bandwidth-bound nature of inference by timing weight-loading vs compute for a single forward pass.

```python
import torch
import time
import numpy as np

class InferenceProfiler:
    """Profile inference to measure compute vs memory transfer time."""

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        self.results = {}

    def profile_linear_layer(self, d_in: int, d_out: int, batch_size: int = 1, iters: int = 100):
        """Time a single linear layer to measure compute vs bandwidth utilization."""
        weight = torch.randn(d_out, d_in, device=self.device, dtype=torch.float16)
        bias = torch.zeros(d_out, device=self.device, dtype=torch.float16)
        x = torch.randn(batch_size, d_in, device=self.device, dtype=torch.float16)

        # Warmup
        for _ in range(10):
            _ = x @ weight.T + bias

        # Profile
        torch.cuda.synchronize()
        start = time.perf_counter()

        for _ in range(iters):
            y = x @ weight.T + bias

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        flops = 2 * d_in * d_out * batch_size * iters  # multiply + add
        bytes_transferred = (
            weight.numel() * weight.element_size()  # weights
            + x.numel() * x.element_size()  # input
            + (d_out * batch_size) * y.element_size()  # output
        ) * iters

        self.results["linear"] = {
            "time_ms": elapsed * 1000 / iters,
            "flops": flops / elapsed,
            "bytes_sec": bytes_transferred / elapsed,
            "arithmetic_intensity": flops / bytes_transferred,
        }
        return self.results["linear"]

    def estimate_min_time_per_token(self, model_params_b: float, dtype_bits: int = 16, bandwidth_tbps: float = 3.35):
        """Estimate minimum time per token for a model on a given GPU bandwidth.

        This is the lower bound assuming 100% bandwidth utilization.
        Real inference is typically 50-70% of theoretical peak.

        Args:
            model_params_b: Model size in billions of parameters
            dtype_bits: Bits per parameter (16 for FP16, 8 for FP8/INT8)
            bandwidth_tbps: GPU HBM bandwidth in TB/s

        Returns:
            dict with time-per-token, tokens/sec, and utilization assumptions
        """
        model_bytes = model_params_b * 1e9 * (dtype_bits / 8)
        bandwidth_bps = bandwidth_tbps * 1e12  # bytes per second
        min_time = model_bytes / bandwidth_bps  # seconds per token

        # KV-cache read for each decode step
        kv_params_per_layer = 2 * model_params_b / 80  # rough: ~1/80th for KV
        kv_bytes_per_token = kv_params_per_layer * 1e9 * 2  # FP16 KV per token
        kv_time = kv_bytes_per_token / bandwidth_bps

        total_time = min_time + kv_time

        return {
            "min_time_per_token_ms": total_time * 1000,
            "max_tokens_per_second": 1 / total_time,
            "weight_time_ms": min_time * 1000,
            "kv_time_ms": kv_time * 1000,
            "bandwidth_utilization_guess": "50-70% realistic",
        }

    def measure_effective_bandwidth(self, tensor_size_mb: int = 100, iters: int = 1000):
        """Measure effective memory bandwidth by timing a simple copy."""
        total_bytes = tensor_size_mb * 1024 * 1024 * 2  # 2 tensors (read + write)
        src = torch.randn(tensor_size_mb * 256 * 1024, device=self.device, dtype=torch.float16)
        dst = torch.zeros_like(src)

        torch.cuda.synchronize()
        start = time.perf_counter()

        for _ in range(iters):
            dst.copy_(src)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        bw = (total_bytes * iters) / elapsed
        self.results["bandwidth"] = {
            "effective_bw_gbps": bw / 1e9,
            "theoretical_peak_gbps": {  # approximate
                "H100": 3350, "H200": 4800, "B200": 8000,
                "MI300X": 5300, "Gaudi3": 3700,
            },
        }
        return self.results["bandwidth"]


if __name__ == "__main__":
    profiler = InferenceProfiler()

    # Profile a typical transformer FFN layer
    result = profiler.profile_linear_layer(d_in=8192, d_out=8192, batch_size=1)
    print(f"Linear layer ({result['time_ms']:.3f}ms)")
    print(f"  FLOP/s: {result['flops']:.2e}")
    print(f"  Bytes/s: {result['bytes_sec']:.2e}")
    print(f"  Arithmetic Intensity: {result['arithmetic_intensity']:.2f} FLOP/byte")
    print(f"  {'COMPUTE BOUND' if result['arithmetic_intensity'] > 100 else 'MEMORY BOUND'}")

    # Estimate minimum token generation time for Llama 3 70B on H100
    estimate = profiler.estimate_min_time_per_token(
        model_params_b=70, dtype_bits=16, bandwidth_tbps=3.35
    )
    print(f"\nMinimum time per token (70B, FP16, H100): {estimate['min_time_per_token_ms']:.1f}ms")
    print(f"Maximum tokens/second: {estimate['max_tokens_per_second']:.0f}")

    # Measure effective bandwidth
    bw = profiler.measure_effective_bandwidth()
    print(f"\nEffective bandwidth: {bw['effective_bw_gbps']:.0f} GB/s")
```

**Output interpretation**: A linear layer with batch=1 and d=8192 will show arithmetic intensity ~1-2 FLOP/byte — firmly memory-bound. The minimum time-per-token calculation for a 70B model on H100 (FP16 weights = 140 GB) gives ~42ms lower bound; with KV-cache overhead, ~45-50ms realistic. H200's 4.8 TB/s drops this to ~29ms — a ~40% improvement from memory alone.

## Interview Angle

**What interviewers ask:**

- "Why is inference memory-bandwidth-bound and not compute-bound?" — Autoregressive decoding processes one token at a time. Each step loads the entire weight matrix (140 GB for 70B FP16) from HBM but performs only a single vector-matrix multiply. Arithmetic intensity is ~1-2 FLOP/byte. With H100 at 3.35 TB/s, that's 42ms minimum just to move weights, regardless of FLOPS. Doubling FLOPS changes nothing; doubling bandwidth cuts token latency in half.

- "Compare H100, H200, and B200 for inference." — H100: 80 GB HBM3, 3.35 TB/s, good for 70B FP8 models with some KV-cache headroom. H200: same die, 141 GB HBM3e at 4.8 TB/s — 40% faster inference from memory alone. B200: next-gen, 192 GB at 8 TB/s, designed for disaggregated prefill/decode patterns and 1T+ parameter models. B200 adds FP4/FP6 tensor cores for extreme quantization.

- "When would you choose Groq LPU over NVIDIA GPUs?" — LPU uses SRAM-only with deterministic scheduling. >460 tok/s on 109B models with sub-1ms TTFT. Perfect for latency-critical serving (voice, coding, real-time). Bad for cost-sensitive batch processing — SRAM is expensive, cost/token is higher than H200 for bulk throughput.

- "What are the tradeoffs between cloud and on-prem inference?" — Cloud: zero capex, elastic scaling, ~$2-20/hr per GPU. On-prem: high upfront ($30K-300K), fixed capacity, 1/3 the long-run cost if >100 QPS sustained. Break-even ~18 months. Security-sensitive workloads push toward on-prem.

- "How does GPU memory capacity constrain inference choices?" — H100's 80 GB limits deployment: Llama 70B at FP16 (140 GB) needs 2 GPUs with tensor parallelism. H200's 141 GB fits a 70B at FP16 with KV-cache headroom. B200's 192 GB fits 70B at FP8 (70 GB) with massive KV-cache budget. If KV-cache is the bottleneck, spec out memory capacity not compute.

- "Explain the roofline model for LLM inference." — Roofline plots FLOP/s vs arithmetic intensity (FLOP/byte). Training has large matmuls with intensity >100 — compute-bound on the roof. Inference decode has intensity ~1-2 — memory-bound on the slope. Prefill phase is between them: moderate intensity, using the full attention compute path on a full prompt.

- "Why does AMD MI300X underperform H200 despite better specs?" — Software. ROCm has fewer optimized kernels, slower cuBLAS-equivalent libraries, and framework support (vLLM, TensorRT-LLM) prioritizes CUDA. MI300X's 5.3 TB/s and 192 GB are excellent on paper, but 10-30% slower in practice due to kernel gaps. The gap narrows with each ROCm release.

- "What emerging hardware is most promising for inference?" — In-memory compute (10-100x efficiency but low precision), photonic (speed-of-light latency, prototype stage), and analog (theoretical best efficiency, noise-limited). None are production-ready for LLMs. Near-term: B200 (8 TB/s, FP4) and H200 NVL (high-memory density) will dominate.

**What they look for:**

- Deep understanding of memory bandwidth vs FLOPS tradeoffs
- Practical deployment experience (knowing costs per token, real throughput numbers)
- Ability to match hardware selection to workload characteristics
- Knowledge of the ecosystem beyond NVIDIA

## Common Mistakes

- **Assuming training benchmarks predict inference performance.** H100 and MI300X trade blows in training; H200 is 40% faster than H100 at inference because bandwidth is the only thing that matters for decode.
- **Ignoring KV-cache memory in capacity planning.** A 70B model at FP8 is ~70 GB. With 32K context and batch 64, KV-cache adds another ~50 GB. You need H200/B200, not H100, for long-context + high-throughput.
- **Using on-prem for bursty workloads.** If your QPS varies 10x between peak and off-peak, on-prem forces you to provision for peak = paying for idle hardware. Cloud with elastic scaling is cheaper.
- **Thinking "more FLOPS = faster inference."** This is the most common interview mistake. Inference decode doesn't use the FLOPS. It's bandwidth-bound. Always calculate time = weights_bytes / bandwidth first.
- **Ignoring software maturity in hardware selection.** The best hardware is useless if the framework doesn't support it. NVIDIA + CUDA gets first-class support in every framework. AMD, Intel, and AWS chips are always 6-18 months behind on new model architectures.

## Connections

- **[GPU Infrastructure](../../ml-system-design/infrastructure/gpu-infrastructure.md)**: Understanding GPU memory hierarchy (HBM, SRAM, L2) and interconnect (NVLink, PCIe) is essential for hardware selection. H200's HBM3e and B200's improved interconnects directly impact inference performance.
- **[Serving Frameworks](serving-frameworks.md)**: Frameworks (vLLM, TGI, TensorRT-LLM) abstract hardware differences, but optimal configuration depends on understanding the hardware. TensorRT-LLM is NVIDIA-only; vLLM supports AMD and CPU; Inferentia requires its own Neuron runtime.
- **[Cost Optimization](cost-optimization.md)**: Hardware selection is the primary driver of cost/token. The Fast 3/4 Rule: the most expensive GPU per hour often gives the lowest cost per token due to higher throughput from better memory bandwidth.
- **[Quantization](quantization.md)**: Quantization changes the bandwidth equation. FP8 halves the weight transfer vs FP16. INT4 quarters it. This can shift a workload from memory-bound toward compute-bound, changing the optimal hardware.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is LLM inference memory-bandwidth-bound rather than compute-bound during autoregressive decoding?", "options": ["The attention mechanism uses O(N²) memory which creates a memory bottleneck", "Each decode step loads the full weight matrix from HBM but performs only a single vector-matrix multiply, giving arithmetic intensity of ~1-2 FLOP/byte", "GPU tensor cores are disabled during inference mode", "Autoregressive decoding requires synchronizing across all GPU threads, introducing memory stalls"], "correct": 1, "explanation": "In decode mode, each step processes a single token vector against the full weight matrix. Every byte of weight is loaded exactly once and used for one multiply-add. With arithmetic intensity of ~1-2 FLOP/byte, performance is limited by memory bandwidth (how fast weights can be streamed from HBM), not by how many FLOPS the GPU can perform."}, {"question": "An H200 has 141 GB HBM3e at 4.8 TB/s. How does this translate to faster inference over H100 (80 GB, 3.35 TB/s)?", "options": ["H200 has 2x more tensor cores for faster matmul operations", "The higher memory bandwidth (4.8 vs 3.35 TB/s) means weights stream from HBM to compute units 40% faster, directly reducing time-per-token", "H200 supports INT4 quantization natively while H100 does not", "H200 uses PCIe 5.0 while H100 uses PCIe 4.0, doubling model loading speed"], "correct": 1, "explanation": "The H200 uses the same compute die as H100 but replaces HBM3 with HBM3e memory. Since inference is bandwidth-bound, the 43% higher bandwidth (4.8 vs 3.35 TB/s) directly translates to ~40% higher tokens/second for memory-bound decode operations."}, {"question": "When would Groq LPU be a better choice than NVIDIA H200 for LLM inference?", "options": ["When cost per token is the only optimization metric and workload is bulk throughput", "When deploying models larger than 200B parameters that require multi-node parallelism", "When latency is critical (real-time voice, coding autocomplete) and sub-ms TTFT with deterministic >460 tok/s is required", "When using Hugging Face Transformers without modification"], "correct": 2, "explanation": "Groq LPU uses SRAM-only with deterministic compile-time scheduling, delivering >460 tok/s on 109B models with sub-1ms TTFT — unmatched for latency-critical applications. However, SRAM is expensive per byte, making LPU cost-inefficient for bulk non-latency-sensitive throughput."}, {"question": "What happens to a deployment if you provision H100s for a 70B model at FP16 with 32K context and batch size 64, ignoring KV-cache memory?", "options": ["The deployment works fine since model weights (140 GB FP16) fit across 2 H100s", "KV-cache for batch 64 × 32K context adds ~50+ GB, exceeding H100 memory budget and causing OOM errors or severe performance degradation from cache eviction", "The KV-cache is stored on CPU RAM automatically, so it doesn&#39;t affect GPU memory", "H100s automatically compress KV-cache to INT4 to fit within memory"], "correct": 1, "explanation": "A 70B model at FP16 needs 140 GB for weights alone (needs 2 GPUs). Each sequence&#39;s KV-cache is ~1.3 GB for 32K context × 80 layers × 8 KV heads. With batch 64, KV-cache totals ~83 GB. Total: 140 GB weights + 83 GB KV-cache = 223 GB, far exceeding 2 × H100 (160 GB). You need H200 (141 GB per GPU) or B200 at minimum."}, {"question": "What is the primary bottleneck preventing AMD MI300X from matching H200 inference performance despite better specs (192 GB, 5.3 TB/s vs 141 GB, 4.8 TB/s)?", "options": ["MI300X uses HBM2e instead of HBM3e, which has higher latency per access", "ROCm software ecosystem lags behind CUDA in kernel optimization maturity, and major frameworks (vLLM, TensorRT-LLM) prioritize CUDA-first development", "AMD GPUs lack tensor cores for matrix multiplication", "MI300X requires liquid cooling while H200 uses air cooling, limiting deployment density"], "correct": 1, "explanation": "MI300X has superior hardware specs, but ROCm has fewer optimized inference kernels compared to CUDA/cuBLAS. Frameworks like vLLM and TensorRT-LLM ship CUDA-optimized code paths first; ROCm support follows later with less optimization. The software gap typically causes 10-30% lower throughput on MI300X vs H200 for the same model."}]'></div>

## Sources

- NVIDIA H100/H200/B200 whitepapers and GTC presentations (2023-2025)
- Groq LPU architecture paper: "A Software-Defined Tensor Streaming Multiprocessor" (ISCA 2024)
- AMD MI300X Instinct specifications and benchmarks
- Google TPU v6 (Trillium) announcement, Google Cloud Next 2025
- AWS Neuron SDK documentation for Inferentia/Trainium
- Intel Gaudi 3 product brief and MLPerf inference results
- Cerebras CS-3 WSE specifications
- Roofline model: Williams, Waterman, Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures" (CACM 2009)
- MLPerf Inference v5.0 and v5.1 results
- SemiAnalysis, "The AI Inference Chip Market" (2025)

<div class="flashcard-deck" data-deck-id="inference-hardware-landscape" data-cards='[
  {"front": "What is the fundamental difference between training and inference bottlenecks?", "back": "Training is FLOPS-bound. Inference is memory-bandwidth-bound, dominated by moving weights and KV cache from HBM to compute units, not by matmul arithmetic."},
  {"front": "What is the key metric for comparing inference hardware?", "back": "Tokens/second/dollar. Raw bandwidth (HBM speed) is the primary spec that matters for inference performance."},
  {"front": "How does H200 improve over H100 for inference?", "back": "H200 uses the same compute die but replaces HBM3 with HBM3e (4.8 vs 3.35 TB/s). The 43% higher bandwidth directly translates to ~40% more tokens/second."},
  {"front": "When would Groq LPU be a better choice than NVIDIA GPUs?", "back": "For latency-critical applications (real-time voice, coding autocomplete) requiring sub-ms TTFT with deterministic >460 tok/s. Not cost-effective for bulk throughput."},
  {"front": "What is the primary bottleneck preventing AMD MI300X from matching H200?", "back": "ROCm software ecosystem lags behind CUDA in optimized inference kernels. Frameworks like vLLM and TensorRT-LLM prioritize CUDA-first, causing 10-30% lower throughput on MI300X."},
  {"front": "What hardware decision framework should you use?", "back": "Model size + latency SLO + budget determines hardware. Sub-7B: on-prem CPU with quantization works. 70B+: NVIDIA datacenter GPUs or custom ASIC at scale."}
]'></div>

