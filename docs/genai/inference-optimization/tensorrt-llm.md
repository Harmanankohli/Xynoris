---
title: "TensorRT-LLM"
tags:
  - inference-optimization
  - serving
  - NVIDIA
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# TensorRT-LLM

TensorRT-LLM optimization, FP8 inference, Blackwell architecture optimizations, and NVIDIA inference stack internals.

## TL;DR

TensorRT-LLM is NVIDIA's high-performance LLM serving engine that compiles model graphs into optimized CUDA kernels. It achieves the highest throughput on NVIDIA hardware by fusing operations (LayerNorm + residual, QKV projection), using native FP8 on Hopper/Blackwell, and applying graph-level optimizations that no framework can match without NVIDIA's intimate hardware knowledge. The trade-off: you must build a model-specific engine (30+ minutes), changes require re-optimization, and it only runs on NVIDIA GPUs. For maximum throughput on dedicated NVIDIA clusters, TensorRT-LLM is the benchmark.

## Intuition

If vLLM is a reliable sedan that runs on any road, TensorRT-LLM is a Formula 1 car tuned for a specific track. The engine is built from hand-optimized parts that only work on that track — but on that track, nothing is faster.

Building the engine is like having a master craftsman examine your blueprint and custom-forge every component. The resulting engine has no wasted metal, no superfluous parts. But if you change the blueprints (swap model versions), the craftsman needs another 30 minutes to forge new parts.

FP8 on Hopper/Blackwell is the equivalent of moving from standard fuel to rocket fuel. The GPU has native hardware units that operate on 8-bit floating point, doubling throughput per watt compared to FP16. TensorRT-LLM is the only serving framework that fully exploits this.

## How It Works

### Graph Optimization Pipeline

TensorRT-LLM applies a multi-stage optimization pipeline when building the engine:

1. **Graph capture**: Import the model from HuggingFace, NVIDIA NeMo, or JAX.
2. **Operator fusion**: Combine adjacent operations (e.g., `LayerNorm + residual add + activation`) into a single fused kernel.
3. **Kernel auto-tuning**: Benchmark multiple kernel implementations for each layer and select the fastest for your specific GPU.
4. **Memory planning**: Allocate all GPU memory up-front, eliminating runtime allocation overhead.
5. **Weight quantization**: Convert weights to FP8, INT8, or INT4 with per-tensor or per-channel scaling.
6. **Engine serialization**: Write the optimized engine to disk for production deployment.

```mermaid
graph LR
    A[HuggingFace Model] --> B[Graph Capture]
    B --> C[Operator Fusion]
    C --> D[Kernel Auto-Tuning]
    D --> E[Memory Planning]
    E --> F[Quantization]
    F --> G[Engine Serialization]
    G --> H[Production Deployment]
    style H fill:#76b900,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### FP8 Inference on Hopper/Blackwell

The H100 (Hopper) and B100/B200 (Blackwell) GPUs have native FP8 tensor core support. TensorRT-LLM uses FP8 for both weights and activations during inference:

- **FP8 weights**: 2x less memory than FP16, enabling larger models on the same GPU.
- **FP8 activations**: 2x fewer bytes to move from HBM to compute, doubling effective memory bandwidth.
- **Per-tensor scaling**: Each tensor has its own scale factor, computed from calibration data.

The key challenge: FP8 has limited dynamic range (~256 values, 3-bit exponent). TensorRT-LLM handles this via **per-tensor dynamic scaling** — the scale factor is computed from the activation statistics during inference, not statically from calibration data.

### Blackwell Optimizations

Blackwell (B200) introduces several enhancements that TensorRT-LLM exploits:

- **Second-gen FP8**: Improved dynamic range and precision for the FP8 format.
- **NVLink 5**: 1.8 TB/s GPU-to-GPU bandwidth, enabling more efficient tensor parallelism.
- **Transformer Engine improvements**: Automated FP8 precision management without manual intervention.
- **FP4 support**: Experimental support for 4-bit floating point, potentially 4x memory reduction over FP16.

## Key Equations

1. **Throughput with FP8 vs FP16** — memory bandwidth bound regime:

$$\text{Speedup}_{\text{FP8}} = \frac{\text{bytes}_{\text{FP16}}}{\text{bytes}_{\text{FP8}}} = \frac{2}{1} = 2\times$$


   In the memory-bandwidth-bound regime (typical for LLM decode), halving the bytes per element doubles effective throughput. Real-world speedup is 1.6–1.9x due to compute-bound operations not benefiting.

   | Symbol | Meaning |
   |---|---|
   | $\text{bytes}_{\text{FP16}}$ | 2 bytes per parameter (FP16) |
   | $\text{bytes}_{\text{FP8}}$ | 1 byte per parameter (FP8) |

   **Mini-example:** Llama-70B at FP16 needs ~140GB of VRAM (weights only). FP8 halves this to ~70GB, fitting on a single H100 (80GB). With FP16, you need 2 GPUs; with FP8, 1 GPU — cutting GPU cost in half.

   ???+ eli5 "🧸 Explain Like I'm 5"
       Imagine you're moving a library of books from one shelf to another. Each book in FP16 is like a thick encyclopedia. Each book in FP8 is like a thin pamphlet. They both say the same thing — the pamphlets just use shorter words. You can carry twice as many pamphlets per trip. Moving half the number of trips means you finish the job almost twice as fast.

2. **TensorRT-LLM engine build time**:

$$T_{\text{build}} = \sum_{l=1}^{L} \left( T_{\text{profile}}(l) + \max_{k \in \text{kernels}(l)} T_{\text{bench}}(k) \right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


   Each layer is profiled, and its slowest kernel benchmark determines the total build time. For Llama-70B (80 layers), build times range from 20-60 minutes depending on optimization level.

3. **Transformer Engine FP8 scaling**:

$$x_{\text{FP8}} = \text{clamp}\left(\frac{x}{\text{SF}}, \text{FP8 MAX}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


   The scale factor SF is computed as $\text{SF} = \frac{\max(|x|)}{\text{FP8 MAX}}$, dynamically per tensor. Blackwell's Transformer Engine computes SF in hardware without host round-trips.

## Code Implementation

### Building a TensorRT-LLM Engine (Conceptual)

```python
# This is a simplified illustration. Real TRT-LLM uses C++ or the trtllm-build CLI.
import subprocess
import json

def build_trtllm_engine(
    model_path: str,
    model_type: str = "llama",
    dtype: str = "float16",
    quant_type: str = "fp8",
    max_batch_size: int = 64,
    max_input_len: int = 4096,
    max_output_len: int = 1024,
    tp_size: int = 8,
    pp_size: int = 1,
):
    """
    Build a TensorRT-LLM engine from a HuggingFace model.

    Equivalent shell command:
    trtllm-build --model_path /path/to/model \\
                 --model_type llama \\
                 --dtype float16 \\
                 --quant_type fp8 \\
                 --max_batch_size 64 \\
                 --max_input_len 4096 \\
                 --max_output_len 1024 \\
                 --tp_size 8 \\
                 --pp_size 1 \\
                 --output_dir /path/to/engine
    """
    config = {
        "builder_config": {
            "name": model_type,
            "precision": dtype,
            "quantization": {
                "type": quant_type.upper(),
                "calibrator": "MAX_PER_TOKEN",
            },
            "max_batch_size": max_batch_size,
            "max_input_len": max_input_len,
            "max_output_len": max_output_len,
            "tensor_parallel": tp_size,
            "pipeline_parallel": pp_size,
        },
        "plugins": [
            {"name": "fp8_attention", "enable": quant_type == "fp8"},
            {"name": "gemm_swizzle", "enable": True},
        ],
    }

    # In practice, save config.json and run trtllm-build CLI
    config_path = "/tmp/trtllm_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"Engine config written to {config_path}")
    print(f"Estimated build time: ~30-45 minutes for Llama-70B")
    print(f"Output: /path/to/engine/trtllm_engine.engine")

    return config
```

### FP8 Calibration Simulation

```python
import numpy as np

class FP8Calibrator:
    """Simulate FP8 per-tensor calibration."""
    def __init__(self, fp8_max: float = 448.0):
        self.fp8_max = fp8_max

    def calibrate(self, tensor: np.ndarray) -> tuple[np.ndarray, float]:
        # Find scale factor from max absolute value
        abs_max = np.max(np.abs(tensor))
        scale_factor = abs_max / self.fp8_max

        # Quantize
        quantized = np.clip(
            np.round(tensor / scale_factor),
            -self.fp8_max, self.fp8_max
        ).astype(np.int8)

        # Dequantize for verification
        dequantized = quantized.astype(np.float32) * scale_factor

        # Compute quantization error
        mse = np.mean((tensor - dequantized) ** 2)
        snr = 10 * np.log10(np.var(tensor) / mse)

        return dequantized, snr

# Simulate FP8 vs FP16 for a layer's weights
np.random.seed(42)
weights_fp16 = np.random.randn(4096, 4096).astype(np.float32)

calibrator = FP8Calibrator()
weights_fp8, snr = calibrator.calibrate(weights_fp16)

print(f"FP16 weights: {weights_fp16.nbytes / 1e6:.1f} MB")
print(f"FP8 equivalent: {weights_fp16.nbytes / 2 / 1e6:.1f} MB")
print(f"Quantization SNR: {snr:.2f} dB")
print(f"Memory saved: {weights_fp16.nbytes / 2 / 1e6:.1f} MB "
      f"(50% reduction)")
```

## Interview Angle

TensorRT-LLM interviews test your understanding of the NVIDIA inference stack, quantization, and the build-vs-runtime trade-offs in production serving.

!!! info "What Interviewers Want to Hear"
    - **FP8 vs FP16 vs INT8** — FP8 is the sweet spot for LLM inference because it preserves more dynamic range than INT8 while matching its memory footprint. The native tensor core support makes it faster than INT8 on Hopper+.
    - **Engine build vs runtime** — The engine build is expensive (30-60 min) but the runtime just loads and runs. This is a deployment vs. serving trade-off.
    - **Kernel fusion patterns** — Fusing LayerNorm + residual saves a kernel launch and a memory round-trip. QKV projection fusion reduces global memory reads.
    - **When to choose TRT-LLM** — Dedicated NVIDIA clusters, maximum throughput needed, model changes infrequently.

**Common question phrasings:**

- "How would you deploy Llama-70B on 8xH100 for maximum throughput?"
- "What are the trade-offs between FP8 and INT4 quantization?"
- "Why can't vLLM achieve the same throughput as TensorRT-LLM on NVIDIA GPUs?"
- "How does the engine build process work and how long does it take?"

## Common Follow-Up Questions

- **Q: How does TensorRT-LLM compare to vLLM for online serving?**
  A: TensorRT-LLM typically achieves 20-40% higher throughput on the same NVIDIA hardware but requires engine building and is NVIDIA-only. vLLM offers faster deployment, multi-hardware support, and easier iteration. For latency-sensitive online serving, vLLM's flexibility often wins; for throughput-maximized batch serving, TRT-LLM wins.

- **Q: Can you use TensorRT-LLM with AMD GPUs?**
  A: No. TensorRT-LLM is NVIDIA-only, using CUDA, cuBLAS, cuDNN, and TensorRT. For AMD GPUs, use vLLM (ROCm) or SGLang.

- **Q: How often do you need to rebuild the engine?**
  A: Whenever the model weights, quantization format, or engine configuration changes. A model update (new fine-tune) requires a rebuild. The engine build time is a key operational consideration.

- **Q: What is the FP8 calibration process?**
  A: You run a representative set of prompts through the model, collect activation statistics per tensor, and compute scale factors that maximize the dynamic range utilization. Poor calibration (e.g., calibration data that doesn't match production distribution) causes quality degradation.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Treating FP8 as lossless. FP8 introduces quantization error. For most tasks the loss is 0-0.5% on accuracy benchmarks, but for sensitive applications (medical, legal), validate thoroughly.
    - **Mistake:** Assuming engine build is a one-time cost you can amortize. Each model update, quantization change, or configuration tweak requires a new build.
    - **Mistake:** Not using `--max_batch_size` and `--max_input_len` carefully. Setting them too large increases engine build time and GPU memory reservation; too small and you can't handle production requests.
    - **Mistake:** Thinking TensorRT-LLM is just vLLM with a switch. They are fundamentally different engines — TRT-LLM is a graph compiler, vLLM is a runtime scheduler with CUDA kernels.

## Connections

- **[vLLM Internals](vllm-internals.md)**: The main alternative — compare graph compilation vs. runtime scheduling.
- **[Quantization](../inference-optimization/quantization.md)**: FP8 is the latest quantization frontier for LLM inference.
- **[Serving Frameworks](serving-frameworks.md)**: TRT-LLM positioning against vLLM, TGI, SGLang.
- **[Model Parallelism](model-parallelism.md)**: Tensor parallelism and pipeline parallelism are first-class features in TRT-LLM engine building.
- **[Inference Hardware Landscape](inference-hardware-landscape.md)**: How Hopper and Blackwell enable FP8 inference.

## Knowledge Check

<div class="quiz" data-questions='[
  {"question": "Why does FP8 provide nearly 2x throughput improvement over FP16 in LLM inference on H100 GPUs?", "options": ["FP8 uses half the memory bandwidth per element, and LLM decode is typically memory-bandwidth-bound", "FP8 tensor cores are twice as fast as FP16 tensor cores at the same power", "FP8 reduces the number of transformer layers needed", "FP8 models have half the parameters of FP16 models"], "correct": 0, "explanation": "LLM inference (especially decode) is memory-bandwidth-bound — the time to read weights from HBM to compute units dominates. FP8 halves the bytes per weight, so twice as many weights can be read per second. While FP8 tensor cores also offer higher throughput, the primary gain comes from the memory bandwidth reduction."},
  {"question": "What is the main operational cost of using TensorRT-LLM compared to vLLM?", "options": ["Higher GPU rental cost", "The 30-60 minute engine build time required whenever the model or configuration changes", "Slower inference on non-NVIDIA hardware", "Monthly licensing fees"], "correct": 1, "explanation": "TensorRT-LLM requires a model-specific engine build that profiles and optimizes kernels for the exact model, GPU, and configuration. This takes 30-60 minutes for large models. Any change (model weights, quantization format, batch size, sequence length) requires a rebuild. This makes iteration slower compared to vLLM&#39;s one-step deployment."},
  {"question": "How does TensorRT-LLM achieve higher throughput than vLLM on the same NVIDIA GPU?", "options": ["It uses a completely different attention mechanism", "It applies graph-level operator fusion (e.g., combining LayerNorm + residual into one kernel) and kernel auto-tuning that selects the fastest CUDA implementation per layer", "It compresses activations to INT2 during decode", "It runs multiple model replicas on the same GPU"], "correct": 1, "explanation": "TensorRT-LLM builds a fused computation graph where adjacent operations are combined into single kernels, reducing kernel launch overhead and memory round-trips. The auto-tuning step benchmarks multiple kernel implementations for each layer and selects the fastest for the specific GPU. These optimizations are possible because TRT-LLM knows the exact model architecture at build time."},
  {"question": "What FP8 capability does Blackwell (B200) add over Hopper (H100) for LLM inference?", "options": ["FP4 support and second-gen FP8 with improved dynamic range, plus in-hardware Transformer Engine scale factor computation", "FP2 support for 8x memory reduction", "Backward compatibility with FP32 only", "No changes — Blackwell uses the same FP8 implementation as Hopper"], "correct": 0, "explanation": "Blackwell introduces second-generation FP8 with better dynamic range and precision. It also adds native FP4 support (potentially 4x memory reduction over FP16) and in-hardware Transformer Engine that automatically manages FP8 precision without host intervention. NVLink 5 at 1.8 TB/s further improves multi-GPU communication for tensor parallelism."},
  {"question": "When would you choose vLLM over TensorRT-LLM despite lower throughput?", "options": ["When deploying on AMD GPUs or multi-vendor hardware, when you need rapid model iteration, or when the operational complexity of engine building outweighs throughput gains", "Never — TensorRT-LLM is always the better choice", "Only for models smaller than 7B parameters", "When you need INT8 quantization instead of FP8"], "correct": 0, "explanation": "vLLM wins on flexibility: it supports AMD GPUs, CPUs, and multiple quantization formats without engine building. You can swap models in seconds instead of waiting 30-60 minutes for a new engine. For rapid prototyping, multi-hardware deployments, or teams without dedicated NVIDIA infrastructure, vLLM&#39;s ease of use outweighs TRT-LLM&#39;s throughput advantage."}
]'></div>

<div class="flashcard-deck" data-deck-id="tensorrt-llm" data-cards='[
  {"front": "What is TensorRT-LLM&#39;s key optimization technique?", "back": "Graph-level operator fusion combined with kernel auto-tuning. Adjacent ops (LayerNorm + residual, QKV projection) are fused into single kernels."},
  {"front": "Why does FP8 nearly 2x throughput on H100?", "back": "LLM decode is memory-bandwidth-bound. FP8 halves bytes per weight, doubling effective bandwidth. Speedup is ~1.6-1.9x in practice."},
  {"front": "What is the main operational cost of TRT-LLM?", "back": "30-60 minute engine build per model/config change. Any model update requires re-optimization."},
  {"front": "What does Blackwell add for inference?", "back": "Second-gen FP8, native FP4 support, in-hardware Transformer Engine, and NVLink 5 at 1.8 TB/s."},
  {"front": "When should you choose vLLM over TRT-LLM?", "back": "Multi-vendor hardware, rapid model iteration, or when engine build complexity outweighs throughput gains."}
]'></div>

## References

- [TensorRT-LLM Documentation](https://nvidia.github.io/TensorRT-LLM/) — NVIDIA
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) — Micikevicius et al., 2022
- [NVIDIA H100 Tensor Core GPU Architecture](https://resources.nvidia.com/en-us-tensor-core) — NVIDIA whitepaper
- [Blackwell GPU Architecture](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/) — NVIDIA

