---
title: Quantization
tags: [quantization, inference, optimization, INT8, INT4, GPTQ, AWQ, SmoothQuant]
last_reviewed: 2026-07
---

# Quantization

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [KV-Cache](../llm-internals/kv-cache.md)
    - [Batch Normalization](../../deep-learning/optimization/batch-normalization.md)

Reducing the numerical precision of model weights and activations to shrink memory footprint and accelerate inference — the single highest-impact optimization for deploying LLMs on consumer and enterprise hardware.

## LLM Quantization

```mermaid
flowchart LR
    Model["FP16 Model"] --> PTQ["Post-Training"]
    Model --> QAT["Quant-Aware Train"]
    PTQ --> GPTQ["GPTQ<br/>Weight-only"]
    PTQ --> AWQ["AWQ<br/>Activation-aware"]
    PTQ --> Smooth["SmoothQuant<br/>W8A8"]
    QAT --> LLM_QAT["LLM-QAT<br/>Best accuracy"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Quantization maps high-precision floating-point values (FP32/FP16/BF16) to lower-precision representations (INT8, INT4, FP8) using a scale factor and zero-point. **Post-Training Quantization (PTQ)** calibrates on a small dataset after training; **Quantization-Aware Training (QAT)** simulates quantization during training. For LLMs, **GPTQ** (layer-wise PTQ with Hessian-based rounding) and **AWQ** (activation-aware weight quantization) are the dominant INT4 methods. **SmoothQuant** migrates quantization difficulty from activations to weights for INT8 inference. Quality loss is minimal at INT8, noticeable-but-acceptable at INT4 for most tasks, and FP8 (on H100+) offers near-FP16 quality at INT8-like speed.

## Intuition

Think of quantization like compressing an image from RAW (32-bit) to JPEG (8-bit). A RAW photo captures every subtle gradient, but the file is huge. A well-compressed JPEG looks identical to the naked eye at 1/4 the size. Push compression too far (like 2-bit), and you see artifacts. The art is finding the compression level where the output is indistinguishable from the original for your use case.

For LLMs, most weight values cluster in a narrow range around zero. A 70B-parameter model stored in FP16 needs ~140 GB. At INT4, it needs ~35 GB — fitting on a single A100-80GB or even a high-end consumer GPU. The key insight: not all weights contribute equally to output quality. Some channels carry critical signal; others are noise. Smart quantization methods (GPTQ, AWQ) protect the important channels.

## How It Works

### Quantization Fundamentals

**Uniform quantization** maps a continuous range $[x_{\min}, x_{\max}]$ to discrete integers.

$$x_q = \text{round}\left(\frac{x}{s}\right) + z$$


where $s$ is the **scale factor** and $z$ is the **zero-point**:

$$s = \frac{x_{\max} - x_{\min}}{2^b - 1}, \quad z = \text{round}\left(-\frac{x_{\min}}{s}\right)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The core idea is to map a continuous range onto a small set of integer marks using a scale and offset. Picture a ruler marked only at whole numbers, yet you must measure something precise. The scale factor says how many real units each mark covers, and the zero-point lines the ruler's zero up with the smallest value you expect. Divide a weight by the scale, round to the nearest mark, and you have compressed it from a high-precision float into a small integer — like turning a detailed sketch into a pixelated icon that still reads correctly from afar.

**Dequantization** reverses the process.

$$\hat{x} = s \cdot (x_q - z)$$


The choice of precision level affects both memory usage and output quality.

### Precision Levels

| Precision | Bits | Range | Memory (70B) | Use Case |
|-----------|------|-------|--------------|----------|
| FP32 | 32 | ±3.4e38 | ~280 GB | Training (rarely used now) |
| BF16 | 16 | ±3.4e38 | ~140 GB | Training standard |
| FP16 | 16 | ±65504 | ~140 GB | Inference baseline |
| FP8 (E4M3) | 8 | ±448 | ~70 GB | H100+ inference |
| INT8 | 8 | [-128, 127] | ~70 GB | PTQ inference |
| INT4 | 4 | [-8, 7] | ~35 GB | Aggressive compression |
| INT3 | 3 | [-4, 3] | ~26 GB | Extreme, quality degrades |
| INT2 | 2 | [-2, 1] | ~18 GB | Research only |

### PTQ vs QAT

```mermaid
graph LR
    A[Pretrained Model] --> B{Quantization Approach}
    B -->|PTQ| C[Calibrate on<br/>small dataset]
    B -->|QAT| D[Simulate quantization<br/>during fine-tuning]
    C --> E[Quantized Model]
    D --> E
    E --> F[Inference]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Post-Training Quantization (PTQ):**
- No retraining needed — apply after training
- Calibrate using ~128-1024 representative samples
- Compute optimal scale/zero-point per channel or tensor
- Fast (minutes to hours) but may lose accuracy at very low bit-widths

**Quantization-Aware Training (QAT):**
- Simulate quantization during forward pass using fake-quantize nodes
- Backpropagate through the straight-through estimator (STE)
- Model learns to compensate for quantization error
- Better accuracy at extreme compression but requires training data and compute

### GPTQ (Post-Training, Layer-wise)

GPTQ quantizes weights column-by-column using Hessian information to minimize reconstruction error:

1. Process one layer at a time (isolating error propagation)
2. For each column, compute the Hessian $H = 2X^TX$ from calibration data
3. Greedily quantize columns, then update remaining columns to compensate:
   - Quantize column $i$: $\hat{W}_i = \text{quant}(W_i)$
   - Error: $\delta_i = W_i - \hat{W}_i$
   - Distribute error: $W_{j>i} \leftarrow W_{j>i} - \frac{\delta_i}{[H^{-1}]_{ii}} \cdot H^{-1}_{ij}$
4. This is optimal in the least-squares sense per layer

GPTQ achieves near-FP16 quality at INT4 with ~100 calibration samples. It's the standard for 4-bit GPU inference.

### AWQ (Activation-Aware Weight Quantization)

AWQ observes that ~1% of weight channels are disproportionately important because they correspond to large-magnitude activations. Protecting these "salient" channels preserves quality:

1. Run calibration data, measure per-channel activation magnitude: $s_j = |X_j|$
2. Apply per-channel scaling: $W' = W \cdot \text{diag}(s)^{-\alpha}$, $X' = X \cdot \text{diag}(s)^{\alpha}$
3. This redistributes quantization difficulty — large-activation channels get more precision headroom
4. Quantize the scaled weights $W'$ to INT4
5. At inference, fuse the scaling into the weight (zero overhead)

AWQ is faster than GPTQ (no layer-wise error compensation) and often matches or exceeds GPTQ quality.

### SmoothQuant

SmoothQuant tackles a fundamental problem: activations have outlier channels (values 100x larger than others), making activation quantization destructive. The solution — migrate quantization difficulty from activations to weights:

$$Y = (X \cdot \text{diag}(s)^{-1}) \cdot (\text{diag}(s) \cdot W) = \hat{X} \cdot \hat{W}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is to move the hard part of quantization from the spiky activations onto the smoother weights. Imagine some students speaking at normal volume while a few shout 100× louder; a microphone set for average volume distorts the shouters. SmoothQuant hands everyone a per-channel volume knob: it turns down the loud activation channels and turns up the corresponding weight channels by the same factor — so the overall product is unchanged, but both sides now sit in a comfortable range that the quantizer can record cleanly.

The smoothing factor $s$ is chosen so that $\hat{X}$ and $\hat{W}$ have similar per-channel variance, making both easier to quantize. Result: W8A8 (8-bit weights AND activations) with minimal quality loss.

### FP8 on H100+

FP8 (E4M3 for forward, E5M2 for backward) provides:
- 8-bit storage with floating-point distribution (better for outliers than INT8)
- Native hardware support on H100/B100 (no software emulation)
- Near-FP16 quality for inference, comparable training results with minor tuning
- E4M3: range ±448, precision ~0.06 (good for weights/activations)
- E5M2: range ±57344, precision ~0.5 (good for gradients)

### GGUF (CPU/Edge Format)

GGUF (successor to GGML) is the dominant format for running LLMs on CPUs and edge devices:
- Supports Q2_K through Q8_0 quantization levels
- Mixed-precision within a model (some layers at higher precision)
- K-quant variants use importance-based per-block scaling
- Runs on CPU (AVX2/ARM NEON) with optional GPU offload
- Used by llama.cpp, Ollama, and most local inference tools

## Key Equations

**Quantization scale (symmetric):** For symmetric ranges centered on zero, the scale is the maximum absolute value divided by the number of positive integer levels:

$$s = \frac{\max(|x|)}{2^{b-1} - 1}$$

**Quantization scale (asymmetric):** For asymmetric ranges, the scale spans the full min-to-max interval across $2^b - 1$ levels, and a zero-point offset aligns the integer zero with the actual minimum:

$$s = \frac{x_{\max} - x_{\min}}{2^b - 1}, \quad z = \text{round}\left(-\frac{x_{\min}}{s}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Quantization maps a floating-point weight to a small integer. The scale s is the ruler:
    divide the value range by the number of integer slots (2^(b-1)-1 for symmetric, 2^b-1 for
    asymmetric) to get the size of each slot. For symmetric INT8 (b=8), 127 levels cover each
    side of zero, so s = max(|x|)/127. For asymmetric ranges (e.g. activations after ReLU that
    are all non-negative), you also need a zero-point z to shift the integer grid so integer 0
    aligns with the actual minimum. Both formulas aim to pack the most important values into the
    available bits with the smallest possible rounding error.



**Mean Squared Error from quantization:** The expected squared difference between the original and reconstructed value equals $s^2/12$ — the variance of a uniform distribution over one quantization step:

$$\text{MSE} = \mathbb{E}\left[(x - \hat{x})^2\right] = \frac{s^2}{12}$$


This shows MSE grows quadratically with scale — wider ranges mean more error, which is why per-channel quantization (narrower ranges) outperforms per-tensor.

**Signal-to-Quantization-Noise Ratio (SQNR):**

$$\text{SQNR} = 10 \log_{10}\left(\frac{\mathbb{E}[x^2]}{\mathbb{E}[(x - \hat{x})^2]}\right) \approx 6.02b + 1.76 \text{ dB}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The idea is that more bits mean a cleaner signal above the quantization hiss. Think of a radio: **SQNR** is the signal strength above the static. Each extra bit of precision adds about **6 dB** of clarity, so dropping from 16-bit to 8-bit loses roughly **48 dB**. That sounds like a lot, but neural-net weights are robust — the hiss is so quiet that you usually can't hear the difference in practice.

Each bit adds ~6 dB — going from FP16 (16 bits) to INT8 (8 bits) costs ~48 dB of SQNR, but perceptual impact on LLM output is often negligible.

**GPTQ objective (per layer):** GPTQ chooses quantized weights $\hat{W}$ to minimize how much the layer's output changes — the difference between the original output $WX$ and the quantized output $\hat{W}X$ measured in squared Euclidean distance:

$$\min_{\hat{W}} \|WX - \hat{W}X\|_2^2$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


The GPTQ objective minimizes the layer-wise output error after quantization.

<div class="equation-explorer" data-fn="6.02*x+1.76" data-label="SQNR (dB) ≈ 6.02b + 1.76 — each extra bit adds ~6 dB of signal quality" data-xmin="2" data-xmax="16" data-ymin="10" data-ymax="100"></div>

## Code Implementation

```python
# --- INT8 Dynamic Quantization (PyTorch) ---
import torch

model_fp16 = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3-8B", torch_dtype=torch.float16)

# Dynamic quantization: scales computed at runtime per batch
model_int8 = torch.quantization.quantize_dynamic(
    model_fp16,
    {torch.nn.Linear},  # quantize only linear layers
    dtype=torch.qint8
)
# ~50% memory reduction, minimal code change

# --- GPTQ (via AutoGPTQ) ---
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

quantize_config = BaseQuantizeConfig(
    bits=4,
    group_size=128,      # quantize 128 weights together
    damp_percent=0.01,   # Hessian regularization
    desc_act=True,       # sort by activation magnitude
)

model = AutoGPTQForCausalLM.from_pretrained(
    "meta-llama/Llama-3-8B", quantize_config
)
model.quantize(calibration_dataset)  # pass ~128 examples
model.save_quantized("./llama3-8b-gptq-4bit")

# --- AWQ (via AutoAWQ) ---
from awq import AutoAWQForCausalLM

model = AutoAWQForCausalLM.from_pretrained("meta-llama/Llama-3-8B")
model.quantize(
    tokenizer,
    quant_config={"zero_point": True, "q_group_size": 128, "w_bit": 4}
)
model.save_quantized("./llama3-8b-awq-4bit")

# --- Loading GGUF with llama.cpp ---
# pip install llama-cpp-python
from llama_cpp import Llama

llm = Llama(
    model_path="./llama3-8b-Q4_K_M.gguf",
    n_ctx=4096,
    n_gpu_layers=-1,  # offload all layers to GPU
)
output = llm("Explain quantization:", max_tokens=256)
```

## Interview Angle

**What interviewers ask:**
- "Walk me through the tradeoffs between INT8 and INT4 quantization" — INT8 is nearly lossless for inference, INT4 saves 50% more memory with acceptable quality loss for most tasks. INT4 requires smarter methods (GPTQ/AWQ) to maintain quality.
- "What's the difference between GPTQ and AWQ?" — GPTQ uses Hessian-based layer-wise error compensation (slower calibration, excellent quality). AWQ uses activation-aware scaling to protect salient channels (faster, comparable quality). Both target INT4 GPU inference.
- "When would you use QAT over PTQ?" — When you need extreme compression (INT4/INT3) on a model where PTQ loses too much quality, or when you have access to training data and can afford the compute. QAT is standard for production deployments where quality is critical.
- "How does SmoothQuant achieve W8A8?" — By migrating quantization difficulty from activations (which have outliers) to weights using per-channel scaling. The smoothing factor balances the variance between weights and activations.

**What they look for:**
- Understanding of the quantization math (scale, zero-point, symmetric vs asymmetric)
- Practical knowledge of when to use which method
- Awareness of hardware constraints (INT8 on A100 vs FP8 on H100)

## Common Follow-Up Questions

1. **Does quantization affect all layers equally?**

   No. Attention output projections and the first/last layers are typically more sensitive. Some frameworks use mixed precision (higher bits for sensitive layers, lower for others).
2. **What is group-wise quantization?**

   Instead of one scale per tensor or per channel, group-wise uses one scale per $g$ consecutive weights (e.g., $g=128$). This narrows the range per group, reducing quantization error at the cost of storing more scales.
3. **Can you quantize LoRA adapters?**

   Yes. The base model is quantized (e.g., INT4 via GPTQ), and the LoRA adapters remain in FP16. This gives INT4 memory savings with FP16 fine-tuning flexibility. Libraries like PEFT support this natively.
4. **Why not always use the lowest quantization?**

   Diminishing returns and cliff effects. INT4 typically loses 0-2% on benchmarks. INT3 can lose 5-15%. INT2 is catastrophic for most models. The exact cutoff depends on model size — larger models are more robust to quantization.

## Common Mistakes

- **Using per-tensor quantization for LLMs**: Per-channel or group-wise is essential. Per-tensor destroys outlier channels that carry critical information.
- **Quantizing the embedding layer**: Embeddings are large but low-impact — quantize the linear layers first, leave embeddings at higher precision if memory allows.
- **Ignoring calibration data quality**: GPTQ/AWQ need representative calibration data. Using random noise or the wrong domain degrades quality. Use 128-1024 samples from the target distribution.
- **Assuming INT4 is always "good enough"**: For code generation, math reasoning, and instruction following, INT4 can degrade noticeably. Always benchmark on your specific task before deploying.
- **Confusing weight-only quantization with weight+activation quantization**: W4A16 (4-bit weights, 16-bit activations) is common for GPU inference. W8A8 (SmoothQuant) is common for datacenter serving. They solve different problems.

## Connections

- **[GPU Memory Management](gpu-memory-management.md)**: Quantization directly reduces the memory equation terms — understanding GPU memory anatomy shows where the savings come from.
- **[Serving Frameworks](serving-frameworks.md)**: vLLM, TGI, and TensorRT-LLM all support quantized models natively. Framework choice determines which quantization formats are compatible.
- **[Cost Optimization](cost-optimization.md)**: Quantization is the primary lever for fitting larger models on cheaper hardware, directly impacting serving cost.
- **[Model Parallelism](model-parallelism.md)**: Quantization and parallelism are complementary — quantize to fit on fewer GPUs, or use parallelism when quantization alone isn't enough.
- **[Hardware-Aware Optimization](hardware-aware-optimization.md)**: Quantization interacts with hardware-specific optimization — different GPU architectures handle INT4, INT8, and FP8 differently.
- **[Attention Engineering](attention-engineering.md)**: INT8 quantization of attention computation (SageAttention) is specialized for inference, trading precision for throughput on the attention bottleneck.
- **Company interview relevance**: Quantization is a core topic at [Apple](../../company-guides/apple.md) (on-device INT4/INT8 for Neural Engine) and [NVIDIA](../../company-guides/nvidia.md) (FP8 on H100, TensorRT-LLM). See each guide for company-specific quantization interview questions.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between GPTQ and AWQ for INT4 quantization?", "options": ["GPTQ quantizes activations while AWQ quantizes only weights", "GPTQ uses Hessian-based layer-wise error compensation (slower calibration, excellent quality), while AWQ uses activation-aware scaling to protect salient channels (faster, comparable quality)", "GPTQ requires QAT while AWQ is purely post-training", "GPTQ targets INT8 while AWQ targets INT4"], "correct": 1, "explanation": "GPTQ processes weights column-by-column using Hessian information from calibration data to distribute quantization error optimally—slower but precise. AWQ identifies the ~1% of weight channels corresponding to large activations and protects them with per-channel scaling—faster with comparable quality."}, {"question": "Why is per-channel or group-wise quantization essential for LLMs instead of per-tensor quantization?", "options": ["Per-tensor quantization requires more memory for storing scale factors", "Per-tensor quantization destroys outlier channels that carry critical information because all channels share a single scale factor", "Per-channel quantization is faster to compute than per-tensor", "Per-tensor quantization only works for convolutional layers, not linear layers"], "correct": 1, "explanation": "LLM weight channels have vastly different ranges—a few channels may have values 100x larger than others. Per-tensor quantization uses a single scale based on the global max, wasting precision on the narrow-range channels. Per-channel quantization computes a separate scale per channel, preserving the full dynamic range of each."}, {"question": "How does SmoothQuant achieve W8A8 (8-bit weights AND activations)?", "options": ["By training the model from scratch with quantization-aware training", "By migrating quantization difficulty from activations (which have outlier channels) to weights using per-channel scaling with a smoothing factor", "By using FP8 instead of INT8 for both weights and activations", "By applying aggressive pruning before quantization to remove outlier channels"], "correct": 1, "explanation": "Activations have outlier channels with values 100x larger than others, making activation quantization destructive. SmoothQuant applies per-channel scaling Y = (X·diag(s)^-1)·(diag(s)·W), redistributing the quantization difficulty so both X and W have similar per-channel variance and are easier to quantize."}, {"question": "What precision level typically represents the cliff in quality degradation for quantization?", "options": ["INT8 — quality drops significantly below FP16", "INT4 — acceptable for most tasks but can degrade on code and math", "INT3 — can lose 5-15% on benchmarks, beyond acceptable for most production use", "INT2 — still usable for most tasks with minor degradation"], "correct": 2, "explanation": "INT8 is nearly lossless for inference. INT4 loses 0-2% on benchmarks with acceptable quality for most tasks. INT3 represents the cliff—5-15% degradation that is often unacceptable for production. INT2 is catastrophic for most models. The exact cutoff depends on model size (larger models are more robust)."}, {"question": "Why does GPTQ need calibration data while simpler quantization methods do not?", "options": ["Calibration data is used to train the quantization parameters from scratch", "GPTQ computes the Hessian H=2X^TX from calibration data to optimally distribute quantization error across weights in a least-squares sense", "Calibration data helps GPTQ determine the optimal bit width for each layer", "GPTQ uses calibration data to validate that quantization hasn&#39;t degraded the model"], "correct": 1, "explanation": "GPTQ quantizes weights column-by-column and uses the Hessian (computed from calibration data activations) to decide how to distribute each column&#39;s quantization error to remaining columns. This requires representative data to compute X^TX. ~128-1024 samples from the target distribution suffice."}]'></div>

<div class="flashcard-deck" data-deck-id="quantization" data-cards='[
  {"front": "What is quantization in the context of LLMs?", "back": "The process of mapping high-precision values (FP16/BF16) to lower precision (INT8, INT4, FP8) using scale factors and zero-points, reducing memory and compute requirements."},
  {"front": "What is the difference between GPTQ and AWQ?", "back": "GPTQ uses Hessian-based layer-wise error compensation for precise INT4 quantization. AWQ uses activation-aware scaling to protect salient weight channels, trading some precision for faster calibration."},
  {"front": "How does SmoothQuant enable INT8 activation quantization?", "back": "It migrates quantization difficulty from activations to weights by applying per-channel scaling, redistributing outlier channels so both weights and activations have similar variance."},
  {"front": "What precision level represents the quality cliff for quantization?", "back": "INT4 loses 0-2% (acceptable for most tasks). INT3 is the cliff with 5-15% degradation. INT2 is catastrophic. Larger models are more robust to quantization."},
  {"front": "Why is per-channel quantization essential for LLMs?", "back": "LLM weight channels have vastly different ranges. Per-tensor quantization uses a global max, wasting precision on narrow-range channels. Per-channel preserves each channel&#39;s dynamic range."},
  {"front": "What is the difference between PTQ and QAT?", "back": "PTQ calibrates on a small dataset after training (fast, no training). QAT simulates quantization during training (slower, better quality, especially at INT4 and below)."}
]'></div>

