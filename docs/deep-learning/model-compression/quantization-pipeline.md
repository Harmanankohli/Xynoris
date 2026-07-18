---
title: Quantization Pipeline
tags:
  - deep-learning
  - model-compression
  - quantization
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Quantization Pipeline

## Quantization Methods

```mermaid
flowchart LR
    Model["Trained Model"] --> PTQ["PTQ<br/>Calibration Data"]
    Model --> QAT["QAT<br/>Fake Quant Nodes"]
    PTQ --> Fast["Fast, Good Accuracy"]
    QAT --> Best["Best Accuracy"]
    QAT --> Cost["More Compute"]
    PTQ --> Deploy["Deploy INT8/INT4"]
    QAT --> Deploy

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Quantization reduces model precision from FP32 to lower-bit representations (INT8, INT4, FP8), achieving 2–8× compression with minimal accuracy loss. **Post-Training Quantization (PTQ)** applies quantization after training using calibration data — fast and simple. **Quantization-Aware Training (QAT)** simulates quantization during training using fake quantization nodes and straight-through estimators — better accuracy at the cost of training compute. **Mixed-precision quantization** assigns different precision levels per layer based on sensitivity analysis. This page covers the end-to-end pipeline from model analysis through hardware-specific deployment, complementing the existing [LLM quantization](../../genai/inference-optimization/quantization.md) page which focuses on serving-specific methods (GPTQ, AWQ, SmoothQuant).

## Intuition

Imagine you have a photograph stored as a RAW file (32 bits per pixel). It captures every subtle gradient, but the file is huge. A JPEG at 8 bits per pixel looks identical to the naked eye at 1/4 the size. Push to 4 bits and you see occasional artifacts. At 2 bits, the image is noticeably degraded.

Quantization works the same way. Most neural network weights cluster in a narrow range around zero. A 70B model in FP16 needs ~140 GB. At INT8: ~70 GB. At INT4: ~35 GB — fitting on a single high-end GPU. The art is finding the precision level where the output is indistinguishable from the original for your use case, and being smart about which parts of the model can tolerate lower precision.

```mermaid
stateDiagram-v2
    [*] --> FP32Model: Trained weights
    FP32Model --> Calibration: Collect activation stats
    Calibration --> PTQ: Post-training quant
    PTQ --> INT8Model: 8-bit weights
    INT8Model --> AccuracyCheck: Evaluate loss
    AccuracyCheck --> QAT: Accuracy degraded
    AccuracyCheck --> Deployed: Accuracy preserved
    QAT --> Finetuned: Train with fake quant
    Finetuned --> INT4Model: 4-bit weights
    INT4Model --> Deployed: Acceptable
    Deployed --> [*]: Production serving
```

## How It Works

### Uniform Quantization Fundamentals

Quantization maps continuous floating-point values to discrete integers:

$$x_q = \text{round}\left(\frac{x}{s}\right) + z$$


where $s$ is the **scale factor** and $z$ is the **zero-point**:

$$s = \frac{x_{\max} - x_{\min}}{2^b - 1}, \quad z = \text{round}\left(-\frac{x_{\min}}{s}\right)$$


**Dequantization** reverses the process: $\hat{x} = s \cdot (x_q - z)$

???+ eli5 "🧸 Explain Like I'm 5"
    Quantization is rounding weights to whole numbers, like marking 3.7 on a ruler that only has whole ticks. A weight **x** such as 0.3719 must become an integer **x_q** in 8-bit, so you divide by the **scale factor** **s** (how much real value each integer step covers), round, then add the **zero-point** **z** to align the grid so true zero maps cleanly. The zero-point matters because values like image padding are exactly zero and must stay exact. To recover the value you multiply back: **x̂ = s · (x_q − z)**. The round-trip drops chopped-off digits, but with a well-chosen **s** that loss is tiny next to the weights' size.
**Symmetric quantization** assumes the range is centered at zero (no zero-point):

$$s = \frac{\max(|x|)}{2^{b-1} - 1}, \quad x_q = \text{round}\left(\frac{x}{s}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Symmetric quantization assumes that positive and negative weights are balanced around zero,
    so you don't need a zero-point shift. You just find the largest absolute value (say 0.8),
    divide the range into equal steps to cover ±0.8, and round each weight to the nearest step.
    The scale s = 0.8 / 127 tells you how much real value each integer step is worth.
    Simpler arithmetic, slightly less flexible — but perfect for weight matrices which tend to
    be symmetric, and hardware loves the simpler multiply-by-s operation.

This is simpler and sufficient for weights (which are typically symmetric around zero). Asymmetric quantization (with zero-point) is better for activations (which may be biased positive, e.g., after ReLU).

### PTQ vs QAT

```mermaid
graph TD
    A[Pretrained Model] --> B{Approach}
    B -->|PTQ| C["Calibrate on<br/>128-1024 samples"]
    B -->|QAT| D["Fake quantize<br/>during training"]

    C --> C1["Estimate ranges<br/>(min-max, percentile, entropy)"]
    C1 --> C2["Compute scale/zero-point"]
    C2 --> E[Quantized Model]

    D --> D1["Forward: insert<br/>fake quantize nodes"]
    D1 --> D2["Backward: straight-through<br/>estimator (STE)"]
    D2 --> D3["Model learns to<br/>compensate for quantization"]
    D3 --> E

    E --> F[Deploy to Hardware]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Post-Training Quantization (PTQ):**

- No retraining — apply after training completes
- Calibrate using 128–1024 representative samples from the training distribution
- Range estimation: min-max (simple), percentile (outlier-robust), entropy/KL (TensorRT default), moving average (dynamic quantization)

**Quantization-Aware Training (QAT):**

- Simulate quantization in the forward pass using **fake quantization** nodes: $\hat{x} = s \cdot \text{clamp}(\text{round}(x/s), q_{\min}, q_{\max})$
- The backward pass uses the **straight-through estimator (STE)**: pretend rounding has gradient 1, passing gradients through as if quantization didn't happen
- QAT produces better accuracy than PTQ at extreme compression (INT4/INT3) but requires training data and compute

### Granularity: Per-Tensor vs Per-Channel vs Per-Group

- **Per-tensor**: One scale for entire weight tensor — simplest, but outliers waste precision for all channels
- **Per-channel**: Separate scale per output channel — essential for LLMs where channel ranges vary by 100×
- **Per-group**: Separate scale per $g$ consecutive weights (e.g., $g=128$) — finer granularity at the cost of more scales

The SQNR improves ~6 dB per bit: $\text{SQNR} \approx 6.02b + 1.76$ dB. Per-channel quantization narrows the range per group, reducing MSE from $s^2/12$ proportionally.

???+ eli5 "🧸 Explain Like I'm 5"
    More bits buy you finer resolution, and that shows up as cleaner signal. Every extra bit of **precision** **b** roughly doubles how finely you can represent a number, and **SQNR ≈ 6.02b + 1.76** says each bit adds about 6 dB. **Per-channel** quantization pushes this further by giving every output channel its own **scale** **s**, so a channel spanning −0.01 to 0.01 doesn't share a ruler with one spanning −5 to 5. A narrower range means a smaller **step size** **s** and less rounding loss, since uniform quantization's noise is about **s²/12** — halving a channel's range quarters the noise power. Like recording music: more bits means less grain, and a per-channel ruler keeps the quiet parts clean too.
### Mixed-Precision Quantization

Not all layers tolerate the same compression. **Sensitivity analysis** quantizes each layer independently and measures accuracy drop. Sensitive layers (attention output projections, first/last layers) get higher precision; redundant layers get lower precision. This can be automated with hardware-aware NAS or mixed-precision search.

### Hardware-Specific Optimization

Different hardware targets favor different quantization strategies. NVIDIA A100 uses INT8 (W8A8) via TensorRT with SmoothQuant for activation quantization. H100 adds FP8 (E4M3) with near-FP16 quality. Apple Neural Engine targets INT8 via Core ML. Qualcomm NPUs support INT8/INT4 via SNPE/QNN. Mobile CPUs use INT8 via TFLite, and microcontrollers require INT8 or binary via TFLite Micro.

## Interview Angle

**What interviewers ask:**

- "Walk me through the tradeoffs between PTQ and QAT." — PTQ is fast (minutes to hours, no training) and works well at INT8. QAT requires training data and compute but achieves better accuracy at extreme compression (INT4/INT3). For LLMs, GPTQ/AWQ are PTQ methods that achieve INT4 quality previously requiring QAT.
- "What is the straight-through estimator and why is it needed?" — Quantization involves rounding, which has zero gradient almost everywhere. STE passes gradients through as if rounding didn't happen — a biased but effective approximation that enables QAT.
- "Why is per-channel quantization essential for LLMs?" — LLM weight channels have vastly different ranges. Per-tensor quantization uses a single scale based on the global max, wasting precision on narrow-range channels. Per-channel quantization computes a separate scale per channel.

## Common Mistakes

- **Using per-tensor quantization for LLMs**: Destroys outlier channels. Per-channel or per-group is essential for any model with activation outliers.
- **Ignoring calibration data quality**: PTQ methods need representative calibration data from the target distribution. Using random data or the wrong domain produces poor scale factors and significant accuracy loss.
- **Assuming quantization error is uniform across layers**: The first layer, last layer, and attention output projections are typically much more sensitive than middle FFN layers. Uniform quantization wastes bits on insensitive layers and starves sensitive ones.
- **Confusing weight-only and weight+activation quantization**: W4A16 quantizes only weights (common for GPU inference). W8A8 quantizes both, requiring activation quantization. They solve different problems.

## Connections

- **[Quantization for LLM Serving](../../genai/inference-optimization/quantization.md)**: GPTQ, AWQ, SmoothQuant, GGUF, and FP8 — LLM-specific methods building on fundamentals covered here.
- **[Knowledge Distillation](../training-practices/knowledge-distillation.md)**: Distillation can recover accuracy lost during aggressive quantization.
- **[Mixed Precision Training](../training-practices/mixed-precision.md)**: Precision tradeoffs and loss scaling concepts transfer directly to quantization design.
- **[Pruning](pruning.md)**: Pruning and quantization are complementary — prune first, then quantize remaining weights.

## Where to go next

- [Quantization for LLM Serving](../../genai/inference-optimization/quantization.md) — LLM-specific methods (GPTQ, AWQ, SmoothQuant)
- [Pruning](pruning.md) — Complementary compression via weight removal
- [Edge Deployment](edge-deployment.md) — Deploy quantized models to target hardware
- [Compression-Aware Training](compression-aware-training.md) — Build efficiency into training

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the straight-through estimator (STE) and why is it necessary for QAT?", "options": ["STE is a method for estimating the quantization error before training", "STE passes gradients through the rounding operation as if it had gradient 1, because the true gradient of round() is zero almost everywhere, which would prevent learning", "STE estimates the optimal scale factor for each layer", "STE is used only in PTQ to calibrate ranges"], "correct": 1, "explanation": "Quantization includes a rounding operation whose derivative is zero almost everywhere (it is a step function). If the true gradient were used, no gradient would flow through the quantization node and the model could not learn. STE approximates the gradient by pretending rounding is the identity function — biased but effective."}, {"question": "Why is calibration data quality important for PTQ, and what happens with bad calibration data?", "options": ["Calibration data is only used for validation, not for computing quantization parameters", "Bad calibration data produces poor scale factors and zero-point estimates, leading to significant accuracy loss because the quantization ranges do not match the actual activation distributions during inference", "Calibration data quality does not matter because PTQ uses min-max estimation", "Bad calibration data causes the quantized model to use more memory"], "correct": 1, "explanation": "PTQ uses calibration data to estimate the range of activations at each layer, which determines the scale and zero-point for quantization. If the calibration data is not representative (wrong domain, too few samples, or random noise), the estimated ranges will not match real inference distributions, causing quantization to clip important values or waste precision on irrelevant ranges."}, {"question": "What is the difference between W4A16 and W8A8 quantization, and when would you use each?", "options": ["W4A16 and W8A8 produce identical results but use different file formats", "W4A16 quantizes only weights to 4-bit (activations stay FP16) — good for memory-bound GPU inference. W8A8 quantizes both weights and activations to 8-bit — good for compute-bound datacenter serving where activation quantization provides additional speedup", "W4A16 is for training while W8A8 is for inference", "W8A8 is always better because it quantizes more"], "correct": 1, "explanation": "W4A16 (e.g., GPTQ/AWQ) reduces memory and memory-bandwidth usage, which is the bottleneck for LLM inference on GPUs. W8A8 (e.g., SmoothQuant) reduces both memory and compute cost, providing additional speedup for compute-bound scenarios like high-throughput datacenter serving. The choice depends on whether the workload is memory-bound or compute-bound."}, {"question": "Why does per-channel quantization outperform per-tensor quantization for LLMs?", "options": ["Per-channel quantization uses less memory for storing scale factors", "Per-channel quantization assigns a separate scale factor per output channel, so outlier channels with large ranges do not waste precision on narrow-range channels, reducing overall quantization error", "Per-channel quantization is faster to compute", "Per-tensor quantization does not support INT8 precision"], "correct": 1, "explanation": "LLM weight matrices often have channels with vastly different ranges — some channels may have max values 100× larger than others. Per-tensor quantization uses one scale based on the global max, which wastes precision bits on narrow-range channels. Per-channel quantization computes a separate scale per channel, so each channel uses its full precision range optimally."}]'

<div class="flashcard-deck" data-deck-id="quantization-pipeline" data-cards='[
  {"front": "What is the straight-through estimator (STE) and why is it needed for QAT?", "back": "STE passes gradients through the rounding operation as if it had gradient 1, because the true gradient of round() is zero almost everywhere, which would prevent learning."},
  {"front": "Why is per-channel quantization essential for LLMs?", "back": "LLM weight channels have vastly different ranges. Per-tensor quantization uses a single scale based on the global max, wasting precision on narrow-range channels."},
  {"front": "What is the difference between PTQ and QAT?", "back": "PTQ applies quantization after training using calibration data (fast, works at INT8). QAT simulates quantization during training with fake quantization nodes (better at INT4/INT3)."},
  {"front": "What is mixed-precision quantization?", "back": "Assigning different precision levels per layer based on sensitivity analysis. Sensitive layers like attention projections and first/last layers get higher precision."},
  {"front": "What is the difference between W4A16 and W8A8 quantization?", "back": "W4A16 quantizes only weights to 4-bit while keeping activations at FP16. W8A8 quantizes both weights and activations to INT8 for full integer inference."},
  {"front": "Why is calibration data quality important for PTQ?", "back": "Poor calibration data produces scale factors that do not match actual inference distributions, causing quantization to clip important values or waste precision on irrelevant ranges."}
]'></div>
