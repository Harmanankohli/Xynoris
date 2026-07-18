---
title: Mixed Precision Training
tags:
  - training-practices
  - "difficulty: advanced"
  - "company: nvidia"
  - "company: google"
  - "company: meta"
last_reviewed: 2026-07
---

# Mixed Precision Training

## TL;DR

Mixed precision training nearly doubles throughput and halves memory usage with negligible accuracy loss. It uses lower-precision floating-point formats (FP16 or BF16) for most computations while maintaining a master copy of weights in FP32, achieving 2-4x speedups on modern GPUs with tensor cores.

## Intuition

Think of measuring ingredients for a recipe. You do not need a laboratory scale that measures to 0.001 grams for flour — a kitchen scale accurate to 1 gram is fine. But for baking yeast, that precision matters. Mixed precision applies the same logic: use fast, lower-precision arithmetic where precision does not matter, and keep full precision only where it does (accumulating gradients, updating weights).

Modern GPUs have specialized hardware (tensor cores) that compute FP16/BF16 operations much faster than FP32. By converting most operations to lower precision, you get the same model quality at a fraction of the cost.

!!! tip "Analogy"
    Mixed precision is like drafting a document in pencil (fast, rough) but keeping the final version in ink (precise, permanent). You work quickly in pencil and only commit to ink when you are confident.

## How It Works

### Step 1: Maintain FP32 Master Weights

The model's parameters are stored in FP32 as the "master copy." This is the authoritative version that receives gradient updates.

### Step 2: Cast to FP16/BF16 for Forward and Backward

Before each forward pass, weights are cast to FP16 (or BF16). All matrix multiplications and convolutions run in lower precision, which is faster on tensor cores.

### Step 3: Compute Loss in FP32

The loss value is kept in FP32 to avoid underflow when computing cross-entropy or other losses with small probabilities.

### Step 4: Scale Gradients to Prevent Underflow

FP16 has a much smaller range than FP32. Small gradients can underflow to zero. Loss scaling multiplies the loss by a large factor (e.g., 1024) before the backward pass, which scales gradients up proportionally. After the backward pass, gradients are unscaled before updating the FP32 master weights.

### Step 5: Update FP32 Master Weights

The optimizer step uses the unscaled FP32 gradients to update the FP32 master weights. The cycle then repeats from Step 2.

## Visual Explanation

```mermaid
graph TD
    W32[FP32 Master Weights] -->|Cast to FP16| W16[FP16 Weights]
    W16 --> FP[Forward Pass - FP16]
    FP --> L[Loss - FP32]
    L -->|Scale by S| LS[Scaled Loss]
    LS --> BP[Backward Pass - FP16]
    BP --> G16[FP16 Gradients]
    G16 -->|Unscale by S| G32[FP32 Gradients]
    G32 --> OPT[Optimizer Step]
    OPT --> W32

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **FP16 Range and Precision:**

$$\text{FP16}: \text{1 sign bit, 5 exponent bits, 10 mantissa bits}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       Every floating point number has three parts: a sign (positive/negative), an exponent (how big), and a mantissa (the significant digits). FP16 uses 16 bits total: 1 for sign, 5 for exponent (controls the range of values), and 10 for mantissa (controls precision — significant digits). More exponent bits = wider range; more mantissa bits = more precision. FP16 trades range for precision vs. FP32: it can't represent very large or very small numbers, but it uses half the memory.

   - Range: $\pm 6.55 \times 10^4$
   - Smallest positive normal: $6.10 \times 10^{-5}$
   - Precision: ~3.3 decimal digits

   FP16 trades range for precision compared to FP32.

2. **BF16 Range and Precision:**

$$\text{BF16}: \text{1 sign bit, 8 exponent bits, 7 mantissa bits}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       BF16 also uses 16 bits but with a different split: 8 exponent bits (same as FP32) and only 7 mantissa bits. This gives BF16 the same numerical range as FP32 — it can handle very large and very small numbers — but with lower precision (fewer significant digits). For deep learning, range matters more than precision: gradients that overflow to ±inf cause NaN, but gradients that are slightly imprecise are fine. This is why modern hardware (TPUs, A100+) favors BF16 over FP16.

   - Range: $\pm 3.39 \times 10^{38}$ (same as FP32)
   - Smallest positive normal: $1.18 \times 10^{-38}$
   - Precision: ~2.4 decimal digits (less precise than FP16, but much larger range)

3. **Dynamic Loss Scaling.**

$$L_{\text{scaled}} = S \cdot L$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **L** is the normal loss. **S** is the loss scale factor (e.g., 2¹⁵ = 32768). Multiplying: **L_scaled = S · L** amplifies the loss, which amplifies the gradients proportionally. The goal: small gradients that would underflow to 0 in FP16 become large enough to be representable after scaling.

   The gradients are scaled by the same factor during the backward pass.

$$\nabla_\theta L_{\text{scaled}} = S \cdot \nabla_\theta L$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       Because scaling the loss by **S** multiplies every gradient by **S** (chain rule), the backprop gradients **∇_θL_scaled** are also **S** times the real gradients **∇_θL**. They're now in the representable range of FP16.

   The optimizer updates the weights using the unscaled gradients.

$$\theta \leftarrow \theta - \eta \cdot \frac{\nabla_\theta L_{\text{scaled}}}{S}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       Before the optimizer step, divide by **S** to undo the scaling. **η** is the learning rate. The update **η · ∇_θL_scaled / S = η · ∇_θL** is exactly the real gradient update. The sequence is: scale loss → compute gradients in FP16 → check for overflow → if clean, divide by **S** and update in FP32 master weights. If overflow (NaN/Inf), skip the update and halve **S**.

   - $S$: loss scale factor (dynamically adjusted)
   - If no overflow detected for $N$ steps: $S \leftarrow S \times 2$
   - If overflow detected: $S \leftarrow S / 2$, skip this update

4. **Memory Savings:**

$$\text{Memory}_{\text{FP16}} \approx \frac{1}{2} \times \text{Memory}_{\text{FP32}}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       FP16 uses 2 bytes per number vs. FP32's 4 bytes — half the storage. Storing activations and gradients in FP16 cuts their memory footprint in half. However, the "master weights" (used by the optimizer) stay in FP32, so parameters themselves don't save memory. The net result is ~1.5–2× total memory reduction, enough to roughly double the batch size or fit a significantly larger model in the same GPU memory.

   - Activations stored in FP16: ~2x savings
   - Gradients stored in FP16: ~2x savings
   - Master weights still FP32: no savings on parameters
   - Overall: ~1.5-2x memory reduction depending on model architecture

## Code Implementation

### Using PyTorch (Automatic Mixed Precision)

```python
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler

model = nn.Sequential(
    nn.Linear(784, 512),
    nn.ReLU(),
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, 10),
).cuda()

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
scaler = GradScaler()  # Handles dynamic loss scaling

for epoch in range(num_epochs):
    for x_batch, y_batch in train_loader:
        x_batch = x_batch.cuda()
        y_batch = y_batch.cuda()
        optimizer.zero_grad()

        # Forward pass in mixed precision
        with autocast(dtype=torch.float16):
            logits = model(x_batch)
            loss = criterion(logits, y_batch)

        # Backward pass with loss scaling
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()  # Adjusts scale factor dynamically

# --- BF16 (if hardware supports it) ---
with autocast(dtype=torch.bfloat16):
    logits = model(x_batch)
    loss = criterion(logits, y_batch)
# BF16 does not need GradScaler (larger range prevents underflow)
loss.backward()
optimizer.step()
```

### From Scratch (NumPy — Conceptual)

```python
import numpy as np

class MixedPrecisionSimulator:
    """Simulates mixed precision training concepts in NumPy."""

    def __init__(self, loss_scale=1024.0, growth_interval=2000):
        self.loss_scale = loss_scale
        self.growth_interval = growth_interval
        self.steps_since_last_overflow = 0

    def float32_to_float16(self, x):
        """Simulate FP32 to FP16 conversion (clipping to FP16 range)."""
        x = np.clip(x, -65504, 65504)
        return x.astype(np.float16)

    def check_overflow(self, grad):
        """Check for inf or nan in gradients (indicates overflow)."""
        return np.any(np.isinf(grad)) or np.any(np.isnan(grad))

    def scale_loss(self, loss):
        return loss * self.loss_scale

    def unscale_gradients(self, gradients):
        return [g / self.loss_scale for g in gradients]

    def update_scale(self, overflow):
        if overflow:
            self.loss_scale /= 2
            self.steps_since_last_overflow = 0
        else:
            self.steps_since_last_overflow += 1
            if self.steps_since_last_overflow >= self.growth_interval:
                self.loss_scale *= 2
                self.steps_since_last_overflow = 0

    def train_step(self, weights, gradients, lr):
        """One step of mixed precision training simulation."""
        # Unscale gradients
        unscaled = self.unscale_gradients(gradients)

        # Check for overflow
        overflow = any(self.check_overflow(g) for g in unscaled)
        self.update_scale(overflow)

        if overflow:
            return weights  # Skip update on overflow

        # Update FP32 master weights
        return [w - lr * g for w, g in zip(weights, unscaled)]


def precision_loss_demo():
    """Show why BF16 is preferred over FP16 for large values."""
    large_value = np.float32(65536.0)
    fp16_value = np.float16(large_value)  # Overflows to inf!
    bf16_value = np.float32(np.float16(large_value))  # Still inf

    small_value = np.float32(1e-7)
    fp16_small = np.float16(small_value)  # Underflows to 0
    print(f"FP32: {large_value}, FP16: {fp16_value}, BF16 range covers FP32 range")
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Why FP16 alone is not enough (gradient underflow) and how loss scaling solves it
    - The difference between FP16 and BF16 (range vs. precision tradeoff)
    - Why master weights must stay in FP32 (small gradient updates get lost in FP16 precision)
    - How tensor cores exploit lower precision for throughput gains
    - When mixed precision does not help (models with very small gradients, CPU-only training)

**Common question phrasings:**

- "Explain mixed precision training. Why does it work?"
- "What is loss scaling and why is it needed?"
- "What is the difference between FP16 and BF16?"
- "How much speedup does mixed precision provide in practice?"

## Common Follow-Up Questions

- **Q: Why not just train everything in FP16?**
  A: Two problems: (1) small gradient updates can fall below FP16 precision and become zero, so weights stop learning; (2) accumulated values (like loss or large dot products) can overflow FP16's narrow range. Mixed precision avoids both by keeping critical values in FP32.

- **Q: When should I use BF16 vs FP16?**
  A: BF16 is preferred when available (Ampere+ GPUs, TPUs) because its range matches FP32, eliminating the need for loss scaling. FP16 is more widely supported and has better precision, but requires careful loss scaling.

- **Q: Does mixed precision change model accuracy?**
  A: In practice, no. The FP32 master weights ensure that small gradient updates are not lost. Studies show negligible accuracy differences, and sometimes mixed precision even improves generalization due to the implicit noise from lower precision.

- **Q: What about training in FP8?**
  A: FP8 is the next frontier (Hopper GPUs). It further reduces memory and increases throughput but requires even more careful scaling and is primarily used for inference or specific training stages currently.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Forgetting `GradScaler` when using FP16. Without loss scaling, gradients underflow and training stalls.
    - **Mistake:** Using mixed precision on CPU. AMP benefits come from tensor cores on GPUs; CPU FP16 emulation is slower, not faster.
    - **Mistake:** Casting the entire model to FP16 before training. You need FP32 master weights; only the forward/backward pass should use FP16.
    - **Mistake:** Applying autocast to the loss computation without care. Some operations (like softmax followed by log) should stay in FP32 for numerical stability.
    - **Mistake:** Assuming mixed precision always gives 2x speedup. The actual speedup depends on the ratio of compute-bound vs. memory-bound operations in your model.

## Connections

- **Prerequisite:** [Backpropagation](../neural-network-basics/backpropagation.md), [SGD Variants](../optimization/sgd-variants.md)
- **Related:** [Distributed Training](./distributed-training.md), [Batch Normalization](../optimization/batch-normalization.md)
- **Next:** [Distributed Training](./distributed-training.md)

## References
- [Mixed Precision Training](https://arxiv.org/abs/1710.03740) — Micikevicius et al., 2018
- [BFloat16: The secret to high performance on Cloud TPUs](https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus) — Google Cloud, 2019
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) — Micikevicius et al., 2022
- [PyTorch AMP Documentation](https://pytorch.org/docs/stable/amp.html)

## Where to go next

- Continue your journey with [Distributed Training](distributed-training.md)
- Explore [Knowledge Distillation](knowledge-distillation.md)
- See [GPU Infrastructure](../../ml-system-design/infrastructure/gpu-infrastructure.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why must the master copy of model weights be kept in FP32 rather than FP16 during mixed precision training?", "options": ["FP16 weights would use more memory than FP32 weights", "Small gradient updates can fall below FP16 precision and become zero, so weights would stop learning", "FP32 is required by the optimizer for numerical stability", "FP16 weights cannot be used with tensor cores"], "correct": 1, "explanation": "FP16 has only ~3.3 decimal digits of precision. When gradient updates are very small relative to the weight value, they fall below the representable precision and become zero — the weight never changes. Keeping master weights in FP32 (~7.2 digits of precision) ensures small but meaningful updates are captured."}, {"question": "What problem does dynamic loss scaling solve, and how does it adapt?", "options": ["It prevents weights from growing too large by scaling the loss down", "It prevents FP16 gradient underflow by multiplying the loss by a large factor; it doubles the scale after N steps without overflow and halves it when overflow is detected", "It converts FP32 gradients to FP16 by scaling them to fit the FP16 range", "It dynamically adjusts the learning rate based on gradient magnitude"], "correct": 1, "explanation": "FP16 has a much smaller range than FP32, so small gradients can underflow to zero. Loss scaling multiplies the loss by a large factor (e.g., 1024) before the backward pass, proportionally scaling up gradients to keep them in FP16 range. The scaler dynamically doubles the factor when no overflow occurs and halves it on overflow."}, {"question": "BF16 has the same range as FP32 but lower precision than FP16. Why is BF16 often preferred over FP16 for training on modern hardware?", "options": ["BF16 is faster than FP16 on all hardware", "BF16 has higher precision than FP16, producing more accurate gradients", "BF16 range matches FP32, eliminating the need for loss scaling entirely, which simplifies the training pipeline", "BF16 uses less memory than FP16 per parameter"], "correct": 2, "explanation": "BF16 has 8 exponent bits (same as FP32) giving it the same numerical range, so gradients rarely underflow or overflow. This eliminates the need for the GradScaler and the associated complexity of dynamic loss scaling. The tradeoff is lower precision (~2.4 vs ~3.3 decimal digits), but this rarely matters in practice."}, {"question": "In mixed precision training, why is the loss value specifically computed in FP32 even when forward pass uses FP16?", "options": ["Loss computation requires more memory which FP16 cannot provide", "Operations like softmax followed by log involve very small probabilities that can underflow in FP16, producing incorrect loss values", "FP32 loss computation is required by PyTorch API design", "The loss must match the precision of the FP32 master weights"], "correct": 1, "explanation": "Cross-entropy loss involves computing softmax (which produces probabilities) followed by log. Very small probabilities can underflow in FP16, leading to -inf or zero gradients. Keeping loss computation in FP32 preserves numerical stability for these sensitive operations."}, {"question": "You apply mixed precision to a model and see no speedup. What is the most likely explanation?", "options": ["The model is too small and its operations are memory-bound rather than compute-bound, so tensor core acceleration provides no benefit", "Mixed precision only speeds up training on TPUs, not GPUs", "The GradScaler is set too aggressively and causing frequent overflows", "FP16 operations are actually slower than FP32 on modern GPUs"], "correct": 0, "explanation": "Mixed precision speedups come from tensor cores accelerating compute-bound operations (large matrix multiplications). If a model is small or memory-bound (spending time on data transfers rather than computation), the reduced precision does not translate to faster execution. The actual speedup depends on the compute-to-memory ratio of the model architecture."}]'></div>

<div class="flashcard-deck" data-deck-id="mixed-precision" data-cards='[
  {"front": "What is mixed precision training?", "back": "FP16 for forward/backward pass (faster tensor core computation) and FP32 for master weight copy (numerical stability). This balances speed and accuracy."},
  {"front": "Why keep master weights in FP32?", "back": "FP16 has only ~3.3 decimal digits of precision. Small gradient updates fall below FP16 precision and become zero. FP32 master weights (~7.2 digits) capture these small updates."},
  {"front": "What problem does dynamic loss scaling solve?", "back": "FP16’s small range causes small gradients to underflow to zero. Multiply loss by a large factor before backward pass to scale up gradients into FP16 range. Double on no overflow, halve on overflow."},
  {"front": "Why is BF16 often preferred over FP16?", "back": "BF16 shares FP32’s 8-bit exponent range, eliminating loss scaling entirely. The lower precision (~2.4 decimal digits vs FP16’s ~3.3) rarely hurts training quality in practice."},
  {"front": "Why keep loss computation in FP32?", "back": "Cross-entropy involves softmax followed by log, producing very small probabilities that underflow in FP16. FP32 loss computation preserves numerical stability for these sensitive operations."},
  {"front": "When would mixed precision show no speedup?", "back": "When the model is small or memory-bound rather than compute-bound. Tensor cores only accelerate large matrix multiplications; speedup depends on the compute-to-memory ratio."},
  {"front": "What are tensor cores and how do they accelerate mixed precision?", "back": "Tensor cores are specialized NVIDIA GPU units that perform FP16 matrix multiply-and-accumulate at much higher throughput than FP32, providing 2-8x speedups for compute-bound layers."}
]'></div>

