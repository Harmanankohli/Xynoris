---
title: Batch Normalization
tags:
  - deep-learning
  - optimization
  - batch-normalization
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Batch Normalization

## TL;DR

During training, the numbers flowing through a deep network can drift wildly — one layer might start sending very large or very small values, which throws off every layer after it. **Normalization layers** fix this by rescaling those values back to a predictable range after each layer, making training faster and more stable. Different variants handle this rescaling differently: **BatchNorm** averages across the examples in a training batch, **LayerNorm** averages across the features of a single example (used in transformers), and **RMSNorm** is a simpler version of LayerNorm popular in modern large language models.

## Intuition

Imagine a classroom of students taking a test. **BatchNorm** is like grading on a curve across all students in one sitting — each student's score is normalized relative to the class mean and variance. This works well when the class is large and representative, but fails for very small classes (batch size 1-2). **LayerNorm** is like each student grading themselves against their own historical performance — it doesn't depend on who else is in the room. **GroupNorm** is like dividing students into study groups and grading within each group. **RMSNorm** is like only caring about how spread out the scores are, not where the center is.

## How It Works

### The Internal Covariate Shift Hypothesis

The original motivation for BatchNorm (Ioffe & Szegedy, 2015) was "internal covariate shift" — as earlier layers update, the distribution of inputs to later layers shifts, forcing them to constantly re-adapt. Normalizing activations was proposed to stabilize these distributions.

**Modern understanding**: This hypothesis is largely debunked. Santurkar et al. (2018) showed that BatchNorm's benefit comes primarily from smoothing the loss landscape (making the loss function more Lipschitz smooth), not from stabilizing activation distributions. This smoothness makes the optimization landscape more predictable, allowing larger learning rates.

### BatchNorm

Given a mini-batch of activations $\{x_1, \ldots, x_B\}$ along the batch dimension for each feature:

**Training:**

$$\mu_B = \frac{1}{B}\sum_{i=1}^{B} x_i, \quad \sigma_B^2 = \frac{1}{B}\sum_{i=1}^{B} (x_i - \mu_B)^2$$


???+ eli5 "🧸 Explain Like I'm 5"
    Imagine 32 students all solved the same problem and their scores range wildly from 0.001 to 500. Before feeding those scores into the next layer, BatchNorm first asks: **what is the average score?** and **how spread out are the scores?** These two numbers — the average and the spread — describe where the scores are centered and how wide the range is. They are computed fresh for every batch of 32 examples and used in the very next step to rescale everything.

Using these statistics, the layer normalizes each activation:

$$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    Now BatchNorm takes those wildly varying scores and brings them to a standard range. It subtracts the average (so the center moves to zero), then divides by the spread (so the range becomes roughly −1 to +1). The tiny number added before dividing is just a safety net to avoid dividing by zero when all values happen to be identical. The result: every value is now on the same predictable scale, regardless of how extreme the raw values were.

Then it applies a learnable scale and shift to restore representational power:

$$y_i = \gamma \hat{x}_i + \beta$$


???+ eli5 "🧸 Explain Like I'm 5"
    Forcing every layer's output to the same narrow range (−1 to +1) might actually hurt learning — what if a layer genuinely needs larger or shifted values to express what it has learned? So BatchNorm adds two learned knobs (one for scale, one for shift) that the network can freely adjust during training. If the best solution needs scores centered at 3 instead of 0, the network will learn to shift them back. This step gives BatchNorm the freedom to normalize without permanently constraining the network's expressiveness.

**Inference:**
Uses running averages computed during training:

$$y_i = \gamma \cdot \frac{x_i - \mu_{\text{running}}}{\sqrt{\sigma_{\text{running}}^2 + \epsilon}} + \beta$$


???+ eli5 "🧸 Explain Like I'm 5"
    At inference (when you are actually using the model to predict), you might send in one example at a time — there is no batch to compute the average and spread from. So during training, BatchNorm keeps a running log (a slowly updated average) of what the average and spread looked like across thousands of batches. At inference time it uses those stored values instead of computing fresh ones. This is why in PyTorch you must call `model.eval()` before predicting — it switches BatchNorm to use the stored averages rather than the current batch.

- $\gamma, \beta$: learnable scale and shift parameters (per feature channel)
- $\mu_{\text{running}}, \sigma_{\text{running}}^2$: exponential moving averages of batch statistics

**Why $\gamma$ and $\beta$?** Without them, normalization would constrain the network to unit-variance activations, limiting representational power. The learnable parameters let the network undo normalization if needed.

**Running statistics**: During training, $\mu_{\text{running}}$ and $\sigma_{\text{running}}^2$ are updated with exponential moving average (momentum 0.1 by default in PyTorch). At inference, these fixed statistics are used — this is why you must call `model.eval()`.

### LayerNorm (Ba et al., 2016)

Normalizes across the feature dimension for each individual sample:

$$\mu_i = \frac{1}{D}\sum_{d=1}^{D} x_{i,d}, \quad \sigma_i^2 = \frac{1}{D}\sum_{d=1}^{D} (x_{i,d} - \mu_i)^2$$


???+ eli5 "🧸 Explain Like I'm 5"
    **D** is the feature dimension (e.g., 768 for a transformer hidden state). **x_{i,d}** is the value of feature **d** for sample **i**. **μ_i** is the mean across all **D** features for that one sample, and **σ_i²** is the variance. Unlike BatchNorm, which computes statistics across the batch dimension, LayerNorm computes statistics across the feature dimension — so each sample gets its own independent normalization regardless of what other samples are doing.

It then normalizes each feature using that sample's mean and variance:

$$\hat{x}_{i,d} = \frac{x_{i,d} - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    **x_{i,d}** is the d-th feature of sample **i**. Subtracting **μ_i** (this sample's own mean) and dividing by **√(σ_i² + ε)** standardizes it. Because **μ_i** and **σ_i²** come from the same sample, the normalization is identical at training and inference time — no running averages, no train/eval mode. This is why LayerNorm is preferred for transformers: variable-length sequences and attention masks make batch statistics unreliable.

where $D$ is the number of features (hidden dimension in transformers).

**Key advantage**: No batch dependency. Statistics are computed per sample, so LayerNorm works identically during training and inference — no running averages, no train/eval mode difference. This makes it ideal for:
- Transformers (variable-length sequences, attention masks)
- Recurrent networks (sequential processing)
- Any scenario with small or variable batch sizes

### GroupNorm (Wu & He, 2018)

Divides channels into $G$ groups and normalizes within each group:

$$\hat{x}_{i,c} = \frac{x_{i,c} - \mu_g}{\sqrt{\sigma_g^2 + \epsilon}}, \quad c \in \text{group } g$$


???+ eli5 "🧸 Explain Like I'm 5"
    **c** is the channel index and **g** is which group channel **c** belongs to. **μ_g** and **σ_g²** are the mean and variance computed over all channels in group **g** (and all spatial positions) for one sample. The formula is the same as LayerNorm's — just computed over a subset of channels instead of all of them. **G** groups split the channels into **G** equal buckets; normalization within each bucket gives a compromise between BatchNorm's cross-batch statistics and LayerNorm's full-feature statistics.

where $\mu_g$ and $\sigma_g^2$ are computed over all channels in group $g$ and all spatial dimensions.

**When $G = C$** (channels): equivalent to InstanceNorm.
**When $G = 1$**: equivalent to LayerNorm.

GroupNorm bridges BatchNorm and LayerNorm. It works well with small batch sizes (even batch size 1) while preserving channel-wise normalization structure that CNNs benefit from. It became popular in detection and segmentation models where batch sizes are small due to high-resolution inputs.

### RMSNorm (Zhang & Sennrich, 2019)

Simplifies LayerNorm by removing the mean-centering step, using only the root-mean-square:

$$\text{RMS}(x) = \sqrt{\frac{1}{D}\sum_{d=1}^{D} x_d^2}$$


???+ eli5 "🧸 Explain Like I'm 5"
    **x_d** is the d-th element of the feature vector **x**. **x_d²** squares each element (making all values positive). Summing over all **D** features and dividing by **D** gives the mean of squares. Taking the square root gives the root-mean-square — a measure of the overall magnitude of the vector, ignoring sign. There's no mean subtraction: RMSNorm only cares about scale, not center.

It then scales each feature by the learnable parameter gamma without mean-centering:

$$\hat{x}_d = \frac{x_d}{\text{RMS}(x)} \cdot \gamma_d$$


???+ eli5 "🧸 Explain Like I'm 5"
    **x_d / RMS(x)** scales the d-th feature by the vector's overall magnitude — this keeps the direction of the feature vector the same but normalizes its length to 1. **γ_d** (gamma) is a learnable per-feature scale that lets the network restore the desired magnitude after normalization. There's no **β** (shift) because mean-centering is skipped — the assumption is that modern networks with residual connections and proper initialization stay approximately zero-mean on their own.

No $\beta$ (bias), no mean subtraction. This is ~10-15% faster than LayerNorm because it skips the mean computation.

**Why it works**: The re-centering (subtracting mean) in LayerNorm provides minimal benefit when the activations are already approximately zero-mean (common with proper initialization and residual connections). RMSNorm preserves the direction of the activation vector while normalizing its magnitude.

Used in: LLaMA, Gemma, Mistral, and most modern LLMs.

## Math & Code

=== "Math"

    **BatchNorm (per feature, over batch):**

    $$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \quad y_i = \gamma \hat{x}_i + \beta$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **x_i** is one element of the activation for sample **i**. **μ_B** and **σ_B²** are the mean and variance of that feature computed across the current mini-batch. Subtracting **μ_B** and dividing by **√(σ_B² + ε)** normalizes to zero mean, unit variance. **ε** prevents division by zero. Then **γ** (scale) and **β** (shift) are learned parameters that let the network undo the normalization if needed — so the layer can express "actually, a mean of 2 is better here."

    **LayerNorm (per sample, over features):**

    $$\hat{x}_{i,d} = \frac{x_{i,d} - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}}, \quad y_{i,d} = \gamma_d \hat{x}_{i,d} + \beta_d$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Unlike BatchNorm, LayerNorm normalizes across features **d** within a single sample **i**, not across the batch. **μ_i** and **σ_i²** are computed from all **D** features of sample **i** alone — so the statistics depend only on the current sample. **x_{i,d}** is feature **d** of sample **i**; after normalization, **ŷ_{i,d} = γ_d x̂_{i,d} + β_d** applies per-feature learned scale and shift. This works for variable-length sequences (Transformers) where batch statistics would be ill-defined.

    **GroupNorm (per sample, over channel groups):**

    $$\hat{x}_{i,c} = \frac{x_{i,c} - \mu_g}{\sqrt{\sigma_g^2 + \epsilon}}, \quad y_{i,c} = \gamma_c \hat{x}_{i,c} + \beta_c$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        GroupNorm divides the **C** channels into **G** groups and normalizes within each group independently. **x_{i,c}** is channel **c** of sample **i**. **μ_g** and **σ_g²** are the mean and variance over all channels in group **g** for sample **i** — computed per-sample (like LayerNorm) but only over a subset of channels (like InstanceNorm). This lets normalization work well with small batch sizes (where BatchNorm's batch statistics are noisy), making it popular in object detection and segmentation.

    **RMSNorm (per sample, over features):**

    $$\hat{x}_d = \frac{x_d}{\text{RMS}(x)} \cdot \gamma_d, \quad \text{RMS}(x) = \sqrt{\frac{1}{D}\sum_{d=1}^D x_d^2}$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **RMS(x) = √(1/D Σ x_d²)** is the root-mean-square of all **D** feature values — a measure of their overall scale. Dividing each feature **x_d** by **RMS(x)** normalizes the activation to unit RMS without subtracting the mean (no centering). **γ_d** is a per-feature learned scale (no **β** bias term). RMSNorm is simpler than LayerNorm (fewer operations, no mean subtraction) and has become preferred in modern LLMs (LLaMA, Gemma) because it matches LayerNorm's performance at lower cost.

    Each normalization variant serves a different purpose depending on the architecture and batch size:

=== "Code"

    ### PyTorch

    ```python
    import torch
    import torch.nn as nn

    # BatchNorm (for CNNs)
    # Input: (N, C, H, W) for 2D or (N, C) for 1D
    bn = nn.BatchNorm2d(num_features=64, eps=1e-5, momentum=0.1, affine=True)

    # LayerNorm (for transformers)
    # Input: (*, D) where D is the last dimension
    ln = nn.LayerNorm(normalized_shape=768, eps=1e-5, elementwise_affine=True)

    # GroupNorm
    # Input: (N, C, H, W)
    gn = nn.GroupNorm(num_groups=32, num_channels=64, eps=1e-5, affine=True)

    # RMSNorm (PyTorch 2.4+)
    rmsn = nn.RMSNorm(normalized_shape=768, eps=1e-5)

    # Transformer block example
    class TransformerBlock(nn.Module):
        def __init__(self, d_model=768, nhead=12, dropout=0.1):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
            self.norm2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Linear(d_model * 4, d_model),
            )
            self.dropout = nn.Dropout(dropout)

        def forward(self, x):
            # Pre-norm architecture (modern transformers)
            h = self.norm1(x)
            h, _ = self.attn(h, h, h)
            x = x + self.dropout(h)
            h = self.norm2(x)
            h = self.ffn(h)
            x = x + self.dropout(h)
            return x
    ```

    ### From Scratch (Python + NumPy)

    ```python
    import numpy as np

    class BatchNorm:
        def __init__(self, num_features, eps=1e-5, momentum=0.1):
            self.eps = eps
            self.momentum = momentum
            self.gamma = np.ones(num_features)
            self.beta = np.zeros(num_features)
            self.running_mean = np.zeros(num_features)
            self.running_var = np.ones(num_features)
            self.training = True

        def forward(self, x):
            if self.training:
                mu = x.mean(axis=0)
                var = x.var(axis=0)
                self.running_mean = (
                    (1 - self.momentum) * self.running_mean + self.momentum * mu
                )
                self.running_var = (
                    (1 - self.momentum) * self.running_var + self.momentum * var
                )
            else:
                mu = self.running_mean
                var = self.running_var

            x_hat = (x - mu) / np.sqrt(var + self.eps)
            return self.gamma * x_hat + self.beta

    class LayerNorm:
        def __init__(self, d_model, eps=1e-5):
            self.eps = eps
            self.gamma = np.ones(d_model)
            self.beta = np.zeros(d_model)

        def forward(self, x):
            mu = x.mean(axis=-1, keepdims=True)
            var = x.var(axis=-1, keepdims=True)
            x_hat = (x - mu) / np.sqrt(var + self.eps)
            return self.gamma * x_hat + self.beta

    class RMSNorm:
        def __init__(self, d_model, eps=1e-5):
            self.eps = eps
            self.gamma = np.ones(d_model)

        def forward(self, x):
            rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + self.eps)
            return self.gamma * (x / rms)
    ```

## Interview Angle

**What interviewers ask:**
- "Why does BatchNorm help training?" — Loss landscape smoothing, not internal covariate shift. Enables larger learning rates.
- "Why does BatchNorm fail at batch size 1?" — Can't compute batch statistics. Alternatives: LayerNorm, GroupNorm, or switch to eval mode.
- "Compare BatchNorm vs LayerNorm." — Batch = across batch per feature; Layer = across features per sample. BatchNorm needs large batches; LayerNorm is batch-independent.
- "What's the train/eval mode difference in BatchNorm?" — Training uses batch statistics; eval uses running averages. Forgetting `model.eval()` is a common bug.
- "Why are modern LLMs using RMSNorm?" — Faster than LayerNorm (no mean computation), and the mean-centering step provides minimal benefit in well-initialized deep residual networks.

**What they look for:**
- Can explain the running statistics mechanism and why it matters at inference
- Knows that BatchNorm has learnable $\gamma, \beta$ and can undo normalization
- Understands the pre-norm vs post-norm architecture debate in transformers
- Awareness that BatchNorm breaks with non-i.i.d. batches (e.g., reinforcement learning)

## Common Follow-Up Questions

1. **Pre-norm vs post-norm transformers?**

   Pre-norm ($\text{LayerNorm} \to \text{Attention} \to \text{Residual}$) trains more stably and doesn't need careful warmup. Post-norm ($\text{Attention} \to \text{Residual} \to \text{LayerNorm}$) can achieve slightly better final performance but is harder to train. Most modern LLMs use pre-norm.

2. **Can you use BatchNorm with variable-length sequences?**

   Not directly, because padding tokens corrupt the batch statistics. This is why transformers use LayerNorm. Some workarounds exist (masking the statistics) but they're fragile.

3. **Why does GroupNorm use 32 groups?**

   It's a practical default that works well across architectures. With 64 channels, 32 groups means 2 channels per group — enough for meaningful statistics. The exact number is not critical; 8, 16, and 32 all work.

4. **What happens if you remove normalization entirely?**

   Training becomes very sensitive to initialization and learning rate. Residual connections alone provide some gradient stability, but normalization remains critical for training deep networks reliably.

5. **Does BatchNorm work in distributed training?**

   Standard BatchNorm computes statistics per GPU. SyncBatchNorm synchronizes statistics across all GPUs in the distributed setting. This matters when per-GPU batch sizes are small.

## Common Mistakes & Misconceptions

- **Forgetting `model.eval()` at inference**: This is the #1 BatchNorm bug. Without it, the model uses batch statistics instead of running averages, producing different (usually worse) results for the same input depending on what else is in the batch.
- **"BatchNorm normalizes the input"**: It normalizes *activations at each layer*, not the raw input. Each layer's BatchNorm operates on the output of the previous layer.
- **Using BatchNorm with small batch sizes**: With batch size 1-2, the statistics are extremely noisy. Use GroupNorm or LayerNorm instead.
- **Confusing where normalization goes**: In pre-norm: $\text{Norm} \to \text{Sublayer} \to \text{Residual}$. In post-norm: $\text{Sublayer} \to \text{Residual} \to \text{Norm}$. These are not interchangeable — each has different gradient flow properties.
- **Assuming RMSNorm is just LayerNorm without bias**: RMSNorm skips mean subtraction entirely, not just the bias term. The activation direction is preserved, only the magnitude is normalized.
- **"Normalization is just a training trick"**: $\gamma$ and $\beta$ are learnable parameters that contribute to the model's representational capacity. They're not just engineering details.

## Connections

- **[SGD Variants](./sgd-variants.md)**: BatchNorm smooths the loss landscape, reducing the need for momentum and enabling higher learning rates. The interaction between normalization and optimizer choice is significant.
- **[Adam & Beyond](./adam-and-beyond.md)**: Both Adam and BatchNorm adapt to gradient statistics — using both together can sometimes be redundant, though in practice they complement each other.
- **[Learning Rate Schedules](./learning-rate-schedules.md)**: BatchNorm's running statistics are affected by learning rate changes. Large LR changes can temporarily destabilize the running mean/variance.
- **[Weight Initialization](../neural-network-basics/weight-initialization.md)**: BatchNorm is less sensitive to initialization (one of its original selling points), but initialization still matters for the first layer and layers after normalization is removed.
- **[Activation Functions](../neural-network-basics/activation-functions.md)**: The interaction between normalization and activation is important. BatchNorm before ReLU can cause dead neurons; the ordering matters.
- **[Transformers](../architectures/transformers.md)**: LayerNorm is integral to the transformer architecture, with pre-norm vs post-norm being a key architectural choice.

## Where to go next

- Continue your journey with [Learning Rate Schedules](learning-rate-schedules.md)
- Explore [Adam & Adaptive Optimizers](adam-and-beyond.md)
- See [Weight Initialization](../neural-network-basics/weight-initialization.md)

## Walkthrough

???+ example "Step 1: Mini-batch activation values"
    
    Batch size **N = 4**, layer has **D = 3** neurons.
    
    Pre-activations $z$ for the batch (output of a linear layer before activation):

    $$Z = \begin{bmatrix} 1.2 & -0.5 & 3.1 \\ -0.8 & 2.3 & 1.5 \\ 0.4 & -1.1 & -0.7 \\ 2.1 & 0.8 & -2.3 \end{bmatrix}$$

    
    Each row = one sample, each column = one feature/channel.

??? example "Step 2: Compute batch statistics"
    
    Per-feature mean $\mu$ and variance $\sigma^2$ across the batch:
    
    $$\mu = \frac{1}{4} \sum_{i=1}^{4} z_i = [0.725, 0.375, 0.400]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\sigma^2 = \frac{1}{4} \sum_{i=1}^{4} (z_i - \mu)^2 = [1.022, 1.522, 3.850]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Feature 3 has highest variance (3.85), feature 2 has highest mean (0.375 but large spread).

??? example "Step 3: Normalize"
    
    $$\hat{z}_i = \frac{z_i - \mu}{\sqrt{\sigma^2 + \epsilon}}, \quad \epsilon = 10^{-5}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, this formula controls how much individual information can leak. Stronger privacy hides people better but adds more noise; weaker privacy keeps answers cleaner but protects less.

    
    For sample 1, feature 1: $\hat{z}_{11} = \frac{1.2 - 0.725}{\sqrt{1.022 + 10^{-5}}} = 0.470$
    
    Normalized batch:

    $$\hat{Z} = \begin{bmatrix} 0.470 & -0.709 & 1.377 \\ -1.508 & 1.560 & 0.561 \\ -0.322 & -1.194 & -0.561 \\ 1.360 & 0.344 & -1.377 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Each feature now has $\mu \approx 0$, $\sigma^2 \approx 1$.

??? example "Step 4: Scale and shift"
    
    Learnable parameters: $\gamma = [1.5, 0.8, 2.0]$, $\beta = [0.2, -0.1, 0.5]$.
    
    $$y_i = \gamma \odot \hat{z}_i + \beta$$

    
    Sample 1 output: $[1.5 \times 0.470 + 0.2, 0.8 \times (-0.709) - 0.1, 2.0 \times 1.377 + 0.5]$

    $$= [0.905, -0.667, 3.254]$$

    
    The network can learn to undo normalization ($\gamma = \sigma$, $\beta = \mu$ for identity mapping).

??? example "Step 5: Inference with running averages"
    
    During training, maintain running statistics (momentum = 0.9):
    
    $$\mu_{\text{run}} \leftarrow 0.9 \times \mu_{\text{run}} + 0.1 \times \mu_{\text{batch}}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    After 100 batches: $\mu_{\text{run}} = [0.68, 0.41, 0.52]$, $\sigma^2_{\text{run}} = [1.12, 1.38, 3.21]$
    
    At inference (single sample $z = [0.5, 1.2, -0.8]$):

    $$y = \gamma \odot \frac{z - \mu_{\text{run}}}{\sqrt{\sigma^2_{\text{run}} + \epsilon}} + \beta$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, this formula controls how much individual information can leak. Stronger privacy hides people better but adds more noise; weaker privacy keeps answers cleaner but protects less.


    $$= [1.5 \cdot (-0.170) + 0.2, 0.8 \cdot 0.672 - 0.1, 2.0 \cdot (-0.737) + 0.5] = [-0.055, 0.438, -0.974]$$

    
    Without running averages, a single sample would use its own mean (itself) → zero output → broken prediction.


## Walkthrough

???+ example "Step 1: Mini-batch activation values"
    
    Batch size **N = 4**, layer has **D = 3** neurons.
    
    Pre-activations $z$ for the batch (output of a linear layer before activation):

    $$Z = \begin{bmatrix} 1.2 & -0.5 & 3.1 \\ -0.8 & 2.3 & 1.5 \\ 0.4 & -1.1 & -0.7 \\ 2.1 & 0.8 & -2.3 \end{bmatrix}$$

    
    Each row = one sample, each column = one feature/channel.

??? example "Step 2: Compute batch statistics"
    
    Per-feature mean $\mu$ and variance $\sigma^2$ across the batch:
    
    $$\mu = \frac{1}{4} \sum_{i=1}^{4} z_i = [0.725, 0.375, 0.400]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$\sigma^2 = \frac{1}{4} \sum_{i=1}^{4} (z_i - \mu)^2 = [1.022, 1.522, 3.850]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Feature 3 has highest variance (3.85), feature 2 has highest mean (0.375 but large spread).

??? example "Step 3: Normalize"
    
    $$\hat{z}_i = \frac{z_i - \mu}{\sqrt{\sigma^2 + \epsilon}}, \quad \epsilon = 10^{-5}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, this formula controls how much individual information can leak. Stronger privacy hides people better but adds more noise; weaker privacy keeps answers cleaner but protects less.

    
    For sample 1, feature 1: $\hat{z}_{11} = \frac{1.2 - 0.725}{\sqrt{1.022 + 10^{-5}}} = 0.470$
    
    Normalized batch:

    $$\hat{Z} = \begin{bmatrix} 0.470 & -0.709 & 1.377 \\ -1.508 & 1.560 & 0.561 \\ -0.322 & -1.194 & -0.561 \\ 1.360 & 0.344 & -1.377 \end{bmatrix}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.

    
    Each feature now has $\mu \approx 0$, $\sigma^2 \approx 1$.

??? example "Step 4: Scale and shift"
    
    Learnable parameters: $\gamma = [1.5, 0.8, 2.0]$, $\beta = [0.2, -0.1, 0.5]$.
    
    $$y_i = \gamma \odot \hat{z}_i + \beta$$

    
    Sample 1 output: $[1.5 \times 0.470 + 0.2, 0.8 \times (-0.709) - 0.1, 2.0 \times 1.377 + 0.5]$

    $$= [0.905, -0.667, 3.254]$$

    
    The network can learn to undo normalization ($\gamma = \sigma$, $\beta = \mu$ for identity mapping).

??? example "Step 5: Inference with running averages"
    
    During training, maintain running statistics (momentum = 0.9):
    
    $$\mu_{\text{run}} \leftarrow 0.9 \times \mu_{\text{run}} + 0.1 \times \mu_{\text{batch}}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    After 100 batches: $\mu_{\text{run}} = [0.68, 0.41, 0.52]$, $\sigma^2_{\text{run}} = [1.12, 1.38, 3.21]$
    
    At inference (single sample $z = [0.5, 1.2, -0.8]$):

    $$y = \gamma \odot \frac{z - \mu_{\text{run}}}{\sqrt{\sigma^2_{\text{run}} + \epsilon}} + \beta$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, this formula controls how much individual information can leak. Stronger privacy hides people better but adds more noise; weaker privacy keeps answers cleaner but protects less.


    $$= [1.5 \cdot (-0.170) + 0.2, 0.8 \cdot 0.672 - 0.1, 2.0 \cdot (-0.737) + 0.5] = [-0.055, 0.438, -0.974]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Without running averages, a single sample would use its own mean (itself) → zero output → broken prediction.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "According to modern understanding, what is the primary mechanism by which batch normalization improves training?", "options": ["It reduces internal covariate shift by stabilizing activation distributions", "It smooths the loss landscape, making the optimization more Lipschitz smooth and enabling larger learning rates", "It decorrelates activations across neurons, reducing redundancy", "It acts as a strong regularizer similar to dropout, preventing overfitting"], "correct": 1, "explanation": "Santurkar et al. (2018) showed that the internal covariate shift hypothesis is largely incorrect. BatchNorm&#39;s main benefit is smoothing the loss landscape — making the loss function more Lipschitz smooth — which allows the optimizer to take larger steps more reliably."}, {"question": "Why must you call model.eval() at inference time when using batch normalization?", "options": ["To disable the learnable gamma and beta parameters", "To switch from using batch statistics (mean/var) to using the running averages accumulated during training", "To prevent gradient computation and save memory", "To change the momentum of the exponential moving average"], "correct": 1, "explanation": "During training, BatchNorm normalizes using the current mini-batch&#39;s mean and variance. At inference, it must use the running averages computed during training to produce deterministic, batch-independent outputs. Forgetting model.eval() causes the model to use batch statistics, leading to different outputs for the same input depending on what else is in the batch."}, {"question": "RMSNorm removes the mean-centering step from LayerNorm. Why is this a valid simplification in modern deep residual networks?", "options": ["Mean centering was proven to have no mathematical effect on normalization", "In well-initialized deep residual networks, activations are already approximately zero-mean, so the re-centering step provides minimal benefit while adding computational cost", "RMSNorm adds a different compensation mechanism that replaces mean centering", "Mean centering causes gradient instability in networks deeper than 20 layers"], "correct": 1, "explanation": "With proper weight initialization and residual connections, activations in deep networks tend to be approximately zero-centered. The mean-subtraction step in LayerNorm therefore contributes little while adding ~10-15% computational overhead. RMSNorm preserves activation direction while only normalizing magnitude."}, {"question": "In a transformer, why is LayerNorm preferred over BatchNorm?", "options": ["LayerNorm has fewer parameters than BatchNorm", "LayerNorm is computationally faster than BatchNorm", "LayerNorm computes statistics per sample over features, making it independent of batch size and compatible with variable-length sequences and attention masks", "BatchNorm cannot be placed before attention layers due to architectural constraints"], "correct": 2, "explanation": "BatchNorm normalizes across the batch dimension for each feature, which requires consistent batch composition and breaks with variable-length sequences and attention masks. LayerNorm normalizes across features for each sample independently, making it batch-size-agnostic and compatible with the variable-length, masked nature of transformer inputs."}, {"question": "What is the relationship between GroupNorm with G=1, G=C, and LayerNorm/InstanceNorm?", "options": ["G=1 is equivalent to InstanceNorm and G=C is equivalent to LayerNorm", "G=1 is equivalent to LayerNorm and G=C is equivalent to InstanceNorm", "Both G=1 and G=C produce identical results to each other but differ from both LayerNorm and InstanceNorm", "GroupNorm with any value of G is mathematically distinct from both LayerNorm and InstanceNorm"], "correct": 1, "explanation": "When G=1, all channels are in one group and normalization is computed over all channels plus spatial dims for each sample — this is LayerNorm. When G=C, each channel is its own group and normalization is per-channel per-sample — this is InstanceNorm. GroupNorm generalizes both as special cases."}]'></div>

<div class="flashcard-deck" data-deck-id="batch-normalization" data-cards='[
  {"front": "What is the primary mechanism by which batch normalization improves training according to modern research?", "back": "Batch normalization smooths the loss landscape, making it more Lipschitz smooth. This allows larger learning rates. The original internal covariate shift hypothesis has been largely debunked."},
  {"front": "Why must you call model.eval() at inference with batch normalization?", "back": "Training uses current mini-batch mean and variance. Inference must use running averages accumulated during training for deterministic, batch-independent outputs. Forgetting causes outputs to vary with batch composition."},
  {"front": "Why is RMSNorm a valid simplification of LayerNorm in modern residual networks?", "back": "With proper initialization and residual connections, activations are approximately zero-mean, so LayerNorm mean-centering provides minimal benefit. RMSNorm preserves direction while normalizing magnitude, running 10-15% faster."},
  {"front": "Why is LayerNorm preferred over BatchNorm in transformers?", "back": "LayerNorm computes statistics per sample over features, making it independent of batch size and compatible with variable-length sequences and attention masks. BatchNorm breaks with these patterns."},
  {"front": "What normalization is equivalent to GroupNorm with G=1 and G=C?", "back": "With G=1, GroupNorm equals LayerNorm (all channels in one group). With G=C, it equals InstanceNorm (each channel its own group). GroupNorm generalizes both as special cases."},
  {"front": "What happens to BatchNorm when batch size is very small?", "back": "Batch statistics become extremely noisy and unreliable. Alternatives like LayerNorm or GroupNorm are preferred as they compute statistics per sample rather than across the batch."},
  {"front": "Why do pre-norm transformers train more stably than post-norm transformers?", "back": "Pre-norm applies LayerNorm before each sub-layer, allowing gradients to flow directly through the residual path. Post-norm applies it after the residual, impeding gradient flow in very deep models."}
]'></div>

