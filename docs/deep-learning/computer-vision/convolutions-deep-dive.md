---
title: "Convolutions Deep Dive"
tags:
  - computer-vision
  - deep-learning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Convolutions Deep Dive

## TL;DR

The convolution operation is the fundamental building block of deep learning for vision. Beyond the basic sliding-window mechanic, modern architectures use **stride** to downsample, **padding** to control boundary effects, **dilated convolutions** to expand the receptive field without adding parameters, and **depthwise separable convolutions** to decouple spatial and channel mixing. Grasping these variants — and their compute/memory trade-offs — is essential for understanding any modern vision architecture.

## Intuition

A standard convolution has three knobs: stride (how fast you slide), padding (how you handle edges), and kernel size (how wide your view is). But real-world architectures demand more. Dilated convolutions let you see farther without adding parameters — like looking through a telescope with adjustable zoom. Depthwise separable convolutions split the work: first look at each channel independently, then mix channels with a 1×1 filter. This separation is why MobileNet runs on your phone.

!!! tip "Analogy"
    Stride is your step size. Padding is the safety margin around a page's edge when you photocopy. Dilation is the gap between your fingers when you spread them to measure something wide. Depthwise separable is washing dishes in two stages: scrub each plate separately, then rinse them all together. Each design choice trades compute for coverage.

## Key Equations

### 1. Output Spatial Dimensions

The output height and width depend on input dimensions $H, W$, kernel size $k$, padding $p$, and stride $s$:

$$H' = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1$$

<!-- eli5-skip: explained in prose above -->

$$W' = \left\lfloor \frac{W + 2p - k}{s} \right\rfloor + 1$$

<!-- eli5-skip: explained in prose above -->

Read this as: start with the input, add padding on both sides, subtract the kernel's footprint (it takes up $k$ positions), divide by stride (how many positions you skip), add 1 for the starting position.

| Symbol | Meaning |
|---|---|
| $H, W$ | input spatial dimensions |
| $k$ | kernel size (assumed square) |
| $p$ | padding added to each side |
| $s$ | stride |

**Mini-example:** $H=32$, $k=3$, $p=1$, $s=1$ → $H' = (32 + 2 - 3) / 1 + 1 = 32$. Same padding. With $s=2$: $H' = (32 + 2 - 3) / 2 + 1 = 16$. Halved.

???+ eli5 "🧸 Explain Like I'm 5"
    You have a row of 32 tiles. Your footprint covers 3 tiles at once. If you take steps of size 1 (stride = 1) and add 1 imaginary tile on each end (padding = 1), you can step exactly 32 times — every tile gets visited. If you take steps of size 2, you only step 16 times. Padding just gives the edge tiles an imaginary neighbor so they aren't ignored. The formula counts exactly how many steps fit.

### 2. Dilated Convolution

Dilated convolutions introduce a dilation rate $d$, which creates gaps between kernel elements:

$$(I * _d K)[x, y] = \sum_{i=-a}^{a} \sum_{j=-b}^{b} K[i, j] \cdot I[x + d \cdot i, y + d \cdot j]$$

<!-- eli5-skip: explained in prose above -->

where $a = \lfloor k_h / 2 \rfloor$, $b = \lfloor k_w / 2 \rfloor$.

Read this as: the kernel still has $k \times k$ weights, but they now cover a $(d \cdot (k-1) + 1) \times (d \cdot (k-1) + 1)$ region of the input. Dilation $d=1$ is standard convolution.

The effective kernel size becomes:

$$k_{\text{eff}} = d \cdot (k - 1) + 1$$

<!-- eli5-skip: explained in prose above -->

| Symbol | Meaning |
|---|---|
| $d$ | dilation rate |
| $k_{\text{eff}}$ | effective receptive field of the kernel |

**Mini-example:** A 3×3 kernel with dilation $d=2$ has $k_{\text{eff}} = 2 \cdot (3-1) + 1 = 5$. It covers a 5×5 area of the input but still uses only 9 weights.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a comb with 3 teeth. Normally you press the teeth into 3 adjacent grooves (dilation = 1). With dilation = 2, you skip a groove between each tooth — the comb spans 5 grooves but still has only 3 teeth touching. You see a wider area with the same number of teeth! This is great for spotting patterns that are far apart without needing a bigger comb.

### 3. Depthwise Separable Convolution

A standard convolution mixes spatial and channel information simultaneously. Depthwise separable convolution decomposes this into two steps:

**Step 1 — Depthwise:** Apply one filter per input channel (no channel mixing):

$$\text{Depthwise}(X)_{c, i, j} = \sum_{m, n} K_c[m, n] \cdot X[c, i + m, j + n]$$

<!-- eli5-skip: explained in prose above -->

**Step 2 — Pointwise:** Mix channels with a 1×1 convolution:

$$\text{Pointwise}(X)_{c', i, j} = \sum_{c} P_{c', c} \cdot X[c, i, j]$$

<!-- eli5-skip: explained in prose above -->

Read this as: first, each channel is filtered independently (depthwise). Then, a 1×1 convolution projects across channels (pointwise).

| Symbol | Meaning |
|---|---|
| $K_c$ | depthwise kernel for channel $c$ |
| $P$ | pointwise kernel (size 1×1) |

**Parameter comparison:**

| Variant | Parameters | FLOPs |
|---|---|---|
| Standard conv | $C_{\text{in}} \cdot C_{\text{out}} \cdot k^2$ | $C_{\text{in}} \cdot C_{\text{out}} \cdot k^2 \cdot H' \cdot W'$ |
| Depthwise separable | $C_{\text{in}} \cdot k^2 + C_{\text{in}} \cdot C_{\text{out}}$ | $(C_{\text{in}} \cdot k^2 + C_{\text{in}} \cdot C_{\text{out}}) \cdot H' \cdot W'$ |

**Mini-example:** $C_{\text{in}} = 64$, $C_{\text{out}} = 128$, $k = 3$. Standard conv: $64 \times 128 \times 9 = 73,728$ parameters. Depthwise separable: $64 \times 9 + 64 \times 128 = 576 + 8,192 = 8,768$ — roughly 8.4× fewer.

???+ eli5 "🧸 Explain Like I'm 5"
    You have a bunch of different colored markers. Instead of mixing colors while drawing each stroke (standard conv), you first draw the shape in each color separately (depthwise), then you decide how much of each color to blend in the final picture using a separate step (pointwise). You need far fewer new markers because the color-mixing step doesn't care about the shapes — it just mixes what's already there.

## How It Works

### Stride and Padding in Practice

Stride controls the output resolution. Stride 1 preserves spatial dimensions (with appropriate padding). Stride 2 downsamples by roughly 2×. Many modern architectures (ResNet, EfficientNet) use stride-2 convolutions for downsampling instead of pooling layers — this is learnable downsampling.

Padding modes:
- **Valid (no padding):** Output shrinks. $H' = H - k + 1$ (with stride 1).
- **Same (half padding):** Output size equals input size. $p = \lfloor k / 2 \rfloor$.
- **Full padding:** Pad enough that every input pixel participates equally. $p = k - 1$.

### Dilated Convolutions for Aggressive Receptive Field Growth

Dilated convolutions stack efficiently. With dilation rates that grow exponentially (1, 2, 4, 8), the receptive field grows exponentially without increasing parameters. This is the key idea behind **DeepLab's atrous spatial pyramid pooling (ASPP)** — parallel dilated convolutions at different rates capture multi-scale context.

### Depthwise Separable Convolutions for Efficiency

The depthwise-separable pattern is the backbone of mobile-friendly architectures: MobileNet, MobileNetV2 (with inverted residuals), and EfficientNet-Lite. The trade-off is clear: depthwise separable convolutions have fewer parameters and FLOPs, but the decomposition can lose representational power if channels are highly correlated. In practice, widening the network compensates.

## Architecture Patterns

```mermaid
graph LR
    subgraph Standard_Conv["Standard Conv"]
        A1[Input] --> B1[Conv k×k<br/>C_in → C_out<br/>Params: C_in·C_out·k²]
    end
    subgraph Depthwise_Sep["Depthwise Separable"]
        A2[Input] --> B2[Depthwise k×k<br/>1 filter per channel<br/>Params: C_in·k²]
        B2 --> C2[Pointwise 1×1<br/>Mix channels<br/>Params: C_in·C_out]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

### Convolution with Different Strides and Padding

```python
import numpy as np

def conv2d(X, W, b, stride=1, pad=0, dilation=1):
    """
    X: (C_in, H, W) input
    W: (C_out, C_in, kH, kW) filters
    b: (C_out,) bias
    Returns: (C_out, H_out, W_out)
    """
    C_in, H, W_in = X.shape
    C_out, _, kH, kW = W.shape

    # Apply dilation to kernel
    kH_eff = kH + (kH - 1) * (dilation - 1)
    kW_eff = kW + (kW - 1) * (dilation - 1)

    if pad > 0:
        X = np.pad(X, ((0, 0), (pad, pad), (pad, pad)), mode='constant')

    H_pad, W_pad = X.shape[1], X.shape[2]
    H_out = (H_pad - kH_eff) // stride + 1
    W_out = (W_pad - kW_eff) // stride + 1

    out = np.zeros((C_out, H_out, W_out))
    for c_out in range(C_out):
        for i in range(H_out):
            for j in range(W_out):
                h_start = i * stride
                w_start = j * stride
                # Extract patch with dilation
                patch = X[:, h_start:h_start + kH_eff:dilation,
                          w_start:w_start + kW_eff:dilation]
                out[c_out, i, j] = np.sum(patch * W[c_out]) + b[c_out]
    return out
```

### Depthwise Separable Convolution

```python
def depthwise_separable_conv2d(X, W_depth, W_point, b_depth, b_point,
                                stride=1, pad=0):
    """
    W_depth: (C_in, 1, kH, kW) — one filter per input channel
    W_point: (C_out, C_in, 1, 1) — pointwise
    """
    # Depthwise: group=C_in convolution
    C_in = X.shape[0]
    depth_out = np.zeros_like(X) if stride == 1 else \
                np.zeros((C_in, X.shape[1] // stride, X.shape[2] // stride))
    for c in range(C_in):
        depth_out[c] = conv2d(X[c:c+1], W_depth[c:c+1],
                              b_depth[c:c+1], stride, pad, dilation=1)

    # Pointwise: 1x1 convolution
    H_out, W_out = depth_out.shape[1], depth_out.shape[2]
    X_flat = depth_out.reshape(C_in, -1)  # (C_in, H_out*W_out)
    W_flat = W_point.reshape(W_point.shape[0], -1)  # (C_out, C_in)
    out = W_flat @ X_flat + b_point.reshape(-1, 1)
    return out.reshape(-1, H_out, W_out)
```

## Interview Angle

**What interviewers ask:**

- "Calculate the output size for a conv layer with input 64×64, kernel 5, pad 2, stride 2." — Tests whether you know the formula. Walk through: (64 + 4 - 5) / 2 + 1 = 32.
- "What's the difference between using stride-2 convolution versus max pooling for downsampling?" — Conv is learnable; pooling is fixed. Modern architectures favor stride-2 conv.
- "Explain when you'd use dilated convolutions and why." — When you need large receptive field without downsampling (semantic segmentation).
- "Why are depthwise separable convolutions more efficient, and when do they fail?" — Fewer params and FLOPs, but may underfit when input channels carry complementary information that needs joint spatial processing.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Confusing dilated convolution with transposed (deconvolution). Dilation inserts zeros between kernel elements; transposed convolution inserts zeros between input pixels and is used for upsampling.
    - **Mistake:** Thinking depthwise separable convolution always matches standard conv accuracy. On small models or data, the parameter reduction can hurt capacity. Widening the network usually compensates.
    - **Mistake:** Forgetting to account for dilation in output size calculation. The effective kernel size $k_{\text{eff}}$ replaces $k$ in the output formula.
    - **Mistake:** Using padding='same' with stride > 1 and expecting exact same dimensions. 'Same' padding with stride 2 gives output size $\lceil H / 2 \rceil$, not exactly $H/2$.

## Connections

- **Prerequisite:** [Image Fundamentals](image-fundamentals.md) — Basic convolution as pixel operation
- **Related:** [Convolutional Neural Networks](../architectures/cnns.md) — CNNs stack the convolution variants described here
- **Next:** [Object Detection](object-detection.md) — How convolution backbones feed detection heads
- **System Design:** [Object Detection Systems](../../ml-system-design/computer-vision/object-detection-systems.md) — Real-time detection requires depthwise separable backbones

## References

- [Convolution arithmetic](https://arxiv.org/abs/1603.07285) — Dumoulin & Visin, 2016
- [MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications](https://arxiv.org/abs/1704.04861) — Howard et al., 2017
- [Multi-Scale Context Aggregation by Dilated Convolutions](https://arxiv.org/abs/1511.07122) — Yu & Koltun, 2015

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the output size for a convolution with input 32×32, kernel 3×3, padding 1, stride 2?", "options": ["32×32", "16×16", "30×30", "15×15"], "correct": 1, "explanation": "H_out = (32 + 2*1 - 3) / 2 + 1 = (31) / 2 + 1 = 15.5 + 1 → floor + 1 = 16. Stride 2 halves the spatial dimensions with same padding."}, {"question": "What does a dilated convolution with dilation rate d achieve?", "options": ["It adds d zeros between input pixels", "It increases the receptive field without adding parameters by spreading kernel elements across a wider area", "It multiplies the number of output channels by d", "It replaces the convolution operation with a different mathematical operation"], "correct": 1, "explanation": "Dilated convolutions insert gaps between kernel elements, so a 3×3 kernel with dilation=2 covers a 5×5 area but still uses only 9 weights. This grows the receptive field without increasing the parameter count or reducing resolution."}, {"question": "Which architectural pattern splits convolution into spatial filtering per channel followed by 1x1 channel mixing?", "options": ["Dilated convolution", "Transposed convolution", "Depthwise separable convolution", "Group convolution"], "correct": 2, "explanation": "Depthwise separable convolution splits the operation into a depthwise step (one filter per channel, spatial-only) and a pointwise step (1×1 convolution, channel-only). This drastically reduces parameters."}, {"question": "How many parameters does a depthwise separable conv3x3 have with C_in=32, C_out=64?", "options": ["32 × 64 × 9 = 18,432", "32 × 9 + 32 × 64 = 2,336", "32 × 9 + 64 × 9 = 864", "32 × 64 = 2,048"], "correct": 1, "explanation": "Depthwise: 32 × 9 = 288 (one 3×3 filter per input channel). Pointwise: 32 × 64 = 2,048 (1×1 mixing). Total: 288 + 2,048 = 2,336. A standard 3×3 conv would use 32 × 64 × 9 = 18,432."}, {"question": "When would you choose a stride-2 convolution over max pooling for downsampling?", "options": ["Never — pooling is always better", "When you want the downsampling to be learnable and let the network decide how to compress spatial information", "When you want fixed downsampling that doesn&#39;t change during training", "Only for the first layer of the network"], "correct": 1, "explanation": "Stride-2 convolutions learn how to downsample (the weights are optimized), while max pooling uses a fixed operation. Modern architectures like ResNet and EfficientNet prefer stride-2 conv because it adds representational capacity at no extra cost in output size."}]'></div>

