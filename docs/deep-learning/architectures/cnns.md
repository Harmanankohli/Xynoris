---
title: Convolutional Neural Networks
tags:
  - deep-learning
  - architectures
  - cnns
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Convolutional Neural Networks

CNNs exploit spatial structure in data by sliding learnable filters across the input, detecting local patterns like edges, textures, and shapes that compose into higher-level features at deeper layers.

## TL;DR

CNNs are the backbone of computer vision — and despite Vision Transformers' rise, they remain critical for production systems where efficiency matters. They apply shared filters across spatial dimensions to detect local patterns, use pooling for spatial invariance, and stack layers to learn hierarchical features from edges to objects.

## Intuition

Imagine looking at a photo through a small magnifying glass. You scan the image piece by piece, noting local features — an edge here, a corner there. As you combine these local observations, you build up a picture of larger structures: eyes, noses, faces. A CNN does exactly this: small filters scan the image, and successive layers combine local detections into increasingly global understanding.

The key insight is **weight sharing** — the same filter detects a vertical edge whether it appears in the top-left or bottom-right corner. This massively reduces parameters compared to a fully connected network and gives CNNs their translation equivariance property.

## How It Works

### Convolutional Layer

A convolutional layer slides a set of learnable filters across the input. Each filter has shape $(C_{in}, k_h, k_w)$ where $C_{in}$ is the number of input channels and $k_h \times k_w$ is the kernel size. At each spatial position, the filter computes a dot product with the local patch, producing one value in the output feature map.

For an input of shape $(C_{in}, H, W)$ with $C_{out}$ filters, the output has shape $(C_{out}, H', W')$ where $H'$ and $W'$ depend on the kernel size, padding, and stride.

**Key hyperparameters:**
- **Stride**: Step size of the filter. Stride 2 halves spatial dimensions.
- **Padding**: Zeros added around the border. "Same" padding preserves spatial dimensions.
- **Dilation**: Gaps between kernel elements, expanding the receptive field without adding parameters.

### Pooling Layer

Pooling reduces spatial dimensions by summarizing local regions:
- **Max pooling**: Takes the maximum value in each window. Captures the most activated feature.
- **Average pooling**: Takes the mean. Smooths out activations.
- **Global average pooling**: Averages the entire feature map into a single value per channel. Commonly used to replace fully connected layers before the classifier.

### Building Blocks

A typical CNN block follows **Conv → BatchNorm → ReLU**. Modern architectures stack these blocks with increasing channels and decreasing spatial dimensions:

```text
Input (3, 224, 224)
  → Conv 64 filters, 3×3, pad=1  →  (64, 224, 224)
  → MaxPool 2×2, stride 2        →  (64, 112, 112)
  → Conv 128 filters, 3×3, pad=1 →  (128, 112, 112)
  → MaxPool 2×2, stride 2        →  (128, 56, 56)
  → ...
  → GlobalAvgPool                 →  (512,)
  → FC → Softmax                  →  (num_classes,)
```

### Classic Architectures

| Architecture | Key Innovation | Year |
|---|---|---|
| **LeNet-5** | First practical CNN for digit recognition | 1998 |
| **AlexNet** | ReLU, dropout, GPU training, data augmentation | 2012 |
| **VGGNet** | Deeper networks with only 3×3 filters | 2014 |
| **GoogLeNet/Inception** | Multi-scale feature extraction via parallel branches | 2014 |
| **ResNet** | Skip connections enabling 100+ layer networks | 2015 |
| **EfficientNet** | Compound scaling of depth, width, and resolution | 2019 |

### Residual Connections (ResNets)

ResNets introduced skip connections that solve the degradation problem in deep networks:

$$y = F(x, \{W_i\}) + x$$

???+ eli5 "🧸 Explain Like I'm 5"
    A ResNet block says: "Before I try to transform the input, let me just pass it through unchanged — that is the **+ x** part — and then add whatever improvements I can on top." The function **F(x)** only needs to learn the difference between what the input is and what it should be. If the best thing to do is nothing, **F(x)** just learns to output zero, and the input passes through unchanged. This skip connection creates a highway for gradients, which is why ResNets can be trained with hundreds of layers without the signal dying out.

where $F(x)$ is the learned residual mapping. Instead of learning the full mapping $H(x)$, the network learns the residual $F(x) = H(x) - x$. If identity is optimal, the network can easily learn $F(x) = 0$.

## Key Equations

### Convolution Operation

For a single filter $W$ with bias $b$ applied to input $X$:

$$Y[i, j] = b + \sum_{c=0}^{C_{in}-1} \sum_{m=0}^{k_h-1} \sum_{n=0}^{k_w-1} W[c, m, n] \cdot X[c, \, s \cdot i + m, \, s \cdot j + n]$$

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a tiny magnifying glass with a grid of numbers on it — that is your filter **W**. You slide it across a photo **X**, and at each spot you multiply overlapping numbers and add them all up, plus a bias **b**. The triple sum over **c**, **m**, and **n** means you are looking across every color channel and every position inside the filter window. The stride **s** controls how far you hop each time. The result is a single number **Y[i, j]** in the output feature map — one "yes, I found that pattern here" signal.

**Variables:**
- $X[c, h, w]$: Input activation at channel $c$, position $(h, w)$
- $W[c, m, n]$: Filter weight at channel $c$, offset $(m, n)$
- $Y[i, j]$: Output at position $(i, j)$
- $s$: Stride
- $C_{in}$: Number of input channels
- $k_h, k_w$: Kernel height and width

### Output Size

The output spatial dimensions shrink predictably based on the input size, kernel size, padding, and stride:

$$H' = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1$$

???+ eli5 "🧸 Explain Like I'm 5"
    The output size formula **H′ = ⌊(H + 2p − k) / s⌋ + 1** tells you how many spots the magnifying glass can visit. The original height **H** gets padded by **p** on each side, then the filter of size **k** eats up **k − 1** pixels at a time, and the stride **s** says how far to jump. The floor division means any leftover pixels that are too small for a full hop get discarded. This is why a 224×224 image shrinks to 112×112 after a stride-2 convolution.

**Variables:**
- $H$: Input height
- $p$: Padding
- $k$: Kernel size
- $s$: Stride

### Parameters per Conv Layer

Each convolutional layer adds a specific number of trainable parameters based on its filter dimensions:

$$\text{Params} = C_{out} \times (C_{in} \times k_h \times k_w + 1)$$

???+ eli5 "Touchable Explain Like I'm 5"
    Every filter has **C_in × k_h × k_w** weight numbers — one for each color channel and each pixel in the window — plus **1** bias. That gives one filter's worth of parameters. Multiply by **C_out** because you have that many filters, each looking for a different pattern. That is the total price in learnable numbers for the layer. Even though the filter slides over thousands of positions, the same weights are reused everywhere — that is weight sharing, and it is what makes CNNs efficient.

The receptive field then grows with each additional layer:

### Receptive Field Growth

After $L$ layers with kernel size $k$:

$$RF_L = 1 + L \times (k - 1)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Each layer widens the window the network can see. A single 3×3 filter sees a 3×3 patch — that is a receptive field of **1 + 1×(3−1) = 3**. Stack two 3×3 layers and the second layer sees through the first, expanding the view to **1 + 2×(3−1) = 5**. The formula **RF_L = 1 + L×(k−1)** captures this: every new layer adds **k−1** to the window. Pooling layers with stride 2 accelerate this growth even faster.

With stride-2 pooling every $N$ layers, the receptive field grows much faster.

## Code Implementation

### PyTorch

```python
import torch
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + residual)
```

### From Scratch (NumPy)

```python
import numpy as np

def conv2d_forward(X, W, b, stride=1, pad=0):
    """
    X: (C_in, H, W) input
    W: (C_out, C_in, kH, kW) filters
    b: (C_out,) bias
    Returns: (C_out, H_out, W_out)
    """
    if pad > 0:
        X = np.pad(X, ((0, 0), (pad, pad), (pad, pad)), mode='constant')

    C_in, H, W_in = X.shape
    C_out, _, kH, kW = W.shape
    H_out = (H - kH) // stride + 1
    W_out = (W_in - kW) // stride + 1

    # Unroll into matrix multiply for efficiency
    cols = np.zeros((C_in * kH * kW, H_out * W_out))
    col_idx = 0
    for i in range(0, H - kH + 1, stride):
        for j in range(0, W_in - kW + 1, stride):
            patch = X[:, i:i+kH, j:j+kW].reshape(-1)
            cols[:, col_idx] = patch
            col_idx += 1

    W_flat = W.reshape(C_out, -1)        # (C_out, C_in*kH*kW)
    out = W_flat @ cols + b.reshape(-1, 1) # (C_out, H_out*W_out)
    return out.reshape(C_out, H_out, W_out)


def max_pool2d(X, pool_size=2, stride=2):
    C, H, W = X.shape
    H_out = (H - pool_size) // stride + 1
    W_out = (W - pool_size) // stride + 1
    out = np.zeros((C, H_out, W_out))

    for i in range(H_out):
        for j in range(W_out):
            h_start, w_start = i * stride, j * stride
            patch = X[:, h_start:h_start+pool_size, w_start:w_start+pool_size]
            out[:, i, j] = np.max(patch, axis=(1, 2))
    return out
```

## Interview Angle

**What interviewers ask:**
- "Why do CNNs work better than fully connected networks for images?" — Weight sharing reduces parameters; spatial structure is preserved; translation equivariance is built in.
- "What is the receptive field of layer $L$?" — The region in the input that affects a single output neuron. Grows with depth and kernel size.
- "Explain ResNets. Why do skip connections help?" — They solve vanishing gradients and the degradation problem by making it easy to learn identity mappings.
- "How does 1×1 convolution work?" — It's a per-pixel fully connected layer across channels. Used for channel mixing and dimensionality reduction (Inception, ResNet bottleneck).

**What they look for:**
- Understanding of parameter sharing and its implications
- Ability to compute output dimensions given kernel/stride/padding
- Knowledge of why modern architectures made specific design choices
- Understanding of inductive biases: locality, translation equivariance, hierarchy

## Common Follow-Up Questions

1. **What's the difference between valid, same, and full padding?** — Valid: no padding, output shrinks. Same: pad to keep output size equal to input (with stride 1). Full: pad enough that every input pixel is visited $k$ times.
2. **Why use 3×3 filters instead of larger ones?** — Two 3×3 layers have the same receptive field as one 5×5 but with fewer parameters ($2 \times 9 = 18$ vs $25$ per channel pair) and more non-linearity.
3. **How do depthwise separable convolutions work?** — Split into depthwise (one filter per channel) and pointwise (1×1 conv). Reduces computation from $O(C_{in} \cdot C_{out} \cdot k^2)$ to $O(C_{in} \cdot k^2 + C_{in} \cdot C_{out})$.
4. **When would you use a CNN vs a Vision Transformer?** — CNNs for small datasets, edge deployment, strong local structure. ViTs for large-scale data where global attention matters and compute is available.

## Common Mistakes & Misconceptions

- **Confusing convolution with cross-correlation**: Deep learning frameworks actually implement cross-correlation (no kernel flipping). True mathematical convolution flips the kernel. This doesn't matter since the weights are learned.
- **Forgetting to account for bias in parameter counts**: A conv layer with $C_{out}$ filters has $C_{out}$ bias terms in addition to the weight tensor.
- **Assuming pooling is always necessary**: Modern architectures (ResNet, EfficientNet) use stride-2 convolutions instead of pooling for downsampling, which is learnable.
- **Thinking CNNs can't handle global context**: They can, through deep stacking that expands the receptive field. They just can't attend to distant positions as efficiently as Transformers.
- **Not normalizing inputs**: CNNs are sensitive to input scale. Always normalize pixel values (e.g., to [0, 1] or standardize per channel).

## Connections

- **[Transformers](transformers.md)**: Vision Transformers (ViT) challenge CNN dominance in image tasks by using self-attention over image patches.
- **[Attention Mechanisms](attention-mechanisms.md)**: Convolution can be viewed as a restricted form of attention with a fixed local window.
- **[Regularization](../../ml-fundamentals/regularization.md)**: Dropout, weight decay, and data augmentation are critical for training deep CNNs.
- **[Data Augmentation](../training-practices/data-augmentation.md)**: CNNs benefit enormously from augmentation strategies like random crops, flips, and color jitter.

## Where to go next

- Continue your journey with [Transformers for Vision](transformers.md)
- Explore [Attention Mechanisms](attention-mechanisms.md)
- See [Data Augmentation Techniques](../training-practices/data-augmentation.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is weight sharing in CNNs and why does it matter?", "options": ["All layers share the same weights to reduce memory", "The same filter is applied at every spatial position, massively reducing parameters compared to fully connected networks and providing translation equivariance", "Weights are shared between the encoder and decoder", "Weight sharing means using the same learning rate for all parameters"], "correct": 1, "explanation": "Weight sharing means the same filter detects a pattern (e.g., a vertical edge) regardless of where it appears in the image. This reduces parameters from O(H·W·H·W) to O(k²), provides translation equivariance (a shifted input produces a shifted output), and acts as a strong regularization."}, {"question": "Why do modern architectures prefer stacking two 3×3 filters instead of using a single 5×5 filter?", "options": ["3×3 filters are faster to implement in CUDA", "Two 3×3 layers have the same receptive field as one 5×5 but with fewer parameters (18 vs 25 per channel pair) and additional non-linearity", "5×5 filters cause numerical instability", "3×3 filters can capture larger patterns than 5×5 filters"], "correct": 1, "explanation": "Two stacked 3×3 convolutions have a receptive field of 5×5 (each adds k-1=2), but use 2×9=18 parameters per channel pair instead of 25. They also add an extra non-linear activation between layers, increasing the network&#39;s expressive power."}, {"question": "What problem do skip connections in ResNets solve?", "options": ["They reduce the number of parameters in the network", "They solve the degradation problem by making it easy to learn identity mappings, allowing gradients to flow directly through the skip path", "They eliminate the need for batch normalization", "They make the network wider instead of deeper"], "correct": 1, "explanation": "Without skip connections, very deep networks suffer from degradation — adding layers hurts training performance, not just overfitting. Skip connections let the network learn F(x) = H(x) - x (the residual). If identity is optimal, F(x)=0 is easy to learn, and gradients flow unimpeded through the skip path."}, {"question": "What is the output size formula for a convolution with input height H, padding p, kernel k, and stride s?", "options": ["(H + p - k) / s", "⌊(H + 2p - k) / s⌋ + 1", "H / s + 1", "(H - k) × s + 2p"], "correct": 1, "explanation": "The output height is ⌊(H + 2p - k) / s⌋ + 1. The +2p accounts for padding on both sides, -k accounts for the kernel footprint, division by s gives the number of valid positions, and +1 accounts for the first position. This formula works for any combination of these hyperparameters."}, {"question": "What is a 1×1 convolution used for in CNN architectures?", "options": ["To detect edges in the input", "It acts as a per-pixel fully connected layer across channels, used for channel mixing and dimensionality reduction", "To reduce the spatial dimensions of the feature map", "To implement pooling operations"], "correct": 1, "explanation": "A 1×1 convolution computes a weighted sum across all input channels at each spatial location, acting as a per-pixel fully connected layer. It is used for channel mixing and dimensionality reduction in architectures like Inception (reducing channel count before expensive convolutions) and ResNet bottleneck blocks."}]'></div>
