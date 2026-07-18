---
title: "Semantic Segmentation"
tags:
  - computer-vision
  - segmentation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Semantic Segmentation

## TL;DR

Semantic segmentation assigns a class label to every pixel in an image — road, sky, pedestrian, car, all at pixel level. The field moved from fully convolutional networks (FCN) that replaced dense layers with 1×1 convolutions, to encoder-decoder architectures (U-Net) that preserve spatial detail via skip connections, to dilated convolution backbones (DeepLab) that capture multi-scale context. For autonomous driving and medical imaging, segmentation is the critical perception task. Modern systems operate at video frame rates on embedded hardware, but require careful architecture design to balance resolution and speed.

## Intuition

Classification tells you "there's a car in this image." Detection tells you "there's a car at this bounding box." Segmentation tells you exactly which pixels belong to the car — every contour and crevice. This pixel-level output demands architectures that preserve spatial resolution, unlike classification nets that pool away spatial information.

The fundamental insight of fully convolutional networks is elegant: any classification network can be turned into a segmentation network by replacing fully connected layers with 1×1 convolutions and then upsampling the coarse feature map back to the input resolution.

!!! tip "Analogy"
    Semantic segmentation is like coloring inside very precise lines — but you have to figure out where the lines are first. The encoder shrinks the image to understand "what's where" at a high level. The decoder expands it back to full resolution, using skip connections from the encoder to help the decoder place boundaries accurately. It's like drawing a map: first sketch the rough regions, then trace the borders carefully using your original sketch as reference.

## Key Equations

### 1. Pixel-wise Cross-Entropy Loss

The standard loss for segmentation treats each pixel as an independent classification:

$$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{C} y_{i,c} \log(p_{i,c})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Segmentation turns every pixel into a classification question: "is this pixel part of the
    road, a car, a person, or the sky?" Pixel-wise cross-entropy just runs that classification
    for every pixel independently and averages the losses. For each pixel i, the loss rewards
    how confidently the model predicted the correct class — log(p_{i,correct}) is large (close
    to zero) when confidence is high, and very negative when confidence is low or the model
    chose the wrong class. You sum over all C classes (though only the true class contributes
    since y_{i,c}=1 only for c=correct) and average across all N pixels. The weakness: if
    90% of pixels are background, the model can score well by just predicting background.

where $N$ is the total number of pixels and $C$ is the number of classes. $y_{i,c} = 1$ if pixel $i$ belongs to class $c$, else 0.

Read this as: average the negative log-probability assigned to the correct class across all pixels. A confident correct prediction (p = 0.9) contributes 0.105; a very wrong one (p = 0.001) contributes 6.9.

| Symbol | Meaning |
|---|---|
| $N$ | total pixels in the batch |
| $C$ | number of classes |
| $p_{i,c}$ | predicted probability that pixel $i$ is class $c$ |

**Mini-example:** 2 pixels, 3 classes. Pixel 1: true class = car, prediction = [0.8, 0.1, 0.1]. Pixel 2: true class = road, prediction = [0.2, 0.7, 0.1]. Loss = -(log(0.8) + log(0.7)) / 2 = -( -0.223 + -0.357 ) / 2 = 0.29.

???+ eli5 "🧸 Explain Like I'm 5"
    For every single tiny square in the picture, you ask the network "what color/shape is this?" and it guesses. If it's right (high probability on the correct label), the loss is small. If it's wrong, the loss is big. Then you average across ALL squares. The network learns to be right about every single square, not just the big ones in the middle. It's nitpicky — it cares about every pixel down to the edges.

### 2. Dice Loss

Common in medical imaging where class imbalance is severe:

$$\text{Dice} = \frac{2 \sum_{i} y_i p_i}{\sum_i y_i + \sum_i p_i}, \quad \mathcal{L}_{\text{Dice}} = 1 - \text{Dice}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine two overlapping blobs painted on a canvas — the ground truth blob and your
    prediction blob. The Dice score measures how much they overlap relative to their total size.
    The numerator 2·Σy_i·p_i counts the pixels where both are positive (the overlap), doubled.
    The denominator adds up both blobs' pixel counts. Perfect overlap = Dice of 1 = zero loss.
    No overlap = Dice of 0 = loss of 1. Unlike pixel-wise CE, Dice doesn't care how many
    background pixels you got right — it focuses only on the foreground object. This makes it
    much better for medical imaging where the tumor might be 2% of the image: a model that
    ignores the tumor scores 98% accuracy on CE but 0 on Dice.

Read this as: measure overlap between prediction and ground truth, weighted by the harmonic mean of their sizes. Dice of 1 = perfect overlap; 0 = no overlap.

| Symbol | Meaning |
|---|---|
| $y_i$ | ground truth binary mask for class |
| $p_i$ | predicted probability for class |

**Mini-example:** Ground truth has 100 positive pixels. Model predicts 80 positive pixels, of which 60 overlap. Dice = 2×60 / (100 + 80) = 120 / 180 = 0.667.

## How It Works

### Fully Convolutional Networks (FCN)

FCN replaces the fully connected layers of a classification CNN (e.g., VGG-16) with 1×1 convolutions, preserving spatial coordinates. The coarse prediction is then upsampled back to the input size via **transposed convolution** (learnable upsampling). Skip connections fuse predictions from intermediate layers to recover fine detail — FCN-32s (single 32× upsampling) is coarse; FCN-8s (summing features from pool3, pool4, pool5 before upsampling) recovers much more detail.

### U-Net

U-Net introduced a symmetric encoder-decoder with **skip connections** that concatenate encoder feature maps to the corresponding decoder stage. This gives the decoder direct access to high-resolution features, critical for localization. The architecture is named for its U shape:

```mermaid
graph TD
    subgraph Encoder["Encoder (Contracting)"]
        A[Input H×W] --> B[Conv+Pool → H/2]
        B --> C[Conv+Pool → H/4]
        C --> D[Conv+Pool → H/8]
        D --> E[Bottleneck H/16]
    end
    subgraph Decoder["Decoder (Expanding)"]
        E --> F[UpConv + Skip → H/8]
        F --> G[UpConv + Skip → H/4]
        G --> H[UpConv + Skip → H/2]
        H --> I[Conv 1×1 → H]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

U-Net was designed for biomedical image segmentation where:
- Training data is scarce (skip connections provide strong gradient flow)
- Precise localization is required (high-res features are preserved)
- Boundaries matter (concatenation preserves edge information)

### DeepLab

DeepLab's key contribution is **atrous (dilated) convolution** for dense feature extraction. Instead of pooling feature maps down and up (which loses detail), DeepLab keeps high-resolution feature maps and uses dilated convolutions to maintain large receptive fields.

**Atrous Spatial Pyramid Pooling (ASPP):** Parallel dilated convolutions with different dilation rates (e.g., 1, 6, 12, 18) are applied to the same feature map and concatenated. This captures multi-scale context without downsampling — objects at different scales activate different dilation rates.

DeepLabV3+ adds a decoder module to refine segmentation boundaries, achieving state-of-the-art results on PASCAL VOC and Cityscapes.

## Code Implementation

```python
import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    """Two conv layers with batch norm and ReLU."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(x)))

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        # Encoder
        self.enc1 = ConvBlock(in_channels, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)
        self.pool = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)

        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = ConvBlock(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = ConvBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = ConvBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64)

        self.final = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        # Encoder with skip connections
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        # Decoder with skips
        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.final(d1)
```

### Using a Pretrained DeepLab Model

```python
import torchvision.models.segmentation as seg

model = seg.deeplabv3_resnet101(pretrained=True)
model.eval()

with torch.no_grad():
    output = model(input_tensor)  # dict with 'out' key
    logits = output['out']        # (1, C, H, W)
    pred = logits.argmax(dim=1)   # (1, H, W) class indices per pixel
```

## Interview Angle

**What interviewers ask:**

- "How does a fully convolutional network differ from a CNN used for classification?"
- "Explain the role of skip connections in U-Net."
- "What is the purpose of dilated convolutions in DeepLab?"
- "How would you handle class imbalance in segmentation (e.g., 99% background, 1% foreground)?"
- "What is the trade-off between upsampling methods (bilinear vs transposed conv)?"
- "How do you evaluate a segmentation model?"

**What they look for:**
- Understanding that segmentation requires preserving spatial resolution, which is fundamentally at odds with classification networks that pool aggressively
- Knowledge of the three paradigm shifts: FCN (fully conv), U-Net (skip connections), DeepLab (dilated conv + ASPP)
- Ability to reason about evaluation: IoU per class, mean IoU, boundary F1

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Treating segmentation as independent pixel classification. Despite the per-pixel loss, the network learns spatial context through large receptive fields. Isolated pixel predictions are not independent.
    - **Mistake:** Using transposed convolution without checking for checkerboard artifacts. Transposed conv can produce uneven overlap when kernel size is not divisible by stride. Bilinear upsampling + regular convolution avoids this.
    - **Mistake:** Ignoring boundary quality. Mean IoU doesn't capture boundary accuracy. For medical images or autonomous driving, boundary F1 or Hausdorff distance matters.
    - **Mistake:** Training with only cross-entropy on highly imbalanced data. Use class weights, Dice loss, or focal loss.

## Connections

- **Prerequisite:** [Convolutional Neural Networks](../architectures/cnns.md) — FCNs repurpose classification backbones for segmentation
- **Related:** [Instance Segmentation](instance-segmentation.md) — Adds per-instance object discrimination to pixel labeling
- **Related:** [Depth Estimation](depth-estimation.md) — Also a dense prediction task, often uses similar encoder-decoder architectures
- **System Design:** [Object Detection Systems](../../ml-system-design/computer-vision/object-detection-systems.md) — Segmentation in autonomous driving for drivable area detection

## References

- [Fully Convolutional Networks for Semantic Segmentation](https://arxiv.org/abs/1411.4038) — Long et al., 2014
- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597) — Ronneberger et al., 2015
- [DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs](https://arxiv.org/abs/1606.00915) — Chen et al., 2016
- [Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1802.02611) — Chen et al., 2018

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key architectural difference between a classification CNN and a fully convolutional network (FCN) for segmentation?", "options": ["FCNs use larger kernel sizes", "FCNs replace fully connected layers with 1x1 convolutions, preserving spatial coordinates for pixel-level prediction", "FCNs use more pooling layers", "FCNs cannot use pretrained backbones"], "correct": 1, "explanation": "Classification CNNs end with fully connected layers that discard spatial structure. FCNs replace these with 1x1 convolutions, producing a spatial output map that can be upsampled to the original image resolution for per-pixel classification."}, {"question": "What is the purpose of skip connections in U-Net?", "options": ["To reduce the number of parameters", "To concatenate high-resolution encoder features with decoder features, helping the decoder recover fine spatial detail lost during downsampling", "To enable deeper networks without vanishing gradients", "To connect the input directly to the output"], "correct": 1, "explanation": "U-Net skip connections copy feature maps from the encoder to the corresponding decoder stage. This gives the decoder access to high-resolution spatial information that was lost during pooling, enabling precise boundary localization."}, {"question": "How does DeepLab&#39;s Atrous Spatial Pyramid Pooling (ASPP) capture multi-scale context?", "options": ["By training multiple networks at different resolutions", "By applying parallel dilated convolutions with different dilation rates to the same feature map and concatenating the results", "By using kernels of different sizes sequentially", "By randomly sampling pixels at different scales"], "correct": 1, "explanation": "ASPP applies several dilated convolution branches in parallel, each with a different dilation rate. This captures context at multiple scales — small dilation for nearby context, large dilation for far-away context — without downsampling the feature map."}, {"question": "What is a key advantage of Dice loss over cross-entropy for medical image segmentation?", "options": ["Dice loss is faster to compute", "Dice loss directly optimizes IoU and handles class imbalance better by normalizing for the size of the region of interest", "Dice loss requires fewer training epochs", "Dice loss only works for binary segmentation"], "correct": 1, "explanation": "Dice loss directly optimizes overlap, which is often the evaluation metric. It naturally handles extreme class imbalance (e.g., tiny tumor in a large background) because the loss is normalized by the sum of positive predictions and ground truth, so a large background region doesn&#39;t dominate."}, {"question": "What is the receptive field consideration when designing a segmentation network?", "options": ["Receptive field size does not matter for segmentation", "The receptive field must be large enough to capture context for each pixel — otherwise the network cannot distinguish visually similar objects in different contexts", "Smaller receptive fields always give better boundaries", "Larger receptive fields always improve accuracy"], "correct": 1, "explanation": "Each pixel&#39;s prediction depends on its surrounding context. Without sufficient receptive field, a white pixel on a cow could look the same as a white pixel on a sheep. Dilated convolutions (DeepLab) and feature pyramids (U-Net) both address this need for large context while maintaining resolution."}]'></div>

