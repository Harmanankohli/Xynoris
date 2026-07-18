---
title: "Instance Segmentation"
tags:
  - computer-vision
  - segmentation
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Instance Segmentation

## TL;DR

Instance segmentation combines object detection and semantic segmentation: it detects each object in an image AND produces a pixel-accurate mask for each one. Mask R-CNN is the canonical architecture, extending Faster R-CNN with a parallel mask head that predicts binary masks for each detected instance. Panoptic segmentation (things + stuff) pushes further by unifying instance and semantic segmentation into a single output. Instance segmentation powers applications from autonomous driving (separate masks for each vehicle) to medical imaging (individual cell nuclei) to augmented reality (precise object manipulation).

## Intuition

Semantic segmentation tells you which pixels are "car," but if three cars overlap, it merges them. Instance segmentation makes each car distinct: Car A gets mask 1, Car B gets mask 2, Car C gets mask 3. This requires detecting individual objects first, then segmenting within each detection — a two-stage approach that mirrors human perception: you notice there's a car, then trace its outline.

The crux of Mask R-CNN is the **mask head**: a small FCN applied to each region proposal's feature crop (after RoIAlign) that predicts a binary mask for that instance. The mask is trained only for the ground-truth class — class-agnostic masks are simpler and outperform class-specific ones when combined with a separate classification head.

!!! tip "Analogy"
    Instance segmentation is like an artist who first sketches bounding boxes around all the objects in a scene, then fills in each box with the exact shape and texture of the object inside — and keeps each object on a separate transparent layer. The boxes ensure every instance is found and separated; the filling gives pixel-perfect outlines.

## Key Equations

### 1. Mask R-CNN Multi-Task Loss

Mask R-CNN optimizes three losses jointly:

$$\mathcal{L} = \mathcal{L}_{\text{RPN}} + \mathcal{L}_{\text{cls}} + \mathcal{L}_{\text{box}} + \mathcal{L}_{\text{mask}}$$

where $\mathcal{L}_{\text{mask}}$ is the average binary cross-entropy loss over pixels in each region proposal for the correct class:

$$\mathcal{L}_{\text{mask}} = -\frac{1}{N_{\text{pos}}} \sum_{i} \sum_{j} \left[ y_{ij} \log \hat{y}_{ij} + (1 - y_{ij}) \log(1 - \hat{y}_{ij}) \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    Mask R-CNN plays four games at once: (1) the RPN spots candidate bounding boxes; (2) the
    classifier says what object is in each box; (3) the box head tightens the box around the
    object; (4) the mask head draws a pixel-outline of the object inside its box. The total loss
    is the sum of scores from all four games — the model must simultaneously get good at
    proposing, classifying, localizing, and outlining. The mask loss zeroes in on the outlining:
    for each candidate box that contains a real object, it compares the predicted per-pixel
    foreground/background probability against the true mask, pixel by pixel, using binary
    cross-entropy. Only the mask head for the ground-truth class receives gradient — so the
    network learns a separate mask per class without them interfering with each other.

Read this as: for each positive region proposal (one containing an object), compute pixel-wise binary cross-entropy between the predicted mask and the ground truth mask. The loss is averaged over all positive proposals. Only the $k$-th mask head — corresponding to the ground-truth class — receives gradient. Other mask heads produce no gradient, forcing specialization.

| Symbol | Meaning |
|---|---|
| $\mathcal{L}_{\text{RPN}}$ | RPN objectness + regression loss |
| $\mathcal{L}_{\text{cls}}$ | classification loss (cross-entropy) |
| $\mathcal{L}_{\text{box}}$ | box regression loss (smooth L1) |
| $\mathcal{L}_{\text{mask}}$ | mask prediction loss |
| $y_{ij}$ | ground truth mask pixel at position $(i, j)$ |

**Mini-example:** A region proposal contains a person. Ground truth mask has 400 positive pixels and 600 negative pixels. Model predicts mask logits; after sigmoid, the 400 positive pixels average p=0.85 and 600 negatives average p=0.08. $\mathcal{L}_{\text{mask}}$ = -(400 × log(0.85) + 600 × log(0.92)) / 1000 ≈ 0.16.

???+ eli5 "🧸 Explain Like I'm 5"
    Mask R-CNN plays two games at once. First, it plays "Where's Waldo?" — find each person/car/dog and draw a box around them. Then, for each box, it plays "Paint by numbers" — color in exactly the pixels that belong to that object. The mask loss is like grading a coloring page: for every tiny square that should be filled, you check if it was filled; for every square that should be empty, you check if it was left blank. You only grade the objects (not the background boxes), and each object type has its own grader.

## How It Works

### Mask R-CNN Architecture

```mermaid
graph TD
    A[Image] --> B[CNN Backbone]
    B --> C[Feature Map]
    C --> D[Region Proposal Network]
    D --> E[RoIAlign]
    E --> F[Box Head: Class + Box]
    E --> G[Mask Head: Binary Mask per Instance]
    F --> H[Output: Class + Box + Mask]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Mask R-CNN adds a mask branch parallel to the existing classification and box regression branches. The mask branch is a small FCN applied to each RoI, predicting a $m \times m$ binary mask (typically 28×28). During inference, the predicted mask is upsampled to the RoI's size and thresholded at 0.5.

**RoIAlign** is critical. Faster R-CNN's RoIPool quantizes the region's coordinates (rounding to feature map integer indices), causing misalignment between the mask and the source features. RoIAlign avoids quantization by using bilinear interpolation at sampled points, preserving sub-pixel precision. Without this, mask predictions are off by several pixels — enough to fail at instance separation.

### Panoptic Segmentation

Panoptic segmentation unifies semantic and instance segmentation:

- **Things** — countable objects (cars, people, animals). Predicted with instance segmentation.
- **Stuff** — amorphous regions (sky, road, grass). Predicted with semantic segmentation.

The output is a single map where each pixel gets a pair: `(class_id, instance_id)`. The challenge is resolving conflicts where masks from instance and semantic heads overlap. Typical solution: stuff pixels are predicted only by the semantic head; things pixels are predicted only by the instance head. Any pixel claimed by both goes to the instance head due to higher confidence.

### MaskFormer and Mask2Former

Recent architectures replace the two-stage design with a transformer-based approach. MaskFormer treats segmentation as a mask classification problem: the model predicts $N$ binary masks and $N$ class label distributions, then softly assigns each pixel to the mask with the highest compatibility. This unifies semantic, instance, and panoptic segmentation under a single architecture — a significant simplification over task-specific heads.

## Code Implementation

```python
import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn

# Using a pretrained Mask R-CNN
model = maskrcnn_resnet50_fpn(pretrained=True)
model.eval()

# Inference on a batch of images
images = [torch.randn(3, 480, 640)]  # list of tensors
with torch.no_grad():
    predictions = model(images)

# predictions[0] is a dict with:
#   'boxes': Tensor[N, 4]
#   'labels': Tensor[N]
#   'scores': Tensor[N]
#   'masks': Tensor[N, 1, H, W]  — binary mask logits
```

### Custom Mask Head Implementation

```python
class MaskHead(nn.Module):
    """Simple mask head for a single RoI feature crop."""
    def __init__(self, in_channels, mask_size=28, num_classes=80):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 256, 3, padding=1)
        self.conv2 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv3 = nn.Conv2d(256, 256, 3, padding=1)
        self.conv4 = nn.Conv2d(256, 256, 3, padding=1)
        self.deconv = nn.ConvTranspose2d(256, 256, 2, stride=2)
        self.mask = nn.Conv2d(256, num_classes, 1)

    def forward(self, x):
        # x: (N, C, 14, 14) — RoI-aligned feature
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))
        x = torch.relu(self.deconv(x))  # upsample to 28x28
        return self.mask(x)  # (N, num_classes, 28, 28) — logits
```

## Interview Angle

**What interviewers ask:**

- "How does Mask R-CNN differ from Faster R-CNN?"
- "What is RoIAlign and why is it necessary for instance segmentation?"
- "Explain panoptic segmentation. How do you handle conflicts between instance and semantic predictions?"
- "Why does Mask R-CNN use class-agnostic masks (one binary mask per class) instead of a single multi-class softmax mask?"
- "How would you extend instance segmentation to video?"
- "What is the trade-off between two-stage (Mask R-CNN) and single-stage (YOLACT, SOLO) instance segmentation?"

**What they look for:**
- Understanding that mask features and box features have different spatial requirements — masks need pixel alignment; boxes don't
- Knowledge of RoIAlign as the key innovation that made mask prediction viable
- Ability to reason about the things/stuff distinction and why it matters for panoptic metrics (PQ)

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Not distinguishing between mask resolution and input resolution. Mask R-CNN predicts 28×28 masks regardless of RoI size — accurate enough for most objects but insufficient for high-precision boundary tasks.
    - **Mistake:** Using RoIPool instead of RoIAlign for mask prediction. The quantization destroys the alignment needed for pixel-accurate masks. Always use RoIAlign.
    - **Mistake:** Treating panoptic segmentation as two separate models. A unified architecture (MaskFormer, Panoptic FPN) is simpler and avoids duplicate computation.
    - **Mistake:** Only evaluating mask AP. For panoptic quality (PQ), segmentation quality (SQ) and recognition quality (RQ) matter separately.

## Connections

- **Prerequisite:** [Object Detection](object-detection.md) — Mask R-CNN extends Faster R-CNN with a mask head
- **Related:** [Semantic Segmentation](semantic-segmentation.md) — Semantic segmentation is the "stuff" counterpart to instance segmentation's "things"
- **Next:** [Multi-Object Tracking](multi-object-tracking.md) — Instance masks improve tracking association
- **System Design:** [Video Analysis Pipelines](../../ml-system-design/computer-vision/video-analysis-pipelines.md) — Instance segmentation enables per-object tracking in video

## References

- [Mask R-CNN](https://arxiv.org/abs/1703.06870) — He et al., 2017
- [Panoptic Segmentation](https://arxiv.org/abs/1801.00868) — Kirillov et al., 2018
- [YOLACT: Real-time Instance Segmentation](https://arxiv.org/abs/1904.02689) — Bolya et al., 2019
- [Masked-attention Mask Transformer for Universal Image Segmentation](https://arxiv.org/abs/2112.01527) — Cheng et al., 2021

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key architectural addition in Mask R-CNN compared to Faster R-CNN?", "options": ["A deeper backbone", "A parallel mask head that predicts binary masks for each RoI using a small FCN", "An attention mechanism", "An additional RPN stage"], "correct": 1, "explanation": "Mask R-CNN adds a mask branch parallel to the existing box classification and regression branches. This mask head is a small FCN applied to each RoI-aligned feature crop, predicting a binary mask for each class."}, {"question": "Why does Mask R-CNN use RoIAlign instead of RoIPool?", "options": ["RoIAlign is faster", "RoIAlign uses bilinear interpolation instead of quantization, preserving sub-pixel alignment between the mask and the input features", "RoIAlign produces larger feature maps", "RoIPool does not support class-specific masks"], "correct": 1, "explanation": "RoIPool quantizes fractional coordinates to integer grid positions, causing misalignment of up to half a pixel. For classification this is tolerable; for mask prediction it shifts the mask relative to the object&#39;s true boundaries. RoIAlign avoids quantization by sampling points with bilinear interpolation."}, {"question": "What distinguishes panoptic segmentation from instance segmentation?", "options": ["Panoptic segmentation is only for video", "Panoptic segmentation extends instance segmentation to also predict &#39;stuff&#39; classes (amorphous regions like sky and road), producing a unified output where every pixel gets a class and instance ID", "Panoptic segmentation uses a different backbone", "Panoptic segmentation does not use masks"], "correct": 1, "explanation": "Instance segmentation predicts masks only for &#39;things&#39; (countable objects). Panoptic segmentation additionally predicts &#39;stuff&#39; regions (sky, road, grass), giving every pixel a semantic label and, for things, an instance ID. It unifies semantic and instance segmentation."}, {"question": "Why does Mask R-CNN use class-agnostic mask prediction?", "options": ["It reduces the number of parameters", "Class-agnostic masks with a separate classification head outperform class-specific masks because the classification head handles semantics while the mask head focuses purely on shape", "Class-agnostic masks are more accurate at boundaries", "It simplifies the loss function"], "correct": 1, "explanation": "In Mask R-CNN, the mask head predicts K binary masks (one per class) but the loss is computed only on the k-th mask corresponding to the ground-truth class. This effectively makes the mask head class-agnostic per-instance — the classifier tells it which mask to use. Decoupling shape and semantics empirically works better than forcing the mask head to distinguish classes."}, {"question": "What is the mask output resolution in standard Mask R-CNN and how is it used?", "options": ["Same resolution as the input image", "28x28 — this is upsampled to the RoI size and thresholded at 0.5 to produce the final mask", "14x14 — used directly for box regression", "256x256 — matched to the backbone feature resolution"], "correct": 1, "explanation": "Mask R-CNN predicts 28x28 binary masks per RoI. During inference, each mask is upsampled to the spatial size of the RoI bounding box and thresholded at 0.5 to produce the final binary mask. The 28x28 resolution is a balance between accuracy and computation."}]'></div>

