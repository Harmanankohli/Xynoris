---
title: "Object Detection"
tags:
  - computer-vision
  - object-detection
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Object Detection

## TL;DR

Object detection answers two questions simultaneously: "what objects are in this image?" and "where are they located?" The dominant paradigms are **two-stage detectors** (Faster R-CNN: propose regions, then classify each one) and **one-stage detectors** (YOLO, SSD: predict boxes and classes in a single pass). Two-stage models are more accurate but slower; one-stage models trade accuracy for speed. Anchor-based detectors use predefined box shapes as reference templates, while anchor-free detectors predict keypoints or center points directly. For production systems today, YOLO variants dominate real-time use, while Faster R-CNN remains the go-to for accuracy-first applications.

## Intuition

Think of object detection as combining two tasks your brain does automatically: "what is that?" (classification) and "where is it?" (localization). The naive approach — sliding a classifier over every possible crop — is computationally infeasible. Early systems (R-CNN) used a separate region proposal algorithm (Selective Search) to narrow down candidates. Faster R-CNN integrated region proposal into the network itself via the Region Proposal Network (RPN). YOLO reframed detection as a regression problem: divide the image into a grid, and each cell predicts a fixed number of boxes directly.

!!! tip "Analogy"
    Two-stage detection is like airport security: first, the scanner flags suspicious regions in your bag (region proposal). Then, an agent examines each flagged region more carefully (classification). One-stage detection skips the scanner: it processes the whole bag at once, tagging each section with "clean" or "suspicious" + coordinates — much faster, but more false alarms.

## Key Equations

### 1. Intersection over Union (IoU)

The primary metric for evaluating box predictions:

$$\text{IoU} = \frac{\text{Area of Overlap}}{\text{Area of Union}} = \frac{|B_p \cap B_{gt}|}{|B_p \cup B_{gt}|}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Draw two rectangles on paper — your predicted bounding box and the ground-truth box around
    the actual object. IoU is what fraction of their combined footprint overlaps. Union is the
    total area covered by either box (or both). Overlap is the area covered by both. If the
    boxes are identical, overlap = union = same area → IoU = 1. If they don't touch at all,
    overlap = 0 → IoU = 0. A typical threshold of IoU ≥ 0.5 means "the prediction is good
    enough to count as a true positive" — which is the TP50 metric in COCO evaluation.

Read this as: the ratio of the area where the predicted and ground-truth boxes overlap to the area they jointly cover. Perfect overlap = 1; no overlap = 0.

| Symbol | Meaning |
|---|---|
| $B_p$ | predicted bounding box |
| $B_{gt}$ | ground truth bounding box |

**Mini-example:** A predicted box [10, 10, 50, 50] and ground truth [15, 15, 45, 45]. Overlap area = 30×30 = 900. Union area = 1600 + 900 - 900 = 1600. IoU = 900 / 1600 = 0.5625.

### 2. YOLO Loss Function

YOLO's loss combines localization, objectness, and classification errors:

$$\mathcal{L} = \lambda_{\text{coord}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} \left[(x_i - \hat{x}_i)^2 + (y_i - \hat{y}_i)^2 + (\sqrt{w_i} - \sqrt{\hat{w}_i})^2 + (\sqrt{h_i} - \sqrt{\hat{h}_i})^2\right]$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$+ \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} (C_i - \hat{C}_i)^2 + \lambda_{\text{noobj}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{noobj}} (C_i - \hat{C}_i)^2$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$+ \sum_{i=0}^{S^2} \mathbb{1}_{i}^{\text{obj}} \sum_{c \in \text{classes}} (p_i(c) - \hat{p}_i(c))^2$$

???+ eli5 "🧸 Explain Like I'm 5"
    YOLO divides the image into an S×S grid and predicts B boxes per cell. Its loss has three
    parts: (1) Box penalty: if a box is assigned to an object, penalize wrong (x,y) centers and
    wrong (width, height) — using square roots on width/height so large-box errors aren't
    unfairly amplified over small-box errors. (2) Confidence penalty: cells with objects are
    penalized if their confidence C is off; cells without objects also get a (smaller, λ_noobj)
    penalty for false alarms — background cells vastly outnumber object cells, so λ_noobj < 1
    prevents the background from dominating. (3) Classification penalty: for cells with objects,
    penalize wrong class probability predictions. Only cells actually containing objects get
    localization and classification gradients — background cells only get the confidence loss.

where $\mathbb{1}_{ij}^{\text{obj}}$ is 1 if cell $i$'s $j$-th predictor is responsible for an object, and 0 otherwise. The square root on width/height reduces the penalty for large boxes — an offset of 5 pixels matters more for a 10×10 box than a 200×200 box.

| Symbol | Meaning |
|---|---|
| $S$ | grid size (e.g., 7 for YOLOv1) |
| $B$ | number of box predictors per cell |
| $C_i$ | confidence score for box $j$ in cell $i$ |
| $\lambda_{\text{coord}}$ | weight for localization loss (typically 5) |
| $\lambda_{\text{noobj}}$ | weight for no-object confidence (typically 0.5) |

Mini-example: Cell predicts box center (0.5, 0.3) vs ground truth (0.5, 0.4). The $x$ error is 0, $y$ error = (0.3 - 0.4)² = 0.01. With $\lambda_{\text{coord}} = 5$, contribution = 0.05.

## How It Works

### Two-Stage Detectors: Faster R-CNN

Faster R-CNN consists of three components:

1. **Backbone CNN** (e.g., ResNet-50, VGG-16) — extracts feature maps from the input image.
2. **Region Proposal Network (RPN)** — a lightweight conv layer that slides over the feature map, predicting $k$ anchor-box proposals at each position. Outputs "objectness" scores and box coordinate refinements.
3. **ROI Head** — uses RoIAlign to extract fixed-size feature crops for each proposal, then classifies and refines boxes.

The RPN generates ~2000 proposals per image. Non-maximum suppression (NMS) filters duplicates. The ROI head then classifies each surviving proposal (e.g., person, car, background).

### One-Stage Detectors: YOLO

YOLO divides the image into an $S \times S$ grid. Each grid cell predicts $B$ bounding boxes, each with:
- 4 coordinates $(x, y, w, h)$
- 1 objectness confidence score
- Class probabilities over $C$ classes

Output tensor shape: $S \times S \times (B \times 5 + C)$.

Loss is applied end-to-end — every grid cell contributes, but only cells containing objects contribute to the classification and coordinate loss. YOLOv3 introduced multi-scale predictions (3 scales), anchor boxes via k-means clustering, and a deeper Darknet-53 backbone.

### Anchor-Based vs. Anchor-Free

**Anchor-based** detectors predefine a set of box shapes (anchors) at each spatial position. The model predicts offsets from the nearest anchor instead of absolute coordinates. This makes the regression problem easier — the network only needs to adjust, not invent. However, anchor shapes must be hand-tuned per dataset.

**Anchor-free** detectors predict keypoints (CornerNet: top-left and bottom-right corners of each box) or centers (FCOS: center point + distances to box edges). No anchors means fewer hyperparameters and simpler training, but can struggle with overlapping objects of the same class.

```mermaid
graph TD
    subgraph Two_Stage["Two-Stage (Faster R-CNN)"]
        A[Image] --> B[CNN Backbone]
        B --> C[Region Proposal Network]
        C --> D[ROI Proposals]
        D --> E[ROI Head → Class + Box]
    end
    subgraph One_Stage["One-Stage (YOLO)"]
        F[Image] --> G[CNN Backbone]
        G --> H[Detection Head]
        H --> I[Direct Box + Class Predictions]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

```python
import torch
import torch.nn as nn

class YOLOHead(nn.Module):
    """Simplified YOLO detection head for a single scale."""
    def __init__(self, in_channels, num_classes, num_anchors=3):
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        self.conv = nn.Conv2d(in_channels,
                              num_anchors * (5 + num_classes),
                              kernel_size=1)

    def forward(self, x):
        # x: (B, C, H, W) feature map
        batch_size, _, H, W = x.shape
        output = self.conv(x)  # (B, A*(5+C), H, W)
        output = output.permute(0, 2, 3, 1).contiguous()
        output = output.view(batch_size, H, W, self.num_anchors,
                             5 + self.num_classes)
        # Split into boxes, objectness, class probs
        box_xy = torch.sigmoid(output[..., :2])
        box_wh = torch.exp(output[..., 2:4])
        objectness = torch.sigmoid(output[..., 4:5])
        class_probs = torch.softmax(output[..., 5:], dim=-1)
        return box_xy, box_wh, objectness, class_probs

def compute_iou(box1, box2):
    """Compute IoU between two sets of boxes (xyxy format)."""
    x1 = torch.max(box1[..., 0], box2[..., 0])
    y1 = torch.max(box1[..., 1], box2[..., 1])
    x2 = torch.min(box1[..., 2], box2[..., 2])
    y2 = torch.min(box1[..., 3], box2[..., 3])
    inter = torch.clamp(x2 - x1, min=0) * torch.clamp(y2 - y1, min=0)
    area1 = (box1[..., 2] - box1[..., 0]) * (box1[..., 3] - box1[..., 1])
    area2 = (box2[..., 2] - box2[..., 0]) * (box2[..., 3] - box2[..., 1])
    union = area1 + area2 - inter
    return inter / (union + 1e-6)
```

## Interview Angle

**What interviewers ask:**

- "Explain the difference between one-stage and two-stage object detectors. When would you use each?"
- "What is the role of the Region Proposal Network in Faster R-CNN?"
- "How does YOLO reframe detection as a regression problem?"
- "What is Non-Maximum Suppression and why is it needed?"
- "Compare anchor-based and anchor-free detection."
- "How would you detect small objects in an image?"
- "What is the mAP metric and how is it calculated?"

**What they look for:**
- Understanding of the speed-accuracy trade-off between one-stage and two-stage approaches
- Knowledge of how anchor boxes work, their limitations, and how anchor-free methods address them
- Ability to reason about post-processing (NMS, confidence thresholding)

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Confusing the YOLO grid with sliding window. YOLO's grid cells predict boxes relative to the cell — they're not independent windows. Each cell has a global view through the CNN's receptive field.
    - **Mistake:** Training detection models from scratch on small datasets. Always start with a pretrained backbone (ImageNet) and fine-tune.
    - **Mistake:** Setting the NMS IoU threshold too high or too low. Too high → duplicates; too low → missed detections. 0.5 is standard; adjust based on your overlap tolerance.
    - **Mistake:** Ignoring class imbalance. Most anchor boxes are background. Focal Loss (RetinaNet) addresses this by down-weighting easy negatives.

## Connections

- **Prerequisite:** [Convolutional Neural Networks](../architectures/cnns.md) — Backbones for detection
- **Related:** [Instance Segmentation](instance-segmentation.md) — Detection + per-instance masks
- **Related:** [Multi-Object Tracking](multi-object-tracking.md) — Detection per frame drives tracking
- **System Design:** [Object Detection Systems](../../ml-system-design/computer-vision/object-detection-systems.md) — Production detection for autonomous driving and surveillance

## References

- [Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks](https://arxiv.org/abs/1506.01497) — Ren et al., 2015
- [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640) — Redmon et al., 2016
- [YOLOv3: An Incremental Improvement](https://arxiv.org/abs/1804.02767) — Redmon & Farhadi, 2018
- [FCOS: Fully Convolutional One-Stage Object Detection](https://arxiv.org/abs/1904.01355) — Tian et al., 2019

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the main architectural difference between one-stage and two-stage object detectors?", "options": ["One-stage detectors use transformers; two-stage detectors use CNNs", "Two-stage detectors use a separate region proposal step before classification; one-stage detectors predict boxes and classes in a single network pass", "One-stage detectors are always more accurate", "Two-stage detectors do not use anchor boxes"], "correct": 1, "explanation": "Two-stage detectors (Faster R-CNN) first propose candidate regions via the RPN, then classify and refine each proposal. One-stage detectors (YOLO, SSD) predict boxes and classes directly from feature maps in a single pass, without explicit region proposal."}, {"question": "What is the role of anchor boxes in object detection?", "options": ["They are the ground truth boxes used for training", "They serve as predefined reference box shapes at each spatial position; the model predicts offsets from these anchors rather than absolute coordinates", "They anchor the image to the center of the frame", "They are used only during inference, not training"], "correct": 1, "explanation": "Anchor boxes are predefined bounding box shapes (e.g., tall, wide, square) placed at each position in the feature map. The model predicts how to adjust these anchors to fit actual objects — a regression task that is easier than predicting coordinates from scratch."}, {"question": "Why is Non-Maximum Suppression (NMS) necessary in object detection?", "options": ["To increase the number of detections", "To remove duplicate detections of the same object by keeping only the highest-confidence box among highly overlapping predictions", "To normalize the confidence scores", "To convert between image and feature map coordinates"], "correct": 1, "explanation": "A detector often produces multiple overlapping boxes around the same object. NMS sorts by confidence score, takes the top box, removes all other boxes with IoU above a threshold, and repeats until only one box per object remains."}, {"question": "What does IoU = 0.5 typically indicate?", "options": ["The prediction is completely wrong", "The prediction is considered a correct detection in standard evaluation (PASCAL VOC)", "The model confidence is 50%", "The boxes are perfectly aligned"], "correct": 1, "explanation": "In the PASCAL VOC evaluation protocol, a detection is considered correct if its IoU with the ground truth box exceeds 0.5. This is the standard threshold for mAP@0.5."}, {"question": "Which loss function component is unique to one-stage detectors that helps address class imbalance?", "options": ["Cross-entropy loss", "Focal Loss — down-weights easy negative examples so the model focuses on hard positives", "Mean squared error", "Huber loss"], "correct": 1, "explanation": "Focal Loss, introduced in RetinaNet, adds a modulating factor (1 - p_t)^gamma to the cross-entropy loss. This reduces the loss contribution from well-classified examples (mostly background anchors), allowing the model to focus on the sparse set of hard positives."}]'></div>

