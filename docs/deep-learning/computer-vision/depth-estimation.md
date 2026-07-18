---
title: "Depth Estimation"
tags:
  - computer-vision
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Depth Estimation

## TL;DR

Depth estimation predicts per-pixel distance from the camera, producing a depth map that represents the 3D structure of a scene. **Monocular depth estimation** (MiDaS, DPT) infers depth from a single image — an ill-posed problem that requires learned priors about scene structure. **Stereo depth estimation** uses two or more calibrated camera views to compute depth via triangulation, which is well-posed but requires correspondence matching (disparity estimation). For autonomous driving, stereo is the production standard due to its metric accuracy; monocular depth guides downstream tasks like obstacle avoidance when stereo hardware is unavailable. The dominant architectures use encoder-decoder CNNs with skip connections (similar to U-Net) or Vision Transformer decoders that capture global context for consistent depth.

## Intuition

Depth from a single image is an incredible human ability — you look at a photo and instantly know which objects are near and which are far, even though the 2D retina has no explicit depth information. Cues like perspective, relative size, occlusion, texture gradients, and aerial perspective all contribute. Monocular depth networks learn these cues from data.

Stereo depth is more mechanical. Two cameras separated by a baseline $B$ capture left and right images. For a point in the scene, its projection shifts between the two views by an amount inversely proportional to depth (disparity). If you can find the correspondence — which pixel in the left image matches which pixel in the right image — depth is a simple calculation.

!!! tip "Analogy"
    Monocular depth estimation is like guessing how far away a mountain is from a single photograph: you use everything you know — haze, relative size of trees, texture gradients — to make your best guess. Stereo depth is like using the distance between your two eyes: close objects shift more between your left and right eye; far objects barely shift. By measuring this shift (disparity), you compute exact depth.

## Key Equations

### 1. Stereo Depth from Disparity

Given a calibrated stereo pair (baseline $B$, focal length $f$):

$$Z = \frac{f \cdot B}{d}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Hold up two fingers about 10 cm apart (the baseline B), close one eye then the other, and
    watch a nearby object jump sideways relative to the background. That jump in pixels is the
    disparity d. The wider your fingers (bigger B) or the sharper the lens (bigger focal length
    f), the more that object jumps. A far-away mountain barely jumps at all (small d → large Z);
    your finger right in front of your nose jumps hugely (large d → small Z). The formula
    Z = f·B/d captures exactly that: depth is proportional to how far apart your eyes are and
    how zoomed-in you are, and inversely proportional to how much the object shifts.

where $d = x_{\text{left}} - x_{\text{right}}$ is the disparity (shift in pixels between the two views).

Read this as: the disparity $d$ is inversely proportional to depth $Z$. A disparity of 10 pixels on a 640px-wide image means the object is at $Z = fB / 10$. The smaller the disparity, the farther the object.

| Symbol | Meaning |
|---|---|
| $Z$ | depth (meters) |
| $f$ | focal length (pixels) |
| $B$ | baseline — distance between camera centers (meters) |
| $d$ | disparity (pixels) |

**Mini-example:** A stereo rig with $f = 500$ px, $B = 0.12$ m (typical for a phone). Disparity of 5 px → $Z = 500 \times 0.12 / 5 = 12$ m. Disparity of 60 px → $Z = 500 \times 0.12 / 60 = 1$ m. Objects closer than 1 m have disparity > 60 px.

???+ eli5 "🧸 Explain Like I'm 5"
    Hold your finger close to your nose and look at it with one eye closed, then switch to the other eye. Your finger jumps a lot! Now hold your finger at arm's length and switch between eyes — it barely moves. That jump is disparity. Stereo cameras do the same thing: measure how much an object shifts between the left and right camera. Small shift = far away. Big shift = close. The formula is simple: depth = (camera spacing * lens zoom) / shift.

### 2. Monocular Depth Loss (Scale-Invariant)

Monocular depth cannot recover absolute scale (a photo of a toy car looks like a real car). Training uses a scale-invariant loss:

$$\mathcal{L}(D, \hat{D}) = \frac{1}{n} \sum_{i} (d_i - \hat{d}_i)^2 - \frac{\lambda}{n^2} \left(\sum_{i} (d_i - \hat{d}_i)\right)^2$$

???+ eli5 "🧸 Explain Like I'm 5"
    A monocular camera can't tell if it's seeing a 1-meter toy car close up or a 4-meter real
    car far away — they look the same. So the model learns the shape of the scene (this thing
    is closer than that thing) but not the absolute distances. The scale-invariant loss forgives
    this by subtracting the mean error: the first term penalizes per-pixel depth errors normally,
    and the second term subtracts the average error squared — this cancels out any global scale
    mismatch. If the model predicts everything at half the true scale, the mean error is
    constant everywhere and the second term cancels it out, leaving only shape errors. This lets
    the model be trained on datasets where absolute scale varies or is missing.

where $d_i = \log D_i$ and $\hat{d}_i = \log \hat{D}_i$ are the log depths.

Read this as: compute the per-pixel error in log space. The second term subtracts the mean error — this makes the loss invariant to global scale and shift. The network learns relative depth relationships ("object A is twice as far as object B") without needing metric ground truth.

| Symbol | Meaning |
|---|---|
| $D_i$ | ground truth depth at pixel $i$ |
| $\hat{D}_i$ | predicted depth at pixel $i$ |
| $n$ | number of valid depth pixels |
| $\lambda$ | scale invariance weight (typically 0.5) |

**Mini-example:** Ground truth depths: [2, 4, 8] meters. Predicted: [1, 3, 7] meters. Errors: [-1, -1, -1]. In log space: $d = [0.69, 1.39, 2.08]$, $\hat{d} = [0, 1.10, 1.95]$. First term (per-pixel squared) = (0.69² + 0.29² + 0.13²) / 3 ≈ 0.19. Mean error = (0.69 + 0.29 + 0.13) / 3 = 0.37. Second term = 0.5 × 0.37² = 0.068. Loss = 0.19 - 0.068 = 0.122 — the scale error is partially subtracted out.

## How It Works

### Monocular Depth Estimation

Monocular depth networks learn priors about scene structure from large datasets of images with ground-truth depth (LiDAR, structured light, or stereo-reconstructed). The dominant architectures:

**MiDaS (Mixed Depth and Stereo):** An encoder-decoder CNN trained on multiple depth datasets simultaneously. The key insight: different datasets have different depth ranges and metrics, so the loss must work across scales. MiDaS uses a scale-and-shift invariant loss and trains on a mixture of datasets with different depth sensors, producing a model that generalizes to unseen scenes.

**DPT (Dense Prediction Transformer):** Uses a Vision Transformer encoder (ViT) instead of a CNN. The ViT's global self-attention is naturally suited for depth — depth at one pixel depends on context from the entire image (perspective lines, known object sizes). DPT reassembles the patch-level tokens into a dense prediction via a convolutional decoder.

### Stereo Depth Estimation

Stereo depth estimation has two steps:

1. **Cost volume construction:** For each pixel in the left image, compute a matching cost with candidate pixels in the right image across a range of disparities ($d_{min}$ to $d_{max}$). This creates a 3D cost volume of shape $(H, W, D)$.
2. **Disparity regression:** Process the cost volume with a 3D CNN (PSMNet, GANet) to produce the final disparity map. The 3D convolutions learn to aggregate context across the disparity dimension, resolving ambiguous matches.

**PSMNet (Pyramid Stereo Matching Network):** Builds a 4D cost volume (features $\times$ H $\times$ W $\times$ D) and processes it with stacked 3D hourglass modules that iteratively refine the disparity prediction.

**Real-time stereo (AnyNet, StereoNet):** Uses a compact cost volume with lightweight 2D/3D refinement, achieving real-time performance at the cost of accuracy on fine structure.

### Depth from Video

Depth from video leverages temporal information. Structure from Motion (SfM) recovers both camera poses and sparse 3D points. Deep approaches (DeepV2D, DfD) use recurrent networks that process video frames sequentially, accumulating depth estimates with geometric consistency.

```mermaid
graph TD
    subgraph Monocular["Monocular Depth"]
        A[Single Image] --> B[Encoder]
        B --> C[Decoder with Skip Connections]
        C --> D[Inverse Depth Map]
    end
    subgraph Stereo["Stereo Depth"]
        E[Left Image] --> F[Feature Extraction]
        F --> G[Cost Volume]
        G --> H[3D CNN Aggregation]
        H --> I[Disparity Map]
        J[Right Image] --> F
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

### Monocular Depth with MiDaS

```python
import torch
import torchvision.transforms as T

# Load MiDaS model
model_type = "DPT_Large"  # MiDaS v3.1 with ViT backbone
midas = torch.hub.load("intel-isl/MiDaS", model_type)
midas.eval()

# Preprocessing pipeline
transform = T.Compose([
    T.Resize(384),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

img = T.ToPILImage()(sample_image)
img_tensor = transform(img).unsqueeze(0)

with torch.no_grad():
    prediction = midas(img_tensor)
    depth_map = prediction.squeeze().cpu().numpy()
    # depth_map shape: (H, W) — inverse depth values
```

### Stereo Disparity (Conceptual)

```python
import torch
import torch.nn as nn

class SimpleStereoCostVolume(nn.Module):
    """
    Build a concatenation-based cost volume for stereo matching.
    """
    def __init__(self, max_disparity=192, feature_dim=64):
        super().__init__()
        self.max_disparity = max_disparity

    def forward(self, feat_left, feat_right):
        # feat_left, feat_right: (B, C, H, W)
        B, C, H, W = feat_left.shape
        cost_volume = feat_left.new_zeros(
            (B, C, H, W, self.max_disparity))

        for d in range(self.max_disparity):
            if d == 0:
                cost_volume[:, :, :, :, d] = feat_left
            else:
                cost_volume[:, :, :, d:, d] = \
                    feat_left[:, :, :, d:] - \
                    feat_right[:, :, :, :-d]
        return cost_volume  # (B, C, H, W, D)

class DisparityRegression(nn.Module):
    """Soft argmin for sub-pixel disparity."""
    def __init__(self, max_disparity):
        super().__init__()
        self.register_buffer('disparity_values',
            torch.arange(max_disparity, dtype=torch.float32))

    def forward(self, cost_volume):
        # cost_volume: (B, 1, H, W, D) after 3D conv
        prob = torch.softmax(-cost_volume, dim=-1)  # negative = cost
        disp = (prob * self.disparity_values.view(1, 1, 1, 1, -1)).sum(dim=-1)
        return disp  # (B, 1, H, W) — sub-pixel disparity
```

## Interview Angle

**What interviewers ask:**

- "Explain why monocular depth estimation is an ill-posed problem."
- "How does stereo depth estimation work, from image pair to depth map?"
- "What is the scale-invariant loss and why is it necessary for monocular depth?"
- "How do you evaluate depth estimation quality (RMSE, $\delta_i$ thresholds, SILog)?"
- "Compare the advantages and limitations of monocular vs. stereo depth."
- "How would you combine depth from multiple cameras and a single camera?"
- "What are the failure modes of stereo matching in real-world settings?"

**What they look for:**
- Understanding of the geometry: disparity = fB/Z is the fundamental equation
- Knowledge of why monocular depth is hard (scale ambiguity, need for learned priors) and how the scale-invariant loss addresses it
- Awareness of real-world challenges: LiDAR ground truth is sparse; stereo fails on textureless surfaces; monocular fails on out-of-distribution scenes

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Thinking monocular depth produces metric depth. It doesn't — it produces inverse depth that is relative up to an unknown scale and shift. Metric depth requires stereo or known camera height.
    - **Mistake:** Confusing disparity with depth. Disparity is inversely proportional to depth. Small disparity = far; large disparity = near. Don't mix them up in cost volume construction.
    - **Mistake:** Training stereo networks on synthetic data and expecting them to generalize. Stereo networks are sensitive to the distribution of disparities and image statistics. Fine-tune on target domain.
    - **Mistake:** Ignoring the "textureless regions" problem in stereo. Large uniform surfaces (sky, white walls) have no features to match — the cost volume is flat and disparity is random. Smoothness priors in the loss help but don't fully solve this.

## Connections

- **Prerequisite:** [Image Fundamentals](image-fundamentals.md) — Stereo matching is a correspondence problem between pixel patches
- **Related:** [Semantic Segmentation](semantic-segmentation.md) — Both are dense prediction tasks; encoder-decoder architectures are shared
- **Related:** [3D Vision](3d-vision.md) — Depth maps are a 2.5D representation; 3D vision extends to full volumetric reconstruction
- **System Design:** [Object Detection Systems](../../ml-system-design/computer-vision/object-detection-systems.md) — Depth estimation is critical for 3D object detection in autonomous driving

## References

- [Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer](https://arxiv.org/abs/1907.01341) — Ranftl et al., 2019 (MiDaS)
- [Vision Transformers for Dense Prediction](https://arxiv.org/abs/2103.13413) — Ranftl et al., 2021 (DPT)
- [Pyramid Stereo Matching Network](https://arxiv.org/abs/1803.08669) — Chang & Chen, 2018 (PSMNet)
- [Deep Visual Odometry with Adaptive Memory](https://arxiv.org/abs/2203.03028) — Yang et al., 2022 (depth from video)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is monocular depth estimation considered an ill-posed problem?", "options": ["Because cameras cannot capture depth information", "Because many different 3D scenes can produce the same 2D image — depth must be inferred from learned priors about scene structure", "Because depth estimation requires depth sensors", "Because loss functions don&#39;t work for depth"], "correct": 1, "explanation": "A single 2D image is a projection of the 3D world, losing one dimension. Multiple 3D scenes (with objects at different distances and sizes) can produce the same 2D image. This ambiguity means monocular depth networks must learn statistical priors about typical scene structure (perspective, relative size, known object scales) rather than computing depth from geometry."}, {"question": "What is the relationship between disparity (d) and depth (Z) in stereo vision?", "options": ["Z = d * f * B", "Z = f * B / d — depth is inversely proportional to disparity", "Z = d^2 / (f * B)", "There is no direct relationship"], "correct": 1, "explanation": "Z = f*B/d. Disparity is the pixel shift between left and right views. The formula shows that small disparities correspond to large depths (far objects shift little), and large disparities correspond to small depths (near objects shift a lot)."}, {"question": "What is the purpose of the scale-invariant loss in monocular depth estimation?", "options": ["To make the loss invariant to image resolution", "To make the network learn relative depth relationships without being penalized for correct global scale and shift — because monocular depth cannot recover absolute scale", "To reduce computational cost", "To handle missing depth values in ground truth"], "correct": 1, "explanation": "Monocular depth networks cannot determine absolute scale (a toy car photo looks like a real car). The scale-invariant loss subtracts the mean log error, allowing the network to focus on correct relative depth ordering (pixel A is twice as far as pixel B) without being penalized for predicting the wrong absolute depth."}, {"question": "What is the main failure mode of stereo depth estimation?", "options": ["It is too slow for real-time use", "Textureless regions (sky, white walls, uniform surfaces) produce flat cost volumes with no clear matching signal, leading to noisy or random disparity predictions", "It cannot handle outdoor scenes", "It requires moving cameras"], "correct": 1, "explanation": "Stereo matching relies on finding corresponding pixels between left and right images. In textureless regions, a large uniform patch in the left image looks identical to many patches in the right image — the cost volume has multiple near-minimum values. Smoothness constraints help but don&#39;t fully resolve the ambiguity."}, {"question": "How do monocular depth estimation models generalize across different datasets without known scale?", "options": ["They are trained on a single dataset and only work on that domain", "They use a scale-and-shift invariant loss and are trained on multiple datasets with different depth ranges, learning to predict relative depth that generalizes across scenes", "They always predict depth in meters", "They use separate output heads for each dataset"], "correct": 1, "explanation": "MiDaS demonstrated that training on a mixture of datasets with a scale-and-shift invariant loss (which aligns predictions to ground truth via an optimal affine transformation before computing error) produces a model that generalizes to new scenes zero-shot. The network learns to predict consistent relative depth, and the absolute scale/shift can be determined from known camera parameters or scene priors at test time."}]'></div>

