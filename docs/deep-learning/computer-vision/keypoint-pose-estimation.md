---
title: "Keypoint and Pose Estimation"
tags:
  - computer-vision
  - pose-estimation
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Keypoint and Pose Estimation

## TL;DR

Keypoint and pose estimation predicts spatial locations of predefined anatomical landmarks — joints for human pose, facial landmarks for face alignment, or object keypoints for fine-grained manipulation. **OpenPose** pioneered multi-person pose estimation using Part Affinity Fields (PAFs) to associate body parts across individuals. **MediaPipe** offers lightweight, on-device pose estimation using a BlazePose architecture designed for mobile inference. Both are bottom-up approaches (detect parts, then group them), which handle multiple people more efficiently than top-down methods (detect people, then estimate pose within each crop). For production systems, the choice is between accuracy (OpenPose with heavy backbones) and speed (MediaPipe at 30+ FPS on a phone).

## Intuition

Pose estimation is like playing connect-the-dots, except the model has to find both the dots (keypoints) and determine which dots belong to which person. A single person has 17–33 joints (COCO keypoints vs. OpenPose's 135-face+hand+body). Multiple people overlapping means the model must figure out which left elbow belongs to which head.

OpenPose solves this with Part Affinity Fields (PAFs): for each body part connection (e.g., neck-to-shoulder), the network predicts a vector field pointing from one part to the other. By following these vectors, you can greedily connect detected parts into full skeletons — no explicit person detection needed.

!!! tip "Analogy"
    Pose estimation is a game of connecting dots where you don't know which dot belongs to which puzzle. OpenPose's PAFs are like arrows drawn on the page: the arrow from the "left elbow" dot points toward the "left shoulder" dot. Follow the arrows and you connect the right dots even when there are 10 overlapping puzzles on the same page. MediaPipe cheats by first finding each person (face detection → body region), then drawing dots within that region — simpler but fails when people overlap heavily.

## Key Equations

### 1. Part Affinity Fields (PAFs)

PAFs encode both the location and orientation of body part connections. For a limb $k$ connecting part $j_1$ to part $j_2$, the ground truth PAF at pixel $\mathbf{p}$ is:

$$\mathbf{L}_{k}^*(\mathbf{p}) = \begin{cases} \mathbf{v} & \text{if } \mathbf{p} \text{ on limb } k \\ 0 & \text{otherwise} \end{cases}$$

where $\mathbf{v} = \frac{\mathbf{x}_{j_2} - \mathbf{x}_{j_1}}{\|\mathbf{x}_{j_2} - \mathbf{x}_{j_1}\|_2}$ is the unit vector from part $j_1$ to $j_2$ (the limb direction).

A pixel $\mathbf{p}$ is on limb $k$ if:

$$0 \leq \mathbf{v} \cdot (\mathbf{p} - \mathbf{x}_{j_1}) \leq l_k \quad \text{and} \quad |\mathbf{v}_\perp \cdot (\mathbf{p} - \mathbf{x}_{j_1})| \leq \sigma_k$$

???+ eli5 "🧸 Explain Like I'm 5"
    A Part Affinity Field is a vector field painted on the image showing limb direction. For
    every pixel on a limb (say, the forearm), the PAF stores a tiny arrow pointing from elbow
    to wrist. Pixels not on any limb get a zero arrow. The on-limb condition defines the
    rectangular "tube": the first check confirms you're between the two joints along the limb
    direction (not before the elbow or past the wrist), and the second check confirms you're
    not too far sideways. At inference, you vote: pixels where the predicted PAF arrow aligns
    well with the elbow-wrist direction support connecting those joints, helping the algorithm
    figure out which elbow belongs to which wrist in a crowd of overlapping people.

where $l_k = \|\mathbf{x}_{j_2} - \mathbf{x}_{j_1}\|$ is the limb length and $\sigma_k$ is the limb width (in pixels).

Read this as: for each limb type (upper arm, lower leg, etc.), create a 2D vector field. At every pixel, the vector points from one joint to the other if the pixel lies within the limb's tube; otherwise it's zero. The network learns to predict these vector fields, and during inference, candidate part detections are associated by integrating along the predicted vectors.

| Symbol | Meaning |
|---|---|
| $\mathbf{L}_k^*$ | ground truth PAF for limb $k$ |
| $\mathbf{x}_{j_1}, \mathbf{x}_{j_2}$ | positions of two connected joints |
| $\mathbf{v}$ | unit direction vector from $j_1$ to $j_2$ |
| $l_k$ | limb length |
| $\sigma_k$ | limb width |

**Mini-example:** Left elbow at (10, 20) and left shoulder at (15, 25). Limb vector $\mathbf{v} = (5, 5) / \sqrt{50} \approx (0.707, 0.707)$. A pixel at (12, 22) is on the limb if its projection onto $\mathbf{v}$ is between 0 and $\sqrt{50}$ and its perpendicular distance is within $\sigma_k$.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you have a page full of scattered dots (joints). Between each pair of dots that should be connected (elbow to wrist), you draw tiny arrows pointing from one dot toward the other. The arrows cover the whole area between them like a tube — every point inside the tube has an arrow pointing the right way. When the computer looks at the page, it sees all the dots and all the arrows, then follows the arrows to connect the right dots together. If two people are overlapping, the arrows still point the right way for each person, so the computer doesn't get confused about which elbow connects to which shoulder.

### 2. Keypoint Confidence via Heatmaps

Each body part type $j$ gets a ground-truth heatmap $S_j^*$, a 2D Gaussian centered at the joint's location:

$$S_j^*(\mathbf{p}) = \exp\left(-\frac{\|\mathbf{p} - \mathbf{x}_j\|_2^2}{\sigma^2}\right)$$

The network predicts both heatmaps $S_j$ (where are the joints?) and PAFs $\mathbf{L}_k$ (how are they connected?). Loss is L2 between predictions and ground truth:

$$\mathcal{L} = \sum_{j} \|S_j - S_j^*\|_2^2 + \sum_{k} \|\mathbf{L}_k - \mathbf{L}_k^*\|_2^2$$

???+ eli5 "🧸 Explain Like I'm 5"
    The heatmap S_j* is a blurry blob centered on joint j — a Gaussian hill whose peak is at
    the exact joint location and whose sides fall off with distance. Each pixel's height tells
    you how likely it is to be joint j. The total loss adds two penalty scores: how wrong were
    the heatmaps (joint locations) plus how wrong were the PAF arrows (limb directions)?
    During training the network learns both simultaneously. At test time: find heatmap peaks
    → candidate joint locations; integrate PAF arrows between candidate pairs → score which
    pairs form valid limbs; use the Hungarian algorithm to assemble limbs into complete people.
    The two-headed design (heatmaps + PAFs) is what lets OpenPose handle crowds efficiently.

## How It Works

### OpenPose

OpenPose uses a two-branch multi-stage CNN:

1. **Shared backbone** (VGG-19 first 10 layers) extracts features.
2. **Stage 1:** Two parallel branches predict:
   - Part confidence maps $S^1$ (heatmaps for each joint type)
   - Part affinity fields $L^1$ (vector fields for each limb)
3. **Stages 2–T:** Refinement. Each stage takes the features and the previous stage's predictions, producing refined $S^t$ and $L^t$. This iterative refinement allows the network to reason about spatial relationships (e.g., "these wrist heatmaps must be connected to these elbow heatmaps").
4. **Inference:** Extract joint candidates via non-maximum suppression on the heatmaps. Then solve a bipartite matching problem for each limb type using PAFs: compute the line integral of the PAF between each pair of candidate joints; high integral = likely connection. Since the matching is per-limb-type, the problem is $K$ independent small assignment problems instead of one giant one.

**Multi-person handling:** Bottom-up. The network detects all joints for all people simultaneously, then groups them. This is $O(1)$ in the number of people — top-down approaches scale linearly with people count.

### MediaPipe (BlazePose)

MediaPipe's BlazePose is a lightweight top-down approach designed for mobile:

1. **Person detector:** BlazeFace (face detection) provides a rough person crop — if you find the face, the body is below it.
2. **Pose regression:** A MobileNetV2-style CNN takes the cropped region and directly regresses 33 keypoints in the crop's coordinate frame.
3. **Tracking:** Once a person is detected, MediaPipe tracks the keypoints across frames using a lightweight alignment model, so the heavy detector only runs periodically.

MediaPipe achieves 30+ FPS on a Pixel phone. The trade-off is accuracy — especially in crowded scenes or when the face detector misses the person.

### Top-Down vs. Bottom-Up

| Aspect | Top-Down (MediaPipe) | Bottom-Up (OpenPose) |
|---|---|---|
| Steps | Detect people → estimate pose per crop | Detect all joints → group into skeletons |
| Accuracy per person | Higher (dedicated crop, full resolution) | May miss small joints |
| Multi-person scaling | $O(N)$ — one model pass per person | $O(1)$ — one pass regardless of people count |
| Occlusion handling | Poor (can't detect occluded people) | Better (parts of occluded person still visible) |
| Speed trade-off | Fast with 1-2 people; slow with many | Constant speed regardless of crowd density |

## Code Implementation

```python
import cv2
import mediapipe as mp
import numpy as np

# MediaPipe Pose
mp_pose = mp.solutions.pose

with mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,  # 0=lite, 1=full, 2=heavy
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:
    frame = cv2.imread("person.jpg")
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(frame_rgb)

    if results.pose_landmarks:
        # 33 landmarks, each with x, y, z, visibility
        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            h, w = frame.shape[:2]
            cx, cy = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)

        # Draw skeleton connections
        mp.solutions.drawing_utils.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
```

### Keypoint Extraction with PyTorch (Conceptual)

```python
import torch
import torch.nn as nn

class PoseEstimationHead(nn.Module):
    """Multi-stage pose estimation with heatmaps and PAFs."""
    def __init__(self, in_channels, num_keypoints=17, num_limbs=19):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.num_limbs = num_limbs

        # Stage 1
        self.stage1_heatmap = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, num_keypoints, 1),
        )
        self.stage1_paf = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, num_limbs * 2, 1),  # 2D vectors
        )

    def forward(self, features):
        heatmaps = self.stage1_heatmap(features)
        pafs = self.stage1_paf(features)
        return heatmaps, pafs

def nms_heatmap(heatmaps, threshold=0.1, kernel_size=3):
    """Non-maximum suppression on heatmaps to find joint candidates."""
    batch_size, num_joints, H, W = heatmaps.shape
    pad = kernel_size // 2
    max_pooled = nn.functional.max_pool2d(heatmaps, kernel_size, stride=1, padding=pad)
    peaks = (heatmaps == max_pooled) & (heatmaps > threshold)

    candidates = []
    for b in range(batch_size):
        img_candidates = []
        for j in range(num_joints):
            y, x = torch.where(peaks[b, j])
            scores = heatmaps[b, j, y, x]
            for k in range(len(x)):
                img_candidates.append((j, x[k].item(), y[k].item(),
                                       scores[k].item()))
        candidates.append(img_candidates)
    return candidates
```

## Interview Angle

**What interviewers ask:**

- "Explain the difference between top-down and bottom-up pose estimation. When would you use each?"
- "What are Part Affinity Fields (PAFs) and why are they needed?"
- "How does OpenPose handle multiple overlapping people?"
- "How does MediaPipe achieve real-time performance on mobile devices?"
- "How would you extend pose estimation to 3D (lifting 2D keypoints to 3D)?"
- "What evaluation metrics are used for pose estimation (PCK, OKS, AP)?"
- "How do you handle keypoints that are occluded or outside the frame?"

**What they look for:**
- Understanding of the bipartite matching problem and how PAFs make it tractable
- Knowledge that bottom-up scales to many people but may miss small/occluded joints; top-down is more accurate per person but slower with crowds
- Awareness of pose estimation as a building block for action recognition, gait analysis, and AR

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Confusing bottom-up with top-down. Bottom-up (OpenPose) detects all joints then groups them into people. Top-down (MediaPipe, AlphaPose) detects people first, then estimates pose within each crop.
    - **Mistake:** Assuming PAFs are part of the loss only. PAFs are predicted during inference too — they are the mechanism for associating parts, not just a training signal.
    - **Mistake:** Ignoring keypoint visibility. Many datasets label occluded keypoints as "not visible." During evaluation, these should not be penalized. Metrics like OKS account for this via visibility flags.
    - **Mistake:** Treating 2D pose estimation as solved for arbitrary scenes. Heavy occlusion, unusual camera angles, and extreme poses (acrobatics) still cause failures.

## Connections

- **Prerequisite:** [Object Detection](object-detection.md) — Top-down pose estimation uses a person detector
- **Related:** [Multi-Object Tracking](multi-object-tracking.md) — Keypoints improve tracking by providing finer correspondence than bounding boxes
- **Related:** [3D Vision](3d-vision.md) — 3D pose lifting from 2D keypoints shares representation ideas with NeRF
- **System Design:** [Video Analysis Pipelines](../../ml-system-design/computer-vision/video-analysis-pipelines.md) — Pose as input for action recognition pipelines

## References

- [OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields](https://arxiv.org/abs/1611.08050) — Cao et al., 2016
- [BlazePose: On-device Real-time Body Pose Tracking](https://arxiv.org/abs/2006.10204) — Bazarevsky et al., 2020
- [DeepCut: Joint Subset Partition and Labeling for Multi Person Pose Estimation](https://arxiv.org/abs/1511.06445) — Pishchulin et al., 2015

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between top-down and bottom-up pose estimation?", "options": ["Top-down uses bottom-up as a preprocessing step", "Top-down detects people first then estimates pose per crop; bottom-up detects all joints first then groups them into people", "Top-down is only for single-person; bottom-up only for multi-person", "They are two names for the same approach"], "correct": 1, "explanation": "Top-down methods (e.g., AlphaPose, MediaPipe) first run a person detector, then crop each detected person and estimate keypoints within the crop. Bottom-up methods (e.g., OpenPose) detect all joints in the image simultaneously using heatmaps, then group joints into person instances using PAFs or similar association mechanisms."}, {"question": "What do Part Affinity Fields (PAFs) represent in OpenPose?", "options": ["The probability that a pixel belongs to a specific body part", "2D vector fields for each limb type that point from one joint to the connected joint, encoding both the direction and orientation of body part connections", "The segmentation mask for each body part", "The confidence score for each detected joint"], "correct": 1, "explanation": "PAFs are 2D vector fields: for each limb type (e.g., left upper arm), every pixel on or near that limb has a vector pointing from the source joint (elbow) toward the target joint (shoulder). During inference, candidate joint pairs are scored by integrating the PAF along the line between them — high score indicates a valid connection."}, {"question": "How does OpenPose handle multi-person scenes efficiently?", "options": ["It runs a person detector and estimates pose per detection", "It is a bottom-up method that detects all joints in a single forward pass, then uses PAF-based bipartite matching to group joints into skeletons — runtime is nearly independent of the number of people", "It crops the image into overlapping patches and processes each patch separately", "It uses tracking to handle multiple people"], "correct": 1, "explanation": "OpenPose&#39;s bottom-up design means the CNN runs once regardless of how many people are present. All joints for all people are detected in a single forward pass. The PAF-based grouping runs as a separate post-processing step that is still very fast (O(K) small bipartite matchings where K is the number of limb types)."}, {"question": "What is MediaPipe&#39;s approach to achieving real-time pose estimation on mobile devices?", "options": ["It uses a very large backbone with heavy pruning", "It uses a top-down approach with a fast face/body detector to crop the person, then a lightweight pose regressor (MobileNetV2-based) that runs only on the crop — enabling 30+ FPS on phones", "It downscales the image to very low resolution", "It only estimates pose every 5 frames and interpolates"], "correct": 1, "explanation": "MediaPipe&#39;s BlazePose detects the face (cheap) to localize the person, then crops the body region and runs a lightweight MobileNetV2-based pose regression network. Once initialized, a tracking model maintains the pose across frames so the detector runs only periodically. This pipeline runs at 30+ FPS on mobile CPUs."}, {"question": "How are keypoints associated into skeletons during OpenPose inference?", "options": ["All detected joints are connected into a single minimum-spanning tree", "For each limb type independently, candidate joints are matched using the PAF integral as the edge weight, solved via bipartite matching (Hungarian algorithm)", "Keypoints are associated by spatial proximity only", "A separate neural network predicts the skeleton connectivity"], "correct": 1, "explanation": "OpenPose treats grouping as K independent bipartite matching problems (one per limb type). For each limb type, all candidate source joints (e.g., elbows) are candidates on the left side and all target joints (e.g., shoulders) on the right. The edge weight between a candidate elbow and shoulder is the line integral of the predicted PAF between them. The Hungarian algorithm then finds the optimal one-to-one assignment."}]'></div>

