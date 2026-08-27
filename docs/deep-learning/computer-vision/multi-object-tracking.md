---
title: "Multi-Object Tracking"
tags:
  - computer-vision
  - tracking
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Multi-Object Tracking

## TL;DR

Multi-object tracking (MOT) maintains identity for multiple objects across video frames. The dominant paradigm is **tracking-by-detection**: run an object detector on every frame, then associate detections into consistent tracks using a combination of motion prediction (Kalman filter) and appearance similarity (ReID embeddings). SORT uses only motion (IoU + Kalman filter), achieving 260+ FPS but suffering from frequent ID switches. DeepSORT adds a ReID appearance feature extractor, reducing ID switches at the cost of extra computation. ByteTrack improves on SORT by using low-confidence detections (from occlusion or blur) instead of discarding them. For production systems, the choice balances accuracy (IDF1 score) against throughput (FPS) and latency.

## Intuition

Tracking is the video extension of detection. A detector gives you bounding boxes per frame. Tracking's job is to answer: "which of these boxes in frame $t$ correspond to the same object seen in frame $t-1$?" This requires two things: predicting where each tracked object will be in the next frame (motion model), and measuring how similar the new detections are to existing tracklets (appearance model or spatial overlap).

The simplest tracker works with just spatial overlap: if the new box overlaps a predicted box enough, it's the same object. Real-world complications — occlusion, camera motion, re-entering the frame — demand richer models.

!!! tip "Analogy"
    Multi-object tracking is like a busy airport gate agent keeping track of a group of 20 students on a field trip. The agent has a list of students (tracks). After each security checkpoint (frame), the agent counts heads: "Is that student over there one of mine, or a stranger?" If the student's uniform matches (appearance), the agent keeps them assigned. If they walked away and came back (re-identification), the agent must match them by their face (ReID features). If a student is temporarily hidden behind a pillar (occlusion), the agent predicts where they'll emerge and holds their spot (Kalman prediction).

## Key Equations

### 1. Kalman Filter: State Prediction & Update

The Kalman filter predicts the current state from the previous state, then corrects based on the new measurement.

**Prediction step:**

$$\hat{x}_{t|t-1} = F \cdot \hat{x}_{t-1|t-1}$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$P_{t|t-1} = F \cdot P_{t-1|t-1} \cdot F^T + Q$$

???+ eli5 "🧸 Explain Like I'm 5"
    The Kalman filter tracks objects in two phases. Prediction (before seeing the new frame):
    apply the motion model F (e.g., constant velocity: position + velocity × time) to get the
    expected new position x̂. The covariance P grows because time has passed and uncertainty
    increases: F·P·F^T propagates old uncertainty through the motion model, and Q adds process
    noise (the object might have accelerated or turned). Think of it as: "I know where you were
    a moment ago, and I know how things typically move — here's my best guess where you are now,
    plus how uncertain I am about it."

**Update step:**

$$K_t = P_{t|t-1} \cdot H^T \cdot (H \cdot P_{t|t-1} \cdot H^T + R)^{-1}$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$\hat{x}_{t|t} = \hat{x}_{t|t-1} + K_t \cdot (z_t - H \cdot \hat{x}_{t|t-1})$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$P_{t|t} = (I - K_t \cdot H) \cdot P_{t|t-1}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Update (after seeing the new detection): K_t is the Kalman gain — how much to trust the
    new measurement versus the prediction. If prediction covariance P is large (uncertain) and
    measurement noise R is small (good detector), K_t is large: trust the detection heavily.
    If P is small (confident prediction) and R is large (noisy detector), K_t is small: trust
    the prediction more. The state update x̂_{t|t} moves the prediction toward the detection
    by K_t × (measurement − predicted measurement). The covariance update (I − K_t·H)·P shrinks
    P because the new measurement reduced uncertainty. Kalman filters are the classic algorithm
    behind SORT and DeepSORT for tracking bounding boxes frame-to-frame.

Read this as: predict where the object should be based on a constant-velocity model ($F$). The prediction has uncertainty ($P$). When a new detection arrives as measurement $z_t$, compute the optimal blending factor $K_t$ (Kalman gain) between prediction and measurement. More certain prediction → trust prediction more; more certain measurement → trust measurement more.

| Symbol | Meaning |
|---|---|
| $\hat{x}$ | state estimate (position, velocity) |
| $F$ | state transition matrix (constant velocity model) |
| $P$ | state covariance (uncertainty) |
| $Q$ | process noise (how much uncertainty per step) |
| $K_t$ | Kalman gain (blending factor) |
| $z_t$ | measurement (detected box) |
| $H$ | measurement matrix (maps state to measurement space) |
| $R$ | measurement noise |

**Mini-example:** Object moving right at 1 pixel/frame. State: $x = [10, 10, 1, 0]^T$ (center_x, center_y, v_x, v_y). Prediction: $\hat{x}_{t|t-1} = [11, 10, 1, 0]$ (moved right 1px). Measurement $z_t = [11.2, 9.8]$ (detection). Kalman gain $K \approx [0.8, 0.8, ...]$ means blend 80% measurement + 20% prediction: updated state = [11.16, 9.84, 1, 0] (slightly corrected).

???+ eli5 "🧸 Explain Like I'm 5"
    You're watching a ball roll across the floor behind a low wall. You can see the ball before it goes behind the wall and after it comes out, but not while it's hidden. The Kalman filter is your brain guessing where the ball is while you can't see it. "It was going that fast in that direction, so now it should be about... here." When you see it again, you check: "Was my guess close?" If yes, you trust your guess a little. If the ball appeared somewhere surprising, you trust the new measurement instead. The Kalman gain is just how much you trust what you see vs. what you predict.

### 2. Hungarian Algorithm for Data Association

Given a cost matrix $C$ of size $N_{\text{tracks}} \times N_{\text{detections}}$ (cost = 1 - IoU for SORT, or a weighted combination of appearance and motion distance for DeepSORT), the optimal assignment minimizes the total cost:

$$\min_{\pi} \sum_{i=1}^{N_{\text{tracks}}} C[i, \pi(i)]$$

???+ eli5 "🧸 Explain Like I'm 5"
    You have N tracks (people you're already following) and M detections (people the detector
    found in the new frame). You need to pair each track to at most one detection — a one-to-one
    match. The cost matrix C[i,j] = 1 − IoU tells you how expensive it is to pair track i with
    detection j (0 = perfect overlap, 1 = no overlap). The Hungarian algorithm finds the
    assignment π that minimizes total cost — like assigning workers to jobs so the total
    commute time is smallest. It runs in O(n³) time, which for ~100 tracks per frame is
    effectively instant on modern hardware.

where $\pi$ is a one-to-one assignment function. The Hungarian algorithm solves this in $O(n^3)$ time, but with at most a few hundred tracks/detections per frame, this is effectively real-time.

## How It Works

### SORT (Simple Online and Realtime Tracking)

SORT uses the minimal setup for tracking-by-detection:

1. **Detection:** Run an object detector (e.g., YOLO) on each frame.
2. **Motion prediction:** A Kalman filter with constant-velocity model predicts each track's position in the next frame.
3. **Data association:** Compute IoU between predicted track boxes and detected boxes. Build the cost matrix as $1 - \text{IoU}$. Use Hungarian algorithm for optimal assignment.
4. **Track management:** Unmatched detections become new tracks. Unmatched tracks are kept for $\text{Amax}$ frames ($\text{Amax} = 1$ in standard SORT — one missed frame terminates the track). Tracks matched for fewer than $\text{min hits}$ frames are not published (to filter false positives).

### DeepSORT

DeepSORT adds appearance features to handle occlusion and re-identification:

1. **Feature extraction:** A separate ReID network (typically a CNN trained on person-reid datasets) extracts a 128-D or 256-D appearance embedding for each detection.
2. **Appearance gallery:** Each track maintains a gallery of the last 100 appearance features. The appearance cost is computed as the minimum cosine distance between the current detection's feature and the track's gallery.
3. **Combined cost:** $C = \lambda C_{\text{motion}} + (1 - \lambda) C_{\text{appearance}}$, where $C_{\text{motion}}$ is Mahalanobis distance from the Kalman prediction and $C_{\text{appearance}}$ is cosine distance in appearance space.
4. **Cascade matching:** Higher-priority matching for tracks that were recently matched (to favor short-term associations).

### ByteTrack

ByteTrack's insight: low-confidence detections (e.g., from occlusion) are not all false positives — many are real objects that the detector is uncertain about. Standard SORT discards all detections below a confidence threshold. ByteTrack uses a two-stage matching:

1. **High-confidence detections** ($\text{score} > \tau_{\text{high}}$): Match with existing tracks using IoU + Hungarian.
2. **Low-confidence detections** ($\tau_{\text{low}} < \text{score} \leq \tau_{\text{high}}$): Match only with unmatched tracks from step 1. This recovers objects that were partially occluded.

```mermaid
graph TD
    A[Frame t] --> B[Object Detector]
    B --> C[Detections + Confidence]
    C --> D{Confidence > τ_high?}
    D -->|Yes| E[Match with tracks<br/>using IoU + Hungarian]
    D -->|No, but > τ_low| F[Match with unmatched tracks]
    E --> G[Update Kalman states]
    F --> G
    G --> H[Publish tracks]
    H --> I[Predict positions for frame t+1]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter

class KalmanBoxTracker:
    """Kalman filter for bounding box tracking (SORT)."""
    count = 0

    def __init__(self, bbox):
        # bbox: [x1, y1, x2, y2] — top-left, bottom-right
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])  # constant velocity model
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])
        # Convert [x1, y1, x2, y2] to [cx, cy, s, r]
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        s = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])  # area
        r = (bbox[3] - bbox[1]) / (bbox[2] - bbox[0])   # aspect ratio
        self.kf.x[:4] = np.array([cx, cy, s, r])
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.hits = 0

    def predict(self):
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] = 0
        self.kf.predict()
        self.time_since_update += 1
        return self.get_bbox()

    def update(self, bbox):
        self.time_since_update = 0
        cx, cy, s, r = self.bbox_to_state(bbox)
        self.kf.update(np.array([cx, cy, s, r]))
        self.hits += 1

    def get_bbox(self):
        cx, cy, s, r = self.kf.x[:4]
        w = np.sqrt(s / r)
        h = s / w
        return np.array([cx - w/2, cy - h/2, cx + w/2, cy + h/2])

    @staticmethod
    def bbox_to_state(bbox):
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        s = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        r = (bbox[3] - bbox[1]) / (bbox[2] - bbox[0])
        return cx, cy, s, r

def associate_detections_to_tracks(detections, tracks, iou_threshold=0.3):
    """
    Match detections to predicted track positions using IoU + Hungarian.
    """
    cost_matrix = np.zeros((len(tracks), len(detections)))
    for t, track in enumerate(tracks):
        for d, det in enumerate(detections):
            cost_matrix[t, d] = 1 - compute_iou(track, det)

    row_indices, col_indices = linear_sum_assignment(cost_matrix)
    matched, unmatched_detections, unmatched_tracks = [], [], []

    for d in range(len(detections)):
        if d not in col_indices:
            unmatched_detections.append(d)

    for t, d in zip(row_indices, col_indices):
        if cost_matrix[t, d] > 1 - iou_threshold:
            unmatched_detections.append(d)
            unmatched_tracks.append(t)
        else:
            matched.append((t, d))

    for t in range(len(tracks)):
        if t not in row_indices:
            unmatched_tracks.append(t)

    return matched, unmatched_detections, unmatched_tracks
```

## Interview Angle

**What interviewers ask:**

- "Explain the tracking-by-detection paradigm. What are its limitations?"
- "What is the role of the Kalman filter in SORT?"
- "How does DeepSORT reduce identity switches compared to SORT?"
- "What problem does ByteTrack solve that SORT does not?"
- "How does the Hungarian algorithm work for data association?"
- "How would you handle tracking through long-term occlusion?"
- "What evaluation metrics matter for MOT (MOTA, IDF1, HOTA)?"

**What they look for:**
- Understanding that tracking is fundamentally a data association problem, not a detection problem
- Knowledge of the motion model (Kalman) vs. appearance model (ReID) trade-off
- Awareness of real-world failure modes: occlusion, abrupt motion, similar-looking objects, camera shake

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Thinking Kalman filter assumes Gaussian noise. Yes, it does — and real-world tracking noise is often non-Gaussian (sudden acceleration, occlusion). The filter still works well in practice because the association step (Hungarian) acts as a gatekeeper.
    - **Mistake:** Ignoring track management edge cases. A new track should not be published until it has been matched for several frames (to filter detector false positives). A track should be terminated after Amax misses (don't keep dead tracks forever).
    - **Mistake:** Using only IoU for association with fast-moving objects. When objects move more than their own width between frames, IoU drops to zero. Use Kalman-predicted positions to offset this.
    - **Mistake:** Running ReID feature extraction on every detection in every frame. This is expensive. DeepSORT only runs ReID on unmatched detections after the first association round (cascade matching).

## Connections

- **Prerequisite:** [Object Detection](object-detection.md) — Tracking-by-detection relies on a detector per frame
- **Related:** [Instance Segmentation](instance-segmentation.md) — Instance masks provide shape information for better association
- **Related:** [Keypoint and Pose Estimation](keypoint-pose-estimation.md) — Keypoint tracks enable activity recognition
- **System Design:** [Video Analysis Pipelines](../../ml-system-design/computer-vision/video-analysis-pipelines.md) — Most production trackers follow the SORT/DeepSORT paradigm

## References

- [Simple Online and Realtime Tracking](https://arxiv.org/abs/1602.00763) — Bewley et al., 2016
- [Deep SORT: Simple Online and Realtime Tracking with a Deep Association Metric](https://arxiv.org/abs/1703.07402) — Wojke et al., 2017
- [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864) — Zhang et al., 2021

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the core idea of tracking-by-detection?", "options": ["Train a single model that predicts tracks directly from video", "Run an object detector on each frame, then associate detections across frames into tracks using motion and/or appearance models", "Track objects using optical flow only", "Detect objects only in the first frame and predict their positions in all subsequent frames"], "correct": 1, "explanation": "Tracking-by-detection decouples the problem into: (1) detect objects in each frame independently, (2) associate detections over time into consistent tracks. This leverages powerful image-based detectors and allows the tracking module to be detection-agnostic."}, {"question": "What is the main weakness of SORT (using only IoU + Kalman filter)?", "options": ["It is too slow for real-time use", "It produces many identity switches (ID switches) during occlusion because it has no appearance model and terminates tracks after a single miss", "It cannot handle multiple objects", "It requires a GPU"], "correct": 1, "explanation": "SORT uses only spatial overlap (IoU) for association. When an object is occluded, its track is terminated after Amax=1 frame. When it reappears, it gets a new ID. There is no appearance model to recognize that the reappearing object is the same one. DeepSORT fixes this with ReID features."}, {"question": "How does ByteTrack reduce ID switches compared to SORT?", "options": ["It uses a deeper ReID network", "It does not discard low-confidence detections — it uses a second matching stage to associate low-confidence detections with unmatched tracks from the first stage", "It replaces the Kalman filter with a particle filter", "It uses optical flow for association"], "correct": 1, "explanation": "SORT discards all detections below a confidence threshold, losing partially occluded objects. ByteTrack uses two stages: match high-confidence detections first, then match low-confidence detections with tracks that were unmatched in the first stage. This recovers objects under occlusion."}, {"question": "What does the Hungarian algorithm compute in MOT?", "options": ["The velocity of each object", "The optimal one-to-one assignment between tracks and detections that minimizes the total matching cost", "The probability that two detections belong to the same object", "The Kalman gain for each track"], "correct": 1, "explanation": "The Hungarian algorithm takes a cost matrix of shape (N_tracks, N_detections) where cost[i,j] = 1 - IoU(track_i, detection_j) (or a combined appearance+motion cost). It finds the minimum-cost one-to-one assignment, which is the most likely matching between existing tracks and new detections."}, {"question": "What is the purpose of the appearance feature (ReID embedding) in DeepSORT?", "options": ["To improve detection accuracy", "To reduce ID switches by recognizing objects based on visual appearance even when they are temporarily occluded or when spatial overlap fails", "To speed up the Kalman filter", "To resize detection boxes"], "correct": 1, "explanation": "DeepSORT adds a CNN-based ReID model that extracts an appearance feature vector for each detection. Each track maintains a gallery of recent appearance features. The association cost includes both Mahalanobis distance (motion) and cosine distance (appearance), enabling the tracker to re-identify objects after occlusion."}]'></div>

