---
title: Video Analysis Pipelines
tags:
  - ml-system-design
  - computer-vision
  - video-analysis
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Video Analysis Pipelines

> **Problem**: Design a video analysis system for content moderation (detecting inappropriate content) or retail analytics (customer behavior analysis) — handling real-time video streams, action recognition, object tracking, and compute-efficient processing.

???+ eli5 "🧸 Explain Like I'm 5"
    Video analysis understands not just what's in a frame but what's happening over time: running, fighting, queuing, loitering. The engineering challenge is cost — a 1-hour video at 30 FPS is 108,000 frames, and running a model on every frame is prohibitively expensive. Smart pipelines sample frames, use cheaper models for initial filtering, and only run expensive models on clips that look suspicious. It's also stateful: tracking a person across 100 frames requires connecting detections over time.

## Requirements

### Functional
- Analyze video streams in real-time or near-real-time
- Content moderation: detect violence, nudity, hate symbols, misinformation
- Retail analytics: customer counting, dwell time, heatmaps, queue detection
- Action recognition: classify activities (walking, fighting, stealing)
- Object tracking: follow entities across frames with re-identification
- Alert generation for events of interest

### Non-Functional
- **Scale**: 10K+ concurrent camera streams; 100K+ video uploads/hour
- **Latency**: < 1s for real-time alerts; < 30s for uploaded video analysis
- **Accuracy**: Detection rate > 0.95 for moderation; tracking accuracy > 0.90
- **Compute cost**: < $0.01 per minute of video processed
- **Privacy**: GDPR/CCPA compliance, face blurring, data retention policies

## Architecture Overview

```mermaid
flowchart TB
    subgraph Input Sources
        A[Live Camera Streams<br/>RTSP / HLS] --> B[Stream Ingestion<br/>FFmpeg / GStreamer]
        C[User Uploads<br/>videos for moderation] --> D[Upload Processing]
    end

    subgraph Frame Processing
        B --> E[Frame Sampler<br/>configurable FPS strategy]
        D --> E
        E --> F[Scene Change Detector<br/>avoid redundant processing]
        F --> G[Frame Buffer<br/>sliding window]
    end

    subgraph Analysis Pipeline
        G --> H[Object Detection<br/>YOLO / DETR per frame]
        G --> I[Action Recognition<br/>clip-level classification]
        G --> J[Scene Classification<br/>context understanding]
        H --> K[Object Tracking<br/>multi-object tracker]
    end

    subgraph Event Processing
        K --> L[Event Detector<br/>behavior rules + ML]
        I --> L
        J --> L
        L --> M{Event of Interest?}
        M -->|Yes| N[Alert System<br/>Slack, PagerDuty, dashboard]
        M -->|No| O[Analytics Store<br/>counts, trajectories, heatmaps]
    end

    subgraph "Storage & Analytics"
        N --> P[Incident Review UI<br/>human verification]
        O --> Q[Analytics Dashboard<br/>retail metrics]
        O --> R[Data Lake<br/>for model retraining]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Frame Sampling Strategies

### Why Not Process Every Frame?

| FPS | Frames/min | Compute Cost | Use Case |
|-----|-----------|--------------|----------|
| 30 (every frame) | 1,800 | 100% | Critical security, short clips |
| 15 | 900 | 50% | Real-time moderation |
| 5 | 300 | 17% | Retail analytics |
| 1 | 60 | 3% | Long-form content, low-priority |
| Adaptive | Variable | 10-50% | Best cost/quality trade-off |

### Adaptive Frame Sampling

```mermaid
flowchart LR
    A[Video Frame] --> B[Scene Change Detector<br/>histogram diff, optical flow]
    B --> C{Significant<br/>change?}
    C -->|Yes| D[Process full analysis<br/>detection + tracking + action]
    C -->|No| E{Tracking active?}
    E -->|Yes| F[Lightweight tracking update<br/>Kalman filter only]
    E -->|No| G[Skip frame<br/>use cached result]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Keyframe Extraction

| Method | What It Detects | Use Case |
|--------|----------------|----------|
| Scene change | Shot boundaries, cuts | Video editing, content segmentation |
| Motion threshold | Significant movement | Action detection |
| Periodic | Every Nth frame | Baseline sampling |
| Content-aware | Face/object presence | Content moderation |

## Action Recognition

### Model Architectures

| Model | Architecture | Input | Kinetics-400 Top-1 | Speed |
|-------|-------------|-------|-------------------|-------|
| I3D | Two-stream 3D CNN | 64 frames | 71.1% | ~100ms/clip |
| SlowFast | Dual-pathway (slow + fast) | 32+64 frames | 79.8% | ~80ms/clip |
| TimeSFormer | Divided space-time attention | 8 frames | 80.7% | ~60ms/clip |
| ViViT | Video Vision Transformer | 32 frames | 81.3% | ~120ms/clip |
| VideoMAE v2 | Masked autoencoder pre-training | 16 frames | 86.1% | ~50ms/clip |
| InternVideo2 | Foundation video model | 16 frames | 87.0% | ~80ms/clip |

### Temporal Modeling

```text
Clip-level classification:
  [f1, f2, ..., f16] → Video Transformer → Action label

  Example:
  Input: 16 frames of a person in a store
  Output: "shoplifting" (0.87 confidence)

Hierarchical:
  Short clips (1s) → atomic actions
  Longer segments (10s) → activities
  Full video → event understanding
```

### Real-Time Action Detection

| Approach | Latency | Accuracy | Use Case |
|----------|---------|----------|----------|
| Per-clip classification | 50-100ms | High | Batch video analysis |
| Sliding window | 100-200ms | High | Real-time stream |
| Online (causal) | 10-30ms | Moderate | Ultra-low latency |
| Two-stage (detect then classify) | 200-500ms | Highest | Content moderation |

## Video Object Tracking

### Multi-Object Tracking (MOT)

```mermaid
flowchart LR
    A[Frame t] --> B[Object Detector<br/>YOLO / DETR]
    B --> C["Detections: bounding boxes"]
    D[Frame t-1 tracks] --> E[Prediction<br/>Kalman filter]
    C & E --> F[Association<br/>Hungarian algorithm]
    F --> G[Updated Tracks<br/>ID assignment]
    G --> H[Track Management<br/>create, update, delete]
    H --> D

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Tracking Algorithms

| Algorithm | Method | Strengths | Speed |
|-----------|--------|-----------|-------|
| SORT | Kalman filter + Hungarian | Fast, simple | ~1ms/frame |
| ByteTrack | Associate low-confidence detections | Better recall | ~2ms/frame |
| BoT-SORT | Camera motion compensation | Robust to camera movement | ~3ms/frame |
| OC-SORT | Observation-centric SORT | Handles occlusion | ~3ms/frame |
| StrongSORT | Deep Re-ID features | Best identity preservation | ~10ms/frame |

### Re-Identification (Re-ID)

| Scenario | Challenge | Solution |
|----------|-----------|----------|
| Person leaves and re-enters | Track ID lost | Re-ID model (appearance embedding) |
| Occlusion | Temporary track loss | Predict through occlusion, re-associate |
| Camera handoff | Multi-camera tracking | Cross-camera Re-ID model |
| Similar-looking people | ID switches | Richer appearance features, gait analysis |

**Interview tip**: Tracking is what makes video analysis different from image analysis. Discuss the detection-tracking paradigm: run expensive detection periodically, use cheap tracking between detections.

## Compute Optimization

### Cascaded Processing

```mermaid
flowchart LR
    A[Video Frame] --> B[Lightweight Filter<br/>motion detection, ~1ms]
    B --> C{Motion<br/>detected?}
    C -->|No| D[Skip expensive models<br/>use cached result]
    C -->|Yes| E[Fast Detector<br/>YOLOv8-nano, ~5ms]
    E --> F{Objects<br/>of interest?}
    F -->|No| G[Log metadata only]
    F -->|Yes| G[Full Analysis Pipeline<br/>tracking + action + context]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Optimization Strategies

| Strategy | Compute Savings | Accuracy Impact | Use Case |
|----------|----------------|-----------------|----------|
| Adaptive FPS | 50-80% | Minimal | Static scenes, surveillance |
| Cascaded classifiers | 60-70% | Minimal | Filter easy negatives early |
| Edge processing | 80% bandwidth | None | Camera-side preprocessing |
| Model distillation | 3-5x | 1-3% | Replace large models with small |
| INT8 quantization | 2-4x | < 1% | Edge deployment |
| TensorRT optimization | 2-3x | Negligible | GPU inference |

### Edge vs Cloud Processing

| Approach | Latency | Bandwidth | Compute | Use Case |
|----------|---------|-----------|---------|----------|
| All cloud | High | High | Centralized | Batch analysis |
| Edge preprocess + cloud | Low | Medium | Distributed | Real-time with complex models |
| All edge | Lowest | Low | Distributed | Privacy-critical, offline |

## Content Moderation

### Moderation Taxonomy

| Category | Examples | Detection Method |
|----------|---------|-----------------|
| Violence | Fights, weapons, blood | Action recognition + object detection |
| Nudity | Explicit content | Skin detection + scene classification |
| Hate symbols | Swastikas, extremist imagery | Logo/symbol detection model |
| Self-harm | Dangerous activities | Action + context classification |
| Misinformation | Deepfakes, manipulated media | Forgery detection models |
| Spam | Repetitive, irrelevant content | Visual + text analysis |

### Moderation Pipeline

```mermaid
flowchart TB
    A[Uploaded Video] --> B[Rapid Screening<br/>thumbnail + metadata check]
    B --> C{Obvious violation?}
    C -->|Yes| D[Auto-reject<br/>immediate action]
    C -->|No| E[Frame Sampling<br/>extract key frames]
    E --> F[Multi-Model Ensemble<br/>violence, nudity, hate]
    F --> G[Confidence Aggregation<br/>weighted average]
    G --> H{Risk Level}
    H -->|High| I[Auto-remove + notify]
    H -->|Medium| J[Human Review Queue]
    H -->|Low| K[Approve + monitor]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Retail Analytics

### Analytics Use Cases

| Metric | How It's Computed | Business Value |
|--------|------------------|----------------|
| Customer count | Person detection + tracking | Traffic analysis |
| Dwell time | Track duration in zones | Engagement measurement |
| Heatmap | Spatial density of tracks | Store layout optimization |
| Queue length | Person counting in checkout area | Staffing optimization |
| Conversion rate | Entries vs purchases | Marketing effectiveness |
| Product interaction | Hand/object detection near shelves | Product placement |

### Privacy-Preserving Analytics

| Technique | What It Does | Compliance |
|-----------|-------------|------------|
| Face blurring | Blur faces in stored video | GDPR, CCPA |
| On-device processing | Compute analytics at edge, send only metrics | Data minimization |
| Differential privacy | Add noise to aggregate statistics | Privacy guarantees |
| Anonymized tracking | Track without identity | No PII stored |
| Data retention limits | Auto-delete video after N days | Regulatory compliance |

**Interview tip**: Privacy is not optional — it's a legal requirement. Always discuss GDPR/CCPA compliance, data minimization, and anonymization techniques. Interviewers will ask.

## Evaluation

### Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| Detection rate (moderation) | Violations caught / total violations | > 0.95 |
| False positive rate | False alarms / total alarms | < 0.05 |
| Tracking accuracy (MOTA) | Multi-object tracking accuracy | > 0.85 |
| Re-ID accuracy | Correct re-identification rate | > 0.80 |
| Action recognition accuracy | Correct action classification | > 0.80 |
| Processing throughput | Minutes of video / GPU-hour | > 60 min/GPU-hr |

### Error Analysis

| Error Type | Example | Mitigation |
|-----------|---------|------------|
| False alarms | Normal activity flagged as violence | Higher threshold, human review |
| Missed events | Subtle shoplifting not detected | Multiple camera angles, longer context |
| ID switches | Track identity confused after occlusion | Re-ID model, appearance features |
| Lighting variation | Night/dark scenes fail | IR cameras, low-light augmentation |
| Occlusion | People behind shelves | Multi-camera fusion, prediction |

## Interview Tips

1. **Frame sampling is the first design decision**: Processing every frame at 30 FPS is expensive. Discuss adaptive sampling strategies that balance cost and coverage.

2. **Detection vs tracking**: Run expensive detection models periodically, use lightweight tracking between detections. This is the key efficiency insight.

3. **Action recognition is the hard problem**: Object detection in video is solved; understanding what's happening (actions, behaviors, events) is where the research frontier is.

4. **Privacy is a first-class concern**: Face blurring, data retention, on-device processing, GDPR compliance — discuss these proactively.

5. **Edge vs cloud trade-off**: Edge processing reduces bandwidth and latency but limits model complexity. Cloud processing enables complex models but adds latency and cost.

6. **Cascaded processing is the production pattern**: Lightweight filter → fast detector → full analysis pipeline. Most frames are uninteresting; filter them cheaply.

7. **Know real-world applications**: Content moderation (TikTok, YouTube), retail analytics (Aisle 24, Trax), autonomous driving (Tesla, Waymo) — reference these to ground the discussion.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is adaptive frame sampling preferred over fixed-rate sampling in production video analysis systems?", "options": ["Fixed-rate sampling always misses critical events between sampled frames", "Adaptive sampling processes every frame but skips expensive models on static scenes", "Adaptive sampling allocates compute to frames with significant visual changes, reducing cost while maintaining coverage", "Fixed-rate sampling requires more GPU memory for buffering"], "correct": 2, "explanation": "Adaptive sampling detects scene changes via histogram differences or optical flow and only runs full analysis on frames with significant motion. Static scenes are skipped or processed with lightweight tracking only, achieving 50-80% compute savings with minimal accuracy loss."}, {"question": "Which action recognition architecture uses a dual-pathway design with slow and fast streams to capture spatial and temporal information at different rates?", "options": ["I3D, which applies 3D convolutions across two-stream input", "TimeSFormer, which uses divided space-time attention", "SlowFast, which processes spatial content at low FPS and temporal motion at high FPS", "VideoMAE v2, which uses masked autoencoder pre-training on video clips"], "correct": 2, "explanation": "SlowFast uses a slow pathway operating at low frame rate to capture spatial semantics and a fast pathway at high frame rate to capture rapid temporal motion. This biologically-inspired design achieves strong accuracy while controlling compute cost."}, {"question": "What is the key principle behind cascaded processing in video analysis?", "options": ["Run all models on every frame for maximum accuracy, then filter results", "Use progressively more expensive models to filter out uninteresting frames cheaply before full analysis", "Split video into independent segments and process them in parallel", "Alternate between detection and tracking to reduce per-frame computation"], "correct": 1, "explanation": "Cascaded processing applies a hierarchy of models from cheap to expensive: a lightweight motion detector filters out static frames, a fast detector screens for objects of interest, and only promising frames enter the full analysis pipeline. Most frames are discarded early at minimal cost."}, {"question": "Which privacy-preserving technique processes video analytics entirely at the camera or edge device and transmits only aggregate metrics to the cloud?", "options": ["Differential privacy, which adds mathematical noise to aggregate statistics", "Face blurring, which obscures identities in stored video footage", "Anonymized tracking, which assigns random IDs without persistent identity", "On-device processing, which computes analytics locally and sends only metrics like counts and heatmaps"], "correct": 3, "explanation": "On-device processing is the strongest privacy approach because raw video never leaves the edge device. Only derived metrics (customer counts, dwell times, heatmaps) are transmitted, ensuring no personally identifiable information reaches the cloud and satisfying data minimization requirements under GDPR."}, {"question": "What metric is used to evaluate multi-object tracking performance across frames, and what does a score above 0.85 indicate?", "options": ["MOTA (Multi-Object Tracking Accuracy), indicating the tracker correctly maintains object identities with few ID switches and misses", "MRR (Mean Reciprocal Rank), indicating the first correct detection appears in the top position", "Recall@10, indicating at least 9 of 10 relevant objects are tracked", "AUC-ROC, indicating strong discrimination between tracked and untracked objects"], "correct": 0, "explanation": "MOTA combines false positives, false negatives, and identity switches into a single tracking quality metric. A MOTA above 0.85 means the tracker reliably maintains consistent object identities across frames with minimal errors, which is essential for applications like retail analytics and autonomous driving."}]'></div>

<div class="flashcard-deck" data-deck-id="video-analysis-pipelines" data-cards='[{"front": "What is the key cost challenge in video analysis?", "back": "A 1-hour video at 30 FPS has 108,000 frames. Running expensive models on every frame is prohibitively costly. Smart pipelines sample frames strategically and use tiered models."}, {"front": "How does the tiered processing pipeline work for video analysis?", "back": "Tier 1: Lightweight frame-level classifier (run on sampled frames, 1 FPS). Tier 2: Temporal model (action recognition, object tracking) on segments flagged by Tier 1. Tier 3: Expensive model (face recognition, content understanding) on critical segments."}, {"front": "How does action recognition work in video analysis?", "back": "3D CNNs (I3D, C3D) or Video Transformers (TimeSformer, ViViT) process spatiotemporal volumes. They learn both spatial features (what objects) and temporal features (how they move over time)."}, {"front": "What is the challenge of object tracking across video frames?", "back": "Tracking requires associating detections across frames, handling occlusions, appearance changes, and multiple objects crossing paths. Deep SORT, ByteTrack, and transformer-based trackers address these challenges."}, {"front": "How does the system handle real-time video streams for content moderation?", "back": "Frame sampling (1-2 FPS), lightweight flagging model for initial detection, and temporal consistency checks. Only flagged segments trigger human review or more expensive analysis."}, {"front": "How is video analysis evaluated?", "back": "Frame-level accuracy (classification per frame), temporal action detection (start/end time accuracy), tracking metrics (MOTA, IDF1), and system-level metrics (processing speed, cost per hour of video)."}, {"front": "What data augmentation techniques improve video model robustness?", "back": "Temporal cropping (different clip lengths), frame dropping simulation, speed perturbation, spatial transforms (crop, flip), and mixing of clips from different videos. These improve generalization to real-world video conditions."}]'></div>
