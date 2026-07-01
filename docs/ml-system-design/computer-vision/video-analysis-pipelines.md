# Video Analysis Pipelines

> **Problem**: Design a video analysis system for content moderation (detecting inappropriate content) or retail analytics (customer behavior analysis) — handling real-time video streams, action recognition, object tracking, and compute-efficient processing.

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

    subgraph Storage & Analytics
        N --> P[Incident Review UI<br/>human verification]
        O --> Q[Analytics Dashboard<br/>retail metrics]
        O --> R[Data Lake<br/>for model retraining]
    end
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

```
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
    B --> C[Detections: bounding boxes]
    D[Frame t-1 tracks] --> E[Prediction<br/>Kalman filter]
    C & E --> F[Association<br/>Hungarian algorithm]
    F --> G[Updated Tracks<br/>ID assignment]
    G --> H[Track Management<br/>create, update, delete]
    H --> D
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
