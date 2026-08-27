---
title: Object Detection Systems
tags:
  - ml-system-design
  - computer-vision
  - object-detection
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Object Detection Systems

> **Problem**: Design an object detection system for autonomous driving (detecting vehicles, pedestrians, traffic signs) or manufacturing defect detection — handling real-time inference, 3D detection, small object detection, and edge deployment.

???+ eli5 "🧸 Explain Like I'm 5"
    Object detection answers two questions at once: what is in the image, and exactly where is it? Self-driving cars need this in real time: detect every pedestrian, vehicle, and sign in the camera feed dozens of times per second. The model must be fast enough to run on the car's hardware, accurate enough not to miss a pedestrian, and robust to rain, night, and unusual scenarios it may not have trained on.
## Requirements

Start by pinning down the operating domain. "Object detection" sounds generic, but autonomous driving, manufacturing, retail analytics, and medical imaging optimize for different mistakes.

### Functional
- Detect and localize objects with bounding boxes (2D) or 3D cuboids
- Classify detected objects into relevant categories
- Track objects across frames (video streams)
- Handle varying conditions: lighting, weather, occlusion, scale
- Provide confidence scores and uncertainty estimates
- Support human review or downstream escalation for low-confidence detections

### Non-Functional
- **Scale**: 30 FPS real-time (autonomous driving); 100+ images/sec (manufacturing)
- **Latency**: < 33ms per frame (autonomous driving); < 10ms per image (manufacturing)
- **Accuracy**: mAP > 0.75 (autonomous driving); Detection rate > 0.99 (manufacturing defects)
- **Edge deployment**: Run on embedded GPU (NVIDIA Orin, Jetson) or specialized hardware
- **Safety**: Fail-safe behavior, redundancy for safety-critical applications

### Clarifying Questions

| Question | Why It Matters |
|----------|----------------|
| Is this image, video, or multi-sensor input? | Video needs tracking and temporal smoothing; LiDAR or radar changes the architecture. |
| Which errors are more expensive: false positives or false negatives? | Manufacturing often tolerates review queues; driving cannot miss pedestrians. |
| What is the deployment target? | Cloud GPUs, embedded GPUs, phones, and factory cameras have different latency and memory budgets. |
| Are labels stable or evolving? | New product SKUs, defect types, or traffic signs require an active labeling and retraining loop. |
| Does the output feed an automated action? | Safety-critical systems need uncertainty handling, fallback behavior, and audit logs. |

### Success Metrics

Use one offline metric, one runtime metric, and one business or safety metric. That keeps the design from over-optimizing benchmark mAP while missing the real product constraint.

| Domain | Offline Metric | Runtime Metric | Product/Safety Metric |
|--------|----------------|----------------|-----------------------|
| Autonomous driving | mAP by class, distance, and weather | P99 frame latency, dropped frames | Missed vulnerable-road-user events per mile |
| Manufacturing | Recall at fixed false-positive rate | Images/sec per inspection lane | Escaped defects and manual-review load |
| Retail analytics | Counting accuracy by SKU and shelf | Camera throughput and uptime | Out-of-stock detection delay |
| Document or medical imaging | Recall on rare classes | Batch latency and review queue age | Reviewer time saved without missed critical findings |

## Architecture Overview

```mermaid
flowchart TB
    subgraph Sensor Input
        A[Camera Feed<br/>RGB, 30 FPS] --> B[Frame Buffer]
        C[LiDAR Point Cloud<br/>3D coordinates] --> D[Point Cloud Processor]
        B --> E[2D Detection Pipeline]
        D --> F[3D Detection Pipeline]
    end

    subgraph Detection
        E --> G[Backbone<br/>ResNet / CSPDarknet]
        G --> H[Neck<br/>FPN / PANet]
        H --> I[Detection Head<br/>anchor-based or anchor-free]
        F --> J[Point Cloud Backbone<br/>PointPillars / VoxelNet]
        J --> K[3D Detection Head]
    end

    subgraph "Fusion & Post-Processing"
        I --> L[2D Detections<br/>boxes, classes, scores]
        K --> M[3D Detections<br/>cuboids, classes, scores]
        L --> N[Multi-Modal Fusion<br/>camera + LiDAR]
        M --> N
        N --> O[NMS / Soft-NMS]
        O --> P[Tracking<br/>multi-object tracker]
    end

    subgraph Decision
        P --> Q[Planning Module<br/>autonomous driving]
        P --> R[Defect Classification<br/>manufacturing]
        Q --> S[Vehicle Control]
        R --> T[Quality Control Alert]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Model Architectures

### Two-Stage Detectors

| Model | Architecture | mAP (COCO) | Speed | Best For |
|-------|-------------|------------|-------|----------|
| Faster R-CNN | RPN + RoI pooling + classifier | 42.0 | ~100ms | High accuracy, moderate speed |
| Cascade R-CNN | Multi-stage refinement | 46.3 | ~150ms | Highest accuracy, complex scenes |
| Mask R-CNN | Faster R-CNN + segmentation mask | 39.8 (box) | ~120ms | Detection + segmentation |

### One-Stage Detectors

| Model | Architecture | mAP (COCO) | Speed | Best For |
|-------|-------------|------------|-------|----------|
| YOLOv8-L | CSPDarknet + C2f + decoupled head | 52.9 | ~8ms | Real-time, general purpose |
| YOLOv9-E | GELAN + PGI | 55.6 | ~12ms | Best YOLO accuracy |
| YOLOv10-X | Dual-label assignment | 54.4 | ~10ms | NMS-free, fastest |
| SSD | Multi-scale feature maps | 25.1 | ~8ms | Legacy, lightweight |
| RetinaNet | Focal loss + FPN | 40.8 | ~40ms | Class imbalance |

### Transformer-Based Detectors

| Model | Architecture | mAP (COCO) | Speed | Best For |
|-------|-------------|------------|-------|----------|
| DETR | Set prediction, no NMS | 42.0 | ~100ms | End-to-end, no post-processing |
| Deformable DETR | Deformable attention | 46.2 | ~50ms | Faster convergence, better small objects |
| RT-DETR | Real-time DETR | 54.8 | ~4ms | Real-time transformer detection |
| Co-DETR | Collaborative DETR | 56.3 | ~30ms | State-of-the-art accuracy |

### Architecture Selection

```mermaid
flowchart TD
    A["What&#39;s your priority?"] --> B{Real-time > 30 FPS?}
    B -->|Yes| C{Edge deployment?}
    C -->|Yes| D[YOLOv8-n/s<br/>optimized for edge]
    C -->|No| E[YOLOv8-m/l<br/>or RT-DETR]
    B -->|No| F{Highest accuracy?}
    F -->|Yes| G{Need segmentation?}
    G -->|Yes| H[Mask R-CNN / Mask2Former]
    G -->|No| I[Co-DETR / Cascade R-CNN]
    F -->|No| J[YOLOv8-m<br/>balanced speed/accuracy]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Real-Time Detection

### Latency Budget Breakdown (33ms for 30 FPS)

| Stage | Budget | Optimization |
|-------|--------|-------------|
| Image preprocessing | 2ms | GPU-accelerated resize, normalize |
| Backbone (feature extraction) | 15ms | TensorRT, FP16, optimized architecture |
| Neck (feature fusion) | 5ms | Efficient FPN design |
| Detection head | 3ms | Anchor-free, decoupled head |
| NMS post-processing | 2ms | Optimized CUDA NMS |
| Tracking | 5ms | Lightweight tracker (ByteTrack) |
| **Total** | **32ms** | |

### Optimization Techniques

| Technique | Speedup | Accuracy Impact |
|-----------|---------|-----------------|
| TensorRT FP16 | 2-3x | Negligible |
| TensorRT INT8 | 4-5x | < 1% mAP drop |
| Model pruning | 2-3x | 1-2% mAP drop |
| Knowledge distillation | 3-5x | 2-3% mAP drop |
| Channel pruning | 2x | < 1% mAP drop |
| Layer fusion | 1.5x | None |

## 3D Object Detection

### Sensor Fusion Approaches

| Approach | Input | Method | Accuracy |
|----------|-------|--------|----------|
| Camera-only | RGB images | Lift-Splat-Shoot, BEVFormer | Moderate, cheap |
| LiDAR-only | Point clouds | PointPillars, CenterPoint | High, expensive |
| Early fusion | Camera + LiDAR | PointPainting, PointAugmenting | High |
| Late fusion | Camera + LiDAR | Separate detections + fusion | Moderate |
| BEV fusion | Camera + LiDAR | BEVFusion, TransFusion | State-of-the-art |

### LiDAR Point Cloud Processing

```text
Raw point cloud (N × 4: x, y, z, intensity)
    ↓
Voxelization (divide space into 3D grid)
    ↓
Voxel Feature Encoding (PointNet per voxel)
    ↓
3D Convolution / Sparse Convolution
    ↓
BEV (Bird's Eye View) projection
    ↓
2D detection head on BEV features
    ↓
3D bounding boxes (x, y, z, w, l, h, yaw)
```

**Interview tip**: 3D detection is the hardest part of autonomous driving perception. Focus on the camera-LiDAR fusion strategy and the BEV (Bird's Eye View) representation — it's the dominant paradigm.

## Small Object Detection

### Why Small Objects Are Hard

| Challenge | Explanation |
|-----------|-------------|
| Limited features | Small objects have few pixels, feature maps lose detail |
| Anchor mismatch | Default anchors don't match small object scales |
| Background clutter | Small objects blend into complex backgrounds |
| Label noise | Hard to annotate small objects consistently |

### Solutions

| Solution | How It Works | Impact |
|----------|-------------|--------|
| Multi-scale FPN | Use high-resolution feature maps | +5-10% mAP on small objects |
| Super-resolution | Upscale image regions before detection | +3-5% mAP, adds latency |
| Tiling | Divide image into overlapping tiles | Handles varying scales, increases computation |
| Attention mechanisms | Focus on relevant regions | +2-5% mAP |
| Higher input resolution | More pixels for small objects | 2-4x computation cost |

## Domain-Specific Applications

### Autonomous Driving

| Requirement | Solution |
|-------------|----------|
| Real-time (30 FPS) | YOLOv8 / RT-DETR with TensorRT |
| 3D detection | BEV fusion (camera + LiDAR) |
| Tracking | ByteTrack / BoT-SORT |
| Long-range detection | High-resolution input, telephoto cameras |
| Weather robustness | Training with augmented weather conditions |
| Safety redundancy | Multiple models, cross-validation |

### Manufacturing Defect Detection

| Requirement | Solution |
|-------------|----------|
| High detection rate (> 99%) | Ensemble models, low confidence threshold |
| Low false positive | Human-in-the-loop for borderline cases |
| Rare defects | Anomaly detection (unsupervised) for novel defects |
| Speed (100+ parts/sec) | Optimized single-stage detector |
| Explainability | GradCAM for defect localization |

### Retail Analytics

| Requirement | Solution |
|-------------|----------|
| Shelf monitoring | Product detection + counting |
| Customer tracking | Person detection + re-identification |
| Out-of-stock detection | Empty shelf detection |
| Planogram compliance | Layout comparison (expected vs actual) |

## Evaluation

### Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| mAP@0.5 | AP at IoU=0.5 | > 0.80 |
| mAP@0.5:0.95 | AP averaged over IoU 0.5-0.95 | > 0.55 |
| mAP (small) | AP for small objects | > 0.35 |
| mAP (medium) | AP for medium objects | > 0.60 |
| mAP (large) | AP for large objects | > 0.75 |
| Inference latency | Time per image/frame | < 33ms (30 FPS) |

### IoU (Intersection over Union)

```text
IoU = Area of Overlap / Area of Union

┌─────────┐
│  Pred    │
│    ┌─────┼─────┐
│    │     │     │
└────┼─────┘     │
     │    Truth  │
     └───────────┘

IoU = overlap / (pred + truth - overlap)
```

| IoU Threshold | Meaning |
|---------------|---------|
| 0.5 | Lenient: partial overlap counts |
| 0.75 | Strict: requires precise localization |
| 0.5:0.95 | COCO standard: averaged over thresholds |

## Edge Deployment

### Deployment Pipeline

```mermaid
flowchart LR
    A[PyTorch Model<br/>training framework] --> B[ONNX Export<br/>standard format]
    B --> C[TensorRT Optimization<br/>layer fusion, precision calibration]
    C --> D[INT8 Calibration<br/>representative dataset]
    D --> E[Engine File<br/>platform-specific]
    E --> F[Embedded Deployment<br/>Jetson Orin / Qualcomm]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Platform Comparison

| Platform | Compute | Power | Use Case |
|----------|---------|-------|----------|
| NVIDIA Orin | 275 TOPS (INT8) | 60W | Autonomous driving |
| NVIDIA Jetson Nano | 472 GFLOPS | 10W | Edge IoT, drones |
| Qualcomm RB5 | 15 TOPS | 10W | Mobile, robotics |
| Apple Neural Engine | 15.8 TOPS | 5W | On-device |
| Google Edge TPU | 4 TOPS | 2W | Tiny edge devices |

## Interview Tips

1. **Clarify the domain first**: Autonomous driving, manufacturing, and retail have completely different constraints (latency, accuracy, safety, cost).

2. **Know the architecture landscape**: Two-stage (accurate, slow) vs one-stage (fast, good enough) vs transformer-based (best of both, but newer). Be ready to justify your choice.

3. **3D detection is a depth topic**: If the interviewer mentions autonomous driving, discuss camera-LiDAR fusion and BEV representation. It shows you understand modern perception stacks.

4. **Edge deployment is a common follow-up**: Discuss TensorRT, quantization, and the accuracy-speed trade-offs of INT8 inference.

5. **Don't ignore tracking**: Object detection in video requires tracking across frames. Mention ByteTrack or similar trackers for multi-object tracking.

6. **Small objects are a classic challenge**: Discuss multi-scale feature pyramids and higher input resolution. It's a common "how would you improve this?" question.

7. **Safety-critical systems need redundancy**: For autonomous driving, discuss multiple models, cross-validation between sensors, and fail-safe mechanisms.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Which object detection architecture family is best suited for real-time inference above 30 FPS on edge devices?", "options": ["Two-stage detectors like Faster R-CNN due to their high accuracy", "Transformer-based detectors like Co-DETR due to their end-to-end design", "One-stage detectors like YOLOv8 due to their single-pass inference and optimized architectures", "Cascade R-CNN due to its multi-stage refinement pipeline"], "correct": 2, "explanation": "One-stage detectors like YOLOv8 perform detection in a single forward pass without a region proposal stage, enabling inference times under 10ms. Two-stage and cascade detectors are more accurate but too slow for real-time edge deployment."}, {"question": "What is the dominant paradigm for 3D object detection in autonomous driving that fuses camera and LiDAR data?", "options": ["Early fusion via PointPainting, which projects camera features onto point clouds", "Late fusion, which runs separate 2D and 3D detectors and merges results", "BEV fusion, which unifies camera and LiDAR features in a shared Bird&#39;s Eye View representation", "Camera-only approaches like BEVFormer that eliminate the need for LiDAR"], "correct": 2, "explanation": "BEV fusion (e.g., BEVFusion, TransFusion) projects both camera and LiDAR features into a common Bird&#39;s Eye View space, enabling effective multi-modal reasoning. This is the state-of-the-art approach for 3D perception in autonomous driving."}, {"question": "Which technique provides the largest improvement for detecting small objects in an image?", "options": ["Model pruning to reduce computation and allow higher input resolution", "Multi-scale Feature Pyramid Networks (FPN) that preserve high-resolution feature maps", "Knowledge distillation from a larger teacher model", "INT8 quantization to speed up inference"], "correct": 1, "explanation": "Small objects lose detail through successive downsampling in the backbone. Multi-scale FPN preserves high-resolution feature maps from earlier layers, providing richer spatial information for small object detection and yielding 5-10% mAP improvement."}, {"question": "Which tracking algorithm improves recall by associating low-confidence detections that other trackers would discard?", "options": ["SORT, which uses only Kalman filter predictions without detection association", "StrongSORT, which adds deep Re-ID features to SORT", "OC-SORT, which handles occlusion through observation-centric correction", "ByteTrack, which performs a second association pass using low-confidence detections"], "correct": 3, "explanation": "ByteTrack&#39;s key innovation is a two-stage association: first match high-confidence detections to tracks, then match remaining low-confidence detections to unmatched tracks. This recovers objects that would otherwise be lost, improving recall significantly."}, {"question": "What is the typical latency budget allocated to the backbone (feature extraction) in a real-time object detection pipeline targeting 30 FPS?", "options": ["2ms, since preprocessing handles most of the work", "5ms, because the neck and head do the heavy lifting", "15ms, as the backbone is the most compute-intensive stage in the pipeline", "33ms, using the entire per-frame budget for maximum accuracy"], "correct": 2, "explanation": "In a 33ms total budget for 30 FPS, the backbone typically consumes about 15ms (roughly half), as feature extraction via deep convolutional or transformer layers is the most compute-intensive stage. The neck, head, NMS, and tracking share the remaining budget."}]'></div>

<div class="flashcard-deck" data-deck-id="object-detection-systems" data-cards='[{"front": "What are the two main families of object detection architectures?", "back": "Two-stage (Faster R-CNN): region proposal then classification. One-stage (YOLO, SSD): direct bounding box and class prediction in a single pass. One-stage is faster; two-stage is more accurate for small objects."}, {"front": "What is the latency requirement for real-time object detection in autonomous driving?", "back": "30+ FPS processing on car hardware with under 33ms per frame. The model must detect every pedestrian, vehicle, and sign in the camera feed in real-time under diverse conditions."}, {"front": "How does the system handle small object detection?", "back": "Feature pyramid networks (FPN) combine multi-scale features from different network stages to detect small objects. Higher resolution input and specialized small-object augmentation also improve detection."}, {"front": "How is object detection deployed on edge devices with limited compute?", "back": "Lightweight architectures (MobileNet-SSD, Tiny YOLO), model quantization (INT8), pruning, and hardware-specific optimizations (TensorRT, CoreML, NNAPI). Edge deployment requires balancing accuracy with compute constraints."}, {"front": "How does the system handle 3D object detection in autonomous driving?", "back": "LiDAR point clouds and camera images are fused. PointPillars, VoxelNet, or BEV (Bird's Eye View) transformers encode 3D data. The model predicts 3D bounding boxes with orientation in real-time."}, {"front": "What evaluation metrics are used for object detection?", "back": "mAP (mean Average Precision) at different IoU thresholds (IoU=0.5, 0.5:0.95), precision-recall curves, FPS for speed, and per-class AP to identify weak categories."}, {"front": "How is object detection monitored for distribution shift?", "back": "Object size distribution, class distribution, scene type distribution, and confidence score distribution are tracked. Sudden shifts (e.g., new geographic region with different road layouts) trigger retraining."}]'></div>
