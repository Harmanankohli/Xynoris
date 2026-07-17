---
title: "Computer Vision"
tags:
  - computer-vision
  - deep-learning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Computer Vision

## TL;DR

Computer vision is the field of teaching machines to interpret visual data: images and video. It spans low-level processing (pixels, filters), mid-level tasks (detection, segmentation), and high-level understanding (3D reconstruction, tracking, retrieval). The field has been transformed by deep learning — CNNs and Vision Transformers now dominate every benchmark, and production systems ship at billions of daily calls.

## Intuition

Think of computer vision as building a reverse visual cortex. The first stages detect edges and textures (like V1 in the brain), mid-stages assemble these into parts and objects (V2-V4), and later stages reason about 3D structure, motion, and semantics (inferotemporal cortex). Deep learning models mirror this hierarchy — but with backpropagation instead of evolution.

!!! tip "Analogy"
    Computer vision architectures are like an assembly line. Raw pixels enter one end. The first station sharpens contrast and normalizes color. Next, simple pattern detectors find edges. Then part detectors combine edges into shapes. Finally, task-specific heads output boxes, masks, keypoints, or labels. Each station specializes further as you move down the line.

## Core Tasks

Computer vision encompasses several canonical problems:

**Image Classification** — Assign a single label to an entire image. The foundation task. CNNs and ViTs classify everything from handwritten digits (MNIST) to 1000 ImageNet categories.

**Object Detection** — Localize and classify multiple objects. Each object gets a bounding box and a class label. This is the workhorse of production vision systems — self-driving, surveillance, manufacturing inspection.

**Semantic Segmentation** — Assign a class label to every pixel. "Stuff" classes (road, sky, building) are predicted densely. Output has the same spatial resolution as the input.

**Instance Segmentation** — Detect and segment each individual object instance. Unlike semantic segmentation, two adjacent cars get different masks. Combines detection and segmentation.

**Keypoint & Pose Estimation** — Predict the spatial locations of predefined keypoints (joints, facial landmarks). Used for AR filters, motion capture, and activity recognition.

**Multi-Object Tracking** — Associate detections across video frames into consistent tracks. Answers "where did object X go?" over time.

**Depth Estimation** — Predict per-pixel distance from the camera. Monocular depth uses a single image; stereo depth uses two or more views. Critical for 3D understanding.

**Image Retrieval** — Search a database for images similar to a query image. Uses learned embeddings and nearest-neighbor search. Powers visual search at scale.

**3D Vision** — Reconstruct 3D scenes from 2D images. NeRF and Gaussian splatting represent scenes as continuous functions or point clouds renderable from novel viewpoints.

## Architecture Evolution

```mermaid
timeline
    title Major CV Paradigm Shifts
    2012 : AlexNet wins ImageNet : Deep CNNs take over
    2014 : R-CNN : Detection goes deep
    2015 : ResNet : 100+ layer networks trainable
    2015 : U-Net & FCN : Dense prediction for segmentation
    2016 : YOLO : Real-time detection
    2017 : Mask R-CNN : Instance segmentation unified
    2020 : NeRF : Neural 3D scene representation
    2020 : Vision Transformer : Attention without convolution
    2023 : Gaussian Splatting : Real-time novel view synthesis
```

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between semantic segmentation and instance segmentation?", "options": ["Semantic segmentation works on video; instance segmentation works on images", "Semantic segmentation assigns a class to every pixel but does not distinguish instances; instance segmentation gives each object its own mask", "Instance segmentation is faster than semantic segmentation", "Semantic segmentation requires bounding boxes; instance segmentation does not"], "correct": 1, "explanation": "Semantic segmentation assigns the same class label to all pixels of a given category — e.g., all &#39;car&#39; pixels are labeled &#39;car&#39;. Instance segmentation additionally distinguishes individual objects: car 1, car 2, and car 3 each get separate masks."}, {"question": "Which task produces both bounding boxes and per-pixel masks?", "options": ["Image classification", "Object detection", "Instance segmentation", "Semantic segmentation"], "correct": 2, "explanation": "Instance segmentation combines object detection (bounding boxes) with semantic segmentation (pixel-level masks) for each individual object instance."}, {"question": "What distinguishes 3D vision from other CV tasks?", "options": ["It operates on 3D models instead of images", "It reconstructs or represents 3D scenes from 2D inputs, enabling novel view synthesis", "It requires depth sensors", "It only works on video"], "correct": 1, "explanation": "3D vision takes 2D images as input and produces 3D representations — neural fields (NeRF), point clouds, or meshes — that can be rendered from any viewpoint."}, {"question": "Which task is the foundation for multi-object tracking?", "options": ["Image classification", "Object detection", "Instance segmentation", "Keypoint estimation"], "correct": 1, "explanation": "Multi-object tracking typically follows a tracking-by-detection paradigm, which requires running an object detector on each frame to produce the detections that are then associated into tracks."}, {"question": "What is the core idea behind image retrieval systems?", "options": ["They classify images into predefined categories", "They learn embedding vectors that capture visual similarity, then search for nearest neighbors", "They detect objects in query images", "They segment the query image before searching"], "correct": 1, "explanation": "Image retrieval systems encode both query images and database images into a shared embedding space where Euclidean or cosine distance reflects visual similarity. Search becomes approximate nearest neighbor retrieval over these embeddings."}]'></div>
