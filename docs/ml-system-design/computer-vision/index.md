---
title: Computer Vision Systems
tags:
  - ml-system-design
  - computer-vision
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Computer Vision Systems

Production computer vision goes beyond training a model on a benchmark dataset. These case studies cover the systems that power image classification, object detection, visual search, document processing, and video analysis at scale — where engineering decisions around serving, cost, latency, and reliability matter as much as model choice.

## Common Production Patterns

### The CV Pipeline

```mermaid
flowchart LR
    A[Raw Image/Video] --> B[Preprocessing<br/>resize, normalize, augment]
    B --> C[Model Inference<br/>classification, detection, segmentation]
    C --> D[Post-Processing<br/>NMS, thresholding, tracking]
    D --> E[Serving<br/>API, webhook, database]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Every CV system in production follows this pattern. The design decisions are in each stage:

| Stage | Key Decisions |
|-------|---------------|
| Preprocessing | Image resizing strategy, normalization, inference-time augmentation (TTA) |
| Model Inference | Model architecture, batch size, GPU vs CPU, real-time vs batch, precision (FP32/FP16/INT8) |
| Post-Processing | NMS strategy, confidence thresholding, temporal smoothing (video) |
| Serving | TensorRT/ONNX optimization, dynamic batching, model caching, CDN for assets |

### Model Selection Framework

| Constraint | Recommended Architecture | Example |
|-----------|-------------------------|---------|
| Latency < 10ms | EfficientNet-B0, MobileNet, YOLOv8-nano | Mobile apps, edge devices |
| Latency < 50ms | EfficientNet-B4, YOLOv8-m, ViT-B | Real-time web applications |
| Accuracy first | ViT-L, Swin-L, Co-DETR | Medical imaging, quality control |
| Edge deployment | MobileNet, EfficientNet-lite, YOLOv8-s | IoT, embedded systems |
| Multimodal (text+image) | CLIP, BLIP-2, SigLIP | Visual search, image captioning |

### Build vs Buy vs Foundation Model

| Approach | When to Use | Cost Model | Customization |
|----------|-------------|------------|---------------|
| Custom model | High volume, domain-specific, latency-critical | High upfront, low marginal | Full control |
| Foundation model (DINOv2, CLIP) | Embedding-based tasks, transfer learning | Medium upfront, medium marginal | Fine-tuning |
| Cloud Vision API (GCP, AWS, Azure) | Commodity tasks (OCR, face detection) | Per-request | Limited |
| VLM (GPT-4V, Claude) | Complex understanding, zero-shot | Per-request, expensive | Prompt engineering |

### Production Checklist

Every CV system needs:

- [ ] **Model optimization**: TensorRT, ONNX Runtime, quantization for production latency
- [ ] **Monitoring**: Track prediction distribution, confidence scores, latency, GPU utilization
- [ ] **Drift detection**: Input distribution shift (new types of images), concept drift
- [ ] **Data pipeline**: Efficient data loading (DALI, tf.data), augmentation pipeline
- [ ] **Feedback loop**: Human review, active learning, error analysis
- [ ] **Model versioning**: Rollback capability, A/B testing, shadow deployment
- [ ] **Edge cases**: Handling corrupted images, unusual aspect ratios, extreme lighting

## Which Case Study to Start With

| If You're Interviewing At... | Start With | Why |
|------------------------------|-----------|-----|
| E-commerce / Marketplace | Image Classification | Product categorization, visual quality |
| Autonomous Driving / Robotics | Object Detection | 3D perception, real-time detection |
| Social Media / Consumer App | Image Search | Visual search, content-based retrieval |
| Fintech / Enterprise SaaS | OCR & Document Processing | Receipts, invoices, ID verification |
| Content Platform / Security | Video Analysis | Content moderation, surveillance analytics |

## Case Studies

### [Image Classification at Scale](image-classification-at-scale.md)
Design classification for product categorization or medical imaging. Covers CNNs vs ViTs, transfer learning, data augmentation (AutoAugment, CutMix), multi-label classification, active learning, and domain-specific constraints (FDA compliance).

### [Object Detection Systems](object-detection-systems.md)
Design detection for autonomous driving or manufacturing. Covers YOLO, DETR, Faster R-CNN, real-time detection, 3D object detection (LiDAR + camera fusion), small object detection, edge deployment (TensorRT, ONNX).

### [Image Search and Similarity](image-search-and-similarity.md)
Design visual search (Google Lens, Pinterest). Covers visual embeddings (CLIP, DINOv2), near-duplicate detection, similarity learning (contrastive, triplet loss), ANN indexing (FAISS, ScaNN), and multimodal search.

### [OCR and Document Processing](ocr-and-document-processing.md)
Process receipts, invoices, and forms. Covers OCR pipeline (text detection, recognition), layout analysis, key-value extraction (template vs template-free), table extraction, VLM-based extraction, and ID verification.

### [Video Analysis Pipelines](video-analysis-pipelines.md)
Design video analysis for content moderation or retail analytics. Covers frame sampling strategies, action recognition (TimeSFormer, ViViT), multi-object tracking (MOT), compute optimization (cascaded classifiers, edge processing), and privacy considerations.

## Cross-Cutting Concerns

### Latency vs Accuracy Trade-offs

| System | Latency Requirement | Typical Model | Accuracy Target |
|--------|-------------------|---------------|-----------------|
| Image Classification | < 50ms | EfficientNet-B4 | Top-1 > 0.90 |
| Object Detection | < 33ms (30 FPS) | YOLOv8-L | mAP > 0.55 |
| Visual Search | < 200ms | CLIP + ANN | Recall@10 > 0.90 |
| OCR | < 2s end-to-end | PaddleOCR + NER | Field accuracy > 0.95 |
| Video Analysis | < 1s per event | SlowFast + tracker | Detection rate > 0.95 |

### Cost at Scale (1M images/day)

| System | GPU Cost (cloud) | Optimization Savings | Final Cost |
|--------|-----------------|---------------------|------------|
| Image Classification | ~$500/day | TensorRT INT8: 4x | ~$125/day |
| Object Detection | ~$1,000/day | TensorRT FP16: 2x | ~$500/day |
| Visual Search | ~$300/day (embedding only) | Pre-compute + cache | ~$100/day |
| OCR | ~$800/day | Batch processing | ~$200/day |
| Video Analysis (1K streams) | ~$5,000/day | Adaptive sampling: 5x | ~$1,000/day |

### GPU Optimization Techniques

| Technique | Speedup | Accuracy Impact | Implementation Effort |
|-----------|---------|-----------------|----------------------|
| FP16 inference | 2x | Negligible | Low |
| INT8 quantization | 3-4x | < 1% | Medium |
| TensorRT optimization | 2-3x | Negligible | Medium |
| Knowledge distillation | 3-5x | 1-3% | High |
| Model pruning | 2-3x | 1-2% | High |
| Dynamic batching | 1.5-2x | None | Low |

## Interview Strategy

1. **Clarify the use case first**: Image classification, detection, search, OCR, and video analysis have completely different architectures. Ask what the system needs to do.
2. **Start with data**: Where do images come from? How are they labeled? What's the data volume? Data availability drives model choice.
3. **Design the serving pipeline, not just the model**: Preprocessing, post-processing, optimization (TensorRT), monitoring, and retraining are where production complexity lives.
4. **Quantify trade-offs**: Latency vs accuracy, cost vs quality, edge vs cloud, real-time vs batch. Show you can reason about numbers.
5. **Mention foundation models pragmatically**: CLIP, DINOv2, and VLMs are powerful but have trade-offs (cost, latency, control). Show you know when to use them and when not to.
6. **Don't forget monitoring and retraining**: Models degrade over time (distribution shift, new data patterns). Design the feedback loop and retraining pipeline.
7. **Privacy and safety matter**: Face blurring, GDPR compliance, bias auditing, FDA validation — these are not afterthoughts. Mention them proactively.

## Common Follow-Up Questions

| Question | What Interviewers Are Testing | Strong Answer |
|----------|-------------------------------|---------------|
| "What if the model is wrong?" | Error handling, fallback strategies | Confidence thresholds, human review, ensemble disagreement |
| "How do you handle edge cases?" | Robustness, defensive design | Input validation, graceful degradation, fallback models |
| "What about adversarial attacks?" | Security awareness | Adversarial training, input sanitization, anomaly detection |
| "How do you monitor in production?" | Observability, drift detection | Prediction distribution, confidence histograms, latency tracking |
| "What's the retraining cadence?" | MLOps maturity | Weekly active learning, triggered retraining on drift |
| "How do you handle class imbalance?" | Training expertise | Focal loss, oversampling, class weights, data augmentation |
| "What's the cost per inference?" | Business awareness | TensorRT INT8 ~$0.0001, VLM ~$0.01, hybrid for optimization |

## Model Selection Decision Tree

```mermaid
flowchart TD
    A[CV Task] --> B{What type of output?}
    B -->|Single label per image| C[Classification]
    B -->|Objects with locations| D[Detection]
    B -->|Find similar images| E[Retrieval / Search]
    B -->|Extract text| F[OCR / Document AI]
    B -->|Analyze video| G[Video Understanding]
    
    C --> H{Latency constraint?}
    H -->|< 10ms| I[MobileNet / EfficientNet-B0]
    H -->|< 50ms| J[EfficientNet-B4 / ViT-B]
    H -->|< 500ms| K[ViT-L / Swin-L]
    
    D --> L{Real-time needed?}
    L -->|Yes, 30 FPS| M[YOLOv8 / RT-DETR]
    L -->|No| N[Co-DETR / Cascade R-CNN]
    
    E --> O{Text-to-image needed?}
    O -->|Yes| P[CLIP / SigLIP]
    O -->|No, visual only| Q[DINOv2 + fine-tune]
    
    F --> R{Known layouts?}
    R -->|Yes| S[Template matching + OCR]
    R -->|No, varied| T[LayoutLMv3 / VLM]
    
    G --> U{Real-time stream?}
    U -->|Yes| V["Cascaded: detect → track → classify"]
    U -->|No, batch| W[Full analysis pipeline]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## CV Evaluation Cheat Sheet

| Task | Primary Metric | Secondary Metrics | Human Evaluation |
|------|---------------|-------------------|-----------------|
| Image Classification | Top-1 Accuracy | Top-5, mAP (multi-label), per-class F1 | Confusion matrix review |
| Object Detection | mAP@0.5:0.95 | mAP@0.5, per-class AP, small/medium/large AP | Visual inspection of missed detections |
| Visual Search | Recall@10 | MRR, nDCG@10, Recall@100 | Relevance judgment by humans |
| OCR | Field-level Accuracy | CER, WER, document-level accuracy | Side-by-side comparison |
| Video Analysis | Detection Rate | False positive rate, MOTA, tracking accuracy | Event review by analysts |

## Glossary

| Term | Definition |
|------|-----------|
| **mAP** | Mean Average Precision — detection metric averaged over IoU thresholds |
| **IoU** | Intersection over Union — overlap between predicted and ground truth boxes |
| **NMS** | Non-Maximum Suppression — removing duplicate detections |
| **FPN** | Feature Pyramid Network — multi-scale feature fusion for detection |
| **BEV** | Bird's Eye View — top-down representation for 3D perception |
| **ANN** | Approximate Nearest Neighbor — fast similarity search in high dimensions |
| **TTA** | Test-Time Augmentation — running inference on augmented versions of input |
| **TensorRT** | NVIDIA's inference optimization toolkit (layer fusion, quantization) |
| **ONNX** | Open Neural Network Exchange — portable model format |
| **GradCAM** | Gradient-weighted Class Activation Mapping — visual explanation technique |
| **Re-ID** | Re-Identification — matching the same entity across camera views |
| **MOT** | Multi-Object Tracking — tracking multiple entities across video frames |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the primary challenges unique to computer vision system design?", "options": ["CV uses different databases", "CV systems must handle large data volumes (images/video), require specialized hardware (GPUs/TPUs), deal with real-time processing constraints, and address lighting/occlusion/viewpoint variations", "CV is easier than NLP", "CV does not need feature engineering"], "correct": 1, "explanation": "Computer vision systems face unique challenges: (1) large data volumes - images/video are orders of magnitude larger than text, impacting storage and bandwidth, (2) specialized hardware requirements (GPUs/TPUs) for convolution operations, (3) real-time processing constraints for applications like autonomous driving or AR, and (4) robustness to lighting changes, occlusions, viewpoint variations, and adversarial perturbations. These visual-specific concerns differentiate CV system design."}]'></div>
