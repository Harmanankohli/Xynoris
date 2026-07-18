---
title: Medical Imaging Systems
tags:
  - ml-system-design
  - health-science
  - medical-imaging
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Medical Imaging Systems

> **Problem:** Design an ML system for automated radiology and pathology analysis that detects, classifies, and localizes findings across multiple imaging modalities.

???+ eli5 "🧸 Explain Like I'm 5"
    Medical imaging ML helps a radiologist by looking at an X-ray or MRI and circling anything suspicious — a tumor, a fracture, a hemorrhage — so the doctor knows where to look first. It doesn't replace the radiologist; it acts as a second pair of eyes that never gets tired and can flag critical findings immediately so urgent cases don't wait hours in a queue. The engineering challenges are FDA regulatory approval, integrating with hospital imaging systems, and making the model explain why it flagged something.

---

## Problem Framing

Medical imaging is one of the most mature applications of ML in healthcare, with multiple FDA-cleared products in clinical use. But deployment at scale introduces challenges beyond model accuracy — regulatory compliance, PACS integration, radiologist workflow, and the fundamental question of whether AI replaces, assists, or triages.

### Imaging Modalities

| Modality | Format | Resolution | Typical Use Cases | ML Challenge |
|----------|--------|-----------|-------------------|-------------|
| Chest X-ray | 2D, grayscale | 2048×2048 px | Pneumonia, nodules, cardiomegaly | High volume, multi-label classification |
| CT scan | 3D volumetric | 512×512×N slices | Lung nodules, stroke, trauma | 3D context, large data per scan |
| MRI | 3D, multi-sequence | Variable | Brain tumors, MS lesions, cardiac | Multiple sequences, registration |
| Mammography | 2D or tomosynthesis | 3328×4096 px | Breast cancer screening | Subtle findings, high stakes |
| Histopathology | 2D, gigapixel | 100K×100K px | Cancer grading, biomarker quantification | Extreme resolution, tissue heterogeneity |
| Ultrasound | 2D or 3D, real-time | 512×512 px | Fetal imaging, cardiac, abdominal | Operator-dependent, noisy |

### Market Landscape

```mermaid
graph TD
    A[Medical Imaging AI] --> B[Screening / Triage]
    A --> C[Detection / Diagnosis]
    A --> D[Quantification]
    A --> E[Workflow Optimization]

    B --> B1[Lung cancer screening]
    B --> B2[Diabetic retinopathy]
    B --> B3[Stroke triage - prioritize reads]

    C --> C1[Pulmonary embolism detection]
    C --> C2[Brain hemorrhage detection]
    C --> C3[Fracture detection]

    D --> D1[Tumor volumetrics]
    D --> D2[Liver fat quantification]
    D --> D3[Cardiac ejection fraction]

    E --> E1[Auto-reporting draft]
    E --> E2[Worklist prioritization]
    E --> E3[Quality control]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Model Architectures

### From CNNs to Vision Transformers

```mermaid
graph LR
    A[Input Image] --> B{Architecture}

    B --> C[2D CNN<br/>ResNet, EfficientNet]
    B --> D[Vision Transformer<br/>ViT, Swin]
    B --> E[3D CNN<br/>3D ResNet, nnU-Net]
    B --> F[Hybrid<br/>CNN backbone + Transformer]

    C --> G[2D modalities<br/>X-ray, histopathology]
    D --> G
    E --> H[3D modalities<br/>CT, MRI]
    F --> I[All modalities]

    style B fill:#e8eaf6

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Architecture Selection Guide

| Modality | Recommended Architecture | Why |
|----------|-------------------------|-----|
| Chest X-ray | EfficientNet-B4 or ViT-B/16 | 2D, single image, well-suited to transfer learning |
| CT volumetric | 3D ResNet or nnU-Net | 3D spatial context critical for slice-level understanding |
| MRI multi-sequence | Multi-input U-Net | Different sequences as input channels, spatial alignment needed |
| Mammography | Dual-view CNN with attention | Multiple views per breast, need to correlate findings |
| Histopathology | Multiple Instance Learning (MIL) with CLIP | Gigapixel images → patch-level features → slide-level prediction |
| Real-time ultrasound | Lightweight MobileNet | Latency constraint for real-time guidance |

### Vision Transformers for Medical Imaging

```python
# ViT adapted for medical imaging

class MedicalViT(nn.Module):
    def __init__(self, img_size=512, patch_size=16, n_classes=14):
        super().__init__()
        self.patch_embed = nn.Conv2d(
            1, 768, kernel_size=patch_size, stride=patch_size  # grayscale medical images
        )
        n_patches = (img_size // patch_size) ** 2

        # Learnable [CLS] token + positional embeddings
        self.cls_token = nn.Parameter(torch.randn(1, 1, 768))
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, 768))

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=768, nhead=12, dim_feedforward=3072, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=12)

        # Classification head (multi-label for chest X-ray findings)
        self.head = nn.Linear(768, n_classes)

    def forward(self, x):
        # Patch embedding: (B, 1, 512, 512) → (B, 1024, 768)
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)

        # Prepend CLS token
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, patches], dim=1)
        tokens = tokens + self.pos_embed

        # Transformer encoding
        encoded = self.transformer(tokens)

        # CLS token output → classification
        cls_output = encoded[:, 0]
        return self.head(cls_output)
```

### 3D Convolutions for Volumetric Data

```python
# 3D U-Net for volumetric segmentation (e.g., brain tumor)

class UNet3D(nn.Module):
    def __init__(self, in_channels=4, out_channels=3):
        """
        in_channels=4: T1, T1ce, T2, FLAIR MRI sequences
        out_channels=3: background, tumor core, enhancing tumor
        """
        super().__init__()
        self.encoder = nn.ModuleList([
            self._conv_block(in_channels, 64),
            self._conv_block(64, 128),
            self._conv_block(128, 256),
            self._conv_block(256, 512),
        ])
        self.pool = nn.MaxPool3d(2)

        self.bottleneck = self._conv_block(512, 1024)

        self.decoder = nn.ModuleList([
            self._upconv_block(1024, 512),
            self._upconv_block(512, 256),
            self._upconv_block(256, 128),
            self._upconv_block(128, 64),
        ])

        self.output = nn.Conv3d(64, out_channels, kernel_size=1)

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def _upconv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
```

---

## Data Challenges

### Small Labeled Datasets

Medical imaging datasets are orders of magnitude smaller than natural image datasets:

| Dataset | Size | Labels | Cost per Label |
|---------|------|--------|---------------|
| ImageNet | 14M images | 1000 classes | ~$0.01 (crowdsource) |
| CheXpert | 224K images | 14 findings | ~$5 (automated NLP from reports) |
| RSNA Intracranial | 25K studies | 3 classes | ~$50 (radiologist annotation) |
| CAMELYON16 | 400 WSIs | Metastasis | ~$500 (expert pathologist) |
| BraTS | 2000 MRI volumes | 3 tumor subregions | ~$1000 (expert segmentation) |

### Strategies for Limited Labels

```mermaid
graph TD
    A[Limited Labeled Data] --> B{Strategy}

    B --> C[Transfer Learning]
    B --> D[Self-Supervised Pre-training]
    B --> E[Weak Supervision]
    B --> F[Active Learning]
    B --> G[Synthetic Data]

    C --> C1[ImageNet → medical<br/>CheXpert → specific task]
    D --> D1[Contrastive learning<br/>on unlabeled scans]
    E --> E1[Labels from reports<br/>Noisy but scalable]
    F --> F1[Select most uncertain<br/>samples for annotation]
    G --> G1[GANs, diffusion<br/>for augmentation]

    style A fill:#ffcdd2
    style C1 fill:#c8e6c9
    style D1 fill:#c8e6c9
    style E1 fill:#c8e6c9

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Self-Supervised Pre-training for Medical Imaging

```python
# Contrastive pre-training on unlabeled medical images

class MedicalContrastiveLearning(nn.Module):
    def __init__(self, backbone, projection_dim=128):
        super().__init__()
        self.backbone = backbone  # e.g., ResNet-50
        self.projector = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Linear(512, projection_dim)
        )

    def contrastive_loss(self, z_i, z_j, temperature=0.07):
        """NT-Xent loss: pull augmented views together, push others apart."""
        batch_size = z_i.shape[0]
        z = torch.cat([z_i, z_j], dim=0)
        z = F.normalize(z, dim=1)

        sim_matrix = z @ z.T / temperature
        # Mask out self-similarities
        mask = ~torch.eye(2 * batch_size, dtype=bool)
        # Positive pairs: (i, i+batch_size) and (i+batch_size, i)
        positives = torch.cat([
            sim_matrix.diag(batch_size),
            sim_matrix.diag(-batch_size)
        ])
        # InfoNCE loss
        logits = sim_matrix[mask].view(2 * batch_size, -1)
        labels = torch.arange(batch_size).repeat(2).to(z.device)
        return F.cross_entropy(
            torch.cat([positives.unsqueeze(1), logits], dim=1),
            labels
        )

    def forward(self, x):
        # Medical-specific augmentations
        x_i = medical_augment(x)  # rotation, intensity shift, crop
        x_j = medical_augment(x)  # different augmentation

        h_i = self.backbone(x_i).flatten(1)
        h_j = self.backbone(x_j).flatten(1)

        z_i = self.projector(h_i)
        z_j = self.projector(h_j)

        return self.contrastive_loss(z_i, z_j)
```

### Class Imbalance

Medical findings are rare by definition — most screening images are normal:

| Finding | Prevalence in Screening | Imbalance Ratio |
|---------|------------------------|-----------------|
| Lung nodule (chest CT) | ~1% | 1:99 |
| Breast cancer (mammography) | ~0.5% | 1:199 |
| Diabetic retinopathy | ~10% | 1:9 |
| Intracranial hemorrhage (head CT) | ~5% | 1:19 |

**Mitigation approaches:**
- Focal loss: down-weight easy negatives
- Class-balanced sampling
- Two-stage: detect candidate regions, then classify
- Cost-sensitive learning: false negatives much more costly than false positives

---

## Regulatory Pathway

### FDA Clearance for Medical Imaging AI

```mermaid
graph TD
    A[ML Model Developed] --> B{Risk Classification}
    B -->|Low risk - triage only| C["510(k) - Class II"]
    B -->|Medium risk - diagnostic aid| D["510(k) or De Novo"]
    B -->|High risk - autonomous| E[PMA - Class III]

    C --> F[Predicate device comparison]
    D --> G[Novel regulatory pathway]
    E --> H[Clinical trial required]

    F --> I[Clinical Validation<br/>Retrospective + Prospective]
    G --> I
    H --> I

    I --> J[FDA Review]
    J --> K[Clearance / Approval]
    K --> L[Post-Market Surveillance]

    style C fill:#c8e6c9
    style E fill:#ffcdd2
    style L fill:#e3f2fd

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Clinical Validation Requirements

| Phase | Purpose | Data Requirements | Typical Duration |
|-------|---------|-------------------|-----------------|
| Retrospective validation | Prove model works on historical data | Diverse, multi-site test set | 3–6 months |
| Prospective validation | Prove model works in real clinical setting | Live clinical deployment | 6–12 months |
| Clinical trial (if PMA) | Prove clinical benefit over standard of care | Randomized controlled trial | 1–3 years |
| Post-market surveillance | Monitor real-world performance | Ongoing production data | Continuous |

### Key Regulatory Considerations

| Consideration | Impact |
|--------------|--------|
| Intended use statement | Defines scope of clearance; narrower is easier to clear |
| Predicate device | For 510(k), must show substantial equivalence to a cleared device |
| Locked algorithm | FDA expects a fixed model; continuous learning requires new submissions |
| Bias documentation | FDA increasingly requiring demographic subgroup analysis |
| Software as Medical Device (SaMD) | Framework for AI/ML-based software that is itself the medical device |
| Predetermined change control plan | New FDA guidance allows planned model updates with pre-approval |

---

## Human-AI Collaboration

### Collaboration Models

```mermaid
graph TD
    A[AI System] --> B{Collaboration Mode}

    B --> C[Autonomous<br/>AI reads alone]
    B --> D[AI-Assisted<br/>AI highlights, human decides]
    B --> E[Second Reader<br/>AI reviews after human]
    B --> F[Triage<br/>AI prioritizes worklist]

    C --> C1[Only for low-risk,<br/>high-volume screening<br/>e.g., diabetic retinopathy]
    D --> D1[Most common model<br/>Human in the loop]
    E --> E2[Catches human misses<br/>Quality assurance]
    F --> F3["Stroke: urgent cases first<br/>Reduces time-to-treatment"]

    style C fill:#ffcdd2
    style D fill:#c8e6c9
    style E fill:#e3f2fd
    style F fill:#fff3e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

### AI-Assisted Reading Workflow

```text
┌─────────────────────────────────────────────────────────────────┐
│  RADIOLOGY AI ASSIST — Chest CT                                 │
│                                                                  │
│  Patient: John Doe | Study: Chest CT w/ contrast                │
│  AI Analysis: COMPLETE (2.3s)                                   │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ FINDINGS:                                                │    │
│  │ ⚠ Pulmonary nodule, RUL (6mm) — confidence: 0.92        │    │
││   Recommendation: Follow-up CT in 6 months (Lung-RADS 3)  │    │
│  │                                                          │    │
│  │ ✓ No pulmonary embolism detected (confidence: 0.98)      │    │
│  │ ✓ No pleural effusion (confidence: 0.95)                 │    │
│  │ ? Mild mediastinal lymphadenopathy — confidence: 0.71    │    │
│  │   Recommendation: Clinical correlation suggested         │    │
│  └─────────────────────────────────────────────────────────┘    │
│                                                                  │
│  Radiologist Actions:                                            │
│  [Agree]  [Modify]  [Dismiss]  [Add Finding]                    │
└─────────────────────────────────────────────────────────────────┘
```

### Measuring Human-AI Performance

| Scenario | Sensitivity | Specificity | Read Time |
|----------|------------|------------|-----------|
| Radiologist alone | 0.85 | 0.92 | 4.2 min |
| AI alone | 0.88 | 0.89 | N/A |
| Radiologist + AI (assisted) | 0.91 | 0.93 | 3.8 min |
| AI triage → Radiologist | 0.89 | 0.91 | 3.1 min |

**Key insight:** AI assistance typically improves sensitivity while maintaining or improving specificity, and can reduce read time by prioritizing attention.

---

## Performance Metrics

### Standard Metrics

| Metric | Definition | Clinical Relevance |
|--------|-----------|-------------------|
| Sensitivity (Recall) | TP / (TP + FN) | Miss rate — how many diseased patients are missed |
| Specificity | TN / (TN + FP) | False alarm rate — unnecessary follow-ups |
| PPV (Precision) | TP / (TP + FP) | Of positive predictions, how many are correct |
| AUC-ROC | Area under ROC curve | Overall discrimination ability |
| AUC-PR | Area under precision-recall curve | Better for imbalanced datasets |
| Cohen's Kappa | Agreement beyond chance | AI vs radiologist agreement |

### Threshold Selection in Clinical Context

```python
# Threshold selection must account for clinical cost asymmetry

def optimal_threshold(y_true, y_pred_proba, fn_cost=10, fp_cost=1):
    """
    In cancer screening: missing a cancer (FN) is 10x worse
    than a false alarm (FP) that leads to follow-up imaging.
    """
    thresholds = np.linspace(0, 1, 1000)
    best_threshold = 0
    min_cost = float('inf')

    for t in thresholds:
        y_pred = (y_pred_proba >= t).astype(int)
        fn = ((y_true == 1) & (y_pred == 0)).sum()
        fp = ((y_true == 0) & (y_pred == 1)).sum()
        cost = fn * fn_cost + fp * fp_cost
        if cost < min_cost:
            min_cost = cost
            best_threshold = t

    return best_threshold
```

### Comparison to Expert Performance

| Task | AI AUC | Expert AUC | Non-expert AUC | Notes |
|------|--------|-----------|---------------|-------|
| Diabetic retinopathy | 0.99 | 0.96 | 0.91 | AI exceeds average expert |
| Chest X-ray pneumonia | 0.90 | 0.88 | 0.82 | AI competitive with experts |
| Mammography cancer | 0.89 | 0.87 | 0.80 | AI reduces false positives |
| Brain tumor segmentation | Dice 0.91 | Dice 0.88 | Dice 0.78 | AI more consistent |
| Skin lesion melanoma | 0.96 | 0.93 | 0.87 | AI competitive, higher throughput |

---

## Deployment Architecture

### PACS Integration

```mermaid
graph TB
    subgraph Hospital Radiology
        MOD[Imaging Modalities<br/>CT, MRI, X-ray] --> PACS[PACS Server<br/>Picture Archiving and Communication]
        PACS --> WORKLIST[Radiologist Worklist]
        PACS --> AI[AI Inference Engine]
        AI --> PACS
        AI --> WORKLIST
    end

    subgraph AI Pipeline
        AI --> PRE[Preprocessing<br/>Normalization, resizing]
        PRE --> MODEL[Model Inference<br/>GPU cluster]
        MODEL --> POST[Post-processing<br/>NMS, thresholding]
        POST --> RESULTS[Structured Results<br/>DICOM SR / FHIR]
        RESULTS --> PACS
    end

    subgraph Monitoring
        MODEL --> PERF[Performance Monitor<br/>Drift detection]
        PERF --> ALERT[Alert on degradation]
        RESULTS --> AUDIT[Audit Log<br/>Every prediction logged]
    end

    style PACS fill:#e3f2fd
    style MODEL fill:#f3e5f5
    style RESULTS fill:#e8f5e8

linkStyle default stroke:#888,stroke-width:1.5px;
```

### On-Premise vs Cloud

| Factor | On-Premise | Cloud | Hybrid |
|--------|-----------|-------|--------|
| Data privacy | Full control, HIPAA-compliant | BAA required, data leaves hospital | PHI stays on-prem, model updates via cloud |
| Latency | <1s (local GPU) | 2–5s (network round-trip) | 1–2s |
| Cost | High upfront (GPU servers) | Pay-per-inference | Moderate |
| Scalability | Fixed capacity | Elastic | Elastic for non-urgent |
| Updates | Manual deployment | Automatic | Scheduled on-prem updates |
| Regulatory | Easier to validate | Harder to document | Most complex |

### DICOM and HL7 Integration

| Standard | Purpose | ML System Touchpoint |
|----------|---------|---------------------|
| DICOM | Image storage and transmission | Input: receive images; Output: store results |
| DICOM SR (Structured Report) | Standardized result format | ML findings encoded as DICOM SR |
| HL7 FHIR | Clinical data exchange | Patient context, encounter info |
| IHE XDS-I | Cross-enterprise image sharing | Multi-site deployment |
| DICOMweb | RESTful DICOM access | Modern API for image retrieval |

---

## Histopathology: The Gigapixel Challenge

### Multiple Instance Learning (MIL)

Whole-slide images are 100K×100K pixels — too large for direct processing.

```mermaid
graph TD
    A[Whole Slide Image<br/>100K × 100K pixels] --> B[Patch Extraction<br/>256 × 256 patches<br/>~100K patches per slide]
    B --> C[Feature Extraction<br/>Pre-trained CNN per patch]
    C --> D[Patch Features<br/>100K × 2048]
    D --> E[Attention-based MIL<br/>Learn which patches matter]
    E --> F[Slide-level Prediction<br/>Cancer grade, biomarker status]

    E --> G[Attention Map<br/>Which regions drive prediction]

    style A fill:#ffcdd2
    style D fill:#fff9c4
    style F fill:#c8e6c9
    style G fill:#e3f2fd

linkStyle default stroke:#888,stroke-width:1.5px;
```

```python
# Attention-based MIL for histopathology

class AttentionMIL(nn.Module):
    def __init__(self, feature_dim=2048, hidden_dim=256, n_classes=2):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        self.classifier = nn.Linear(feature_dim, n_classes)

    def forward(self, patches_features):
        """
        patches_features: (n_patches, feature_dim)
        Returns: slide-level prediction + attention weights
        """
        # Compute attention weights
        attn_scores = self.attention(patches_features)  # (n_patches, 1)
        attn_weights = F.softmax(attn_scores, dim=0)

        # Weighted aggregation
        slide_embedding = (attn_weights * patches_features).sum(dim=0)

        # Classification
        prediction = self.classifier(slide_embedding)

        return prediction, attn_weights
```

---

## Interview Tips

1. **Know the modality trade-offs.** 2D (X-ray) vs 3D (CT/MRI) fundamentally changes architecture choices. Be ready to discuss 3D convolutions, memory constraints, and slice-level vs volume-level predictions.

2. **Discuss the regulatory pathway clearly.** FDA 510(k) vs De Novo vs PMA is a common question. Know that most imaging AI products are cleared as Class II via 510(k) with a predicate device.

3. **Human-AI collaboration > pure automation.** Frame your design around how AI assists radiologists, not replaces them. The "second reader" and "triage" models are the most defensible approaches.

4. **Address the gigapixel problem for histopathology.** Explain multiple instance learning (MIL) — you can't feed a 100K×100K image into a CNN. Patch extraction → feature extraction → attention-based aggregation is the standard approach.

5. **Class imbalance is the norm.** In screening, <1% of images are positive. Discuss focal loss, two-stage detection, and cost-sensitive thresholds. Know that threshold selection should account for clinical cost asymmetry (missing cancer >> false alarm).

6. **Deployment is not just an API.** PACS integration, DICOM standards, on-premise vs cloud trade-offs, and latency requirements for real-time triage (stroke) are all valid design considerations.

7. **Self-supervised learning matters.** With expensive expert labels, pre-training on unlabeled data (contrastive learning, masked image modeling) is essential. Know SimCLR / MoCo adaptations for medical imaging.

8. **Multi-site validation is critical.** A model trained on one hospital's data often fails at another due to different scanners, protocols, and patient populations. Discuss domain adaptation and federated learning.

---

## System Design Summary

| Component | Technology | Key Consideration |
|-----------|-----------|-------------------|
| Image ingestion | DICOM, PACS integration | Standard-compliant, real-time for triage |
| Preprocessing | Normalization, registration, augmentation | Handle scanner variability |
| Architecture | ViT / 3D ResNet / MIL depending on modality | Match architecture to data format |
| Training | Transfer learning + self-supervised pre-training | Limited labeled data |
| Post-processing | NMS, CRF, thresholding | Clinically meaningful outputs |
| Output format | DICOM SR, FHIR | Interoperability with clinical systems |
| Human-AI interface | Worklist integration, overlay visualization | Fit into radiologist workflow |
| Regulatory | FDA 510(k) / De Novo, locked algorithm | Document intended use, validate prospectively |
| Monitoring | Drift detection, performance dashboards | Per-site, per-demographic tracking |

---

*Back to: [Health and Science Index](index.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is Multiple Instance Learning (MIL) used for histopathology?", "options": ["Histopathology images are too small for standard CNNs", "Whole-slide images are 100K×100K pixels — too large for direct processing, so patches are extracted and aggregated with attention", "MIL is faster than standard classification", "Histopathology doesn&#39;t require spatial information"], "correct": 1, "explanation": "Whole-slide images are gigapixel — too large for direct processing. MIL extracts 256×256 patches (~100K per slide), computes features per patch with a CNN, then uses attention-based aggregation to produce slide-level predictions while learning which patches matter."}, {"question": "What FDA pathway do most medical imaging AI products use for clearance?", "options": ["PMA (Class III) requiring clinical trials", "510(k) (Class II) with a predicate device showing substantial equivalence", "De Novo for completely novel devices", "No FDA clearance is needed for imaging AI"], "correct": 1, "explanation": "Most imaging AI products are cleared as Class II via 510(k) by showing substantial equivalence to an existing cleared predicate device. This is faster than PMA (which requires clinical trials) but still requires retrospective and prospective clinical validation."}, {"question": "Why does threshold selection in medical imaging need to account for cost asymmetry?", "options": ["All thresholds produce the same results", "Missing a cancer (false negative) is far more costly than a false alarm (false positive) that leads to follow-up imaging", "Thresholds don&#39;t affect clinical outcomes", "Higher thresholds always produce better results"], "correct": 1, "explanation": "In cancer screening, missing cancer (FN) is approximately 10x worse than a false alarm (FP). The optimal threshold minimizes expected cost: FN_cost × false_negatives + FP_cost × false_positives. This typically means setting lower thresholds to increase sensitivity."}, {"question": "What self-supervised learning approach is used to pre-train medical imaging models with limited labels?", "options": ["Supervised pre-training on ImageNet only", "Contrastive learning (e.g., SimCLR/MoCo adapted for medical images) using augmented views of unlabeled scans", "Generative adversarial networks for synthetic label generation", "Random initialization with no pre-training"], "correct": 1, "explanation": "Contrastive pre-training learns representations by pulling augmented views of the same image together and pushing different images apart (NT-Xent loss). This leverages large pools of unlabeled medical images, reducing dependence on expensive expert annotations."}, {"question": "What is the key insight about human-AI collaboration in radiology?", "options": ["AI always outperforms human radiologists", "AI assistance typically improves sensitivity while maintaining or improving specificity, and can reduce read time", "Radiologists should be completely replaced by AI", "AI only helps with simple cases, not complex ones"], "correct": 1, "explanation": "Studies show radiologist + AI (assisted) achieves sensitivity 0.91 and specificity 0.93, outperforming both radiologist alone (0.85/0.92) and AI alone (0.88/0.89). AI assistance reduces read time by prioritizing attention to likely findings."}]'></div>

<div class="flashcard-deck" data-deck-id="medical-imaging-systems" data-cards='[{"front": "What is the core challenge in medical imaging ML?", "back": "Design systems that detect anomalies (tumors, fractures, lesions) in X-rays, CT scans, MRIs, and pathology slides. The system must achieve radiologist-level accuracy with minimal false negatives."}, {"front": "How does the multi-stage pipeline work for medical image analysis?", "back": "Tier 1: Image preprocessing (normalization, registration). Tier 2: Segmentation (identify organs, regions of interest via U-Net). Tier 3: Classification (benign vs. malignant). Tier 4: Radiologist review of flagged cases."}, {"front": "What is the challenge of limited labeled medical imaging data?", "back": "Expert annotations are expensive and time-consuming. Techniques include transfer learning (pretrain on ImageNet or chest X-ray corpora), self-supervised learning, and active learning to prioritize uncertain cases for labeling."}, {"front": "How does the system handle domain shift between hospitals?", "back": "Different scanners, protocols, and patient populations cause domain shift. Domain adaptation techniques (adversarial alignment, normalization) and site-specific fine-tuning improve cross-hospital generalization."}, {"front": "What is the regulatory pathway for medical imaging AI?", "back": "FDA clearance (510(k) or De Novo) requires clinical validation studies showing safety and effectiveness. The system must be interpretable (heat maps showing where the model is looking) and auditable."}, {"front": "How are medical imaging models evaluated?", "back": "Sensitivity and specificity at clinical operating points, AUC-ROC, AUC-PR, inter-reader agreement (model vs. radiologist consensus), and reader studies (do radiologists perform better with AI assistance?)."}, {"front": "What deployment considerations apply to medical imaging AI?", "back": "HIPAA compliance, on-premise or private cloud deployment (patient data cannot leave the hospital), integration with PACS (Picture Archiving and Communication System), real-time inference (under 30 seconds per study), and human-in-the-loop for critical decisions."}]'></div>
