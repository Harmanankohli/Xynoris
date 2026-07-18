---
title: Health and Science — ML System Design
tags:
  - ml-system-design
  - health-science
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Health and Science — ML System Design

> Healthcare and scientific applications represent some of the most impactful — and most challenging — domains for ML system design. The stakes are measured in human lives, the data is messy and regulated, and the bar for trust is extraordinarily high.

---

## Why Healthcare ML Is Different

ML in healthcare and science isn't just "applied ML with medical data." The entire system design changes when:

| Constraint | Standard ML | Healthcare ML |
|-----------|------------|---------------|
| **Data access** | Public datasets, web scraping | HIPAA, IRB approval, data use agreements |
| **Labels** | Crowdsourced, cheap | Expert annotation ($50–$1000 per label) |
| **Error cost** | Lost revenue, bad UX | Patient harm, death, liability |
| **Explainability** | Nice to have | Regulatory and clinical requirement |
| **Fairness** | Business risk | Life-or-death disparity |
| **Deployment** | A/B test, iterate | Prospective clinical validation, FDA clearance |
| **Updates** | Continuous deployment | Locked algorithms, change control plans |

---

## Common Patterns Across Healthcare ML

Despite the diversity of healthcare applications, several patterns recur:

### 1. The Data Scarcity Pattern

```text
Small labeled dataset → Pre-train on unlabeled data → Fine-tune on task
```

Medical data is expensive to label (requires expert clinicians), governed by privacy regulations (HIPAA, GDPR), and siloed across institutions. Nearly every healthcare ML system must address data scarcity through:
- Self-supervised pre-training on unlabeled images/text
- Transfer learning from large general-domain models
- Weak supervision from clinical notes, reports, or noisy labels
- Federated learning across institutions without sharing raw data

### 2. The Human-AI Collaboration Pattern

```text
AI generates predictions → Clinician reviews and decides → Feedback loop
```

Almost no healthcare ML system operates fully autonomously. The system design must account for:
- How predictions are presented to clinicians
- How clinicians can override or provide feedback
- How feedback is used to improve the model
- Alert fatigue and workflow integration

### 3. The Regulatory Compliance Pattern

```text
Intended use definition → Risk classification → Validation → Clearance → Post-market surveillance
```

Any ML system that influences clinical decisions must navigate regulatory frameworks (FDA, CE marking). Key requirements:
- Locked algorithm (no continuous learning without re-submission)
- Prospective clinical validation on diverse populations
- Predetermined change control plan for planned updates
- Post-market performance monitoring

### 4. The Fairness and Bias Pattern

```text
Training data → Demographic analysis → Bias mitigation → Ongoing monitoring
```

Healthcare data reflects historical disparities. Models trained on biased data perpetuate and amplify those disparities. Every healthcare ML system must:
- Evaluate performance across demographic subgroups
- Audit features for proxy discrimination
- Monitor for performance drift per subgroup in production

---

## Case Studies

### [Clinical Prediction Systems](clinical-prediction-systems.md)

**Problem:** Design a patient risk prediction system for a hospital that predicts sepsis, readmission, and clinical deterioration in real time.

**Key concepts:** Temporal modeling of EHR data, handling irregular time series, clinical NLP, SHAP-based explainability for clinicians, FDA CDS exemption, FHIR integration, alert fatigue mitigation.

**Start here if:** You're interested in time-series ML, NLP on clinical text, or real-time inference systems integrated into clinical workflows.

---

### [Drug Discovery with ML](drug-discovery-ml.md)

**Problem:** Design an ML system to accelerate drug discovery — from target identification to lead optimization.

**Key concepts:** Molecular representations (SMILES, graphs, 3D), graph neural networks, molecular generation (VAEs, diffusion), AlphaFold impact, virtual screening pipelines, multi-objective optimization, small dataset challenges.

**Start here if:** You're interested in graph neural networks, generative models for structured data, or Bayesian optimization. Also good if you have a chemistry or biology background.

---

### [Medical Imaging Systems](medical-imaging-systems.md)

**Problem:** Design ML for automated radiology and pathology analysis across multiple imaging modalities.

**Key concepts:** 2D/3D CNNs, vision transformers, self-supervised pre-training, multiple instance learning for gigapixel images, FDA 510(k) pathway, PACS integration, human-AI collaboration models, DICOM standards.

**Start here if:** You're interested in computer vision, transfer learning, or deployment in regulated environments. Medical imaging is the most mature healthcare ML domain with multiple FDA-cleared products.

---

## Unique Challenges Deep Dive

### Regulatory Landscape

```mermaid
graph TD
    A[ML Healthcare Product] --> B{Regulatory Jurisdiction}
    B --> C[US - FDA]
    B --> D[EU - CE/MDR]
    B --> E[Other - NMPA, PMDA]

    C --> C1{Software as Medical Device?}
    C1 -->|Yes| C2[510k / De Novo / PMA]
    C1 -->|No - CDS exempt| C3[21st Century Cures Act<br/>4 criteria]

    C2 --> C4[Clinical validation<br/>Retrospective + Prospective]
    C4 --> C5[Clearance]
    C5 --> C6[Post-market surveillance]

    C3 --> C7[No FDA submission needed<br/>but documentation recommended]

    style C2 fill:#fff9c4
    style C5 fill:#c8e6c9
    style C7 fill:#e3f2fd

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Data Privacy

| Regulation | Scope | Key Requirement | Impact on ML |
|-----------|-------|----------------|-------------|
| HIPAA | US health data | Minimum necessary, de-identification | Can't share raw PHI; need BAAs with vendors |
| GDPR | EU personal data | Right to erasure, consent | Model must support data deletion requests |
| Common Rule | US research | IRB approval, informed consent | Research use of clinical data requires IRB |
| State laws | Varies | California, Texas have additional rules | Check jurisdiction-specific requirements |

### Explainability Requirements

| Stakeholder | What They Need | Method |
|------------|---------------|--------|
| Clinician | "Why did the model flag this patient?" | SHAP values, attention visualization, counterfactuals |
| Regulator | "How does the model make decisions?" | Feature importance, decision pathway documentation |
| Patient | "Why was I flagged as high-risk?" | Plain-language explanation, similar patient examples |
| Quality team | "Is the model biased?" | Demographic subgroup analysis, fairness metrics |

---

## Technology Stack Overview

| Layer | Common Choices | Healthcare-Specific Considerations |
|-------|---------------|-----------------------------------|
| Data storage | FHIR servers, clinical data warehouses | HIPAA-compliant, audit logging |
| Feature engineering | Clinical NLP pipelines, temporal aggregation | Handle missing data, irregular sampling |
| Model training | PyTorch, TensorFlow | Small datasets, class imbalance, multi-task learning |
| Explainability | SHAP, Captum, attention maps | Clinician-facing visualization |
| Serving | Kubernetes, gRPC, REST | Low latency for real-time alerts, on-premise option |
| Integration | FHIR, HL7, DICOM | Standards-compliant clinical system integration |
| Monitoring | Performance dashboards, drift detection | Per-subgroup fairness, alert fatigue tracking |
| Regulatory | Documentation, locked models, change control | FDA submission packages, audit trails |

---

## Interview Preparation Strategy

### For Healthcare ML Interviews

1. **Lead with clinical impact.** Frame every design decision in terms of patient outcomes, not just model metrics. "Reducing sepsis mortality by catching cases 4 hours earlier" is more compelling than "improving AUC by 3 points."

2. **Know the regulatory landscape.** You don't need to be a regulatory expert, but understanding FDA device classification, the CDS exemption, and why continuous learning is hard in regulated environments will set you apart.

3. **Discuss fairness proactively.** Don't wait to be asked. Mention demographic subgroup evaluation, bias auditing, and the real-world consequences of biased models in healthcare.

4. **Human-AI collaboration is the default.** Almost no healthcare ML system is fully autonomous. Design for clinician review, feedback loops, and workflow integration.

5. **Data challenges are the first problem.** Small datasets, expensive labels, privacy regulations, and siloed institutions. Every architecture decision should account for these constraints.

6. **Know your modalities.** For imaging: 2D vs 3D, DICOM standards, PACS integration. For clinical data: EHR structure, FHIR, temporal modeling. For drug discovery: molecular representations, graph neural networks.

### Recommended Order

| Order | Case Study | Why |
|-------|-----------|-----|
| 1st | Medical Imaging | Most mature domain, clearest regulatory pathway, well-studied |
| 2nd | Clinical Prediction | Builds on EHR knowledge, introduces temporal modeling and NLP |
| 3rd | Drug Discovery | Different domain (chemistry), introduces graph neural networks and generative models |

---

## Further Reading

- **FDA guidance:** "Artificial Intelligence/Machine Learning (AI/ML)-Based Software as Medical Device Action Plan"
- **Clinical NLP:** Clinical BERT, Med-PaLM, and clinical note understanding
- **Fairness:** "Dissecting racial bias in an algorithm used to manage the health of populations" (Obermeyer et al., Science 2019)
- **Drug discovery:** "A Deep Learning Approach to Antibiotic Discovery" (Stokes et al., Cell 2020)
- **Medical imaging:** "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning" (Rajpurkar et al., 2017)

---

*These case studies are designed to be studied in any order. Each stands alone, but together they cover the major patterns and challenges of ML in healthcare and science.*

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes healthcare ML system design uniquely challenging compared to consumer applications?", "options": ["Healthcare uses older technology", "Healthcare ML must handle regulatory compliance (HIPAA, FDA), extreme precision requirements where errors have life-or-death consequences, and explainability requirements for clinical adoption", "Healthcare applications are simpler", "Healthcare does not need data"], "correct": 1, "explanation": "Healthcare ML faces unique challenges: (1) regulatory compliance - HIPAA for privacy, FDA approval for medical devices, requiring rigorous validation and documentation, (2) extreme precision requirements where false negatives can be fatal and false positives cause unnecessary procedures, requiring very high sensitivity and specificity, and (3) explainability - clinicians will not adopt black-box models, requiring interpretable features and model transparency. Consumer ML systems rarely face life-or-death stakes or regulatory approval processes."}]'></div>
