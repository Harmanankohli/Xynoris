---
title: Privacy and Compliance
tags:
  - ml-system-design
  - infrastructure
  - privacy
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Privacy and Compliance

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [ML Platform Design](ml-platform-design.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Privacy and compliance for ML means following the rules about what user data you can collect, how long you can keep it, and what you must do when a user asks to be forgotten. The tricky part for ML is that once user data is baked into model weights during training, you can't easily "delete" just their contribution — the model has to potentially be retrained. These aren't optional engineering concerns: GDPR violations can cost 4% of global revenue.

## GDPR for ML

The General Data Protection Regulation (GDPR) has specific implications for ML systems that go beyond traditional data privacy.

### Right to Deletion / Model Unlearning

Users can request deletion of their personal data. For ML, this raises a hard question: does the model "remember" the user's data?

| Approach | Description | Feasibility |
|----------|-------------|-------------|
| **Retrain without data** | Remove user data, retrain model | Expensive but correct |
| **Machine unlearning** | Algorithmically remove influence | Research-stage, limited |
| **Federated unlearning** | Remove from federated model | Emerging |
| **Data minimization** | Never store PII in training data | Best practice |

**Practical approach**: Design systems so personal data is never in the training set. Use aggregated, anonymized features. If deletion is requested, only delete the raw data — the model was never trained on PII directly.

### Right to Explanation

GDPR Article 22 gives users the right not to be subject to purely automated decisions. ML systems must provide:

| Requirement | How to Address |
|-------------|---------------|
| **Meaningful explanation** | Feature importance, SHAP values, counterfactuals |
| **Human review option** | Escalation path for contested decisions |
| **Right to contest** | Process for users to challenge automated decisions |

### Data Protection Impact Assessments (DPIAs)

Required for high-risk ML processing:

| Risk | Assessment |
|------|-----------|
| **Automated decision-making** | Document logic, significance, consequences |
| **Large-scale profiling** | Assess necessity and proportionality |
| **Sensitive data processing** | Additional safeguards required |
| **Cross-border transfers** | Adequacy decisions, SCCs |

---

## Differential Privacy

Differential privacy (DP) provides mathematical guarantees that individual data points cannot be identified from model outputs.

### Core Concept

A mechanism M satisfies (ε, δ)-differential privacy if for any two datasets D and D' differing in one record:

```text
P[M(D) ∈ S] ≤ e^ε × P[M(D') ∈ S] + δ
```

- **ε (epsilon)**: Privacy budget — lower is more private (1.0 is typical).
- **δ (delta)**: Probability of privacy breach (typically 1/n²).

### DP-SGD (Differentially Private Stochastic Gradient Descent)

The standard method for training private models:

```mermaid
graph LR
    BATCH[Training Batch] --> GRAD[Compute Gradients]
    GRAD --> CLIP[Clip Gradients<br/>per-example norm ≤ C]
    CLIP --> NOISE[Add Gaussian Noise<br/>σ = C/ε]
    NOISE --> AVG[Aggregate Noised Gradients]
    AVG --> UPDATE[Update Model Weights]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Step | Purpose |
|------|---------|
| **Gradient clipping** | Bound each example's influence |
| **Noise addition** | Hide individual contributions |
| **Privacy accounting** | Track cumulative privacy budget |

### Privacy Budget Management

| ε Value | Privacy Level | Model Accuracy Impact |
|---------|--------------|----------------------|
| 1.0 | Strong privacy | 5-15% accuracy drop |
| 3.0 | Moderate privacy | 2-5% accuracy drop |
| 8.0 | Weak privacy | 1-2% accuracy drop |
| > 10 | Minimal privacy | Negligible impact |

**Trade-off**: Stronger privacy → more noise → lower model accuracy.

---

## Federated Learning

Train models across decentralized data without centralizing it.

### Cross-Device Federated Learning

```mermaid
graph TB
    SERVER[Central Server<br/>global model]
    SERVER -->|broadcast| D1[Device 1<br/>local data]
    SERVER -->|broadcast| D2[Device 2<br/>local data]
    SERVER -->|broadcast| D3[Device 3<br/>local data]
    SERVER -->|broadcast| DN[Device N<br/>local data]

    D1 -->|gradients| SERVER
    D2 -->|gradients| SERVER
    D3 -->|gradients| SERVER
    DN -->|gradients| SERVER

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Aspect | Description |
|--------|-------------|
| **Participants** | Millions of mobile devices |
| **Data** | Never leaves the device |
| **Communication** | Gradients only (compressed, noised) |
| **Coordination** | Server aggregates, broadcasts updated model |
| **Example** | Google's Gboard next-word prediction |

### Cross-Silo Federated Learning

| Aspect | Description |
|--------|-------------|
| **Participants** | Few organizations (hospitals, banks) |
| **Data** | Stays within each organization |
| **Communication** | Model updates between organizations |
| **Coordination** | Trusted or secure aggregation server |
| **Example** | Multi-hospital medical imaging |

### Federated Learning Challenges

| Challenge | Mitigation |
|-----------|-----------|
| **Non-IID data** | FedProx, personalized federated learning |
| **Communication cost** | Gradient compression, sparsification |
| **Stragglers** | Asynchronous aggregation |
| **Privacy** | DP + secure aggregation |
| **Poisoning attacks** | Robust aggregation (Krum, Trimmed Mean) |

---

## PII Handling

### Detection

| Method | What It Catches | Tools |
|--------|----------------|-------|
| **Regex patterns** | SSN, email, phone, credit card | Presidio, custom |
| **NER models** | Names, addresses, organizations | spaCy, Hugging Face |
| **Contextual analysis** | PII in unstructured text | LLM-based detection |
| **Statistical detection** | Unusual patterns (outliers) | Anomaly detection |

### Handling Strategies

| Strategy | Description | Use Case |
|----------|-------------|----------|
| **Redaction** | Replace with placeholder `[REDASSR]` | Model training, logs |
| **Anonymization** | Remove identifying information | Analytics, research |
| **Pseudonymization** | Replace with consistent token | Cross-system linkage |
| **Tokenization** | Reversible replacement | Reversible when authorized |
| **Generalization** | Reduce precision (age → age range) | Statistical analysis |

### PII Pipeline

```mermaid
graph LR
    INPUT[Raw Text] --> DETECT[PII Detection]
    DETECT --> CLASSIFY[Classify PII Type]
    CLASSIFY --> REDACT[Redact/Anonymize]
    REDACT --> VERIFY[Verify Removal]
    VERIFY --> OUTPUT[Clean Text]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Model Auditing

### Bias Audits

| Fairness Metric | Definition | Threshold |
|----------------|------------|-----------|
| **Demographic parity** | Equal positive rate across groups | < 5% difference |
| **Equalized odds** | Equal TPR and FPR across groups | < 5% difference |
| **Calibration** | Equal predicted vs actual across groups | < 3% difference |
| **Individual fairness** | Similar individuals get similar outcomes | Context-dependent |

### Audit Process

```mermaid
graph TB
    SCOPE[Define Scope<br/>protected attributes] --> DATA[Collect Data<br/>balanced test set]
    DATA --> MEASURE[Measure Fairness<br/>multiple metrics]
    MEASURE --> ANALYZE[Analyze Disparities<br/>root cause]
    ANALYZE --> MITIGATE[Mitigate<br/>reweight, adversarial]
    MITIGATE --> REASSESS[Reassess<br/>verify improvement]
    REASSESS --> DOCUMENT[Document<br/>compliance report]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Compliance Documentation

| Document | Contents |
|----------|----------|
| **Model Card** | Intended use, limitations, fairness metrics, ethical considerations |
| **Data Sheet** | Data source, collection method, known biases, preprocessing |
| **Impact Assessment** | Risk analysis, affected populations, mitigation measures |
| **Audit Report** | Fairness evaluation, recommendations, compliance status |

---

## Data Retention

### What to Retain and For How Long

| Data Type | Retention Period | Rationale |
|-----------|-----------------|-----------|
| **Training data** | As short as possible, delete after model trained | Minimize exposure |
| **Model inputs (requests)** | 30-90 days | Debugging, evaluation |
| **Model outputs (predictions)** | 30-90 days | Monitoring, feedback loops |
| **Feature store data** | Per feature SLA | Freshness requirements |
| **Experiment logs** | 1-2 years | Reproducibility, auditing |

### Retention Policy Enforcement

```python
# Automated data retention enforcement
def enforce_retention(table, retention_days):
    cutoff = now() - timedelta(days=retention_days)
    deleted = delete_where(table, f"created_at < {cutoff}")
    log_audit(f"Deleted {deleted} rows from {table} older than {retention_days} days")
    return deleted
```

---

## ML-Specific Regulations

### EU AI Act

The EU AI Act classifies AI systems by risk level:

| Risk Level | Examples | Requirements |
|------------|----------|--------------|
| **Unacceptable** | Social scoring, real-time biometric surveillance | Banned |
| **High-risk** | Credit scoring, hiring, medical diagnosis | Conformity assessment, human oversight, logging |
| **Limited** | Chatbots, deepfakes | Transparency requirements |
| **Minimal** | Spam filters, game AI | No specific requirements |

### NIST AI Risk Management Framework

| Function | Activities |
|----------|-----------|
| **Govern** | Establish AI risk management policies |
| **Map** | Context and risk identification |
| **Measure** | Assess and track AI risks |
| **Manage** | Respond to and recover from AI risks |

### Industry-Specific Regulations

| Industry | Regulation | ML Impact |
|----------|-----------|-----------|
| **Healthcare** | HIPAA, FDA AI/ML guidelines | Model validation, patient privacy |
| **Finance** | Fair lending laws, SR 11-7 | Explainability, bias testing |
| **Employment** | EEOC guidelines, NYC Local Law 144 | Bias audits, human review |
| **Children** | COPPA | Data minimization, parental consent |

---

## Interview Angle

Privacy and compliance come up when discussing **responsible AI**, **production ML governance**, or **regulated industries**. Key talking points:

- **GDPR**: Right to deletion (design for data minimization), right to explanation (feature importance, SHAP).
- **Differential privacy**: DP-SGD for private training, trade-off between privacy (ε) and accuracy.
- **Federated learning**: Train without centralizing data, challenges with non-IID data.
- **PII handling**: Detection + redaction pipeline, never store PII in training data.
- **EU AI Act**: Risk-based classification, high-risk systems need conformity assessment.

---

## Common Follow-Up Questions

1. **How do you handle model unlearning?**

   Best approach: design systems so PII is never in training data. Use aggregated, anonymized features. If needed, retrain without the user's data.
2. **What is a practical privacy budget?**

   ε = 1-8 is typical. ε = 1 provides strong privacy but significant accuracy loss. ε = 8 is a practical starting point.
3. **How do you audit a model for bias?**

   Measure demographic parity, equalized odds, and calibration across protected attributes. Use a balanced test set and document findings in a model card.
4. **How does the EU AI Act affect ML teams?**

   High-risk systems (credit, hiring, medical) need formal risk assessment, human oversight, logging, and conformity assessment before deployment.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the practical approach to handling GDPR&#39;s right to deletion for ML models?", "options": ["Retrain the entire model without the user&#39;s data every time", "Design systems so personal data is never in the training set — use aggregated, anonymized features, so deletion only affects raw data", "Use machine unlearning algorithms to remove the user&#39;s influence", "Ignore the request since models don&#39;t store individual data"], "correct": 1, "explanation": "The best approach is data minimization: never include PII in training data. Use aggregated, anonymized features instead. When deletion is requested, only delete the raw data — the model was never trained on PII directly. This is both correct and practical."}, {"question": "What is the typical privacy budget (epsilon) for differential privacy in production ML?", "options": ["Epsilon = 0.01 for maximum privacy", "Epsilon = 1-8 is typical, balancing privacy guarantees with model accuracy", "Epsilon = 100 for minimal privacy overhead", "Epsilon is not used in practice"], "correct": 1, "explanation": "Epsilon = 1 provides strong privacy but 5-15% accuracy drop. Epsilon = 3-8 is practical for most use cases with 1-5% accuracy impact. Epsilon > 10 provides minimal privacy guarantees. The trade-off is: stronger privacy requires more noise, which reduces model accuracy."}, {"question": "What are the four CDS exemption criteria under the 21st Century Cures Act?", "options": ["Must be cloud-based, open-source, FDA-approved, and HIPAA-compliant", "Not intended to process medical images, intended for clinician use, intended for independent review, and intended to enable clinical review of evidence", "Must be free, accessible, documented, and tested", "Must process fewer than 100 predictions per day and cost less than $1000"], "correct": 1, "explanation": "The four criteria for CDS exemption are: (1) not intended to acquire/process medical images/signals/patterns, (2) intended for clinician use (not patient-facing), (3) intended for independent review by healthcare professionals, (4) intended to enable clinical review of evidence, not replace it."}, {"question": "What is the key difference between cross-device and cross-silo federated learning?", "options": ["Cross-device uses more powerful hardware", "Cross-device involves millions of mobile devices with data never leaving the device; cross-silo involves few organizations (hospitals, banks) sharing model updates", "Cross-silo is always more accurate", "There is no difference"], "correct": 1, "explanation": "Cross-device federated learning involves millions of mobile devices (e.g., Google&#39;s Gboard) where data never leaves the device. Cross-silo involves few organizations (hospitals, banks) where data stays within each organization. Both use only gradients/model updates for communication."}, {"question": "What fairness metric requires equal true positive rates and false positive rates across demographic groups?", "options": ["Demographic parity", "Equalized odds", "Calibration", "Individual fairness"], "correct": 1, "explanation": "Equalized odds requires equal TPR and FPR across groups — meaning the model performs equally well for all demographics. Demographic parity only requires equal positive rates. Calibration requires predicted probabilities match observed rates. Each captures different aspects of fairness."}]'></div>

<div class="flashcard-deck" data-deck-id="privacy-and-compliance" data-cards='[{"front": "What is the practical approach to handling GDPR’s right to deletion for ML models?", "back": "Data minimization - design systems so personal data is never in the training set. Use aggregated, anonymized features. When deletion is requested, only delete the raw data since the model was never trained on PII directly."}, {"front": "What is the typical privacy budget (epsilon) for differential privacy in production?", "back": "Epsilon = 1-8 is typical. Epsilon = 1 provides strong privacy but 5-15% accuracy drop. Epsilon = 3-8 is practical for most use cases with 1-5% accuracy impact. Lower epsilon means more noise and less accuracy."}, {"front": "What are the four risk levels in the EU AI Act?", "back": "Unacceptable (social scoring, real-time biometric surveillance - banned), High-risk (credit scoring, hiring, medical - requires conformity assessment, human oversight, logging), Limited (chatbots, deepfakes - transparency requirements), Minimal (spam filters - no specific requirements)."}, {"front": "What is DP-SGD and how does it provide privacy guarantees?", "back": "Differentially Private SGD clips per-example gradients to bound each example’s influence and adds Gaussian noise calibrated to the privacy budget to hide individual contributions. Privacy accounting tracks cumulative budget spent during training."}, {"front": "What are the main PII handling strategies for ML pipelines?", "back": "Redaction (replace with placeholder), anonymization (remove identifying info), pseudonymization (replace with consistent token), tokenization (reversible replacement), and generalization (reduce precision like age -> age range)."}, {"front": "What fairness metrics should be measured in model audits?", "back": "Demographic parity (equal positive rate across groups, <5% difference), equalized odds (equal TPR and FPR, <5% difference), calibration (equal predicted vs actual across groups, <3% difference), and individual fairness (similar individuals get similar outcomes)."}]'></div>

