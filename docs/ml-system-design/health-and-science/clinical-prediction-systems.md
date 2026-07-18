---
title: Clinical Prediction Systems
tags:
  - ml-system-design
  - health-science
  - clinical-ml
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Clinical Prediction Systems

> **Problem:** Design a patient risk prediction system for a hospital that predicts adverse events like sepsis, hospital readmission, and clinical deterioration in real time.

???+ eli5 "🧸 Explain Like I'm 5"
    A clinical prediction system watches a patient's vital signs and lab results in real time and raises a flag before something goes wrong — like warning a nurse that a patient's trends look like early sepsis before it becomes obvious. The hardest engineering challenges aren't the model: they're getting clean data out of messy hospital systems in real time, making sure the alert fires with enough lead time to act, and not crying wolf so often that nurses start ignoring the alarms.

---

## Problem Framing

Clinical prediction systems operate in one of the highest-stakes ML environments: decisions directly affect patient outcomes, data is messy and fragmented across systems, and clinicians must trust and understand model outputs. The system must integrate into existing workflows without adding burden.

### Prediction Targets

| Target | Time Horizon | Clinical Impact |
|--------|-------------|-----------------|
| Sepsis onset | 4–6 hours ahead | Early antibiotics reduce mortality 7% per hour |
| Hospital readmission | 30 days post-discharge | CMS penalizes hospitals for excess readmissions |
| Clinical deterioration | 2–12 hours ahead | Triggers rapid response team activation |
| Acute kidney injury | 24–48 hours ahead | Allows preventive intervention |
| Cardiac arrest | 1–2 hours ahead | Enables ICU transfer and monitoring |

### Why This Is Hard

- **Label ambiguity:** Sepsis definitions changed (Sepsis-2 → Sepsis-3); labels are noisy.
- **Temporal complexity:** Patient state evolves continuously; a single snapshot is insufficient.
- **Missing data:** Labs aren't ordered if the patient looks fine — missingness is informative.
- **Alert fatigue:** Too many false positives and clinicians stop trusting the system.
- **Regulatory:** FDA considers this a clinical decision support (CDS) device with specific clearance pathways.

---

## Data Sources and Feature Engineering

### EHR Data Structure

```mermaid
erDiagram
    PATIENT ||--o{ ENCOUNTER : has
    ENCOUNTER ||--o{ VITAL_SIGN : contains
    ENCOUNTER ||--o{ LAB_RESULT : contains
    ENCOUNTER ||--o{ MEDICATION : contains
    ENCOUNTER ||--o{ CLINICAL_NOTE : contains
    ENCOUNTER ||--o{ DIAGNOSIS : contains
    ENCOUNTER ||--o{ PROCEDURE : contains

    PATIENT {
        string patient_id
        date date_of_birth
        string sex
        string race
        string ethnicity
    }
    ENCOUNTER {
        string encounter_id
        string encounter_type
        datetime admit_time
        datetime discharge_time
        string department
    }
    VITAL_SIGN {
        datetime recorded_at
        float heart_rate
        float blood_pressure_sys
        float blood_pressure_dia
        float temperature
        float respiratory_rate
        float spo2
    }
    LAB_RESULT {
        datetime collected_at
        string test_name
        float value
        string unit
        string flag
    }
```

### Data Modalities

| Modality | Examples | Update Frequency | Challenges |
|----------|----------|-----------------|------------|
| Structured vitals | HR, BP, RR, Temp, SpO2 | Every 1–4 hours (more in ICU) | Noisy sensors, position-dependent |
| Lab results | CBC, BMP, lactate, cultures | Ordered intermittently | Missing when not ordered; delays in results |
| Medications | Vasopressors, antibiotics, fluids | Continuous infusions + scheduled | Complex dosing, route matters |
| Clinical notes | Progress notes, nursing notes, discharge summaries | Daily | Free text, abbreviations, negation |
| Demographics | Age, sex, comorbidities | Static per encounter | Proxy for socioeconomic factors |
| Procedures | Intubation, surgery, dialysis | Event-based | Categorical, high cardinality |

### Feature Engineering

```python
# Example feature engineering pipeline for sepsis prediction

# 1. Temporal aggregation — rolling statistics over clinical events
def compute_vital_features(vitals_df, windows=[1, 4, 12]):
    """Compute rolling statistics for vital signs over multiple time windows."""
    features = {}
    for window_hours in windows:
        window = f"{window_hours}h"
        rolling = vitals_df.rolling(window)
        features[f"hr_mean_{window}"] = rolling["heart_rate"].mean()
        features[f"hr_std_{window}"] = rolling["heart_rate"].std()
        features[f"hr_trend_{window}"] = rolling["heart_rate"].apply(
            lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0
        )
        features[f"bp_sys_min_{window}"] = rolling["bp_systolic"].min()
        features[f"temp_max_{window}"] = rolling["temperature"].max()
    return features

# 2. Missingness features — absence of data is a signal
def compute_missingness_features(lab_df, window_hours=24):
    """Track which labs were NOT ordered — informative missingness."""
    expected_labs = ["lactate", "creatinine", "wbc", "platelet", "bilirubin"]
    features = {}
    for lab in expected_labs:
        lab_events = lab_df[lab_df["test_name"] == lab]
        features[f"{lab}_hours_since_last"] = hours_since(lab_events)
        features[f"{lab}_ordered_count_24h"] = count_in_window(lab_events, window_hours)
        features[f"{lab}_missing"] = int(len(lab_events) == 0)
    return features

# 3. Clinical scoring baselines — SOFA, qSOFA, NEWS as features
def compute_sofa_components(vitals_df, lab_df, med_df):
    """SOFA score components as features (clinicians trust what they know)."""
    return {
        "sofa_respiratory": pao2_fio2_to_sofa(vitals_df),
        "sofa_coagulation": platelet_to_sofa(lab_df),
        "sofa_liver": bilirubin_to_sofa(lab_df),
        "sofa_cardiovascular": map_to_sofa(vitals_df, med_df),
        "sofa_cns": gcs_to_sofa(vitals_df),
        "sofa_renal": creatinine_to_sofa(lab_df),
    }
```

---

## Model Architecture

### Temporal Modeling Approaches

```mermaid
graph TD
    A[Raw EHR Data] --> B[Feature Engineering]
    B --> C{Architecture Choice}

    C -->|Regular time series| D[LSTM / GRU]
    C -->|Irregular time series| E[Time-Aware LSTM]
    C -->|State space model| F[Mamba / S4]
    C -->|Transformer-based| G[Clinical Transformer]

    D --> H[Risk Score]
    E --> H
    F --> H
    G --> H

    H --> I{Threshold Decision}
    I -->|High risk| J[Alert Clinician]
    I -->|Medium risk| K[Flag for Review]
    I -->|Low risk| L[Continue Monitoring]

    style C fill:#f9f,stroke:#333
    style I fill:#ff9,stroke:#333

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Handling Irregular Time Series

Clinical data is inherently irregular — vitals every hour, labs every 6 hours, notes every day. Standard RNNs assume regular intervals.

| Approach | How It Works | Trade-off |
|----------|-------------|-----------|
| Time-Aware LSTM (T-LSTM) | Decay hidden state based on time gap | Simple, works well; doesn't model patterns in missingness |
| GRU-D | Impute missing values using last observation + decay | Handles missingness explicitly; assumes exponential decay |
| Neural ODE | Learn continuous-time dynamics | Theoretically elegant; expensive to train |
| Mamba / SSM | Selective state space with input-dependent gating | Efficient long-range; newer, less clinical validation |
| ClinicalBERT-style | Discretize into time bins, use attention | Flexible; loses fine-grained temporal resolution |

### Multi-Task Learning

Predict multiple outcomes simultaneously to share representations:

```text
Shared Encoder (temporal) → Patient Embedding
    ├── Sepsis Head → P(sepsis in 6h)
    ├── Readmission Head → P(readmission in 30d)
    ├── Deterioration Head → P(deterioration in 4h)
    └── AKI Head → P(AKI in 48h)
```

Benefits: shared temporal representations, data efficiency, single deployment.

---

## Clinical NLP Pipeline

Clinical notes contain critical information not in structured data — symptom descriptions, clinician reasoning, social determinants.

### Clinical NER Architecture

```mermaid
graph LR
    A[Clinical Note] --> B[Preprocessing]
    B --> C[Section Detection]
    C --> D[Tokenization]
    D --> E[Clinical NER Model]
    E --> F[Entity Linking]
    F --> G[Structured Features]

    B --> B1[De-identification]
    B --> B2[Abbreviation Expansion]
    B --> B3[Negation Detection]

    E --> E1[Problem entities]
    E --> E2[Treatment entities]
    E --> E3[Test entities]

    F --> F1[UMLS CUI mapping]
    F --> F2[SNOMED-CT codes]

    style A fill:#e1f5fe
    style G fill:#e8f5e8

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Key NLP Challenges

| Challenge | Example | Solution |
|-----------|---------|----------|
| Negation | "No evidence of sepsis" | NegEx / NegBERT scope detection |
| Abbreviation | "pt c/o SOB x 2d" → patient complains of shortness of breath for 2 days | Context-aware abbreviation expansion |
| Temporality | "History of sepsis" (past) vs "developing sepsis" (current) | Temporal relation extraction |
| Uncertainty | "Possible pneumonia" vs "definite pneumonia" | Certainty classification |
| Coreference | "The patient... he was started on..." | Coreference resolution |

---

## Explainability for Clinicians

Clinicians won't trust a black box. Explainability isn't optional — it's a clinical requirement.

### Explainability Approaches

| Method | What It Shows | Clinical Use |
|--------|--------------|--------------|
| SHAP values | Per-feature contribution to prediction | "Elevated lactate (+0.15) and rising WBC (+0.12) drove the sepsis alert" |
| Attention weights | Which time steps the model focused on | "The model looked most closely at vitals from 2 hours ago" |
| Temporal saliency | Which historical events matter most | "Yesterday's lab results are more important than today's vitals" |
| Counterfactuals | "If lactate were normal, prediction drops to 0.2" | Actionable: tells clinician what to fix |
| Similar patients | "Similar patients had 40% sepsis rate" | Anchoring to clinical experience |

### Presenting to Clinicians

```text
┌─────────────────────────────────────────────────┐
│  SEPSIS RISK ALERT — Patient #4521              │
│  ████████████████████░░░░░░  Risk: 0.78 (HIGH)  │
│                                                  │
│  Top Contributing Factors:                       │
│  ▲ Lactate: 4.2 mmol/L (↑ from 2.1 6h ago)     │
│  ▲ Heart Rate: 118 bpm (trending up 12h)         │
│  ▲ WBC: 18.2 K/uL (↑ from 11.4)                │
│  ▼ Blood Pressure: 98/62 (mild ↓)               │
│  ● Temperature: 38.4°C                          │
│                                                  │
│  Similar patients: 72% developed sepsis within 6h│
│  Recommended: Order lactate, blood cultures      │
│                                                  │
│  [Acknowledge]  [Override with reason]  [Details]│
└─────────────────────────────────────────────────┘
```

---

## Regulatory Considerations

### FDA Classification for Clinical Decision Support

```mermaid
graph TD
    A[Clinical Decision Support Software] --> B{Intended for clinician?}
    B -->|Yes| C{Independent review by clinician?}
    B -->|No - direct patient action| D[Higher Risk Device]
    C -->|Yes| E[May qualify for CDS exemption]
    C -->|No - auto-alert| F[FDA-regulated device]
    E --> G{4 CDS criteria met?}
    G -->|Yes| H[Enforcement discretion - exempt]
    G -->|No| I[FDA clearance required]
    F --> J{Risk class?}
    J -->|Low| K["510(k) - Class II"]
    J -->|High| L[PMA - Class III]

    style H fill:#c8e6c9
    style K fill:#fff9c4
    style L fill:#ffcdd2

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Four CDS Exemption Criteria (21st Century Cures Act)

1. **Not intended to acquire, process, or analyze** a medical image, signal, or pattern
2. **Intended for clinician use** (not patient-facing)
3. **Intended for independent review** by a healthcare professional
4. **Intended to enable** clinical review of evidence — not replace it

Most sepsis prediction systems that alert (not auto-treat) can argue for exemption, but the "independent review" criterion is contested.

---

## Fairness and Bias

### Demographic Performance Analysis

| Metric | White | Black | Hispanic | Asian |
|--------|-------|-------|----------|-------|
| AUC-ROC | 0.87 | 0.83 | 0.85 | 0.86 |
| Sensitivity | 0.82 | 0.74 | 0.79 | 0.81 |
| False positive rate | 0.12 | 0.18 | 0.14 | 0.11 |
| Alert rate per 1000 | 45 | 62 | 48 | 43 |

**Key issues:**
- Higher FPR for Black patients → more unnecessary interventions
- Lower sensitivity for Black patients → missed sepsis cases
- Root cause: training data reflects historical disparities in care access and documentation

### Mitigation Strategies

- **Stratified evaluation:** Report metrics per demographic subgroup
- **Calibration by group:** Ensure predicted probabilities match observed rates per group
- **Fairness constraints:** Equalized odds or calibration during training
- **Feature auditing:** Check if model uses race/ethnicity as proxy (directly or through correlated features)
- **Ongoing monitoring:** Performance drift monitoring per subgroup in production

---

## Deployment Architecture

```mermaid
graph TB
    subgraph Hospital Network
        EHR[EHR System<br/>Epic / Cerner] -->|FHIR API| FHIR[FHIR Server]
        FHIR --> STREAM[Event Stream<br/>Kafka / FHIR Subscriptions]
    end

    subgraph ML Platform
        STREAM --> FEATURE[Feature Store<br/>Real-time + Batch]
        FEATURE --> MODEL[Model Serving<br/>Low-latency inference]
        MODEL --> POSTPROC[Post-processing<br/>Threshold, dedup, rate-limit]
    end

    subgraph Clinical Interface
        POSTPROC --> ALERT[Alert Manager]
        ALERT --> BPA[Best Practice Alert<br/>in EHR]
        ALERT --> DASHBOARD[Monitoring Dashboard]
        ALERT --> PAGER[Pager / Secure Message]
    end

    subgraph Monitoring
        MODEL --> MONITOR[Model Monitor<br/>Drift, performance]
        MONITOR --> RETRAIN[Retraining Pipeline]
        BPA --> FEEDBACK[Clinician Feedback<br/>Override reasons]
        FEEDBACK --> MONITOR
    end

    style EHR fill:#e3f2fd
    style MODEL fill:#f3e5f5
    style BPA fill:#e8f5e8

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Alert Fatigue Mitigation

| Strategy | Description |
|----------|-------------|
| Tiered alerts | High (interrupt), medium (inbox), low (dashboard only) |
| Rate limiting | Max 1 alert per patient per hour; suppress after acknowledgment |
| Context-aware suppression | Don't alert if patient already on sepsis protocol |
| Feedback loop | Track override rates; retrain to reduce false positives |
| Clinician-configurable | Let units set their own sensitivity thresholds |

---

## Interview Tips

1. **Start with the clinical workflow**, not the model. Where does the prediction fit into a nurse's or doctor's day? A perfect model that nobody looks at is worthless.

2. **Discuss alert fatigue early.** It's the #1 reason clinical prediction systems fail in practice. Show you understand the precision/recall trade-off in clinical context.

3. **Know the regulatory landscape.** The 21st Century Cures Act CDS exemption is a common follow-up question. Have the four criteria ready.

4. **Handle irregular time series confidently.** Explain why you can't just pad and use a standard LSTM. Mention Time-Aware LSTM or GRU-D as concrete solutions.

5. **Explainability is non-negotiable.** Frame it as "clinicians need to verify the model's reasoning matches clinical intuition" — not as an afterthought.

6. **Discuss fairness proactively.** Mention that sepsis prediction models historically underperform for certain demographics due to biased training data. Show you'd stratify evaluation.

7. **Integration matters.** Know what FHIR is. Understand that deployment means EHR integration, not just an API endpoint.

8. **Mention the "last mile" problem.** Even with a great model, getting clinicians to act on alerts requires workflow integration, trust-building, and iterative refinement based on feedback.

---

## System Design Summary

| Component | Technology | Key Consideration |
|-----------|-----------|-------------------|
| Data ingestion | FHIR, Kafka | Real-time event streaming from EHR |
| Feature store | Redis + offline store | Sub-second feature retrieval |
| Temporal model | Time-Aware LSTM / Mamba | Handle irregular sampling |
| Clinical NLP | BioBERT + NER pipeline | Negation, temporality, abbreviations |
| Explainability | SHAP + attention visualization | Clinician-facing, actionable |
| Serving | Kubernetes, gRPC | <100ms inference latency |
| Alert management | Tiered, rate-limited | Combat alert fatigue |
| Monitoring | Drift detection, fairness dashboards | Per-subgroup performance tracking |
| Regulatory | FDA CDS pathway or 510(k) | Document intended use carefully |

---

*Next: [Drug Discovery with ML](drug-discovery-ml.md) — accelerating the identification of promising therapeutic compounds.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is missingness considered informative in clinical data?", "options": ["Missing data can be filled with default values without impact", "Labs are often not ordered because the patient looks fine — their absence signals health", "Missing data is always random and can be ignored", "Clinical systems never have missing data"], "correct": 1, "explanation": "In clinical settings, missingness is informative — labs aren&#39;t ordered if the patient appears healthy. Features like \\\"hours since last lactate test\\\" and \\\"was this lab ordered in 24h\\\" capture this signal, which is predictive of clinical deterioration."}, {"question": "What four criteria must be met for clinical decision support software to qualify for the 21st Century Cures Act exemption?", "options": ["Must be FDA-approved, clinician-facing, automated, and real-time", "Not intended to process medical images, intended for clinician use, intended for independent review, and intended to enable clinical review of evidence", "Must be open-source, cloud-deployed, HIPAA-compliant, and have a white-box model", "Must process fewer than 1000 predictions per day and cost less than $10,000"], "correct": 1, "explanation": "The four CDS exemption criteria are: (1) not intended to acquire/process medical images/signals, (2) intended for clinician use, (3) intended for independent review by healthcare professionals, and (4) intended to enable clinical review of evidence, not replace it."}, {"question": "What is the primary reason alert fatigue causes clinical prediction systems to fail?", "options": ["Alerts are too expensive to deliver", "Too many false positives cause clinicians to stop trusting and ignoring the system", "Alerts violate HIPAA regulations", "Clinical staff are too busy to read any alerts"], "correct": 1, "explanation": "Alert fatigue is the #1 reason clinical prediction systems fail. When false positive rates are high, clinicians learn to ignore all alerts, including true positives. Mitigation includes tiered alerts, rate limiting, context-aware suppression, and clinician-configurable sensitivity thresholds."}, {"question": "Which architecture approach handles the irregular time series nature of clinical data?", "options": ["Standard LSTM with padding to regular intervals", "Time-Aware LSTM that decays hidden state based on time gaps between observations", "Simple feedforward network with latest values", "Random forest on aggregated daily features"], "correct": 1, "explanation": "Clinical data is inherently irregular — vitals every hour, labs every 6 hours, notes daily. Time-Aware LSTM (T-LSTM) decays the hidden state based on the time gap between observations, naturally handling varying intervals without requiring imputation or padding."}, {"question": "What fairness issue has been documented in sepsis prediction models?", "options": ["Models over-predict sepsis for all demographic groups equally", "Models have lower sensitivity and higher false positive rates for Black patients", "Models only fail for pediatric patients", "There are no documented fairness issues in clinical ML"], "correct": 1, "explanation": "Studies show sepsis prediction models have lower sensitivity (0.74 vs 0.82) and higher false positive rates (0.18 vs 0.12) for Black patients compared to White patients. Root causes include training data reflecting historical disparities in care access and documentation."}]'></div>

<div class="flashcard-deck" data-deck-id="clinical-prediction-systems" data-cards='[{"front": "What is the core challenge in clinical prediction systems?", "back": "Predict patient outcomes (readmission risk, disease progression, treatment response) from electronic health records. Data is sparse, high-dimensional, heterogeneous, and subject to strict privacy regulations."}, {"front": "How does the system handle temporal EHR data for predictions?", "back": "Patient timelines are encoded as irregular time series. Models like GRU-D, transformer-based, or attention-based approaches handle variable-length sequences with missing observations."}, {"front": "What is the class imbalance challenge in clinical prediction?", "back": "Rare events (certain complications, mortality) may occur in under 1% of patients. Techniques include oversampling, class weights, anomaly detection framing, and evaluation metrics that account for rarity (AUC-PR, not AUC-ROC)."}, {"front": "How does the system ensure model fairness across patient demographics?", "back": "Models must not discriminate by race, gender, or socioeconomic status. Bias audits check prediction accuracy across demographic groups. Fairness constraints or reweighting mitigates identified biases."}, {"front": "What is the regulatory approval process for clinical ML models?", "back": "FDA clearance or CE marking requires validation on prospective clinical studies, not just retrospective data. Model explainability (SHAP, LIME) is often required for clinical decision support."}, {"front": "How are clinical prediction models evaluated?", "back": "AUC-ROC and AUC-PR for discrimination, calibration curves for probability accuracy, sensitivity/specificity at operating thresholds, net benefit analysis for clinical utility, and external validation on independent datasets."}, {"front": "What data privacy challenges exist in clinical ML?", "back": "HIPAA and GDPR govern health data use. De-identification, differential privacy, federated learning (training across hospitals without sharing data), and on-premise deployment protect patient privacy."}]'></div>
