---
title: "Risk Scoring Systems"
tags:
  - ml-system-design
  - trust-safety
  - risk-scoring
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Risk Scoring Systems

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Fraud Detection](fraud-detection-deep-dive.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Risk scoring assigns a number — like a credit score — that summarizes how likely someone is to default on a loan, file an insurance claim, or abuse a platform. The model learns from historical patterns, but it's legally constrained: it cannot use protected attributes like race or gender, must explain any decision that negatively affects a person, and is regularly audited for discriminatory outcomes. Risk scoring is where ML collides hardest with legal and ethical requirements.

## Problem Statement

Design a risk scoring system that spans credit risk, insurance underwriting, and platform trust scores. The system must be accurate, fair, explainable, and compliant with regulatory requirements (ECOA, GDPR, Fair Lending). Cover model governance, bias mitigation, and explainability.

---

## Requirements

### Functional

| Requirement | Description |
|---|---|
| Credit risk scoring | Predict probability of default for loan applicants |
| Insurance underwriting | Risk-based pricing for insurance products |
| Trust scores | Platform reputation scores (e.g., Airbnb Superhost) |
| Fairness | No disparate impact on protected groups |
| Explainability | Human-readable reason codes for decisions |
| Model governance | Validation, documentation, audit trails |

### Non-Functional

| Requirement | Target |
|---|---|
| Latency | <200ms for real-time scoring |
| Throughput | 10K+ scores/second |
| Availability | 99.99% |
| Compliance | ECOA, GDPR, FCRA, state insurance regulations |
| Fairness | Disparate impact ratio >0.8 (80% rule) |

---

## Risk Scoring Domains

```mermaid
graph TB
    subgraph "Risk Scoring Domains"
        CREDIT[Credit Risk]
        INSURANCE[Insurance Underwriting]
        TRUST[Platform Trust Scores]
    end

    subgraph "Common Challenges"
        FAIRNESS["Fairness & Bias"]
        EXPLAIN[Explainability]
        GOVERNANCE[Model Governance]
        DATA[Data Quality]
    end

    CREDIT --> FAIRNESS
    CREDIT --> EXPLAIN
    INSURANCE --> FAIRNESS
    INSURANCE --> GOVERNANCE
    TRUST --> FAIRNESS
    TRUST --> EXPLAIN

    FAIRNESS --> REGULATION[Regulatory Compliance]
    EXPLAIN --> REGULATION
    GOVERNANCE --> REGULATION

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Credit Risk Scoring

### Traditional Credit Scoring (FICO-like)

| Factor | Weight | Description |
|---|---|---|
| Payment history | 35% | On-time payments, delinquencies |
| Credit utilization | 30% | Balance-to-limit ratio |
| Credit history length | 15% | Age of oldest/newest account |
| Credit mix | 10% | Types of credit (revolving, installment) |
| New credit | 10% | Recent inquiries and accounts |

### Alternative Data Sources

| Data Source | Signal | Use Case |
|---|---|---|
| Bank transaction data | Income, spending patterns | Thin-file applicants |
| Rent payments | Payment reliability | No credit history |
| Utility payments | Bill payment consistency | Thin-file applicants |
| Employment data | Job stability, income | Income verification |
| Education | Degree, institution | Earning potential |
| Device/mobile data | Digital behavior patterns | Identity verification |

### ML Credit Scoring Model

```mermaid
graph TB
    subgraph "Input Data"
        BUREAU[Credit Bureau Data]
        APPLICATION[Application Data]
        ALTERNATIVE[Alternative Data]
        EXTERNAL[External Data]
    end

    subgraph "Feature Engineering"
        RAW[Raw Features]
        DERIVED[Derived Features]
        BUCKETED[Bucketed Features]
        WOE[Weight of Evidence]
    end

    subgraph "Models"
        LOGISTIC[Logistic Regression]
        GBM[Gradient Boosting]
        NN[Neural Network]
        ENSEMBLE[Ensemble]
    end

    subgraph "Output"
        SCORE[Credit Score]
        REASON[Reason Codes]
        DECISION[Lending Decision]
    end

    BUREAU --> RAW
    APPLICATION --> RAW
    ALTERNATIVE --> RAW
    EXTERNAL --> RAW

    RAW --> DERIVED
    DERIVED --> BUCKETED
    BUCKETED --> WOE

    WOE --> LOGISTIC
    WOE --> GBM
    WOE --> NN

    LOGISTIC --> ENSEMBLE
    GBM --> ENSEMBLE
    NN --> ENSEMBLE

    ENSEMBLE --> SCORE
    SCORE --> REASON
    SCORE --> DECISION

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Weight of Evidence (WoE) Encoding

```python
def compute_woe(feature, target, bins):
    """Compute Weight of Evidence for credit scoring interpretability."""
    woe_values = {}
    for bin_val in bins:
        bin_mask = feature == bin_val
        events = target[bin_mask].sum()
        non_events = (~target[bin_mask]).sum()

        event_rate = events / target.sum()
        non_event_rate = non_events / (~target).sum()

        woe = np.log(non_event_rate / event_rate)
        woe_values[bin_val] = woe

    return woe_values
```

---

## Insurance Underwriting

### Risk Factors

| Factor | Category | Impact |
|---|---|---|
| Age | Demographic | High for health/life, medium for auto |
| Gender | Demographic | Varies by product, regulatory limits |
| Location | Geographic | High for property, medium for health |
| Health history | Medical | Critical for health/life insurance |
| Driving record | Behavioral | Critical for auto insurance |
| Credit score | Financial | Medium for auto, prohibited for health |
| Claims history | Behavioral | High for all products |
| Property characteristics | Property | Critical for property insurance |

### Insurance ML Pipeline

```mermaid
graph TB
    subgraph "Data Collection"
        APPLICATION[Application Data]
        MEDICAL[Medical Records]
        MOTOR[Motor Vehicle Records]
        PROPERTY[Property Data]
        CREDIT[Credit Data]
    end

    subgraph "Risk Assessment"
        MORTALITY[Mortality Risk Model]
        MORBIDITY[Morbidity Risk Model]
        PROPERTY_RISK[Property Risk Model]
        LIABILITY[Liability Risk Model]
    end

    subgraph "Pricing"
        PURE_PREMIUM[Pure Premium]
        EXPENSE[Expense Loading]
        PROFIT[Profit Margin]
        FINAL_PREMIUM[Final Premium]
    end

    subgraph "Compliance"
        ACTUARIAL[Actuarial Review]
        REGULATORY[Regulatory Filing]
        APPROVAL[State Approval]
    end

    APPLICATION --> MORTALITY
    MEDICAL --> MORBIDITY
    MOTOR --> LIABILITY
    PROPERTY --> PROPERTY_RISK
    CREDIT --> MORTALITY

    MORTALITY --> PURE_PREMIUM
    MORBIDITY --> PURE_PREMIUM
    PROPERTY_RISK --> PURE_PREMIUM
    LIABILITY --> PURE_PREMIUM

    PURE_PREMIUM --> EXPENSE
    EXPENSE --> PROFIT
    PROFIT --> FINAL_PREMIUM

    FINAL_PREMIUM --> ACTUARIAL
    ACTUARIAL --> REGULATORY
    REGULATORY --> APPROVAL

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Adverse Selection

| Problem | Description | Mitigation |
|---|---|---|
| Information asymmetry | Applicants know more about their risk | Better data collection, underwriting |
| Risk selection | High-risk applicants more likely to apply | Risk-based pricing, waiting periods |
| Moral hazard | Insured behavior changes after coverage | Deductibles, co-pays, monitoring |

---

## Platform Trust Scores

### Trust Score Examples

| Platform | Score | Purpose |
|---|---|---|
| Airbnb | Superhost status | Host reliability |
| eBay | Seller rating | Transaction reliability |
| Uber | Driver rating | Service quality |
| LinkedIn | Profile completeness | Professional credibility |
| Credit Karma | Credit score range | Financial trustworthiness |

### Trust Score Design

```mermaid
graph TB
    subgraph "Input Signals"
        HISTORY[Transaction History]
        REVIEWS["Reviews & Ratings"]
        VERIFICATION[Identity Verification]
        ACTIVITY[Activity Patterns]
        DISPUTES[Dispute History]
    end

    subgraph "Feature Engineering"
        RECENCY[Recency-Weighted]
        CONSISTENCY[Consistency Score]
        VOLUME[Volume Normalization]
        SENTIMENT[Sentiment Analysis]
    end

    subgraph "Score Computation"
        AGGREGATE[Signal Aggregation]
        NORMALIZE[Normalization]
        TIER[Tier Assignment]
    end

    HISTORY --> RECENCY
    REVIEWS --> SENTIMENT
    VERIFICATION --> CONSISTENCY
    ACTIVITY --> VOLUME
    DISPUTES --> CONSISTENCY

    RECENCY --> AGGREGATE
    SENTIMENT --> AGGREGATE
    CONSISTENCY --> AGGREGATE
    VOLUME --> AGGREGATE

    AGGREGATE --> NORMALIZE
    NORMALIZE --> TIER

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Trust Score Features

| Feature | Description | Weight |
|---|---|---|
| Completion rate | % of transactions completed successfully | High |
| Response time | Avg time to respond to inquiries | Medium |
| Cancellation rate | % of bookings cancelled | High |
| Review score | Average review rating | Medium |
| Dispute rate | % of transactions with disputes | High |
| Account age | Time on platform | Low |
| Verification level | ID, phone, email verified | Medium |
| Activity consistency | Regular activity patterns | Low |

---

## Fairness and Bias

### Regulatory Framework

| Regulation | Domain | Key Requirement |
|---|---|---|
| ECOA | Credit | No discrimination on protected attributes |
| FCRA | Credit | Accuracy, dispute rights, adverse action notices |
| Fair Housing Act | Housing | No discrimination in housing-related credit |
| GDPR Art. 22 | All | Right to explanation for automated decisions |
| State insurance regs | Insurance | Rate filing, actuarial justification |

### Protected Attributes

| Attribute | Protected In | Handling |
|---|---|---|
| Race | Credit, housing, employment | Cannot use directly or as proxy |
| Gender | Credit, insurance (varies) | Limited use, some actuarial exceptions |
| Age | Credit, employment | Limited use, actuarial justification |
| National origin | Credit, housing | Cannot use |
| Religion | Credit, housing | Cannot use |
| Marital status | Credit | Limited use |

### Fairness Metrics

| Metric | Definition | Threshold |
|---|---|---|
| Demographic parity | Equal approval rates across groups | Ratio >0.8 |
| Equal opportunity | Equal true positive rates | Difference <0.1 |
| Equalized odds | Equal TPR and FPR across groups | Difference <0.1 |
| Predictive parity | Equal precision across groups | Difference <0.1 |
| Calibration | Equal predicted vs. actual rates | Close alignment |

### Bias Mitigation Strategies

```mermaid
graph TB
    subgraph "Pre-Processing"
        RESAMPLE[Resampling]
        REWEIGHT[Reweighting]
        TRANSFORM[Feature Transformation]
    end

    subgraph "In-Processing"
        CONSTRAINTS[Fairness Constraints]
        ADVERSARIAL[Adversarial Debiasing]
        REGULARIZATION[Fairness Regularization]
    end

    subgraph "Post-Processing"
        THRESHOLD[Threshold Adjustment]
        CALIBRATE[Calibration]
        REJECT[Reject Option]
    end

    DATA[Training Data] --> RESAMPLE
    DATA --> REWEIGHT
    DATA --> TRANSFORM

    RESAMPLE --> MODEL[Fair Model]
    REWEIGHT --> MODEL
    TRANSFORM --> MODEL
    CONSTRAINTS --> MODEL
    ADVERSARIAL --> MODEL
    REGULARIZATION --> MODEL

    MODEL --> THRESHOLD
    MODEL --> CALIBRATE
    MODEL --> REJECT

    THRESHOLD --> FAIR_SCORE[Fair Score]
    CALIBRATE --> FAIR_SCORE
    REJECT --> FAIR_SCORE

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Fair Lending Analysis

```python
def fair_lending_analysis(scores, decisions, protected_attribute):
    """Analyze lending decisions for disparate impact."""
    groups = decisions.groupby(protected_attribute)

    # Disparate impact ratio
    approval_rates = groups['approved'].mean()
    di_ratio = approval_rates.min() / approval_rates.max()

    # Statistical significance
    chi2, p_value = chi2_contingency(
        pd.crosstab(decisions['approved'], decisions[protected_attribute])
    )[:2]

    # Individual fairness
    similar_pairs = find_similar_pairs(scores, protected_attribute)
    consistency = compute_consistency(similar_pairs, decisions)

    return {
        'disparate_impact_ratio': di_ratio,
        'p_value': p_value,
        'consistency': consistency,
        'passes_80_rule': di_ratio >= 0.8
    }
```

---

## Explainability

### Regulatory Requirements

| Regulation | Requirement | Implementation |
|---|---|---|
| ECOA | Adverse action notice with specific reasons | Top 4 reason codes |
| FCRA | Accuracy, dispute rights | Score factors, dispute process |
| GDPR Art. 22 | Right to explanation | Feature importance, logic |
| SR 11-7 | Model risk management | Documentation, validation |

### Explainability Techniques

| Technique | Description | Use Case |
|---|---|---|
| Reason codes | Top N features driving score | Adverse action notices |
| SHAP values | Shapley-based feature importance | Model debugging, individual explanations |
| LIME | Local interpretable explanations | Individual predictions |
| Partial dependence | Feature effect on prediction | Model understanding |
| Counterfactual | "What would change the decision?" | Actionable feedback |

### Adverse Action Notice

```python
def generate_adverse_action(score, features, threshold):
    """Generate adverse action notice with reason codes."""
    if score >= threshold:
        return None  # Approved

    # Compute feature contributions
    shap_values = explain_model.predict_shap(features)

    # Get top negative contributors
    negative_factors = sorted(
        shap_values.items(),
        key=lambda x: x[1]
    )[:4]

    # Map to human-readable reasons
    reason_codes = []
    for feature, impact in negative_factors:
        reason = FEATURE_TO_REASON_MAP[feature]
        reason_codes.append({
            'code': reason['code'],
            'description': reason['description'],
            'contribution': abs(impact)
        })

    return {
        'decision': 'denied',
        'score': score,
        'threshold': threshold,
        'reason_codes': reason_codes,
        'dispute_rights': DISPUTE_NOTICE_TEXT
    }
```

---

## Model Governance

### Model Validation

| Validation Type | Frequency | Responsible |
|---|---|---|
| Conceptual soundness | Pre-deployment | Model development |
| Data quality review | Pre-deployment | Data engineering |
| Out-of-time testing | Pre-deployment | Model validation |
| Backtesting | Monthly | Model monitoring |
| Benchmark comparison | Quarterly | Model validation |
| Challenger model | Semi-annually | Model development |
| Independent review | Annually | Internal audit |

### Model Documentation

| Document | Content | Audience |
|---|---|---|
| Model development document | Methodology, data, assumptions | Developers, validators |
| Validation report | Testing results, findings | Risk management |
| Model risk assessment | Risk rating, monitoring plan | Board, regulators |
| User guide | How to use and interpret | Business users |
| Change log | All model updates | Auditors |

### Challenger Model Framework

```mermaid
graph TB
    subgraph "Production Model"
        PROD_SCORE[Production Score]
        PROD_PERF[Performance Metrics]
    end

    subgraph "Challenger Models"
        CHAL1[Challenger 1 - Different Algorithm]
        CHAL2[Challenger 2 - Different Features]
        CHAL3[Challenger 3 - Different Data]
    end

    subgraph "Comparison"
        A/B[A/B Test]
        PERF_COMPARE[Performance Comparison]
        FAIR_COMPARE[Fairness Comparison]
        STABILITY[Stability Analysis]
    end

    subgraph "Decision"
        KEEP[Keep Production]
        PROMOTE[Promote Challenger]
        BLEND[Ensemble Both]
    end

    CHAL1 --> A/B
    CHAL2 --> A/B
    CHAL3 --> A/B
    PROD_SCORE --> A/B

    A/B --> PERF_COMPARE
    A/B --> FAIR_COMPARE
    A/B --> STABILITY

    PERF_COMPARE --> KEEP
    PERF_COMPARE --> PROMOTE
    FAIR_COMPARE --> KEEP
    FAIR_COMPARE --> PROMOTE
    STABILITY --> BLEND

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Interview Tips

### What Interviewers Look For

| Dimension | Strong Answer Includes |
|---|---|
| Regulatory knowledge | ECOA, FCRA, GDPR requirements |
| Fairness | Specific metrics, mitigation strategies |
| Explainability | Reason codes, adverse action notices |
| Model governance | Validation, documentation, monitoring |
| Business impact | Revenue, risk, customer experience trade-offs |
| Alternative data | Creative feature engineering with compliance |

### Common Follow-Up Questions

1. **"How do you ensure your model doesn't discriminate?"**

   Fairness metrics (demographic parity, equal opportunity), bias testing across protected groups, feature exclusion, adversarial debiasing, regular audits.

2. **"What do you do when accuracy and fairness conflict?"**

   Pareto frontier analysis, business-driven fairness constraints, threshold optimization, communicate trade-offs to stakeholders, regulatory requirements as hard constraints.

3. **"How do you explain a complex model to regulators?"**

   SHAP values for individual predictions, partial dependence plots for feature effects, reason codes for adverse actions, model documentation, challenger model comparisons.

4. **"How do you handle model drift?"**

   Performance monitoring dashboards, statistical process control on score distributions, population stability index, automatic alerts, scheduled retraining.

### Key Metrics

| Metric | Definition | Target |
|---|---|---|
| Gini coefficient | Model discrimination power | >0.4 for credit |
| KS statistic | Max separation of good/bad distributions | >0.3 |
| Population stability | Score distribution stability over time | PSI <0.1 |
| Disparate impact | Approval rate ratio across groups | >0.8 |
| Reason code coverage | % of decisions with clear explanations | 100% |
| Model documentation | Completeness of model docs | 100% of required sections |

---

## Summary

Risk scoring systems require: (1) domain-specific feature engineering (credit bureau data for lending, actuarial data for insurance, behavioral data for platform trust), (2) fairness-aware modeling with explicit bias testing and mitigation, (3) explainability through reason codes and adverse action notices for regulatory compliance, (4) robust model governance with validation, documentation, and challenger models, and (5) continuous monitoring for drift and performance degradation. The central tension is between model complexity (which improves accuracy) and interpretability (which regulators require) — resolve this with inherently interpretable models (logistic regression, GAMs) or post-hoc explanation techniques (SHAP, LIME) layered on top of complex models.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the disparate impact ratio threshold required by the 80% rule in fair lending?", "options": ["Approval rates must be exactly equal across groups", "The approval rate ratio between the least-approved and most-approved protected groups must be at least 0.8 (80%)", "At least 80% of all applicants must be approved", "The model accuracy must be 80% for all groups"], "correct": 1, "explanation": "The 80% rule (from ECOA and Fair Housing Act guidelines) requires that the approval rate for the least-approved protected group is at least 80% of the approval rate for the most-approved group. A ratio below 0.8 indicates potential disparate impact and requires investigation."}, {"question": "Why is Weight of Evidence (WoE) encoding commonly used in credit scoring models?", "options": ["WoE reduces the number of features", "WoE transforms features into interpretable weights that show how each bin contributes to credit risk, enabling the model to produce clear reason codes for adverse action notices", "WoE always improves model accuracy", "WoE is required by regulations"], "correct": 1, "explanation": "WoE encoding maps each feature bin to a weight reflecting its relationship with the target (default rate). This creates an inherently interpretable model where each feature contribution is directly readable, enabling automated generation of adverse action notices required by ECOA and FCRA."}, {"question": "What is the key tension between model complexity and regulatory requirements in risk scoring?", "options": ["There is no tension between complexity and regulation", "Complex models (deep learning) improve accuracy but are harder to explain to regulators, while simpler models (logistic regression, GAMs) are interpretable but may sacrifice predictive power", "Regulators always prefer complex models", "Simple models always perform better than complex ones"], "correct": 1, "explanation": "Regulators require explainability (ECOA adverse action notices, GDPR right to explanation). Complex models like neural networks are opaque. The resolution is to use inherently interpretable models where possible, or layer post-hoc explanation techniques (SHAP, LIME) on complex models, and maintain thorough model documentation."}, {"question": "What fairness metric is most relevant when a credit model shows equal overall accuracy but different error rates across demographic groups?", "options": ["Demographic parity measures this perfectly", "Equalized odds, which requires equal true positive rates and false positive rates across protected groups, would reveal the disparity", "Accuracy parity is the only metric needed", "Calibration alone is sufficient"], "correct": 1, "explanation": "Equal overall accuracy can mask different error distributions. Equalized odds checks both TPR (are qualified applicants equally approved?) and FPR (are unqualified applicants equally rejected?) across groups. If the model has high TPR for one group but high FPR for another, equalized odds would flag this."}, {"question": "What is a challenger model framework and why is it important for model governance?", "options": ["A challenger model is always deployed to production", "Alternative models with different algorithms, features, or data are periodically compared against the production model through A/B testing on performance, fairness, and stability to ensure the production model remains optimal", "Challenger models are only used during initial deployment", "A challenger model replaces the production model immediately"], "correct": 1, "explanation": "The challenger framework maintains 2-3 alternative models that are continuously evaluated against production. This ensures that model drift is detected (the challenger may outperform a stale production model), provides fallback options, and demonstrates to regulators that the institution actively manages model risk per SR 11-7 requirements."}]'></div>

<div class="flashcard-deck" data-deck-id="risk-scoring" data-cards='[{"front": "What is risk scoring and how does it work at scale?", "back": "Risk scoring assigns a probability of negative outcome (default, fraud, abuse) using ML models trained on historical patterns. At scale, it must be interpretable, fair, and legally compliant."}, {"front": "How does risk scoring handle legal and ethical constraints?", "back": "Models cannot use protected attributes (race, gender, religion). Decisions affecting individuals must be explainable. Regular audits check for discriminatory outcomes across demographic groups."}, {"front": "What is the challenge of distribution shift in risk scoring?", "back": "Economic conditions, policy changes, and fraud evolution cause the risk distribution to shift. Continuous monitoring (PSI, KS statistics) detects drift, and models must be retrained with fresh data."}, {"front": "How are risk scores calibrated and thresholded?", "back": "Scores are calibrated (Platt scaling, isotonic regression) to represent true probabilities. Business rules set thresholds for different actions: auto-approve (< 0.3), manual review (0.3-0.7), auto-decline (> 0.7)."}, {"front": "What is the challenge with low-default portfolios in risk scoring?", "back": "For products with very few defaults (e.g., mortgages), there is limited training data. Techniques include transfer learning from related products, synthetic data augmentation, and expert-driven rule overlays."}, {"front": "How does risk scoring provide explainability for adverse decisions?", "back": "SHAP or LIME feature attribution identifies the top factors driving each decision. The system generates human-readable explanations: 'Declined because recent transactions exceeded typical spend by 5x and the device was unrecognized.'"}, {"front": "What monitoring metrics track risk scoring system health?", "back": "Population stability index (PSI) for score distribution drift, characteristic stability for individual feature distributions, default rate by score bucket for calibration, and adverse impact ratio for fairness."}]'></div>
