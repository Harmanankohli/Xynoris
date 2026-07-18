---
title: Design a Fraud Detection System
tags:
  - ml-system-design
  - case-studies
  - fraud-detection
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Design a Fraud Detection System

???+ eli5 "🧸 Explain Like I'm 5"
    Fraud detection is a real-time referee checking every transaction in under 100 milliseconds: "Is this a real purchase or is someone using a stolen credit card?" The model sees thousands of signals — is this location unusual for the user? Is the amount atypical? Has this device been flagged before? — and decides approve or flag. The tricky balance: too many false positives block real customers; too many false negatives cost money and trust.

## Problem Statement

Design a real-time fraud detection system for a payments platform processing 10K transactions per second. The system must flag fraudulent transactions with high precision (to avoid blocking legitimate users) while maintaining high recall (to catch most fraud). Decision latency must be under 100ms per transaction.

## Clarifying Questions to Ask

- **Fraud types**: Are we detecting payment fraud (stolen cards), account takeover, synthetic identity fraud, or merchant fraud? Each requires different features and models.
- **Latency vs. accuracy tradeoff**: Is a hard 100ms cutoff acceptable, or can we queue borderline cases for asynchronous review?
- **Cost asymmetry**: What is the cost of a false positive (blocked legitimate transaction, customer frustration) vs. a false negative (fraud loss)? This determines the operating threshold.
- **Data availability**: What features are available at transaction time? Do we have device fingerprinting, behavioral biometrics, or only transaction metadata?
- **Regulatory constraints**: Are there compliance requirements (PCI-DSS, PSD2 SCA) that affect model features or decision flows?

## High-Level Architecture

```mermaid
graph LR
    A[Transaction Event] --> B[Stream Ingestion<br/>Kafka]
    B --> C[Real-Time Feature<br/>Computation - Flink]
    B --> D[Rule Engine<br/>Hard Rules]
    C --> E[Feature Store<br/>Redis]
    E --> F[ML Model Service]
    D --> G[Decision Combiner]
    F --> G
    G --> H{Decision}
    H -->|Allow| I[Approve Transaction]
    H -->|Block| J["Decline & Alert"]
    H -->|Review| K[Queue for Manual Review]
    
    B --> L[Data Lake<br/>S3/HDFS]
    L --> M[Feature Engineering<br/>Spark]
    M --> N[Model Training<br/>GPU Cluster]
    N --> O[Model Registry]
    O --> F
    
    L --> P["Analytics &<br/>Feedback Loop"]
    P --> Q[Label Updates<br/>Chargebacks, Disputes]
    Q --> N

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **binary classification** problem (fraud vs. legitimate) with extreme class imbalance (~0.1-0.5% fraud rate). It is also a real-time scoring problem — each transaction must be scored in <100ms.

We frame it as a two-layer system:
1. **Rule engine**: Hard-coded rules for known fraud patterns (instant, deterministic).
2. **ML model**: Probabilistic scoring for unknown/novel fraud patterns.

### Objective Function

- **Weighted binary cross-entropy**: Weight positive class (fraud) 100-500x higher than negative class to account for imbalance.
- **Cost-sensitive learning**: Define a cost matrix where `cost(FN) = fraud_amount` and `cost(FP) = customer_churn_cost + operational_cost`. Optimize expected cost.
- **Focal loss alternative**: Down-weights easy negatives, focuses training on hard-to-classify borderline cases.

### Evaluation Metrics

| Metric | Why |
|--------|-----|
| Precision @ Recall=0.80 | At 80% fraud capture rate, what % of flagged transactions are actually fraud? |
| AUC-PR (Precision-Recall AUC) | Better than AUC-ROC for imbalanced datasets |
| False Positive Rate | Must stay below 0.1% — blocking 1 in 1000 legitimate transactions is costly |
| Dollar-weighted F1 | Weight each example by transaction amount — catching a $50K fraud is 500x more valuable than catching a $100 one |
| Detection latency | Time from transaction initiation to decision |

## Step 2: Data

### Data Sources

- **Transaction data**: Amount, currency, merchant category code (MCC), merchant ID, payment method (card, bank transfer, wallet), timestamp.
- **User history**: Transaction count, average amount, typical merchants, typical geolocation, account age, device history.
- **Device/session data**: Device fingerprint, IP address, geolocation, session duration, time since last login, browser/OS.
- **Network features**: Is the IP a known VPN/proxy? Is the device associated with multiple accounts? Graph-based features from transaction networks.
- **External signals**: Card BIN database (issuing bank, country), known compromised card lists, merchant risk score.

### Feature Engineering

- **Velocity features** (most predictive): Number of transactions in last 1 hour / 24 hours / 7 days. Total amount in last 1h / 24h / 7d. Number of distinct merchants in last 24h. Number of failed transactions in last 1h.
- **Behavioral deviation features**: Z-score of current transaction amount vs. user's 90-day mean. Distance of current merchant from user's typical geolocation. Whether current MCC is in user's top-5 historical categories.
- **Device/network features**: Device age (first seen), number of accounts on this device, IP reputation score, is_new_device_for_user flag.
- **Graph features**: User-merchant bipartite graph degree, shortest path to known fraud cluster, PageRank in transaction graph.

### Labeling

- **Positive labels**: Confirmed fraud via chargebacks (30-60 day lag), manual review decisions, customer-reported unauthorized transactions.
- **Negative labels**: Transactions that completed without any fraud report within 90 days. Note: some of these are unlabeled fraud (false negatives in the labeling process).
- **Label lag challenge**: Chargebacks arrive 30-120 days after the transaction. Use a model trained on delayed labels, with an auxiliary real-time model using proxy labels (e.g., velocity spikes, device anomalies).

## Step 3: Model

### Model Selection

**Primary model: Gradient-boosted trees (XGBoost/LightGBM)**
- **Why**: Tabular data with mixed feature types is what GBDTs were built for. Fast inference (~1ms per transaction). Robust to missing values. Strong performance with 100-500 features. Neural networks don't beat trees on tabular fraud data — and they're slower to serve.
- **Architecture**: 1,000 trees, max depth 8, with scale_pos_weight set to the inverse class frequency.
- **Training**: 100M+ labeled transactions (last 12 months). Stratified sampling to maintain 1:100 fraud-to-legit ratio in each mini-batch. Retrain weekly.

**Secondary model: Graph Neural Network (GNN)**
- **Purpose**: Capture relational patterns (e.g., fraud rings, shared devices/IPs across accounts).
- **Architecture**: GraphSAGE with 2 layers, 64-d hidden embeddings. Operates on the user-merchant-device-IP heterogeneous graph.
- **Output**: Node-level fraud probability, which becomes an input feature to the primary XGBoost model.
- **Training**: Semi-supervised on the full transaction graph (~1B nodes, 10B edges). Update embeddings daily.

**Tertiary model: Autoencoder for anomaly detection**
- **Purpose**: Catch novel fraud patterns not seen in training data.
- **Architecture**: Encoder (512 → 256 → 64) and decoder (64 → 256 → 512). Trained only on legitimate transactions.
- **Inference**: High reconstruction error = anomalous = potential fraud. Score used as a feature in the primary model.

### Ensemble Strategy

The final fraud score is: `score = 0.6 * XGBoost_score + 0.25 * GNN_score + 0.15 * Autoencoder_anomaly_score`. The rule engine runs in parallel and can independently block transactions regardless of ML score.

## Step 4: Serving & Inference

### Real-Time Flow

```text
Transaction arrives (10K TPS)
  → Kafka ingestion (< 5ms)
  → Parallel:
      → Rule engine evaluation: < 5ms
      → Real-time feature computation (Flink): < 20ms
      → Feature store lookup (Redis): < 5ms
  → ML model scoring (XGBoost ONNX): < 2ms
  → Decision combiner: < 5ms
  → Total latency: < 50ms p99
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| TPS | 10K peak, 5K sustained |
| Decision latency p99 | 100ms (budget: 50ms for ML) |
| Features per transaction | 200+ |
| Feature store (Redis) | 500GB, 20 nodes |
| Kafka throughput | 10K events/sec, 3 partitions per topic |
| Model size (XGBoost) | ~200MB, 1000 trees |
| GNN embeddings | 1B nodes x 64-d, ~25GB |
| Training data | 500M+ labeled transactions |
| Fraud rate | ~0.1-0.5% |
| Manual review queue | ~2% of transactions |

### Infrastructure

- **Stream processing**: Flink cluster for real-time feature computation (velocity counters, rolling aggregations).
- **Feature store**: Redis for real-time features (per-user velocity counters), DynamoDB for historical features.
- **Model serving**: ONNX Runtime on CPU. XGBoost inference is single-digit milliseconds. GNN embeddings precomputed and cached.
- **Rule engine**: Lightweight microservice with hot-reloadable rule definitions. Runs in parallel with ML scoring.
- **Manual review queue**: Transactions with scores between 0.5-0.8 (uncertain) are queued for human review. Reviewers have a 4-hour SLA.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Test set**: Last 30 days of transactions with confirmed labels (chargebacks received).
- **Metrics**: AUC-PR, Precision @ Recall=0.80, dollar-weighted F1.
- **Segment analysis**: Performance by payment method, transaction amount bucket, merchant category, geography.

### A/B Testing

- **Shadow mode**: New model scores all transactions but doesn't affect decisions. Compare scores against production model for 2 weeks.
- **Canary**: Route 5% of traffic to new model for 1 week. Monitor false positive rate, fraud capture rate, and dollar loss.
- **Guardrails**: Auto-rollback if FPR > 0.2% or if fraud loss increases >10% vs. control.

### Feedback Loop

- **Chargeback ingestion**: Daily batch job ingests chargeback data from payment networks. Updates labels for transactions 30-120 days old.
- **Active learning**: Transactions sent to manual review provide labels within hours. Prioritize review of transactions where the model is most uncertain (score 0.4-0.6).
- **Rule tuning**: Fraud analysts write new rules based on observed patterns. Rules are version-controlled and A/B tested before full deployment.

## Step 6: Edge Cases & Scale

### Class Imbalance

- 0.1% fraud rate means 99.9% of training data is negative. Use:
  - SMOTE / ADASYN for synthetic oversampling of fraud cases.
  - Focal loss to focus on hard-to-classify examples.
  - Stratified mini-batches during training.

### Real-Time vs. Delayed Labels

- Chargebacks arrive 30-120 days late. Solution: maintain two models — a "fast" model trained on proxy labels (velocity anomalies, manual review decisions) available in real-time, and a "slow" model trained on confirmed chargeback labels. Ensemble both.

### Adversarial Adaptation

- Fraudsters adapt to detection. Monitor for:
  - Sudden drops in fraud detection rate without corresponding drops in chargeback rate.
  - New device/IP patterns emerging.
  - Velocity features shifting to stay just below thresholds.
- Retrain weekly. Use adversarial training augmentation (generate synthetic fraud patterns).

### Account Takeover (ATO)

- Separate model focused on login/session features: impossible travel detection, new device + high-value transaction, session anomaly scoring.
- Latent features: time between login and first transaction, behavioral biometrics (typing speed, mouse movement if available).

## Common Mistakes

1. **Optimizing AUC-ROC instead of AUC-PR**: With 0.1% fraud rate, a model that simply predicts "legitimate" for everything gets 99.9% accuracy and high AUC-ROC. AUC-PR captures performance on the minority class.
2. **Ignoring label delay**: Training only on confirmed chargebacks means you're always 30-120 days behind. Use proxy labels and active learning to close the gap.
3. **Not monitoring false positives at scale**: Even a 0.1% FPR means 10 blocked legitimate transactions per 10K. At 10K TPS, that's 1 blocked transaction per second — a massive customer experience problem.
4. **Rules without ML, or ML without rules**: Rules catch known patterns fast. ML catches novel patterns. You need both. Rules alone can't adapt; ML alone misses obvious patterns.
5. **Treating all fraud equally**: A $50 fraud and a $50K fraud have different costs. Use dollar-weighted metrics and consider amount-dependent thresholds.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem & Requirements | 10K TPS, 100ms latency, 0.1% fraud rate, extreme imbalance |
| 3-7 min | System Architecture | Kafka + Flink features, rule engine + ML ensemble, decision combiner |
| 7-12 min | Features | Velocity (most predictive), behavioral deviation, device/network, GNN embeddings |
| 12-17 min | Models | XGBoost (primary, fast), GNN (relational patterns), Autoencoder (anomaly) |
| 17-21 min | Serving | ONNX inference <2ms, Redis feature store, parallel rule engine |
| 21-25 min | Training & Labels | Chargeback lag, proxy labels, active learning, weekly retrain |
| 25-30 min | Edge Cases | Class imbalance, adversarial adaptation, ATO, dollar-weighted evaluation |

## Walkthrough

???+ example "Step 1: Requirements"

    Payments platform processes 10K TPS (peak) with decision latency <100ms p99. Fraud rate ~0.1–0.5 % (extreme class imbalance). Cost asymmetry: false positive costs ~$50 (support + churn), false negative costs ~$200–50K (fraud loss). Must detect payment fraud, account takeover, synthetic identity, and merchant fraud. Regulatory requirements demand explainability for blocked transactions. Fraudsters actively adapt — retraining must complete within hours, not days.

??? example "Step 2: Metrics"

    | Metric | Target | Why |
    |--------|--------|-----|
    | Precision @ Recall = 0.80 | > 0.85 | At 80 % fraud capture, minimize false alarms |
    | AUC-PR | > 0.95 | Correct metric for 0.1 % fraud rate |
    | F2-Score | Maximize | Weights recall 2× precision |
    | False Positive Rate | < 0.1 % | Hard constraint |
    | Dollar-weighted F1 | Maximize | $50K fraud ≠ $100 fraud |

    Decision tiers: auto-block (score > 0.95, ~0.05 % volume), review queue (0.70–0.95, ~0.5 %), approve + log (0.30–0.70, ~5 %), auto-approve (< 0.30, ~94.5 %).

??? example "Step 3: Data & Features"

    Three feature layers: **transaction** (amount, MCC, payment method, timestamp), **behavioral** (velocity counters — txn count in 1h/24h/7d, amount z-score vs 90-day mean, distance from last geolocation, device age, is_new_device), and **graph** (shared devices count, merchant chargeback rate, IP reputation, card velocity). 200+ features total. Streaming aggregation via Kafka → Flink; feature store in Redis (500 GB, 20 nodes). Labels come from chargebacks (30–120 day lag) and manual review decisions.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[Transaction] --> B[Rule Engine]
        A --> C[Feature Store]
        C --> D[XGBoost<br/>1000 trees]
        C --> E[GNN<br/>GraphSAGE]
        C --> F[Autoencoder<br/>Anomaly Score]
        B --> G[Decision Combiner]
        D --> G
        E --> G
        F --> G
        G --> H[Score: 0.6*XGB + 0.25*GNN + 0.15*AE]
        H --> I[Threshold Layer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    **Layer 1 — Rule engine:** hard rules for known patterns (stolen card match, velocity >10 in 5min, amount >$10K from new account). Handles ~30 % of transactions with zero ML latency. **Layer 2 — XGBoost primary:** 1000 trees, max_depth=8, scale_pos_weight=1000. Fast (~1ms inference). SHAP values for regulatory explainability. **Layer 3 — GNN secondary:** GraphSAGE 2-layer on 1B-node transaction graph; captures fraud rings. **Layer 4 — Autoencoder tertiary:** trained on legitimate transactions only; high reconstruction error = anomaly. Weighted ensemble: 0.6 × XGB + 0.25 × GNN + 0.15 × AE.

??? example "Step 5: Serving & Monitoring"

    Pipeline: Kafka ingestion (<5ms) → Flink real-time features (<20ms) → Redis lookup (<5ms) → rule engine (<5ms) → XGBoost ONNX (<2ms) → decision combiner (<5ms) → total <50ms p99. GNN embeddings precomputed daily. **Monitoring:** fraud catch rate (alert if drop >5 % WoW), FPR (alert if >0.15 %), review queue volume (alert if spike >2× baseline), feature drift (PSI >0.2), latency (p99 >50ms). **Adversarial monitoring:** track fraud pattern shifts by type/geography/merchant. Shadow mode deployment → 5 % canary → full rollout with auto-rollback guards.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is AUC-PR preferred over AUC-ROC for evaluating a fraud detection model with a 0.1% fraud rate?", "options": ["AUC-PR is always higher than AUC-ROC, making the model look better", "AUC-ROC can be misleadingly high for imbalanced datasets since a trivial model predicting all-negative achieves 99.9% accuracy; AUC-PR focuses on performance on the minority positive class", "AUC-PR is faster to compute than AUC-ROC", "AUC-ROC does not support multi-class classification"], "correct": 1, "explanation": "With 0.1% fraud rate, a model that always predicts legitimate gets 99.9% accuracy and a high AUC-ROC. AUC-PR evaluates precision and recall tradeoffs on the rare positive class, making it a far more informative metric for imbalanced problems."}, {"question": "What is the purpose of maintaining two models — a fast model on proxy labels and a slow model on confirmed chargeback labels?", "options": ["Chargebacks arrive 30-120 days after a transaction, so proxy labels (velocity anomalies, manual review decisions) provide real-time signal while confirmed labels improve accuracy over time", "The fast model handles real-time inference while the slow model handles batch scoring", "The fast model is more accurate but slower to deploy", "The slow model is used only for offline evaluation and never for serving"], "correct": 0, "explanation": "The fundamental challenge in fraud detection is label delay: confirmed fraud labels (chargebacks) arrive 30-120 days later. A fast model trained on proxy signals like velocity spikes and manual review outcomes can detect fraud in real-time, while the slow model trained on confirmed chargebacks provides ground-truth accuracy."}, {"question": "Why is the GNN model used as a secondary model feeding into XGBoost rather than as the primary fraud scorer?", "options": ["GNNs are too slow for real-time inference on the full transaction graph", "GNNs only work for image data, not tabular data", "GNN embeddings capture relational patterns (fraud rings, shared devices) that are complementary to per-transaction features, but the GNN output alone lacks transaction-level context", "XGBoost cannot accept embedding features as input"], "correct": 2, "explanation": "The GNN operates on the user-merchant-device-IP graph and produces node-level embeddings capturing relational fraud patterns. These embeddings are then used as additional input features to XGBoost, which combines them with per-transaction features (velocity, behavioral deviation) for the final scoring decision."}, {"question": "In the ensemble strategy, why is XGBoost weighted at 0.6 while the GNN and autoencoder get 0.25 and 0.15 respectively?", "options": ["XGBoost is the slowest model so it needs more weight to justify the latency", "XGBoost directly processes the most predictive per-transaction features (velocity, behavioral deviation) and has the fastest inference (~1ms), making it the most reliable primary scorer", "The weights are arbitrary and chosen randomly", "The autoencoder is the most accurate model but is weighted lowest to reduce cost"], "correct": 1, "explanation": "XGBoost directly handles the most informative tabular features (velocity counters, behavioral deviations, device signals) and provides the strongest standalone performance with extremely fast inference. The GNN and autoencoder capture complementary signals (relational patterns and anomaly detection) that improve the ensemble but are less reliable as standalone scorers."}, {"question": "What is the key risk of not using dollar-weighted evaluation metrics in fraud detection?", "options": ["The model will have higher latency", "The model treats a $50 fraud and a $50K fraud as equally important, potentially missing high-value fraud in favor of catching many small fraudulent transactions", "The model will have higher false positive rates", "The model cannot handle multiple currencies"], "correct": 1, "explanation": "Without dollar-weighted metrics, the model optimizes equally for all fraud regardless of financial impact. Catching one $50K fraud is 500x more valuable than catching a $100 fraud. Dollar-weighted F1 and amount-dependent thresholds ensure the system prioritizes high-impact fraud cases."}]'></div>
