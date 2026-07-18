---
title: "Real-Time Fraud Detection for Payments Platforms"
tags:
  - ml-system-design
  - trust-safety
  - fraud-detection
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Real-Time Fraud Detection for Payments Platforms

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Risk Scoring](risk-scoring.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Real-time fraud detection scores every payment transaction in under 100ms — before the merchant's terminal times out — and decides whether to approve, flag, or block it. The ML model looks at patterns no human could track: this card is being used in two cities simultaneously, this purchase is 10× the user's usual spend, the device fingerprint matches a known fraud device. The hardest engineering problem is adapting to fraudsters who constantly change their tactics to evade your model.

## Problem Statement

Design a real-time fraud detection system for a payments platform (Stripe, PayPal scale) that scores transactions in under 100ms, handles millions of transactions per day, adapts to evolving fraud patterns, and balances false positives against false negatives with asymmetric costs.

---

## Requirements

### Functional

| Requirement | Description |
|---|---|
| Real-time scoring | Score each transaction in <100ms at p99 |
| Batch fraud review | Nightly batch jobs for deeper analysis and model retraining |
| Adaptive rules | Business-configurable rules layered on top of ML scores |
| Feedback loop | Incorporate chargebacks, manual reviews, and user reports |
| Explainability | Provide reason codes for declined transactions |

### Non-Functional

| Requirement | Target |
|---|---|
| Throughput | 10K–100K transactions/second |
| Latency | <100ms p99 for scoring |
| Availability | 99.99% (fraud system down = revenue lost) |
| Freshness | Features updated within seconds of event |
| Model refresh | Daily retraining minimum, hourly for adversarial patterns |

---

## Fraud Landscape

### Types of Payment Fraud

| Fraud Type | Description | Detection Difficulty |
|---|---|---|
| Card testing | Small charges to validate stolen cards | Medium — velocity patterns |
| Account takeover | Legitimate account used by attacker | Hard — behavioral shift |
| Synthetic identity | Fake identity built from real data | Very hard — no victim to report |
| Friendly fraud | Legitimate user disputes charge | Very hard — looks normal |
| Merchant fraud | Fake merchant processes stolen cards | Hard — network patterns |
| Bust-out fraud | Build credit, then max out and vanish | Very hard — long con |

---

## High-Level Architecture

```mermaid
graph TB
    subgraph "Ingestion Layer"
        TXN[Transaction Event]
        KAFKA[Apache Kafka]
    end

    subgraph "Feature Engine"
        FE[Feature Extractor]
        REDIS[Redis - Hot Features]
        FEAST[Feature Store - Batch Features]
        STREAM[Streaming Features - Flink]
    end

    subgraph "Scoring Pipeline"
        RULES[Rule Engine]
        ML[ML Model Ensemble]
        COMBINE[Score Combiner]
    end

    subgraph "Decision Layer"
        APPROVE[Auto Approve]
        REVIEW[Manual Review Queue]
        DECLINE[Auto Decline]
    end

    subgraph "Feedback & Training"
        CHARGEBACK[Chargeback Signals]
        LABELING[Label Pipeline]
        TRAIN[Model Training]
        MONITOR[Model Monitor]
    end

    TXN --> KAFKA
    KAFKA --> FE
    FE --> REDIS
    FE --> STREAM
    REDIS --> RULES
    REDIS --> ML
    STREAM --> ML
    FEAST --> ML
    RULES --> COMBINE
    ML --> COMBINE
    COMBINE --> APPROVE
    COMBINE --> REVIEW
    COMBINE --> DECLINE
    CHARGEBACK --> LABELING
    LABELING --> TRAIN
    TRAIN --> ML
    ML --> MONITOR

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Feature Engineering

### Transaction Features

| Feature Category | Example Features | Freshness |
|---|---|---|
| Amount | Amount, amount vs. merchant avg, amount percentile | Real-time |
| Merchant | MCC code, merchant risk tier, merchant age | Batch |
| Card | Card age, issuer country, card type | Batch |
| Timing | Hour of day, day of week, time since last txn | Real-time |
| Geographic | Distance from last txn, IP-geo mismatch | Real-time |

### User History Features

| Feature | Description | Window |
|---|---|---|
| Txn count | Number of transactions | 1h, 24h, 7d, 30d |
| Avg amount | Average transaction amount | 30d, 90d |
| Decline rate | Fraction of declined transactions | 30d |
| Chargeback rate | Historical chargeback rate | 90d, 365d |
| Unique merchants | Distinct merchants transacted with | 7d, 30d |
| Unique countries | Distinct countries | 30d |

### Device Fingerprinting

```mermaid
graph LR
    subgraph "Device Signals"
        UA[User Agent]
        SCREEN[Screen Resolution]
        FONTS[Installed Fonts]
        CANVAS[Canvas Fingerprint]
        WEBGL[WebGL Renderer]
        PLUGINS[Browser Plugins]
        TIMEZONE[Timezone]
        LANGUAGE[Browser Language]
    end

    subgraph "Device ID"
        HASH[Composite Hash]
        DEVICE_ID[Device Identifier]
    end

    subgraph "Risk Signals"
        EMU[Emulator Detection]
        ROOT[Rooted/Jailbroken]
        VPN[VPN/Proxy Detection]
        MULTI[Multi-account Device]
    end

    UA --> HASH
    SCREEN --> HASH
    FONTS --> HASH
    CANVAS --> HASH
    HASH --> DEVICE_ID
    DEVICE_ID --> EMU
    DEVICE_ID --> ROOT
    DEVICE_ID --> MULTI

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Network / Graph Features

| Feature | Description |
|---|---|
| Shared card count | Cards shared with other users |
| Shared device count | Devices shared with other users |
| Shared address count | Addresses shared with other users |
| Graph degree | Number of connected entities |
| Community ID | Cluster in fraud graph |
| PageRank score | Centrality in transaction graph |
| Shortest path to known fraud | Hop distance to confirmed fraud node |

---

## Real-Time Scoring Pipeline

### Latency Budget Breakdown

| Stage | Latency Target | Implementation |
|---|---|---|
| Feature lookup | 10ms | Redis pipelining |
| Streaming features | 15ms | Flink windowed aggregation |
| Rule engine | 5ms | Compiled rules, not interpreted |
| ML inference | 15ms | ONNX Runtime, batch of 1 |
| Score combination | 2ms | Simple weighted average |
| Network overhead | 10ms | Co-located services |
| **Total** | **<60ms p99** | **Budget: 100ms** |

### Streaming Feature Computation

```python
# Pseudocode for Flink streaming feature job
class TransactionFeatureJob:
    def process(self, event):
        user_id = event.user_id

        # Update rolling windows
        self.state[user_id].add(event)

        # Compute features
        features = {
            'txn_count_1h': self.state[user_id].count(window='1h'),
            'txn_count_24h': self.state[user_id].count(window='24h'),
            'avg_amount_30d': self.state[user_id].mean('amount', window='30d'),
            'unique_merchants_7d': self.state[user_id].nunique('merchant_id', window='7d'),
            'time_since_last_txn': self.state[user_id].time_since_last(),
            'amount_vs_avg': event.amount / self.state[user_id].mean('amount', window='30d'),
        }

        # Publish to Redis
        redis.hset(f'features:{user_id}', features)
```

---

## Model Architecture

### Ensemble Approach

| Model | Purpose | Latency | Retraining |
|---|---|---|---|
| XGBoost | Primary scorer, tabular features | 5ms | Daily |
| Deep neural network | Sequence patterns, embeddings | 15ms | Daily |
| Graph neural network | Network fraud patterns | 20ms (batch) | Weekly |
| Autoencoder | Anomaly detection, unsupervised | 10ms | Weekly |
| Rule engine | Known patterns, business logic | 2ms | Config-driven |

### Score Combination

```text
final_score = w1 * xgb_score + w2 * dnn_score + w3 * gnn_score + w4 * ae_score

# Thresholds tuned per-action:
# score > 0.95  -> auto decline
# score > 0.70  -> manual review
# score < 0.70  -> auto approve
```

---

## Graph-Based Fraud Detection

### Graph Construction

```mermaid
graph LR
    subgraph "Entity Nodes"
        U[User]
        C[Card]
        D[Device]
        A[Address]
        IP[IP Address]
        M[Merchant]
    end

    subgraph "Edges"
        U -->|uses| C
        U -->|uses| D
        U -->|ships to| A
        U -->|connects from| IP
        U -->|transacts with| M
        C -->|used at| M
    end

    subgraph "GNN Processing"
        EMBED[Node Embeddings]
        AGG[Message Passing]
        PRED[Fraud Prediction]
    end

    U --> EMBED
    C --> EMBED
    D --> EMBED
    EMBED --> AGG
    AGG --> PRED

linkStyle default stroke:#888,stroke-width:1.5px;
```

### GNN Architecture

| Component | Choice | Rationale |
|---|---|---|
| Graph type | Heterogeneous | Multiple node/edge types |
| Message passing | 2-3 layers | Captures 2-3 hop fraud rings |
| Aggregation | Attention-based | Weights important neighbors |
| Training | Inductive | Generalize to new entities |
| Inference | Mini-batch + caching | Meet latency requirements |

### Fraud Ring Detection

```text
Identified patterns:
- Multiple users sharing the same device → synthetic identity ring
- Card testing: same card, many small merchants, rapid succession
- Bust-out: gradual credit increase → sudden max → chargeback
- Money laundering: circular transactions between accounts
```

---

## Handling Imbalanced Data

### The Challenge

Fraud rates are typically 0.01%–0.1% of all transactions. A naive model predicting "legitimate" for everything achieves 99.9%+ accuracy.

### Strategies

| Strategy | Description | Trade-off |
|---|---|---|
| Class weights | Higher weight for fraud class | Simple, may hurt calibration |
| SMOTE | Synthetic oversampling of minority | Can create noisy samples |
| Focal loss | Down-weight easy negatives | Good for hard negatives |
| Stratified sampling | Balanced batches during training | May lose distribution info |
| Cost-sensitive learning | Asymmetric loss function | Best for business alignment |

### Cost-Sensitive Loss

```python
# Different costs for different errors
cost_matrix = {
    'true_positive': 0,           # Caught fraud — good
    'false_positive': -10,        # Blocked legitimate user — bad
    'true_negative': 0,           # Approved legitimate — good
    'false_negative': -100,       # Missed fraud — very bad (chargeback + fees)
}

# Custom loss function
def cost_sensitive_loss(y_true, y_pred):
    fn_cost = 100  # missed fraud
    fp_cost = 10   # false alarm
    weights = y_true * fn_cost + (1 - y_true) * fp_cost
    return weighted_binary_crossentropy(y_true, y_pred, weights)
```

---

## Adaptive Adversaries

### Model Refresh Cadence

| Component | Refresh Frequency | Trigger |
|---|---|---|
| Rules engine | Real-time | Manual + automated |
| Primary ML model | Daily | Scheduled |
| Feature store | Streaming | Event-driven |
| GNN model | Weekly | Scheduled |
| Thresholds | Daily | Auto-tuning |
| Full architecture | Quarterly | Performance review |

### Adversarial Robustness

```mermaid
graph TB
    DETECT[Drift Detection] --> ALERT[Alert on Concept Drift]
    ALERT --> RETRAIN[Trigger Retraining]
    RETRAIN --> SHADOW[Shadow Model Deploy]
    SHADOW --> COMPARE[Compare vs Production]
    COMPARE --> PROMOTE[Promote if Better]
    PROMOTE --> CANARY[Canary Rollout]
    CANARY --> FULL[Full Deployment]
    COMPARE -->|Worse| ROLLBACK["Rollback & Investigate"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Rules + ML Combination

### Layered Approach

| Layer | Purpose | Example |
|---|---|---|
| Hard rules | Block known bad patterns | Block transactions from sanctioned countries |
| ML score | Probabilistic fraud assessment | XGBoost fraud probability |
| Soft rules | Business overrides | Allow VIP users through despite high score |
| Manual review | Human judgment for edge cases | Queue for amounts > $10K with medium score |

### Score Fusion

```text
Decision logic:
1. Apply hard rules → may auto-decline or auto-approve
2. Compute ML score
3. Apply soft rules → may adjust score or override
4. Route based on final score:
   - High confidence fraud → decline
   - High confidence legit → approve
   - Uncertain → manual review queue
```

---

## Interview Tips

### What Interviewers Look For

| Dimension | Strong Answer Includes |
|---|---|
| Latency | Specific numbers, budget breakdown, caching strategy |
| Feature engineering | Real-time vs. batch, feature freshness, feature store |
| Imbalanced data | Cost-sensitive learning, not just "use SMOTE" |
| Adversarial robustness | Model refresh cadence, drift detection, A/B testing |
| Scale | Kafka throughput, Redis sharding, model serving infra |
| Business alignment | Cost matrix, approval rates, revenue impact |

### Common Follow-Up Questions

1. **"How do you handle model staleness?"**

   Discuss feature freshness tiers (real-time, hourly, daily) and model refresh cadence tied to adversary adaptation speed.

2. **"What if your false positive rate is too high?"**

   Cost-sensitive threshold tuning, manual review triage, VIP user exemptions, progressive friction (step-up auth vs. hard decline).

3. **"How do you detect synthetic identity fraud?"**

   Graph features (shared SSN fragments, address clustering), velocity of credit applications, anomaly detection on application patterns.

4. **"How do you evaluate without ground truth?"**

   Chargebacks as delayed labels (30-90 day lag), proxy labels (manual review outcomes), bandit-style exploration.

### Key Metrics to Mention

| Metric | Definition | Target |
|---|---|---|
| Precision | TP / (TP + FP) | >90% (minimize false declines) |
| Recall | TP / (TP + FN) | >80% (catch most fraud) |
| F1 score | Harmonic mean of precision/recall | Business-dependent |
| AUC-PR | Area under precision-recall curve | Better than AUC-ROC for imbalance |
| Dollar recall | Fraud dollars caught / total fraud dollars | >85% |
| False positive rate | FP / (FP + TN) | <0.1% |
| Approval rate | Legitimate txns approved / total legitimate | >99.5% |

---

## Summary

A production fraud detection system requires: (1) multi-tier feature engineering with real-time and batch features, (2) an ensemble of models optimized for cost-sensitive objectives, (3) graph-based detection for organized fraud, (4) continuous adaptation to adversarial drift, and (5) a layered decision system combining rules and ML. The key design tension is between latency (sub-100ms) and feature richness (graph features are expensive). Resolve this with pre-computed graph embeddings cached in Redis, refreshed periodically by a batch GNN job.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is a graph neural network (GNN) valuable for fraud detection beyond traditional feature-based models?", "options": ["GNNs are faster at inference than XGBoost", "GNNs capture network-level patterns like fraud rings where multiple accounts share devices, cards, or addresses, which individual transaction features miss", "GNNs do not require labeled data", "GNNs can replace all other fraud detection models"], "correct": 1, "explanation": "Traditional models score transactions independently using per-transaction features. GNNs operate on the entity graph (users, cards, devices, addresses) and detect structural patterns like synthetic identity rings where multiple users share the same device, or card testing patterns where the same card hits many merchants rapidly."}, {"question": "What is the recommended cost-sensitive loss formulation for fraud detection?", "options": ["Equal weights for false positives and false negatives", "Asymmetric costs where missed fraud (false negative) costs 10x more than blocking a legitimate user (false positive), reflecting the chargeback and fee costs", "Only optimize for precision to minimize false positives", "Use standard cross-entropy without any cost weighting"], "correct": 1, "explanation": "Fraud detection has asymmetric costs: a missed fraud transaction costs $100+ (chargeback fees, lost goods) while blocking a legitimate transaction costs ~$10 (user friction, support costs). Cost-sensitive loss with FN cost = 100 and FP cost = 10 aligns the model with business objectives."}, {"question": "Why are streaming features critical in a real-time fraud detection pipeline?", "options": ["Streaming features are cheaper to compute than batch features", "Features like transaction count in the last hour, time since last transaction, and velocity of spending require real-time event processing via Flink to capture fraud patterns within seconds", "Batch features are always sufficient for fraud detection", "Streaming features only matter for latency, not accuracy"], "correct": 1, "explanation": "Fraud patterns like card testing involve rapid sequences of small transactions within minutes. Batch features computed hourly would miss these entirely. Streaming features via Flink windowed aggregations provide real-time signals (txn_count_1h, time_since_last_txn, amount_vs_avg) that are essential for catching fast-moving fraud."}, {"question": "How should the rule engine and ML model be combined in a production fraud system?", "options": ["Rules should always override ML scores", "Hard rules block known-bad patterns first, ML provides probabilistic scoring, then soft rules apply business overrides, with routing based on the final combined score", "ML should replace all rules", "Rules and ML should run independently without interaction"], "correct": 1, "explanation": "The layered approach starts with hard rules for known patterns (sanctioned countries, velocity limits), applies ML scoring for probabilistic assessment, then applies soft rules for business overrides (VIP exceptions). This combines the precision of rules for known patterns with the generalization of ML for novel fraud."}, {"question": "What is the main challenge in evaluating fraud detection models without ground truth?", "options": ["Fraud detection models cannot be evaluated", "Chargebacks arrive 30-90 days after the transaction creating delayed labels, requiring proxy labels from manual review outcomes and bandit-style exploration for real-time evaluation", "Ground truth is always available in fraud detection", "Evaluation is only needed during model training"], "correct": 1, "explanation": "The definitive label for fraud (chargeback) takes 30-90 days to arrive, making real-time evaluation impossible with ground truth alone. Systems use proxy labels from manual review outcomes, exploration (randomly approving some high-risk transactions to observe outcomes), and monitoring of downstream metrics like chargeback rates."}]'></div>

<div class="flashcard-deck" data-deck-id="fraud-detection-deep-dive" data-cards='[{"front": "What is the latency requirement for real-time fraud detection?", "back": "Every payment transaction must be scored in under 100ms before the merchant's terminal times out. The system must decide approve, flag, or block within that window."}, {"front": "What features are used for payment fraud detection at scale?", "back": "Transaction velocity, device fingerprint, IP geolocation vs. shipping address, amount vs. user history, card BIN analysis, merchant category, time since account creation, and return rate."}, {"front": "How does fraud detection adapt to constantly changing fraudster tactics?", "back": "Adversarial training with newly discovered fraud patterns, online learning for rapid adaptation, randomized challenge questions for suspicious transactions, and feature engineering to stay ahead of evasion."}, {"front": "What is the three-tier fraud detection architecture?", "back": "Layer 1: Rule-based (known fraud patterns, velocity checks, blacklists) in under 10ms. Layer 2: ML model (GBDT or neural network) for nuanced scoring. Layer 3: Graph-based detection for organized fraud rings."}, {"front": "How does graph-based fraud detection identify fraud rings?", "back": "Builds a transaction graph connecting users, devices, IPs, and payment methods. Fraud rings appear as dense subgraphs with shared attributes (same device, same IP, circular payment patterns)."}, {"front": "What is the challenge of imbalanced classes in fraud detection?", "back": "Fraud is extremely rare (0.1-1% of transactions). Models must use techniques like downsampling, class weights, anomaly detection approaches, and cost-sensitive learning to handle the imbalance."}, {"front": "How does fraud detection handle the explore-exploit trade-off?", "back": "Approve borderline transactions with monitoring (exploration to catch novel fraud), use Thompson Sampling for testing new detection rules, and maintain a holdout set of transactions for evaluating detection changes."}]'></div>
