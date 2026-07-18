---
title: "30-Min Walkthrough: Real-Time Fraud Detection"
tags:
  - ml-system-design
  - mock-interviews
  - fraud-detection
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# 30-Min Walkthrough: Real-Time Fraud Detection

A timed, minute-by-minute script simulating a real 30-minute ML system design interview for a real-time fraud detection system at a payments platform.

???+ eli5 "🧸 Explain Like I'm 5"
    This walkthrough shows what a polished 30-minute fraud detection design interview looks like. Fraud detection is a great practice problem because the constraints are unusually tight — under 100ms, less than 0.1% false positives, against adversaries who actively try to beat your model — and it forces you to think clearly about precision-recall trade-offs and real-time feature engineering under time pressure.

## Scenario

> **Company**: A payments platform processing 500M+ transactions/day across cards, bank transfers, and digital wallets.
> **Ask**: Design a real-time fraud detection system that scores every transaction and blocks or flags suspicious activity.
> **Constraints**: P99 latency < 100ms per transaction, very low false positive rate (< 0.1%), high recall on fraud (> 90%), must handle adversarial fraudsters who adapt over time.

---

## Format Overview

| Phase | Time | Focus |
|-------|------|-------|
| Clarification | 0–3 min | Fraud types, cost asymmetry, regulatory constraints |
| Metrics | 3–8 min | Precision/recall tradeoff, tiered decision framework |
| Data & Features | 8–15 min | Transaction, behavioral, graph features; real-time computation |
| Model | 15–22 min | Rules + ML ensemble, handling class imbalance, interpretability |
| Serving | 22–27 min | Real-time pipeline, latency budget, fallback |
| Evaluation | 27–30 min | Adversarial monitoring, feedback loops, human review |

---

## Minute-by-Minute Script

### Phase 1: Problem Clarification (Minutes 0–3)

**Interviewer Prompt**:

> "Design a real-time fraud detection system for our payments platform. Every transaction needs to be scored and either approved, flagged for review, or blocked."

**Good Candidate Response**:

Let me clarify the problem before diving in:

1. **Fraud types**: What kinds of fraud are most common? I'd expect account takeover, card testing, synthetic identity fraud, and friendly fraud. Do we need to handle all of these or focus on a subset?
2. **Cost asymmetry**: What's the relative cost of a false positive (blocking a legitimate transaction) vs a false negative (letting fraud through)? I'd guess false positives are very costly — they cause customer frustration and support tickets.
3. **Scale**: 500M transactions/day is ~5,800 TPS. Is that peak or average? What's the peak multiplier?
4. **Latency**: You mentioned real-time — I'll assume < 100ms for the scoring decision. Is that from the payment network's perspective?
5. **Regulatory**: Are there regulatory requirements for explainability? PCI-DSS compliance? Regional differences in fraud patterns?
6. **Decision tiers**: Should the system be binary (approve/block), or do we have a review queue for borderline cases?

**Average Candidate Response**:

We need to detect fraud in real-time. I'd build an anomaly detection model that flags transactions that look unusual compared to the user's normal behavior. We could use an autoencoder or isolation forest.

**What's Wrong**: Doesn't ask about fraud types, cost asymmetry, or decision tiers. Jumps to a specific model technique without understanding the problem.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "False positives cost us ~$50 per incident in support costs. Fraud losses average $200 per incident." | This means we should optimize for high recall (catch >90% of fraud) while keeping precision high enough that <0.1% of legitimate transactions are blocked. The tiered approach helps — flag borderline cases for human review instead of auto-blocking. |
| "Fraudsters adapt within days of our model updates." | This is an adversarial problem. We need rapid model retraining (daily or more frequent), adversarial feature design, and monitoring for sudden shifts in fraud patterns that indicate adaptation. |
| "We need to explain blocking decisions to regulators." | This rules out pure black-box models as the sole decision-maker. We need interpretable models (gradient boosting with SHAP) or a hybrid: interpretable model makes the decision, complex model provides supplementary signals. |

---

### Phase 2: Metrics (Minutes 3–8)

**Interviewer Prompt**:

> "Good questions. Assume all fraud types, 3x peak multiplier, < 100ms latency, and yes we need explainability. How would you set up metrics?"

**Good Candidate Response**:

This is an imbalanced classification problem — fraud is ~0.1% of transactions. Standard accuracy is meaningless (a model that predicts "not fraud" for everything gets 99.9% accuracy).

**Model Metrics**:

| Metric | Target | Why |
|--------|--------|-----|
| **Precision@Recall=0.90** | > 0.85 | At 90% recall, how many false alarms? |
| **AUC-PR** | > 0.95 | Area under precision-recall curve — better than AUC-ROC for imbalanced data |
| **F2-Score** | Maximize | Weight recall higher than precision (beta=2) because false negatives are more costly |
| **False Positive Rate** | < 0.1% | Hard constraint — can't block legitimate transactions |

**Decision Framework** — Not binary, but tiered:

```text
Score Range    Decision          Volume
─────────────────────────────────────────
> 0.95         Auto-block        ~0.05%
0.70 - 0.95    Review queue      ~0.5%
0.30 - 0.70    Approve + log     ~5%
< 0.30         Auto-approve      ~94.5%
```

**Business Metrics**:

| Metric | Purpose |
|--------|---------|
| Fraud loss rate ($) | Total fraud losses / total transaction volume |
| Customer complaint rate | Legitimate transactions blocked |
| Review queue volume | Operational cost of human reviewers |
| Time-to-detection | How quickly do we catch new fraud patterns? |
| Model adaptation speed | Days to retrain after fraud pattern shift |

**Average Candidate Response**:

We'd use precision and recall. We want high precision so we don't block legitimate users, and high recall so we catch most fraud. Maybe an F1 score to balance both.

**What's Wrong**: Mentions precision/recall but doesn't discuss the tradeoff in business terms. Doesn't mention AUC-PR (the right metric for imbalanced data). No tiered decision framework.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "Why AUC-PR instead of AUC-ROC?" | With 0.1% fraud rate, even a random model gets AUC-ROC > 0.99. AUC-PR is sensitive to class imbalance — it focuses on how well the model does on the minority class (fraud). |
| "How do you set the decision thresholds?" | Calibrate against business costs. At threshold T, the expected cost is: FPR(T) × $50 × N_legitimate + FNR(T) × $200 × N_fraud. Minimize this. Thresholds should be re-optimized as fraud rates and costs change. |
| "What about the review queue?" | It's a buffer for uncertainty. Human reviewers label these transactions, creating high-quality training data. The review rate should be monitored — if it spikes, the model may be degrading or a new fraud pattern has emerged. |

---

### Phase 3: Data & Features (Minutes 8–15)

**Interviewer Prompt**:

> "Good metric framework. Now let's talk about data and features."

**Good Candidate Response**:

**Data Sources**:

| Source | Signals | Freshness |
|--------|---------|-----------|
| Transaction stream | Amount, merchant, time, payment method, device fingerprint | Real-time |
| User profile | Account age, verified status, historical spending patterns | Daily batch |
| Device/session | IP, device fingerprint, geolocation, session behavior | Real-time |
| Merchant data | Merchant category, risk score, age, chargeback rate | Daily batch |
| External signals | BIN database, stolen card lists, device reputation | Near-real-time |

**Feature Engineering** — Three categories:

**1. Transaction Features (per-transaction)**:
```text
- amount_log: log(transaction_amount)
- merchant_category: one-hot encoded
- is_international: currency mismatch between user and merchant
- is_recurring: subscription vs one-time
- time_since_last_transaction: seconds since user's previous transaction
```

**2. Behavioral Features (user-level, real-time aggregated)**:
```text
- txn_count_1h: transactions in last 1 hour
- txn_count_24h: transactions in last 24 hours
- unique_merchants_24h: distinct merchants in last 24 hours
- amount_mean_7d: average transaction amount over 7 days
- amount_std_7d: standard deviation of amount over 7 days
- amount_zscore: (current_amount - mean_7d) / std_7d
- distance_from_last_txn: geolocation distance from previous transaction
- device_age: days since this device was first seen
- is_new_device: device first seen in last 24 hours
```

**3. Graph Features (network-level)**:
```text
- shared_devices_with_other_accounts: how many accounts use this device?
- merchant_chargeback_rate: historical fraud rate at this merchant
- card_velocity: how many transactions on this card in last hour
- ip_reputation_score: historical fraud rate from this IP range
```

**Real-time Feature Computation**:
- **Streaming aggregation**: Kafka → Flink for real-time rolling aggregations (counts, sums, averages over time windows)
- **Feature store**: Redis for sub-millisecond feature reads during scoring
- **Feature freshness**: Behavioral features updated on every transaction (streaming), user profile features updated daily (batch)

**Average Candidate Response**:

We'd use features like the transaction amount, merchant category, and whether it's an international transaction. We'd also look at the user's spending history.

**What's Wrong**: Only lists basic transaction features. No behavioral or graph features. No discussion of real-time feature computation or feature store.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you compute behavioral features in real-time?" | Streaming aggregation with Flink. Maintain a sliding window counter for each user. When a new transaction arrives, increment the counter and compute derived features (z-score, velocity). Store results in Redis with TTL matching the window. |
| "What about adversarial feature design?" | Features that are hard for fraudsters to fake: device fingerprint consistency over time, behavioral biometrics (typing patterns, swipe velocity), account age, verified identity status. Easy-to-spoof features (IP, email domain) are less reliable. |
| "How do you handle feature drift?" | Monitor feature distributions daily. If the distribution of a key feature (e.g., average transaction amount) shifts significantly, investigate whether it's a real change in user behavior or a new fraud pattern. Retrain the model if drift is confirmed. |

---

### Phase 4: Model Architecture (Minutes 15–22)

**Interviewer Prompt**:

> "Good feature engineering. Walk me through your model architecture."

**Good Candidate Response**:

I'd use a **layered approach** — rules engine + ML model — rather than a single model.

**Layer 1: Rules Engine (Fast Path)**:

```text
Hard rules (auto-block):
  - Stolen card list match
  - Velocity: > 10 transactions in 5 minutes
  - Amount: > $10,000 from new account (< 7 days old)
  - Device: known fraudulent device fingerprint

Hard rules (auto-approve):
  - Trusted user (account > 2 years, zero fraud history)
  - Recurring transaction to known merchant
```

Rules handle ~30% of transactions with zero ML latency. They also handle known fraud patterns immediately without waiting for model retraining.

**Layer 2: ML Model (Core Scoring)**:

**Model Choice**: Gradient Boosted Trees (XGBoost/LightGBM)

| Factor | Why GBT Over Deep Learning |
|--------|---------------------------|
| **Tabular data** | GBTs dominate on structured/tabular data |
| **Interpretability** | SHAP values provide feature-level explanations for regulators |
| **Training speed** | Retrain in minutes, not hours — critical for adversarial adaptation |
| **Feature interactions** | Automatically captures feature interactions without manual engineering |
| **Robustness** | Less sensitive to feature scaling and missing values |

```text
Model Pipeline:
  Input: ~80 features (transaction + behavioral + graph)
  → LightGBM (1000 trees, max_depth=8, learning_rate=0.05)
  → Output: P(fraud) ∈ [0, 1]
  → Calibration: Platt scaling to ensure P(fraud) is well-calibrated
  → Decision: threshold from cost-optimization framework
```

**Handling Class Imbalance**:
- **Class weights**: weight fraud samples 1000x higher (reflecting 0.1% base rate)
- **Focal loss**: downweight easy negatives, focus on hard examples
- **SMOTE**: synthetic oversampling of fraud cases in training (use carefully — can overfit)
- **Stratified sampling**: ensure each mini-batch has representative fraud rate

**Ensemble for Robustness**:
- Primary: LightGBM on all features
- Secondary: rule-based model on graph features (catches network-level fraud)
- Combine: weighted average, where weights are tuned on the review queue data

**Average Candidate Response**:

I'd use a deep learning model — maybe an LSTM to process the sequence of transactions. We'd train it on historical transactions and it would output a fraud probability.

**What's Wrong**: LSTMs are overkill for tabular data. No discussion of interpretability (regulators need explanations). No mention of class imbalance handling. Doesn't consider training speed for adversarial adaptation.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "Why not deep learning?" | For tabular data, gradient boosting consistently outperforms deep learning. Deep learning shines on unstructured data (text, images). Also, GBTs train in minutes — critical when fraudsters adapt and we need to retrain daily. An LSTM would take hours to train and is harder to explain to regulators. |
| "How do you explain a blocking decision?" | Use SHAP values: for each transaction, compute the contribution of each feature to the fraud score. Top features might be: "new device" (+0.15), "amount 3x above average" (+0.12), "international transaction" (+0.08). Present these as human-readable reasons. |
| "How often do you retrain?" | Daily for the full model. For emerging fraud patterns, use online learning (update model weights on new labeled data within hours). Rules engine can be updated immediately when a new pattern is identified. |

---

### Phase 5: Serving (Minutes 22–27)

**Interviewer Prompt**:

> "Good model design. How does this run in production at 5,800 TPS?"

**Good Candidate Response**:

**Real-time Scoring Pipeline**:

```text
Payment Gateway
  → Transaction Enrichment Service
    → Fetch user features from Redis (~2ms)
    → Fetch merchant features from Redis (~1ms)
    → Compute real-time features (velocity, z-score) (~3ms)
  → Rules Engine (~1ms)
    → Auto-block / Auto-approve if rule matches
    → Pass remaining to ML model
  → ML Model Inference (~5ms)
    → LightGBM prediction
    → SHAP value computation (for flagged transactions)
  → Decision Engine (~1ms)
    → Apply thresholds from cost-optimization
    → Route to: approve / review / block
  → Response to Payment Gateway
Total: ~13ms (well within 100ms budget)
```

**Latency Budget Breakdown**:

| Component | Latency | Notes |
|-----------|---------|-------|
| Feature fetch (Redis) | 3ms | Multi-get pipeline for parallel reads |
| Real-time feature computation | 3ms | Pre-aggregated in Flink, just lookups |
| Rules engine | 1ms | Compiled rules, no ML |
| ML inference | 5ms | Single LightGBM forward pass |
| SHAP computation | 5ms | Only for review-queue candidates |
| Decision logic | 1ms | Simple thresholding |
| **Total** | **13–18ms** | **Well under 100ms budget** |

**Reliability & Fallback**:

| Failure | Mitigation |
|---------|------------|
| ML model service down | Fall back to rules engine only (degraded but functional) |
| Redis feature store down | Use cached features (slightly stale) or default values |
| Flink streaming lag | Use batch-computed features as fallback |
| Model gives extreme scores | Calibrate outputs, clip to [0, 0.99] to avoid overconfidence |

**Average Candidate Response**:

We'd deploy the model using a REST API and put a load balancer in front. Each transaction gets scored by the model and we return approve or block.

**What's Wrong**: No latency budget. No fallback strategy. Doesn't discuss the pipeline stages or how features are fetched in real-time.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "What if the model service has a 500ms spike?" | Circuit breaker: if latency exceeds 50ms, bypass the ML model and use the rules engine. After 30 seconds, retry with 10% of traffic to check recovery. This prevents the fraud system from becoming a bottleneck in the payment flow. |
| "How do you handle a new fraud pattern that the model hasn't seen?" | Three mechanisms: (1) rules engine can be updated within minutes, (2) online learning updates the model within hours, (3) the review queue catches borderline cases and generates labeled training data for the next retraining cycle. |
| "How do you deploy a new model version safely?" | Shadow mode first: new model scores transactions but doesn't make decisions. Compare its decisions against the production model. If it performs better on the review queue labels, promote to 5% traffic, then 20%, then 100%. |

---

### Phase 6: Evaluation & Monitoring (Minutes 27–30)

**Interviewer Prompt**:

> "Almost done. How would you evaluate and monitor this system?"

**Good Candidate Response**:

**Offline Evaluation**:

- **Temporal split**: Train on months 1-5, test on month 6. Never use random splits — fraud patterns are temporal.
- **Replay evaluation**: For each test transaction, score with the model and compare against the actual outcome.
- **Cost-based evaluation**: Compute total expected cost (false positives × $50 + false negatives × $200) and optimize thresholds.

**Online Evaluation**:

- **Champion/challenger**: Run new model alongside production model. Compare on the review queue (borderline cases where we have human labels).
- **A/B testing on the review queue**: Split review queue between old and new model. Measure fraud catch rate on the subset that gets labeled by reviewers.
- **Holdout group**: For 1% of transactions, don't apply any fraud rules (with appropriate risk controls). This gives unbiased estimates of fraud rate.

**Production Monitoring**:

| Monitor | What to Track | Alert Threshold |
|---------|---------------|-----------------|
| Fraud catch rate | % of confirmed fraud caught by the model | Drop > 5% week-over-week |
| False positive rate | % of legitimate transactions blocked | > 0.15% |
| Review queue volume | Transactions sent to human review | Spike > 2x baseline |
| Score distribution | Distribution of P(fraud) scores | Significant shift from baseline |
| Feature drift | PSI of key features | PSI > 0.2 for any feature |
| Latency | P50, P95, P99 of scoring pipeline | P99 > 50ms |
| Rules hit rate | % of transactions caught by rules | Sudden drop may indicate rule bypass |

**Adversarial Monitoring**:
- Track fraud patterns by type (card testing, account takeover, etc.)
- Monitor for sudden shifts in fraud distribution (indicates fraudsters adapting)
- Compare fraud rates across merchant categories, geographies, and transaction types
- Alert if a new merchant or geography suddenly has high fraud rates

**Average Candidate Response**:

We'd track precision and recall daily. If recall drops, we retrain the model. We'd also have a dashboard showing fraud rates.

**What's Wrong**: No adversarial monitoring. No discussion of temporal evaluation, cost-based thresholds, or champion/challenger testing.

---

## Common Mistakes

1. **Using accuracy as a metric**: With 0.1% fraud rate, a model that predicts "not fraud" for everything gets 99.9% accuracy. This is the #1 red flag.

2. **Ignoring class imbalance**: Standard cross-entropy loss will be dominated by the 99.9% non-fraud examples. Must use class weights, focal loss, or sampling strategies.

3. **Proposing deep learning for tabular data**: Gradient boosting consistently outperforms deep learning on structured tabular data. Deep learning is for images, text, and sequences.

4. **Not discussing interpretability**: Regulators require explanations for blocking decisions. SHAP values or LIME are table stakes.

5. **No rules engine**: Rules handle known patterns instantly and serve as a fallback when the ML model is down. They also handle the cold-start problem for new fraud patterns.

6. **Ignoring the adversarial nature**: Fraudsters adapt. A model trained on last month's fraud will miss this month's new patterns. Daily retraining and online learning are essential.

7. **No latency budget breakdown**: Just saying "real-time" isn't enough. Break down the 100ms into feature fetch, rules, model inference, and decision logic.

8. **Binary decisions only**: Approve/block is too aggressive. A review queue for borderline cases reduces false positives and generates training data.

9. **Random train/test split**: Fraud patterns are temporal. A random split lets the model "cheat" by seeing future fraud patterns in training.

10. **No monitoring for fraud pattern shifts**: If fraud suddenly spikes in a new geography or merchant category, the model may be blind to it. Monitor fraud distribution, not just aggregate metrics.

---

## Scoring Rubric

### Strong Hire

- [ ] Asks precise questions about fraud types, cost asymmetry, regulatory requirements, and decision tiers
- [ ] Defines metrics appropriate for imbalanced classification (AUC-PR, F2) with a tiered decision framework
- [ ] Designs features across three layers: transaction, behavioral (real-time aggregated), and graph
- [ ] Proposes rules + ML hybrid with justification for gradient boosting over deep learning
- [ ] Breaks down latency budget with fallback mechanisms for each component failure
- [ ] Discusses adversarial monitoring, daily retraining, and champion/challenger evaluation
- [ ] Addresses interpretability requirements (SHAP values) for regulatory compliance
- [ ] Communicates clearly under time pressure and adapts to interviewer feedback

### Hire

- [ ] Asks some questions but misses the cost asymmetry or adversarial nature
- [ ] Defines precision/recall but doesn't discuss the tradeoff in business terms or use AUC-PR
- [ ] Discusses features with some depth but misses graph features or real-time computation
- [ ] Proposes a reasonable model but doesn't fully justify the choice or discuss interpretability
- [ ] Discusses serving at a high level but lacks latency breakdown or detailed fallback
- [ ] Mentions monitoring but doesn't discuss adversarial aspects or temporal evaluation
- [ ] Shows solid understanding with minor gaps in production thinking

### No Hire

- [ ] Jumps to a model without asking any clarifying questions
- [ ] Uses accuracy as a primary metric or doesn't discuss class imbalance
- [ ] Only lists basic transaction features without behavioral or graph features
- [ ] Proposes deep learning without justification, ignores interpretability
- [ ] No discussion of serving infrastructure, latency, or fallback
- [ ] No monitoring plan or only mentions precision/recall dashboards
- [ ] Shows fundamental gaps in understanding fraud detection challenges

---

## Key Takeaways

1. **AUC-PR, not AUC-ROC**: For imbalanced classification, AUC-ROC is misleading. AUC-PR focuses on the minority class that matters.

2. **Rules + ML, not ML alone**: Rules handle known patterns instantly and serve as a fallback. ML handles the long tail of novel patterns. They're complementary.

3. **Interpretability is non-negotiable**: Regulators require explanations for blocking decisions. SHAP values provide feature-level explanations from gradient boosting models.

4. **Adversarial monitoring is essential**: Fraudsters adapt. Monitor for shifts in fraud patterns, not just aggregate metrics. Daily retraining is the minimum.

5. **Tiered decisions reduce cost**: Instead of binary approve/block, use auto-approve, review queue, and auto-block. The review queue generates high-quality training data.

6. **Latency is a pipeline budget**: Break down the 100ms into feature fetch, rules, model inference, and decision logic. Each component needs its own fallback.

7. **Temporal evaluation only**: Fraud patterns are temporal. Never use random train/test splits — always split by time to avoid data leakage.

## Walkthrough

???+ example "Step 1: Requirements"

    Payments platform processing 500M+ transactions/day (~5,800 TPS) with 3× peak multiplier. P99 latency <100ms. Fraud rate ~0.1 %, false positive rate <0.1 %. Must handle adversarial fraudsters who adapt within days. Regulatory requirement for explainability — pure black-box models ruled out. Decision tiers: auto-block, review queue, approve+log, auto-approve. Cost asymmetry: FP ~$50, FN ~$200.

??? example "Step 2: Metrics"

    Primary: Precision@Recall=0.90 (target >0.85), AUC-PR (>0.95), F2-Score (recall weighted 2×). Hard constraint: FPR <0.1 %. Decision framework: score >0.95 auto-block (~0.05 % volume), 0.70–0.95 review queue (~0.5 %), 0.30–0.70 approve+log (~5 %), <0.30 auto-approve (~94.5 %). Business metrics: fraud loss rate ($), customer complaint rate, review queue volume, time-to-detection, model adaptation speed (days).

??? example "Step 3: Data & Features"

    Three feature categories: **transaction** (amount_log, merchant_category, is_international, is_recurring, time_since_last_txn), **behavioral** (txn_count_1h/24h, unique_merchants_24h, amount_zscore vs 90d mean, distance_from_last_txn, device_age, is_new_device), **graph** (shared_devices_with_other_accounts, merchant_chargeback_rate, card_velocity, ip_reputation_score). ~80 features total. Streaming aggregation via Kafka → Flink; Redis feature store for sub-ms reads. Labels from chargebacks (30–120 day lag) and manual review.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[Transaction] --> B[Rule Engine<br/>Hard Rules]
        A --> C[Feature Store]
        C --> D[LightGBM<br/>1000 trees]
        C --> E[Graph Features<br/>Secondary Model]
        B --> F[Decision Combiner]
        D --> F
        E --> F
        F --> G[Weighted Score<br/>0.7*LightGBM + 0.3*Graph]
        G --> H[Threshold Layer]
        H --> I{Auto-Block}
        H --> J{Review Queue}
        H --> K{Auto-Approve}

linkStyle default stroke:#888,stroke-width:1.5px;
```

    **Layer 1 — Rules engine:** auto-block on stolen card match, velocity >10 in 5min, amount >$10K from new account, known fraudulent device; auto-approve for trusted users (account >2yr, zero fraud history). Handles ~30 % of transactions with zero ML latency. **Layer 2 — LightGBM:** 1000 trees, max_depth=8, learning_rate=0.05. Scale_pos_weight=1000 for class imbalance. SHAP values for regulatory explainability (top features: new device +0.15, amount 3× above avg +0.12, international +0.08). **Handling imbalance:** class weights (1000×), focal loss, SMOTE (carefully — risk of overfit), stratified mini-batches. Daily retrain; online learning for emerging patterns within hours.

??? example "Step 5: Serving & Monitoring"

    Pipeline: payment gateway → transaction enrichment (Redis user/merchant fetches ~3ms + real-time feature computation ~3ms) → rules engine (~1ms) → LightGBM ONNX inference (~5ms) → SHAP computation for flagged transactions (~5ms) → decision logic (~1ms) → total ~13–18ms (well within 100ms budget). **Fallback:** ML down → rules engine only; Redis down → cached features or defaults; Flink lag → batch-computed features. Circuit breaker: if latency >50ms, bypass ML model for 30s then retry. **Monitoring:** fraud catch rate (WoW drop >5 % alert), FPR (>0.15 % alert), review queue volume (spike >2× baseline), feature drift (PSI >0.2), latency (p99 >50ms). Adversarial monitoring by fraud type/geography/merchant. Shadow mode → 5 % canary → 100 % rollout with automated rollback.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is AUC-ROC misleading for fraud detection and what should be used instead?", "options": ["AUC-ROC is too expensive to compute", "With 0.1% fraud rate, even a random model gets AUC-ROC > 0.99 — AUC-PR focuses on the minority class that actually matters", "AUC-ROC requires too much data", "AUC-PR is always better than AUC-ROC"], "correct": 1, "explanation": "With 0.1% fraud rate, a model predicting \\\"not fraud\\\" for everything gets 99.9% accuracy and high AUC-ROC. AUC-PR (precision-recall) is sensitive to class imbalance — it focuses on how well the model identifies the rare fraud cases that matter most."}, {"question": "Why use gradient boosted trees (XGBoost/LightGBM) over deep learning for fraud detection?", "options": ["Deep learning is always better", "GBTs dominate on structured tabular data, provide SHAP interpretability for regulators, train in minutes for rapid adversarial adaptation, and handle missing values robustly", "GBTs are cheaper to deploy", "Deep learning can&#39;t handle fraud data"], "correct": 1, "explanation": "For tabular fraud data, GBTs consistently outperform deep learning. They provide SHAP values for regulatory explainability, train in minutes (critical when fraudsters adapt and you need daily retraining), automatically capture feature interactions, and are robust to missing values."}, {"question": "What is the tiered decision framework for fraud detection and why not just approve/block?", "options": ["Only approve/block is needed", "Auto-block (score > 0.95), review queue (0.70-0.95), approve+log (0.30-0.70), auto-approve (< 0.30) — the review queue reduces false positives and generates high-quality training data", "All transactions should be reviewed by humans", "All transactions should be auto-approved"], "correct": 1, "explanation": "Binary approve/block is too aggressive — false positives cost $50 in support costs. The review queue for borderline cases reduces false positives, generates high-quality labeled data from human reviewers, and catches cases where the model is uncertain."}, {"question": "What latency budget breakdown achieves sub-100ms fraud scoring?", "options": ["100ms for model inference alone", "3ms feature fetch (Redis), 3ms real-time computation (Flink), 1ms rules engine, 5ms ML inference (LightGBM), 1ms decision logic = ~13ms total", "50ms for database, 50ms for model", "100ms for each component"], "correct": 1, "explanation": "The pipeline is highly optimized: Redis multi-get for features (~3ms), pre-aggregated streaming features (~3ms), compiled rules engine (~1ms), single LightGBM forward pass (~5ms), simple thresholding (~1ms). Total ~13ms, well within 100ms budget, leaving room for SHAP computation on flagged transactions."}, {"question": "Why is adversarial monitoring essential for fraud detection systems?", "options": ["It&#39;s not essential — monitoring accuracy is sufficient", "Fraudsters adapt within days — monitor for shifts in fraud patterns by type, geography, and merchant category, not just aggregate metrics", "Adversarial monitoring is too expensive", "Fraud patterns never change"], "correct": 1, "explanation": "Fraud is adversarial — attackers adapt to model updates within days. Monitoring aggregate metrics misses pattern shifts. Track fraud rates by type (card testing, account takeover), geography, and merchant category. Sudden shifts indicate adaptation and trigger model retraining."}]'></div>

<div class="flashcard-deck" data-deck-id="30-min-fraud-detection" data-cards='[{"front": "Why is AUC-ROC misleading for fraud detection and what should be used instead?", "back": "With 0.1% fraud rate, even a random model gets AUC-ROC above 0.99 \u2014 AUC-PR focuses on the minority class that matters."}, {"front": "Why use gradient boosted trees over deep learning for fraud detection?", "back": "GBTs dominate on tabular data, provide SHAP interpretability for regulators, train in minutes for adversarial adaptation, and handle missing values robustly."}, {"front": "What is the tiered decision framework for fraud detection?", "back": "Auto-block above 0.95 score, review queue at 0.70-0.95, approve+log at 0.30-0.70, auto-approve below 0.30."}, {"front": "What is the layered approach to fraud detection model architecture?", "back": "Layer 1: rules engine for known patterns (auto-block/auto-approve), Layer 2: ML model (gradient boosted trees) for novel patterns."}, {"front": "How do you handle adversarial fraudsters who adapt to detection models?", "back": "Daily retraining, online learning for emerging patterns, adversarial feature design, and monitoring for sudden shifts in fraud patterns."}, {"front": "Why is a review queue important in fraud detection?", "back": "It reduces false positives from binary approve/block, generates high-quality labeled training data for model improvement, and catches borderline cases."}]'></div>
