---
title: How Stripe Does ML
tags:
  - ml-system-design
  - company-architectures
  - stripe
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# How Stripe Does ML

Stripe processes hundreds of billions of dollars in payments annually. ML powers fraud detection (Radar), payment acceptance optimization, revenue recovery, and risk scoring. Their challenges are distinctive: **real-time decisions at payments scale, adversarial fraudsters who adapt to your models, and the painful cost of false positives** — blocking a good customer often does more damage than missing fraud.

???+ eli5 "🧸 Explain Like I'm 5"
    Stripe's main ML challenge is fraud that fights back: fraudsters see which transactions get blocked and change their patterns to avoid detection. The models need to adapt faster than the adversary while minimizing false positives — because blocking a real customer's purchase destroys trust instantly. Stripe Radar is their ML fraud product, shared across hundreds of thousands of businesses, which means it sees attack patterns earlier than any single company could.

---

## The Payments ML Challenge

Stripe's ML problems have unique characteristics:

| Challenge | Impact |
|-----------|--------|
| Latency | Payment decisions must be < 100ms |
| Adversarial | Fraudsters actively adapt to models |
| Cost asymmetry | Blocking a good payment costs more than missing fraud |
| Scale | Billions of transactions per year |
| Global | Different fraud patterns by country, currency, payment method |

```mermaid
graph TD
    A[Payment Request] --> B[ML Pipeline]
    B --> C["Radar: Fraud Detection"]
    B --> D[Adaptive Acceptance]
    B --> E[Intelligent Routing]
    B --> F[Revenue Recovery]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Radar: Fraud Detection

### How Radar Works

Radar is Stripe's ML-powered fraud detection system. Every payment is scored in real-time.

```mermaid
graph TD
    A[Payment Intent] --> B[Feature Extraction]
    B --> C[Rule Engine]
    B --> D[ML Model]
    C --> E[Combined Score]
    D --> E
    E --> F{Decision}
    F -->|Low Risk| G[Approve]
    F -->|Medium Risk| H[3D Secure / Review]
    F -->|High Risk| I[Block]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Feature Engineering

Radar uses **hundreds of features** across multiple categories:

| Category | Examples |
|----------|---------|
| Card | BIN, issuing bank, card age, prepaid status |
| Transaction | Amount, currency, time, merchant category |
| Behavioral | Typing speed, copy-paste, session duration |
| Network | IP address, device fingerprint, proxy detection |
| Historical | Card usage patterns, merchant chargeback rate |
| Cross-merchant | Global fraud signals across Stripe network |

### The Cross-Merchant Advantage

Stripe's unique advantage: **seeing fraud patterns across millions of merchants**.

```mermaid
graph LR
    A[Merchant 1 sees fraud] --> D[Global Signal]
    B[Merchant 2 sees fraud] --> D
    C[Merchant 3 sees fraud] --> D
    D --> E[All Merchants Protected]

linkStyle default stroke:#888,stroke-width:1.5px;
```

When a stolen card is used at one merchant, Stripe can block it at all merchants within minutes.

### Model Architecture

| Component | Purpose |
|-----------|---------|
| Real-time model | Per-transaction fraud score |
| Behavioral model | Session-level risk assessment |
| Network model | Card/entity graph analysis |
| Ensemble | Combines all signals |

### Handling Adversarial Fraud

Fraudsters adapt. Stripe's countermeasures:

| Attack | Defense |
|--------|---------|
| Card testing | Velocity limits, pattern detection |
| BIN attacks | Unusual BIN pattern detection |
| Account takeover | Login behavior analysis |
| Synthetic identity | Cross-signal consistency checks |

---

## Adaptive Acceptance

### The Acceptance Rate Problem

Not all payment failures are real. Many are **false declines** — legitimate payments blocked by overly conservative fraud rules or issuer-side issues.

```mermaid
graph TD
    A[Payment Declined] --> B{Why Declined?}
    B -->|Fraud Block| C[Legitimate? Retry with Optimization]
    B -->|Issuer Decline| D[Retry with Different Parameters]
    B -->|Technical Error| E[Retry Immediately]
    C --> F[Adaptive Acceptance]
    D --> F
    E --> F
    F --> G[Optimized Retry]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Optimization Techniques

| Technique | Description |
|-----------|-------------|
| Network token optimization | Use network tokens instead of raw card numbers |
| Smart retry | Retry failed payments with different acquirers |
| Parameter optimization | Adjust transaction metadata for higher acceptance |
| Issuer-specific logic | Tailor requests to issuer preferences |

### ML for Acceptance Optimization

The model predicts **P(accept | retry_strategy, payment, issuer)**:

| Feature | Signal |
|---------|--------|
| Issuer | Historical acceptance rates by issuer |
| Decline reason | Soft vs hard decline |
| Payment method | Card, bank transfer, wallet |
| Amount | Small amounts more likely to succeed on retry |
| Timing | Some issuers have better acceptance at certain times |

---

## ML Infrastructure

### Real-Time Feature Computation

Stripe computes features in real-time for every payment:

```mermaid
graph TD
    A[Payment Event] --> B[Feature Service]
    C[Historical Data] --> B
    D[Real-Time Signals] --> B
    B --> E[Feature Vector]
    E --> F[Model Serving]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Feature Type | Latency | Example |
|--------------|---------|---------|
| Transaction | < 1ms | Amount, currency, merchant |
| Velocity | < 5ms | Transactions in last hour |
| Historical | < 10ms | Card lifetime transaction count |
| Cross-merchant | < 10ms | Global fraud signals |
| Behavioral | < 50ms | Session behavior analysis |

### Model Serving at Payments Scale

| Requirement | Solution |
|-------------|----------|
| Latency | < 100ms end-to-end |
| Throughput | Millions of transactions per day |
| Availability | 99.99% uptime |
| Consistency | Same model version across all requests |

### Model Types

| Model | Framework | Use Case |
|-------|-----------|----------|
| Gradient boosted trees | XGBoost, LightGBM | Fraud scoring |
| Deep neural networks | PyTorch | Behavioral analysis |
| Graph models | Custom | Entity network analysis |
| Logistic regression | Custom | Acceptance optimization |

### Experimentation

| Platform Feature | Purpose |
|------------------|---------|
| Shadow scoring | New models score but do not decide |
| Gradual rollout | Progressive traffic increase |
| Champion-challenger | Compare new vs. production model |
| Holdout measurement | Long-term impact assessment |

---

## Revenue Optimization

### Intelligent Routing

Stripe routes payments to the **acquirer most likely to accept**:

```mermaid
graph TD
    A[Payment] --> B[Routing Model]
    C[Acquirer 1 Acceptance Rate] --> B
    D[Acquirer 2 Acceptance Rate] --> B
    E[Acquirer 3 Acceptance Rate] --> B
    B --> F[Selected Acquirer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Routing Factor | Weight |
|----------------|--------|
| Acceptance rate | High |
| Cost | Medium |
| Latency | Medium |
| Reliability | Medium |

### Retry Logic

When a payment fails, Stripe's ML decides whether to retry:

| Decision Factor | Signal |
|-----------------|--------|
| Decline type | Soft (retryable) vs. hard (do not retry) |
| Retry timing | Optimal delay between retries |
| Acquirer switching | Try a different acquirer |
| Parameter adjustment | Modify transaction metadata |

### Dunning and Revenue Recovery

For subscriptions, Stripe optimizes **dunning** (retrying failed recurring payments):

```mermaid
graph TD
    A[Subscription Payment Fails] --> B[ML Model]
    B --> C[Retry Timing]
    B --> D[Retry Strategy]
    B --> E[Communication Channel]
    C --> F[Optimized Recovery]
    D --> F
    E --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Risk Scoring

### Seller Risk

Stripe scores merchants for risk:

| Risk Factor | Signal |
|-------------|--------|
| Chargeback rate | Historical chargebacks |
| Business type | High-risk categories |
| Transaction patterns | Unusual volume spikes |
| Financial health | Bank account stability |
| Compliance | KYC verification status |

### Buyer Risk

Beyond per-transaction fraud, Stripe scores buyers:

```mermaid
graph LR
    A[Buyer Identity] --> D[Risk Score]
    B[Transaction History] --> D
    C[Behavioral Signals] --> D
    D --> E[Risk Tier]
    E --> F[Trust Level]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Key Papers and Blog Posts

| Paper / Post | Key Contribution |
|--------------|-----------------|
| "Radar: Fraud Detection at Stripe" (2018) | ML-powered fraud detection architecture |
| "Adaptive Acceptance" (2021) | Optimizing payment acceptance rates |
| "ML at Stripe" (blog series) | Infrastructure and model serving |
| "Graph-based Fraud Detection" (2020) | Entity network analysis for fraud |
| "Revenue Optimization at Stripe" (2022) | Intelligent routing and retry logic |
| "Processing Payments at Scale" (2019) | Infrastructure for real-time payment decisions |

---

## Interview Takeaways

1. **Cost asymmetry** is critical: blocking a good customer is worse than missing some fraud — optimize for this
2. **Cross-merchant signals** are Stripe's moat — seeing fraud across millions of merchants gives unmatched detection
3. **Adaptive acceptance** can recover 1-3% of revenue from false declines — often more valuable than better fraud detection
4. **Real-time features** at payments scale require careful architecture — velocity features must update in milliseconds
5. **Adversarial ML** is real: fraudsters adapt to models, requiring continuous retraining and feature engineering

---

## Common Interview Questions

- Design a fraud detection system for online payments
- How would you optimize payment acceptance rates?
- Design a system that detects card testing attacks
- How would you build intelligent retry logic for failed payments?
- Design a risk scoring system for a payments platform

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is cost asymmetry a critical design consideration in Stripe’s fraud detection system?", "options": ["Fraudulent transactions are always larger than legitimate ones", "Blocking a legitimate payment loses more revenue and trust than letting some fraud slip through", "Cost asymmetry only matters for high-risk merchant categories", "The cost of false positives and false negatives is always equal in payments"], "correct": 0, "explanation": "A false positive—blocking a good customer—results in lost revenue, damaged trust, and potential customer churn. A false negative—missing fraud—has a recoverable cost through chargebacks. This asymmetry means the system should be tuned to minimize false declines even at the expense of slightly higher fraud rates."}, {"question": "What gives Stripe a unique advantage in fraud detection compared to a single merchant building their own system?", "options": ["Stripe has access to more computing power than individual merchants", "Stripe sees fraud patterns across millions of merchants, enabling network-wide signal propagation", "Stripe’s models are always more accurate because they use deep learning", "Stripe can legally share customer data between merchants without consent"], "correct": 1, "explanation": "When a stolen card is used at one merchant on Stripe’s network, that signal can be propagated to block the card at all other merchants within minutes. This cross-merchant visibility creates a network effect that no single merchant could replicate independently."}, {"question": "Why can adaptive acceptance often recover more revenue than improving fraud detection accuracy alone?", "options": ["Adaptive acceptance is cheaper to implement than fraud model improvements", "Fraud detection improvements have diminishing returns after 99% accuracy", "Many legitimate payments are falsely declined by issuers or conservative rules, and retrying them with optimized parameters recovers lost revenue", "Adaptive acceptance works without any ML models involved"], "correct": 2, "explanation": "A significant portion of payment declines are false declines—legitimate transactions blocked by issuer-side heuristics, network issues, or overly conservative fraud rules. Adaptive acceptance identifies these cases and retries with parameter optimization, network tokenization, or acquirer switching to recover 1-3% of otherwise lost revenue."}, {"question": "In Stripe’s retry logic, what distinguishes a soft decline from a hard decline?", "options": ["Soft declines happen on weekdays and hard declines on weekends", "Soft declines are caused by network timeouts and hard declines by fraud flags", "Soft declines affect only credit cards and hard declines affect only debit cards", "Soft declines indicate potentially retryable failures with adjusted parameters, while hard declines should not be retried"], "correct": 3, "explanation": "Soft declines (e.g., insufficient funds, issuer unavailable) may succeed on retry with different timing, acquirer, or metadata. Hard declines (e.g., stolen card, closed account) indicate a definitive rejection that retrying cannot fix. The ML system classifies decline types to make this routing decision."}, {"question": "What is the purpose of shadow scoring in Stripe’s model experimentation platform?", "options": ["To reduce serving costs by running new models on less critical traffic", "To shadow production traffic to a staging environment for load testing", "To encrypt fraud scores before storing them in the feature store", "To evaluate a new model’s predictions on live traffic without letting it influence actual payment decisions"], "correct": 3, "explanation": "Shadow scoring runs a candidate model alongside the production model on the same live traffic, logging its predictions without acting on them. This lets Stripe measure the new model’s precision, recall, and latency on real data before gradually promoting it to production through champion-challenger testing."}]'></div>

<div class="flashcard-deck" data-deck-id="stripe" data-cards='[
  {"front": "Why is cost asymmetry a critical design consideration in Stripe\'s fraud detection?", "back": "Blocking a legitimate payment loses more revenue and trust than letting some fraud slip through, so the system should be tuned to minimize false declines even at the expense of slightly higher fraud rates."},
  {"front": "What gives Stripe a unique advantage in fraud detection compared to a single merchant?", "back": "Stripe sees fraud patterns across millions of merchants, enabling network-wide signal propagation — when a stolen card is used at one merchant, it can be blocked at all others within minutes."},
  {"front": "Why can adaptive acceptance often recover more revenue than improving fraud detection alone?", "back": "Many legitimate payments are falsely declined by issuers or conservative rules, and retrying them with optimized parameters recovers lost revenue that fraud improvements alone cannot capture."},
  {"front": "How does Stripe handle adversarial fraudsters who adapt to detection models?", "back": "Stripe uses velocity limits, BIN pattern detection, login behavior analysis, and cross-signal consistency checks, with continuous retraining and feature engineering to stay ahead of adapting attackers."},
  {"front": "What is the architecture of Stripe\'s Radar fraud detection system?", "back": "Radar combines a rule engine with ML models (gradient boosted trees, DNNs, graph models) to produce a combined risk score, then decides to approve, trigger 3D Secure, or block."},
  {"front": "How does Stripe optimize payment routing across acquirers?", "back": "The routing model predicts which acquirer is most likely to accept each payment based on historical acceptance rates, cost, latency, and reliability, then routes accordingly."},
  {"front": "What is the cross-merchant advantage in Stripe\'s fraud detection network?", "back": "When a stolen card is used at one merchant on Stripe\'s network, the fraud signal propagates to protect all other merchants within minutes, creating a network effect no single merchant can replicate."}
]'></div>

