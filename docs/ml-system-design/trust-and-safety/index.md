---
title: "Trust and Safety"
tags:
  - ml-system-design
  - trust-safety
  - "difficulty: beginner"
last_reviewed: 2026-07
---
# Trust and Safety

## Detection Pipeline

```mermaid
flowchart LR
    Content["User Content"] --> Rules["Rule-based Filters"]
    Rules --> ML["ML Classifier"]
    ML --> Risk["Risk Scoring"]
    Risk --> Action["Action<br/>Block / Flag / Allow"]
    Action --> Review["Human Review<br/>Appeals"]
    Review --> Train["Improve Model"]
    Train --> ML

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Why Trust and Safety Matters

Trust and safety is one of the fastest-growing areas in ML system design. Every platform that handles user-generated content, financial transactions, or user identity needs robust trust and safety systems. As platforms scale to billions of users, manual moderation becomes impossible — ML is essential.

### Industry Trends

| Trend | Impact |
|---|---|
| Regulatory pressure | GDPR, DSA, Online Safety Act require proactive moderation |
| Platform scale | Billions of posts/day make human-only moderation impossible |
| Adversarial evolution | Attackers continuously adapt to detection systems |
| User expectations | Users demand safe platforms without censorship |
| AI-generated content | Deepfakes, synthetic text create new challenges |
| Cross-platform coordination | Threats span multiple platforms |

### Why It's a Top Interview Topic

| Reason | Description |
|---|---|
| High business impact | Trust failures can destroy a company (fraud losses, regulatory fines, user exodus) |
| Complex trade-offs | Safety vs. privacy, automation vs. accuracy, speed vs. fairness |
| ML-heavy | Core ML problems: classification, anomaly detection, graph ML, NLP |
| System design depth | Real-time processing at scale, feedback loops, human-in-the-loop |
| Ethical dimensions | Fairness, bias, censorship, free speech |

---

## Common Architecture Patterns

### Pattern 1: Layered Detection

Most trust and safety systems use multiple layers:

```mermaid
graph TB
    subgraph "Layer 1: Rules"
        RULES[Hard Rules] --> FAST[Fast, High Precision]
    end

    subgraph "Layer 2: ML Classifiers"
        ML[ML Models] --> BALANCED[Balanced Precision/Recall]
    end

    subgraph "Layer 3: Human Review"
        HUMAN[Human Reviewers] --> NUANCED[Nuanced Decisions]
    end

    subgraph "Layer 4: Appeals"
        APPEAL[Appeals Process] --> CORRECTION[Error Correction]
    end

    INPUT[Content/Transaction] --> RULES
    FAST -->|Pass through| ML
    BALANCED -->|Uncertain| HUMAN
    NUANCED -->|Disputed| APPEAL

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Pattern 2: Real-Time + Batch

| Component | Mode | Purpose |
|---|---|---|
| Inline scoring | Real-time | Score each item before action |
| Streaming features | Real-time | Update features as events happen |
| Batch features | Batch | Compute expensive features nightly |
| Model training | Batch | Retrain on new labels |
| Retrospective sweeps | Batch | Re-evaluate past decisions |

### Pattern 3: Feedback Loop

```mermaid
graph LR
    PREDICT[ML Prediction] --> ACTION[Action]
    ACTION --> OUTCOME[Outcome]
    OUTCOME --> LABEL[Label]
    LABEL --> TRAIN[Retrain]
    TRAIN --> PREDICT

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Pattern 4: Graph-Based Detection

Many trust and safety problems are fundamentally graph problems:

| Problem | Graph Structure |
|---|---|
| Fraud rings | Accounts sharing cards, devices, addresses |
| Fake accounts | Registration network (IPs, devices, phone numbers) |
| Coordinated behavior | Interaction graph between accounts |
| Money laundering | Transaction flow graph |
| Spam networks | Link sharing, mutual endorsement graphs |

---

## Key Design Principles

### 1. Defense in Depth

No single model or rule is sufficient. Layer multiple signals:
- Content-based (what the item says/looks like)
- Behavioral (how the user acts)
- Network-based (who the user connects with)
- Temporal (when and how patterns change)

### 2. Asymmetric Cost Awareness

Different errors have different costs:

| Error Type | Example | Cost |
|---|---|---|
| False positive (over-blocking) | Legitimate content removed | User frustration, revenue loss |
| False negative (under-blocking) | Harmful content stays up | User harm, regulatory risk |
| Delayed detection | Fraud caught after chargeback | Financial loss |
| False accusation | Legitimate account suspended | Reputation damage, legal risk |

### 3. Adversarial Robustness

Attackers adapt to your system:
- Don't rely on a single feature
- Use graph structure (harder to fake)
- Refresh models frequently
- Monitor for drift
- Keep some signals hidden

### 4. Human-in-the-Loop

ML handles volume, humans handle nuance:
- Auto-action on high-confidence cases
- Human review for uncertain cases
- Appeals for disputed decisions
- Feedback loop for model improvement

### 5. Fairness by Design

Trust and safety systems can disproportionately impact certain groups:
- Monitor fairness metrics across demographics
- Test for disparate impact
- Provide appeals process
- Be transparent about policies

---

## Which Case Study to Start With

### By Experience Level

| Level | Recommended Start | Why |
|---|---|---|
| Beginner | [Spam and Abuse Detection](spam-and-abuse-detection.md) | Most familiar, clear problem |
| Intermediate | [Content Moderation at Scale](content-moderation-at-scale.md) | Multi-modal, human-in-the-loop |
| Advanced | [Fraud Detection Deep Dive](fraud-detection-deep-dive.md) | Real-time, adversarial, cost-sensitive |

### By Interview Focus

| Focus Area | Best Case Study |
|---|---|
| Real-time systems | [Fraud Detection](fraud-detection-deep-dive.md) |
| NLP / multi-modal | [Content Moderation](content-moderation-at-scale.md) |
| Graph ML | [Account Integrity](account-integrity.md) |
| Fairness / regulation | [Risk Scoring](risk-scoring.md) |
| General T&S | [Spam and Abuse](spam-and-abuse-detection.md) |

### By Company Type

| Company Type | Most Relevant |
|---|---|
| Payments / fintech | [Fraud Detection](fraud-detection-deep-dive.md), [Risk Scoring](risk-scoring.md) |
| Social media | [Content Moderation](content-moderation-at-scale.md), [Account Integrity](account-integrity.md) |
| Marketplace | [Spam and Abuse](spam-and-abuse-detection.md), [Risk Scoring](risk-scoring.md) |
| SaaS platform | [Account Integrity](account-integrity.md), [Spam and Abuse](spam-and-abuse-detection.md) |

---

## Subsections

| Topic | Description |
|---|---|
| [Fraud Detection Deep Dive](fraud-detection-deep-dive.md) | Real-time fraud detection for payments platforms |
| [Account Integrity](account-integrity.md) | Fake accounts, bots, and coordinated behavior |
| [Content Moderation at Scale](content-moderation-at-scale.md) | Multi-modal content moderation for large platforms |
| [Spam and Abuse Detection](spam-and-abuse-detection.md) | Email spam, review fraud, messaging abuse |
| [Risk Scoring](risk-scoring.md) | Credit risk, insurance underwriting, trust scores |

---

## Cross-Cutting Concerns

### Metrics Across All Domains

| Metric | Fraud | Content | Spam | Risk |
|---|---|---|---|---|
| Precision | Critical | High | Critical | High |
| Recall | High | Critical | High | Medium |
| Latency | <100ms | <1min | <50ms | <200ms |
| Fairness | Important | Critical | Important | Regulatory |
| Explainability | Important | Important | Low | Regulatory |

### Common Technical Challenges

| Challenge | Description |
|---|---|
| Imbalanced data | 99%+ legitimate in most fraud/spam scenarios |
| Label delay | Ground truth arrives days/weeks/months later |
| Concept drift | Attack patterns evolve continuously |
| Adversarial attacks | Sophisticated actors probe your system |
| Scale | Billions of items requiring real-time scoring |
| Fairness | Avoiding disproportionate impact on protected groups |

---

## Interview Preparation Checklist

- [ ] Understand the threat model for your domain
- [ ] Know the key features (content, behavioral, network, temporal)
- [ ] Be ready to discuss real-time vs. batch trade-offs
- [ ] Have a position on fairness and bias mitigation
- [ ] Understand feedback loops and how to handle label delay
- [ ] Know the scale numbers (throughput, latency, storage)
- [ ] Be prepared to discuss adversarial robustness
- [ ] Have examples of metrics and how to optimize them
- [ ] Understand human-in-the-loop design
- [ ] Know the regulatory landscape for your domain

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes trust and safety ML systems different from standard classification problems?", "options": ["They use different neural network architectures", "They must handle extreme class imbalance, adversarial actors constantly adapting to evade detection, and very high precision requirements where false positives have serious consequences", "They require more data", "They are easier to evaluate"], "correct": 1, "explanation": "Trust and safety systems are uniquely challenging because: (1) extreme class imbalance - fraud/abuse is typically <1% of traffic, making standard classification metrics misleading, (2) adversarial actors constantly adapt to evade detection, requiring continuous model updates and ensemble strategies, and (3) very high precision requirements since false positives can incorrectly ban legitimate users or content, with serious business and user trust consequences. Standard classification approaches often fail in this domain."}, {"question": "Why do trust and safety systems emphasize monitoring and iteration more than other ML domains?", "options": ["Because they have more bugs", "Because adversaries constantly adapt their attack patterns, requiring continuous monitoring for model degradation and rapid iteration to combat new evasion tactics", "Because the models are simpler", "Because they use older technology"], "correct": 1, "explanation": "Trust and safety requires exceptional focus on monitoring and iteration because adversaries are adaptive - once you deploy a fraud detection model, fraudsters study its behavior and develop evasion tactics. A model with 95% precision today might drop to 70% in weeks as attackers adapt. Continuous monitoring detects these pattern shifts, and rapid iteration deploys updated models or new signals to combat evolving threats. This adversarial arms race is unique to trust and safety."}]'></div>
