---
title: Ads & Monetization
tags:
  - ml-system-design
  - ads
  - "difficulty: beginner"
last_reviewed: 2026-07
---

## Ad System Pipeline

```mermaid
flowchart LR
    User["User Visit"] --> Retrieve["Retrieve Ads<br/>Candidate Generation"]
    Retrieve --> Rank["Rank Candidates<br/>CTR, CVR Models"]
    Rank --> Auction["Auction<br/>Bid × P(click)"]
    Auction --> Serve["Serve Winning Ad"]
    Serve --> Log["Log Events"]
    Log --> Train["Train / Update Models"]
    Train --> Rank

linkStyle default stroke:#888,stroke-width:1.5px;
```

# Ads & Monetization

Computational advertising is one of the largest and most sophisticated applications of machine learning. Digital advertising generates over $600 billion annually, and nearly every decision in the ad delivery pipeline — from which ad to show, to how much to charge, to whether the ad is high-quality — is powered by ML systems.

This section covers the core ML system design problems in advertising, from prediction models to auction mechanisms to quality enforcement.

---

## The Advertising Pipeline

```mermaid
graph LR
    A[User Visits Page] --> B[Ad Request]
    B --> C[Candidate Retrieval]
    C --> D[CTR Prediction]
    D --> E[CVR Prediction]
    E --> F[Bid Optimization]
    F --> G[Auction]
    G --> H[Quality Check]
    H --> I[Ad Display]
    I --> J[Click/Conversion Tracking]
    J --> K[Attribution]
    K --> L[Billing]
    L --> M[Feedback to Models]
    M --> D

linkStyle default stroke:#888,stroke-width:1.5px;
```

Every stage in this pipeline involves ML models, optimization algorithms, and system design tradeoffs. The topics below cover each major component.

---

## Topics

### Core Prediction Models

| Topic | Key Problem | Core Challenge |
|-------|-------------|----------------|
| [CTR Prediction](./click-through-rate-prediction.md) | Predict P(click \| ad, user, context) | Scale (billions/day), latency (<10ms), calibration |
| [Conversion Prediction](./conversion-prediction.md) | Predict P(convert \| click) | Delayed feedback, extreme class imbalance, privacy |

### Optimization & Auction

| Topic | Key Problem | Core Challenge |
|-------|-------------|----------------|
| [Bid Optimization](./bid-optimization.md) | How much to bid for each impression | Budget pacing, bid shading, real-time decisions |
| [Ad Auction Design](./ad-auction-design.md) | Which ads to show and at what price | Mechanism design, GSP vs VCG, first-price shift |

### Quality & Trust

| Topic | Key Problem | Core Challenge |
|-------|-------------|----------------|
| [Ad Relevance & Quality](./ad-relevance-and-quality.md) | Ensure ads are relevant and non-deceptive | Policy enforcement at scale, adversarial actors |

---

## Recommended Reading Order

For interview preparation, we recommend this order:

### 1. Start with CTR Prediction

CTR prediction is the foundation of computational advertising. It introduces:
- Feature engineering patterns common to all ad ML
- The scale and latency constraints of ad systems
- Model architectures (Wide&Deep, DeepFM, DCN) that appear across ad ML
- Calibration, which matters more in ads than most other ML domains

### 2. Then Conversion Prediction

Conversion prediction builds on CTR and introduces:
- Delayed feedback (a recurring challenge in ad systems)
- Extreme class imbalance techniques
- Privacy challenges (increasingly important topic)
- The CTR × CVR × value decomposition used in bidding

### 3. Then Bid Optimization

With prediction models understood, bidding shows how predictions are used:
- The pCTR × pCVR × value formula
- Budget pacing (control theory in ML systems)
- Bid shading (response to first-price auctions)
- Real-time decision-making under uncertainty

### 4. Then Ad Auction Design

The auction mechanism determines how bids translate to outcomes:
- GSP vs. VCG (must-know auction theory)
- Quality Score's role in the auction
- Reserve pricing
- Multi-slot allocation

### 5. Finally Ad Relevance & Quality

Quality systems ensure the long-term health of the advertising ecosystem:
- Policy enforcement at scale
- Adversarial challenges
- UX-revenue balance
- How quality affects auction outcomes

---

## Common Architecture Patterns

These patterns appear across all ad ML systems:

### Two-Stage Architecture

```mermaid
graph LR
    A[Candidate Generation] --> B[Scoring / Ranking]
    B --> C[Selection]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Used for: ad retrieval, policy enforcement, creative selection. Fast first stage narrows candidates; accurate second stage makes final decisions.

### Feature Store + Online Model

```mermaid
graph TB
    A[Feature Store] --> B[Real-time Features]
    A --> C[Near-real-time Features]
    A --> D[Batch Features]
    B --> E[Model Serving]
    C --> E
    D --> E

linkStyle default stroke:#888,stroke-width:1.5px;
```

Features at different freshness levels are combined for model input. Historical CTR features (near-real-time) are typically the most predictive.

### Feedback Loop

```mermaid
graph LR
    A[Model Prediction] --> B[Ad Decision]
    B --> C[User Response]
    C --> D[Label Generation]
    D --> E[Model Update]
    E --> A

linkStyle default stroke:#888,stroke-width:1.5px;
```

Every ad system has a feedback loop. The key challenge is handling delayed feedback (conversions) and avoiding feedback loops that bias the model.

### Offline-Online Hybrid

```mermaid
graph LR
    A[Batch Training Daily] --> B[Model]
    C[Online Learning Hourly] --> B
    B --> D[Serving]
    D --> E[Monitoring]
    E --> A

linkStyle default stroke:#888,stroke-width:1.5px;
```

Batch retraining provides stability; online learning provides freshness. Both are necessary.

---

## Key Concepts Across All Topics

### Calibration

In advertising, predicted probabilities are multiplied by values to determine bids. Miscalibrated predictions directly cause:
- Overbidding (wasted budget)
- Underbidding (lost opportunities)
- Incorrect auction outcomes

Always discuss calibration when presenting ad ML models.

### Latency

Every millisecond matters in advertising:

| Latency | Impact |
|---------|--------|
| CTR model: 10ms → 20ms | ~5% revenue loss from missed auctions |
| Bid computation: 10ms → 20ms | Fewer bids placed |
| Auction: 10ms → 20ms | Slower page loads |

Discuss latency budgets and optimization techniques (distillation, quantization, caching).

### Scale

Ad systems operate at extreme scale:

| Metric | Typical Scale |
|--------|---------------|
| Daily impressions | Billions |
| QPS | Millions |
| Training examples/day | Billions |
| Model parameters | Billions (sparse) |
| Features | Hundreds of millions |

Discuss distributed training, parameter servers, embedding compression.

### Privacy

Privacy is increasingly central to ad system design:
- iOS ATT limits cross-app tracking
- Chrome Privacy Sandbox removes third-party cookies
- GDPR/CCPA require consent-based data collection

Discuss privacy-preserving approaches: federated learning, on-device inference, aggregated measurement.

---

## Interview Tips for Ads & Monetization

### What Interviewers Look For

| Skill | How It's Evaluated |
|-------|-------------------|
| System design | Can you design a complete ad ML pipeline? |
| ML depth | Do you understand CTR/CVR models, calibration, loss functions? |
| Business intuition | Do you understand advertiser goals, publisher revenue, user experience? |
| Tradeoff analysis | Can you reason about latency vs. accuracy, revenue vs. UX? |
| Scale thinking | Can you design for billions of examples and millions of QPS? |

### Common Mistakes

| Mistake | Better Approach |
|---------|----------------|
| Jumping to complex models | Start with simple baseline, justify complexity |
| Ignoring calibration | Discuss calibration explicitly — it matters in ads |
| Forgetting latency | Always include latency budget in serving design |
| Missing feedback loops | Discuss how model affects data and vice versa |
| Ignoring privacy | Mention privacy challenges proactively |
| Only optimizing revenue | Balance revenue with user experience and advertiser value |

### Time Allocation (45-min interview)

| Phase | Time | Focus |
|-------|------|-------|
| Clarify requirements | 3 min | What are we optimizing? Scale? Constraints? |
| Feature engineering | 5 min | User, ad, context, historical features |
| Model design | 8 min | Architecture, training, calibration |
| System design | 10 min | Serving, latency, feedback loops |
| Deep dive | 10 min | Follow-up on interviewer's area of interest |
| Tradeoffs & extensions | 5 min | What you'd improve, edge cases |
| Wrap up | 4 min | Summary, metrics, monitoring |

---

## Further Reading

### Foundational Papers
- Wide & Deep Learning (Google, 2016)
- DeepFM (Huawei, 2017)
- Deep & Cross Network (Google, 2017)
- Deep Interest Network (Alibaba, 2018)
- DLRM (Meta, 2019)

### Auction Theory
- "Position Auctions" (Varian, 2006)
- "Internet Advertising and the Generalized Second-Price Auction" (Edelman et al., 2007)
- "Truthful Auctions for Pricing Search Advertising" (Aggarwal et al., 2006)

### Industry Resources
- Google Ads blog on Quality Score
- Meta Engineering blog on ad ranking
- The Trade Desk engineering blog
- IAB (Interactive Advertising Bureau) standards

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes ads and monetization system design unique compared to standard recommendation systems?", "options": ["They use different programming languages", "They must balance multiple competing objectives: user experience, advertiser ROI, and platform revenue - requiring multi-objective optimization and auction mechanisms", "They are simpler to build", "They do not need ML models"], "correct": 1, "explanation": "Ads systems are unique because they must balance three competing objectives simultaneously: (1) user experience (showing relevant, non-intrusive ads), (2) advertiser ROI (ensuring advertisers get value and continue spending), and (3) platform revenue (maximizing income while maintaining marketplace health). This requires sophisticated multi-objective optimization, auction mechanisms (like second-price auctions), pacing algorithms, and careful A/B testing since revenue is directly on the line. Standard recommendation systems typically optimize for a single objective like engagement."}, {"question": "Why are ads system design questions particularly common at Google and Meta interviews?", "options": ["Because they are the easiest questions", "Because ads are the primary revenue source for these companies, making ads infrastructure mission-critical and requiring deep expertise", "Because they want to test JavaScript skills", "Because other companies do not use ads"], "correct": 1, "explanation": "Ads are the primary revenue source for Google (Google Ads, AdSense) and Meta (Facebook Ads, Instagram Ads), making ads infrastructure absolutely mission-critical. These companies have the most sophisticated ads systems in the world, and strong candidates need deep expertise in multi-objective ranking, auction design, and revenue optimization. An ads system outage or bug can cost millions per hour, so these companies prioritize hiring engineers who understand the unique challenges of ads systems."}]'></div>
