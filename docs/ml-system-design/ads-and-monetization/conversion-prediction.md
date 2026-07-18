---
title: Conversion Prediction
tags:
  - ml-system-design
  - ads
  - conversion-prediction
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Conversion Prediction

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Click-Through Rate Prediction](click-through-rate-prediction.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A click is nice, but the advertiser really cares about what happens after the click — did the user buy something? Conversion prediction estimates the probability that a click leads to a purchase (or sign-up, or install). It's harder than CTR because conversions are rare (1–5% of clicks), happen later (after a delay), and involve more complex behavior. The model needs to handle sparse signals, delayed feedback, and attribution across multiple touchpoints.

## Problem Statement

Design a system that predicts whether an ad click will lead to a valuable action — a purchase, app install, sign-up, or lead submission. Conversion prediction is harder than CTR prediction because conversions are rarer (0.1–5% of clicks), delayed (hours to days after the click), and harder to attribute (multi-touch journeys).

**Key Challenges:**
- Extreme class imbalance: 99%+ of clicks don't convert
- Delayed feedback: A conversion may happen hours or days after the click
- Multi-touch attribution: User sees multiple ads before converting — which one gets credit?
- Privacy restrictions: Cross-site tracking is disappearing (iOS ATT, Chrome Privacy Sandbox)
- Label noise: Conversion tracking pixels fail, attribution windows are arbitrary

---

## System Architecture

```mermaid
graph TB
    subgraph "Click Stream"
        A[Ad Click] --> B[Click Log]
        B --> C[Conversion Tracker]
    end

    subgraph "Conversion Feedback"
        C --> D[Conversion Pixel / API]
        D --> E[Conversion Log]
        E --> F{Within Attribution Window?}
        F -->|Yes| G[Positive Label]
        F -->|No| H[Negative Label]
    end

    subgraph "Feature Engineering"
        B --> I[Click-Time Features]
        I --> J[User Features]
        I --> K[Ad Features]
        I --> L[Session Features]
        I --> M[Post-Click Features]
    end

    subgraph "Training Pipeline"
        G --> N[Label Join]
        H --> N
        J --> N
        K --> N
        L --> N
        M --> N
        N --> O[Delayed Label Correction]
        O --> P[Model Training]
        P --> Q[Calibration]
        Q --> R[Model Registry]
    end

    subgraph "Serving"
        R --> S[Conversion Rate Model]
        S --> T[pCVR Score]
        T --> U[Bid = pCTR x pCVR x Value]
        U --> V[Auction]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## The Delayed Feedback Problem

### Why It's Hard

When a user clicks an ad, we don't immediately know if they'll convert. Conversion signals arrive with delay:

| Conversion Type | Typical Delay | Attribution Window |
|----------------|---------------|-------------------|
| App install | Minutes–hours | 24 hours – 7 days |
| E-commerce purchase | Hours–days | 7–30 days |
| Lead submission | Hours–days | 7–30 days |
| Subscription | Days–weeks | 30–90 days |
| Offline purchase | Days–weeks | 30–90 days |

The naive approach labels any click without a conversion within T days as negative. That introduces massive label noise. Many "negatives" are actually future positives whose conversions haven't arrived yet.

### Approaches to Delayed Feedback

#### 1. Wait-and-Label (Simple Baseline)

Wait for the full attribution window before labeling. Problem: training data is always T days stale.

```text
For click at time t:
    Wait until t + attribution_window
    Label = 1 if conversion observed, else 0
```

**Pros:** Clean labels, simple
**Cons:** Model trained on stale data, can't adapt to rapid changes

#### 2. Importance-Weighted Empirical Risk Minulation (IERM)

Account for the fact that recent clicks have incomplete observation windows:

```text
loss = (1/w_i) * L(y_hat_i, y_i)

where w_i = P(observation complete for click i)
```

Clicks near the end of the training window are downweighted because we haven't fully observed their outcome.

#### 3. Time-To-Event Models

Model the conversion as a survival analysis problem:

```text
P(conversion by time t | click) = 1 - exp(-integral of hazard rate from 0 to t)
```

This naturally handles censored data (clicks where we haven't yet observed the full window).

#### 4. Dual-Model Approach

Train two models:
- **Conversion model**: P(convert | click, observed so far)
- **Observation model**: P(conversion observed | click, time elapsed)

Combine to get unbiased conversion probability.

---

## Multi-Touch Attribution

### The Problem

A user's journey to conversion often involves multiple ad touches:

```text
Day 1: See display ad (impression)
Day 3: Click search ad
Day 5: See social ad (impression)
Day 6: Click email link → Purchase
```

Which touch gets credit for the conversion?

### Attribution Models

| Model | Credit Assignment | Pros | Cons |
|-------|------------------|------|------|
| Last-click | 100% to last click | Simple, widely used | Ignores earlier touches |
| First-click | 100% to first click | Values awareness | Ignores closing touches |
| Linear | Equal credit to all touches | Fair | Ignores touch quality |
| Time-decay | More credit to recent touches | Intuitive | Arbitrary decay rate |
| Position-based | 40% first, 40% last, 20% middle | Balanced | Arbitrary split |
| Data-driven (Shapley) | Game-theoretic marginal contribution | Principled | Computationally expensive |
| ML-based | Learn attribution from conversion paths | Flexible | Needs lots of data |

### Shapley Value Attribution

The Shapley value from cooperative game theory assigns credit based on marginal contribution:

```text
phi_i = sum over all subsets S not containing i of:
    (|S|! * (n-|S|-1)! / n!) * [v(S union {i}) - v(S)]
```

where v(S) is the conversion rate when channels in S are present.

**Approximation:** Monte Carlo sampling of channel permutations. Sample K random orderings, compute marginal contribution for each touch in each ordering.

### Impact on Conversion Prediction

Multi-touch attribution affects the labels used to train conversion prediction models. If you use last-click attribution:
- Search ads get too much credit (they're often the last touch)
- Awareness channels (display, video) get too little credit
- Conversion model for display ads learns pessimistic rates

Use data-driven attribution for labeling when you can. At minimum, know your attribution bias — every attribution model encodes an assumption about user behavior, and that assumption flows directly into your training labels.

---

## Handling Extreme Class Imbalance

### Why Standard Approaches Fail

With 0.5% conversion rate, a model that always predicts "no conversion" achieves 99.5% accuracy. Standard cross-entropy loss is dominated by the majority class.

### Loss Function Solutions

#### Weighted Cross-Entropy

```text
L = -w_pos * y * log(p) - (1-y) * log(1-p)

where w_pos = num_negatives / num_positives
```

Simple, effective, but the weight must be tuned.

#### Focal Loss (Lin et al., 2017)

Downweights easy examples and focuses on hard ones:

```text
FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
```

where gamma controls the focusing effect (gamma=0 is standard CE, gamma=2 is typical).

| Gamma | Effect |
|-------|--------|
| 0 | Standard cross-entropy |
| 0.5 | Mild focus on hard examples |
| 1.0 | Moderate focus |
| 2.0 | Strong focus on hard examples |

#### Calibrated Loss

For conversion prediction, calibration is critical because pCVR is multiplied by bid value:

```text
L = E[(y * log(p/y) + (1-y) * log((1-p)/(1-y)))^2]
```

This directly optimizes for calibration quality.

### Sampling Strategies

| Strategy | Description | Tradeoff |
|----------|-------------|----------|
| Random undersampling | Reduce negatives | Loses information |
| Oversampling positives (SMOTE) | Synthesize positive examples | May create unrealistic examples |
| Negative downsampling | Keep fraction r of negatives, re-calibrate | Best for large-scale systems |
| Hard negative mining | Focus on hard-to-classify negatives | More complex training |

**Industry standard:** Negative downsampling with calibration correction (same as CTR prediction):

```text
corrected_p = p / (p + (1-p) / r)
```

---

## Feature Engineering

### Click-Time Features

These features are available at the moment of the click:

| Feature | Description | Importance |
|---------|-------------|------------|
| User demographics | Age, gender, location | Medium |
| Device | OS, browser, mobile vs desktop | Medium |
| Ad creative | Which ad was clicked | High |
| Ad position | Where the ad appeared | High (confounder) |
| Time of day / day of week | Temporal context | Medium |
| Landing page | Which page the user lands on | High |
| Search query | If search ad, what was queried | Very high |

### Post-Click / Session Features

These features are available after the click but before conversion:

| Feature | Description | Importance |
|---------|-------------|------------|
| Time on site | How long user stayed after clicking | Very high |
| Pages viewed | Number of pages visited | Very high |
| Products viewed | Which products/categories | Very high |
| Add to cart | Whether user added items to cart | Extremely high |
| Scroll depth | How far user scrolled | Medium |
| Session count | Number of sessions in attribution window | High |
| Return visits | Whether user came back after initial click | Very high |

**Important:** Post-click features dramatically improve prediction but create a **data leakage risk** if used incorrectly. They should only be used for scoring after the click has occurred (not for bid optimization, which happens pre-click).

### Advertiser / Product Features

| Feature | Description |
|---------|-------------|
| Product category | Electronics, fashion, etc. |
| Price point | Product price relative to category average |
| Advertiser historical CVR | Conversion rate for this advertiser |
| Promotion | Whether there's a sale/discount |
| Shipping | Free shipping, delivery time |

---

## Uplift Modeling

### Why Predicting Conversion Isn't Enough

The goal of advertising isn't to find users who will convert — it's to find users who will convert **because of the ad**. Some users would convert anyway (organic converters). Showing ads to these users wastes money.

### Uplift (Incrementality)

```text
uplift = P(convert | shown ad) - P(convert | not shown ad)
```

A user with high conversion probability but low uplift is an organic converter — don't waste ad spend on them.

### Approaches to Uplift Modeling

| Approach | Description | Pros | Cons |
|----------|-------------|------|------|
| Two-model | Train separate models for treatment/control, subtract | Simple | Doesn't model interaction directly |
| Class transformation | Relabel data to encode uplift directly | Single model | Requires careful relabeling |
| Direct uplift (S/T-learner) | Neural network with treatment indicator | Flexible | Needs randomized experiment data |
| Causal forests | Random forest adapted for causal inference | Handles heterogeneity | Slower inference |

### Practical Challenges

- **Requires randomized experiments**: Need a control group that doesn't see ads
- **Expensive to measure**: Control group means lost revenue
- **Difficult to validate**: True uplift is unobservable at individual level

---

## Privacy Challenges

### The Post-Cookie World

| Change | Impact on Conversion Prediction |
|--------|-------------------------------|
| iOS App Tracking Transparency (ATT) | ~70% of iOS users opt out of tracking |
| Chrome Privacy Sandbox | Third-party cookies deprecated |
| GDPR / CCPA | Consent requirements limit data collection |
| SKAdNetwork (Apple) | Aggregated, delayed conversion reporting |

### Privacy-Preserving Approaches

#### Aggregated Conversion Reporting

Apple's SKAdNetwork provides:
- Conversion data at campaign level (not user level)
- Delayed reporting (24-48 hours)
- Limited conversion value encoding (6 bits)
- No click-level attribution

**Impact:** Can't train per-user conversion models from iOS traffic. Must use aggregated data and causal inference techniques.

#### Privacy Sandbox (Google)

Proposals include:
- **Topics API**: Coarse interest categories (no individual tracking)
- **Attribution Reporting API**: Aggregated conversion measurement
- **Protected Audience API**: On-device auction for remarketing

#### Federated Learning

Train conversion models without centralizing user data:

```mermaid
graph LR
    A["Device 1: Local Model Update"] --> D[Aggregation Server]
    B["Device 2: Local Model Update"] --> D
    C["Device N: Local Model Update"] --> D
    D --> E[Global Model Update]
    E --> A
    E --> B
    E --> C

linkStyle default stroke:#888,stroke-width:1.5px;
```

User data stays on-device; only model updates are shared.

#### On-Device Inference

Run conversion prediction on the user's device using a lightweight model:
- No user data leaves the device
- Privacy-preserving by design
- Limited model complexity due to device constraints

---

## Training Pipeline Design

### Label Generation

```mermaid
graph TD
    A[Click Log] --> B[Join with Conversion Log]
    B --> C{Conversion within window?}
    C -->|Yes| D["Positive: conversion event"]
    C -->|No| E{Click old enough?}
    E -->|Yes| F["Negative: no conversion"]
    E -->|No| G["Pending: incomplete observation"]
    D --> H[Training Dataset]
    F --> H
    H --> I[Delayed Label Correction]
    I --> J[Final Training Set]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Handling Label Delays in Production

| Strategy | Latency | Label Quality | Use Case |
|----------|---------|---------------|----------|
| Full wait | Attribution window | Highest | Offline retraining |
| Partial wait (24h) | 1 day | Good | Daily model updates |
| Real-time proxy | Immediate | Lower | Online learning with proxy labels |

**Proxy labels** can include:
- Add to cart (available within minutes)
- Time on site > 30 seconds
- Multiple page views
- Newsletter sign-up (before purchase)

These are faster to observe and correlated with true conversions.

---

## Real-World Systems

### Meta: Conversion API + Aggregated Event Measurement

- Conversions API allows server-to-server conversion tracking (bypasses browser restrictions)
- Aggregated Event Measurement for iOS (privacy-compliant)
- Advanced matching using hashed user identifiers
- Machine learning fills gaps from lost signals

### Google: Enhanced Conversions + Consent Mode

- Enhanced conversions: First-party conversion data matching
- Consent mode: Adjusts tracking based on user consent
- Behavioral modeling: ML models estimate unobservable conversions
- Data-driven attribution model

### Amazon: Full-Funnel Conversion Tracking

- Closed-loop measurement (sees ad impression and purchase)
- No cross-site tracking needed (within Amazon ecosystem)
- Strong conversion signal from product detail views, add-to-cart
- Attribution less challenging due to first-party data

---

## Interview Angle

### How to Approach This Problem

1. **Define the conversion event** (2 min)
   - What counts as a conversion? (purchase, install, lead)
   - Attribution window?
   - Multi-touch or last-click?

2. **Address delayed feedback** (5 min)
   - Explain the problem clearly
   - Propose wait-and-label as baseline
   - Discuss time-to-event or importance weighting for production

3. **Handle class imbalance** (3 min)
   - Negative downsampling with calibration correction
   - Focal loss or weighted cross-entropy
   - Calibration evaluation

4. **Feature engineering** (5 min)
   - Click-time features (available for bidding)
   - Post-click features (available for re-scoring)
   - Be explicit about which features are available when

5. **Discuss privacy** (3 min)
   - Impact of iOS ATT, Privacy Sandbox
   - Server-side conversion tracking
   - Aggregated measurement approaches

6. **System design** (5 min)
   - Label generation pipeline
   - Training schedule (daily batch + online updates)
   - Serving latency requirements
   - A/B testing for incrementality

### Common Follow-Up Questions

| Question | Key Points |
|----------|------------|
| How do you attribute conversions across channels? | Shapley values, data-driven attribution, acknowledge complexity |
| What if conversion tracking pixel fails? | Server-side backup, probabilistic matching, imputation |
| How do you handle view-through conversions? | Separate model, careful incrementality measurement |
| How do you validate uplift models? | Randomized holdout, Qini curve, incremental revenue measurement |
| How do you handle different conversion types? | Multi-task learning, separate models per conversion type |

### Key Metrics

- **CVR (Conversion Rate)**: conversions / clicks
- **CPA (Cost Per Acquisition)**: spend / conversions
- **ROAS (Return on Ad Spend)**: revenue / spend
- **AUC-ROC**: Ranking quality for conversion prediction
- **Calibration error**: |predicted_CVR - actual_CVR|
- **Incremental conversions**: Lift from treatment vs. control (ultimate metric)

---

## Key Takeaways

1. **Delayed feedback** is the defining challenge of conversion prediction — address it explicitly in any design discussion
2. **Post-click features** are the strongest signal but create complexity around feature availability at bid time vs. scoring time
3. **Class imbalance** requires careful loss function design and calibration, not just sampling tricks
4. **Privacy changes** (iOS ATT, Privacy Sandbox) are fundamentally reshaping conversion tracking — discuss this proactively
5. **Incrementality** matters more than raw conversion prediction — the goal is to find users influenced by ads, not users who would convert anyway
6. **Attribution** affects labels, which affects models — be clear about your attribution assumptions

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is the naive approach of labeling unconverted clicks as negative problematic for conversion prediction?", "options": ["It requires too much storage for label data", "Many clicks labeled negative are actually future positives whose conversions have not yet been observed", "Negative labels are always unreliable regardless of timing", "It introduces positive label noise instead of negative"], "correct": 1, "explanation": "Conversions can occur hours to days after a click. Labeling a click as negative simply because no conversion has been observed yet within the training window introduces massive label noise, as some negatives are really delayed positives."}, {"question": "What is uplift in the context of conversion prediction, and why does it matter?", "options": ["Uplift is the difference between predicted and actual conversion rates for model calibration", "Uplift = P(convert | shown ad) - P(convert | not shown ad), measuring conversions caused by the ad rather than organic behavior", "Uplift measures the improvement in model AUC after retraining", "Uplift is the increase in click-through rate from showing more ads"], "correct": 1, "explanation": "Uplift measures the incremental effect of showing an ad. A user with high conversion probability but low uplift would convert anyway (organic converter). Targeting high-uplift users maximizes the return on ad spend."}, {"question": "How does the Shapley value approach assign attribution credit across multiple ad touches?", "options": ["It gives all credit to the last click before conversion", "It assigns credit based on each touch marginal contribution averaged over all possible orderings of touches", "It distributes credit equally across all touches", "It gives more credit to the earliest touch in the journey"], "correct": 1, "explanation": "Shapley values from cooperative game theory compute each touch credit by measuring its marginal contribution to conversion probability across all possible subsets and orderings. This is principled but computationally expensive, often approximated via Monte Carlo sampling."}, {"question": "Why must post-click features (like time on site, add-to-cart) be used carefully in conversion prediction models?", "options": ["Post-click features are always noisy and unreliable", "They are only available after the click occurs, creating a data leakage risk if used for pre-click bid optimization", "Post-click features have too many missing values to be useful", "Regulations prohibit using post-click data in ML models"], "correct": 1, "explanation": "Post-click features like pages viewed and add-to-cart are highly predictive but only available after the user clicks. Using them for bid optimization (which happens before the click) would leak future information. They are appropriate for post-click re-scoring but not for pre-click bidding."}, {"question": "What is the formula for correcting predicted probabilities after negative downsampling with retention rate r?", "options": ["corrected_p = p * r", "corrected_p = p / (p + (1-p) / r)", "corrected_p = p + (1 - r)", "corrected_p = p / r"], "correct": 1, "explanation": "When a fraction r of negatives is kept, the model output p must be recalibrated. The correction formula p / (p + (1-p) / r) adjusts the predicted probability back to the true distribution, accounting for the fact that fewer negatives were seen during training."}]'></div>
