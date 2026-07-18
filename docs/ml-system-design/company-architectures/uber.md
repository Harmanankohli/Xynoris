---
title: How Uber Does ML
tags:
  - ml-system-design
  - company-architectures
  - uber
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# How Uber Does ML

Uber operates one of the most complex ML ecosystems in the world — a real-time marketplace connecting millions of riders and drivers across 10,000+ cities. Every trip touches ML: pricing, matching, routing, ETA, and safety. Few companies have to solve so many distinct ML problems at once, at this scale, with this much real-time pressure.

???+ eli5 "🧸 Explain Like I'm 5"
    Every Uber ride is a chain of ML decisions: surge pricing (how much to charge right now in this area?), matching (which driver to send?), routing (best path accounting for live traffic?), ETA (when will they actually arrive?), and safety (is this trip anomalous?). All of these happen in seconds, across millions of concurrent trips worldwide. It's one of the densest concentrations of real-time ML decisions in any consumer product.

---

## The Marketplace Problem

Uber's core challenge is a **two-sided marketplace**. ML must balance:
- Rider experience (low prices, short ETAs)
- Driver earnings (high utilization, fair pay)
- Platform health (supply-demand balance, fraud prevention)

```mermaid
graph TD
    A[Rider Request] --> B[ML Pipeline]
    C[Driver Location] --> B
    D[Demand Forecast] --> B
    E[Traffic Data] --> B
    B --> F[Pricing]
    B --> G[Matching]
    B --> H[ETA]
    B --> I[Routing]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Michelangelo: Uber's ML Platform

**Michelangelo** is Uber's internal ML platform, handling the end-to-end model lifecycle.

### Platform Components

| Component | Purpose |
|-----------|---------|
| Feature Store | Centralized feature computation and serving |
| Model Training | Distributed training on Spark, Horovod, PyTorch |
| Model Registry | Versioned model artifacts with metadata |
| Model Serving | Real-time and batch inference |
| Monitoring | Data drift, model performance, alerting |

```mermaid
graph LR
    A[Data Sources] --> B[Feature Store]
    B --> C[Training Pipeline]
    C --> D[Model Registry]
    D --> E[Serving Layer]
    E --> F[Online Prediction]
    E --> G[Batch Prediction]
    F --> H[Monitoring]
    G --> H
    H --> C

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Why Michelangelo Matters

Before Michelangelo, each team built ad-hoc ML pipelines. Michelangelo standardized:
- Feature definitions (avoiding training-serving skew)
- Model deployment (from days to hours)
- Experiment tracking (reproducibility)
- Monitoring (catching model degradation)

---

## Marketplace ML

### Dynamic Pricing (Surge Pricing)

Surge pricing is not a simple multiplier. It is a **demand-supply balancing algorithm**.

```mermaid
graph TD
    A[Real-Time Demand] --> D[Pricing Model]
    B[Real-Time Supply] --> D
    C[Demand Forecast] --> D
    D --> E[Price Multiplier]
    E --> F[Rider Sees Price]
    F --> G{Rider Decision}
    G -->|Accept| H[Trip Requested]
    G -->|Decline| I[Demand Signal Adjusted]

linkStyle default stroke:#888,stroke-width:1.5px;
```

The pricing model considers:
- Current supply-demand ratio in a geo-hex
- Predicted demand (events, weather, time of day)
- Price elasticity (how demand changes with price)
- Competitor pricing
- Driver earnings targets

### Driver-Rider Matching

Matching is an **assignment optimization problem**:

| Factor | Weight |
|--------|--------|
| Pickup ETA | High |
| Trip direction alignment | Medium |
| Driver utilization | Medium |
| Rider wait time tolerance | Low |
| Driver preference (long vs short trips) | Low |

The matching algorithm runs every few seconds, processing millions of possible assignments to find near-optimal matches.

### Supply Forecasting

Uber predicts driver availability hours in advance:
- **Historical patterns**: Day of week, time of day, location
- **External signals**: Weather, events, holidays
- **Incentive response**: How drivers react to promotions

These forecasts drive **pre-positioning incentives** — nudging drivers toward areas of predicted high demand.

---

## ETA Prediction (DeepETA)

ETA is Uber's most visible ML feature. Getting it wrong erodes trust immediately.

### The DeepETA Architecture

DeepETA replaced a collection of specialized models with a **single multi-task neural network**:

| Task | Output |
|------|--------|
| Pickup ETA | Time to reach rider |
| Trip ETA | Time from pickup to dropoff |
| Delivery ETA | Time for Uber Eats delivery |

```mermaid
graph TD
    A[Route Features] --> D[Shared Encoder]
    B[Traffic Features] --> D
    C[Historical Features] --> D
    D --> E[Pickup ETA Head]
    D --> F[Trip ETA Head]
    D --> G[Delivery ETA Head]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Feature Categories

| Category | Examples |
|----------|---------|
| Route | Road segments, distance, turns, speed limits |
| Traffic | Real-time speed per road segment, congestion |
| Temporal | Time of day, day of week, holidays |
| Contextual | Weather, events, construction |
| Historical | Same-route historical ETAs |

### Key Engineering Decisions

- **Graph neural network** over the road network for spatial features
- **Real-time traffic** ingested every 30 seconds
- **Calibration**: Predicted ETAs are calibrated so "10 minutes" means 10 minutes 50% of the time
- **Uncertainty**: The model outputs a distribution, not just a point estimate

---

## Safety and Fraud

### Crash Detection

Uber detects crashes using phone sensor data:

| Signal | Usage |
|--------|-------|
| Accelerometer | Sudden deceleration |
| Gyroscope | Orientation change |
| GPS | Speed drop to zero |
| Audio | Impact sound (where permitted) |

The crash detection model must minimize false positives (annoying) while catching real incidents (liability).

### Account Fraud

| Fraud Type | Detection Approach |
|------------|-------------------|
| Account takeover | Login pattern anomalies, device fingerprinting |
| Payment fraud | Stolen credit card usage, velocity checks |
| Referral abuse | Fake accounts, device clustering |
| Trip fraud | GPS spoofing, phantom trips |

### Driver Vetting

Before a driver can start, Uber runs ML-based checks:
- Document verification (license, insurance) via computer vision
- Background check scoring
- Continuous monitoring for new incidents

---

## Real-Time Feature Computation

### The Feature Store Challenge

Uber's feature store handles **trillions of feature values per day**.

| Requirement | Solution |
|-------------|----------|
| Low latency | In-memory serving (< 10ms) |
| Freshness | Streaming features updated every second |
| Scale | Billions of feature vectors |
| Consistency | Training-serving skew prevention |

```mermaid
graph LR
    A[Kafka Streams] --> B[Feature Computation]
    B --> C[Feature Store]
    C --> D[Online Serving]
    C --> E[Offline Training]
    F[Batch Jobs] --> C

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Streaming Infrastructure

| Component | Role |
|-----------|------|
| Apache Kafka | Event streaming backbone |
| Apache Flink | Stream processing for real-time features |
| Apache Spark | Batch feature computation |
| Pinot | Low-latency feature serving |

### Feature Engineering Patterns

| Pattern | Example | Latency |
|---------|---------|---------|
| Sliding window | Avg driver location (last 5 min) | Seconds |
| Session | Number of trips in current session | Real-time |
| Historical | Driver lifetime rating | Hours |
| Cross | Driver-demand ratio in geo-hex | Seconds |

---

## ML Model Lifecycle at Uber

```mermaid
graph TD
    A[Problem Definition] --> B[Data Collection]
    B --> C[Feature Engineering]
    C --> D[Model Development]
    D --> E[Offline Evaluation]
    E --> F[A/B Test]
    F --> G{Pass?}
    G -->|Yes| H[Production Deploy]
    G -->|No| D
    H --> I[Monitoring]
    I --> J{Drift Detected?}
    J -->|Yes| B
    J -->|No| I

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Model Types in Production

| Domain | Model Type | Framework |
|--------|-----------|-----------|
| ETA | GNN + MLP | PyTorch |
| Pricing | Logistic regression + tree ensemble | XGBoost |
| Matching | Optimization (Hungarian algorithm) | Custom |
| Fraud | Gradient boosted trees + neural | XGBoost, PyTorch |
| Demand forecast | Temporal fusion transformers | PyTorch |

---

## Key Papers and Blog Posts

| Paper / Post | Key Contribution |
|--------------|-----------------|
| "Michelangelo: ML at Uber" (2017) | End-to-end ML platform design |
| "DeepETA" (2022) | Multi-task neural network for ETA prediction |
| "Uber's Real-Time ML Platform" (2020) | Feature store and serving architecture |
| "Surge Pricing at Uber" (blog) | Dynamic pricing model overview |
| "Uber's Fraud Detection System" (blog) | Multi-layer fraud prevention |
| "Scaling ML at Uber with Michelangelo" (2018) | Platform evolution and lessons learned |

---

## Interview Takeaways

1. **Michelangelo** demonstrates the value of a unified ML platform — feature stores prevent training-serving skew, standardized deployment reduces time-to-production
2. **DeepETA** shows how to consolidate many specialized models into one multi-task model with shared representations
3. **Dynamic pricing** is a real-time optimization problem balancing multiple stakeholders
4. **Feature freshness** matters: for ETA, features must update every 30 seconds, not every day
5. **Multi-stakeholder optimization** (rider, driver, platform) is a recurring theme in marketplace ML

---

## Common Interview Questions

- Design Uber's surge pricing system
- How would you build a real-time ETA prediction system?
- Design the matching algorithm for Uber's marketplace
- How would you detect GPS spoofing in ride-sharing?
- Design a feature store that handles trillions of feature values per day

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why did Uber build Michelangelo as a unified ML platform instead of letting each team build its own pipelines?", "options": ["To standardize feature definitions, model deployment, and monitoring across teams, eliminating training-serving skew and ad-hoc tooling", "To reduce cloud infrastructure costs by sharing GPU clusters", "To centralize all ML decisions under a single team for compliance purposes", "To replace all existing models with a single monolithic model"], "correct": 0, "explanation": "Before Michelangelo, each team at Uber built bespoke ML pipelines, leading to inconsistent feature definitions, slow deployment cycles, and blind spots in monitoring. A unified platform enforces shared standards that prevent training-serving skew and reduce time-to-production from days to hours."}, {"question": "What architectural choice enables DeepETA to serve pickup ETA, trip ETA, and delivery ETA from a single model?", "options": ["Three separate neural networks trained independently and combined at serving time", "A single regression model that takes an enum flag to distinguish ETA types", "A multi-task neural network with a shared encoder and task-specific output heads", "An ensemble of gradient boosted trees with one tree per ETA task"], "correct": 2, "explanation": "DeepETA uses a shared encoder that learns common representations from route, traffic, and historical features, then branches into separate heads for each ETA task. This multi-task architecture shares knowledge across tasks while allowing each head to specialize, improving accuracy and reducing serving overhead compared to separate models."}, {"question": "Why is feature freshness especially critical for Uber’s ETA predictions compared to typical recommendation systems?", "options": ["ETA models use simpler features that degrade faster over time", "Regulatory requirements mandate real-time feature updates for transportation apps", "Uber’s feature store can only store features for 30 seconds before evicting them", "Traffic conditions change every 30 seconds, so stale features produce dangerously inaccurate ETAs"], "correct": 3, "explanation": "Road conditions, congestion, and driver availability fluctuate rapidly. An ETA computed with features that are even a few minutes stale can be off by a large margin, eroding user trust. This is why Uber ingests real-time traffic data every 30 seconds and computes streaming features with second-level latency."}, {"question": "What problem does pre-positioning incentives solve in Uber’s marketplace ML?", "options": ["Reducing the cost of surge pricing during peak demand", "Preventing drivers from cherry-picking only long-distance trips", "Ensuring all drivers receive equal earnings regardless of location", "Nudging drivers toward areas of predicted high demand before riders request rides, reducing ETAs and improving supply-demand balance"], "correct": 3, "explanation": "By forecasting demand hours in advance using historical patterns, weather, and events, Uber can issue targeted incentives that move drivers toward high-demand areas proactively. This reduces rider wait times, smooths supply-demand imbalance, and lowers the need for aggressive surge pricing."}, {"question": "What is the key engineering trade-off in Uber’s crash detection model?", "options": ["Minimizing false positives to avoid annoying riders while ensuring real crashes are detected for safety and liability reasons", "Balancing model accuracy against the cost of phone battery drain from sensor usage", "Choosing between GPS-only detection and accelerometer-only detection for cost reasons", "Deciding whether to use cloud-based or on-device inference for latency reasons"], "correct": 0, "explanation": "False positives—triggering crash alerts when no accident occurred—annoy users and erode trust in the feature. False negatives—missing real crashes—create safety and liability risks. The model must be tuned to balance these asymmetric costs, using accelerometer, gyroscope, GPS, and sometimes audio signals to maximize detection accuracy while minimizing spurious alerts."}]'></div>

<div class="flashcard-deck" data-deck-id="uber" data-cards='[
  {"front": "What is Michelangelo and why did Uber build it?", "back": "Michelangelo is Uber\'s unified ML platform for the end-to-end model lifecycle, built to standardize feature definitions, model deployment, experiment tracking, and monitoring across teams."},
  {"front": "How does DeepETA consolidate multiple ETA tasks into a single model?", "back": "DeepETA uses a multi-task neural network with a shared encoder for route, traffic, and historical features, plus separate output heads for pickup ETA, trip ETA, and delivery ETA."},
  {"front": "What factors does Uber\'s dynamic pricing model consider?", "back": "The model considers current supply-demand ratio, predicted demand from events and weather, price elasticity, competitor pricing, and driver earnings targets."},
  {"front": "Why is feature freshness critical for Uber\'s ETA predictions?", "back": "ETA features like real-time traffic must update every 30 seconds — stale features produce inaccurate predictions that erode user trust immediately."},
  {"front": "How does Uber\'s matching algorithm assign drivers to riders?", "back": "Matching is an assignment optimization problem considering pickup ETA, trip direction alignment, driver utilization, rider wait time tolerance, and driver preferences, running every few seconds."},
  {"front": "What is the key challenge in Uber\'s feature store serving trillions of feature values per day?", "back": "The feature store must provide low-latency serving under 10ms, streaming freshness updated every second, billions-scale throughput, and training-serving skew prevention."},
  {"front": "How does Uber detect crashes using phone sensor data?", "back": "The crash detection model uses accelerometer (sudden deceleration), gyroscope (orientation change), GPS (speed drop to zero), and audio signals, minimizing false positives while catching real incidents."}
]'></div>



