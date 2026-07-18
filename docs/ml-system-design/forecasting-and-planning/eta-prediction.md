---
title: ETA Prediction System
tags:
  - ml-system-design
  - forecasting
  - eta-prediction
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# ETA Prediction System

## Problem Statement

Design an ETA prediction system for ride-sharing or food delivery that decomposes the problem into route ETA, preparation time, and wait time, providing accurate and calibrated time estimates to users.

???+ eli5 "🧸 Explain Like I'm 5"
    When Uber says "your driver arrives in 4 minutes," it's combining three separate predictions: how long to drive to you (depends on traffic right now), how long the driver takes to start moving (are they parked or in motion?), and a safety cushion for uncertainty. Getting this accurate matters because users plan around it — too optimistic and they're annoyed, too pessimistic and they don't order at all.

---

## Why It Matters

| Domain | ETA Accuracy Target | Business Impact |
|--------|-------------------|-----------------|
| Ride-sharing (Uber/Lyft) | MAE < 2 min at 15-min ETA | Rider trust, driver utilization |
| Food delivery (DoorDash) | MAE < 3 min at 30-min ETA | Customer satisfaction, repeat orders |
| Logistics (FedEx/UPS) | ±5% of total delivery time | Customer experience, planning |

Users are more sensitive to **late** predictions than early ones — asymmetric loss matters.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Input Features
        A[Route / Map Data] --> F
        B[Real-time Traffic] --> F
        C[Historical Patterns] --> F
        D[Weather] --> F
        E[Driver / Courier State] --> F
    end

    subgraph ETA Decomposition
        F --> G[Route ETA Model]
        F --> H[Pickup Wait Model]
        F --> I[Prep Time Model]
        F --> J[Dropoff Time Model]
    end

    subgraph Aggregation
        G --> K[Total ETA]
        H --> K
        I --> K
        J --> K
    end

    K --> L[Calibration Layer]
    L --> M[User-Facing ETA Display]

    L --> N[Confidence Interval]
    N --> M

    style G fill:#f9f,stroke:#333
    style L fill:#bbf,stroke:#333

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## ETA Decomposition

### Ride-Sharing (Uber/Lyft)

```text
Total ETA = Pickup Wait + Trip Duration

Pickup Wait = f(driver_supply, demand, distance_to_nearest_driver)
Trip Duration = f(route_length, traffic, road_type, time_of_day)
```

### Food Delivery (DoorDash)

```text
Total ETA = Pickup Wait + Prep Time + Delivery Duration + Dropoff Time

Pickup Wait = time until dasher arrives at restaurant
Prep Time = restaurant food preparation time
Delivery Duration = restaurant → customer drive time
Dropoff Time = parking, walking to door
```

**Interview tip**: Decomposing ETA into sub-components is the single most important design decision. It enables targeted modeling and better error analysis.

---

## Feature Engineering

### Route Features

| Feature | Description | Importance |
|---------|------------|------------|
| Distance (km) | Total route distance | High |
| Number of turns | Intersection complexity | Medium |
| Road type mix | Highway vs local road ratio | High |
| Elevation changes | Uphill segments | Low |
| Speed limit | Per-segment speed limits | Medium |

### Real-Time Traffic

| Feature | Description | Source |
|---------|------------|--------|
| Current speed per segment | Live probe data | GPS traces from fleet |
| Speed ratio | Current speed / free-flow speed | Derived |
| Congestion level | Categorical per road segment | Traffic APIs |
| Incident flags | Accidents, construction | External feeds |
| Time since last update | Staleness indicator | System metadata |

### Temporal Features

| Feature | Encoding |
|---------|----------|
| Hour of day | Cyclical (sin/cos) |
| Day of week | One-hot or cyclical |
| Is holiday | Binary |
| Is event (stadium, concert) | Binary + proximity |
| Minutes since midnight | Continuous |

### Context Features

| Feature | Domain |
|---------|--------|
| Weather (rain, snow, temperature) | All |
| Driver rating | Ride-sharing |
| Restaurant prep speed history | Food delivery |
| Number of items in order | Food delivery |
| Surge multiplier | Ride-sharing |

---

## Model Architectures

### Segment-Level Prediction

Break route into road segments. Predict speed/time for each:

```text
Route ETA = Σ (segment_length_i / predicted_speed_i)
```

Each segment prediction uses:
- Segment features (road type, speed limit)
- Real-time traffic for that segment
- Temporal context

**Model**: Gradient boosted trees per segment, or a graph neural network over the road network.

### Graph Neural Network Approach

Model the road network as a graph:
- **Nodes**: Intersections
- **Edges**: Road segments with features (length, speed limit, road type)
- **Edge weights**: Predicted travel time

```mermaid
flowchart LR
    A[Road Network Graph] --> B[GNN Encoder]
    C[Real-time Traffic] --> B
    D[Temporal Features] --> B
    B --> E[Edge-level Travel Time]
    E --> F[Route Aggregation]
    F --> G[Total ETA]

linkStyle default stroke:#888,stroke-width:1.5px;
```

GNNs can propagate traffic information spatially — congestion on one road affects adjacent roads.

### DeepETA (Uber)

Uber's approach decomposes ETA into:

1. **Map matching**: Snap GPS to road segments
2. **Route inference**: Predict likely route (not just shortest)
3. **Segment-level time**: ML per segment
4. **Global correction**: Adjust for overall conditions

Key innovation: **multi-hypothesis routing** — predict multiple possible routes and weight by likelihood.

### DoorDash Approach

1. **Prep time model**: Restaurant-specific, order-size-aware, time-of-day adjusted
2. **Dasher model**: Time for dasher to reach restaurant (depends on assignment)
3. **Delivery model**: Restaurant → customer with traffic
4. **Calibration**: Post-hoc isotonic regression to fix systematic bias

---

## Real-Time Updates

ETA is not static — it must update as conditions change:

```text
t=0: Order placed, initial ETA = 35 min
t=5:  Dasher assigned, ETA updated = 32 min
t=15: Food ready, ETA updated = 22 min
t=20: Dasher en route, ETA updated = 12 min
t=30: Delivered
```

### Update Strategy

| Trigger | Action |
|---------|--------|
| New traffic data | Re-predict route ETA |
| Dasher assigned | Update pickup wait component |
| Order status change | Update prep time component |
| Route deviation | Re-route and re-estimate |

---

## Multi-Modal ETA

For platforms offering multiple transport modes:

| Mode | Special Considerations |
|------|----------------------|
| Driving | Traffic, parking, tolls |
| Walking | Elevation, pedestrian paths, crosswalks |
| Cycling | Bike lanes, elevation, bike availability |
| Transit | Schedules, transfers, walking to/from stops |
| Rideshare | Pickup wait + trip duration |

Each mode needs its own model, but shared features (time of day, weather) can be reused.

---

## Evaluation Metrics

### Point Accuracy

| Metric | Formula | Typical Target |
|--------|---------|---------------|
| MAE | mean(\|actual - predicted\|) | < 2 min for 15-min trips |
| MAPE | mean(\|error\| / actual) * 100 | < 15% |
| RMSE | sqrt(mean(error²)) | < 3 min for 15-min trips |

### Percentile Accuracy

| Metric | Description |
|--------|------------|
| P50 error | Median absolute error |
| P90 error | 90th percentile error (worst cases) |
| P95 error | 95th percentile error |

### Calibration

| Metric | Description |
|--------|------------|
| Coverage | % of actuals falling within predicted interval |
| Reliability diagram | Predicted probability vs observed frequency |
| Over/under-prediction ratio | Bias direction |

### User-Perceived Accuracy

Users care about:
1. **On-time rate**: % of deliveries arriving by the ETA shown at order time
2. **ETA stability**: How much does the ETA change between updates?
3. **Worst-case experience**: P95 latency of "very late" deliveries

**Interview tip**: Always discuss asymmetric loss. Being 5 min late is worse than being 5 min early. Calibrate predictions to be slightly conservative.

---

## Calibration Layer

Raw model predictions are often biased. Add a calibration layer:

```python
# Post-hoc calibration
calibrated_eta = model_prediction * calibration_factor

# Where calibration_factor is learned from validation set
# to minimize asymmetric loss or achieve target coverage
```

### Isotonic Regression

Non-parametric calibration: learn a monotonic function mapping predicted ETA → calibrated ETA. Applied post-training.

### Conformal Prediction

For prediction intervals:
```text
1. Compute residuals on calibration set
2. For new prediction, add interval based on residual quantile
3. Guarantees coverage under exchangeability assumption
```

---

## Serving Architecture

```text
┌──────────────────────────────────────────────┐
│              ETA Service                       │
│                                                │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ Feature  │  │  Model   │  │Calibration│   │
│  │ Service  │──│ Inference │──│  Layer    │   │
│  └──────────┘  └──────────┘  └──────────┘   │
│       ▲              │              │          │
│       │              ▼              ▼          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ Traffic  │  │  Route   │  │  Client  │   │
│  │  Feed    │  │  Cache   │  │ Response │   │
│  └──────────┘  └──────────┘  └──────────┘   │
└──────────────────────────────────────────────┘

Latency target: < 100ms for initial ETA
              : < 50ms for ETA updates
```

---

## Interview Tips

1. **Always decompose** — show you understand ETA = pickup + route + prep + dropoff
2. **Discuss asymmetric loss** — being late is worse than early
3. **Mention real-time updates** — ETA should improve as more info arrives
4. **Graph neural networks** — natural fit for road networks, mention as advanced approach
5. **Calibration is critical** — model accuracy ≠ user-perceived accuracy
6. **Know the real systems** — Uber DeepETA, DoorDash prep time model
7. **Multi-modal** — mention if the platform supports different transport modes
8. **Latency constraints** — ETA must be computed in < 100ms at scale

---

## Common Pitfalls

- Predicting only point estimates without confidence intervals
- Ignoring asymmetric loss (users hate late more than early)
- Not decomposing ETA into components (harder to debug and improve)
- Static model that doesn't adapt to real-time traffic
- Ignoring calibration (model may be accurate on average but biased for specific conditions)
- Not handling edge cases (road closures, extreme weather, new roads)

---

## Key References

- **Uber DeepETA**: "DeepETA: How Uber Predicts Arrival Times" (Uber Engineering Blog, 2022)
- **DoorDash ETA**: "Predicting Delivery Time" (DoorDash Engineering Blog)
- **Graph Neural Networks for Traffic**: Li et al., "Diffusion Convolutional Recurrent Neural Network" (2018)
- **Conformal Prediction**: Vovk et al., "Algorithmic Learning in a Random World" (2005)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is decomposing total ETA into sub-components (pickup wait, prep time, route duration, dropoff time) considered the most important design decision for a delivery ETA system?", "options": ["It reduces the total number of features needed by the model", "It allows independent modeling and targeted error analysis for each component, and different components have different data sources and update frequencies", "It eliminates the need for a calibration layer", "It ensures the model always under-promises and over-delivers"], "correct": 1, "explanation": "Decomposition lets each sub-model focus on its specific signal — prep time depends on restaurant history and order size, while route duration depends on traffic and distance. Errors can be attributed to a specific component for debugging, and each component can be updated independently (e.g., traffic updates route ETA without affecting prep time)."}, {"question": "In ETA prediction, why is asymmetric loss important and how should it influence model calibration?", "options": ["It means over-predictions and under-predictions are equally costly, so MSE is the ideal loss function", "Being late is worse than being early for users, so the model should be calibrated to be slightly conservative (predict slightly longer ETAs)", "It only matters for food delivery, not ride-sharing", "Asymmetric loss refers to the difference between MAE and RMSE metrics"], "correct": 1, "explanation": "Users are more sensitive to late arrivals than early ones — a 5-minute-late delivery feels much worse than a 5-minute-early one. This means under-predicting ETA (being late) is costlier than over-predicting (being early). The calibration layer should shift predictions slightly conservative so the on-time rate meets targets."}, {"question": "How do Graph Neural Networks (GNNs) provide an advantage over segment-level gradient boosted trees for route ETA prediction?", "options": ["GNNs are faster to train and require less data", "GNNs propagate traffic information spatially through the road network graph, so congestion on one road segment informs predictions on adjacent segments", "GNNs eliminate the need for real-time traffic data entirely", "GNNs can only be used for shortest-path routing, not ETA prediction"], "correct": 1, "explanation": "By modeling the road network as a graph with intersections as nodes and road segments as edges, GNNs can learn spatial dependencies — congestion on one road naturally propagates to neighboring roads through message passing. This captures spillover effects that per-segment models miss, improving predictions especially during incidents or unusual traffic patterns."}, {"question": "What is the purpose of post-hoc isotonic regression in the calibration layer of an ETA system?", "options": ["It retrains the base model with a different loss function", "It learns a monotonic mapping from raw predicted ETA to calibrated ETA that corrects systematic bias while preserving the model&#39;s ranking", "It generates confidence intervals using conformal prediction", "It replaces the base model entirely with a simpler linear model"], "correct": 1, "explanation": "Isotonic regression fits a non-decreasing step function on a validation set that maps raw model outputs to calibrated outputs. It corrects systematic biases (e.g., the model consistently under-predicts for long trips) while preserving the relative ordering of predictions, which is important for ranking and user trust."}, {"question": "Why must an ETA service support real-time updates rather than computing ETA once at order time?", "options": ["Computing ETA once is technically impossible with current hardware", "The initial ETA has the highest uncertainty; as the order progresses (dasher assigned, food ready, en route), new information arrives that significantly improves accuracy", "Users expect the ETA to change to feel like the system is working", "Real-time updates are required by food delivery regulatory agencies"], "correct": 1, "explanation": "At order time, many unknowns remain — which dasher will be assigned, how long food preparation takes, current traffic conditions. As these become known (dasher assigned at t=5, food ready at t=15), the relevant sub-model can re-predict with higher confidence. Each status change is a trigger to update the corresponding component, progressively reducing uncertainty."}]'></div>

<div class="flashcard-deck" data-deck-id="eta-prediction" data-cards='[{"front": "What is ETA prediction and why is it hard?", "back": "Estimated Time of Arrival predicts travel duration. It is hard because travel time depends on traffic, weather, road conditions, driver behavior, and time-of-day patterns that interact in complex ways."}, {"front": "What features are used in ETA prediction models?", "back": "Route features (distance, road type count, traffic signals), real-time traffic (speed by road segment), historical patterns (typical travel time by time-of-day/day-of-week), weather, and driver-specific speed profiles."}, {"front": "How does the system handle real-time traffic congestion?", "back": "Real-time traffic feeds (Google Maps, Waze, in-house probes) provide current speed by road segment. The model learns to weight recent traffic more heavily than historical patterns when they diverge."}, {"front": "What models are used for ETA prediction?", "back": "Gradient boosted trees (LightGBM, XGBoost) for tabular features, graph neural networks for road network structure, and transformer-based models for route sequence modeling."}, {"front": "How does the system predict ETA for routes never driven before?", "back": "Route-agnostic features (total distance, road type distribution, typical speed by road class) provide a reasonable baseline. Real-time traffic on similar road types calibrates the prediction."}, {"front": "How is ETA uncertainty quantified?", "back": "Prediction intervals (not just point estimates) communicate arrival time range. Quantile regression, Monte Carlo dropout, or ensemble variance provide uncertainty estimates."}, {"front": "How is ETA prediction evaluated?", "back": "Mean Absolute Error (MAE), median absolute percentage error (MdAPE), on-time rate (actual vs. predicted within X minutes), and user satisfaction with arrival time accuracy."}]'></div>
