# How DoorDash Does ML

DoorDash connects consumers, merchants, and dashers in a three-sided marketplace. ML powers every aspect: ETA prediction, search ranking, fraud detection, logistics optimization, and demand forecasting. DoorDash processes millions of deliveries daily across 25+ countries.

---

## The Three-Sided Marketplace

Unlike ride-sharing (two-sided), DoorDash must optimize for three stakeholders:

| Stakeholder | Key ML Need |
|-------------|-------------|
| Consumer | Accurate ETA, relevant search, fair pricing |
| Merchant | Order prediction, prep time estimation, demand visibility |
| Dasher | Efficient routes, fair pay, optimal assignments |

```mermaid
graph TD
    A[Consumer Order] --> B[ML Pipeline]
    C[Merchant Menu] --> B
    D[Dasher Location] --> B
    E[Demand Signal] --> B
    B --> F[Search Ranking]
    B --> G[ETA Prediction]
    B --> H[Dasher Assignment]
    B --> I[Fraud Detection]
```

---

## ETA Prediction

### The Multi-Leg Problem

Delivery ETA is harder than ride-sharing ETA because it involves **multiple sequential legs**:

```mermaid
graph TD
    A[Order Placed] --> B[Dasher Assignment]
    B --> C[Drive to Restaurant]
    C --> D[Wait for Food]
    D --> E[Pickup]
    E --> F[Drive to Customer]
    F --> G[Deliver]
```

Each leg has different prediction challenges:
- **Drive to restaurant**: Traffic, dasher location
- **Wait for food**: Merchant prep time (varies wildly)
- **Drive to customer**: Traffic, distance, building access

### ETA Model Architecture

| Component | Model | Input |
|-----------|-------|-------|
| Drive time | Graph neural network | Road network, traffic |
| Merchant prep time | Gradient boosted trees | Order size, merchant load, time of day |
| Handoff time | Regression | Building type, floor, parking |
| Total ETA | Sum of legs + calibration | All above + uncertainty |

### Merchant Prep Time Estimation

This is the hardest leg to predict:

| Signal | Importance |
|--------|------------|
| Merchant-reported prep time | High (but often inaccurate) |
| Historical prep time for similar orders | High |
| Current kitchen load (active orders) | High |
| Order complexity (item count, customization) | Medium |
| Time of day / day of week | Medium |

### Calibration

DoorDash calibrates ETAs so that:
- **P50 ETAs** (median) are used for customer-facing estimates
- **P90 ETAs** are used for dasher assignment decisions
- The system tracks calibration curves and adjusts continuously

---

## Search Ranking

### Restaurant Ranking

When a consumer searches "pizza", hundreds of restaurants may match. The ranker must consider:

| Factor | Signal |
|--------|--------|
| Relevance | Query-restaurant match |
| Quality | Ratings, reviews, completion rate |
| ETA | Delivery time estimate |
| Price | Delivery fee, menu prices |
| Selection | Menu breadth, item availability |
| Personalization | Past orders, preferences |

### Menu Item Ranking

Within a restaurant, items must also be ranked:

```mermaid
graph LR
    A[Restaurant Page] --> B[Item Ranking Model]
    C[User History] --> B
    D[Item Popularity] --> B
    E[Item Margins] --> B
    B --> F[Ranked Menu]
```

### Learning-to-Rank

DoorDash uses **LambdaMART** for restaurant ranking:

```
Training data: (query, restaurant, features, label)
Label: ordered > added_to_cart > viewed > not_clicked
```

The ranking objective balances:
- Consumer conversion rate
- Average order value
- Delivery efficiency

---

## Fraud Detection

### Fraud Types

| Type | Description | Impact |
|------|-------------|--------|
| Payment fraud | Stolen credit cards | Financial loss |
| Promotion abuse | Multiple accounts, fake referrals | Marketing waste |
| Dasher fraud | GPS spoofing, order theft | Customer trust |
| Merchant fraud | Fake orders, inflated prices | Platform integrity |

### Detection Pipeline

```mermaid
graph TD
    A[Transaction] --> B[Feature Extraction]
    B --> C[Rule Engine]
    B --> D[ML Model]
    C --> E[Risk Score]
    D --> E
    E --> F{Decision}
    F -->|Low| G[Approve]
    F -->|Medium| H[Flag for Review]
    F -->|High| I[Block]
```

### Feature Engineering for Fraud

| Feature Category | Examples |
|------------------|---------|
| Velocity | Orders in last hour/day, address frequency |
| Device | Device fingerprint, app version, OS |
| Behavioral | Browsing patterns, order timing |
| Network | Shared payment methods, referral chains |
| Geospatial | Delivery address risk, GPS consistency |

### Promotion Abuse Detection

DoorDash runs many promotions. Abuse patterns include:
- **Multi-accounting**: Same device, different accounts
- **Referral farming**: Fake signups for referral credits
- **Address manipulation**: Using different addresses for first-time offers

Detection uses **graph analysis** — building a network of accounts, devices, and addresses to find clusters of abuse.

---

## Logistics Optimization

### Delivery Batching

When multiple orders are nearby, DoorDash batches them for a single dasher:

```mermaid
graph TD
    A[Order 1: Restaurant A] --> D[Batching Algorithm]
    B[Order 2: Restaurant B] --> D
    C[Order 3: Restaurant A] --> D
    D --> E[Optimal Batch]
    E --> F[Dasher Assignment]
```

### Batching Algorithm

The batching model considers:

| Factor | Weight |
|--------|--------|
| Restaurant proximity | High |
| Delivery route efficiency | High |
| Customer ETA tolerance | Medium |
| Food temperature impact | Medium |
| Dasher capacity | Low |

### Dasher Assignment

Each delivery must be assigned to the optimal dasher:

| Factor | Signal |
|--------|--------|
| Proximity | Dasher distance to restaurant |
| Direction | Dasher's current delivery route |
| Rating | Dasher quality score |
| Acceptance rate | Likelihood of accepting |
| Capacity | Current batch size |

### Route Optimization

Once a batch is assigned, the route must be optimized:

```mermaid
graph LR
    A[Dasher Location] --> B[Restaurant 1]
    B --> C[Restaurant 2]
    C --> D[Customer 1]
    D --> E[Customer 2]
```

This is a variant of the **Traveling Salesman Problem** solved with heuristics (nearest neighbor + 2-opt improvement).

---

## Demand Forecasting

### Why Demand Forecasting Matters

| Use Case | Forecast Horizon |
|----------|------------------|
| Dasher supply planning | Hours ahead |
| Merchant prep scheduling | Hours ahead |
| Marketing campaigns | Days ahead |
| Capacity planning | Weeks ahead |

### Forecasting Model

```mermaid
graph TD
    A[Historical Orders] --> D[Demand Model]
    B[Weather] --> D
    C[Events/Holidays] --> D
    E[Promotions] --> D
    F[Day of Week] --> D
    D --> G[Order Volume Forecast]
    G --> H[Dasher Supply Planning]
    G --> I[Merchant Notifications]
```

### Model Architecture

DoorDash uses **temporal fusion transformers** for demand forecasting:

| Component | Purpose |
|-----------|---------|
| Static inputs | Geography, merchant type |
| Known future inputs | Holidays, promotions, weather |
| Observed inputs | Historical order volume |
| Temporal attention | Capture multi-horizon patterns |

### Granularity

Forecasts are produced at multiple granularities:
- **Geographic**: Market → submarket → zone → merchant
- **Temporal**: 15-min → hourly → daily → weekly
- **Product**: DoorDash → DashPass → grocery → convenience

---

## ML Infrastructure

### Feature Store

| Requirement | Solution |
|-------------|----------|
| Real-time features | Streaming computation (Flink) |
| Batch features | Spark jobs on data warehouse |
| Feature serving | Low-latency key-value store |
| Feature reuse | Shared feature catalog |

### Model Serving

| Model Type | Serving Pattern |
|------------|-----------------|
| Real-time (ETA, search) | Online inference, < 50ms |
| Near real-time (fraud) | Streaming inference, < 500ms |
| Batch (demand forecast) | Scheduled jobs, hourly/daily |

### Experimentation

| Platform Feature | Purpose |
|------------------|---------|
| A/B testing | Causal impact measurement |
| Multi-armed bandits | Dynamic traffic allocation |
| Holdout groups | Long-term impact measurement |

---

## Key Papers and Blog Posts

| Paper / Post | Key Contribution |
|--------------|-----------------|
| "DeepETA at DoorDash" (2022) | Multi-leg delivery time prediction |
| "Search Ranking at DoorDash" (2020) | Restaurant ranking with LambdaMART |
| "ML at DoorDash" (blog series) | Platform overview and use cases |
| "Demand Forecasting at DoorDash" (2021) | Temporal fusion transformers for order volume |
| "Fraud Detection at DoorDash" (blog) | Multi-signal fraud prevention |
| "Logistics Optimization at DoorDash" (2020) | Batching and routing algorithms |

---

## Interview Takeaways

1. **Three-sided marketplace** optimization is harder than two-sided — every decision affects consumers, merchants, and dashers
2. **Multi-leg ETA** requires modeling each leg separately, then composing — merchant prep time is the hardest leg
3. **Delivery batching** is a combinatorial optimization problem — greedy heuristics work well in practice
4. **Promotion abuse** is best detected via graph analysis of account-device-address networks
5. **Demand forecasting** at multiple granularities (time, geography, product) enables targeted supply planning

---

## Common Interview Questions

- Design DoorDash's ETA prediction system
- How would you batch multiple deliveries efficiently?
- Design a fraud detection system for a food delivery platform
- How would you forecast order volume for a new market?
- Design the search ranking system for restaurant discovery
