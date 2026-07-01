# Two-Sided Marketplace Matching

## Problem Statement

Design a real-time matching system for a two-sided marketplace like ride-sharing (Uber/Lyft) or accommodation (Airbnb) that optimally pairs supply with demand while balancing multiple objectives.

---

## Why It Matters

| Marketplace | Matching Speed | Scale | Key Metric |
|------------|---------------|-------|------------|
| Uber/Lyft | Seconds | 100K+ concurrent | Pickup time, match rate |
| Airbnb | Minutes to days | Millions of listings | Booking conversion |
| Instacart | Minutes | Per-store batches | Delivery time, accuracy |
| TaskRabbit | Minutes to hours | Task-specific | Task completion rate |

---

## System Architecture

```mermaid
flowchart TD
    subgraph Demand Side
        A[Rider Request] --> D[Matching Engine]
        B[Search Query] --> D
    end

    subgraph Supply Side
        C1[Available Drivers] --> D
        C2[Available Listings] --> D
    end

    subgraph Matching Engine
        D --> E[Candidate Generation]
        E --> F[ML Scoring]
        F --> G[Optimization]
        G --> H[Match Decision]
    end

    subgraph ML Models
        F --> F1[ETA Prediction]
        F --> F2[Match Quality]
        F --> F3[Cancellation Prob]
        F --> F4[Conversion Prob]
    end

    subgraph Feedback
        H --> I[Match Outcome]
        I --> J[Model Retraining]
        J --> F
    end

    style G fill:#f9f,stroke:#333
    style F fill:#bbf,stroke:#333
```

---

## Matching as Optimization

### Bipartite Matching

Classic problem: match riders to drivers to minimize total pickup time.

```
Given:
  Riders R = {r1, r2, ..., rn}
  Drivers D = {d1, d2, ..., dm}
  Cost matrix C[i][j] = cost of matching ri to dj

Find matching M ⊆ R × D minimizing Σ C[i][j] for (i,j) ∈ M
```

### Hungarian Algorithm

- Finds optimal bipartite matching in O(n³)
- Works for one-to-one matching
- Too slow for real-time at scale (thousands/sec)

### Online Matching

Real-time matching can't wait for all riders to arrive:
- Riders arrive one at a time
- Must match immediately or lose the request
- Drivers may leave if unmatched too long

**Algorithms:**
| Algorithm | Description | Competitive Ratio |
|----------|------------|-------------------|
| Greedy | Match to nearest available | 0.5 |
| Balance | Match to balance supply/demand | 0.5 |
| Ranking | Random rankings, greedy match | 1 - 1/e ≈ 0.63 |
| Recourse | Allow re-matching | Higher, but complex |

---

## ML Components

### Match Quality Prediction

Predict the quality of a rider-driver match:

```
P(good_match | rider_features, driver_features, context)
```

| Feature | Description |
|---------|------------|
| Rider pickup location | Lat/long, zone |
| Driver current location | Lat/long, heading |
| Distance to pickup | Meters |
| Driver rating | 1-5 stars |
| Rider rating | 1-5 stars |
| Time of day | Rush hour, late night |
| Weather | Rain increases demand |

### ETA Prediction

Predict pickup time for each possible driver-rider pair (see [ETA Prediction](../forecasting-and-planning/eta-prediction.md)).

### Cancellation Probability

```
P(cancel | rider_features, driver_features, wait_time, ETA)
```

High cancellation probability → prefer alternative match.

### Conversion Probability (Airbnb)

```
P(booking | guest_features, listing_features, search_context)
```

Optimize for bookings, not just clicks.

---

## Real-Time Matching at Scale

### Architecture for Thousands of Matches per Second

```mermaid
flowchart LR
    A[Rider Request] --> B[Geospatial Index]
    B --> C[Candidate Retrieval]
    C --> D[Batch Scoring]
    D --> E[Optimization]
    E --> F[Match Assignment]
    F --> G[Notify Driver + Rider]
```

### Key Design Decisions

| Decision | Options | Tradeoff |
|----------|---------|----------|
| Matching frequency | Per-request vs batched | Latency vs optimality |
| Candidate pool | Radius-based vs zone-based | Quality vs speed |
| Scoring | Online vs pre-computed | Freshness vs latency |
| Optimization | Greedy vs global | Speed vs quality |

### Geospatial Indexing

```
Options:
- Quadtree: Hierarchical spatial partitioning
- H3 (Uber): Hexagonal hierarchical spatial index
- Geohash: Base-32 encoded geographic area
- R-tree: Spatial indexing for range queries
```

**Interview tip**: H3 is Uber's standard. Mention it by name.

---

## Supply-Demand Balancing

### Surge Pricing Integration

When demand exceeds supply in a zone:
1. Increase price (surge multiplier)
2. Attract drivers from nearby zones
3. Reduce demand from price-sensitive riders
4. Rebalance naturally

### Driver Repositioning

Proactively suggest drivers move to anticipated high-demand areas:

```
Recommendation = argmax_zone (expected_demand - current_supply) * surge_multiplier
Subject to: driver willingness, distance constraint
```

### Incentive Design

| Incentive | Goal | Cost |
|-----------|------|------|
| Surge pricing | Attract supply, reduce demand | Revenue-neutral |
| Driver bonus | Move drivers to target zones | Direct cost |
| Quest bonuses | Encourage more hours | Direct cost |
| Rider coupons | Stimulate demand in low areas | Direct cost |

---

## Multi-Objective Optimization

Matching must balance multiple goals simultaneously:

| Objective | Weight | Metric |
|-----------|--------|--------|
| Minimize rider wait time | High | Average pickup ETA |
| Maximize driver utilization | Medium | % time with passenger |
| Maximize match quality | Medium | Rating, tip probability |
| Minimize dead miles | Low | Empty driving distance |
| Fairness | Constraint | Equal service across areas |

### Optimization Formulation

```
max  w1 * match_quality + w2 * driver_utilization - w3 * pickup_time
s.t. every rider gets a match within max_wait_time
     driver workload balanced
     fairness constraints (geographic, demographic)
```

### Pareto Frontier

```mermaid
graph LR
    A[Min Wait Time] --- B[Max Utilization]
    B --- C[Max Quality]
    C --- A
```

No single solution dominates — choose based on business priorities.

---

## Network Effects

Two-sided marketplaces have strong network effects:

```
More drivers → shorter wait → more riders → more earnings → more drivers
Fewer drivers → longer wait → fewer riders → less earnings → fewer drivers
```

### Chicken-and-Egg Problem

- Need supply to attract demand
- Need demand to attract supply
- Solutions: subsidies, geographic focus, single-player mode

### Critical Mass

| Phase | Strategy |
|-------|---------|
| Cold start | Subsidize supply, focus on small geography |
| Growth | Expand geography, reduce subsidies |
| Mature | Optimize matching efficiency, diversify |

---

## Evaluation Metrics

| Metric | Description | Target |
|--------|------------|--------|
| Match rate | % requests matched | > 95% |
| Average pickup time | Time from request to pickup | < 5 min |
| Driver utilization | % time with passenger | > 60% |
| Cancellation rate | % matches cancelled | < 5% |
| Conversion rate | % searches → booking (Airbnb) | > 5% |
| Throughput | Matches per second | > 1000/sec |

---

## Real-World Systems

### Uber

- H3 hex grid for spatial indexing
- Bipartite matching with ML-predicted ETAs
- Surge pricing for supply-demand balancing
- Driver repositioning suggestions
- Multi-modal matching (rides, eats, freight)

### Airbnb

- Search ranking = matching guests to listings
- ML models: booking probability, review score prediction
- Instant Book vs request-to-book
- Smart pricing suggestions for hosts

### Instacart

- Batch matching: group orders for efficiency
- Shopper assignment: consider store layout, shopper skill
- Real-time re-optimization as orders arrive

---

## Interview Tips

1. **Start with the business objective** — what does a "good match" mean?
2. **Decompose the problem** — candidate generation → scoring → optimization
3. **Discuss online vs offline matching** — real-time constraints matter
4. **Mention geospatial indexing** — H3, geohash, quadtree
5. **Address supply-demand balancing** — surge, incentives, repositioning
6. **Don't forget fairness** — geographic equity, demographic fairness
7. **Know the scale** — thousands of matches per second, < 100ms latency
8. **Have real examples** — Uber matching, Airbnb search ranking

---

## Common Pitfalls

- Optimizing only for rider experience (ignoring driver utilization)
- Ignoring network effects (supply-demand feedback loops)
- Not handling the cold-start problem (new markets, new users)
- Over-optimizing locally (good match now, bad for market balance)
- Ignoring fairness (some areas consistently underserved)
- Not handling failures gracefully (what if match fails? retry logic)

---

## Key References

- **Online Matching**: Mehta, "Online Matching and Ad Allocation" (2013)
- **Uber Matching**: "The Uber Engineering Tech Stack" (Uber Blog)
- **Airbnb Search**: "Machine Learning-Powered Search Ranking of Airbnb Experiences" (Airbnb Engineering)
- **H3**: Uber's hexagonal hierarchical spatial index
- **Bipartite Matching**: Kuhn, "The Hungarian Method" (1955)
