---
title: Two-Sided Marketplace Matching
tags:
  - ml-system-design
  - marketplace
  - two-sided-marketplace
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Two-Sided Marketplace Matching

## Problem Statement

Design a real-time matching system for a two-sided marketplace like ride-sharing (Uber/Lyft) or accommodation (Airbnb) that optimally pairs supply with demand while balancing multiple objectives.

???+ eli5 "🧸 Explain Like I'm 5"
    Two-sided marketplace matching is the algorithm that decides which Uber driver goes to which passenger right now, in real time, for millions of simultaneous requests. A greedy "nearest driver" rule works okay, but an optimal system thinks a few moves ahead: assigning a slightly farther driver now might leave a closer driver available for a more urgent future request. The ML challenge is solving this combinatorial assignment problem fast enough that decisions happen in seconds, not minutes.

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

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Matching as Optimization

### Bipartite Matching

Classic problem: match riders to drivers to minimize total pickup time.

```text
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

```text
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

```text
P(cancel | rider_features, driver_features, wait_time, ETA)
```

High cancellation probability → prefer alternative match.

### Conversion Probability (Airbnb)

```text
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

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Key Design Decisions

| Decision | Options | Tradeoff |
|----------|---------|----------|
| Matching frequency | Per-request vs batched | Latency vs optimality |
| Candidate pool | Radius-based vs zone-based | Quality vs speed |
| Scoring | Online vs pre-computed | Freshness vs latency |
| Optimization | Greedy vs global | Speed vs quality |

### Geospatial Indexing

```text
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

```text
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

```text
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

linkStyle default stroke:#888,stroke-width:1.5px;
```

No single solution dominates — choose based on business priorities.

---

## Network Effects

Two-sided marketplaces have strong network effects:

```text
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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why can&#39;t ride-sharing platforms use the Hungarian algorithm for real-time matching?", "options": ["The Hungarian algorithm is incorrect for bipartite matching", "The Hungarian algorithm is O(n³) and too slow for real-time matching at thousands of matches per second", "The Hungarian algorithm only works for one-to-many matching", "The Hungarian algorithm requires all riders to arrive before matching"], "correct": 1, "explanation": "The Hungarian algorithm finds optimal bipartite matching in O(n³), which is too slow for real-time systems processing thousands of matches per second. Online matching algorithms (greedy, ranking) trade optimality for speed, achieving competitive ratios of 0.5-0.63."}, {"question": "What geospatial indexing system does Uber use for matching riders to drivers?", "options": ["Geohash", "Quadtree", "H3 — hexagonal hierarchical spatial index", "R-tree"], "correct": 2, "explanation": "Uber uses H3, a hexagonal hierarchical spatial index. Hexagons provide uniform neighbor distances (unlike squares in geohash), efficient spatial queries, and hierarchical resolution levels. H3 is Uber&#39;s standard for all location-based matching and pricing."}, {"question": "What is the network effect problem in two-sided marketplaces?", "options": ["Network effects don&#39;t exist in marketplaces", "More drivers → shorter wait → more riders → more earnings → more drivers (positive loop); fewer drivers → longer wait → fewer riders → less earnings → fewer drivers (negative loop)", "Network effects only apply to social networks", "Marketplaces don&#39;t have feedback loops"], "correct": 1, "explanation": "Two-sided marketplaces have strong network effects: supply attracts demand and demand attracts supply. The chicken-and-egg problem (need supply to attract demand, need demand to attract supply) requires subsidies, geographic focus, or single-player mode during cold start."}, {"question": "What multi-objective trade-off must ride-sharing matching balance?", "options": ["Only minimizing rider wait time", "Minimizing rider wait time, maximizing driver utilization, maximizing match quality, minimizing dead miles, and ensuring geographic fairness", "Only maximizing driver earnings", "Only maximizing match quality"], "correct": 1, "explanation": "Matching must simultaneously optimize: rider wait time (high weight), driver utilization (medium), match quality (medium), dead miles (low), and fairness (constraint). No single solution dominates — the choice depends on business priorities and market conditions."}, {"question": "How does surge pricing help balance supply and demand?", "options": ["It only increases revenue for the platform", "It attracts drivers from nearby zones, reduces demand from price-sensitive riders, and rebalances the market naturally through price signals", "It has no effect on supply and demand", "It only punishes riders for high demand"], "correct": 1, "explanation": "Surge pricing serves as an implicit incentive mechanism: higher prices attract more drivers to high-demand areas while reducing demand from price-sensitive riders. This rebalances supply and demand without requiring direct subsidies from the platform."}]'></div>

<div class="flashcard-deck" data-deck-id="two-sided-marketplace-matching" data-cards='[{"front": "What is the core matching problem in two-sided marketplaces?", "back": "Connect supply (sellers, drivers, hosts) with demand (buyers, riders, guests) efficiently. The match must satisfy both sides: buyer gets relevant items, seller gets reasonable requests."}, {"front": "What is the liquidity challenge in marketplaces?", "back": "A marketplace without enough supply or demand on either side fails to attract participants. The matching system must optimize for liquidity: reducing time-to-match and increasing fill rate."}, {"front": "How does the matching algorithm balance multiple objectives?", "back": "Multi-objective optimization maximizes relevance (good matches), fairness (all sellers get exposure), diversity (varied recommendations), and platform health (long-term retention). Weights are tuned via experiments."}, {"front": "What is the allocation problem in dispatch marketplaces (Uber, DoorDash)?", "back": "Each request must be assigned to the best available provider in real-time. The allocation considers proximity, provider workload, expected completion time, and system-level efficiency (batching nearby requests)."}, {"front": "How does the system handle real-time matching at scale?", "back": "Geospatial indexing for proximity search, bipartite graph matching algorithms (Hungarian, Kuhn-Munkres) for optimal assignment, and batching strategies to balance latency with allocation quality."}, {"front": "What fairness considerations apply to marketplace matching?", "back": "Provider fairness (even workload distribution), geographic fairness (all areas served), customer fairness (no discrimination based on demographics), and transparency (why was a request or provider selected)."}, {"front": "How are marketplace matching systems evaluated?", "back": "Acceptance rate (providers accept requests), time-to-match, fill rate (requests matched successfully), utilization (provider idle time), cancellation rate, and user satisfaction scores."}]'></div>
