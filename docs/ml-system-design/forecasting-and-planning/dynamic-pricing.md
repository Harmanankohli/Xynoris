# Dynamic Pricing System

## Problem Statement

Design a dynamic pricing system for ride-sharing, e-commerce, or hospitality that adjusts prices in real time based on supply, demand, competition, and customer willingness to pay.

---

## Why It Matters

| Domain | Pricing Impact | Example |
|--------|---------------|---------|
| Ride-sharing | Revenue + driver supply | Uber surge pricing |
| Airlines | Revenue per seat | Yield management |
| Hotels | Revenue per room | Seasonal + event pricing |
| E-commerce | Margin optimization | Competitor-aware pricing |
| Advertising | Cost per impression | Real-time bidding |

A 1% price improvement can translate to 10%+ profit improvement.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Inputs
        A[Demand Forecast] --> F[Pricing Engine]
        B[Supply State] --> F
        C[Competitor Prices] --> F
        D[Price Elasticity] --> F
        E[Business Rules] --> F
    end

    subgraph Pricing Engine
        F --> G{Strategy Router}
        G -->|Ride-sharing| H[Surge Pricing]
        G -->|E-commerce| I[Competitive Pricing]
        G -->|Hospitality| J[Revenue Management]
    end

    subgraph Optimization
        H --> K[Price Optimizer]
        I --> K
        J --> K
        K --> L[Constraint Checker]
        L --> M[Final Price]
    end

    subgraph Feedback
        M --> N[A/B Test Framework]
        N --> O[Conversion Tracking]
        O --> D
    end

    style K fill:#f9f,stroke:#333
    style D fill:#bbf,stroke:#333
```

---

## Surge Pricing (Ride-Sharing)

### Supply-Demand Imbalance

```
Surge Multiplier = f(demand, supply, time, location)

If demand/supply ratio > threshold → apply surge
```

### Uber's Approach

```mermaid
flowchart LR
    A[Real-time Demand] --> B[Demand/Supply Ratio]
    C[Real-time Supply] --> B
    B --> D{Above Threshold?}
    D -->|Yes| E[Compute Surge Multiplier]
    D -->|No| F[Base Price]
    E --> G[Apply Surge]
    F --> H[Display to Rider]
    G --> H
```

Key design decisions:
- **Granularity**: H3 hex cells, not city-wide
- **Smoothing**: Avoid price spikes, gradual transitions
- **Transparency**: Show multiplier to riders
- **Supply response**: Higher prices attract more drivers

### Surge Pricing Model

```python
def compute_surge(demand, supply, base_multiplier=1.0):
    ratio = demand / max(supply, 1)
    # Smooth surge function
    if ratio < 1.0:
        return base_multiplier
    elif ratio < 2.0:
        return 1.0 + 0.5 * (ratio - 1.0)
    else:
        return min(1.0 + 0.5 + 1.0 * (ratio - 2.0), MAX_SURGE)
```

---

## Revenue Management (Airlines/Hotels)

### Concepts

| Concept | Description |
|---------|------------|
| Capacity Allocation | How many seats/rooms to sell at each price point |
| Overbooking | Sell more than capacity (expect cancellations) |
| Fare Classes | Multiple price tiers for the same product |
| Dynamic Availability | Open/close fare classes based on demand |

### Expected Marginal Seat Revenue (EMSR)

```
For each fare class j:
    EMSR_j = p_j * P(demand_j > seats_remaining)

Open fare class j if EMSR_j > revenue from higher fare classes
```

### ML Enhancement

Traditional revenue management uses historical booking curves. ML adds:
- Demand forecasting per fare class
- Cancellation prediction (for overbooking)
- Price elasticity estimation
- Competitive response modeling

---

## Price Elasticity

### Definition

```
Price Elasticity of Demand (PED) = % change in quantity / % change in price

PED < -1: Elastic (price-sensitive)
PED > -1: Inelastic (price-insensitive)
```

### Estimation Approaches

| Method | Description | Pros | Cons |
|--------|------------|------|------|
| Historical analysis | Regression on past price/quantity | Simple | Confounders |
| A/B testing | Randomized price experiments | Causal | Costly, slow |
| Conjoint analysis | Survey-based willingness to pay | Rich data | Hypothetical bias |
| Instrumental variables | Use exogenous price variation | Causal | Hard to find instruments |
| Double ML | ML + causal inference | Flexible | Complex |

### Causal Inference for Pricing

Naive correlation between price and demand is **biased**:
- Prices are set high when demand is high (positive correlation)
- Prices are set low when demand is low

**Solutions:**
1. **Randomized experiments**: Gold standard, but expensive
2. **Regression discontinuity**: Exploit price thresholds
3. **Instrumental variables**: Use cost shocks as instruments
4. **Double ML**: Use ML to control for confounders, then estimate treatment effect

---

## A/B Testing Prices

### Challenges

| Challenge | Description |
|-----------|------------|
| Network effects | Price for user A affects user B (ride-sharing) |
| Learning effects | Users adapt to prices over time |
| Fairness | Different prices for similar users raises concerns |
| Cannibalization | Users switch between test/control |
| Long-term effects | Short-term revenue gain may hurt retention |

### Design Considerations

```
Randomization unit:
- User-level: Simple, but network effects
- Market-level: Better for network effects, needs more data
- Time-based: Temporal randomization, avoids cross-contamination
```

**Interview tip**: Always mention the ethical and regulatory dimensions of dynamic pricing. Surge pricing during emergencies is a common follow-up question.

---

## Reinforcement Learning for Pricing

### Why RL?

- Pricing is sequential: today's price affects tomorrow's demand
- Environment is non-stationary (demand shifts, competitors react)
- Need to balance exploration (try new prices) vs exploitation (use known good prices)

### RL Formulation

| Component | Definition |
|-----------|-----------|
| State | Current demand, inventory, time, competitor prices |
| Action | Price to set (continuous or discrete) |
| Reward | Revenue or profit |
| Transition | Demand response, inventory change, competitor reaction |

### Approaches

| Method | Description |
|--------|------------|
| Contextual Bandits | Price given context, no sequential reasoning |
| Q-Learning | Learn value of state-action pairs |
| Policy Gradient | Directly optimize pricing policy |
| Model-Based RL | Learn demand model, then optimize |

### Practical Considerations

- **Exploration cost**: Trying bad prices loses real revenue
- **Safety constraints**: Prices must be within business rules
- **Non-stationarity**: Demand patterns shift, need continual learning

---

## Competitive Pricing

### Monitoring

```
Competitor Price Tracker:
1. Scrape competitor prices (legally, respecting ToS)
2. Match products across competitors
3. Compute relative price position
4. Trigger repricing rules
```

### Strategies

| Strategy | Description | Use Case |
|----------|------------|----------|
| Price matching | Match lowest competitor | Commodity products |
| Premium positioning | Price above competitors | Differentiated products |
| Undercut | Price below competitors | Market share capture |
| Dynamic response | ML-optimized response | Complex markets |

---

## Personalized Pricing

### What It Is

Different prices for different customers based on their predicted willingness to pay.

### Legal and Ethical Considerations

| Jurisdiction | Status |
|-------------|--------|
| US | Generally legal, but state-level restrictions |
| EU | GDPR implications, price discrimination scrutiny |
| Platform policies | Many platforms prohibit individualized pricing |

### Ethical Framework

```
Acceptable:
- Segment-based pricing (new vs returning customers)
- Volume discounts
- Time-based pricing (off-peak discounts)

Questionable:
- Price based on browsing history
- Price based on device type (iOS vs Android)
- Price based on location (wealthy neighborhoods)
```

**Interview tip**: Always discuss fairness constraints. Mention that personalized pricing can be optimal but may not be acceptable to users or regulators.

---

## Evaluation Metrics

| Metric | Description | Target |
|--------|------------|--------|
| Revenue per unit | Total revenue / units sold | Maximize |
| Conversion rate | Purchases / price impressions | Maintain or improve |
| Price realization | Actual price / list price | Track |
| Customer lifetime value | Long-term revenue per customer | Don't sacrifice for short-term |
| Price fairness perception | Survey-based metric | Maintain |

---

## Real-World Systems

### Uber

- Surge pricing based on real-time supply/demand
- Surge multiplier shown to riders (transparency)
- Surge attracts drivers to high-demand areas
- ML predicts demand 15-30 min ahead

### Airlines

- Fare class management with EMSR
- Overbooking models (predict no-shows)
- Dynamic pricing for ancillaries (bags, seats)
- Competitive fare monitoring

### Amazon

- Millions of price changes per day
- Competitive pricing engine
- Promotional pricing optimization
- Personalized offers (coupons, deals)

---

## Interview Tips

1. **Start with business objective** — revenue, profit, or market share?
2. **Discuss supply-demand dynamics** — show you understand equilibrium
3. **Mention elasticity estimation** — the hardest and most important part
4. **Bring up A/B testing challenges** — network effects, fairness, ethics
5. **Know the surge pricing story** — Uber's approach is the canonical example
6. **Don't forget constraints** — min prices, regulatory, fairness
7. **Discuss RL as advanced approach** — but note practical challenges
8. **Address ethics** — surge during emergencies, personalized pricing concerns

---

## Common Pitfalls

- Ignoring price elasticity (setting prices without understanding demand response)
- Not accounting for competitive response (competitors will react)
- Short-term revenue optimization hurting long-term customer value
- Ignoring fairness and regulatory constraints
- Over-complicating with RL when simpler approaches work
- Not A/B testing before full rollout

---

## Key References

- **Uber Surge Pricing**: "Dynamic Pricing in a Two-Sided Marketplace" (Uber Research)
- **Revenue Management**: Talluri & van Ryzin, "The Theory and Practice of Revenue Management"
- **Price Elasticity**: Varian, "A Model of Sales" (1980)
- **RL for Pricing**: Ban & Keskin, "Personalized Dynamic Pricing with Machine Learning" (2021)
- **Causal Pricing**: Athey & Imbens, "Machine Learning Methods for Treatment Effects" (2019)
