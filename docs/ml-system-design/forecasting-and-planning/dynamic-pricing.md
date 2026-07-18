---
title: Dynamic Pricing System
tags:
  - ml-system-design
  - forecasting
  - dynamic-pricing
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Dynamic Pricing System

## Problem Statement

Dynamic pricing is about finding the right price at the right time — charge too much and you lose customers, charge too little and you leave money on the table. The system must balance supply, demand, competition, and customer willingness to pay while respecting fairness constraints and avoiding regulatory backlash.

???+ eli5 "🧸 Explain Like I'm 5"
    Uber surge pricing is dynamic pricing: when lots of people want rides and few drivers are available, the price goes up to attract more drivers and reduce demand. The ML system watches supply, demand, and competitor prices in real time and nudges prices up or down every few minutes. The engineering challenge is doing this at scale for millions of products or routes without accidentally charging some customers unfairly different prices.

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

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Surge Pricing (Ride-Sharing)

### Supply-Demand Imbalance

```text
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

linkStyle default stroke:#888,stroke-width:1.5px;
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

```text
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

```text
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

```text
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

```text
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

```text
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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is naive regression of price on demand a biased estimator of price elasticity?", "options": ["Regression models cannot handle continuous price variables", "Prices are set high when demand is high (and low when demand is low), creating reverse causality that confounds the estimate", "Price data is always missing for certain products", "Elasticity can only be estimated through surveys, never from observational data"], "correct": 1, "explanation": "In practice, prices are set strategically — higher when demand is strong, lower when demand is weak. This means the observed price-demand correlation is positive (opposite of the true causal effect), confounding the elasticity estimate. Randomized experiments, instrumental variables, or double ML are needed to isolate the causal effect."}, {"question": "What is the primary reason Uber applies surge pricing at H3 hex-cell granularity rather than city-wide?", "options": ["City-wide surge is computationally infeasible to compute in real time", "It avoids price discrimination lawsuits under federal law", "Supply-demand imbalances are highly localized; city-wide averaging would over-surge low-demand areas and under-surge high-demand areas", "H3 cells are the only geographic unit compatible with Uber&#39;s mapping API"], "correct": 2, "explanation": "Demand and supply conditions vary dramatically across neighborhoods within a single city. A concert creating a local spike should not trigger surge pricing across the entire city. H3 hex cells allow granular, localized pricing that more accurately reflects micro-market conditions, leading to better driver allocation and fairer rider pricing."}, {"question": "What is the key challenge of A/B testing prices in a ride-sharing marketplace that does not exist in standard e-commerce A/B tests?", "options": ["Ride-sharing has no historical price data to establish baselines", "The price offered to rider A affects the available supply for rider B, creating network effects that violate the stable unit treatment value assumption (SUTVA)", "Riders cannot perceive price differences so conversion never changes", "Regulatory agencies require pre-approval for any price experiment"], "correct": 1, "explanation": "In ride-sharing, the market is a two-sided platform where supply is shared. If the test group gets lower prices, more riders request rides, consuming driver supply and increasing wait times for the control group. This cross-group interference violates SUTVA, the independence assumption underlying standard A/B testing. Market-level or time-based randomization is needed instead."}, {"question": "In the Expected Marginal Seat Revenue (EMSR) model used by airlines, what determines whether a lower fare class should be opened?", "options": ["The total number of seats on the aircraft exceeds a fixed threshold", "The expected marginal revenue from selling one more seat at the lower fare exceeds the expected revenue from holding that seat for higher fare classes", "The lower fare class has been closed for more than 24 hours", "Competitor airlines have already opened their equivalent fare class"], "correct": 1, "explanation": "EMSR compares the revenue from opening a fare class (price × probability that demand at that price exceeds remaining capacity) against the opportunity cost of not saving the seat for a higher-paying customer. The fare class is opened only when its expected marginal revenue exceeds the expected revenue from higher classes."}, {"question": "Why is reinforcement learning a natural fit for dynamic pricing but difficult to deploy in production?", "options": ["RL requires GPU inference which is too expensive for real-time pricing", "RL is only suitable for static pricing problems with fixed demand", "Pricing is sequential (today affects tomorrow) and non-stationary, but exploration with real prices directly costs revenue and must be constrained by business rules", "RL models cannot incorporate competitor price signals as features"], "correct": 2, "explanation": "RL naturally handles the sequential, non-stationary nature of pricing where today&#39;s price influences future demand and competitor behavior. However, exploration means trying suboptimal prices on real customers, which directly loses revenue. Safety constraints, exploration costs, and non-stationarity make production deployment challenging, which is why simpler contextual bandit or model-based approaches are often preferred."}]'></div>

<div class="flashcard-deck" data-deck-id="dynamic-pricing" data-cards='[{"front": "What is dynamic pricing and how does ML enable it?", "back": "Setting prices in real-time based on demand, supply, competition, and user behavior. ML models predict price elasticity and optimal prices for each user/session to maximize revenue or utilization."}, {"front": "What is the core optimization problem in dynamic pricing?", "back": "Maximize revenue = price * demand(price), where demand is a function of price (elasticity). The model must learn the demand curve and find the optimal price point that balances volume and margin."}, {"front": "How does price elasticity vary across user segments?", "back": "Price-sensitive users have high elasticity (demand drops sharply with price increases). Premium users have low elasticity. Personalized pricing tailors prices to segment-level or individual-level elasticity."}, {"front": "What is surge pricing and how does it work?", "back": "Prices increase when demand exceeds supply (ride-sharing during peak hours). A dynamic multiplier is computed from real-time supply-demand ratio, adjusted for user sensitivity and regulatory constraints."}, {"front": "How does the system handle competitor price changes?", "back": "Competitor monitoring feeds real-time competitor prices as model features. Repricing rules adjust based on competitive position with guardrails to prevent price wars below profitable thresholds."}, {"front": "What are the fairness and regulatory concerns in dynamic pricing?", "back": "Price discrimination based on user attributes can be illegal or unethical. Regulations (price gouging laws, anti-discrimination) constrain pricing. Transparency requirements may require explaining price differences."}, {"front": "How is dynamic pricing A/B tested?", "back": "Randomized price experiments measure demand elasticity by showing different prices to comparable user groups. Guardrail metrics track user satisfaction, retention, and complaints alongside revenue."}]'></div>
