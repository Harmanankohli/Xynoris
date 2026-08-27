---
title: Bid Optimization
tags:
  - ml-system-design
  - ads
  - bid-optimization
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Bid Optimization

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Ad Auction Design](ad-auction-design.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Advertisers set a daily budget ("spend 500 dollars to get app installs") and a goal ("maximize installs"). Bid optimization automatically decides how much to bid on each auction moment-by-moment — bid more for users likely to convert, bid less for users unlikely to. It's like a stock trader making thousands of micro-decisions per second, each within a budget constraint, to maximize return on investment.
## Problem Statement

Design an automated bidding system that determines how much to bid for each ad impression opportunity. The system must maximize advertiser objectives (conversions, revenue, ROAS) while respecting budget constraints and operating within real-time bidding (RTB) latency requirements (~100ms total auction cycle).

**Key Challenges:**
- Real-time decisions: Bid must be computed in <10ms within a 100ms auction cycle
- Budget pacing: Spend budget evenly over time, not blow it in the first hour
- Bid shading: In first-price auctions, winning at the highest price is suboptimal
- Competition: Other bidders' behavior affects optimal strategy
- Uncertainty: Don't know conversion value until long after the bid

---

## System Architecture

```mermaid
graph TB
    subgraph "Bid Request Processing"
        A[Bid Request from Exchange] --> B[Feature Assembly]
        B --> C[User/Context Features]
        B --> D[Inventory Features]
        B --> E[Budget State]
    end

    subgraph "Bid Computation"
        C --> F[pCTR Model]
        D --> F
        F --> G[pCTR Score]
        C --> H[pCVR Model]
        D --> H
        G --> H
        H --> I[pCVR Score]
        I --> J[Value Estimation]
        J --> K[Base Bid]
    end

    subgraph "Bid Adjustment"
        K --> L[Bid Shading]
        E --> L
        L --> M[Pacing Adjustment]
        M --> N[Competition Adjustment]
        N --> O[Final Bid]
    end

    subgraph "Feedback Loop"
        O --> P[Auction Result]
        P --> Q[Win/Loss Signal]
        P --> R[Conversion Signal]
        Q --> S[Bid Shading Model Update]
        R --> T[Value Model Update]
        Q --> U[Pacing Controller Update]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Real-Time Bidding (RTB)

### The RTB Ecosystem

```mermaid
sequenceDiagram
    participant User
    participant Publisher
    participant AdExchange
    participant DSP as DSP (Bidder)
    participant Advertiser

    User->>Publisher: Visit page
    Publisher->>AdExchange: Ad request (user info, context)
    AdExchange->>DSP: Bid request (100ms timeout)
    DSP->>DSP: Compute bid (<10ms)
    DSP->>AdExchange: Bid response (bid amount, ad creative)
    AdExchange->>AdExchange: Run auction
    AdExchange->>Publisher: Winning ad
    Publisher->>User: Display ad
```

### Latency Budget

```text
Total auction cycle: ~100ms
├── Network (exchange ↔ DSP): ~30ms round trip
├── Bid computation (DSP internal): <10ms
│   ├── Feature lookup: 2-3ms
│   ├── pCTR/pCVR inference: 3-4ms
│   ├── Bid logic: 1-2ms
│   └── Overhead: 1-2ms
├── Auction logic (exchange): ~10ms
└── Ad serving: ~50ms
```

Every millisecond of bid computation directly reduces the number of bid opportunities the DSP can participate in. At 100ms total cycles, latency isn't just a technical constraint — it's a revenue constraint.

### Bid Request Information

A typical bid request contains:

| Field | Description | Use |
|-------|-------------|-----|
| User ID (cookie/device) | Pseudonymous user identifier | Look up user features |
| Page URL / App ID | Where the ad will appear | Context relevance |
| Ad slot | Size, position, format | Position value estimation |
| Device | OS, browser, model | Device-specific conversion rates |
| Geo | Country, region, city | Geo-specific value |
| Auction type | First-price or second-price | Bid shading strategy |
| Floor price | Minimum acceptable bid | Constraint |
| Content category | News, sports, entertainment | Context relevance |

---

## Bid Strategies

### Fixed Bid (Baseline)

```text
bid = fixed_amount  // same for every impression
```

Simple but ignores value variance. An impression likely to convert is worth more than one that won't.

### Target CPA (Cost Per Acquisition)

```text
bid = pCVR * target_CPA
```

- Bids proportionally to conversion probability
- Target CPA set by advertiser
- System automatically adjusts bids to hit CPA target over time

**Pacing challenge:** If pCVR is overestimated, spend is too high. If underestimated, budget isn't fully spent.

### Target ROAS (Return on Ad Spend)

```text
bid = pCVR * expected_conversion_value * (1 / target_ROAS)
```

- Accounts for varying conversion values (e.g., different product prices)
- More complex than target CPA because value prediction is needed
- Requires conversion value tracking

### Maximize Conversions

```text
bid = pCVR * value_per_conversion * budget_remaining / expected_opportunities_remaining
```

- Aggressively bids to spend the full budget while maximizing conversions
- Requires good pacing to avoid overspending early
- Riskier — can overspend if pCVR is miscalibrated

### Strategy Comparison

| Strategy | Objective | Bid Formula | Risk |
|----------|-----------|-------------|------|
| Fixed bid | Spend budget | Constant | Over/under-spend |
| Target CPA | Hit CPA target | pCVR × target_CPA | CPA variance |
| Target ROAS | Hit ROAS target | pCVR × value / target_ROAS | ROAS variance |
| Max conversions | Maximize conversions | pCVR × value × pacing | Overspend risk |

---

## Bid Shading

### The Problem

In **first-price auctions** (now the industry standard), you pay your bid amount if you win. Bidding your true value means you often overpay. **Bid shading** means bidding less than your true value to win at a lower price.

In **second-price auctions** (older standard), you pay the second-highest bid, so there's no incentive to shade — you bid your true value (truthful bidding is dominant strategy).

### Industry Shift to First-Price

| Year | Event |
|------|-------|
| Pre-2019 | Most exchanges used second-price auctions |
| 2019 | Google Ad Manager switches to first-price |
| 2019+ | Industry-wide shift to first-price auctions |
| Post-2019 | Bid shading becomes critical |

### Bid Shading Approaches

#### 1. Win-Rate Curve Modeling

Model the probability of winning as a function of bid amount:

```text
win_rate(bid) = P(competitor_max_bid < bid)
```

The optimal shaded bid maximizes:

```text
E[value - bid | win] * P(win)
= (value - bid) * win_rate(bid)
```

Taking the derivative and setting to zero:

```text
win_rate'(bid) * (value - bid) - win_rate(bid) = 0
```

#### 2. Historical Win-Loss Analysis

```mermaid
graph LR
    A[Bid History] --> B[Win/Loss Outcomes]
    B --> C[Win Rate Curve]
    C --> D[Fit Distribution]
    D --> E[Optimal Shading Factor]
    E --> F[Shaded Bid = True Value x Factor]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Use historical auction outcomes to estimate the distribution of competing bids. The shading factor typically ranges from 0.5 to 0.9 depending on competition.

#### 3. Bayesian Bid Shading

Maintain a posterior distribution over competing bids:

```text
P(competitor_bid | observed_wins, observed_losses)
```

Update the posterior with each auction result. Bid at a percentile of the posterior that maximizes expected utility.

#### 4. Learned Bid Shading (ML-Based)

Train a model that takes (true_value, auction_features) and outputs the optimal shaded bid:

```text
shaded_bid = model(true_value, win_rate_features, competition_features, budget_state)
```

Optimize for cumulative value (revenue minus cost) over a time window.

### Bid Shading Tradeoffs

| Factor | Aggressive Shading | Conservative Shading |
|--------|-------------------|---------------------|
| Win rate | Lower | Higher |
| Cost per win | Lower | Higher |
| Volume | Less inventory | More inventory |
| Risk | May miss valuable impressions | May overpay |

---

## Budget Pacing

### Why Pacing Matters

Without pacing, an advertiser with a $1000/day budget might:
- Spend $800 in the first hour (morning traffic spike)
- Have $200 left for the remaining 23 hours
- Miss valuable evening traffic

### Pacing Approaches

#### 1. Throttling (Binary Pacing)

For each bid request, decide whether to participate:

```text
participation_rate = budget_remaining / time_remaining * adjustment_factor
random_draw < participation_rate → bid, else → skip
```

**Pros:** Simple, easy to understand
**Cons:** Coarse-grained, loses valuable impressions randomly

#### 2. Bid Multiplier (Continuous Pacing)

Scale all bids by a pacing multiplier:

```text
adjusted_bid = base_bid * pacing_multiplier
pacing_multiplier = f(budget_spend_rate, target_spend_rate)
```

**Pros:** Fine-grained, can target specific spend curves
**Cons:** Indirect control — multiplier affects spend nonlinearly

#### 3. PID Controller

Use a proportional-integral-derivative controller:

```text
error = target_spend_rate - actual_spend_rate
multiplier = Kp * error + Ki * integral(error) + Kd * d(error)/dt
```

| Component | Effect |
|-----------|--------|
| Proportional (Kp) | Reacts to current error |
| Integral (Ki) | Corrects accumulated drift |
| Derivative (Kd) | Dampens oscillations |

PID controllers are the industry standard for budget pacing. Here's why: they react to current error, correct accumulated drift, and dampen oscillations — giving you smooth spend curves without overshooting.

#### 4. Constrained Optimization

Formalize pacing as a constrained optimization:

```text
maximize: sum of conversion_value for won auctions
subject to: total_spend <= daily_budget
            spend_rate smooth over time periods
```

Solve with Lagrangian relaxation:

```text
L = sum(conversion_value_i * bid_i) - lambda * (sum(bid_i * win_i) - budget)
```

The Lagrange multiplier lambda acts as a shadow price that adjusts bids downward as budget depletes.

### Pacing Architecture

```mermaid
graph LR
    subgraph "Pacing Controller"
        A[Budget State Tracker] --> B[Target Spend Calculator]
        B --> C[PID Controller]
        C --> D[Pacing Multiplier]
    end
    subgraph "Bid Pipeline"
        E[Base Bid] --> F[Apply Pacing Multiplier]
        F --> G[Apply Bid Shading]
        G --> H[Final Bid]
    end
    D --> F
    I[Spend Feedback] --> A

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Reinforcement Learning for Bidding

### Why RL?

Traditional bid optimization treats each auction independently. That's a problem. Winning an impression now affects the budget available for future impressions. Competition patterns shift throughout the day. Conversion values vary by time and context. RL handles these sequential effects naturally.

### MDP Formulation

| Component | Definition |
|-----------|------------|
| State | Budget remaining, time remaining, user features, competition level |
| Action | Bid amount (continuous) |
| Reward | Conversion value if won, minus cost |
| Transition | Budget decrements by cost, time advances |

### Approaches

#### Deep Deterministic Policy Gradient (DDPG)

```text
policy: state -> bid_amount (continuous)
critic: (state, bid) -> expected_cumulative_value
```

Train with experience replay from historical auction data.

#### Model-Based RL

Learn a model of the auction environment:

```text
P(win | bid, competition)  // win probability model
P(competition_t+1 | competition_t)  // competition dynamics
```

Then optimize bids using the learned model (e.g., via Monte Carlo tree search or dynamic programming).

### Challenges with RL for Bidding

| Challenge | Description | Mitigation |
|-----------|-------------|------------|
| Non-stationarity | Competition changes over time | Periodic retraining, domain adaptation |
| Delayed rewards | Conversion feedback delayed | Credit assignment, proxy rewards |
| Exploration cost | Exploring bad bids wastes real money | Offline RL, conservative updates |
| Scale | Millions of auctions per day | Batch RL, distributed training |

---

## Competition Modeling

### Why Model Competition?

Your optimal bid depends on what competitors will bid. If competition is weak, you can shade more aggressively. If competition is fierce, you need to bid closer to your value.

### Approaches

| Approach | Description | Data Required |
|----------|-------------|---------------|
| Win-rate curves | Empirical win rate vs. bid amount | Historical win/loss data |
| Competitor bid estimation | Estimate distribution of max competing bid | Auction clearing prices |
| Market-level features | Aggregate competition metrics per market/geo | Market-level stats |
| Game-theoretic models | Model equilibrium bidding strategies | Competitor strategy assumptions |

### Auction-Level Competition Features

```text
- win_rate_at_bid(current_bid) // from historical data
- estimated_clearing_price // from recent auctions
- num_bidders // if available from exchange
- market_concentration // how many unique winners recently
- time_of_day_competition // competition varies by hour
```

---

## Real-World Systems

### Google Ads: Smart Bidding

- Uses ML to optimize bids in every auction
- Signals include: user, device, location, time, query, audience
- Strategies: Target CPA, Target ROAS, Maximize Conversions
- Attribution-informed bidding (data-driven attribution)
- Budget-constrained optimization with portfolio bidding

### Meta Ads: Bid Strategy Optimization

- Lowest Cost: Spend budget to get most results
- Cost Cap: Target CPA with flexibility
- Bid Cap: Maximum bid per auction
- ROAS Goal: Target return on ad spend
- Automatic placements across Facebook, Instagram, Audience Network

### The Trade Desk: Kokai Platform

- Real-time bid optimization across programmatic inventory
- Koa AI engine for bid decisioning
- Supply-path optimization (choosing best exchange for each impression)
- Identity resolution across devices

---

## Interview Angle

### How to Approach This Problem

1. **Clarify the setting** (2 min)
   - First-price or second-price auction?
   - What's the advertiser's objective? (CPA, ROAS, max conversions)
   - What's the latency budget?
   - What data is available?

2. **Design the base bid** (5 min)
   - pCTR × pCVR × value = expected value per impression
   - This is the "willingness to pay" before adjustments

3. **Add bid shading** (5 min)
   - Explain why shading is needed in first-price auctions
   - Win-rate curve approach is intuitive and practical
   - Discuss how to learn shading from historical data

4. **Add budget pacing** (5 min)
   - Why even spending matters
   - PID controller approach
   - How pacing multiplier modifies bids

5. **Discuss feedback loops** (3 min)
   - Win/loss signals update shading model
   - Conversion signals update value model
   - Spend signals update pacing controller

6. **Address edge cases** (3 min)
   - New advertisers with no history
   - Sudden budget changes
   - Competition spikes (Black Friday)

### Common Follow-Up Questions

| Question | Key Points |
|----------|------------|
| How do you handle budget exhaustion? | Graceful degradation, pacing prevents this, hard stop as safety net |
| How do you bid for a new advertiser? | Use category averages, explore with small budget, warm-up period |
| How do you handle day-of-week effects? | Pacing curves that account for traffic patterns |
| How do you prevent bid manipulation? | Detect and filter invalid traffic, bid on quality-adjusted value |
| What if pCVR is poorly calibrated? | Directly affects bid quality — calibration is critical, monitor CPA drift |

### Key Metrics

- **Win rate**: Percentage of auctions won
- **CPA**: Cost per acquisition (vs. target)
- **ROAS**: Return on ad spend
- **Budget utilization**: % of daily budget spent
- **Spend variance**: How evenly budget is spent over time
- **Effective CPM**: Cost per thousand impressions (winning price)
- **Bid-to-value ratio**: How close bids are to true value (measures shading effectiveness)

---

## Key Takeaways

1. **Bid = pCTR × pCVR × value** is the foundation — everything else is adjustment
2. **Bid shading** is essential in first-price auctions — model the competition, don't bid your true value
3. **Budget pacing** is a control theory problem — PID controllers are the industry standard
4. **Real-time constraints** (<10ms) mean all features and models must be pre-computed or cached
5. **RL is promising but hard** — most production systems use simpler approaches with feedback loops
6. The bidding system has **three interacting feedback loops** (value estimation, bid shading, pacing) that must be designed to be stable together

## Knowledge Check

<div class="quiz" data-questions='[{"question":"What is the foundation formula for computing a base bid in real-time bidding?","options":["Bid = fixed_amount per impression","Bid = pCTR x pCVR x conversion_value","Bid = target_CPA x impression_count","Bid = budget_remaining / time_remaining"],"correct":1,"explanation":"The base bid represents the expected value of an impression: the probability of a click times the probability of a conversion given a click times the conversion value. All other adjustments (shading, pacing) modify this foundation."},{"question":"Why is bid shading necessary in first-price auctions but not in second-price auctions?","options":["First-price auctions have lower budgets","In first-price auctions you pay your bid if you win, so bidding true value overpays; in second-price auctions you pay the second-highest bid so truthful bidding is optimal","Bid shading is required by law in first-price auctions","Second-price auctions do not allow automated bidding"],"correct":1,"explanation":"In second-price auctions, truthful bidding is the dominant strategy because you only pay the next-highest bid. In first-price auctions, winning at your true value means you overpay, so shading your bid below true value maximizes expected surplus."},{"question":"Which control-theory approach is the industry standard for budget pacing in ad bidding?","options":["Bang-bang control (binary throttling)","PID (Proportional-Integral-Derivative) controller","Linear regression on spend history","Random participation with fixed probability"],"correct":1,"explanation":"PID controllers are widely used for budget pacing because they react to current error (proportional), correct accumulated drift (integral), and dampen oscillations (derivative), providing smooth and stable spend curves over time."},{"question":"What is the key advantage of using reinforcement learning for bid optimization over traditional approaches?","options":["RL always produces higher revenue than rule-based systems","RL considers the sequential nature of bidding where winning now affects budget for future auctions","RL does not require any training data","RL eliminates the need for budget pacing entirely"],"correct":1,"explanation":"Traditional bid optimization treats each auction independently. RL models the sequential decision problem where spending budget now affects available budget for future impressions, enabling globally optimal bidding strategies across a time horizon."},{"question":"What is the typical latency budget allocated to bid computation within a 100ms real-time bidding auction cycle?","options":["50ms","30ms","Less than 10ms","1ms"],"correct":2,"explanation":"Within a 100ms total auction cycle, bid computation at the DSP must complete in under 10ms. This includes feature lookup (2-3ms), pCTR/pCVR inference (3-4ms), bid logic (1-2ms), and overhead (1-2ms)."}]'></div>
