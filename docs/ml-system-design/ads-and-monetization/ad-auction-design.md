---
title: Ad Auction Design
tags:
  - ml-system-design
  - ads
  - auction-design
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Ad Auction Design

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Bid Optimization](bid-optimization.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Every time a web page loads, an invisible auction happens in milliseconds: advertisers bid for the ad slot, the platform combines their bid with how relevant the ad is to you, and the winner's ad gets shown. The auction isn't purely "highest bid wins" — a highly relevant ad at a lower bid often beats a less relevant ad at a higher bid. This design balances revenue (high bids), user experience (relevant ads), and advertiser fairness.

## Problem Statement

Design the auction mechanism that determines which ads are shown, in what order, and at what price. The auction is the economic engine of digital advertising. It balances four competing forces: publisher revenue, advertiser value, user experience, and platform health. Get it wrong, and you lose revenue, advertisers, or users — sometimes all three.

**Key Design Goals:**
- Maximize long-term revenue (not just short-term)
- Incentivize truthful bidding (strategy-proofness)
- Balance ads and user experience
- Be computationally efficient (auction runs in <10ms)
- Handle multiple slots, quality differences, budget constraints

---

## System Architecture

```mermaid
graph TB
    subgraph "Auction Input"
        A[Ad Request] --> B[Eligible Ads]
        B --> C[Bid Collection]
        C --> D[Bid x pCTR x pCVR x Value]
    end

    subgraph "Auction Engine"
        D --> E[Ad Rank Computation]
        E --> F[Quality Score Adjustment]
        F --> G[Slot Allocation]
        G --> H[Pricing Computation]
    end

    subgraph "Pricing"
        H --> I[Reserve Price Check]
        I --> J[Final Price]
    end

    subgraph "Output"
        J --> K[Winning Ads]
        K --> L[Ad Display]
        J --> M[Billing Record]
    end

    subgraph "Feedback"
        L --> N[User Response]
        N --> O[Quality Signal Update]
        O --> F
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Auction Mechanisms

### Generalized Second-Price (GSP) Auction

The dominant mechanism in search advertising (Google Ads, Microsoft Ads).

**How it works:**
1. Rank ads by `bid × quality_score` (Ad Rank)
2. Assign slots in order of Ad Rank
3. Each advertiser pays the minimum bid needed to maintain their position

```text
price_i = (ad_rank_{i+1} / quality_score_i) + $0.01
```

**Example:**

| Position | Advertiser | Bid | Quality Score | Ad Rank | Price Paid |
|----------|-----------|-----|---------------|---------|------------|
| 1 | A | $3.00 | 1.5 | 4.50 | $2.68 |
| 2 | B | $4.00 | 1.0 | 4.00 | $3.01 |
| 3 | C | $2.50 | 1.2 | 3.00 | $0.01 (no advertiser below) |

Advertiser A pays: `(B's Ad Rank / A's Quality Score) + $0.01 = (4.00 / 1.5) + 0.01 = $2.68`

**Properties:**
- Not strategy-proof (truthful bidding is NOT dominant strategy)
- Advertisers may benefit from bid manipulation
- Simpler to understand than VCG
- Close to VCG outcomes in practice for single-slot auctions

### VCG (Vickrey-Clarke-Groves) Mechanism

The theoretically optimal mechanism for multi-item auctions.

**How it works:**
1. Allocate ads to maximize total value (social welfare)
2. Each advertiser pays their **externality** — the value they impose on others by participating

```text
price_i = (total_value_without_i) - (total_value_of_others_with_i)
```

**Example:**

| Advertiser | Value (bid × quality) |
|-----------|---------------------|
| A | 4.50 |
| B | 4.00 |
| C | 3.00 |

If A participates: A gets slot 1, B gets slot 2 → total value of others = 4.00
If A doesn't participate: B gets slot 1, C gets slot 2 → total value of others = 4.00 + 3.00 = 7.00

A's VCG price = 7.00 - 4.00 = 3.00 (but capped by slot value structure in multi-slot case)

**Properties:**
- **Strategy-proof**: Truthful bidding is dominant strategy
- **Maximizes social welfare**: Optimal allocation
- **Computationally harder**: Requires solving allocation optimization
- Used by Facebook for ad auctions

### GSP vs. VCG Comparison

| Property | GSP | VCG |
|----------|-----|-----|
| Truthfulness | Not strategy-proof | Strategy-proof |
| Revenue | Can be higher than VCG | Optimal for social welfare |
| Complexity | Simple sorting | Optimization problem |
| Industry use | Google Search Ads | Facebook Ads |
| Multi-slot | Natural extension | Requires careful definition |

---

## First-Price vs. Second-Price Auctions

### Second-Price (Vickrey) Auction

```text
Winner: highest bidder
Price: second-highest bid + $0.01
```

- Truthful bidding is dominant strategy
- Simpler for advertisers (no need to shade bids)
- Revenue for publisher can be lower

### First-Price Auction

```text
Winner: highest bidder
Price: their own bid
```

- NOT strategy-proof — truthful bidding overpays
- Requires bid shading from bidders
- Publisher revenue generally higher
- More complex bidding strategy needed

### Industry Shift

| Year | Development |
|------|-------------|
| Pre-2019 | Most display ad exchanges used second-price |
| 2019 | Google Ad Manager shifts to first-price |
| 2019-2020 | Industry-wide migration to first-price |
| 2020+ | Unified first-price auctions become standard |

**Why the shift?**
- Header bidding created "bid passing" — bidders could see clearing prices and game second-price auctions
- First-price is more transparent
- Higher publisher revenue (in theory)
- Simpler auction mechanics

**Impact on bidders:**
- Must implement bid shading algorithms
- More complex optimization
- Higher variance in costs

---

## Ad Rank and Quality Score

### Ad Rank Formula

```text
Ad Rank = Bid × Quality Score × [Expected Impact of Extensions]
```

Quality Score is a composite metric that captures how relevant and useful an ad is to the user.

### Quality Score Components (Google Ads)

| Component | Weight | Measurement |
|-----------|--------|-------------|
| Expected CTR | High | Predicted click-through rate |
| Ad relevance | Medium | How well ad matches the search query |
| Landing page experience | Medium | Page load speed, mobile-friendliness, content relevance |

Quality Score is reported on a 1-10 scale, but the actual Ad Rank computation uses more granular signals.

### Why Quality Score Matters

```mermaid
graph LR
    A[Higher Quality Score] --> B[Higher Ad Rank]
    B --> C[Better Position]
    C --> D[Higher CTR]
    D --> E[More Clicks]
    E --> F[More Revenue for Publisher]

    A --> G[Lower CPC Needed]
    G --> H[Better ROI for Advertiser]
    H --> I[More Ad Spend]
    I --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

Quality Score creates a virtuous cycle. Relevant ads win better positions, get more clicks, and cost less per click. That's how you align advertiser, publisher, and user incentives.

### Impact on Auction Dynamics

| Quality Score | Effect |
|--------------|--------|
| High (8-10) | Can win higher positions with lower bids |
| Medium (5-7) | Needs competitive bids |
| Low (1-4) | Needs very high bids or won't win at all |

Here's the key insight: Quality Score multiplies the bid. A $1 bid with quality score 2.0 beats a $1.50 bid with quality score 1.0 (Ad Rank 2.0 vs 1.5). That's why quality is a competitive advantage, not just a compliance check.

---

## Reserve Pricing

### What Is Reserve Pricing?

A minimum price below which the publisher won't sell an ad impression. If no bid exceeds the reserve, the slot goes unfilled (or shows a house ad).

### Why Reserve Prices?

| Reason | Explanation |
|--------|-------------|
| Revenue protection | Prevents selling valuable inventory cheaply |
| Quality filtering | Very low bids often indicate low-quality ads |
| Competition signaling | Encourages advertisers to bid higher |
| Floor for bid shading | Without reserve, aggressive shading drives prices to zero |

### Setting Optimal Reserve Prices

#### Static Reserve

```text
reserve_price = f(ad_slot, page_category, user_segment)
```

Set based on historical data for each inventory type. Simple but doesn't adapt to real-time conditions.

#### Dynamic Reserve (ML-Based)

```text
reserve_price = model(ad_slot, user, time, competition_level, historical_clearing_price)
```

Factors in:
- Time of day (morning premium vs. late night discount)
- User value (high-value users get higher reserves)
- Competition level (more competition → higher reserve)
- Content category (finance > entertainment)

#### Myerson's Optimal Auction

Theoretically optimal reserve price in a single-item auction:

```text
reserve = argmax_p { p * (1 - F(p)) }
```

where F(p) is the CDF of bidder valuations. The reserve should be set at the monopoly price — the price that maximizes expected revenue if selling to a single buyer.

### Reserve Price Tradeoffs

| Higher Reserve | Lower Reserve |
|---------------|--------------|
| Higher revenue per filled impression | More impressions filled |
| Lower fill rate | Lower revenue per impression |
| Filters low-value ads | Accepts more ad variety |
| May miss incremental revenue | May leave money on the table |

---

## Multi-Slot Auctions

### The Challenge

A single page may have multiple ad slots (e.g., top, sidebar, bottom). The auction must:
1. Allocate ads to slots
2. Price each slot correctly
3. Account for slot-specific CTR (position bias)

### Position Bias

Users are more likely to click ads in higher positions regardless of relevance:

```text
P(click | ad, position) = P(click | ad) × position_bias(position)
```

| Position | Typical Position Bias |
|----------|----------------------|
| Top | 1.0 (reference) |
| Middle | 0.6-0.8 |
| Bottom | 0.3-0.5 |
| Sidebar | 0.2-0.4 |

### Auction Design with Position Bias

**Approach 1: Rank by full Ad Rank, price by next-position Ad Rank**

```text
Rank ads by: bid_i × quality_score_i × position_bias(position_i)
Price for position j: (ad_rank_{j+1}) / (quality_score_j × position_bias(j))
```

This is the standard GSP extension for multi-slot.

**Approach 2: Separate allocation and pricing**

1. First, allocate ads to maximize total value (considering position bias)
2. Then, price each slot using VCG pricing

```text
price_i = (total_welfare_without_i) - (total_welfare_of_others_with_i)
```

### Cascade Model

Users view ads top-to-bottom. An ad at position 1 is seen before position 2. This creates dependencies:

```text
P(clicked at position j) = P(examine position j) × P(click | examined)
P(examine j) = P(examine j-1) × (1 - P(click at j-1)) × continuation_rate
```

The cascade model captures that clicking an ad above reduces examination of ads below.

---

## Ads and Organic Content Interleaving

### The Problem

On platforms like Google Search, social feeds, and content sites, ads appear alongside organic content. The system must decide:
- How many ads to show
- Where to place them among organic results
- How to balance user experience with revenue

### Interleaving Approaches

| Approach | Description | Example |
|----------|-------------|---------|
| Fixed slots | Ads always in positions 1, 4, 7 | Traditional search |
| Dynamic slot count | Number of ads varies by query commerciality | Google (more ads for "buy shoes" vs "what is gravity") |
| Auction-based interleaving | Ads compete with organic content for slots | Social feed ranking |
| Quality-threshold | Only show ads above quality threshold | News feed |

### Ad Load Optimization

```text
revenue(ad_load) = ad_impressions × revenue_per_impression
user_experience(ad_load) = f(ad_load)  // decreasing function

optimal_ad_load = argmax { revenue(ad_load) - lambda * experience_penalty(ad_load) }
```

**Key tradeoff:** More ads = more short-term revenue, but potentially less user engagement long-term.

### Google Search Ad Allocation

```mermaid
graph TD
    A[Search Query] --> B{Commercial Intent?}
    B -->|High| C[Show 3-4 top ads]
    B -->|Medium| D[Show 1-2 top ads]
    B -->|Low| E[Show 0-1 ads]
    C --> F[Organic Results]
    D --> F
    E --> F
    F --> G[Bottom Ads if relevant]

linkStyle default stroke:#888,stroke-width:1.5px;
```

The number of ads shown depends on:
- Query commerciality (buying intent)
- Ad quality (minimum quality threshold)
- User signals (ad blocker usage, previous ad engagement)
- Page layout (mobile vs. desktop)

---

## Auction in Modern Platforms

### Two-Stage Auctions

Some platforms use a two-stage approach:

**Stage 1: Candidate Selection**
- Retrieve thousands of candidate ads
- Apply hard filters (eligibility, budget, targeting)
- Reduces to hundreds of candidates

**Stage 2: Final Auction**
- Score remaining candidates (pCTR × pCVR × bid)
- Apply quality filters
- Run the actual auction
- Select winners and compute prices

### Platform-Specific Auction Designs

| Platform | Mechanism | Special Features |
|----------|-----------|-----------------|
| Google Search | GSP | Quality Score, extensions, smart bidding |
| Google Display | First-price | Real-time bidding, reserve pricing |
| Facebook | VCG-inspired | Value optimization, auction-time ad creation |
| Amazon | First-price | Product-aware, purchase-intent signals |
| TikTok | First-price | Video completion rate as quality signal |

---

## Interview Angle

### How to Approach This Problem

1. **Clarify the setting** (2 min)
   - What type of ads? (search, display, social)
   - How many ad slots?
   - First-price or second-price?
   - What's the platform's objective? (revenue, user experience, advertiser value)

2. **Design the auction mechanism** (5 min)
   - GSP for search, VCG for social/feed
   - Explain Ad Rank = Bid × Quality Score
   - Discuss why quality adjustment is important

3. **Address pricing** (5 min)
   - Second-price: pay next-highest Ad Rank / your quality
   - First-price: bid shading required
   - Reserve prices for revenue protection

4. **Discuss multi-slot** (3 min)
   - Position bias and how to handle it
   - Cascade model for user attention
   - Slot allocation optimization

5. **Address real-world concerns** (3 min)
   - Ad load and user experience
   - Ads vs. organic content balance
   - Computational efficiency

6. **Discuss strategic considerations** (3 min)
   - Advertiser bidding strategies
   - Platform revenue optimization
   - Long-term ecosystem health

### Common Follow-Up Questions

| Question | Key Points |
|----------|------------|
| Why not just maximize immediate revenue? | Long-term advertiser ROI matters — if advertisers lose money, they leave |
| How do you handle budget-constrained bidders? | Pacing affects effective bid, must account for in pricing |
| What about ad quality filtering? | Quality thresholds prevent low-quality ads from winning with high bids |
| How do you prevent bid manipulation? | GSP/VCG properties, monitoring, advertiser education |
| How do you handle ties in Ad Rank? | Tiebreaking by relevance, recency, or randomization |

### Key Design Decisions

| Decision | Options | Tradeoffs |
|----------|---------|-----------|
| GSP vs. VCG | Simplicity vs. strategy-proofness | GSP simpler, VCG theoretically better |
| First-price vs. Second-price | Transparency vs. truthful bidding | First-price more transparent, second-price simpler |
| Reserve pricing | Static vs. dynamic | Static simple, dynamic more revenue |
| Ad load | Fixed vs. dynamic | Fixed predictable, dynamic optimizes revenue |

---

## Key Takeaways

1. **Quality Score is the key innovation** — it aligns incentives by rewarding relevant ads with lower costs and better positions
2. **GSP is dominant in search**, while VCG (or variants) is used in social/feed auctions — know both
3. **The industry shift to first-price auctions** fundamentally changed bidding strategies (bid shading required)
4. **Reserve pricing** is a powerful tool for revenue optimization — don't forget it in auction design
5. **Multi-slot auctions** introduce position bias that must be modeled and accounted for
6. **Long-term ecosystem health** matters more than short-term revenue — an auction that bleeds advertisers dry is a bad auction

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In a GSP auction, how is the price paid by an advertiser at position i calculated?", "options": ["Their own bid amount", "The bid of the advertiser at position i+1", "(Ad Rank of advertiser at i+1 / Quality Score of advertiser at i) + $0.01", "The average bid across all advertisers"], "correct": 2, "explanation": "GSP charges each advertiser the minimum bid needed to maintain their position. This is computed as the next advertiser Ad Rank divided by the winner Quality Score, plus one cent."}, {"question": "Which auction mechanism makes truthful bidding a dominant strategy?", "options": ["Generalized Second-Price (GSP)", "First-Price Auction", "VCG (Vickrey-Clarke-Groves) Mechanism", "Reserve Price Auction"], "correct": 2, "explanation": "VCG is strategy-proof, meaning each advertiser maximizes their utility by bidding their true value. GSP does not have this property, and first-price auctions incentivize bid shading."}, {"question": "Why did the display ad industry shift from second-price to first-price auctions around 2019?", "options": ["First-price auctions are simpler to implement", "Header bidding allowed bidders to see clearing prices and game second-price auctions, making first-price more transparent", "Second-price auctions were banned by regulators", "First-price auctions always generate more revenue"], "correct": 1, "explanation": "Header bidding created bid-passing where bidders could observe clearing prices and exploit second-price auctions. First-price auctions became preferred for their transparency and simpler mechanics, despite requiring bid shading."}, {"question": "What is the primary purpose of Quality Score in ad auctions?", "options": ["To increase the platform revenue per impression", "To align incentives by rewarding relevant ads with lower costs and better positions", "To prevent advertisers from bidding above a maximum threshold", "To reduce the computational cost of running the auction"], "correct": 1, "explanation": "Quality Score creates a virtuous cycle: relevant ads get better positions at lower costs, improving user experience and advertiser ROI. A $1 bid with quality score 2.0 beats a $1.50 bid with quality score 1.0."}, {"question": "How does the cascade model describe user attention in multi-slot ad auctions?", "options": ["Users click on all ads with equal probability regardless of position", "Users view ads top-to-bottom and clicking an ad above reduces examination of ads below", "Users randomly select which ad to examine first", "Users always examine all ads before clicking any"], "correct": 1, "explanation": "The cascade model captures that users view ads sequentially from top to bottom. Clicking an ad at a higher position reduces the probability that ads below it are even examined, creating position-dependent click probabilities."}]'></div>
