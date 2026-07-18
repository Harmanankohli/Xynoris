---
title: Ad Relevance and Quality
tags:
  - ml-system-design
  - ads
  - ad-quality
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Ad Relevance and Quality

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Click-Through Rate Prediction](click-through-rate-prediction.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Not all ads are equal — some are spammy, misleading, or completely off-topic. Ad relevance and quality scoring is the gatekeeper: it scores each ad on how well it matches the user's intent, how trustworthy the advertiser is, and how good the landing page experience is. Low-quality ads get penalized in the auction, even if they bid high. The goal is keeping users happy enough that they keep using the platform.

## Problem Statement

Design a system that ensures ads shown to users are relevant, high-quality, and non-deceptive. Ad quality directly affects user trust, platform reputation, and long-term revenue. Showing irrelevant or misleading ads may generate short-term clicks but erodes user engagement and advertiser trust over time.

**Key Challenges:**
- Scale: Billions of ads across millions of advertisers
- Adversarial actors: Bad actors constantly try to game the system
- Subjectivity: "Quality" is partly subjective and context-dependent
- Latency: Quality checks must run before ad is shown (<10ms for real-time checks)
- Balance: Too strict = lost revenue; too lenient = user harm

---

## System Architecture

```mermaid
graph TB
    subgraph "Ad Ingestion"
        A[New Ad Created] --> B[Policy Check]
        B --> C[Creative Analysis]
        C --> D[Landing Page Analysis]
        D --> E[Advertiser Reputation Check]
    end

    subgraph "Quality Scoring"
        C --> F[Creative Quality Model]
        D --> G[Landing Page Quality Model]
        E --> H[Advertiser Quality Score]
        F --> I[Composite Quality Score]
        G --> I
        H --> I
    end

    subgraph "Relevance"
        I --> J[Ad-Query Relevance]
        I --> K[Ad-User Relevance]
        J --> L[Final Ad Rank]
        K --> L
    end

    subgraph "Runtime"
        L --> M[Auction Integration]
        M --> N[Ad Display]
        N --> O[User Feedback]
        O --> P[Quality Signal Update]
        P --> I
    end

    subgraph "Enforcement"
        B -->|Violation| Q[Ad Rejection]
        I -->|Low Quality| R[Quality Penalty]
        H -->|Bad Actor| S[Account Suspension]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Ad Quality Scoring

### Quality Score Components

| Component | Weight | Signals |
|-----------|--------|---------|
| Expected CTR | High | Historical CTR, predicted CTR |
| Ad relevance | High | Query-ad semantic match, keyword relevance |
| Landing page experience | Medium | Load speed, mobile-friendliness, content match |
| Creative quality | Medium | Image/text quality, policy compliance |
| Advertiser trust | Low-Medium | Account history, payment history, policy violations |

### Creative Quality Assessment

#### Text Ad Quality

| Signal | Good | Bad |
|--------|------|-----|
| Grammar | Professional copy | ALL CAPS, excessive punctuation!!! |
| Claims | Factual, verifiable | "Cure cancer", "Guaranteed results" |
| Call-to-action | Clear, honest | Misleading, deceptive |
| Relevance | Matches landing page | Bait and switch |
| Formatting | Clean, readable | Spammy characters, Unicode abuse |

#### Image / Video Ad Quality

```mermaid
graph LR
    A[Creative Asset] --> B[Content Classification]
    B --> C[Brand Safety Check]
    B --> D[Quality Assessment]
    B --> E[Policy Compliance]
    C --> F[Composite Score]
    D --> F
    E --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Signal | Measurement |
|--------|-------------|
| Image quality | Resolution, clarity, composition |
| Text overlay ratio | % of image covered by text (Facebook penalizes >20%) |
| Brand safety | NSFW, violence, hate symbols detection |
| Misleading elements | Fake play buttons, fake close buttons, fake system alerts |
| Clickbait indicators | Sensationalized imagery, misleading thumbnails |

#### ML Models for Creative Quality

| Model | Input | Output | Architecture |
|-------|-------|--------|-------------|
| Image classifier | Creative image | Quality category | ResNet/EfficientNet fine-tuned |
| Text classifier | Ad copy text | Policy compliance | BERT-based |
| Multimodal | Image + text + landing page | Composite quality | Vision-language model |
| Clickbait detector | Creative features | Clickbait probability | Ensemble of text + visual features |

### Landing Page Quality

| Signal | Good | Bad |
|--------|------|-----|
| Load speed | <3 seconds | >10 seconds |
| Mobile-friendly | Responsive design | Desktop-only |
| Content match | Relevant to ad | Bait and switch |
| Navigation | Clear, functional | Pop-ups, redirects |
| Transparency | Clear business info, privacy policy | Anonymous, no contact info |
| Malware | Clean | Drive-by downloads, phishing |

**Landing page crawling:** Periodically crawl landing pages to assess quality. Challenge: pages can change after approval.

```text
Crawl schedule:
- New ads: Within 1 hour of submission
- Active ads: Weekly
- Flagged ads: Daily
- Problem advertisers: Daily
```

---

## Ad-Query Relevance

### Semantic Matching

The ad must be relevant to what the user is searching for (or what content they're viewing).

#### Exact Match
```text
Query: "running shoes"
Ad keyword: [running shoes]
→ Match
```

#### Broad Match (ML-Based)
```text
Query: "best sneakers for jogging"
Ad keyword: [running shoes]
→ ML determines semantic relevance
```

#### Approaches to Semantic Matching

| Approach | Description | Pros | Cons |
|----------|-------------|------|------|
| TF-IDF / BM25 | Term frequency matching | Fast, simple | Misses semantic similarity |
| Word embeddings | Cosine similarity of word vectors | Captures synonyms | May miss nuances |
| BERT-based | Cross-encoder for query-ad relevance | Best accuracy | Expensive at serving time |
| Bi-encoder | Separate encoding for query and ad, dot product | Fast serving | Less accurate than cross-encoder |
| Knowledge graph | Entity linking + knowledge-based relevance | Handles entities well | Complex to maintain |

### Practical Relevance System

```mermaid
graph LR
    A[Query] --> B[Query Understanding]
    B --> C[Intent Classification]
    B --> D[Entity Extraction]
    C --> E[Ad Retrieval]
    D --> E
    E --> F[Candidate Ads]
    F --> G[Relevance Scoring]
    G --> H[Relevance Filter]
    H --> I[Relevant Ads]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Stage 1: Retrieval** — Use inverted index or embedding-based retrieval to get candidate ads.

**Stage 2: Relevance Scoring** — Apply ML model to score query-ad pairs.

**Stage 3: Filtering** — Remove ads below relevance threshold.

### Relevance Model Architecture

```text
Input: [CLS] query [SEP] ad_title ad_description [SEP]
   ↓
BERT Encoder
   ↓
[CLS] embedding → Dense layer → Relevance score (0-1)
```

Training data:
- Click data (clicked = relevant signal)
- Human relevance judgments (gold standard)
- Conversion data (converted = highly relevant)

---

## User Experience Balance

### Ad Load

How many ads to show is a critical UX decision:

| Too Few Ads | Too Many Ads |
|------------|-------------|
| Lost revenue | User frustration |
| Advertisers can't reach users | Users install ad blockers |
| Underutilized inventory | Decreased engagement with content |

Optimal ad load varies by:
- Platform type (search vs. social vs. content)
- Device (mobile has less screen space)
- User tolerance (some users are more ad-tolerant than others)
- Content type (news vs. entertainment)

### Frequency Capping

Limit how often a user sees the same ad:

```text
frequency_cap = {
    impressions_per_user_per_day: 3,
    impressions_per_user_per_week: 10,
    impressions_per_user_per_campaign: 15
}
```

**Why frequency capping matters:**

| Metric | Without Cap | With Cap |
|--------|------------|---------|
| CTR | Decreases with repetition | Maintained |
| User satisfaction | Decreases | Maintained |
| Advertiser ROI | Diminishing returns | Better |
| Ad fatigue | High | Low |

### Negative Feedback Signals

| Signal | Definition | Action |
|--------|-----------|--------|
| Ad hide | User clicks "Hide this ad" | Reduce frequency, learn preferences |
| Report ad | User reports ad as inappropriate | Quality investigation |
| Unfollow/Unlike | User unfollows page after seeing ad | Negative signal for advertiser |
| Ad blocker usage | User installs ad blocker | Platform-wide signal |
| Quick back | User clicks ad, immediately returns | Low relevance signal |

---

## Creative Quality and Policy Enforcement

### Common Policy Violations

| Category | Examples | Severity |
|----------|---------|----------|
| Misleading claims | "Cure diabetes", "Lose 30lbs in 1 week" | High |
| Deceptive practices | Fake countdown timers, fake reviews | High |
| Prohibited content | Weapons, drugs, counterfeit goods | Critical |
| Discriminatory targeting | Housing ads excluding races | Critical (legal) |
| Clickbait | "You won't believe what happened..." | Medium |
| Malware/phishing | Fake login pages, drive-by downloads | Critical |
| Low-quality content | Thin affiliate pages, content farms | Medium |
| Brand infringement | Using trademarks without permission | High |

### ML for Policy Enforcement

```mermaid
graph TB
    A[New Ad] --> B[Automated Screening]
    B --> C{Pass Initial Check?}
    C -->|Yes| D[Quick Approval]
    C -->|Uncertain| E[Detailed Review]
    C -->|No| F[Auto-Reject]
    E --> G[ML Classifier]
    G --> H{Confidence > Threshold?}
    H -->|High Risk| I[Manual Review Queue]
    H -->|Low Risk| J[Approve with Monitoring]
    H -->|Medium Risk| K[Flag for Enhanced Monitoring]
    I --> L[Human Decision]
    L -->|Approve| D
    L -->|Reject| F

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Multi-Stage Policy Pipeline

| Stage | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| Rule-based filters | <1ms | High precision, low recall | Obvious violations (banned words) |
| ML classifier | ~5ms | Balanced | General policy compliance |
| Human review | Minutes-hours | Highest | Edge cases, appeals |
| Post-hoc monitoring | Hours-days | N/A | Catch violations that slip through |

### Adversarial Challenges

Bad actors continuously evolve their tactics:

| Tactic | Description | Countermeasure |
|--------|-------------|----------------|
| Cloaking | Show clean page to crawlers, malicious to users | Random user-agent crawling, user reports |
| Image obfuscation | Hide text in images to evade text classifiers | OCR + image analysis |
| Domain rotation | Use many domains to avoid reputation penalties | Cross-domain pattern detection |
| Gradual policy drift | Start compliant, slowly add violations | Periodic re-crawling, user feedback signals |
| Sybil accounts | Create many advertiser accounts | Cross-account linkage, payment fingerprinting |

---

## Advertiser Quality

### Advertiser Reputation Score

| Signal | Weight | Description |
|--------|--------|-------------|
| Account age | Low | Older accounts are more trusted |
| Policy violation history | High | Past violations reduce trust |
| Payment history | Medium | Consistent payment = trustworthy |
| Ad performance | Medium | Good CTR, low bounce rate |
| User complaints | High | Negative feedback is strong signal |
| Verification status | Medium | Verified business identity |

### Account-Level Actions

| Action | Trigger | Effect |
|--------|---------|--------|
| Warning | Minor first violation | Notification to advertiser |
| Ad disapproval | Policy violation on specific ad | Ad not shown |
| Account restriction | Repeated violations | Limited ad serving, manual review required |
| Account suspension | Severe or repeated violations | All ads stopped |
| Account ban | Critical violations, fraud | Permanent removal |

### Advertiser Verification

```mermaid
graph TD
    A[New Advertiser] --> B[Identity Verification]
    B --> C[Business Verification]
    C --> D[Payment Verification]
    D --> E[Initial Monitoring Period]
    E --> F{Good Standing?}
    F -->|Yes| G[Full Account Access]
    F -->|No| H[Restrictions Applied]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Impact on Auction

### Quality-Adjusted Ad Rank

```text
Ad Rank = Bid × Quality Score × Expected Extension Impact
```

Quality Score has **multiplicative** effect on Ad Rank:

| Scenario | Bid | Quality Score | Ad Rank | Position |
|----------|-----|---------------|---------|----------|
| High quality, low bid | $1.00 | 2.0 | 2.0 | 1 |
| Low quality, high bid | $2.00 | 0.8 | 1.6 | 2 |

A high-quality ad can outbid a lower-quality ad even with a lower bid.

### Quality Impact on Pricing

In GSP auctions, the price you pay depends on Quality Score:

```text
price = (next_ad_rank / your_quality_score) + $0.01
```

Higher Quality Score → lower price for the same position. This creates a direct incentive for quality.

### Long-Term Revenue Effects

```mermaid
graph TB
    A[High Ad Quality] --> B[User Satisfaction]
    B --> C[More User Engagement]
    C --> D[More Ad Inventory]
    D --> E[More Revenue]

    A --> F[Advertiser ROI]
    F --> G[More Ad Spend]
    G --> E

    A --> H[Trust in Platform]
    H --> C

linkStyle default stroke:#888,stroke-width:1.5px;
```

Quality enforcement isn't just a compliance function — it's a revenue optimization function. Better ad quality drives more user engagement, which creates more inventory, which generates more revenue. Treat quality as an investment, not a cost center.

---

## Real-World Systems

### Google Ads Quality

- Quality Score reported 1-10 (but internal signals are more granular)
- Expected CTR, Ad Relevance, Landing Page Experience
- Automated ad review + human review for flagged ads
- Policy Center for advertiser guidance
- Auction-time quality adjustments

### Meta Ad Quality

- Quality Ranking (above average / average / below average)
- Engagement Rate Ranking
- Conversion Rate Ranking
- Negative feedback monitoring
- Automated policy enforcement with human appeals
- Ad Library for transparency

### Amazon Advertising

- Relevance to shopping queries (purchase intent)
- Product quality signals (reviews, ratings)
- Brand content quality (A+ content)
- Seller performance metrics

---

## Interview Angle

### How to Approach This Problem

1. **Define quality** (2 min)
   - What does "quality" mean for this platform?
   - User perspective vs. advertiser perspective vs. platform perspective
   - Tradeoffs between revenue and user experience

2. **Design the quality scoring system** (5 min)
   - Components: creative, landing page, advertiser reputation
   - How to combine into composite score
   - How score affects auction

3. **Address policy enforcement** (5 min)
   - Automated screening (ML models)
   - Human review for edge cases
   - Adversarial challenges and countermeasures

4. **Discuss relevance** (3 min)
   - Ad-query relevance for search ads
   - Ad-user relevance for display/social
   - Semantic matching approach

5. **Balance UX and revenue** (3 min)
   - Ad load optimization
   - Frequency capping
   - Negative feedback signals

6. **System design** (3 min)
   - Real-time checks vs. offline review
   - Latency constraints
   - Monitoring and alerting

### Common Follow-Up Questions

| Question | Key Points |
|----------|------------|
| How do you handle cloaking? | Random user-agent crawling, user reports, cross-signal analysis |
| How do you balance false positives vs. false negatives? | Conservative for user safety, allow appeals for revenue |
| How do you handle new advertisers with no history? | Category-based priors, initial monitoring period |
| How do you detect coordinated inauthentic behavior? | Cross-account signals, network analysis |
| How do you make quality scoring interpretable? | Component breakdown, explainable features, advertiser-facing scores |

### Key Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| Policy violation rate | % of ads that violate policy | Decreasing |
| False positive rate | Good ads incorrectly rejected | <5% |
| User complaint rate | Negative feedback per impression | Decreasing |
| Ad relevance score | Query-ad match quality | Increasing |
| Landing page quality | Composite landing page score | >7/10 |
| Time to review | Latency from submission to decision | <1 hour for automated |
| Appeal success rate | % of appeals that overturn decisions | Monitor for calibration |

---

## Key Takeaways

1. **Quality Score is multiplicative** in the auction — a 2x quality improvement is as valuable as a 2x bid increase
2. **Ad quality enforcement is revenue optimization** — better ads lead to more user engagement and more inventory
3. **Multi-stage pipeline** is essential: fast automated checks for real-time, human review for edge cases
4. **Adversarial actors** will continuously probe the system — design for an arms race, not a one-time check
5. **Landing page quality** is often overlooked but critical — users blame the platform for bad post-click experiences
6. **Frequency capping and ad load** are levers for long-term revenue optimization, not just UX concerns

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is Quality Score described as multiplicative in the ad auction?", "options": ["It is multiplied by the number of ad impressions", "A 2x quality improvement is as valuable as a 2x bid increase in determining Ad Rank", "Quality Score is multiplied across all advertisers to determine the winner", "It scales logarithmically with bid amount"], "correct": 1, "explanation": "Ad Rank = Bid x Quality Score, so Quality Score has a multiplicative effect. A high-quality ad with a lower bid can outrank a low-quality ad with a higher bid, creating a direct incentive for quality."}, {"question": "What is cloaking in the context of ad policy enforcement?", "options": ["Hiding ad text behind images to evade text classifiers", "Showing a clean landing page to platform crawlers but a malicious page to real users", "Using multiple advertiser accounts to distribute policy-violating ads", "Gradually changing an approved ad to include policy violations"], "correct": 1, "explanation": "Cloaking is an adversarial technique where the advertiser serves different content to the platform crawler versus actual users. Countermeasures include random user-agent crawling and analyzing user reports for discrepancies."}, {"question": "Which approach to ad-query semantic matching offers the best accuracy but is most expensive at serving time?", "options": ["TF-IDF / BM25", "Bi-encoder with dot product similarity", "BERT-based cross-encoder", "Knowledge graph entity linking"], "correct": 2, "explanation": "BERT cross-encoders jointly encode the query and ad, producing the most accurate relevance scores. However, they require a forward pass for every query-ad pair, making them too expensive for scoring thousands of candidates at serving time."}, {"question": "What is the primary purpose of frequency capping in ad serving?", "options": ["To limit the total number of ads shown to all users combined", "To prevent a single user from seeing the same ad too often, reducing ad fatigue and maintaining CTR", "To cap the maximum bid an advertiser can place", "To limit how many different ads an advertiser can run simultaneously"], "correct": 1, "explanation": "Frequency capping limits how often the same ad is shown to an individual user. Without caps, repeated exposure leads to ad fatigue, declining CTR, reduced user satisfaction, and diminishing advertiser ROI."}, {"question": "How does the multi-stage policy pipeline balance speed and accuracy?", "options": ["All stages run in parallel and votes are aggregated", "Rule-based filters handle obvious violations in <1ms, ML classifiers handle general cases in ~5ms, and human reviewers handle edge cases over minutes to hours", "The pipeline runs all content through human review first, then ML for validation", "Only the most recent model is used to minimize latency"], "correct": 1, "explanation": "The pipeline uses a cascade: fast rule-based filters catch obvious violations with high precision, ML classifiers handle the broader middle ground, and human reviewers tackle ambiguous or high-stakes edge cases. This balances latency with accuracy."}]'></div>
