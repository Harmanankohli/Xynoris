# How Airbnb Does ML

Airbnb operates a two-sided marketplace connecting hosts and guests across 220+ countries. ML powers search ranking, pricing, trust, and the entire booking experience. The company's ML journey is well-documented through their engineering blog, making it a goldmine for interview prep.

---

## The Marketplace Dynamics

Airbnb's ML challenges are unique because:
- **Supply is heterogeneous**: Every listing is different (location, amenities, photos, reviews)
- **Transactions are infrequent**: Users book a few times a year, not daily
- **Trust is critical**: Both sides need confidence in the other
- **Marketplaces are local**: A listing in Tokyo competes only with nearby listings

```mermaid
graph LR
    A[Guest Search] --> B[ML Pipeline]
    C[Listing Data] --> B
    D[Reviews & Signals] --> B
    E[Market Data] --> B
    B --> F[Search Ranking]
    B --> G[Pricing]
    B --> H[Trust Score]
    B --> I[Experience Quality]
```

---

## Search Ranking

### The Ranking Problem

When a guest searches "apartment in Paris", hundreds of listings match. The ranker must consider:

| Factor | Signal |
|--------|--------|
| Relevance | Does the listing match the query? |
| Quality | Photos, reviews, host responsiveness |
| Price | Value relative to market |
| Popularity | Booking rate, wishlist adds |
| Personalization | Guest's past preferences |

### Multi-Stage Ranking

```mermaid
graph TD
    A[Search Query] --> B[Retrieval]
    B --> C[Candidate Set - 1000s]
    C --> D[Lightweight Ranker]
    D --> E[Top Candidates - 100s]
    E --> F[Heavy Ranker]
    F --> G[Final Ranking - Top 40]
```

### Learning-to-Rank Approach

Airbnb uses a **pairwise ranking model** (LambdaMART and neural variants):

```
Loss = Σ max(0, margin - (score(booked) - score(not_booked)))
```

The key insight: bookings are sparse, so Airbnb uses **proxy signals**:
- Click-through rate (weak signal)
- Wishlist additions (medium signal)
- Booking (strong signal)
- Review score (post-booking signal)

### Location Relevance

Airbnb developed **market-level embeddings**:
- Listings in the same neighborhood have similar embeddings
- Guest preferences are mapped to the same embedding space
- Distance is learned, not just computed

---

## Smart Pricing

### The Host Pricing Problem

Most hosts set prices based on gut feeling. Smart Pricing recommends prices that **maximize bookings while maintaining revenue**.

```mermaid
graph TD
    A[Host Listing] --> D[Smart Pricing Model]
    B[Market Comparables] --> D
    C[Guest Demand] --> D
    D --> E[Recommended Price]
    E --> F[Host Accepts?]
    F -->|Yes| G[Updated Listing Price]
    F -->|No| H[Host Sets Own Price]
```

### Dynamic Pricing Inputs

| Input Category | Features |
|----------------|----------|
| Listing | Location, type, amenities, photos, reviews |
| Market | Supply density, average prices, occupancy rates |
| Demand | Search volume, booking pace, event calendar |
| Seasonal | Day of week, holidays, local events |
| Competitive | Price of similar nearby listings |

### Price Optimization

The model predicts **booking probability at each price point**:

```
optimal_price = argmax_p(price * P(booking | price, listing, market))
```

This is a classic **price elasticity** estimation problem, solved with causal inference techniques to avoid confounding.

---

## Trust and Safety

### Risk Scoring

Every booking is scored for risk before confirmation:

| Risk Type | Detection Method |
|-----------|-----------------|
| Payment fraud | Stolen card patterns, velocity checks |
| Fake listings | Image analysis, address verification |
| Party houses | Age, group size, local vs. destination |
| Account takeover | Login anomalies, device changes |

### Fraud Detection Pipeline

```mermaid
graph LR
    A[Booking Request] --> B[Feature Extraction]
    B --> C[ML Risk Score]
    C --> D{Score > Threshold?}
    D -->|Low Risk| E[Auto-Approve]
    D -->|Medium Risk| F[Manual Review]
    D -->|High Risk| G[Block + Alert]
```

### Identity Verification

Airbnb uses multi-signal identity verification:
- **Document verification**: Government ID matching via computer vision
- **Selfie matching**: Face comparison between selfie and ID
- **Phone/email verification**: OTP-based confirmation
- **Social verification**: Connected social accounts add trust signals

### Listing Quality Fraud

| Signal | Detection |
|--------|-----------|
| Stock photos | Reverse image search |
| Fake reviews | Review graph analysis, timing patterns |
| Amenity misrepresentation | Guest complaints → model retraining |
| Bait and switch | Post-booking complaint clustering |

---

## Bighead: Airbnb's ML Platform

### Platform Architecture

**Bighead** is Airbnb's end-to-end ML platform:

| Component | Purpose |
|-----------|---------|
| Zipline | Feature store and feature engineering |
| Bighead | Model training, serving, and monitoring |
| Redspot | Experimentation platform |
| Knowledge Graph | Structured world model |

```mermaid
graph TD
    A[Data Sources] --> B[Zipline Feature Store]
    B --> C[Model Training]
    C --> D[Model Registry]
    D --> E[Serving Layer]
    E --> F[Real-Time Predictions]
    E --> G[Batch Predictions]
    H[Airflow] --> B
    H --> C
    I[Redspot] --> J[A/B Testing]
    F --> J
```

### Feature Store (Zipline)

Zipline provides:
- **Point-in-time correct features**: No data leakage during training
- **Streaming features**: Real-time computation for serving
- **Feature discovery**: Search and reuse features across teams

| Feature Type | Example | Freshness |
|--------------|---------|-----------|
| Listing | Review count, avg rating | Hourly |
| Market | Supply density, avg price | Daily |
| Guest | Past bookings, search history | Real-time |
| Cross | Guest-listing similarity | Batch |

---

## Experience Quality Prediction

### Guest Satisfaction Modeling

Airbnb predicts the likelihood a guest will have a positive experience:

| Signal | Weight |
|--------|--------|
| Listing accuracy | High |
| Host response rate | High |
| Cleanliness reviews | High |
| Photo quality | Medium |
| Amenity completeness | Medium |
| Check-in experience | Medium |

### Host Quality Score

Every host gets a composite quality score:

```
host_quality = f(response_rate, acceptance_rate, cancellation_rate, review_score, superhost_status)
```

This score influences search ranking — high-quality hosts get more visibility.

### Predicting Issues Before They Happen

Airbnb uses early signals to predict negative outcomes:
- **Slow response** → higher cancellation probability
- **Mismatch between photos and reviews** → lower guest satisfaction
- **New listing with few reviews** → uncertainty modeling

---

## Recommendation Systems

### Similar Listings

When a guest views a listing, Airbnb recommends similar ones:

```mermaid
graph LR
    A[Viewed Listing] --> B[Embedding Lookup]
    B --> C[Nearest Neighbors]
    C --> D[Filter by Availability]
    D --> E[Rank by Relevance]
    E --> F[Similar Listings]
```

### Experience Recommendations

Beyond accommodations, Airbnb recommends experiences:
- **Collaborative filtering**: Users who booked X also booked Y
- **Content-based**: Matching experience attributes to guest preferences
- **Contextual**: Weather, season, trip type

---

## Key Papers and Blog Posts

| Paper / Post | Key Contribution |
|--------------|-----------------|
| "Search Ranking at Airbnb" (2018) | Pairwise ranking with booking-aware loss |
| "Smart Pricing at Airbnb" (2019) | Dynamic pricing for hosts |
| "Embedding-based Retrieval at Airbnb" (2020) | Real-time embedding system for search |
| "Bighead: Airbnb's ML Platform" (2018) | End-to-end ML infrastructure design |
| "Trust and Safety at Airbnb" (blog series) | Fraud detection approaches |
| "Machine Learning at Airbnb" (2019) | Comprehensive overview of ML applications |

---

## Interview Takeaways

1. **Two-sided marketplace ML** must balance host and guest objectives — optimizing for one side harms the other
2. **Sparse transactions** (few bookings per user) require proxy signals (clicks, wishlists) for training
3. **Point-in-time correctness** in feature stores prevents data leakage — a subtle but critical requirement
4. **Smart Pricing** is a causal inference problem — correlation between price and bookings does not imply causation
5. **Trust ML** is mission-critical — a single bad actor can cause significant reputational damage

---

## Common Interview Questions

- Design Airbnb's search ranking system
- How would you build Smart Pricing for vacation rentals?
- Design a fraud detection system for a marketplace with infrequent transactions
- How would you detect fake listings at scale?
- Design a recommendation system for similar listings
