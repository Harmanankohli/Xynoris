---
title: Company ML Architectures
tags:
  - ml-system-design
  - company-architectures
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Company ML Architectures

How top companies build ML systems — deep dives into architecture, infrastructure, and engineering culture.

```mermaid
flowchart LR
    ROOT["Company ML Architectures"]

    subgraph SG0["Social and Content"]
        N0_0["Netflix"]
        N0_1["Spotify"]
        N0_2["Pinterest"]
        N0_3["LinkedIn"]
    end

    subgraph SG1["Marketplace"]
        N1_0["Uber"]
        N1_1["Airbnb"]
        N1_2["DoorDash"]
    end

    subgraph SG2["Payments"]
        N2_0["Stripe"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Why Study Company Architectures?

Understanding how leading companies build ML systems serves two purposes:

1. **Interview Preparation**: ML system design interviews often ask "Design X" — knowing how real systems work gives you a vocabulary of proven patterns and tradeoffs
2. **Real-World Understanding**: Textbooks teach algorithms; company architectures teach engineering — scaling, monitoring, experimentation, and organizational patterns

---

## Comparison Table

| Company | Primary ML Domains | Key Innovations | Scale |
|---------|-------------------|-----------------|-------|
| Netflix | Recommendations, personalization, content analytics | Personalized artwork, interleaving, Metaflow | 250M+ members |
| Uber | Marketplace, ETA, pricing, safety | Michelangelo platform, DeepETA, dynamic pricing | 10,000+ cities |
| Airbnb | Search ranking, pricing, trust | Smart Pricing, embedding retrieval, Bighead | 220+ countries |
| Spotify | Music/podcast recs, audio analysis | Discover Weekly, three-pillar approach, Blend | 600M+ users |
| DoorDash | ETA, search, logistics, demand forecasting | Multi-leg ETA, delivery batching, temporal fusion | Millions daily |
| LinkedIn | Feed ranking, PYMK, job matching | Meaningful engagement, graph neural networks | 900M+ members |
| Pinterest | Visual search, recommendations, shopping | Lens, Shop the Look, PinSage | 450M+ MAU |
| Stripe | Fraud detection, acceptance optimization | Radar, cross-merchant signals, adaptive acceptance | Billions $/year |

---

## Common Patterns Across Companies

### Multi-Stage Ranking

Nearly every company uses a **retrieve → rank → re-rank** pipeline:

```mermaid
graph LR
    A[Candidate Generation] --> B[Lightweight Ranker]
    B --> C[Heavy Ranker]
    C --> D[Business Logic / Re-ranking]

linkStyle default stroke:#888,stroke-width:1.5px;
```

This pattern appears at Netflix (homepage rows), Airbnb (search), Spotify (recommendations), DoorDash (search), LinkedIn (feed), and Pinterest (homefeed).

### Feature Stores

Every company at scale builds or adopts a feature store:

| Company | Feature Store | Key Feature |
|---------|--------------|-------------|
| Netflix | Internal | Point-in-time correctness |
| Uber | Michelangelo | Trillions of feature values |
| Airbnb | Zipline | Streaming + batch |
| Spotify | Internal | Audio feature management |
| DoorDash | Internal | Real-time + batch |
| LinkedIn | Internal | Professional graph features |
| Pinterest | Internal | Visual embeddings |
| Stripe | Internal | Real-time velocity features |

### Experimentation Platforms

A/B testing is universal:

| Company | Approach |
|---------|----------|
| Netflix | Interleaving + traditional A/B |
| Uber | Multi-layered experiments |
| Airbnb | Redspot platform |
| Spotify | Stream-based metrics |
| DoorDash | Multi-armed bandits |
| LinkedIn | Hundreds of concurrent tests |
| Pinterest | Gradual rollouts |
| Stripe | Shadow scoring + champion-challenger |

---

## Key Innovations by Company

### Netflix
- **Personalized artwork**: ML optimizes every visual element, not just content selection
- **Interleaving**: 10-100x more sample efficient than A/B testing for ranking
- **Metaflow**: Opinionated ML framework for the full lifecycle

### Uber
- **Michelangelo**: Unified ML platform preventing training-serving skew
- **DeepETA**: Multi-task neural network consolidating specialized models
- **Dynamic pricing**: Real-time supply-demand balancing

### Airbnb
- **Smart Pricing**: Dynamic pricing with causal inference
- **Embedding retrieval**: Real-time nearest neighbor for search
- **Bighead**: End-to-end ML platform with Zipline feature store

### Spotify
- **Three-pillar approach**: Collaborative filtering + audio analysis + NLP
- **Audio CNNs**: Learning directly from spectrograms
- **Cross-format recommendations**: Music to podcast bridging

### DoorDash
- **Multi-leg ETA**: Modeling each delivery leg separately
- **Three-sided marketplace**: Consumer + merchant + dasher optimization
- **Delivery batching**: Combinatorial optimization for efficiency

### LinkedIn
- **Meaningful engagement**: Optimizing for positive interactions, not just clicks
- **Graph neural networks**: Professional network structure for PYMK
- **Two-sided job matching**: Simultaneous seeker and recruiter optimization

### Pinterest
- **Visual search**: Large-scale image similarity and object detection
- **Shop the Look**: Fine-grained product recognition in lifestyle images
- **PinSage**: Graph convolutional networks for web-scale recommendations

### Stripe
- **Cross-merchant signals**: Global fraud patterns across millions of merchants
- **Adaptive acceptance**: Recovering revenue from false declines
- **Real-time risk scoring**: Sub-100ms fraud decisions at payments scale

---

## Company Deep Dives

| Company | Page |
|---------|------|
| Netflix | [How Netflix Does ML](netflix.md) |
| Uber | [How Uber Does ML](uber.md) |
| Airbnb | [How Airbnb Does ML](airbnb.md) |
| Spotify | [How Spotify Does ML](spotify.md) |
| DoorDash | [How DoorDash Does ML](doordash.md) |
| LinkedIn | [How LinkedIn Does ML](linkedin.md) |
| Pinterest | [How Pinterest Does ML](pinterest.md) |
| Stripe | [How Stripe Does ML](stripe.md) |

---

## How to Use This Section

1. **Before interviews**: Skim the company you are interviewing at, plus 2-3 adjacent companies
2. **For system design practice**: Use the patterns as building blocks in your own designs
3. **For tradeoff discussions**: Reference real decisions (e.g., "Netflix uses interleaving because it is 10x more sample efficient")
4. **For infrastructure questions**: Compare feature store and platform approaches across companies

---

## Recommended Reading Order

If you are short on time, read in this order:

1. **Netflix** — best documented, most interview-friendly
2. **Uber** — canonical ML platform (Michelangelo)
3. **Airbnb** — excellent blog posts, two-sided marketplace
4. **Stripe** — unique adversarial ML challenges
5. **LinkedIn** — graph ML at scale
6. **Spotify** — audio ML is distinctive
7. **DoorDash** — three-sided marketplace complexity
8. **Pinterest** — visual ML at scale

---

## ML Model Types by Domain

Understanding which model families each company uses helps you choose the right tool in interviews:

| Domain | Common Models | Companies |
|--------|---------------|-----------|
| Recommendations | Matrix factorization, DNNs, two-tower | Netflix, Spotify, Pinterest, LinkedIn |
| Ranking | LambdaMART, gradient boosted trees, DNNs | Airbnb, DoorDash, LinkedIn |
| Fraud detection | GBDTs, logistic regression, graph models | Stripe, Uber, DoorDash |
| ETA / time prediction | GNNs, regression, multi-task DNNs | Uber, DoorDash |
| Visual understanding | CNNs, ResNet, EfficientNet | Pinterest, Netflix |
| NLP / text | Transformers, word embeddings | LinkedIn, Spotify, Airbnb |
| Demand forecasting | Temporal fusion transformers, LSTMs | DoorDash, Uber |
| Pricing / optimization | Causal models, bandits, regression | Airbnb, Uber, Netflix |

---

## Common Architectural Patterns

### Candidate Generation + Ranking

The most universal pattern in recommendation systems:

```mermaid
graph TD
    A[Full Catalog] --> B[Retrieval / Candidate Gen]
    B --> C[Scoring / Ranking]
    C --> D[Re-ranking / Business Logic]
    D --> E[Final Output]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Why it works: scoring millions of items with a complex model is infeasible. Retrieve hundreds cheaply, then score precisely.

### Real-Time Feature Pipeline

Every company needs features that update in real-time:

```mermaid
graph LR
    A[Event Stream] --> B[Stream Processor]
    B --> C[Feature Store]
    C --> D[Online Serving]
    E[Batch Jobs] --> C
    C --> F[Offline Training]

linkStyle default stroke:#888,stroke-width:1.5px;
```

The critical invariant: **training and serving must compute features identically** to avoid skew.

### Shadow Scoring for Safe Deployment

New models are tested without affecting decisions:

| Phase | Model | Traffic |
|-------|-------|---------|
| Shadow | New model scores, does not decide | 100% (invisible) |
| Canary | New model decides on small slice | 1-5% |
| Ramp | Progressive traffic increase | 5% → 25% → 100% |
| Full | New model is production | 100% |

---

## Interview Strategy Tips

When answering "Design X" questions, reference real company architectures:

| If Asked About | Reference | Key Talking Point |
|----------------|-----------|-------------------|
| Recommendation system | Netflix, Spotify | Multi-stage ranking, interleaving for evaluation |
| Search ranking | Airbnb, DoorDash | Learning-to-rank, feature engineering |
| Fraud detection | Stripe, Uber | Cross-merchant signals, adversarial ML |
| ETA prediction | Uber, DoorDash | Multi-leg modeling, calibration |
| Visual search | Pinterest | Embedding search, object detection |
| Feed ranking | LinkedIn | Meaningful engagement, multi-objective |
| Pricing | Uber, Airbnb | Dynamic pricing, price elasticity |
| ML platform | Uber (Michelangelo), Airbnb (Bighead) | Feature store, model lifecycle |

---

## Glossary of Common Terms

| Term | Definition |
|------|-----------|
| Training-serving skew | Difference between features computed during training and serving |
| Interleaving | Mixing two rankers' results in one list to compare engagement |
| Feature store | Centralized system for feature computation, storage, and serving |
| Point-in-time correctness | Ensuring features use only data available at prediction time |
| Candidate generation | First stage: cheaply retrieve relevant items from a large catalog |
| Learning-to-rank | ML models that optimize for ranking quality (pairwise, listwise) |
| Contextual bandit | Exploration-exploitation algorithm that uses context for decisions |
| Multi-task learning | One model predicting multiple related objectives simultaneously |
| Shadow scoring | Running a new model in parallel without affecting decisions |
| Cold start | Problem of making predictions for new users or items with no history |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why study company-specific ML architectures when preparing for interviews?", "options": ["To memorize exact implementations", "To understand real production trade-offs, see how top companies solve similar problems differently, and speak knowledgeably about the target company&#39;s tech stack during interviews", "Company architectures are identical across firms", "It is not useful for interviews"], "correct": 1, "explanation": "Studying company architectures helps you: (1) understand real production trade-offs (why Netflix chose different serving infrastructure than Uber), (2) see multiple valid approaches to the same problem (recommendation systems at Netflix vs. TikTok vs. Spotify use different architectures), (3) speak knowledgeably about your target company&#39;s tech stack during interviews (if interviewing at Meta, knowing their PyTorch ecosystem and distributed training infrastructure impresses interviewers), and (4) learn from actual scale constraints and failure modes that theory does not teach. You will not memorize implementations, but learn principled decision-making."}]'></div>
