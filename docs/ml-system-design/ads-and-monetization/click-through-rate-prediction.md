---
title: Click-Through Rate (CTR) Prediction
tags:
  - ml-system-design
  - ads
  - ctr-prediction
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Click-Through Rate (CTR) Prediction

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Conversion Prediction](conversion-prediction.md)

???+ eli5 "🧸 Explain Like I'm 5"
    CTR prediction asks: "If we show this ad to this user right now, how likely are they to click?" A good prediction means the auction rewards genuinely interesting ads over random-seeming ads. The model learns from billions of past clicks — which user signals, ad features, and context combinations historically led to clicks. Even a tiny improvement matters enormously: at billions of auctions per day, 0.1% better accuracy equals millions in revenue.

## Problem Statement

Design a system that predicts the probability a user will click on a displayed ad. CTR prediction is the backbone of digital advertising — it directly determines ad ranking, pricing, and revenue. A 0.1% improvement in CTR prediction accuracy at Google or Meta can translate to hundreds of millions in annual revenue.

**Key Constraints:**
- Latency: <10ms per prediction at serving time
- Scale: Billions of predictions per day, millions of QPS
- Freshness: Model must adapt to shifting user behavior in near real-time
- Calibration: Predicted probabilities must be well-calibrated (a 0.3 score means ~30% click probability)

---

## System Architecture

```mermaid
graph TB
    subgraph "Data Ingestion"
        A[Impression Logs] --> D[Feature Store]
        B[Click Logs] --> D
        C[User Activity] --> D
    end

    subgraph "Feature Engineering"
        D --> E[User Features]
        D --> F[Ad/Creative Features]
        D --> G[Context Features]
        D --> H[Historical CTR Features]
        E --> I[Feature Vector Assembly]
        F --> I
        G --> I
        H --> I
    end

    subgraph "Training Pipeline"
        I --> J[Training Data Generator]
        J --> K[Model Training]
        K --> L[Calibration]
        L --> M[Model Validation]
        M --> N[Model Registry]
    end

    subgraph "Serving"
        N --> O[Model Cache]
        O --> P[Prediction Service]
        I --> P
        P --> Q[CTR Score]
        Q --> R[Auction Engine]
    end

    subgraph "Feedback Loop"
        R --> S[Ad Display]
        S --> A
        S --> B
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Feature Engineering

### User Features

| Feature Category | Examples | Encoding | Update Frequency |
|-----------------|----------|----------|-----------------|
| Demographics | Age, gender, location, income bracket | One-hot / embedding | Static / slow |
| Interests | Affinity categories, purchase intent segments | Multi-hot embedding | Daily |
| Behavioral | Recent searches, page visits, app usage | Sequence embedding | Hourly |
| Device | OS, browser, screen size, connection type | One-hot | Per-request |
| Temporal | Hour of day, day of week, time since last visit | Cyclical encoding | Per-request |

### Ad / Creative Features

| Feature Category | Examples | Encoding |
|-----------------|----------|----------|
| Ad Identity | Ad ID, campaign ID, advertiser ID | Embedding |
| Creative | Ad format (banner/video/native), size, position | One-hot |
| Content | Title, description, landing page URL | Text embedding (pre-computed) |
| Targeting | Target audience, geo-targeting, device targeting | Multi-hot |
| Historical | Ad-level CTR, impressions, clicks in last 1h/6h/24h/7d | Numeric + bucketized |

### Context Features

| Feature | Description |
|---------|-------------|
| Page content | Topic/category of the page where ad is shown |
| Ad position | Slot position (top, sidebar, in-feed) — strong confounder |
| Time of day | User engagement varies by hour |
| Day of week | Weekend vs. weekday behavior shifts |
| Session depth | How many pages the user has viewed in this session |

### Historical CTR Features

Historical CTR features are among the most predictive. They require a real-time counting system:

```text
historical_ctr = (clicks + alpha * prior_ctr) / (impressions + alpha)

where alpha is a smoothing parameter (Bayesian prior)
```

**Time-decayed CTR** is preferred over lifetime CTR:

```text
decayed_ctr = sum(click_t * exp(-lambda * (now - t))) / sum(impression_t * exp(-lambda * (now - t)))
```

Common windows: 1 hour, 6 hours, 24 hours, 7 days, 30 days. Each window captures different signal — short windows capture trending content, long windows capture stable patterns.

---

## Model Evolution

### Era 1: Logistic Regression (2000s–2010s)

**Why it worked:**
- Simple, interpretable, well-calibrated with proper regularization
- SGD-based training scales to billions of examples
- Feature crosses can be manually engineered

**Limitations:**
- Requires extensive manual feature engineering
- Cannot learn complex nonlinear feature interactions automatically

```text
p(click) = sigmoid(w^T * x + b)
```

Google's **FTRL-Proximal** (Follow The Regularized Leader) was the standard online learning algorithm:

```text
w_{t+1} = argmin_w { g_t^T * w + (1/2 * eta_t) * ||w - w_t||_2^2 + lambda_1 * ||w||_1 }
```

The L1 regularization produces sparse models — critical for serving efficiency.

### Era 2: Gradient Boosted Trees (2010s)

**Advancement:** Automatically captures feature interactions through tree splits.

| Aspect | LR | GBDT |
|--------|-----|------|
| Feature engineering | Manual crosses | Automatic interactions |
| Nonlinearity | Via feature transforms | Built-in |
| Training speed | Very fast (SGD) | Slower (sequential trees) |
| Serving speed | Very fast | Moderate |
| Online learning | Easy | Difficult |

**Hybrid approach:** GBDT for feature generation (leaf indices as features) + LR for final prediction. This was used at many companies before deep models took over.

### Era 3: Deep CTR Models (2016–Present)

#### Wide & Deep (Google, 2016)

The foundational architecture combining memorization and generalization:

```mermaid
graph LR
    subgraph "Wide Component"
        A[Raw Features + Cross Features] --> B[Linear Model]
    end
    subgraph "Deep Component"
        C[Features] --> D[Embedding Layer]
        D --> E[Hidden Layer 1]
        E --> F[Hidden Layer 2]
        F --> G[Hidden Layer 3]
    end
    B --> H[Combine]
    G --> H
    H --> I[Sigmoid Output]

linkStyle default stroke:#888,stroke-width:1.5px;
```

- **Wide**: Linear model for memorization of frequent co-occurrences
- **Deep**: DNN for generalization to unseen feature combinations
- Joint training with shared embeddings

#### DeepFM (Huawei, 2017)

Replaces the wide component with a Factorization Machine, eliminating manual feature cross engineering:

```mermaid
graph TB
    subgraph "FM Component"
        A[Input Features] --> B[First-order Weights]
        A --> C[Embeddings]
        C --> D[Pairwise Inner Products]
        B --> E[FM Output]
        D --> E
    end
    subgraph "Deep Component"
        A --> F[Embedding Layer]
        F --> G[Hidden Layers]
        G --> H[DNN Output]
    end
    E --> I[Final Sigmoid]
    H --> I

linkStyle default stroke:#888,stroke-width:1.5px;
```

FM component captures 2nd-order interactions; DNN captures higher-order interactions.

#### Deep & Cross Network (DCN, Google, 2017)

Introduces the cross network that explicitly learns bounded-degree feature interactions:

```text
x_{l+1} = x_0 * x_l^T * w_l + b_l + x_l
```

Each cross layer adds one degree of interaction. With k cross layers, you model up to (k+1)-order interactions.

#### Deep Interest Network (DIN, Alibaba, 2018)

Uses attention mechanism to activate relevant user interests for each ad:

```mermaid
graph LR
    A[User Behavior Sequence] --> B[Attention Layer]
    C[Target Ad] --> B
    B --> D[Weighted User Representation]
    D --> E[DNN]
    E --> F[CTR Prediction]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Key insight: Not all historical behaviors are equally relevant. DIN computes attention weights between the candidate ad and each historical behavior.

#### Deep Interest Evolution Network (DIEN, Alibaba, 2019)

Extends DIN by modeling the temporal evolution of user interests using GRU with attention:

```text
h_t = GRU(h_{t-1}, e_t)  // interest evolution
a_t = attention(h_t, ad)  // interest-specific attention
```

Captures how user interests drift over time, not just which interests are relevant.

---

## Calibration

Raw model scores are often poorly calibrated — a model might output 0.7 for examples that actually click 40% of the time. Calibration is critical in advertising because:

1. **Auction mechanics**: Bid = pCTR * value, so miscalibrated CTR directly affects bidding
2. **Budget pacing**: Overestimated CTR leads to overspending
3. **Advertiser trust**: Predicted vs. actual CTR discrepancies erode confidence

### Platt Scaling

Fit a logistic regression on model outputs:

```text
calibrated_p = sigmoid(a * logit(raw_p) + b)
```

Parameters a and b are learned on a held-out calibration set. Simple and effective for models that are consistently over- or under-confident.

### Isotonic Regression

A non-parametric approach that fits a monotonically increasing function to the calibration curve:

```text
calibrated_p = isotonic_fit(raw_p)
```

More flexible than Platt scaling but requires more data and can overfit with small calibration sets.

### Calibration at Scale

| Method | Pros | Cons |
|--------|------|------|
| Platt scaling | Simple, few parameters | Assumes sigmoid shape |
| Isotonic regression | Non-parametric, flexible | Needs large calibration set |
| Temperature scaling | Single parameter, fast | Limited expressiveness |
| Bucket-based | Intuitive, easy to monitor | Discontinuous |

Monitor calibration continuously in production. Track predicted vs. actual CTR in buckets — deciles work well. Alert on drift the moment it appears. A miscalibrated model is worse than an inaccurate one.

---

## Training at Massive Scale

### Scale of the Problem

| Company | Training Examples/Day | Model Parameters | Features |
|---------|----------------------|-----------------|----------|
| Google | Billions | Billions | Hundreds of millions |
| Meta | Billions | Billions | Billions (sparse) |
| Alibaba | Billions | Billions | Hundreds of millions |

### Online Learning

Batch retraining (daily/weekly) is insufficient for CTR models because:
- New ads launch constantly
- User interests shift rapidly
- Data distribution changes (seasonality, trends)

**Online learning** updates model parameters continuously with streaming data:

```text
For each new (x, y) from impression/click stream:
    prediction = model.predict(x)
    loss = cross_entropy(y, prediction)
    model.update(loss)  // SGD step
```

**Challenges:**
- Catastrophic forgetting: model forgets older patterns
- Distribution shift: sudden changes (e.g., Black Friday) can destabilize
- Feature staleness: some features update slower than the model

**Solution:** Hybrid approach — daily full retraining + hourly/daily online fine-tuning.

### Negative Downsampling

In CTR data, negatives (non-clicks) vastly outnumber positives (clicks). Typical CTR is 1-3%, so the dataset is 97-99% negative.

**Negative downsampling** randomly keeps only a fraction `r` of negatives:

```text
downsampled_loss = -[y * log(p) + (1/r) * (1-y) * log(1-p)]
```

The `1/r` correction factor preserves probability calibration after downsampling.

Benefits:
- Faster training (less data)
- Better balanced batches
- Improved convergence

### Distributed Training

| Approach | Description | Use Case |
|----------|-------------|----------|
| Data parallelism | Split data across workers, sync gradients | Standard approach |
| Model parallelism | Split model across workers (for huge models) | Billion-param models |
| Hybrid | Data parallel for bottom layers, model parallel for top | Large sparse models |

**Parameter servers** are common for sparse embedding tables — each server holds a shard of embeddings.

---

## Serving Architecture

### Latency Budget

```text
Total: < 10ms
├── Feature lookup: 2-3ms (from feature store / cache)
├── Feature preprocessing: 1ms
├── Model inference: 2-3ms
├── Calibration: <1ms
└── Network/overhead: 2ms
```

### Serving Optimizations

| Optimization | Description | Impact |
|-------------|-------------|--------|
| Model distillation | Train small model from large teacher | 5-10x faster inference |
| Quantization | FP32 → INT8 | 2-4x speedup, minimal accuracy loss |
| Embedding caching | Cache frequent user/ad embeddings | Reduces lookup latency |
| Batch inference | Group requests arriving within same ms | GPU utilization |
| Feature precomputation | Precompute user embeddings offline | Reduces online computation |

### High-QPS Architecture

```mermaid
graph LR
    A[Ad Request] --> B[Load Balancer]
    B --> C[Prediction Server 1]
    B --> D[Prediction Server 2]
    B --> E[Prediction Server N]
    C --> F[Feature Cache]
    D --> F
    E --> F
    F --> G[Feature Store]
    C --> H[Model Cache]
    D --> H
    E --> H

linkStyle default stroke:#888,stroke-width:1.5px;
```

Key design choices:
- **Stateless prediction servers**: Easy to scale horizontally
- **Feature caching**: Redis/Memcached for hot features (user embeddings, ad embeddings)
- **Model sharding**: Large embedding tables sharded across servers
- **Graceful degradation**: If model is slow, fall back to simpler model or cached predictions

---

## Real-World Systems

### Google: Wide & Deep → Deep & Cross

- Pioneered online learning with FTRL-Proximal
- Wide & Deep (2016) became the industry template
- Evolved to DCN-v2 for better feature interaction learning
- Serves billions of predictions per day across Search, YouTube, Display

### Meta: DLRM (Deep Learning Recommendation Model)

- Custom architecture optimized for sparse + dense feature interaction
- Embedding tables are massive (billions of parameters)
- Developed custom GPU training frameworks (DLRM benchmark)
- Focus on embedding table compression and caching

### Alibaba: DIN / DIEN

- Attention-based models that activate relevant user interests
- DIEN models interest evolution over time
- Trained on Taobao's massive e-commerce data
- Demonstrated significant revenue lift over non-attention models

---

## Interview Angle

### How to Approach This Problem

1. **Clarify requirements** (2 min)
   - What's the scale? (QPS, training data size)
   - What's the latency budget?
   - Is this a new system or improving an existing one?
   - Online learning or batch?

2. **Start with features** (5 min)
   - User features, ad features, context features
   - Historical CTR features (most important!)
   - Feature freshness requirements

3. **Propose a model** (5 min)
   - Start simple (logistic regression baseline)
   - Explain why you'd move to deep models
   - Discuss Wide & Deep / DeepFM tradeoffs

4. **Address scale** (5 min)
   - Training: distributed training, online learning, negative downsampling
   - Serving: latency budget, caching, model optimization

5. **Discuss calibration and monitoring** (3 min)
   - Why calibration matters for ads
   - How to monitor in production
   - What metrics to track

### Common Follow-Up Questions

| Question | Key Points |
|----------|------------|
| How do you handle cold-start for new ads? | Use advertiser-level features, content-based features, explore/exploit |
| How do you prevent feedback loops? | Random exploration traffic, counterfactual reasoning |
| How do you handle position bias? | Include position as feature during training, remove during serving |
| How do you detect and handle feature drift? | Monitor feature distributions, PSI (Population Stability Index), automated retraining triggers |
| What loss function do you use? | Weighted cross-entropy with negative downsampling correction |

### Key Metrics to Mention

- **AUC-ROC**: Ranking quality (primary offline metric)
- **Log-loss**: Calibration quality
- **NE (Normalized Entropy)**: log_loss / entropy(background_CTR) — Google's preferred metric
- **Calibration error**: |predicted_CTR - actual_CTR| in buckets
- **Revenue lift**: Ultimate business metric (A/B test)

---

## Key Takeaways

1. CTR prediction is a feature engineering problem as much as a modeling problem. Historical CTR features are the strongest signal — don't ignore them for fancier architectures
2. **Calibration matters** more in ads than in most ML applications because it directly affects auction outcomes and budgets
3. **Latency is non-negotiable** — every millisecond of serving latency costs revenue
4. **Online learning** is essential for adapting to rapidly changing ad inventory and user behavior
5. The model architecture evolution (LR → GBDT → Wide&Deep → DCN/DIN) reflects increasing ability to automatically learn feature interactions
6. Always start with a simple baseline and justify complexity — interviewers want to see principled decision-making

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is calibration especially critical in CTR prediction compared to other classification tasks?", "options": ["CTR data has more features than other problems", "Miscalibrated CTR directly affects auction outcomes, bid amounts, and advertiser budgets", "Calibration is required by advertising regulations", "CTR models cannot be evaluated with AUC-ROC"], "correct": 1, "explanation": "In ads, predicted CTR is multiplied by bid value to determine ad ranking and pricing. A model predicting 5% CTR for ads that actually get 2% causes advertisers to overpay by 2.5x, eroding trust and misallocating budget."}, {"question": "What does the Wide & Deep architecture combine, and why?", "options": ["A wide decision tree with a deep random forest for ensemble diversity", "A linear model for memorization of frequent co-occurrences with a DNN for generalization to unseen feature combinations", "A wide convolutional layer with a deep transformer for image and text processing", "A wide feature set with deep feature selection to reduce dimensionality"], "correct": 1, "explanation": "The wide component (linear model) captures memorization of frequently co-occurring features through explicit crosses. The deep component (DNN) learns embeddings and generalizes to feature combinations not seen in training. Joint training unifies both."}, {"question": "What is the purpose of the 1/r correction factor in negative downsampling for CTR training?", "options": ["It increases the learning rate for negative examples", "It reweights the loss to preserve probability calibration after discarding a fraction of negatives", "It converts the binary classification into a regression problem", "It ensures positive and negative examples are equally represented in each batch"], "correct": 1, "explanation": "When keeping only a fraction r of negatives, the loss must be corrected with 1/r on negative examples. Without this correction, the model would overestimate CTR because it was trained on a dataset with fewer negatives than the true distribution."}, {"question": "Which model architecture introduced the cross network that explicitly learns bounded-degree feature interactions?", "options": ["DeepFM", "Wide & Deep", "Deep & Cross Network (DCN)", "Deep Interest Network (DIN)"], "correct": 2, "explanation": "DCN introduced the cross network where each layer adds one degree of polynomial feature interaction. With k cross layers, the network models up to (k+1)-order interactions, providing explicit and bounded interaction learning."}, {"question": "Why is online learning essential for CTR models in production?", "options": ["Online learning eliminates the need for feature engineering", "New ads launch constantly, user interests shift rapidly, and data distributions change with seasonality, making batch retraining insufficient", "Online learning always outperforms batch retraining in AUC", "Batch training cannot handle the scale of CTR data"], "correct": 1, "explanation": "The ad ecosystem changes rapidly: new ads appear daily, user interests shift, and events like Black Friday alter distributions. Online learning enables continuous adaptation, while batch retraining would leave the model stale between updates."}]'></div>
