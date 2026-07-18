---
title: Design an Ad Click Prediction System
tags:
  - ml-system-design
  - case-studies
  - ad-prediction
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Design an Ad Click Prediction System

???+ eli5 "🧸 Explain Like I'm 5"
    When you see an ad, the platform predicted you'd probably click it. CTR prediction is the ML model that makes that call — for 10 billion ads per day, in under 10 milliseconds each. It uses features like who you are, what you've been doing, what ad it is, and what time it is to estimate click probability. This probability feeds directly into the auction that decides which ads get shown and at what price.

## Problem Statement

Design an ad click-through rate (CTR) prediction system for a digital advertising platform serving 10B+ ad impressions per day. The system must predict the probability of a user clicking on a given ad in real-time, with inference latency under 10ms at the 99th percentile. The prediction feeds into an auction mechanism that determines ad ranking and pricing.

## Clarifying Questions to Ask

- **Auction mechanism**: Is this a first-price or second-price (GSP/VCG) auction? The CTR prediction directly determines bid ranking and cost-per-click.
- **Ad types**: Are we predicting for display ads, search ads, video ads, or native ads? Each has different feature sets and user interaction patterns.
- **Cold start**: How do we handle new ads with no impression history and new advertisers?
- **Feature freshness**: How important is real-time feature freshness (e.g., user's last 5 minutes of behavior) vs. offline features?
- **Calibration requirements**: Does the predicted probability need to be well-calibrated (i.e., if we predict 2% CTR, is it actually 2%)? This is critical for auction fairness and billing.

## High-Level Architecture

```mermaid
graph LR
    A[Ad Request<br/>10B+ /day] --> B[Ad Server]
    B --> C[User Feature<br/>Fetch - Redis]
    B --> D[Ad Feature<br/>Fetch - Redis]
    B --> E[Context Feature<br/>Computation]
    C --> F[CTR Prediction<br/>Model Service]
    D --> F
    E --> F
    F --> G[Auction Engine]
    G --> H["Ad Selection<br/>& Pricing"]
    H --> I[Serve Ad to User]
    
    J[Click/Impression<br/>Events] --> K[Kafka Stream]
    K --> L[Feature Pipeline<br/>Flink]
    L --> M[Feature Store<br/>Redis + Offline]
    K --> N[Training Data<br/>Pipeline]
    N --> O[Model Training<br/>GPU Cluster]
    O --> P[Model Registry]
    P --> F
    
    K --> Q[Real-Time<br/>Feature Updates]
    Q --> M

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **binary classification** problem: given (user, ad, context), predict P(click = 1). The prediction must be:
- **Accurate**: High AUC to distinguish clicked vs. non-clicked ads.
- **Well-calibrated**: Predicted probabilities should match observed click rates. This is critical because the ad auction multiplies bid × predicted CTR to determine ranking. Miscalibration leads to suboptimal auction outcomes and advertiser distrust.
- **Fast**: <10ms inference per ad candidate, scoring 100-500 candidates per request.

### Objective Function

- **Primary**: Binary cross-entropy with calibration-aware training.
- **Weighted loss**: Weight positive examples (clicks) higher to handle class imbalance (~2-5% CTR across most ad formats).
- **Calibration loss term**: Add a post-hoc calibration layer (temperature scaling or isotonic regression) to ensure predicted probabilities are well-calibrated.
- **Auxiliary objectives**: Multi-task learning with secondary heads for conversion prediction and engagement prediction (view time, interaction).

### Evaluation Metrics

| Offline | Online |
|---------|--------|
| AUC-ROC (discrimination) | Revenue per thousand impressions (RPM) |
| Log-loss (calibration) | Actual vs. predicted CTR (calibration curve) |
| Calibration error (ECE) | Advertiser ROI / ROAS |
| NDCG (ranking quality) | User experience metrics (ad load tolerance) |
| Per-segment AUC (by ad format, user type) | Fill rate, coverage |

## Step 2: Data

### Data Sources

- **Impression logs**: 10B+ impressions/day. Each log contains: user ID, ad ID, ad creative features, targeting features, position, device, timestamp, and click/no-click label.
- **User behavior**: Search history, browsing history, purchase history, app usage, demographic data (age, gender, location).
- **Ad features**: Advertiser ID, campaign ID, creative type (text, image, video), targeting criteria, bid amount, historical CTR, ad quality score.
- **Context features**: Page content (for contextual targeting), time of day, day of week, device type, OS, browser, ad position on page.
- **Cross features**: User-advertiser historical interaction, user-category interest, user-device-preferred ad format.

### Feature Engineering

- **User features (200+)**:
  - Demographics: age_bucket, gender, country, city.
  - Behavioral: 7-day click count, 30-day purchase count, top-5 clicked ad categories, average session duration, clicks-per-impression ratio.
  - Real-time: last 10 clicked ads, last 5 searched queries, session depth, time since last click.

- **Ad features (100+)**:
  - Creative: ad_format, has_video, image_count, text_length, headline_sentiment.
  - Performance: 7-day CTR, 30-day CTR, impression count, click count, conversion rate.
  - Advertiser: advertiser_tier, account_age, historical_spend, category.

- **Context features (50+)**:
  - Page: content_category, page_quality_score, ad_density.
  - Session: hour_of_day, day_of_week, is_weekend, is_holiday.
  - Device: device_type, screen_size, connection_type.

- **Cross features (100+)**:
  - User-ad: user_has_clicked_advertiser_before, user_category_affinity_score.
  - User-context: user_hour_activity_pattern, user_device_preference.
  - Ad-context: ad_position_ctr (historical CTR at this position), ad_page_category_relevance.

### Labeling

- **Positive**: User clicked the ad.
- **Negative**: Ad was shown but not clicked. Note: position bias exists — ads shown first get more clicks. Address with position-aware modeling or inverse propensity weighting.
- **Delayed feedback**: Some conversions happen hours/days after the click. Use a separate conversion prediction model with delayed labels.

## Step 3: Model

### Model Architecture

**Primary model: Deep & Cross Network v2 (DCN-V2)**
- **Why DCN-V2**: Cross layers model feature interactions explicitly — the deep network handles higher-order patterns. Together, they handle 400+ sparse and dense features efficiently. Google, Microsoft, and Meta all use it. That's the industry standard for a reason.
- **Architecture**:
  - **Embedding layer**: Each sparse feature mapped to a 16-64 dimensional embedding. ~10M embedding parameters.
  - **Cross network**: 4 cross layers that learn explicit polynomial feature interactions up to order 4+.
  - **Deep network**: 5-layer MLP (1024 → 512 → 256 → 128 → 64) with ReLU and dropout.
  - **Output**: Cross and deep outputs concatenated → single sigmoid for CTR.
  - **Multi-task heads**: Shared bottom with separate towers for CTR (primary), conversion (secondary), and engagement (tertiary).
- **Total parameters**: ~100M (mostly embeddings).
- **Training**: Distributed training on 32x A100 GPUs, Adam optimizer, batch size 8192. Trained on 30 days of data (~300B examples). Retrain daily with incremental fine-tuning.

### Why Not Other Models

- **Wide & Deep**: Good but cross network in DCN-V2 learns feature interactions more efficiently than the wide component.
- **DeepFM**: Similar to DCN-V2 but FM component is limited to second-order interactions. Cross network generalizes to higher orders.
- **DIN (Deep Interest Network)**: Better for capturing sequential user behavior, but adds latency for attention computation. Use as a variant for retargeting campaigns where user behavior sequence is critical.
- **Tree-based models**: Too slow for 400+ sparse features with embedding lookups. XGBoost can't handle high-cardinality categorical features as elegantly as deep models.

### Calibration

- **Temperature scaling**: Learn a single temperature parameter on a held-out calibration set. Apply `calibrated_prob = sigmoid(logit / temperature)` post-inference.
- **Isotonic regression**: Non-parametric calibration. Fit a piecewise constant function on validation set predictions vs. observed CTR.
- **Bucket calibration**: Group predictions into 100 buckets. For each bucket, adjust the predicted CTR to match the observed CTR. Apply corrections at serving time.

## Step 4: Serving & Inference

### Serving Flow

```text
Ad request (10B+ /day ≈ 120K QPS peak)
  → Ad Server receives request
  → Candidate retrieval (return 100-500 candidate ads)
  → Parallel feature fetch:
      → User features from Redis: <2ms
      → Ad features from Redis: <2ms
      → Context features computed inline: <1ms
  → Feature assembly: <1ms
  → CTR model inference (batched, ONNX): <5ms for 500 candidates
  → Auction: rank by bid × pCTR, determine winners and prices: <1ms
  → Serve winning ad
  → Total: <15ms p99
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Ad impressions/day | 10B+ |
| Peak QPS | 120K |
| Inference latency p99 | 10ms |
| Candidates per request | 100-500 |
| Features per (user, ad) pair | 400+ |
| Embedding table size | ~10M entries × 32-d avg = ~1.2GB |
| Model parameters | ~100M |
| Feature store (Redis) | 5TB, 50 nodes |
| Training data/day | 10B+ examples |
| Retraining frequency | Daily (incremental), weekly (full) |

### Infrastructure

- **Model serving**: ONNX Runtime with INT8 quantization for embedding lookup and MLP. GPU serving (A10G) for batched inference when latency budget allows. CPU serving (ONNX) for ultra-low-latency paths.
- **Feature store**: Redis cluster (50 nodes, 5TB). User features updated in real-time via Flink. Ad features updated hourly via batch pipeline.
- **A/B testing infrastructure**: Multi-layer experimentation. Model experiments (new architectures, features) and system experiments (different candidate retrieval, auction mechanics) run independently.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Test set**: Last 3 days of data (ad CTR patterns shift quickly).
- **Primary metric**: AUC-ROC. Target: >0.78 for display ads, >0.85 for search ads.
- **Calibration**: Expected Calibration Error (ECE) < 0.01. Plot calibration curve weekly.
- **Segment analysis**: AUC by ad format, user segment, advertiser tier, traffic source.

### A/B Testing

- **Online metrics**: RPM (revenue per 1000 impressions), actual CTR, advertiser ROAS, user engagement (time on site, return rate).
- **Calibration monitoring**: Track predicted vs. actual CTR daily. Alert if ratio deviates >5%.
- **Experiment velocity**: Run 10-20 concurrent experiments (feature additions, architecture changes, threshold tuning) with proper traffic isolation.

### Monitoring

- **Model staleness**: If AUC drops >0.5% on the daily evaluation set, trigger retraining.
- **Feature drift**: Monitor distribution of top-20 features daily. Alert on significant shifts.
- **Serving latency**: Per-stage latency breakdown. Alert if inference p99 > 10ms.

## Step 6: Edge Cases & Scale

### Cold Start (New Ads)

- New ads have no historical CTR. Use:
  - Advertiser historical CTR as prior.
  - Ad creative features (image quality, text sentiment) to predict initial CTR.
  - Similar ad retrieval (find ads with similar creative/targeting and use their CTR as warm start).
  - Thompson sampling or epsilon-greedy exploration to gather initial data.

### Cold Start (New Users)

- New users have no behavioral history. Use:
  - Contextual features (page content, device, location) for initial targeting.
  - Population-level CTR priors for user segments.
  - Rapidly update user feature vector after first few interactions via real-time feature pipeline.

### Calibration Drift

- Auction fairness requires well-calibrated predictions. If calibration drifts:
  - Apply post-hoc isotonic regression on a daily calibration set.
  - Monitor calibration by advertiser — if one advertiser's predicted CTR consistently exceeds actual CTR, they're being overcharged.

### Feature Freshness

- Real-time features (last 5 clicks, current session behavior) are highly predictive. Ensure:
  - Feature store updates within 1 second of event.
  - Feature serving latency <2ms from Redis.
  - Fallback to offline features if real-time features are stale (>5 minutes).

### Extreme Scale

- 10B impressions/day requires 50K+ CPU cores for inference. Use:
  - INT8 quantization for 2-4x throughput improvement.
  - Model pruning (remove 30-50% of embedding entries with lowest frequency).
  - Hierarchical scoring: cheap model scores all 500 candidates, expensive model reranks top-50.

## Common Mistakes

1. **Not calibrating predictions**: A model with high AUC but poor calibration will break the auction. An ad with predicted 5% CTR but actual 2% CTR means the advertiser is overpaying by 2.5x.
2. **Ignoring position bias**: Ads at the top of the page get more clicks regardless of relevance. Use position-aware features during training and evaluate CTR at the same position.
3. **Stale features**: Using yesterday's user features when real-time features are 10x more predictive. Invest in streaming feature pipeline.
4. **Training on all impressions equally**: Rare ad formats and long-tail advertisers have less data. Use stratified sampling or upweight rare segments to avoid a model that only works for display ads from large advertisers.
5. **Not multi-tasking**: Click, conversion, and engagement signals are correlated. Multi-task learning shares information across tasks and improves each individual prediction.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem & Requirements | 10B impressions/day, 120K QPS, 10ms p99, calibration critical |
| 3-7 min | ML Framing | Binary classification, calibration-aware, multi-task (CTR + conversion) |
| 7-12 min | Features | 400+ features: user behavioral, ad performance, context, cross features |
| 12-17 min | Model | DCN-V2, 100M params, cross + deep layers, calibration via temperature scaling |
| 17-21 min | Serving | ONNX INT8, Redis feature store, <15ms end-to-end |
| 21-25 min | Training | 300B examples, daily retrain, distributed GPU training |
| 25-28 min | Evaluation | AUC + calibration error, A/B with RPM, calibration monitoring |
| 28-30 min | Edge Cases | Cold start (ads + users), calibration drift, position bias |

## Walkthrough

???+ example "Step 1: Requirements"

    The system serves 10B+ ad impressions/day with 120K QPS peak. Inference must complete in under 10ms p99 for each candidate, scoring 100–500 candidates per request. Calibration is critical — miscalibrated CTR predictions skew auction outcomes and overcharge advertisers. The system must handle cold start for new ads (no impression history) and new users (no behavioral history), and maintain 400+ sparse and dense features per (user, ad) pair.

??? example "Step 2: Metrics"

    | Layer | Metric | Target |
    |-------|--------|--------|
    | Discrimination | AUC-ROC | > 0.78 (display), > 0.85 (search) |
    | Calibration | ECE | < 0.01 |
    | Online | RPM, actual CTR, advertiser ROAS | Monitor vs baseline |
    | Segment | Per-ad-format AUC, per-user-segment AUC | No segment below 0.70 |

    Log-loss and calibration curves are tracked daily; a ratio of predicted-to-actual CTR deviating more than 5 % triggers investigation.

??? example "Step 3: Data & Features"

    **Sources:** 10B+ impression logs/day, user behavioral stream (searches, clicks, purchases), ad creative metadata, contextual signals (page, device, time). **Feature counts:** user (200+), ad (100+), context (50+), cross (100+). Real-time features (last 5 clicks, session velocity) are computed via Flink and served from Redis with sub-second freshness. Labeling uses click/no-click with position-aware inverse propensity weighting.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[User Features] --> B[Embedding Layer<br/>16-64 dim]
        C[Ad Features] --> B
        D[Context Features] --> B
        B --> E[Cross Network<br/>4 layers]
        B --> F[Deep Network<br/>1024-512-256-128-64]
        E --> G[Concat]
        F --> G
        G --> H[CTR Head<br/>Sigmoid]
        G --> I[Conversion Head]
        G --> J[Engagement Head]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    Primary model is DCN-V2 (~100M params, 10M embedding entries). Cross network learns explicit polynomial feature interactions up to order 4; deep network captures higher-order patterns. Multi-task heads share the bottom layers. Trained on 300B examples across 32 A100 GPUs with Adam optimizer. Retrained daily with incremental fine-tuning. Calibration via temperature scaling post-inference.

??? example "Step 5: Serving & Monitoring"

    Inference runs on ONNX Runtime with INT8 quantization — ~5ms for 500 candidates. Feature store is a 50-node Redis cluster (5 TB) updated via Flink streams. **Monitoring:** AUC-ROC on daily eval set (alert if drop > 0.5 %), feature distribution drift (PSI on top-20 features), per-advertiser calibration drift. **Cold start:** new ads use advertiser-level CTR priors + similar-ad retrieval + Thompson sampling; new users rely on contextual features and population-level priors until 5+ interactions accumulated. A/B tests run concurrently (10–20 experiments) with proper traffic isolation.

<div class="quiz" data-questions='[{"question": "Why is calibration especially critical in an ad CTR prediction system that feeds into an auction?", "options": ["Calibration improves AUC-ROC which is the only metric that matters", "Miscalibrated predictions cause suboptimal auction outcomes and incorrect advertiser billing, as bid ranking uses predicted CTR directly", "Calibration reduces model serving latency", "Regulatory requirements mandate calibrated predictions"], "correct": 1, "explanation": "The auction ranks ads by bid x predicted CTR and charges based on predicted CTR. A model predicting 5% CTR for ads that actually get 2% means advertisers are overcharged by 2.5x, breaking auction fairness and eroding trust."}, {"question": "What model architecture does the case study recommend as the primary model, and why?", "options": ["Wide & Deep because it is the simplest architecture", "DeepFM because it eliminates all manual feature engineering", "DCN-V2 because cross layers explicitly model feature interactions up to high order while maintaining a deep network for higher-order interactions, and it is an industry standard", "DIN because it captures sequential user behavior for all ad types"], "correct": 2, "explanation": "DCN-V2 is recommended because it combines explicit polynomial feature interactions via cross layers with a deep network for higher-order interactions. It handles 400+ sparse and dense features efficiently and is used at Google, Microsoft, and Meta."}, {"question": "How does the system handle cold start for new ads with no impression history?", "options": ["It ignores new ads until they accumulate sufficient impressions", "It uses advertiser-level historical CTR, creative features, similar ad retrieval, and exploration strategies like Thompson sampling", "It assigns a random CTR score to new ads", "It requires advertisers to provide their own CTR estimates"], "correct": 1, "explanation": "New ads are bootstrapped using the advertiser historical CTR as a prior, creative features (image quality, text sentiment) to predict initial CTR, and similar ad retrieval for warm-start scores. Thompson sampling explores to gather initial data."}, {"question": "What is the typical latency budget breakdown for CTR model inference serving 100-500 candidates per request?", "options": ["Feature lookup 50ms, model inference 200ms, total ~300ms", "Feature lookup 2-3ms, feature preprocessing 1ms, model inference 2-3ms, calibration <1ms, total <10ms", "All operations complete in under 1ms total", "Model inference takes 50ms and feature lookup is negligible"], "correct": 1, "explanation": "The serving pipeline is tightly budgeted: feature lookup from Redis takes 2-3ms, preprocessing takes 1ms, batched ONNX model inference for 500 candidates takes 2-3ms, calibration is sub-millisecond, with total under 10ms p99."}, {"question": "What is the risk of not addressing position bias in CTR training data?", "options": ["Position bias has no effect on model quality", "The model learns to associate position with relevance, so ads shown at the top get inflated predicted CTR regardless of actual quality, biasing the auction", "Position bias only affects search ads, not display ads", "Ignoring position bias improves model calibration"], "correct": 1, "explanation": "Ads at the top of the page receive more clicks regardless of relevance. Without position-aware features during training, the model conflates position-driven clicks with relevance, inflating predicted CTR for top-positioned ads and biasing auction outcomes."}]'></div>
