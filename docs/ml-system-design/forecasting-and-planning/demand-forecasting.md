---
title: Demand Forecasting System
tags:
  - ml-system-design
  - forecasting
  - demand-forecasting
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Demand Forecasting System

## Problem Statement

Demand forecasting is the foundation every operations team relies on — inventory planning, staffing, pricing, and supply chain all depend on a good forecast. The challenge is predicting demand across granularities (national to SKU-store level) where patterns differ, data sparsity varies, and errors cascade downstream.

???+ eli5 "🧸 Explain Like I'm 5"
    Demand forecasting is guessing how many people will want something before they ask for it. A grocery store predicts how many gallons of milk to stock on Saturday; Amazon predicts how many units of a product to pre-ship to warehouses near you. The hard part is getting that prediction right for millions of individual products at thousands of locations, each with their own seasonal patterns and quirks.

---

## Why It Matters

| Domain | Forecast Horizon | Impact of Error |
|--------|-----------------|-----------------|
| Grocery retail | Days to weeks | Spoilage, stockouts, lost revenue |
| Ride-sharing | Minutes to hours | Surge pricing, driver supply imbalance |
| E-commerce | Hours to months | Warehouse staffing, ad spend, inventory |
| Hospitality | Days to months | Overbooking, empty rooms, pricing |

---

## System Architecture

```mermaid
flowchart TD
    subgraph Data Sources
        A[Historical Sales] --> F[Feature Store]
        B[Calendar / Holidays] --> F
        C[Weather API] --> F
        D[Promotions Plan] --> F
        E[External Events] --> F
    end

    subgraph Forecasting Pipeline
        F --> G{Granularity Router}
        G -->|Aggregate| H[Global Model]
        G -->|SKU/Store| I[Local Models]
        G -->|Sparse/Intermittent| J[Croston / TSB]
        H --> K[Hierarchical Reconciliation]
        I --> K
        J --> K
    end

    subgraph Model Layer
        K --> L[Ensemble]
        L --> L1[LightGBM / XGBoost]
        L --> L2[DeepAR / TFT]
        L --> L3[Statistical Baseline]
        L1 --> M[Point Forecast]
        L2 --> N[Probabilistic Forecast]
        L3 --> M
    end

    subgraph Serving
        M --> O[Forecast Store]
        N --> O
        O --> P["Downstream: Inventory / Pricing / Staffing"]
    end

    style K fill:#f9f,stroke:#333
    style N fill:#bbf,stroke:#333

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Model Taxonomy

### Classical Statistical Methods

| Method | Strengths | Weaknesses |
|--------|-----------|------------|
| ARIMA / SARIMA | Well-understood, interpretable | Linear assumptions, univariate |
| ETS (Exponential Smoothing) | Handles trend + seasonality | Struggles with complex patterns |
| Prophet (Meta) | Holidays, changepoints, easy to use | Can underperform ML on complex data |
| Croston's Method | Intermittent demand | No seasonality modeling |

### Machine Learning

| Method | Strengths | Weaknesses |
|--------|-----------|------------|
| LightGBM / XGBoost | Fast, handles tabular features well | No native temporal modeling |
| Random Forest | Robust, less tuning | Slower, weaker on sequences |
| Elastic Net | Regularized, good baseline | Linear |

### Deep Learning

| Method | Strengths | Weaknesses |
|--------|-----------|------------|
| DeepAR (Amazon) | Probabilistic, shared weights across series | Needs many related series |
| N-BEATS | Interpretable decomposition, strong accuracy | Computationally expensive |
| Temporal Fusion Transformer (TFT) | Interpretable attention, variable selection | Complex, needs tuning |
| TiDE | Fast, competitive with TFT | Newer, less battle-tested |

---

## Hierarchical Forecasting

Real businesses need forecasts at multiple levels that are **coherent** (they add up):

```text
National Total
├── Region A
│   ├── Store 1
│   │   ├── SKU: Organic Milk
│   │   └── SKU: Whole Wheat Bread
│   └── Store 2
└── Region B
    └── ...
```

### Reconciliation Approaches

| Approach | Description | When to Use |
|----------|-------------|-------------|
| Bottom-Up | Forecast at leaf level, sum up | Most data at leaf level |
| Top-Down | Forecast at top, distribute by historical ratios | Limited leaf data |
| Middle-Out | Forecast at mid-level, reconcile both directions | Mixed data availability |
| Optimal Reconciliation (MinT) | Learn reconciliation matrix to minimize forecast variance | Best accuracy, more complex |

**Interview tip**: Start with bottom-up or top-down, then mention MinT as the state-of-the-art. Show you understand the coherence constraint.

---

## Feature Engineering

### Calendar Features

```python
# Core calendar features
features = {
    "day_of_week": int,       # 0-6
    "month": int,             # 1-12
    "is_weekend": bool,
    "is_holiday": bool,       # country-specific
    "days_until_holiday": int,# proximity effect
    "is_month_start": bool,   # paycheck effects
    "week_of_year": int,
    "quarter": int,
}
```

### Domain-Specific Features

| Domain | Key Features |
|--------|-------------|
| Grocery | Weather (temperature, precipitation), local events, SNAP payment dates |
| Ride-sharing | Concert/game schedules, airport arrivals, rain/snow indicator |
| E-commerce | Promotion calendar, competitor pricing, marketing spend |

### Feature Engineering Tips

- **Lag features**: 7-day, 14-day, 28-day lags capture weekly patterns
- **Rolling statistics**: 7/28/90-day rolling mean, std, min, max
- **Cyclical encoding**: Encode day-of-week as sin/cos, not raw integers
- **Promo features**: Binary flag, discount depth, days since last promo
- **Event features**: Days until/since major event (Super Bowl, Black Friday)

---

## Intermittent Demand

Products with many zero-demand periods (spare parts, niche grocery items).

### Croston's Method

```text
If demand occurs:
    Update demand estimate: q_new = q_old + α(demand - q_old)
    Update interval estimate: p_new = p_old + α(interval - p_old)
Forecast = q_new / p_new
```

### TSB (Teunter-Syntetos-Babai) Improvement

Updates the probability of demand occurrence separately from demand size, handling non-stationary intermittency better.

**Interview angle**: Mention Croston for sparse series — ML models with careful feature engineering can also handle this by learning the zero-inflation pattern.

---

## Probabilistic Forecasting

Point forecasts alone are insufficient for decision-making. Inventory optimization needs **uncertainty estimates**.

### Approaches

| Method | Description |
|--------|-------------|
| Quantile Regression | Directly predict specific quantiles (P10, P50, P90) |
| Conformal Prediction | Distribution-free, guaranteed coverage intervals |
| DeepAR / TFT | Parametric output (e.g., negative binomial) giving full distribution |
| Ensemble Spread | Use variance across ensemble members as uncertainty proxy |

### Quantile Loss

```text
L_τ(y, ŷ) = τ * max(y - ŷ, 0) + (1 - τ) * max(ŷ - y, 0)
```

Used to train models that directly optimize for specific quantiles rather than mean squared error.

---

## Evaluation Metrics

| Metric | Formula | Use Case |
|--------|---------|----------|
| MAPE | mean(\|y - ŷ\| / y) * 100 | Percentage error, intuitive but undefined at y=0 |
| SMAPE | mean(\|y - ŷ\| / (\|y\| + \|ŷ\|)) * 100 | Bounded variant of MAPE |
| RMSE | sqrt(mean((y - ŷ)²)) | Penalizes large errors |
| WAPE | sum(\|y - ŷ\|) / sum(y) | Volume-weighted, good for aggregates |
| Weighted Quantile Loss | avg over quantiles of quantile loss | Probabilistic forecast quality |

**Interview tip**: MAPE is problematic for near-zero demand. Prefer WAPE or SMAPE. Always discuss which metric matters for the business use case.

---

## Real-World Systems

### Amazon (DeepAR)

- Trains a single model across millions of related time series
- Autoregressive RNN predicting parameters of a distribution
- Handles cold-start via shared weights across series

### Uber / Lyft

- Forecasts ride demand at geo-hex level (H3 cells) in 5-15 minute windows
- Inputs: historical ride counts, events, weather, time features
- Feeds into driver repositioning and surge pricing

### DoorDash

- Predicts order volume per store per 15-minute interval
- Features: store capacity, historical patterns, promotions, weather
- Critical for dasher scheduling and prep-time estimation

---

## Serving Architecture

```text
┌─────────────────────────────────────────────────┐
│              Forecast Service                     │
│  ┌───────────┐  ┌───────────┐  ┌───────────┐   │
│  │ Batch Job │  │ Near-Real │  │  Online    │   │
│  │ (daily)   │  │  (hourly) │  │  (stream)  │   │
│  └───────────┘  └───────────┘  └───────────┘   │
│       │              │              │            │
│       ▼              ▼              ▼            │
│  ┌───────────────────────────────────────┐      │
│  │         Forecast Store (Redis/DB)     │      │
│  └───────────────────────────────────────┘      │
│       │              │              │            │
│       ▼              ▼              ▼            │
│  Inventory       Pricing        Staffing         │
│  Planning        Engine         Scheduler         │
└─────────────────────────────────────────────────┘
```

---

## Interview Tips

1. **Start with the business context** — forecast horizon, granularity, and what decisions depend on the forecast
2. **Begin simple** — statistical baseline (ETS/Prophet) → gradient boosted trees → deep learning
3. **Emphasize feature engineering** — this is where 80% of the accuracy gain comes from
4. **Discuss hierarchical reconciliation** — shows depth; most candidates skip this
5. **Always mention probabilistic forecasting** — inventory and pricing need uncertainty, not just point estimates
6. **Know the tradeoffs** — deep learning needs lots of data, classical methods are interpretable, ML is the pragmatic middle ground
7. **Have a real company example ready** — Amazon DeepAR, Uber demand forecasting, or Walmart's system

---

## Common Pitfalls

- Forecasting at too granular a level without enough data → noisy forecasts
- Ignoring hierarchical coherence → forecasts that don't add up
- Using MAPE for intermittent demand → undefined or misleading
- Not accounting for promotions/holidays → systematic bias
- Overfitting to recent anomalies (COVID, one-off events)
- Training on stale data — demand patterns shift

---

## Key References

- **DeepAR**: Salinas et al., "DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks" (2020)
- **N-BEATS**: Oreshkin et al., "N-BEATS: Neural Basis Expansion Analysis" (2020)
- **TFT**: Lim et al., "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting" (2021)
- **Prophet**: Taylor & Letham, "Forecasting at Scale" (2018)
- **Hierarchical Forecasting**: Hyndman et al., "Optimal Combination Forecasts for Hierarchical Time Series" (2011)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the Optimal Reconciliation (MinT) approach do differently from bottom-up or top-down hierarchical forecasting?", "options": ["It only forecasts at the leaf level and sums upward", "It learns a reconciliation matrix that minimizes the total forecast variance across all levels", "It forces all levels to use the same model architecture", "It eliminates the need for hierarchical consistency entirely"], "correct": 1, "explanation": "MinT (Minimum Trace) computes an optimal linear combination of base forecasts at all levels by learning a reconciliation matrix that minimizes the trace of the forecast error covariance matrix. This produces coherent forecasts with provably lower variance than naive bottom-up or top-down approaches."}, {"question": "Why is Croston&#39;s method specifically designed for intermittent demand, and how does it work?", "options": ["It applies ARIMA with automatic order selection to sparse series", "It separately estimates the demand size and the inter-arrival interval, then forecasts as their ratio", "It fills in zero-demand periods with interpolated values before fitting a standard model", "It uses deep learning to learn zero-inflation patterns automatically"], "correct": 1, "explanation": "Croston&#39;s method maintains two separate exponential smoothing estimates: one for the demand quantity when demand occurs, and one for the interval between demand occurrences. The forecast is the ratio of these two, which naturally handles series where most periods have zero demand."}, {"question": "Why is MAPE a poor metric for evaluating demand forecasts on intermittent-demand products?", "options": ["MAPE always overestimates error for high-volume products", "MAPE is undefined or approaches infinity when actual demand is zero or near-zero, and it asymmetrically penalizes over- vs under-forecasts", "MAPE cannot be computed for probabilistic forecasts, only point forecasts", "MAPE requires a holdout set that intermittent products rarely have"], "correct": 1, "explanation": "When actual demand y is zero or very close to zero, the division by y in MAPE produces undefined or extremely large values. Additionally, MAPE penalizes over-forecasting more than under-forecasting for the same absolute error. WAPE or SMAPE are preferred alternatives for intermittent series."}, {"question": "What key architectural advantage does Amazon&#39;s DeepAR have over training separate models per product SKU?", "options": ["It requires less feature engineering per SKU", "It shares learned parameters across millions of related time series, enabling cold-start forecasting for new products", "It eliminates the need for hierarchical reconciliation", "It produces deterministic point forecasts instead of distributions"], "correct": 1, "explanation": "DeepAR trains a single autoregressive RNN across many related time series with shared weights. This enables knowledge transfer — a new or sparse SKU benefits from patterns learned from similar products. It also outputs distributional parameters (e.g., negative binomial), enabling probabilistic forecasts from a single model."}, {"question": "What is the purpose of quantile loss (pinball loss) in demand forecasting, and how does it differ from MSE?", "options": ["It is a regularization term that prevents overfitting in gradient boosted models", "It trains models to directly predict specific quantiles of the demand distribution, rather than just the conditional mean", "It measures the correlation between forecast error and external features", "It is identical to MSE but normalized to a 0-1 scale"], "correct": 1, "explanation": "Quantile loss L_τ penalizes under-predictions and over-predictions asymmetrically based on the target quantile τ. Training with τ=0.9 teaches the model to predict the 90th percentile of demand, which is directly useful for inventory decisions where you need to cover demand with a specific probability — something MSE (which targets the mean) cannot provide."}]'></div>

<div class="flashcard-deck" data-deck-id="demand-forecasting" data-cards='[{"front": "What is demand forecasting and why is it critical?", "back": "Predicting future product demand to optimize inventory, production, and supply chain. Accurate forecasts reduce stockouts (lost revenue) and overstock (wasted inventory carrying costs)."}, {"front": "What models are commonly used for demand forecasting?", "back": "Time series (ARIMA, Prophet) for stable patterns, gradient boosted trees for feature-rich demand signals, and deep learning (DeepAR, Temporal Fusion Transformer) for complex multi-product forecasts."}, {"front": "How does the system handle new products with no sales history?", "back": "Cold-start approaches: lookalike modeling (match new product to similar existing products), attribute-based forecasting (predict from product features), and category averages as baselines."}, {"front": "What is the challenge of multi-echelon demand forecasting?", "back": "Demand varies across warehouse, regional, and store levels. A hierarchical forecasting approach ensures consistency: bottom-level forecasts sum to top-level forecasts using reconciliation methods."}, {"front": "How does promotion and pricing affect demand forecasts?", "back": "Promotions create demand spikes. The model must incorporate promotion features (discount depth, duration, channel) and price elasticity. Cannibalization effects (one promotion hurting another product) add complexity."}, {"front": "What external factors influence demand forecasting?", "back": "Weather, holidays, competitor actions, economic indicators, social media trends, and supply chain disruptions. These are modeled as exogenous features to improve forecast accuracy."}, {"front": "How is demand forecasting evaluated?", "back": "Forecast accuracy at different horizons (daily, weekly, monthly), bias (systematic over/under forecasting), inventory metrics (stockout rate, inventory turns), and business impact (revenue from improved availability)."}]'></div>
