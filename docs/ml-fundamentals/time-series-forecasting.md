---
title: "Time Series Forecasting"
tags:
  - ml-fundamentals
  - time-series
  - forecasting
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Time Series Forecasting

## TL;DR

Time series forecasting predicts future values (sales, temperatures, stock prices) using past patterns. Three main approaches: **Classical statistical models** (ARIMA, ETS) work by explicitly decomposing a series into trend, seasonality, and noise — great baselines for a single series. **Gradient boosting** (XGBoost, LightGBM with engineered "lag" features like "what was the value 7 days ago?") dominates industry because it handles many related series at once. **Deep learning models** (DeepAR, Transformer variants) excel when you have many series and can learn patterns that transfer across them. Critical rule: never evaluate with random data splits — you must always train on the past and test on the future, otherwise you're cheating by leaking future information into training. Pick error metrics that match your use case: percentage errors mislead when your values can be close to zero.

## Intuition

Forecasting is like driving by looking in the rearview mirror — you use past patterns to predict the future. The challenge is that the road ahead may have turns you've never seen before. Classical models assume the road is straight with predictable curves (trend + seasonality). ML models learn the road from data, handling complex geometry but requiring many past trips to learn from.

The most common industry mistake: using a hammer (deep learning) when a screwdriver (gradient boosting) would work better. Most real-world forecasting problems have structured, relatively short time series with exogenous features — exactly where gradient boosting shines.

## How It Works

### Stationarity and Decomposition

A time series is **stationary** if its statistical properties (mean, variance, autocorrelation) don't change over time. Most real-world series are non-stationary and need to be made stationary before applying classical methods.

**Decomposition** splits a series into components:

$$y_t = T_t + S_t + R_t$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to pull a messy sales curve apart into manageable pieces. An ice-cream shop's daily sales **yₜ** split into three layers: a slow upward drift **Tₜ** as the business grows, a repeating summer bump **Sₜ** from seasonality, and a random blip **Rₜ** like a one-off street fair. The additive form **yₜ = Tₜ + Sₜ + Rₜ** stacks those layers so you can model each separately and then recombine them into a forecast. Because each piece has its own pattern, the model doesn't have to learn everything at once.

where $T_t$ is trend, $S_t$ is seasonal, and $R_t$ is residual (irregular).

**Additive vs multiplicative**: Additive decomposition works when seasonal fluctuations are constant in magnitude. Multiplicative ($y_t = T_t \times S_t \times R_t$) works when seasonal fluctuations scale with the level.

**Making a series stationary**:
- Differencing: $\Delta y_t = y_t - y_{t-1}$ (removes trend)
- Seasonal differencing: $\Delta_s y_t = y_t - y_{t-s}$ (removes seasonality)
- Log transform: stabilizes variance (for multiplicative patterns)

```mermaid
graph TD
    A[Raw Time Series] --> B{Stationary?}
    B -->|No| C["Transform: differencing, log, etc."]
    C --> D[Apply Model]
    B -->|Yes| D
    D --> E[Forecast Transformed Series]
    E --> F[Inverse Transform]
    F --> G[Final Forecast]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Classical: ARIMA

**ARIMA(p, d, q)** combines three components:

$$\underbrace{\Phi(B)}_{\text{AR}(p)} (1-B)^d y_t = \underbrace{\Theta(B)}_{\text{MA}(q)} \epsilon_t$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    ARIMA is really three fixes bolted together. The **AR(p)** part says today's value **yₜ** is a weighted mix of the last **p** days. The **I(d)** part differences the series **d** times to strip away trend, leaving it flat enough to model. The **MA(q)** part says today's surprise **εₜ** is blended with the last **q** surprises. Packing all three into **Φ(B)(1−B)ᵈyₜ = Θ(B)εₜ** lets one compact line capture both yesterday's echo and today's shock.

- **AR(p)**: $y_t = c + \phi_1 y_{t-1} + \ldots + \phi_p y_{t-p} + \epsilon_t$ — regression on past values
- **I(d)**: Differencing $d$ times to achieve stationarity
- **MA(q)**: $y_t = c + \epsilon_t + \theta_1 \epsilon_{t-1} + \ldots + \theta_q \epsilon_{t-q}$ — regression on past errors

**SARIMA** adds seasonal terms: ARIMA$(p,d,q)(P,D,Q)_s$ where $s$ is the seasonal period.

**When to use**: Univariate series with clear autocorrelation structure, moderate length (100+ observations), when interpretability matters. ARIMA is surprisingly hard to beat on individual short series.

**Limitations**: Doesn't handle multiple related series, exogenous features, or complex nonlinear patterns well.

### Classical: ETS (Exponential Smoothing)

ETS models forecast as weighted averages of past observations, with exponentially decreasing weights:

- **Simple**: $\hat{y}_{t+1} = \alpha y_t + (1-\alpha)\hat{y}_t$
- **Holt's linear**: Adds trend component
- **Holt-Winters**: Adds seasonal component

ETS is a special case of a state-space model. It's fast, robust, and a strong baseline for short-to-medium range forecasts.

### ML Approach: Gradient Boosting with Features

The industry workhorse: convert time series forecasting into a supervised learning problem via feature engineering.

**Lag features**: $y_{t-1}, y_{t-2}, \ldots, y_{t-k}$ (most recent values)

**Rolling statistics**: Mean, std, min, max over sliding windows

**Calendar features**: Day of week, month, holiday indicator, quarter, weekend flag

**Exogenous features**: Weather, promotions, prices, economic indicators

```python
import pandas as pd
import numpy as np

def create_forecast_features(df, target_col, lags=[1, 7, 14, 28],
                              rolling_windows=[7, 14, 28]):
    """Create features for gradient boosting forecast."""
    df = df.copy()

    # Lag features
    for lag in lags:
        df[f"lag_{lag}"] = df[target_col].shift(lag)

    # Rolling statistics
    for window in rolling_windows:
        df[f"rolling_mean_{window}"] = df[target_col].shift(1).rolling(window).mean()
        df[f"rolling_std_{window}"] = df[target_col].shift(1).rolling(window).std()

    # Calendar features
    if isinstance(df.index, pd.DatetimeIndex):
        df["dayofweek"] = df.index.dayofweek
        df["month"] = df.index.month
        df["quarter"] = df.index.quarter
        df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    return df.dropna()
```

**Why this works so well**:
- Handles multiple related series (one model for all SKUs)
- Naturally incorporates exogenous features
- Robust to missing data and irregular series
- Fast training and inference
- Easy to debug and explain

### Deep Learning Models

**DeepAR** (Amazon, 2019): Autoregressive RNN that models the full predictive distribution. Trained on many related series simultaneously, learning cross-series patterns. Outputs parameters of a distribution (e.g., negative binomial for count data) rather than point forecasts.

**N-BEATS** (2020): Pure MLP architecture with residual connections. Interpretable by design — the "interpretable" version has separate stacks for trend and seasonality. No autoregressive processing; directly maps the lookback window to the forecast horizon.

**Temporal Fusion Transformer (TFT)** (2021): Attention-based architecture that handles multiple input types:
- Static covariates (store location, product category)
- Known future inputs (calendar, planned promotions)
- Past observed inputs (historical sales)

TFT uses variable selection networks to automatically identify important features and interpretable multi-head attention for temporal patterns.

### Foundation Models for Time Series

**TimesFM** (Google, 2024): Decoder-only transformer pretrained on large time series corpora. Zero-shot forecasting — no fine-tuning needed for new series. Competitive with supervised baselines on many benchmarks.

**Chronos** (Amazon, 2024): T5-based model that tokenizes time series values and predicts the next token. Pretrained on both real and synthetic data. Strong zero-shot performance, especially on short series where classical methods dominate.

**Lag-Llama** (2023): Llama architecture adapted for time series with distributional outputs. Uses lags as input features and outputs quantile forecasts.

**Status**: Foundation models are promising but not yet dominant. They excel at zero-shot forecasting on unseen series but may underperform tuned gradient boosting on well-structured problems with sufficient data.

### Backtesting Correctly

**Never use random cross-validation for time series.** It leaks future information into training, giving overly optimistic performance estimates.

```mermaid
graph LR
    subgraph "Wrong: Random CV"
        A1[Train] --> A2[Test] --> A3[Train] --> A4[Test]
    end
    subgraph "Right: Temporal Splits"
        B1[Train] --> B2[Val] --> B3["Train+Val"] --> B4[Test]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Expanding window**: Train on all data up to time $t$, test on $[t+1, t+h]$. Expand the training window forward.

**Sliding window**: Fixed-size training window slides forward. Better when recent data is more relevant than old data.

**TimeSeriesSplit** from scikit-learn implements expanding window CV:

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
for train_idx, val_idx in tscv.split(X):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    # Train and evaluate
```

### Metrics

| Metric | Formula | Use Case |
|--------|---------|----------|
| **MAE** | $\frac{1}{n}\sum\|y - \hat{y}\|$ | Robust to outliers, interpretable |
| **RMSE** | $\sqrt{\frac{1}{n}\sum(y - \hat{y})^2}$ | Penalizes large errors, same units as target |
| **MAPE** | $\frac{100}{n}\sum\left\|\frac{y - \hat{y}}{y}\right\|$ | Percentage error, undefined when $y=0$ |
| **sMAPE** | $\frac{100}{n}\sum\frac{\|y - \hat{y}\|}{(\|y\| + \|\hat{y}\|)/2}$ | Symmetric, bounded [0, 200] |
| **Pinball** | $\frac{1}{n}\sum \rho_\tau(y - \hat{y}_\tau)$ | Quantile forecasts, probabilistic |
| **MASE** | $\text{MAE} / \text{MAE}_{\text{naive}}$ | Scale-free, comparable across series |

MAPE is undefined when the actual is zero, penalizes under-forecasting more than over-forecasting, and is misleading for intermittent demand. Use MASE or weighted MAPE instead.

For quantile forecasts, pinball loss measures the cost of over- and under-prediction asymmetrically:

$$\rho_\tau(u) = \begin{cases} \tau \cdot u & \text{if } u \geq 0 \\ (\tau - 1) \cdot u & \text{if } u < 0 \end{cases}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The point is to punish under-forecasts harder than over-forecasts when overshooting is dangerous. If you forecast the 90th-percentile demand **τ=0.90**, an over-forecast **u ≥ 0** costs only **0.90 · u** — a small slap. An under-forecast **u < 0** costs **−0.10 · u**, ten times harsher, because missing peak demand is far costlier. This asymmetry in **ρτ(u)** lets you tune exactly how much the model should fear undershooting versus overshooting.

This loss function is used to train and evaluate models that output prediction intervals rather than single point forecasts.

## Key Equations

### ARIMA(p, d, q)

ARIMA combines autoregressive terms, differencing, and moving-average errors into a single expression:

$$(1 - \phi_1 B - \ldots - \phi_p B^p)(1 - B)^d y_t = (1 + \theta_1 B + \ldots + \theta_q B^q)\epsilon_t$$

<!-- eli5-skip: explained in prose above -->

This expresses how past values and past errors combine to produce the current value in a stationary series.

### MAPE

Mean Absolute Percentage Error measures forecast accuracy as a percentage:

$$\text{MAPE} = \frac{100}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    MAPE just averages how wrong you were, as a percentage of the true value. Predict 90 umbrellas, sell 100 — that's a 10 % miss, **|yᵢ−ŷᵢ|/yᵢ** — and MAPE averages those across all days, times 100. It feels natural, but if the actual count **yᵢ** is zero the formula blows up, and it unfairly punishes under-forecasts more than equal over-forecasts. That's why MASE is usually the safer choice.

MAPE is intuitive — percentage error — but fails when actual values are near zero.

### Pinball Loss

Pinball loss evaluates quantile forecasts asymmetrically — over- and under-prediction carry different costs depending on the quantile:

$$\rho_\tau(u) = u(\tau - \mathbb{1}_{u < 0})$$

<!-- eli5-skip: explained in prose above -->

The cost differs depending on whether the prediction over- or under-shoots the actual value.

### MASE

Mean Absolute Scaled Error compares your model's MAE against a naive forecast's MAE:

$$\text{MASE} = \frac{\frac{1}{n}\sum|y_i - \hat{y}_i|}{\frac{1}{n-1}\sum_{i=2}^{n}|y_i - y_{i-1}|}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    MASE answers the only fair question: how good am I versus doing nothing clever? A naive forecast that just repeats yesterday would average an error of 5 umbrellas; your model averages 3. MASE is simply **3/5 = 0.6** — you're 40 % better than the baseline. Because the denominator **Σ|yᵢ−yᵢ₋₁|/(n−1)** captures the series' natural scale, a MASE of 0.6 means the same thing whether you're selling umbrellas or aeroplanes.

A value below 1 means your model beats the naive forecast. This makes MASE comparable across series with different scales.

## Code Implementation

### Gradient Boosting Forecast with Proper Backtesting

```python
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

def mape(y_true, y_pred):
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def create_features(series, lags=[1, 7, 14, 28], windows=[7, 14, 28]):
    """Convert time series to supervised learning features."""
    df = pd.DataFrame({"y": series})
    for lag in lags:
        df[f"lag_{lag}"] = df["y"].shift(lag)
    for w in windows:
        df[f"rmean_{w}"] = df["y"].shift(1).rolling(w).mean()
        df[f"rstd_{w}"] = df["y"].shift(1).rolling(w).std()
    return df.dropna()

# Generate synthetic seasonal data
np.random.seed(42)
n = 365 * 3
t = np.arange(n)
y = 100 + 0.01 * t + 20 * np.sin(2 * np.pi * t / 365) + np.random.randn(n) * 5
dates = pd.date_range("2021-01-01", periods=n, freq="D")
series = pd.Series(y, index=dates)

# Feature engineering
df = create_features(series.values)
feature_cols = [c for c in df.columns if c != "y"]
X, y_target = df[feature_cols].values, df["y"].values

# Time series cross-validation
tscv = TimeSeriesSplit(n_splits=4, test_size=30)
results = []

for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
    model = GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42)
    model.fit(X[train_idx], y_target[train_idx])
    preds = model.predict(X[val_idx])

    mae = mean_absolute_error(y_target[val_idx], preds)
    rmse = np.sqrt(mean_squared_error(y_target[val_idx], preds))
    m = mape(y_target[val_idx], preds)

    results.append({"fold": fold, "MAE": mae, "RMSE": rmse, "MAPE": m})
    print(f"Fold {fold}: MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={m:.1f}%")

print(f"\nAverage: MAE={np.mean([r['MAE'] for r in results]):.2f}")
```

## Interview Angle

**What interviewers ask:**

- "How do you forecast demand?" — Start with a strong baseline (seasonal naive or ETS), then try gradient boosting with lag features, rolling statistics, and calendar/exogenous features. Use temporal cross-validation. Deep learning is only worth it if you have many related series and the simpler methods plateau. Always compare against a naive baseline to ensure the model adds value.
- "Why can't you use random CV for time series?" — Random cross-validation leaks future information into training. A model trained on December data and tested on January data has seen the future — the test set comes from a different time than the training data. This gives overly optimistic estimates. Temporal splits (expanding or sliding window) preserve the time ordering and give realistic estimates of future performance.
- "ARIMA vs gradient boosting — when to use which?" — ARIMA for individual univariate series with clear autocorrelation structure, when interpretability matters, or when data is limited. Gradient boosting for multiple related series, when exogenous features are available, or when you need to forecast many series with a single model. ARIMA is a strong baseline for individual series; gradient boosting scales better.
- "What is MAPE and when does it fail?" — MAPE measures percentage error but is undefined when actual values are zero, penalizes under-forecasting more than over-forecasting, and is misleading for intermittent demand (e.g., spare parts). Use MASE (scale-free, comparable across series) or weighted MAPE instead.
- "How do you handle multiple related time series?" — Global models (gradient boosting or deep learning) trained on all series simultaneously learn cross-series patterns. This is especially powerful when individual series are short but the collection is large. Features like series ID, category, and price help the model distinguish series.
- "What are foundation models for time series?" — Models like TimesFM and Chronos pretrained on large time series corpora that can forecast unseen series without fine-tuning. They're promising for zero-shot forecasting on short series but not yet dominant — tuned gradient boosting often wins on well-structured problems with sufficient data.
- "How do you handle intermittent demand (many zeros)?" — Standard methods fail because MAPE is undefined at zero and Gaussian assumptions don't hold. Use Croston's method (separate model for demand size and inter-demand interval), or gradient boosting with appropriate loss functions (Poisson, negative binomial). For deep learning, use distributional outputs (DeepAR with negative binomial).

**What they look for:**

- Knowledge of proper temporal cross-validation (not random CV)
- Understanding of when classical methods suffice vs when ML is needed
- Awareness of MAPE pitfalls and alternative metrics
- Practical experience with feature engineering for time series

## Common Mistakes & Misconceptions

- **Using random cross-validation**: The single most common mistake. It leaks future information and gives unrealistically good performance estimates. Always use temporal splits.
- **Over-differencing**: Differencing too many times makes the series stationary but also removes useful signal. Check ACF/PACF plots and unit root tests (ADF) to determine the right number of differences.
- **Ignoring exogenous features**: Price, promotions, weather, and holidays often explain more variance than the time series' own history. Feature engineering with exogenous variables is usually more impactful than choosing a fancier model.
- **Using MAPE as the sole metric**: MAPE is undefined at zero, asymmetric, and misleading for intermittent demand. Always complement it with MASE or RMSE.
- **Jumping to deep learning**: For most business forecasting problems, gradient boosting with good features is the best approach. Deep learning requires many related series, sufficient data, and careful tuning. Start simple.

## Connections

- **[RNNs/LSTMs/GRUs](../deep-learning/architectures/rnns-lstms-grus.md)**: DeepAR and early deep forecasting models use RNN architectures. LSTMs capture long-range temporal dependencies.
- **[Transformers](../deep-learning/architectures/transformers.md)**: TFT uses attention for temporal patterns. Foundation models (TimesFM, Chronos) are transformer-based.
- **[Feature Engineering](feature-engineering/feature-selection.md)**: Lag features, rolling statistics, and calendar features are the backbone of ML-based forecasting.
- **[Cross-Validation](cross-validation.md)**: Temporal cross-validation is covered in depth. Never use random CV for time series.
- **[Regularization](regularization.md)**: Regularization is important for gradient boosting on time series to prevent overfitting to recent patterns.
- **[Causal Inference](causal-inference/causal-inference-fundamentals.md)**: When forecasting the effect of interventions (price changes, promotions), causal inference methods are needed to distinguish correlation from causation.

## Knowledge Check

??? question "Why can't you use random cross-validation for time series data?"
    Random CV splits data without respecting temporal ordering, which means the model may be trained on future data and tested on past data. This leaks information and gives overly optimistic performance estimates. For time series, you must use temporal splits (expanding or sliding window) that ensure training data always precedes test data.

??? question "What is the difference between MAPE and MASE, and when would you prefer MASE?"
    MAPE measures percentage error but is undefined when actual values are zero, penalizes under-forecasting more than over-forecasting, and can be misleading for intermittent demand. MASE divides MAE by the MAE of a naive (seasonal) forecast, making it scale-free and comparable across series. Prefer MASE when comparing forecasts across series with different scales or when zero values are present.

??? question "When would you choose gradient boosting over ARIMA for forecasting?"
    When you have multiple related series (global model), exogenous features (price, weather, promotions), or the series have complex nonlinear patterns. ARIMA is better for individual univariate series with clear autocorrelation structure, limited data, or when interpretability is paramount. Gradient boosting scales better and handles mixed feature types naturally.

??? question "How do you properly backtest a forecasting model?"
    Use temporal splits: train on data up to time $t$, test on $[t+1, t+h]$. Either expanding window (grow training set) or sliding window (fixed training set). Evaluate with appropriate metrics (MASE, RMSE) and compare against naive baselines (seasonal naive, ETS). Never use random cross-validation — it leaks future information.

??? question "What are foundation models for time series and when would you use them?"
    Foundation models (TimesFM, Chronos) are pretrained on large time series corpora and can forecast unseen series without fine-tuning (zero-shot). Use them when you have many short series where individual model training is impractical, or as a strong baseline before investing in custom models. They're not yet dominant — tuned gradient boosting often wins on well-structured problems with sufficient data.

## Where to go next

- Continue your journey with [Sequence Models (RNNs, LSTMs)](../deep-learning/architectures/rnns-lstms-grus.md)
- Explore [Feature Engineering for Time Series](feature-engineering/feature-transformation.md)
- See [Demand Forecasting at Scale](../ml-system-design/forecasting-and-planning/demand-forecasting.md)
- For a complete glossary of terms, see the [Glossary](../resources/glossary.md)

<div class="flashcard-deck" data-deck-id="time-series-forecasting" data-cards='[{"front": "Why can you not use random cross-validation for time series?", "back": "Random cross-validation leaks future information into training because the model may be trained on future data and tested on past data. Temporal splits ensure training data always precedes test data."}, {"front": "What is the difference between MAPE and MASE, and when would you prefer MASE?", "back": "MAPE measures percentage error but is undefined for zero values. MASE divides by the naive forecast error, making it scale-free and comparable across series. Prefer MASE when zero values are present."}, {"front": "When would you choose gradient boosting over ARIMA for forecasting?", "back": "When you have multiple related series, exogenous features like price or weather, or complex nonlinear patterns. ARIMA is better for individual univariate series with limited data."}, {"front": "How do you properly backtest a forecasting model?", "back": "Use temporal splits with either expanding window or sliding window approaches. Train on data up to time t, test on the horizon, and always compare against naive baselines."}, {"front": "What are foundation models for time series and when would you use them?", "back": "Models like TimesFM and Chronos are pretrained on large time series corpora for zero-shot forecasting. Use them for many short series where individual model training is impractical."}, {"front": "How do you handle intermittent demand with many zero values?", "back": "Standard methods fail because MAPE is undefined at zero. Use Croston method with separate models for demand size and interval, or gradient boosting with Poisson or negative binomial loss."}]'></div>

