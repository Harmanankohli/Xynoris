---
title: Forecasting and Planning Systems
tags:
  - ml-system-design
  - forecasting
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Forecasting and Planning Systems

## Overview

Forecasting and planning systems predict future states and optimize resource allocation accordingly. These systems power demand prediction, supply chain management, pricing, and capacity planning across virtually every industry. They are among the most common ML system design interview topics because they combine time-series modeling, real-time serving, and business impact.

---

## Common Patterns

### 1. Time-Series Prediction at Scale

All forecasting systems share core challenges:
- **Granularity**: National → regional → store → SKU → minute-level
- **Horizon**: Minutes (ETA) to months (capacity planning)
- **Uncertainty**: Point forecasts are insufficient; need prediction intervals
- **Non-stationarity**: Patterns shift (COVID, new products, competitor entry)
- **Cold-start**: New products, new locations, new users have no history

### 2. ML + Operations Research Hybrid

Planning systems almost always combine two disciplines:
- **ML** for prediction (demand, lead time, ETA, price elasticity)
- **OR/Optimization** for decision-making (inventory levels, routes, schedules, prices)

Neither alone is sufficient. ML without optimization gives predictions without actions. OR without ML gives optimal decisions for wrong inputs.

### 3. Hierarchical Reconciliation

Forecasts at multiple granularities must be coherent (they must add up):
```text
National = Region A + Region B + Region C
Region A = Store 1 + Store 2 + ...
Store 1 = SKU A + SKU B + ...
```
This requires reconciliation techniques (bottom-up, top-down, middle-out, MinT).

### 4. Real-Time Signal Integration

Modern systems combine multiple time horizons:
- Long-term historical patterns (seasonality, trends, year-over-year)
- Short-term real-time signals (weather, events, traffic, social media)
- Business context (promotions, pricing changes, competitor actions)

### 5. Probabilistic Thinking

Every planning system needs uncertainty estimates:
- Inventory optimization needs demand distributions, not point forecasts
- Pricing needs demand elasticity ranges
- Capacity planning needs scenario analysis (best case, worst case, base case)

---

## Which Case Study to Start With

| Your Background | Start Here | Why |
|----------------|-----------|-----|
| New to forecasting | [Demand Forecasting](demand-forecasting.md) | Foundation for all other topics |
| Operations research background | [Supply Chain Optimization](supply-chain-optimization.md) | Familiar OR concepts, ML enhancement |
| Geospatial / routing experience | [ETA Prediction](eta-prediction.md) | Real-time, concrete, measurable |
| Pricing / revenue background | [Dynamic Pricing](dynamic-pricing.md) | Economics + ML intersection |
| Infrastructure / DevOps | [Capacity Planning](capacity-planning.md) | Cloud scaling, simulation |

**Recommended order for comprehensive study:**

1. **[Demand Forecasting](demand-forecasting.md)** — Foundation for all other topics. Covers model types, hierarchical forecasting, feature engineering, probabilistic forecasting. Every other page builds on these concepts.

2. **[ETA Prediction](eta-prediction.md)** — Real-time, user-facing, concrete metrics. Good second topic because it's specific and measurable. Covers decomposition, graph neural networks, calibration.

3. **[Supply Chain Optimization](supply-chain-optimization.md)** — ML + OR hybrid, significant business impact. Covers inventory optimization, routing, lead time prediction. Shows how forecasting feeds into decisions.

4. **[Dynamic Pricing](dynamic-pricing.md)** — Economics + ML, strategic thinking. Covers surge pricing, elasticity estimation, A/B testing challenges, ethics. Different from pure prediction systems.

5. **[Capacity Planning](capacity-planning.md)** — Simulation, uncertainty, operational decisions. Covers workforce scheduling, infrastructure scaling, fleet management. Good capstone that ties everything together.

---

## Cross-Cutting Themes

### Evaluation Philosophy

| Metric Type | When to Use | Examples |
|------------|------------|---------|
| Point accuracy | Model development | MAE, RMSE, MAPE, SMAPE |
| Business metrics | Stakeholder communication | Revenue, cost, service level |
| Distributional | Probabilistic forecasts | Quantile loss, CRPS |
| Asymmetric loss | When over/under-prediction costs differ | Custom loss functions |

### Feature Engineering Patterns

Most forecasting systems share common feature categories:

| Category | Examples | Notes |
|----------|---------|-------|
| Calendar | Day of week, holidays, month, season | Always include |
| External | Weather, events, economic indicators | High-value, hard to get |
| Historical | Lags, rolling statistics, trends | Baseline features |
| Business | Promotions, pricing, product attributes | Domain-specific |
| Real-time | Current traffic, live demand, inventory | For short-horizon |

### Model Selection Framework

```text
Data Size + Complexity → Model Choice:

Small data, simple patterns → Statistical (ETS, ARIMA, Prophet)
Medium data, complex features → ML (LightGBM, XGBoost)
Large data, many related series → Deep Learning (DeepAR, TFT)
Very large, real-time → Hybrid (ML features + DL architecture)
```

### Serving Architecture Patterns

All forecasting systems need:
- **Batch layer**: Daily/hourly forecasts for planning
- **Near-real-time layer**: Hourly/minute updates for operations
- **Online layer**: Real-time predictions for user-facing features
- **Forecast store**: Centralized storage for downstream consumers

---

## Interview Strategy

### For Any Forecasting Question:

1. **Clarify the business context** — What decision does the forecast drive? What horizon? What granularity?
2. **Discuss data and features** — What data exists? What's the signal-to-noise ratio?
3. **Start simple** — Statistical baseline (ETS/Prophet) → gradient boosted trees → deep learning
4. **Address uncertainty** — Point forecast is not enough for decisions
5. **Mention real-time updates** — Forecasts should improve with new data
6. **Connect to downstream** — How does the forecast feed into inventory, pricing, staffing?
7. **Discuss evaluation** — Which metric matters for the business?

### Common Follow-Up Questions:

- "How do you handle cold-start / new products with no history?"
- "What happens during anomalies (COVID, Black Friday, natural disasters)?"
- "How do you evaluate forecast quality and detect model degradation?"
- "How do you handle hierarchical consistency across granularities?"
- "What's the latency requirement and how do you meet it?"
- "How often do you retrain the model?"

### Red Flags to Avoid:

- Jumping to deep learning without considering simpler approaches
- Ignoring uncertainty and only discussing point forecasts
- Not connecting the forecast to business decisions
- Forgetting about data quality and feature engineering
- Not discussing model monitoring and retraining

---

## Links to Case Studies

| System | Key Challenge | Real-World Example | Difficulty |
|--------|--------------|-------------------|------------|
| [Demand Forecasting](demand-forecasting.md) | Multi-granularity, hierarchical | Amazon, Walmart, Uber | Medium |
| [ETA Prediction](eta-prediction.md) | Real-time, decomposition, calibration | Uber, DoorDash | Medium |
| [Supply Chain Optimization](supply-chain-optimization.md) | ML + OR hybrid, multi-echelon | Amazon, Zara | Hard |
| [Dynamic Pricing](dynamic-pricing.md) | Elasticity, ethics, A/B testing | Uber, airlines, hotels | Hard |
| [Capacity Planning](capacity-planning.md) | Uncertainty, simulation, scheduling | Call centers, cloud | Medium |

---

## Quick Reference: Key Formulas

| Formula | Use Case |
|---------|----------|
| Safety Stock = Z_α × √(LT × σ²_d + d̄² × σ²_LT) | Inventory buffer calculation |
| Reorder Point = d̄ × LT + Safety Stock | When to place an order |
| EOQ = √(2DS/H) | Economic order quantity |
| Quantile Loss = τ × max(y-ŷ,0) + (1-τ) × max(ŷ-y,0) | Probabilistic forecast training |
| Surge Multiplier = f(demand/supply ratio) | Dynamic pricing |
| EMSR = p_j × P(demand_j > seats_remaining) | Revenue management |

---

## Key References

- **Forecasting Principles**: Hyndman & Athanasopoulos, "Forecasting: Principles and Practice" (free online)
- **Deep Learning for Time Series**: Benidis et al., "Deep Learning for Time Series Forecasting" (2022)
- **Operations Research**: Hillier & Lieberman, "Introduction to Operations Research"
- **Revenue Management**: Talluri & van Ryzin, "The Theory and Practice of Revenue Management"
- **Supply Chain**: Simchi-Levi et al., "Designing and Managing the Supply Chain"

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What makes forecasting system design different from standard ML problems?", "options": ["Forecasting uses simpler models", "Forecasting must handle temporal dependencies, future uncertainty quantification, concept drift over time, and often requires hierarchical predictions with reconciliation", "Forecasting does not need training data", "Forecasting systems do not need monitoring"], "correct": 1, "explanation": "Forecasting system design is unique because: (1) temporal dependencies - past values influence future values, requiring models that capture seasonality, trends, and autocorrelation, (2) uncertainty quantification - providing prediction intervals is as important as point forecasts for decision-making, (3) concept drift - the data distribution changes over time as market conditions evolve, requiring adaptive models, and (4) hierarchical forecasting - predictions at different granularities (SKU-level, category-level, total) must be coherent and often require reconciliation algorithms."}]'></div>

<div class="flashcard-deck" data-deck-id="index" data-cards='[{"front": "What forecasting problems are covered in ML system design?", "back": "Demand forecasting, capacity planning, dynamic pricing, ETA prediction, and supply chain optimization. These share common patterns around time series, uncertainty quantification, and hierarchical reconciliation."}, {"front": "What is the common pipeline for forecasting systems?", "back": "Historical data ingestion -> Feature engineering (seasonality, trends, external factors) -> Model training (time series, GBDT, deep learning) -> Forecast generation -> Reconciliation (hierarchical adjustments) -> Serving with monitoring."}, {"front": "How is uncertainty handled in forecasting?", "back": "Prediction intervals via quantile regression, ensemble variance, or Bayesian methods. Uncertainty increases with forecast horizon and is communicated as ranges rather than point estimates."}, {"front": "What is hierarchical forecasting reconciliation?", "back": "Forecasts must be consistent across levels (e.g., national forecast = sum of regional forecasts). Reconciliation methods (bottom-up, top-down, optimal combination) adjust forecasts for consistency."}, {"front": "What external factors commonly impact forecasting models?", "back": "Weather, holidays, economic indicators, competitor actions, and promotional calendars. These are modeled as exogenous features to capture non-recurring impacts on the target variable."}, {"front": "How are forecasting systems monitored in production?", "back": "Forecast accuracy (MAPE, bias) tracked over time, drift detection on input distributions, model retraining triggers on accuracy degradation, and business impact metrics (inventory turns, stockout rate)."}, {"front": "What is the difference between short-term and long-term forecasting?", "back": "Short-term (hours to days) relies more on recent patterns and real-time signals. Long-term (weeks to months) relies more on trends, seasonality, and business assumptions. Different models and features suit each horizon."}]'></div>
