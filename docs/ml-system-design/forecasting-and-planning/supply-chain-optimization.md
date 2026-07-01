# Supply Chain Optimization with ML

## Problem Statement

Design an ML-powered supply chain system that optimizes inventory levels, warehouse allocation, routing, and lead time prediction to minimize costs while maintaining service levels.

---

## Why It Matters

| Metric | Without ML | With ML |
|--------|-----------|---------|
| Stockout rate | 8-12% | 2-4% |
| Inventory carrying cost | Baseline | 15-25% reduction |
| Delivery cost (last-mile) | Baseline | 10-20% reduction |
| Forecast accuracy (MAPE) | 40-60% | 15-30% |

---

## System Architecture

```mermaid
flowchart TD
    subgraph Demand Intelligence
        A[Demand Forecasting] --> B[Demand Sensing]
        B --> C[Short-term Signals]
        A --> D[Long-term Trends]
    end

    subgraph Inventory Optimization
        C --> E[Safety Stock Calculator]
        D --> E
        E --> F[Reorder Point Engine]
        F --> G[Order Quantity Optimizer]
        G --> H[Purchase / Transfer Orders]
    end

    subgraph Logistics
        H --> I[Warehouse Allocation]
        I --> J[Route Optimization]
        J --> K[Last-Mile Delivery]
    end

    subgraph Monitoring
        L[Lead Time Prediction] --> E
        M[Supplier Risk Scoring] --> F
        N[Service Level Tracking] --> O[Alerts & Overrides]
    end

    style E fill:#f9f,stroke:#333
    style J fill:#bbf,stroke:#333
```

---

## Inventory Optimization

### Core Concepts

| Concept | Definition | ML Enhancement |
|---------|-----------|----------------|
| Safety Stock | Buffer inventory to prevent stockouts | ML-predicted demand variance and lead time variance |
| Reorder Point | Inventory level triggering a new order | Dynamic ROP based on predicted demand + lead time |
| Economic Order Quantity (EOQ) | Optimal order size minimizing holding + ordering cost | ML-adjusted for demand seasonality and volume discounts |
| Service Level | Probability of not stocking out | Target (e.g., 95%) drives safety stock calculation |

### Safety Stock Formula (ML-Enhanced)

```
Safety Stock = Z_α * √(LT * σ²_d + d̄² * σ²_LT)

Where:
  Z_α    = service level z-score (1.65 for 95%)
  LT     = mean lead time (ML-predicted)
  σ²_d   = demand variance (ML-predicted)
  d̄      = mean demand (ML-predicted)
  σ²_LT  = lead time variance (ML-predicted)
```

Traditional approach uses historical averages. ML approach predicts each component forward-looking.

### Multi-Echelon Inventory

```
Supplier → Regional DC → Local DC → Store → Customer

Each stage holds inventory. Optimize globally, not locally.
```

| Approach | Description | Complexity |
|----------|-------------|------------|
| Single-Echelon | Optimize each location independently | Simple, suboptimal |
| Serial System | Stagger stock across pipeline stages | Medium |
| Distribution | Centralized vs decentralized tradeoffs | High |
| Full Network | Joint optimization across all echelons | Very High |

---

## Warehouse Allocation

### Problem: Where to Stock What

Given N products and M warehouse locations, assign products to minimize fulfillment cost and delivery time.

**ML Components:**
- **Demand geography prediction**: Where will orders come from?
- **Product affinity**: Items frequently ordered together → co-locate
- **Size/weight prediction**: For capacity planning
- **Seasonal relocation**: Shift inventory seasonally

### Approach

```mermaid
flowchart LR
    A[Order History] --> B[Demand Heatmap]
    C[Product Attributes] --> D[Affinity Clustering]
    B --> E[Allocation Optimizer]
    D --> E
    E --> F[Warehouse Assignment]
    F --> G[Rebalancing Triggers]
```

---

## Routing Optimization

### Vehicle Routing Problem (VRP)

Classic operations research problem: find optimal routes for a fleet of vehicles to deliver to a set of customers.

| Variant | Description | Real World |
|---------|-------------|-----------|
| CVRP | Capacitated VRP (vehicle limits) | Delivery trucks with weight/volume limits |
| VRPTW | VRP with Time Windows | Deliver within customer-requested windows |
| DVRP | Dynamic VRP (real-time updates) | New orders arrive mid-route |
| PDVRP | Pickup and Delivery VRP | Both pickups and deliveries |

### ML + OR Hybrid Approach

```
┌─────────────────────────────────────────┐
│           ML Layer                       │
│  • Predict delivery times per segment    │
│  • Predict demand / order volume         │
│  • Learn traffic patterns                │
│  • Predict service time at each stop     │
└─────────────┬───────────────────────────┘
              │ (feeds parameters into)
              ▼
┌─────────────────────────────────────────┐
│           OR Layer                       │
│  • Solve VRP with ML-predicted params    │
│  • Column generation / branch-and-bound  │
│  • Local search (2-opt, 3-opt)           │
│  • Real-time re-optimization             │
└─────────────────────────────────────────┘
```

**Interview tip**: Always present ML + OR as complementary. ML predicts parameters; OR optimizes given those parameters.

---

## Lead Time Prediction

Lead time = time from placing an order to receiving goods. Variability is the real problem.

### Features for Lead Time Prediction

| Category | Features |
|----------|---------|
| Supplier | Historical lead times, reliability score, location, capacity utilization |
| Product | Category, complexity, custom vs standard |
| Order | Quantity, urgency level, time of year |
| External | Port congestion, weather, geopolitical risk |

### Model Approach

```
Predict: P(lead_time_days | features)

Output: Point estimate + distribution (for safety stock)

Model: Gradient boosted trees (tabular) or
       LSTM if sequential lead time history matters
```

---

## Demand Sensing

Short-term demand signal detection using real-time data:

| Signal | Latency | Use |
|--------|---------|-----|
| POS transactions | Real-time | Detect sudden shifts |
| Web traffic / search trends | Hours | Early signal of demand |
| Social media mentions | Hours | Viral products |
| Weather forecasts | Days | Weather-sensitive products |
| Competitor stockouts | Hours | Capture spillover demand |

**Demand Sensing vs Demand Planning:**
- Planning: Weeks to months, aggregated, uses historical patterns
- Sensing: Hours to days, granular, uses real-time signals
- Best systems combine both: planning sets the baseline, sensing adjusts

---

## Supplier Risk Scoring

ML model to predict supplier reliability:

```
Risk Score = f(
    delivery_delay_history,
    quality_rejection_rate,
    financial_health_indicators,
    geopolitical_risk,
    capacity_utilization,
    single_source_dependency
)
```

High-risk suppliers → increase safety stock, diversify sourcing.

---

## Evaluation Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| Fill Rate | % of demand fulfilled from stock | > 95% |
| Inventory Turnover | COGS / Average Inventory | Higher is better (domain-dependent) |
| Days of Supply | Inventory / Average Daily Demand | 14-30 days typical |
| Perfect Order Rate | % orders on-time, complete, undamaged | > 95% |
| Forecast Bias | Mean(ŷ - y) | Close to 0 |
| Bullwhip Ratio | Demand variance amplification up the chain | Close to 1 |

---

## Real-World Systems

### Amazon

- Predictive inventory positioning: moves items to warehouses near predicted demand
- Anticipatory shipping: ships before order is placed (patent)
- Robotics + ML for warehouse picking optimization

### Walmart

- Cross-docking: minimize warehouse inventory, rapid transfer
- ML-driven replenishment across 10,000+ stores
- Weather-aware inventory adjustments

### Zara (Inditex)

- Fast fashion requires rapid demand sensing
- Short design-to-shelf cycle reduces forecasting horizon
- ML for fabric allocation and production planning

---

## Interview Tips

1. **Separate planning from execution** — demand forecasting is planning; routing/allocation is execution
2. **Always mention OR alongside ML** — supply chain is where ML and optimization meet
3. **Discuss multi-echelon early** — shows you understand real complexity
4. **Know the inventory formulas** — safety stock, reorder point, EOQ
5. **Mention bullwhip effect** — small demand changes amplify upstream
6. **Don't forget lead time** — it's as important as demand for inventory decisions
7. **Have a real example** — Amazon anticipatory shipping, Zara fast fashion, Walmart cross-docking

---

## Common Pitfalls

- Optimizing each location independently (ignoring network effects)
- Ignoring lead time variability (not just mean)
- Using point forecasts without uncertainty for inventory decisions
- Not accounting for supplier reliability in safety stock
- Over-optimizing for cost at the expense of service level
- Ignoring the bullwhip effect in multi-tier supply chains

---

## Key References

- **Inventory Theory**: Silver, Pyke & Peterson, "Inventory and Production Management in Supply Chains"
- **VRP**: Toth & Vigo, "The Vehicle Routing Problem"
- **ML for Supply Chain**: Carbonneau et al., "Application of Machine Learning to Supply Chain Forecasting" (2008)
- **Amazon Supply Chain**: "Anticipatory Package Shipping" (US Patent 8,615,473)
