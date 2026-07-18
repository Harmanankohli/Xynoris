---
title: Capacity Planning with ML
tags:
  - ml-system-design
  - forecasting
  - capacity-planning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Capacity Planning with ML

## Problem Statement

Capacity planning is the art of deciding how much to provision when you cannot predict demand exactly. Too much and you waste money; too little and you lose customers. ML helps you find the right balance — predicting demand distributions, simulating scenarios, and optimizing resource allocation under uncertainty.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine running a restaurant: order too much food and it spoils; order too little and you turn customers away. Capacity planning does this math for data centers, warehouses, or call centers. ML helps by predicting not just a single demand number but a range — "we'll probably need 100 servers, but could need 150 on a bad day" — so you can decide how much safety cushion to keep without wasting money.

---

## Why It Matters

| Domain | Over-Provisioning Cost | Under-Provisioning Cost |
|--------|----------------------|------------------------|
| Call center | Idle agents, wasted wages | Long wait times, churn |
| Cloud infrastructure | Wasted compute spend | Latency, outages |
| Ride-sharing fleet | Idle drivers, incentives wasted | Surge, long wait times |
| Warehouse | Empty space, idle workers | Delayed fulfillment |

---

## System Architecture

```mermaid
flowchart TD
    subgraph Demand Intelligence
        A[Historical Demand] --> B[ML Forecast]
        C[External Signals] --> B
        B --> D[Demand Distribution]
    end

    subgraph Capacity Planning
        D --> E[Workforce Model]
        D --> F[Infrastructure Model]
        D --> G[Fleet Model]
        E --> H[Staffing Optimizer]
        F --> I[Resource Provisioner]
        G --> J[Fleet Allocator]
    end

    subgraph Simulation
        H --> K[Monte Carlo Simulation]
        I --> K
        J --> K
        K --> L[Scenario Analysis]
        L --> M[Recommended Capacity]
    end

    subgraph Execution
        M --> N[Auto-Scaling Rules]
        M --> O[Shift Schedules]
        M --> P[Driver Incentives]
    end

    style D fill:#f9f,stroke:#333
    style K fill:#bbf,stroke:#333

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Workforce Scheduling

### Call Center Staffing

**Erlang C Model (classic OR approach):**
```text
Given:
  λ = arrival rate (calls/hour)
  μ = service rate (calls/hour/agent)
  P_wait = target probability of waiting

Agents needed = smallest N such that ErlangC(N, λ/μ) ≤ P_wait
```

**ML Enhancement:**
- Predict arrival rate λ per interval (15-min windows)
- Predict handle time distribution (not just mean)
- Predict agent absenteeism
- Optimize schedules considering agent preferences

### Scheduling Optimization

```mermaid
flowchart LR
    A[Demand Forecast] --> B[Required Staff per Interval]
    C[Agent Availability] --> D[Shift Templates]
    B --> E[Staffing Optimizer]
    D --> E
    E --> F[Schedule Assignment]
    F --> G[Preference Adjustment]
    G --> H[Final Schedule]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Constraint | Description |
|-----------|-------------|
| Minimum coverage | At least N agents per interval |
| Max consecutive hours | Labor law compliance |
| Skill routing | Agents with specific skills for specific queues |
| Preference satisfaction | Agent shift preferences |
| Break scheduling | Mandatory breaks |

### Warehouse Staffing

| Role | Scheduling Driver |
|------|------------------|
| Pickers | Order volume forecast |
| Packers | Throughput rate × volume |
| Receiving | Inbound shipment schedule |
| Managers | Fixed + peak adjustment |

---

## Infrastructure Capacity Planning

### Cloud Auto-Scaling

```mermaid
flowchart TD
    A[Request Volume Forecast] --> B[Resource Model]
    C[Latency SLO] --> B
    D[Cost Budget] --> B
    B --> E{Scaling Decision}
    E -->|Scale Up| F[Add Instances]
    E -->|Scale Down| G[Remove Instances]
    E -->|No Change| H[Maintain]
    F --> I[Cooldown Period]
    G --> I
    I --> J[Re-evaluate]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Predictive Scaling vs Reactive Scaling

| Approach | Latency to Scale | Cost Efficiency | Complexity |
|----------|-----------------|-----------------|------------|
| Reactive (CPU threshold) | Minutes | Medium | Low |
| Predictive (ML forecast) | Pre-provisioned | High | Medium |
| Hybrid | Fast + proactive | Highest | High |

### ML for Infrastructure

```text
Predict:
  - Request rate per service (time series)
  - CPU/memory per request type
  - Latency as function of load
  - Cost per resource unit

Optimize:
  - Provision to meet SLO at minimum cost
  - Account for startup time (cold starts)
  - Consider reserved vs on-demand pricing
```

### Key Metrics

| Metric | Description |
|--------|------------|
| P99 latency | Must stay below SLO |
| CPU utilization | Target 60-80% (headroom for spikes) |
| Cost per request | Efficiency metric |
| Scaling lag | Time from decision to effect |

---

## Fleet Management

### Vehicle Positioning

Where to position idle vehicles to minimize expected pickup time:

```python
# Simplified optimization
for zone in all_zones:
    expected_demand = demand_forecast[zone]
    current_supply = idle_vehicles[zone]
    deficit = expected_demand - current_supply
    
    if deficit > 0:
        # Reposition vehicles from surplus zones
        source = find_nearest_surplus_zone(zone)
        reposition_vehicles(source, zone, count=deficit)
```

### Fleet Rebalancing

| Strategy | Description | When to Use |
|----------|------------|-------------|
| Reactive | Move vehicles when imbalance detected | Simple, baseline |
| Predictive | Use demand forecast to pre-position | Better, needs good forecast |
| Incentive-based | Pay drivers to move to high-demand areas | Cost-effective, less control |
| Autonomous | Self-driving fleet, centrally controlled | Future state |

### Maintenance Scheduling

```text
Predict:
  - Vehicle breakdown probability (features: mileage, age, last service)
  - Maintenance cost (preventive vs corrective)
  - Downtime duration

Optimize:
  - Schedule maintenance to minimize fleet downtime
  - Avoid scheduling during peak demand
  - Balance across fleet for even wear
```

---

## Simulation-Based Planning

### Monte Carlo Simulation

When demand is uncertain, simulate many scenarios:

```python
def simulate_capacity(demand_forecast, capacity, n_simulations=10000):
    results = []
    for _ in range(n_simulations):
        # Sample from demand distribution
        demand = sample_demand(demand_forecast.mean, demand_forecast.std)
        
        # Simulate operations
        served = min(demand, capacity)
        lost = max(0, demand - capacity)
        idle = max(0, capacity - demand)
        
        results.append({
            'served': served,
            'lost': lost,
            'idle': idle,
            'cost': idle * COST_PER_UNIT + lost * LOST_SALE_COST
        })
    
    return analyze_results(results)
```

### Scenario Analysis

| Scenario | Demand | Supply | Action |
|----------|--------|--------|--------|
| Base case | Forecast | Current capacity | Monitor |
| Peak demand | P90 forecast | Current capacity | Need +30% capacity |
| Supply disruption | Forecast | -20% capacity | Activate contingency |
| Economic downturn | P10 forecast | Current capacity | Reduce capacity |

### Output

```text
For each capacity level:
  - Expected service level: P(demand ≤ capacity)
  - Expected cost: holding + shortage + operational
  - Risk metrics: VaR, CVaR of cost

Recommended capacity: minimize expected cost subject to service level constraint
```

---

## Optimization Under Uncertainty

### Stochastic Optimization

```text
min  E[cost(x, ξ)]     # Expected cost over demand scenarios ξ
s.t. P(service_level ≥ target) ≥ 1 - α   # Chance constraint
     x ∈ feasible set
```

### Robust Optimization

```text
min  max_{ξ ∈ uncertainty_set} cost(x, ξ)   # Worst-case cost
s.t. constraints hold for all ξ in uncertainty set
```

### When to Use Which

| Approach | Pros | Cons |
|----------|------|------|
| Stochastic | Optimizes expected outcome | Needs distribution assumption |
| Robust | Protects against worst case | Can be overly conservative |
| Sample Average | No distribution assumption | Needs many scenarios |

---

## Evaluation Metrics

| Metric | Description | Target |
|--------|------------|--------|
| Service level | % demand met without delay | > 95% |
| Utilization | Busy time / available time | 70-85% |
| Cost efficiency | Cost per unit of demand served | Minimize |
| Forecast accuracy | MAPE of demand forecast | < 20% |
| Capacity slack | (Capacity - Peak Demand) / Capacity | 10-20% |
| Response time | Time to scale when demand changes | < 5 min |

---

## Real-World Systems

### Amazon (Warehouse)

- Predictive staffing based on order forecasts
- Dynamic task assignment (pick, pack, stow)
- Robot fleet coordination with ML

### Google Cloud (Auto-Scaling)

- Predictive autoscaling using demand forecasts
- Multi-level scaling (VM, container, function)
- Cost optimization with committed use discounts

### Uber (Driver Supply)

- Predict ride demand by location and time
- Optimize driver incentive placement
- Dynamic repositioning suggestions
- Balance supply across neighborhoods

---

## Interview Tips

1. **Start with the business tradeoff** — cost of over-provisioning vs under-provisioning
2. **Use demand forecast as input** — capacity planning is downstream of forecasting
3. **Discuss uncertainty** — don't just plan for the point forecast
4. **Mention simulation** — Monte Carlo is the practical approach for complex systems
5. **Know OR basics** — Erlang C, linear programming, stochastic optimization
6. **Have a real example** — call center staffing, cloud auto-scaling, fleet management
7. **Don't forget human factors** — agent preferences, labor laws, break scheduling

---

## Common Pitfalls

- Planning for average demand (need to plan for peak + uncertainty)
- Ignoring startup/scaling lag (capacity takes time to provision)
- Not accounting for demand correlation across time and locations
- Over-optimizing cost at expense of service level
- Ignoring human factors in workforce scheduling
- Not simulating extreme scenarios (tail risk)

---

## Key References

- **Workforce Planning**: Green et al., "Managing the Employment Planning" (2007)
- **Queueing Theory**: Gross et al., "Fundamentals of Queueing Theory"
- **Stochastic Optimization**: Birge & Louveaux, "Introduction to Stochastic Programming"
- **Auto-Scaling**: "Google Cloud Autoscaling" documentation
- **Fleet Management**: Berbeglia et al., "Static Pickup and Delivery Problems" (2010)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In capacity planning, why is Monte Carlo simulation preferred over a single point forecast when determining capacity levels?", "options": ["It is computationally cheaper than solving an optimization problem", "It captures the full distribution of outcomes under demand uncertainty, enabling risk-aware decisions", "It eliminates the need for a demand forecast model entirely", "It always produces the globally optimal capacity level"], "correct": 1, "explanation": "Monte Carlo simulation samples from the demand distribution many times to approximate the full range of outcomes. This lets planners evaluate risk metrics like VaR and CVaR, and choose capacity that satisfies service-level chance constraints — something a single point forecast cannot provide."}, {"question": "In the Erlang C model for call center staffing, what does the formula compute?", "options": ["The expected revenue per agent given a staffing level", "The probability that an arriving call must wait, given the number of agents, arrival rate, and service rate", "The optimal shift schedule that minimizes total labor cost", "The average handle time for a given call type"], "correct": 1, "explanation": "Erlang C returns the probability that a call waits (P_wait) given N agents, arrival rate λ, and service rate μ. Staffing is determined by finding the smallest N such that this probability meets the service target."}, {"question": "What is the key difference between stochastic optimization and robust optimization in capacity planning?", "options": ["Stochastic optimizes expected cost over sampled scenarios while robust minimizes worst-case cost over an uncertainty set", "Stochastic requires no distribution assumptions while robust does", "Robust is always cheaper than stochastic in practice", "They are identical except for naming conventions"], "correct": 0, "explanation": "Stochastic optimization minimizes the expected cost across scenarios drawn from a probability distribution, often with chance constraints. Robust optimization instead protects against the worst case within a defined uncertainty set, which is more conservative but requires no distributional assumption."}, {"question": "Why does predictive (ML-based) auto-scaling outperform reactive CPU-threshold scaling for cloud infrastructure?", "options": ["It uses less compute to run the scaling algorithm", "It provisions capacity before the demand spike arrives, avoiding the scaling lag inherent in reactive approaches", "It eliminates the need for latency SLOs", "It removes all cost associated with idle resources"], "correct": 1, "explanation": "Reactive scaling only triggers after a metric threshold is breached, introducing minutes of lag while instances start up. Predictive scaling uses demand forecasts to pre-provision capacity ahead of spikes, achieving both lower latency violations and better cost efficiency through right-sizing."}, {"question": "What is a typical target range for CPU utilization in cloud capacity planning, and why not aim for 100%?", "options": ["10-20%, because servers should be mostly idle for safety", "40-50%, because anything higher causes frequent outages", "60-80%, to maintain headroom for demand spikes and avoid latency SLO violations", "95-99%, because maximizing utilization always minimizes cost"], "correct": 2, "explanation": "A 60-80% utilization target balances cost efficiency against resilience. At near-100% utilization, queueing delays spike non-linearly, making it nearly impossible to absorb sudden traffic bursts without violating latency SLOs. The 20-40% headroom acts as a buffer for unpredictable spikes."}]'></div>

<div class="flashcard-deck" data-deck-id="capacity-planning" data-cards='[{"front": "What is ML-driven capacity planning?", "back": "Predict future resource needs (servers, warehouse space, staff) using historical usage patterns, growth trends, and seasonal factors. Over-provisioning wastes money; under-provisioning causes outages."}, {"front": "What models are used for capacity forecasting?", "back": "Time series models (ARIMA, Prophet, Holt-Winters) for baseline trends, gradient boosted trees for feature-rich forecasting, and neural networks for complex multi-resource predictions."}, {"front": "How does the system handle sudden spikes in demand?", "back": "Anomaly detection identifies unusual patterns in real-time. Auto-scaling rules trigger pre-provisioned capacity buffers. Forecast uncertainty intervals guide how much buffer to maintain above the predicted baseline."}, {"front": "What is the challenge of multi-resource capacity planning?", "back": "Resources are interdependent (more users need more CPU, memory, storage, bandwidth). A multivariate forecasting approach captures correlations between resource types rather than modeling each independently."}, {"front": "How does capacity planning incorporate business events?", "back": "Product launches, marketing campaigns, and seasonal events are modeled as external regressors. Historical analogs for similar events provide baseline impact estimates."}, {"front": "What is the cost of forecast error in capacity planning?", "back": "Under-provisioning causes service degradation or outages (revenue loss, reputation damage). Over-provisioning wastes cloud spending (30-50% of cloud costs are typically wasted on idle capacity)."}, {"front": "How is capacity planning evaluated?", "back": "Forecast accuracy (MAPE, RMSE) by resource type and time horizon, provisioning efficiency (actual utilization vs. provisioned capacity), and cost impact of provisioning decisions."}]'></div>
