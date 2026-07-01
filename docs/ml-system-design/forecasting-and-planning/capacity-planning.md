# Capacity Planning with ML

## Problem Statement

Design an ML-driven capacity planning system for workforce scheduling, infrastructure provisioning, or fleet management that optimizes resource allocation under demand uncertainty.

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
```

---

## Workforce Scheduling

### Call Center Staffing

**Erlang C Model (classic OR approach):**
```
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
```

### Predictive Scaling vs Reactive Scaling

| Approach | Latency to Scale | Cost Efficiency | Complexity |
|----------|-----------------|-----------------|------------|
| Reactive (CPU threshold) | Minutes | Medium | Low |
| Predictive (ML forecast) | Pre-provisioned | High | Medium |
| Hybrid | Fast + proactive | Highest | High |

### ML for Infrastructure

```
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

```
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

```
For each capacity level:
  - Expected service level: P(demand ≤ capacity)
  - Expected cost: holding + shortage + operational
  - Risk metrics: VaR, CVaR of cost

Recommended capacity: minimize expected cost subject to service level constraint
```

---

## Optimization Under Uncertainty

### Stochastic Optimization

```
min  E[cost(x, ξ)]     # Expected cost over demand scenarios ξ
s.t. P(service_level ≥ target) ≥ 1 - α   # Chance constraint
     x ∈ feasible set
```

### Robust Optimization

```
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
