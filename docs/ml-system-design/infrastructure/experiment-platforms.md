---
title: Experiment Platforms
tags:
  - ml-system-design
  - infrastructure
  - experimentation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Experiment Platforms

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [ML Platform Design](ml-platform-design.md)

???+ eli5 "🧸 Explain Like I'm 5"
    An experiment platform is a shared tool that lets every data scientist run A/B tests and track results without colliding with each other. Without it, teams manually log hyperparameters in spreadsheets, lose track of which model version produced which result, and can't reproduce experiments six months later. The platform automatically records every run's parameters, metrics, and code version — so "which experiment produced that 2% accuracy gain?" is a database query, not a two-hour archaeology dig.

```mermaid
sequenceDiagram
    participant S as Data Scientist
    participant P as Experiment Platform
    participant T as Traffic Router
    participant M1 as Model A
    participant M2 as Model B
    participant L as Logger

    S->>P: Configure experiment
    P->>T: Set routing rules
    T->>M1: 90% traffic
    T->>M2: 10% traffic
    M1-->>L: Log metrics
    M2-->>L: Log metrics
    P->>L: Query results
    L-->>P: Compare stats
    P-->>S: Significance report
```

## Why Build an Experiment Platform

Every ML model change carries risk. An experiment platform provides the infrastructure to measure impact rigorously before full rollout:

1. **Standardize A/B testing** — Enforce consistent randomization, metric computation, and statistical analysis across all teams.
2. **Safe rollouts** — Gradually expose changes to traffic with automatic kill switches.
3. **Causal measurement** — Distinguish correlation from causation with proper control groups.
4. **Velocity** — Let teams run experiments autonomously without custom infrastructure each time.

> An experiment platform turns "I think this model is better" into "this model improved revenue by 2.3% with p < 0.01."

---

## Architecture

```mermaid
graph TB
    subgraph "Configuration"
        EXP_DASHBOARD[Experiment Dashboard]
        CONFIG[Experiment Config Service]
        FLAG[Feature Flags]
    end

    subgraph "Traffic Layer"
        LB[Load Balancer / Gateway]
        SPLIT[Traffic Splitting Layer]
        ASSIGN[Assignment Service]
    end

    subgraph "Data Collection"
        LOGGING[Event Logging]
        METRICS[Metrics Pipeline]
        WAREHOUSE[Data Warehouse]
    end

    subgraph "Analysis"
        STATS[Statistical Engine]
        GUARD[Guardrail Metrics]
        REPORT[Reporting Dashboard]
    end

    EXP_DASHBOARD --> CONFIG
    CONFIG --> FLAG
    FLAG --> ASSIGN

    LB --> SPLIT
    SPLIT --> ASSIGN
    ASSIGN --> LOGGING

    LOGGING --> METRICS
    METRICS --> WAREHOUSE
    WAREHOUSE --> STATS
    STATS --> REPORT
    STATS --> GUARD
    GUARD --> EXP_DASHBOARD

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Randomization Units

The randomization unit determines how users are assigned to treatment groups. This choice has major implications for variance and interference.

| Unit | Description | Pros | Cons | Use When |
|------|-------------|------|------|----------|
| **User-level** | Hash user_id to assign group | No interference, stable assignment | High variance per user | Most experiments |
| **Session-level** | New assignment per session | More samples, lower variance | Within-user interference | Short-lived features |
| **Request-level** | New assignment per request | Maximum samples | Severe interference | Backend-only changes |

### Hashing Strategy

Consistent hashing ensures deterministic assignment:

```text
bucket = hash(user_id + experiment_id) % 100
if bucket < 50: treatment
else: control
```

Adding `experiment_id` to the hash ensures independent assignment across experiments.

### Holdout Groups

Reserve 5-10% of users as a long-term holdout that never receives any treatment. This measures cumulative experiment drift and catches long-term negative effects.

---

## Interaction Detection

When multiple experiments run simultaneously, they can interfere with each other:

```mermaid
graph LR
    subgraph "Layer System"
        L1["Layer 1: UI Experiments"]
        L2["Layer 2: ML Model Experiments"]
        L3["Layer 3: Backend Experiments"]
    end

    E1["Exp A: New Button"] --> L1
    E2["Exp B: New Layout"] --> L1
    E3["Exp C: New Ranking Model"] --> L2
    E4["Exp D: New Caching"] --> L3

    L1 --> USERS[Users]
    L2 --> USERS
    L3 --> USERS

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Layer-Based Isolation

Experiments in different layers are fully independent — a user can be in treatment for a UI experiment and control for an ML experiment simultaneously. Within a layer, experiments must be mutually exclusive or use interaction detection.

### Interaction Detection Methods

| Method | How It Works | Cost |
|--------|-------------|------|
| **Factorial design** | Run all combinations explicitly | Exponential in number of experiments |
| **CUPED adjustment** | Control for covariates to reduce variance | Low — post-hoc statistical adjustment |
| **Interaction test** | Test treatment × treatment interaction | Medium — requires enough traffic |

---

## Sequential Testing

Traditional A/B tests require a fixed sample size decided upfront. Sequential testing allows checking results continuously while controlling false positive rates.

### Always-Valid P-Values

Sequential methods produce p-values that are valid at every look, not just the planned endpoint. This means you can:
- **Stop early for success** — If the treatment is clearly winning, ship it.
- **Stop early for futility** — If the treatment has no chance of reaching significance, kill it.
- **Continue indefinitely** — Keep measuring without inflating false positives.

### Sequential Methods

| Method | Best For | Key Property |
|--------|----------|--------------|
| **mSPRT** (mixtures of SPRT) | Continuous monitoring | Always-valid p-values |
| **Bayes Factor** | Bayesian decision-making | Posterior probability of superiority |
| **Always-Valid Confidence Sequences** | Frequentist bounds | Confidence intervals valid at all times |

### Practical Implementation

```python
# Pseudocode for always-valid sequential test
def should_stop_experiment(control_mean, treatment_mean, control_var, treatment_var, n, alpha=0.05):
    z = (treatment_mean - control_mean) / sqrt(control_var / n + treatment_var / n)
    p_value = always_valid_p_value(z, n)
    if p_value < alpha:
        return "SHIP", p_value
    elif p_value > 1 - alpha / 2:
        return "KILL", p_value
    else:
        return "CONTINUE", p_value
```

---

## Multi-Armed Bandits

A/B tests optimize for *learning* (which variant is best). Bandits optimize for *earning* (maximize reward during the experiment).

### Thompson Sampling

1. Maintain a Beta distribution for each variant's success rate.
2. Sample from each distribution.
3. Serve the variant with the highest sample.
4. Update the winning variant's distribution with the observed outcome.

```text
Prior: Beta(1, 1) — uniform
After 10 successes, 5 failures: Beta(11, 6)
Sample from Beta(11, 6) and Beta(1, 1), pick higher
```

### UCB (Upper Confidence Bound)

Deterministic alternative: always serve the variant with the highest upper confidence bound.

```text
UCB(a) = mean_reward(a) + sqrt(2 * ln(total_plays) / plays(a))
```

### A/B Tests vs. Bandits

| Dimension | A/B Test | Multi-Armed Bandit |
|-----------|----------|-------------------|
| **Goal** | Learn which is best | Maximize reward during experiment |
| **Regret** | High (50/50 split) | Low (explores less over time) |
| **Statistical rigor** | High | Lower — harder to compute significance |
| **Best for** | Major changes, need confidence | Many variants, fast iteration |

---

## Metric Types

### Guardrail Metrics

Every experiment monitors guardrails — metrics that should not degrade:

| Guardrail | Threshold | Action |
|-----------|-----------|--------|
| Page load time | < 3s p95 | Auto-kill if violated |
| Error rate | < 0.1% | Auto-kill if violated |
| Revenue per user | No significant decrease | Manual review |

### OEC (Overall Evaluation Criterion)

A single composite metric that captures the experiment's net effect:

```text
OEC = 0.4 × click_rate + 0.3 × session_duration + 0.3 × return_rate - 0.1 × page_load_time_penalty
```

---

## Company Examples

### Netflix — ABacus

Netflix runs 1000+ experiments simultaneously:
- **Scale**: 200M+ users, thousands of concurrent experiments.
- **Key innovation**: ABacus platform with automated experiment lifecycle — from creation to analysis to archival.
- **Metrics**: Hundreds of metrics tracked per experiment with automated significance testing.
- **Culture**: "No launch without an experiment" — every product change requires measured evidence.

### Uber — XP (Experimentation Platform)

Uber's XP handles ride pricing, ETA, and driver matching experiments:
- **Layer system**: Experiments segmented into layers to prevent interference.
- **Real-time analysis**: Results available within hours, not days.
- **Causal inference**: Uses diff-in-diff and synthetic controls for city-level experiments.
- **Scale**: 1000+ active experiments across 700+ cities.

### LinkedIn — XLNT

LinkedIn's experiment platform focuses on statistical rigor:
- **CUPED**: Pioneered variance reduction using pre-experiment covariates.
- **Network interference**: Handles social network effects in A/B tests.
- **Guardrail system**: 100+ guardrail metrics monitored automatically.
- **Scale**: 500+ concurrent experiments on 900M+ members.

---

## Common Pitfalls

### Novelty Effects

Users may engage more with a new feature simply because it is new. Solution: run experiments for at least 2-4 weeks and check for time-varying treatment effects.

### Sample Ratio Mismatch (SRM)

If you designed a 50/50 split but observe 48/52, something is wrong — likely a bug in assignment or a filtering issue. Always check the SRM before analyzing results.

### Multiple Comparisons

Testing 100 metrics at α = 0.05 expects 5 false positives. Solutions:
- **Bonferroni correction**: Use α / n per test.
- **Benjamini-Hochberg**: Control false discovery rate instead.
- **Pre-registration**: Declare primary metric before the experiment starts.

### Network Effects

In social platforms, treating one user can affect their connections. Solutions: cluster randomization (treat groups of connected users together), or graph-based interference models.

---

## Interview Angle

Experiment platforms come up when discussing **A/B testing**, **safe model rollouts**, or **measuring ML model impact**. Key talking points:

- **Why**: Every ML model change needs rigorous measurement — gut feel does not scale.
- **Architecture**: Config service → traffic splitting → metric collection → statistical analysis.
- **Randomization**: User-level is safest; session-level gives more samples but risks interference.
- **Sequential testing**: Allows early stopping without inflating false positive rates.
- **Bandits**: Use when you have many variants and want to minimize regret during the experiment.

---

## Common Follow-Up Questions

1. **How long should you run an experiment?**

   Until you reach sufficient power (typically 80%) for your minimum detectable effect. Smaller effects need longer runs.
2. **What if your experiment has network effects?**

   Use cluster randomization (randomize at the community/group level) or switchback designs (alternate treatment and control periods).
3. **How do you experiment on ML models specifically?**

   Same A/B infrastructure, but additional concerns: model latency as a guardrail, feature store consistency, and gradual rollout with auto-rollback on metric degradation.
4. **Bayesian vs. frequentist for experiments?**

   Frequentist for regulatory/compliance needs (clear error rate guarantees). Bayesian for faster decisions with prior knowledge. Most companies use frequentist for simplicity.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is user-level randomization preferred over session-level for most A/B tests?", "options": ["User-level is faster to implement", "User-level prevents within-user interference — the same user doesn&#39;t see different treatments in different sessions", "Session-level produces fewer samples", "User-level requires less infrastructure"], "correct": 1, "explanation": "User-level randomization ensures each user consistently sees the same treatment, preventing interference where the same user experiences different variants across sessions. This gives cleaner causal estimates, though it has higher variance per user than session-level assignment."}, {"question": "What is the purpose of a long-term holdout group in an experiment platform?", "options": ["To reduce the cost of experiments", "Reserve 5-10% of users who never receive any treatment to measure cumulative experiment drift and catch long-term negative effects", "To serve as a control group for individual experiments", "To test experimental infrastructure"], "correct": 1, "explanation": "A long-term holdout (5-10% of users never receiving treatment) measures the cumulative effect of all experiments over time. It catches cases where individual experiments show positive short-term metrics but collectively degrade long-term user experience."}, {"question": "What is the key advantage of sequential testing over traditional fixed-sample A/B tests?", "options": ["It requires fewer metrics to track", "It allows checking results continuously while controlling false positive rates, enabling early stopping for success or futility", "It eliminates the need for randomization", "It produces more accurate results than fixed-sample tests"], "correct": 1, "explanation": "Sequential testing methods (mSPRT, always-valid confidence sequences) produce p-values valid at every look, not just the planned endpoint. This enables early stopping when the treatment is clearly winning or has no chance of reaching significance, without inflating false positive rates."}, {"question": "What is CUPED and why did LinkedIn pioneer its use?", "options": ["A new type of neural network for recommendation systems", "Covariate-adjusted variance reduction using pre-experiment data to increase experiment sensitivity", "A data pipeline framework for experiment logging", "A dashboard tool for visualizing A/B test results"], "correct": 1, "explanation": "CUPED (Controlled-experiment Using Pre-Experiment Data) reduces variance by adjusting for pre-experiment covariates (e.g., user activity before the experiment). This increases statistical power, allowing experiments to detect smaller effects with the same sample size."}, {"question": "What should you check before analyzing A/B test results to validate the experiment?", "options": ["Only the primary metric", "Sample Ratio Mismatch (SRM) — verify the observed traffic split matches the designed split", "All secondary metrics first", "The p-value of the control group"], "correct": 1, "explanation": "Sample Ratio Mismatch (SRM) checks whether the observed traffic split matches the designed split (e.g., 50/50). If you designed 50/50 but observe 48/52, something is wrong — likely a bug in assignment or filtering. Analyzing results from a broken experiment produces unreliable conclusions."}]'></div>

<div class="flashcard-deck" data-deck-id="experiment-platforms" data-cards='[{"front": "Why is user-level randomization preferred over session-level for most A/B tests?", "back": "User-level randomization prevents within-user interference - the same user doesn’t see different treatments across sessions. This gives cleaner causal estimates, though it has higher variance per user."}, {"front": "What is the purpose of a long-term holdout group?", "back": "Reserve 5-10% of users who never receive any treatment to measure cumulative experiment drift and catch long-term negative effects that individual experiments miss in short duration tests."}, {"front": "What is the key advantage of sequential testing over fixed-sample A/B tests?", "back": "Sequential testing (mSPRT, always-valid confidence sequences) allows checking results continuously while controlling false positive rates, enabling early stopping when the treatment is clearly winning or has no chance."}, {"front": "What is the difference between A/B tests and multi-armed bandits?", "back": "A/B tests optimize for learning (which is best) with high statistical rigor. Bandits optimize for earning (maximize reward during the experiment) with lower regret but harder significance computation."}, {"front": "What is a Sample Ratio Mismatch (SRM) and why does it matter?", "back": "SRM occurs when the observed split differs from the designed split (e.g., 48/52 instead of 50/50). It indicates a bug in assignment logic or a filtering issue and must be checked before analyzing results."}, {"front": "How do layer-based experiment systems prevent interaction effects?", "back": "Experiments in different layers (UI, ML model, backend) are fully independent - a user can be in treatment for one and control for another simultaneously. Within a layer, experiments must be mutually exclusive."}]'></div>

