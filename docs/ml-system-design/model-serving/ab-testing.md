---
title: "A/B Testing"
tags:
  - ml-system-design
  - model-serving
  - ab-testing
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# A/B Testing

## TL;DR

A/B testing compares two model versions in production by routing a percentage of traffic to each and measuring a success metric. It's the gold standard for answering "is the new model actually better?" — but ML A/B tests have pitfalls that traditional software A/B tests don't.

???+ eli5 "🧸 Explain Like I'm 5"
    An A/B test splits your users: half get the current model (A), half get the new one (B), and you compare results. The ML-specific danger is that models interact with each other — if model B is a recommendation system, users getting different recommendations will behave differently, affecting metrics for both groups. You also need enough traffic to detect small improvements, and you need to pick which metric to trust (clicks? revenue? long-term retention?).

## Intuition

Imagine two ice cream shops side by side. You randomly send half of incoming customers to Shop A and half to Shop B, then compare satisfaction scores. That's A/B testing.

The ML twist: unlike UI changes (which affect every user the same way), model changes can improve one segment while degrading another. A new recommendation model might boost engagement for new users while hurting it for power users. Averaged across all users, it looks like no change — but you've shipped a regression to your most valuable segment.

## How It Works

### Core Mechanism

```mermaid
sequenceDiagram
    participant U as User Request
    participant R as Router
    participant A as Model A
    participant B as Model B
    participant L as Logger
    participant S as Stats Engine

    U->>R: Incoming request
    R->>R: Hash user_id
    alt 90% traffic
        R->>A: Route to control
        A-->>L: Log prediction
    else 10% traffic
        R->>B: Route to treatment
        B-->>L: Log prediction
    end
    L->>S: Accumulate metrics
    S->>S: Hypothesis test
```

1. **Define the experiment**: Control group (current model A) vs. treatment group (new model B).
2. **Random assignment**: Each incoming request is deterministically assigned to a group (hash of user ID or request ID).
3. **Serve predictions**: Each group's model runs independently.
4. **Collect metrics**: Log predictions, user behavior, and business outcomes.
5. **Statistical analysis**: Compare metrics between groups using hypothesis testing.

### Traffic Routing

```text
request → hash(user_id) % 100 → group assignment
  0–89: control (model A)
  90–99: treatment (model B)  [10% traffic]
```

Deterministic hashing ensures the same user always sees the same model during the experiment. This prevents inconsistent experiences and simplifies per-user analysis.

### What Makes ML A/B Tests Hard

**Delayed feedback**: A click-prediction model's true success metric might be purchase rate, which has a 24-hour delay. You can't evaluate after 100 requests.

**Interference**: In recommendation systems, showing different items to different users changes the item pool available to both groups. Groups aren't independent.

**Metric sensitivity**: Model A might have higher accuracy but lower revenue per impression. Which metric wins? You need a primary metric decided before the experiment starts.

**Novelty/fatigue effects**: Users may engage more with a new model simply because it's different (novelty) or less because it's unfamiliar (fatigue). These wash out over time.

### Ramp-up Strategy

Don't jump from 0% to 50% treatment traffic:

1. **Shadow mode** (0% traffic): New model receives requests but responses aren't served. Compare outputs offline.
2. **Canary** (1–5% traffic): Small exposure to catch catastrophic failures.
3. **Ramp** (5% → 25% → 50%): Gradual increase, watching for metric regressions at each step.
4. **Full rollout** (100%): Experiment concluded, treatment becomes new control.

## Key Equations

**Sample size for detecting a difference** (binary metric):

```text
n = (Z_α/2 + Z_β)² × 2 × p × (1 - p) / δ²
```

Where:
- `Z_α/2 = 1.96` for 95% confidence
- `Z_β = 0.84` for 80% power
- `p` = baseline conversion rate
- `δ` = minimum detectable effect (e.g., 0.01 for 1 percentage point)

Example: Baseline CTR = 5%, want to detect 0.5% absolute improvement at 95% confidence/80% power:
```text
n = (1.96 + 0.84)² × 2 × 0.05 × 0.95 / 0.005² ≈ 29,800 per group
```

**p-value interpretation**: If p < 0.05, there's less than 5% probability the observed difference occurred by chance under the null hypothesis.

**Confidence interval for the difference**:

```text
CI = (p_B - p_A) ± Z_α/2 × sqrt(p_A(1-p_A)/n_A + p_B(1-p_B)/n_B)
```

If the CI doesn't include 0, the result is statistically significant.

## Code Implementation

### Traffic Splitting

```python
import hashlib

class ABRouter:
    def __init__(self, experiment_id: str, treatment_pct: int = 10):
        self.experiment_id = experiment_id
        self.treatment_pct = treatment_pct

    def assign(self, user_id: str) -> str:
        key = f"{self.experiment_id}:{user_id}"
        bucket = int(hashlib.md5(key.encode()).hexdigest(), 16) % 100
        return "treatment" if bucket < self.treatment_pct else "control"

router = ABRouter("rec-model-v2", treatment_pct=10)
assert router.assign("user-123") in ("control", "treatment")
```

### Logging Experiment Events

```python
import time
import json

class ExperimentLogger:
    def __init__(self, experiment_id: str):
        self.experiment_id = experiment_id

    def log_prediction(self, user_id: str, group: str, prediction, metadata: dict = None):
        event = {
            "experiment_id": self.experiment_id,
            "user_id": user_id,
            "group": group,
            "prediction": prediction,
            "timestamp": time.time(),
            "metadata": metadata or {},
        }
        # In production: write to Kafka/Kinesis/Datastore
        print(json.dumps(event))

    def log_outcome(self, user_id: str, metric_name: str, value: float):
        event = {
            "experiment_id": self.experiment_id,
            "user_id": user_id,
            "metric": metric_name,
            "value": value,
            "timestamp": time.time(),
        }
        print(json.dumps(event))
```

### Statistical Analysis

```python
import numpy as np
from scipy import stats

def analyze_experiment(control_outcomes: np.ndarray, treatment_outcomes: np.ndarray, alpha: float = 0.05):
    n_c, n_t = len(control_outcomes), len(treatment_outcomes)
    mean_c, mean_t = control_outcomes.mean(), treatment_outcomes.mean()
    std_c, std_t = control_outcomes.std(ddof=1), treatment_outcomes.std(ddof=1)

    # Two-sample t-test (Welch's)
    t_stat, p_value = stats.ttest_ind(control_outcomes, treatment_outcomes, equal_var=False)

    # Confidence interval for the difference
    se = np.sqrt(std_c**2 / n_c + std_t**2 / n_t)
    ci_low = (mean_t - mean_c) - stats.t.ppf(1 - alpha / 2, n_c + n_t - 2) * se
    ci_high = (mean_t - mean_c) + stats.t.ppf(1 - alpha / 2, n_c + n_t - 2) * se

    lift = (mean_t - mean_c) / mean_c * 100

    return {
        "control_mean": round(mean_c, 4),
        "treatment_mean": round(mean_t, 4),
        "lift_pct": round(lift, 2),
        "p_value": round(p_value, 4),
        "ci_95": (round(ci_low, 4), round(ci_high, 4)),
        "significant": p_value < alpha,
    }

# Example usage
np.random.seed(42)
control = np.random.binomial(1, 0.05, size=30000).astype(float)
treatment = np.random.binomial(1, 0.055, size=30000).astype(float)
print(analyze_experiment(control, treatment))
```

## Interview Angle

Interviewers ask: **"How do you know if the new model is better?"** They want to see statistical rigor and awareness of ML-specific pitfalls.

**Framework:**
1. **Define the metric**: What is "better"? Accuracy? Revenue? Latency? Pick ONE primary metric before the experiment.
2. **Power analysis**: How much traffic and time do you need? Don't run underpowered experiments that can't detect meaningful differences.
3. **Guardrail metrics**: Track metrics you're NOT optimizing to catch regressions (e.g., optimizing CTR but tanking page load time).
4. **Segment analysis**: Overall lift may hide segment-level regressions.

**Red flags:**
- Not mentioning statistical significance or sample size
- Checking results before reaching pre-determined sample size (peeking problem)
- No mention of guardrail metrics
- Using A/B testing when a simple offline evaluation would suffice

## Common Follow-Up Questions

1. **"What if you can't randomize by user?"**

   Use request-level randomization (each request independently assigned). Be aware this breaks user-level consistency — the same user may see different models on consecutive visits.

2. **"How long should you run the experiment?"**

   At least one full business cycle (usually 1–2 weeks). Weekend behavior differs from weekday. Run until you hit the pre-computed sample size, not a fixed duration.

3. **"What about multi-armed bandits instead of A/B tests?"**

   Bandits dynamically shift traffic toward the better-performing variant, minimizing regret. Good for exploration with many variants. Bad when you need rigorous causal inference or when the reward signal is delayed.

4. **"How do you handle Simpson's paradox?"**

   A model may win overall but lose in every segment (or vice versa). Always check segment-level results. Use CUPED (Controlled-experiment Using Pre-Experiment Data) to reduce variance and reveal true effects.

5. **"Can you A/B test a latency optimization?"**

   Yes. Route traffic to optimized vs. original serving path. Measure both latency and accuracy. A latency improvement that costs 2% accuracy might not be worth it.

## Common Mistakes

- **Peeking at results early and stopping when significant.** This inflates false positive rate. Use sequential testing (e.g., always-valid p-values) if you need early stopping.
- **Running multiple experiments simultaneously without accounting for interaction.** Use interaction analysis or stagger experiments.
- **Using accuracy as the primary metric when business metrics differ.** A 0.1% accuracy improvement that doesn't move revenue is noise.
- **Ignoring novelty effects.** New models often get an engagement bump that fades. Run for 2+ weeks.
- **No holdback group.** Always keep a control group even after launching. Long-term holdbacks catch slow regressions.

## Connections

- **Serving Architectures**: Real-time serving enables traffic splitting at the request level. Batch serving makes A/B testing harder since predictions are pre-computed per user, requiring the batch pipeline to generate predictions for both models.
- **Model Monitoring**: During A/B tests, monitoring must be per-group. Alert on guardrail metrics for the treatment group independently.
- **Latency Optimization**: A/B test optimized models to quantify accuracy trade-offs. Measure p50/p99 latency per group alongside accuracy metrics.
- **[Hypothesis Testing](../../math-foundations/probability-statistics/hypothesis-testing.md)**: p-values, confidence intervals, sample size calculation, and power analysis — the statistical foundations behind A/B test design.
- **[Advanced Experimentation](../framework/advanced-experimentation.md)** — Beyond simple A/B tests: sequential testing, CUPED variance reduction, and multi-armed experimentation platforms.
- **[Multi-Armed Bandits](../../deep-learning/reinforcement-learning/multi-armed-bandits.md)** — Alternative to A/B testing that dynamically shifts traffic toward the better variant, minimizing regret.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is deterministic hashing of user IDs used for A/B test traffic routing instead of random per-request assignment?", "options": ["Hashing is faster than random number generation", "It ensures the same user always sees the same model during the experiment, preventing inconsistent experiences", "It guarantees equal group sizes", "It prevents the treatment group from growing over time"], "correct": 1, "explanation": "Deterministic hashing ensures a user is always assigned to the same group throughout the experiment. This prevents the confusing experience of seeing different models on consecutive visits and simplifies per-user analysis of metrics like retention and lifetime value."}, {"question": "What is the key difference between ML A/B tests and traditional software A/B tests that makes ML experiments harder?", "options": ["ML models require more compute resources", "ML model changes can improve one user segment while degrading another, and averaged results may hide segment-level regressions", "ML A/B tests cannot use statistical significance testing", "ML experiments always require longer run times"], "correct": 1, "explanation": "Unlike UI changes that affect all users similarly, model changes can have heterogeneous effects across segments. A recommendation model might boost new user engagement while hurting power users. The overall average may show no change, masking a shipped regression to your most valuable segment."}, {"question": "In the sample size formula n = (Z_α/2 + Z_β)² × 2 × p × (1-p) / δ², what happens to the required sample size if you halve the minimum detectable effect (δ)?", "options": ["Sample size doubles", "Sample size quadruples", "Sample size stays the same", "Sample size is halved"], "correct": 1, "explanation": "Since δ appears in the denominator squared, halving δ means dividing by (δ/2)² = δ²/4, which quadruples the required sample size. Detecting smaller effects requires substantially more data — this is why choosing a realistic MDE is critical for experiment feasibility."}, {"question": "What is the recommended minimum ramp-up sequence before full rollout of a new model?", "options": ["Go directly from 0% to 100% treatment traffic", "Shadow mode (0%) → Canary (1-5%) → Ramp (5% → 25% → 50%) → Full rollout (100%)", "50% treatment for one day, then 100%", "A/B test at 50/50 for a fixed two-week period"], "correct": 1, "explanation": "A staged ramp-up catches issues at each level: shadow mode validates outputs offline, canary catches catastrophic failures with minimal exposure, gradual ramp detects metric regressions, and full rollout only happens after statistical confirmation. This minimizes risk at every stage."}, {"question": "Why should you always keep a holdback control group even after launching a winning model to 100% traffic?", "options": ["To maintain backward compatibility with the experiment platform", "To catch slow regressions that accumulate over time and are invisible in short-term experiments", "To reduce the cost of the experiment", "To satisfy regulatory requirements for ML deployments"], "correct": 1, "explanation": "Long-term holdback groups catch slow regressions — gradual degradation in user trust, subtle metric decay, or delayed negative effects that wash out in short experiments. Without a holdback, you may not notice these regressions until they have caused significant business harm."}]'></div>

<div class="flashcard-deck" data-deck-id="ab-testing" data-cards='[{"front": "Why is deterministic hashing of user IDs used for A/B test traffic routing?", "back": "It ensures the same user always sees the same model during the experiment, preventing inconsistent experiences."}, {"front": "What is the key difference between ML A/B tests and traditional software A/B tests?", "back": "ML model changes can improve one user segment while degrading another, and averaged results may hide segment-level regressions."}, {"front": "What happens to required sample size if you halve the minimum detectable effect?", "back": "Sample size quadruples since the minimum detectable effect appears in the denominator squared."}, {"front": "What is the sample size formula for A/B testing a binary metric?", "back": "n = (Z_a/2 + Z_b)^2 x 2 x p x (1-p) / d^2, where p is baseline conversion rate and d is minimum detectable effect."}, {"front": "What is the ramp-up strategy for deploying a new ML model?", "back": "Shadow mode, canary (1-5% traffic), ramp (5% to 25% to 50%), and full rollout (100%)."}, {"front": "What are common ML A/B testing pitfalls?", "back": "Peeking at results early, running experiments without accounting for interaction, ignoring novelty effects, and no holdback group."}]'></div>
