# A/B Testing

## TL;DR

A/B testing compares two model versions in production by routing a percentage of traffic to each and measuring a success metric. It's the gold standard for answering "is the new model actually better?" — but ML A/B tests have pitfalls that traditional software A/B tests don't.

## Intuition

Imagine two ice cream shops side by side. You randomly send half of incoming customers to Shop A and half to Shop B, then compare satisfaction scores. That's A/B testing.

The ML twist: unlike UI changes (which affect every user the same way), model changes can improve one segment while degrading another. A new recommendation model might boost engagement for new users while hurting it for power users. Averaged across all users, it looks like no change — but you've shipped a regression to your most valuable segment.

## How It Works

### Core Mechanism

1. **Define the experiment**: Control group (current model A) vs. treatment group (new model B).
2. **Random assignment**: Each incoming request is deterministically assigned to a group (hash of user ID or request ID).
3. **Serve predictions**: Each group's model runs independently.
4. **Collect metrics**: Log predictions, user behavior, and business outcomes.
5. **Statistical analysis**: Compare metrics between groups using hypothesis testing.

### Traffic Routing

```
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

```
n = (Z_α/2 + Z_β)² × 2 × p × (1 - p) / δ²
```

Where:
- `Z_α/2 = 1.96` for 95% confidence
- `Z_β = 0.84` for 80% power
- `p` = baseline conversion rate
- `δ` = minimum detectable effect (e.g., 0.01 for 1 percentage point)

Example: Baseline CTR = 5%, want to detect 0.5% absolute improvement at 95% confidence/80% power:
```
n = (1.96 + 0.84)² × 2 × 0.05 × 0.95 / 0.005² ≈ 29,800 per group
```

**p-value interpretation**: If p < 0.05, there's less than 5% probability the observed difference occurred by chance under the null hypothesis.

**Confidence interval for the difference**:

```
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

1. **"What if you can't randomize by user?"** — Use request-level randomization (each request independently assigned). Be aware this breaks user-level consistency — the same user may see different models on consecutive visits.

2. **"How long should you run the experiment?"** — At least one full business cycle (usually 1–2 weeks). Weekend behavior differs from weekday. Run until you hit the pre-computed sample size, not a fixed duration.

3. **"What about multi-armed bandits instead of A/B tests?"** — Bandits dynamically shift traffic toward the better-performing variant, minimizing regret. Good for exploration with many variants. Bad when you need rigorous causal inference or when the reward signal is delayed.

4. **"How do you handle Simpson's paradox?"** — A model may win overall but lose in every segment (or vice versa). Always check segment-level results. Use CUPED (Controlled-experiment Using Pre-Experiment Data) to reduce variance and reveal true effects.

5. **"Can you A/B test a latency optimization?"** — Yes. Route traffic to optimized vs. original serving path. Measure both latency and accuracy. A latency improvement that costs 2% accuracy might not be worth it.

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
