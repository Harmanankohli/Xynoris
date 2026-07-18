---
title: "ML Experimentation Deep Dive"
tags:
  - ml-system-design
  - experimentation
  - ab-testing
  - "difficulty: advanced"
  - "company: meta"
  - "company: google"
  - "company: netflix"
last_reviewed: 2026-07
---

# ML Experimentation Deep Dive

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [A/B Testing](../model-serving/ab-testing.md)
    - [Hypothesis Testing](../../math-foundations/probability-statistics/hypothesis-testing.md)

## TL;DR

Beyond basic A/B testing lies a rich toolkit for measuring product changes: **multi-armed bandits** for adaptive allocation, **interleaving** for ranking evaluation, **CUPED** for variance reduction, **guardrail metrics** for safety, and **cluster-randomized trials** for network effects. Production experimentation platforms (Google Vizier, Meta PlanOut, Netflix, Microsoft ExP) run thousands of concurrent experiments with sophisticated traffic allocation and metric monitoring. In interviews, depth on experimentation separates candidates who can *ship* ML from those who can only *train* ML.

## Intuition

Running an A/B test is like conducting a clinical trial: you randomly assign patients to treatment or control, measure outcomes, and use statistics to decide if the treatment works. But production experimentation is messier:

- You can't always randomize individuals (social network effects)
- You need results faster (bandits adapt allocation)
- You're running hundreds of experiments simultaneously (multiple testing)
- You care about metrics you didn't plan to measure (guardrails)
- Small effect sizes matter at scale (variance reduction)

The techniques in this page handle these real-world complications.

## How It Works

### Multi-Armed Bandits

**Problem:** You have $K$ variants (arms) and want to maximize cumulative reward, not just identify the best arm. Classic A/B tests are "fixed horizon" — you wait until the experiment ends. Bandits adapt allocation in real-time.

**Epsilon-Greedy:** With probability $1-\epsilon$, exploit (choose the best arm so far); with probability $\epsilon$, explore (choose randomly). Simple but wastes exploration on clearly inferior arms.

**Upper Confidence Bound (UCB):** Choose the arm with the highest upper confidence bound:

$$\text{UCB}_k = \hat{\mu}_k + c \sqrt{\frac{\ln t}{n_k}}$$

<!-- eli5-skip: explained in prose above -->

where $\hat{\mu}_k$ is the empirical mean reward, $n_k$ is the number of pulls, $t$ is the total number of pulls, and $c$ is an exploration constant. Arms with fewer pulls get higher uncertainty bonuses.

???+ eli5 "🧸 Explain Like I'm 5"
    UCB keeps untried options tempting until you've confirmed they're bad, so you don't accidentally miss a winner. Picture a row of slot machines, each paying out at an unknown rate; the formula scores each as its average payout **μ̂_k** plus a bonus **c · √(ln t / n_k)** that grows when the machine hasn't been tried much. That bonus is curiosity — the less you know about a machine, the louder it calls. Over time, as **n_k** grows, the bonus shrinks and you settle on the best machine. Thompson Sampling works similarly but probabilistically: each machine gets a bell curve of possible payoffs and you sample from each before choosing, so uncertain machines sometimes sample high and earn a chance to prove themselves.

**Thompson Sampling:** Maintain a posterior distribution over each arm's reward. At each step, sample from each posterior and choose the arm with the highest sample. Naturally balances exploration and exploitation — arms with uncertain reward get sampled more often.

**When to use bandits vs. A/B tests:**

| | A/B Test | Bandit |
|---|---|---|
| Goal | Identify the best variant | Maximize cumulative reward |
| Allocation | Fixed (50/50) | Adaptive |
| Duration | Fixed horizon | Continuous |
| Statistical rigor | High (p-values, CI) | Lower (regret bounds) |
| Best for | Permanent changes, high-stakes | Short-lived, many variants |

### Interleaving Experiments

**Problem:** A/B tests for ranking systems need huge sample sizes because users interact with only a few results. Interleaving puts two rankers' results *in the same* result list, letting users directly compare.

**Team-Draft Interleaving:**

1. Randomly assign a "team captain" (ranker A or B)
2. Captain picks their top result, it's added to the interleaved list
3. The other ranker picks their top result from remaining items
4. Alternate until the list is full
5. Credit goes to whichever ranker's results the user clicks

This is 10–100x more sensitive than A/B tests for ranking evaluation because each user provides a direct comparison signal.

**Why Netflix and Spotify prefer this:** Music and movie recommendations have high variance in user preferences. Interleaving reduces this by having the same user compare both rankers in a single session.

```mermaid
graph LR
    A[Ranker A: top results] --> I[Interleaved List]
    B[Ranker B: top results] --> I
    I --> U[User clicks]
    U --> C[Credit: A or B?]
    C --> W[Winner]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Variance Reduction: CUPED

**Problem:** Detecting a 0.1% improvement in revenue requires millions of users. CUPED (Controlled-experiment Using Pre-Experiment Data) reduces variance by using pre-experiment metrics as covariates.

**How it works:**

1. For each user $i$, compute a pre-experiment covariate $X_i$ (e.g., their metric from the week before the experiment)
2. Compute the adjustment: $\hat{Y}_i^{\text{CUPED}} = Y_i - \theta X_i$ where $\theta = \frac{\text{Cov}(Y, X)}{\text{Var}(X)}$
3. The adjusted metric has lower variance: $\text{Var}(\hat{Y}^{\text{CUPED}}) = \text{Var}(Y)(1 - \rho^2)$ where $\rho$ is the correlation between $Y$ and $X$

**Impact:** If pre-experiment metrics correlate 0.8 with in-experiment metrics, CUPED reduces variance by $1 - 0.64 = 36\%$. This means you need 36% fewer users to detect the same effect size — or you can detect 36% smaller effects with the same users.

???+ eli5 "🧸 Explain Like I'm 5"
    CUPED subtracts the part of the result you could already predict from past data, leaving a cleaner signal. Think of testing a new fertilizer: some plants are already bigger before you start, and those differences have nothing to do with the fertilizer. CUPED looks at each plant's pre-experiment height **X** and removes the predictable part. The adjustment **Ŷ_i = Y_i − θ · X_i** uses a factor **θ** that captures how much pre-experiment height predicts in-experiment height **Y**. Once that predictable variance is stripped away, the leftover signal is much clearer. With a strong pre-experiment correlation (**ρ = 0.8**), you cut noise by 36% — so you need 36% fewer plants (or users) to spot the same real effect.

**Other variance reduction techniques:**

- **Stratified sampling:** Randomize within strata (e.g., country, device type) to reduce between-group variance
- **Regression adjustment:** Add covariates to the treatment effect estimator
- **CUPAC (Controlled-experiment Using Pre-Experiment Attributes):** Use ML to predict the outcome from pre-experiment features, then use the prediction as a covariate

### Guardrail Metrics

Guardrail metrics are metrics you *must not degrade*, even if your primary metric improves. They protect against unintended consequences.

**Examples:**

| Category | Guardrail Metric | Why |
|----------|-----------------|-----|
| Performance | P99 latency | Can't sacrifice speed for accuracy |
| Stability | Crash rate | No feature is worth crashes |
| Business | Revenue per user | A clickbait feature might boost clicks but hurt revenue |
| User experience | Session duration (context-dependent) | More time isn't always better |
| Safety | Content policy violation rate | No engagement gain justifies harmful content |

**Automatic experiment shutdown:** Define thresholds for guardrail metrics. If a guardrail breaches its threshold during the experiment, automatically stop the experiment and roll back. This is critical for experiments that run on a small percentage of traffic — a bad change on 1% of users might not show in aggregate metrics for days.

### Network Effects and Interference

**Problem:** In social networks, treating one user affects their connections. If you show User A a new feature, their friends (in control) see different content, violating the stable unit treatment value assumption (SUTVA).

**Solutions:**

- **Cluster-randomized trials:** Randomize entire clusters (e.g., geographic regions, social groups) instead of individuals. Reduces effective sample size but preserves SUTVA.
- **Switchback experiments:** Alternate treatment and control over time for the same units. Common at Uber/Lyft for marketplace experiments (surge pricing, driver incentives).
- **Two-sided marketplace experiments:** Treat supply and demand sides independently. Changing rider pricing affects driver behavior and vice versa.

### Long-Term Effects

**Problem:** A/B tests measure short-term effects (days/weeks), but some changes have long-term consequences that short tests miss.

**Solutions:**

- **Surrogate metrics:** Find short-term metrics that predict long-term outcomes. E.g., "7-day retention predicts 90-day retention."
- **Holdout groups:** Keep a small percentage of users in permanent control for months. Compare long-term outcomes.
- **Long-running experiments:** Run experiments for months. The challenge: users in treatment may change behavior over time (learning effects), and the experiment population is not static.

### Experimentation Platforms at Scale

| Platform | Company | Key Feature |
|----------|---------|-------------|
| Vizier | Google | Bayesian optimization for parameter tuning |
| PlanOut | Meta | Domain-specific language for experiment configuration |
| ExP | Microsoft | End-to-end platform with automated analysis |
| Netflix | Netflix | Interleaving for recommendation, sequential testing |
| Statsig | Startup | Feature flags + experimentation in one platform |

**Key capabilities at scale:**

- **Traffic allocation:** Percentage-based, feature-flag-gated, user-segment-targeted
- **Metric computation:** Real-time (streaming) and batch (daily/weekly)
- **Automated analysis:** Confidence intervals, p-values, effect sizes, novelty effects detection
- **Experiment hygiene:** SRM (Sample Ratio Mismatch) detection, multiple testing correction (Benjamini-Hochberg), peeking control

## Code Implementation

### UCB Algorithm

```python
import numpy as np

class UCB:
    def __init__(self, n_arms, c=2.0):
        self.n_arms = n_arms
        self.c = c
        self.counts = np.zeros(n_arms)
        self.values = np.zeros(n_arms)
        self.t = 0

    def select_arm(self):
        self.t += 1
        # Ensure every arm is pulled at least once
        for arm in range(self.n_arms):
            if self.counts[arm] == 0:
                return arm
        ucb_values = self.values + self.c * np.sqrt(
            np.log(self.t) / self.counts
        )
        return np.argmax(ucb_values)

    def update(self, arm, reward):
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] = ((n - 1) / n) * self.values[arm] + (1 / n) * reward

# Simulate
np.random.seed(42)
true_means = [0.3, 0.5, 0.7, 0.4]  # Best arm is arm 2
bandit = UCB(n_arms=4, c=2.0)

for _ in range(10000):
    arm = bandit.select_arm()
    reward = np.random.binomial(1, true_means[arm])
    bandit.update(arm, reward)

print("Arm counts:", bandit.counts.astype(int))
print("Estimated values:", np.round(bandit.values, 3))
print(f"Best arm selected: {np.argmax(bandit.values)} (true best: {np.argmax(true_means)})")
```

### CUPED Variance Reduction

```python
import numpy as np

def cuped_adjustment(y_treatment, y_control, x_treatment, x_control):
    """Apply CUPED variance reduction using pre-experiment covariate."""
    # Combine for global theta estimation
    y = np.concatenate([y_treatment, y_control])
    x = np.concatenate([x_treatment, x_control])
    theta = np.cov(y, x)[0, 1] / np.var(x)

    # Adjust outcomes
    y_treatment_adj = y_treatment - theta * x_treatment
    y_control_adj = y_control - theta * x_control

    # Compute variance reduction
    var_original = np.var(y)
    var_adjusted = np.var(np.concatenate([y_treatment_adj, y_control_adj]))
    reduction = 1 - var_adjusted / var_original

    # Treatment effect (same as unadjusted)
    effect = np.mean(y_treatment_adj) - np.mean(y_control_adj)

    return effect, reduction

# Simulate
np.random.seed(42)
n = 10000
x_control = np.random.normal(100, 15, n)  # Pre-experiment metric
x_treatment = np.random.normal(100, 15, n)

# True effect = 1.0, with noise
y_control = x_control * 0.8 + np.random.normal(0, 10, n)
y_treatment = x_treatment * 0.8 + np.random.normal(1.0, 10, n)  # +1 effect

effect, reduction = cuped_adjustment(y_treatment, y_control, x_treatment, x_control)
print(f"Treatment effect: {effect:.3f}")
print(f"Variance reduction: {reduction:.1%}")
print(f"Effective sample size increase: {1/(1-reduction):.1f}x")
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - You know *when* to use A/B tests vs. bandits vs. interleaving
    - You can explain CUPED intuitively: "use pre-experiment data to explain away noise"
    - You understand guardrail metrics and automatic shutdown
    - You can reason about network effects and why naive randomization fails
    - You've thought about long-term vs. short-term metric divergence

**Common question phrasings:**

- "How would you measure the long-term impact of a recommendation change?"
- "Your A/B test shows a statistically significant improvement in clicks but a drop in session time. What do you do?"
- "You're running an experiment on a social network. How do you handle interference between treatment and control?"
- "Explain CUPED to a PM who wants to ship faster."
- "Your experiment has been running for3 days and the primary metric is trending negative. Do you stop?"

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Peeking at results early and stopping when p < 0.05. Use sequential testing or pre-commit to a sample size.
    - **Mistake:** Ignoring Sample Ratio Mismatch (SRM). If you expected 50/50 split but got 51/49, something is wrong with randomization.
    - **Mistake:** Running too many experiments without multiple testing correction. With 20 metrics, one will be "significant" by chance.
    - **Mistake:** Assuming short-term metric improvements persist long-term. Novelty effects inflate early results.
    - **Mistake:** Using bandits for permanent product decisions. Bandits optimize for cumulative reward, not for identifying the best variant with statistical confidence.

## Connections

- **Prerequisite:** [A/B Testing](../../ml-system-design/model-serving/ab-testing.md) — the basics this page builds on
- **Prerequisite:** [Hypothesis Testing](../../math-foundations/probability-statistics/hypothesis-testing.md) — statistical foundations
- **Related:** [Evaluation and Experimentation](evaluation-and-experimentation.md) — the ML-specific experimentation framework
- **Related:** [Advanced Experimentation](advanced-experimentation.md) — additional advanced techniques
- **Next:** [Monitoring and Iteration](monitoring-and-iteration.md) — what happens after you ship

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What is the main advantage of multi-armed bandits over fixed-horizon A/B tests?",
    "options": [
      "They provide stronger statistical guarantees",
      "They adapt allocation in real-time to maximize cumulative reward",
      "They require fewer users to detect effects",
      "They eliminate the need for randomization"
    ],
    "correct": 1,
    "explanation": "Bandits dynamically shift traffic toward better-performing variants, maximizing cumulative reward during the experiment. A/B tests use fixed allocation regardless of performance."
  },
  {
    "question": "How does CUPED reduce variance in experiments?",
    "options": [
      "By increasing the sample size",
      "By using pre-experiment data as a covariate to explain away user-level noise",
      "By changing the randomization ratio",
      "By filtering out outliers from the experiment"
    ],
    "correct": 1,
    "explanation": "CUPED adjusts the outcome variable by removing the portion explained by pre-experiment covariates, reducing variance by a factor of (1 - rho^2) where rho is the correlation."
  },
  {
    "question": "Why do Netflix and Spotify prefer interleaving over A/B tests for ranker evaluation?",
    "options": [
      "Interleaving is cheaper to implement",
      "Interleaving is 10-100x more sensitive because each user directly compares both rankers",
      "A/B tests don&#39;t work for recommendations",
      "Interleaving doesn&#39;t require randomization"
    ],
    "correct": 1,
    "explanation": "Interleaving puts results from both rankers in the same list, so each user provides a direct comparison signal. This reduces inter-user variance dramatically."
  },
  {
    "question": "What is a guardrail metric?",
    "options": [
      "The primary metric you are trying to improve",
      "A metric that must not degrade, even if the primary metric improves",
      "A metric used to validate the randomization",
      "A metric that is always positive"
    ],
    "correct": 1,
    "explanation": "Guardrail metrics protect against unintended consequences. For example, a feature might improve clicks but degrade latency — the latency guardrail would catch this."
  },
  {
    "question": "In a social network experiment, why is naive user-level randomization problematic?",
    "options": [
      "It is too expensive to implement",
      "Treatment effects spill over to control users through social connections, violating SUTVA",
      "Users complain about being in the control group",
      "Social networks don&#39;t support A/B testing infrastructure"
    ],
    "correct": 1,
    "explanation": "When treatment users interact with control users, the control group is contaminated. A user seeing a new feature changes what their friends (in control) see, violating the stable unit treatment value assumption."
  }
]'></div>

