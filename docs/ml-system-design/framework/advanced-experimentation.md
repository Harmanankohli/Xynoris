---
title: "Advanced Experimentation"
tags:
  - ml-system-design
  - experimentation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Advanced Experimentation

## TL;DR

Basic A/B testing works for simple UI changes with fast metrics. ML experiments are harder: metrics have high variance, user interactions create interference, effects take weeks to materialize, and you're running dozens of experiments simultaneously. This page covers the advanced techniques that make ML experimentation reliable: variance reduction (CUPED, stratification), interference handling (cluster randomization, switchback tests, synthetic control), sequential testing (always-valid p-values, the peeking problem), interleaving for ranking evaluation, and long-term effect measurement (holdouts, surrogate metrics).

## Intuition

You launch a new recommendation model and check the metrics on day 2. Engagement is up 3%! Should you ship it? No — you're peeking at noisy data. With 50 metrics checked daily, a 3% lift on day 2 is well within the range of random fluctuation. By day 14, the effect has disappeared entirely.

Now imagine you're testing a new ETA model for a ride-sharing app. You randomly assign users to treatment/control. But treated users share rides with control users, and drivers serve both groups. The treatment "leaks" into the control group, diluting the measured effect. This is interference, and standard A/B testing can't handle it.

Advanced experimentation techniques solve these problems.

## How It Works

### Variance Reduction

High variance means you need more traffic (or longer experiments) to detect real effects. Variance reduction techniques make experiments more sensitive without increasing sample size.

#### CUPED (Controlled-experiment Using Pre-Experiment Data)

CUPED adjusts the outcome variable using pre-experiment data to reduce variance. Take each user's raw outcome $Y$, subtract their predicted "baseline" contribution based on their pre-experiment behavior $X$, centered by subtracting the mean $\mathbb{E}[X]$:

$$\hat{Y}_{\text{CUPED}} = Y - \theta (X - \mathbb{E}[X])$$


where $X$ is a pre-experiment covariate (e.g., the user's metric from the week before the experiment) and $\theta = \text{Cov}(Y, X) / \text{Var}(X)$.

**Why it works**: If a user was highly engaged before the experiment, they'll likely be highly engaged during it regardless of treatment. CUPED removes this "baseline" variance, making the treatment signal easier to detect.

**Variance reduction factor**: $\text{Var}(\hat{Y}_{\text{CUPED}}) = (1 - \rho^2) \cdot \text{Var}(Y)$ where $\rho$ is the correlation between $Y$ and $X$. If $\rho = 0.8$, variance drops by 64% — you need 64% fewer users.

???+ eli5 "🧸 Explain Like I'm 5"
    Some people naturally score higher, and that has nothing to do with your experiment; CUPED removes that predictable part so the real treatment effect can show through. Think of two runners: one always finishes near 12 minutes, the other near 15. If new shoes shave a minute off each, the slow runner at 14 still looks worse than the fast runner at 11 — the shoe benefit is buried by natural ability. CUPED uses each runner's past performance to predict their expected result — then subtracts away that expected portion, leaving only the part that can't be explained by their natural ability. What's left is only the unexplained part — and that's exactly where a true treatment effect lives. If past performance strongly predicts current performance, subtracting it dramatically shrinks the noise in your experiment, meaning you need far fewer users to detect real improvements.

**Implementation steps**:
1. Collect pre-experiment covariates $X$ for all users (e.g., 7-day pre-period engagement).
2. Compute $\theta = \text{Cov}(Y, X) / \text{Var}(X)$ on the control group (to avoid bias).
3. Adjust: $\hat{Y}_{\text{CUPED}} = Y - \theta(X - \bar{X})$ for all users.
4. Run the standard t-test on $\hat{Y}_{\text{CUPED}}$ instead of $Y$.

**Multiple covariates**: Use $X_1, X_2, \ldots, X_k$ (e.g., pre-period engagement, session count, revenue) and fit a multivariate $\boldsymbol{\theta}$ via regression.

```mermaid
graph LR
    A["Outcome Y"] --> D["Adjusted outcome"]
    B["Pre-experiment X"] --> C["θ = Cov(Y,X)/Var(X)"]
    C --> D
    D --> E["Lower variance → faster detection"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

#### Stratification

Instead of computing one overall treatment effect, compute it within strata (subgroups) and average:

$$\hat{\tau}_{\text{strat}} = \sum_s w_s \cdot (\bar{Y}_{s,\text{treat}} - \bar{Y}_{s,\text{control}})$$


where $w_s = n_s / N$ is the stratum weight.

**When to use**: When treatment and control groups have different compositions (by chance, even with randomization). Stratification removes the compositional variance.

**Common strata**: User tenure, device type, geography, activity level.

**Example**: Suppose heavy users have higher engagement. If the treatment group accidentally has more heavy users (by chance), the naive comparison overstates the treatment effect. Stratification computes the effect within each activity level and averages, removing the compositional bias.

???+ eli5 "🧸 Explain Like I'm 5"
    Stratification stops an unlucky mix of groups from distorting a comparison. Picture two classrooms being compared on a test; if one happens to contain more star students by chance, it looks better for reasons unrelated to the teaching method you're testing. Stratification fixes this by comparing within matched groups: split users into buckets (e.g., light, medium, heavy users), measure the treatment effect separately within each bucket, then combine the bucket-level results weighted by how large each bucket is. Each bucket gives you an apples-to-apples comparison — heavy users in treatment vs. heavy users in control — so the final estimate isn't inflated by one group accidentally having more engaged users than the other.

**Interaction with CUPED**: CUPED and stratification are complementary. CUPED removes within-stratum variance using continuous covariates; stratification removes between-stratum variance using categorical covariates. Use both.

### Interference & Network Effects

Standard A/B testing assumes **SUTVA** (Stable Unit Treatment Value Assumption): one user's outcome doesn't depend on another user's treatment. This breaks in two-sided marketplaces, social networks, and shared-resource systems.

**Types of interference:**

| Type | Example | Direction |
|------|---------|-----------|
| Supply-side | Ride-sharing: treated riders compete with control riders for drivers | Dilutes effect |
| Social | Social network: treated users' posts are seen by control users | Dilutes effect |
| Competition | Ads: treated advertisers bid against control advertisers | Can amplify or dilute |
| Spillover | Marketplace: treated sellers attract control buyers | Dilutes effect |

#### Cluster Randomization

Instead of randomizing at the user level, randomize at the **cluster** level (e.g., city, school, device group). All users in a cluster get the same treatment.

$$\hat{\tau} = \frac{1}{K} \sum_{c=1}^{K} (\bar{Y}_{c,\text{treat}} - \bar{Y}_{c,\text{control}})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Cluster randomization moves the coin flip from individuals to entire groups — a city, a school, a device cohort — so everyone in the same cluster gets the same treatment. The formula is the simplest possible: average the treatment effect across all K clusters. Within each cluster c, compute the difference in average outcomes between the treated group and the control group (Ȳ_{c,treat} - Ȳ_{c,control}), then average those per-cluster gaps over K clusters. The key idea is that by putting everyone in San Francisco into the same treatment arm, you eliminate cross-contamination: a treated user can't "leak" the treatment to a control user because they're in different cities. The price: instead of thousands of independent data points (users), you now have K independent data points (clusters). Fewer independent units means more variance and less statistical power — so cluster randomization only works well when you have many clusters.

where $K$ is the number of clusters.

**Tradeoff**: Fewer independent units (clusters instead of users) means more variance. You need many clusters for statistical power. But within each cluster, there's no interference.

**Power calculation**: The effective sample size is $K$ (number of clusters), not $N$ (number of users). If you have 50 cities, your effective sample size is 50, regardless of how many users are in each city.

**Design-based inference**: Instead of modeling the outcome, randomize at the cluster level and use permutation tests or cluster-robust standard errors.

```mermaid
graph TD
    subgraph "City A (Treatment)"
        A1[User 1] --- A2[User 2]
        A2 --- A3[User 3]
    end
    subgraph "City B (Control)"
        B1[User 4] --- B2[User 5]
        B2 --- B3[User 6]
    end
    A1 -.->|"No interference"| B1

linkStyle default stroke:#888,stroke-width:1.5px;
```

#### Switchback Tests

For time-based interference (e.g., supply/demand in marketplaces), alternate treatment and control in time blocks:

```text
Hour 1: Treatment    Hour 2: Control    Hour 3: Treatment    ...
```

**Key assumption**: Carryover effects are small — the effect of treatment in hour 1 doesn't spill into hour 2. If carryover is significant, add buffer periods between switches.

**Example**: Testing a new dispatch algorithm. Run treatment for 2 hours, control for 2 hours, repeat. Measure average metrics per block.

**Analysis**: Use cluster-robust standard errors at the time-block level, or fit a time-series model that accounts for autocorrelation.

**Choosing block length**: Shorter blocks give more independent observations (more power) but more carryover risk. Longer blocks reduce carryover but give fewer observations. Typical: 2-4 hour blocks for ride-sharing, daily blocks for e-commerce.

#### Synthetic Control

When you can't randomize (e.g., a city-level policy change), construct a **synthetic control** — a weighted combination of untreated units that best matches the treated unit's pre-intervention trajectory.

$$\hat{Y}_{\text{counterfactual}} = \sum_{j \in \text{control}} w_j Y_j$$


where weights $w_j$ are chosen to minimize the pre-intervention difference between the treated unit and the synthetic control.

**Example**: A new feature launches in California. Use other states (weighted) to construct a synthetic California that matches California's pre-launch trends. The post-launch difference is the causal effect.

???+ eli5 "🧸 Explain Like I'm 5"
    Synthetic control builds a fake version of what would have happened without your change, then compares it to reality. Suppose you launch a new feature only in California and want its true impact, but you can't run a real control group. You stitch one together from other states — blend Nevada, Oregon, and Arizona using weights **w_j** chosen so their pre-launch history matches California's almost exactly. That mix is your **synthetic control**, a stand-in twin of California. After launch, the real California is compared to this twin. The estimate **Ŷ_counterfactual = Σ w_j Y_j** is your best guess of what California would have done without the feature. If the real state pulls clearly ahead of its synthetic twin, the gap is the genuine effect.

**Validation**: Check that the synthetic control matches the treated unit during the pre-intervention period. If it doesn't, the method is unreliable.

**Inference**: Use placebo tests — pretend each control unit was treated and compute the "effect." If the real effect is large relative to the placebo distribution, it's significant.

### Sequential Testing

The **peeking problem**: if you check your experiment's p-value every day and stop when it's significant, your false positive rate is much higher than 5%. With 20 peeks, the chance of at least one false positive is $1 - (1 - 0.05)^{20} \approx 64\%$.

#### Always-Valid P-Values

Sequential testing methods provide p-values that are valid at *every* peek, not just at the pre-specified end:

**Always-valid inference (AVI)**: Construct a confidence sequence that holds at all times simultaneously:

$$P\left(\tau \in \hat{\tau}_t \pm z_{\alpha/2} \sqrt{\frac{2\sigma^2 \log(1/\alpha)}{N_t}} \cdot \frac{1}{\sqrt{t}} \quad \forall t\right) \geq 1 - \alpha$$


**Sequential probability ratio test (SPRT)**: Compare the likelihood of the data under $H_1$ vs $H_0$. Stop when the likelihood ratio crosses a threshold.

**Mixture SPRT (mSPRT)**: Used by companies like Netflix and Google. Mix the likelihood ratio over a prior on the effect size:

$$\Lambda_t = \int \frac{P(\text{data} \mid \tau)}{P(\text{data} \mid \tau = 0)} d\pi(\tau)$$


When $\Lambda_t > 1/\alpha$, stop and reject $H_0$. This controls the type I error rate regardless of when you peek.

???+ eli5 "🧸 Explain Like I'm 5"
    A p-value you peek at early lies to you — it is only honest if you promised in advance exactly when you'd stop. That is the peeking problem: daily checks inflate the false-positive rate from 5% to ~64% with 20 peeks. The mixture SPRT solves it by tracking a **likelihood ratio Λ_t** that is always valid. The numerator **P(data|τ)** asks how likely the observed data is if there is a real effect of size **τ**; the denominator **P(data|τ=0)** asks how likely under no effect. Rather than guessing one **τ**, the formula integrates over all plausible effect sizes weighted by a prior **π(τ)**: **Λ_t = ∫ P(data|τ)/P(data|τ=0) dπ(τ)**. As data accumulates, **Λ_t** climbs if a real effect exists. You stop and reject the null only when **Λ_t > 1/α** — at that threshold the evidence is so strong that no matter how many peeks you took, the false-positive rate stays pinned at **α**.

```mermaid
graph TD
    A["Day 1: p = 0.23"] --> B["Day 3: p = 0.08"]
    B --> C["Day 5: p = 0.03"]
    C --> D{"Standard test: would declare significance"}
    D --> E["But you peeked! False positive rate ≈ 64%"]
    C --> F{"Sequential test: always-valid p-value = 0.12"}
    F --> G["Not significant — keep running"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Practical guidance**: Use sequential testing if you plan to check results before the experiment ends. Pre-commit to a maximum duration and a peeking schedule (e.g., daily). Use always-valid p-values to control false positives at every peek.

### Interleaving for Ranking

Traditional A/B testing splits users into groups and shows each group a different ranking. Interleaving shows *both* rankings to *every* user and measures which one wins more often.

**Team Draft Interleaving**: Two ranking algorithms are merged into one list. When a user clicks, credit goes to the algorithm that placed that item. The algorithm with more credits wins.

**How it works**:
1. Algorithm A and B each produce a ranked list.
2. Merge them: randomly pick which list goes first, then alternate, skipping duplicates.
3. User clicks on items. Credit the algorithm that contributed each clicked item.
4. Winner = algorithm with more credits.

**Advantages over A/B testing**:
- Every user sees both rankings, so you don't need to split traffic
- Each user is their own control, eliminating user-level variance
- Detects differences with 10-100x fewer users than A/B tests

**Limitations**:
- Only measures relative preference, not absolute metrics
- Can't measure engagement, revenue, or satisfaction — only click preference
- Doesn't account for position effects (the merged list may favor one algorithm)
- Doesn't work for comparing more than two algorithms

**When to use**: Quick head-to-head comparisons of two ranking algorithms. Use A/B testing for the final decision on business metrics.

### Long-Term Effects

Short experiments capture immediate effects but miss long-term behavior changes. A new recommendation model might boost clicks in the first week but lead to user fatigue by week 4.

#### Long-Term Holdouts

Reserve a small percentage (1-5%) of users as a **holdout** — they never get the new model. Compare their long-term metrics against the treatment group over months.

**Cost**: The holdout group doesn't benefit from the improvement. This is a real cost that must be weighed against the information gained.

**Design**: Use a consistent hash (user ID % 100) to ensure the same users stay in the holdout. Don't re-randomize — you need consistency for long-term measurement.

**What to measure**: Primary business metrics (retention, LTV, engagement) over 30, 60, 90 days. Also track novelty effects — does the initial boost decay over time?

#### Surrogate Metrics

If the long-term metric (e.g., 90-day retention) takes too long to observe, use **surrogate metrics** — short-term metrics that predict long-term outcomes.

**Calibration**: Run a historical analysis to find short-term metrics that correlate with long-term outcomes:
- Day-1 engagement → 30-day retention ($\rho = 0.7$)
- Session frequency in week 1 → 90-day LTV ($\rho = 0.6$)
- Search success rate → 60-day retention ($\rho = 0.5$)

**Validation**: Run short-term experiments on the surrogate, then validate with long-term holdouts periodically. If the surrogate stops predicting the long-term metric, recalibrate.

**Surrogate metric selection criteria**:
1. Measurable quickly (within days, not weeks)
2. Correlated with the long-term metric ($\rho > 0.5$)
3. Causally affected by the experiment (not just correlated)
4. Not gameable (a metric that can be inflated without real improvement)

## Interview Angle

**What interviewers ask:**

1. "Test a new ETA model in a ride-sharing app." — This is a two-sided marketplace problem. Riders and drivers interact — changing ETAs for treatment riders affects driver availability for control riders. Solutions: (a) cluster randomization by city — no within-city interference but fewer independent units; (b) switchback tests — alternate treatment and control in time blocks; (c) geographic randomization with buffer zones. Measure both rider-side (booking rate, satisfaction) and driver-side (utilization, earnings) metrics.

2. "Your metric moved on day 2 — ship it?" — Almost certainly not. With daily metric checks, day-2 movements are usually noise. The multiple testing problem inflates false positives. Solutions: (a) pre-commit to a sample size and don't peek; (b) use sequential testing with always-valid p-values; (c) at minimum, wait for the pre-specified experiment duration. The rule: decide the analysis plan before the experiment starts.

3. "How do you detect a 1% engagement lift when your daily metric variance is huge?" — Variance reduction. Use CUPED to adjust for pre-experiment engagement (often reduces variance by 50%+). Stratify by user segment. Use a paired design where each user is their own control (e.g., interleaving for ranking). If the effect is still too small, increase the experiment duration or use a more sensitive metric.

4. "How do you test a feature that affects the whole marketplace (e.g., pricing)?" — Cluster randomization by geography (city, country) or time (switchback). Geographic randomization is cleaner but requires many clusters for power. Switchback tests are more powerful but risk carryover effects. For pricing specifically, you also need to account for cross-border effects (users traveling between cities).

5. "How do you measure long-term effects of a recommendation model?" — Long-term holdouts: reserve 1-5% of users who never get the new model. Compare 90-day metrics. Use surrogate metrics for faster iteration (day-1 engagement predicts 30-day retention). Validate surrogates against holdouts periodically. The cost of the holdout group not receiving the improvement must be weighed against the information gained.

6. "What is CUPED and why does it work?" — CUPED adjusts the outcome variable using pre-experiment data: $\hat{Y} = Y - \theta(X - \mathbb{E}[X])$. It works because pre-experiment behavior is correlated with in-experiment behavior. By subtracting the predictable component, you remove variance that has nothing to do with the treatment. The result: the same experiment detects smaller effects, or you need fewer users to detect the same effect.

**What they look for:**

- Understanding of the peeking problem and why it inflates false positives
- Knowledge of interference in two-sided marketplaces and how to handle it
- Awareness of variance reduction techniques and when to apply them
- Practical judgment about when to ship and when to wait

## Common Mistakes & Misconceptions

- **Peeking at p-values and stopping early**: Checking daily and stopping when $p < 0.05$ gives a false positive rate far above 5%. Use sequential testing or pre-commit to a fixed duration.
- **Ignoring interference in marketplaces**: If treatment riders affect control riders (through driver supply), your measured effect is biased. Cluster randomization or switchback tests are necessary.
- **Using too many metrics without correction**: Testing 20 metrics at $\alpha = 0.05$ gives an expected 1 false positive per experiment. Use Bonferroni correction, false discovery rate control, or pre-specify a primary metric.
- **Confusing statistical significance with practical significance**: A 0.1% engagement lift with $p < 0.01$ might not be worth the engineering cost to maintain the feature. Always consider effect size, not just p-values.
- **Not validating surrogate metrics**: If you use day-1 engagement as a surrogate for 90-day retention, validate that the relationship holds periodically. Surrogates can become stale as user behavior changes.
- **Running too many experiments simultaneously**: If experiments interact (e.g., two recommendation models that share candidates), running them simultaneously confounds results. Use experiment layers or orthogonalization.

### When to Use Which Technique

| Problem | Technique | Tradeoff |
|---------|----------|----------|
| High metric variance | CUPED | Need pre-experiment data; reduces variance 30-60% |
| Compositional imbalance | Stratification | Minimal cost; requires categorical strata |
| User interference | Cluster randomization | Fewer independent units = less power |
| Time-based interference | Switchback | Carryover risk; need buffer periods |
| Can't randomize | Synthetic control | Requires good pre-intervention fit |
| Want to peek at results | Sequential testing (mSPRT) | Slightly wider confidence intervals |
| Quick ranking comparison | Interleaving | Only measures click preference, not business metrics |
| Long-term effects | Holdouts + surrogates | Real cost of holdout group not receiving improvement |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the peeking problem and how does sequential testing solve it?", "options": ["Peeking makes experiments run longer; sequential testing speeds them up", "Checking p-values repeatedly inflates the false positive rate; sequential testing (mSPRT) provides always-valid p-values that control type I error at every peek", "Peeking wastes compute resources; sequential testing caches intermediate results", "There is no peeking problem — checking daily is fine"], "correct": 1, "explanation": "With 20 daily peeks at p < 0.05, the chance of at least one false positive is ~64%. Sequential testing methods like mSPRT provide p-values that are valid at every time step, so you can check as often as you want without inflating false positives."}, {"question": "Why does CUPED reduce variance in experiments?", "options": ["It increases the sample size by reusing pre-experiment data", "It removes predictable variance from the outcome by adjusting for pre-experiment covariates, making the treatment signal easier to detect", "It filters out noisy users from the experiment", "It normalizes the outcome variable to have zero mean"], "correct": 1, "explanation": "CUPED adjusts Y by subtracting θ·(X - E[X]) where X is a pre-experiment covariate correlated with Y. This removes variance that has nothing to do with the treatment. If ρ = 0.8 between Y and X, variance drops by 64%, meaning you need 64% fewer users."}, {"question": "In a two-sided marketplace, why can’t you use standard user-level randomization?", "options": ["Because users don’’t like being in control groups", "Because treated users interact with control users (e.g., competing for drivers), violating SUTVA and biasing the treatment effect estimate", "Because the sample size is too small", "Because marketplace experiments require FDA approval"], "correct": 1, "explanation": "In ride-sharing, treated riders compete with control riders for drivers. This interference violates SUTVA (one user’’s outcome depends on another’’s treatment). Solutions: cluster randomization by city (no within-cluster interference) or switchback tests (alternate in time blocks)."}, {"question": "What is interleaving and when should you use it?", "options": ["A way to combine multiple models into one ensemble", "A technique where both rankings are shown to every user and credit is assigned based on clicks — useful for quick head-to-head ranking comparisons", "A method for splitting traffic between treatment and control", "A way to interleave experiments with production traffic"], "correct": 1, "explanation": "In interleaving (team draft), two ranking algorithms are merged into one list. Users see both rankings simultaneously, and click credit goes to the algorithm that placed each item. It detects ranking differences with 10-100x fewer users than A/B tests, but only measures click preference, not business metrics."}, {"question": "How do you measure long-term effects of a model change?", "options": ["Run a longer A/B test with the same randomization", "Reserve a long-term holdout (1-5% of users who never get the new model) and compare 90-day metrics, using surrogate metrics for faster iteration", "Use the model’’s training loss as a proxy for long-term performance", "Ask users for feedback via surveys"], "correct": 1, "explanation": "Long-term holdouts are the gold standard: a small group never receives the improvement, and you compare long-term metrics (retention, LTV) over months. Surrogate metrics (day-1 engagement predicting 30-day retention) enable faster iteration between holdout checks."}]'></div>

<div class="flashcard-deck" data-deck-id="advanced-experimentation" data-cards='[
  {"front": "What is the peeking problem and how does sequential testing solve it?", "back": "Checking p-values repeatedly inflates the false positive rate; sequential testing (mSPRT) provides always-valid p-values at every peek."},
  {"front": "Why does CUPED reduce variance in experiments?", "back": "It removes predictable variance from the outcome by adjusting for pre-experiment covariates correlated with the outcome variable."},
  {"front": "In a two-sided marketplace, why can&#39;t you use standard user-level randomization?", "back": "Treated users interact with control users (competing for drivers, etc.), violating SUTVA. Use cluster randomization or switchback tests."},
  {"front": "What is interleaving for ranking evaluation?", "back": "Both rankings are merged into one list shown to every user; click credit goes to the algorithm that placed each item. 10-100x more sensitive than A/B tests."},
  {"front": "How do you measure long-term effects of a model change?", "back": "Use long-term holdouts (1-5% of users who never get the new model) and compare 90-day metrics, with surrogate metrics for faster iteration."},
  {"front": "What is synthetic control and when should you use it?", "back": "A weighted combination of untreated units matching the treated unit&#39;s pre-intervention trajectory. Used when randomization is impossible, like city-level policy changes."}
]'></div>

