---
title: "Causal Inference Fundamentals"
tags:
  - ml-fundamentals
  - causal-inference
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Causal Inference Fundamentals

## Causal vs Correlation

```mermaid
flowchart LR
    subgraph Observed["Observed Data"]
        X["Feature X"] --> Y["Outcome Y"]
        C["Confounder C"] --> X
        C --> Y
    end
    subgraph Causal["What We Want"]
        X2["Intervention X"] --> Y2["Outcome Y"]
    end
    Observed -- "Confounded" --> Causal

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Correlation doesn't imply causation — and in ML systems, confusing the two leads to wrong decisions. If users who use feature X churn less, should you push X to everyone? Not necessarily — maybe the same users who enjoy feature X are also inherently more engaged, and would churn less regardless of whether X exists. The feature didn't *cause* retention; some hidden third factor (genuine engagement) caused both. **Causal inference** is the toolkit for distinguishing "X and Y happen together" from "X actually causes Y." The gold standard is a randomized controlled experiment (A/B test). When you can't run one, methods like **difference-in-differences** (compare before vs. after in treated vs. untreated groups) or **matching** (find users similar in every way except the treatment) let you estimate causal effects from historical data — but only if your assumptions hold.

## Intuition

Imagine you observe that users who complete onboarding retain better. The naive conclusion: push onboarding harder. But maybe users who complete onboarding are inherently more engaged — they would have retained even without onboarding. The onboarding didn't *cause* retention; a confounder (inherent engagement) caused both.

Causal inference is about answering "what would happen if I changed X?" rather than "what do I observe when X happens to be Y?" The first question is about intervention; the second is about association. They give different answers when confounders exist.

## How It Works

### Correlation vs. Causation: ML Examples

| Observation | Correlation says | Causation asks |
|------------|-----------------|---------------|
| Users who use feature X churn less | "Push feature X!" | "Does using X *cause* lower churn?" |
| Ads shown on weekends convert more | "Spend more on weekends!" | "Would shifting budget to weekends *cause* more conversions?" |
| Longer session time correlates with purchases | "Maximize session time!" | "Does forcing longer sessions *cause* purchases?" |

The correlation might be driven by confounders (self-selection, seasonality, user intent). Causal inference disentangles the true effect.

### Potential Outcomes Framework

For each unit $i$ (user, customer, etc.), define two potential outcomes:

- $Y_i(1)$: outcome if unit $i$ receives treatment
- $Y_i(0)$: outcome if unit $i$ does not receive treatment

The **individual treatment effect** is $\tau_i = Y_i(1) - Y_i(0)$.

**Fundamental problem of causal inference**: For any unit, you observe only one potential outcome. If user A got the treatment, you see $Y_A(1)$ but never $Y_A(0)$. The missing counterfactual is unobservable.

**Estimands:**

- **Average Treatment Effect (ATE)**: $\tau = \mathbb{E}[Y(1) - Y(0)]$ — the average effect across the whole population.
- **Average Treatment Effect on the Treated (ATT)**: $\tau_T = \mathbb{E}[Y(1) - Y(0) \mid T = 1]$ — the average effect for those who actually received treatment.

```mermaid
graph TD
    A["User i"] --> B{"Treatment?"}
    B -->|"Yes (T=1)"| C["Observe Y_i(1)"]
    B -->|"No (T=0)"| D["Observe Y_i(0)"]
    C --> E["Missing: Y_i(0)"]
    D --> F["Missing: Y_i(1)"]
    E --> G["τ_i = Y_i(1) - Y_i(0) is unknowable for one person"]
    F --> G
    G --> H["But we can estimate E[τ] across a population"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Observational Methods

When you can't run a randomized experiment, you use observational methods to estimate causal effects.

#### Propensity Score Methods

The **propensity score** $e(x) = P(T = 1 \mid X = x)$ is the probability of receiving treatment given covariates $x$.

**Key theorem (Rosenbaum & Rubin)**: If treatment assignment is independent of potential outcomes given covariates (ignorability), then it's also independent given the propensity score alone. This means you can balance on a single number instead of many covariates.

**Propensity score matching**: For each treated unit, find a control unit with a similar propensity score. Compare outcomes between matched pairs.

**Inverse Propensity Weighting (IPW)**: Re-weight observations to create a "pseudo-population" where treatment is independent of covariates:

$$\hat{\tau}_{\text{IPW}} = \frac{1}{N} \sum_{i=1}^{N} \left[\frac{T_i Y_i}{e(X_i)} - \frac{(1 - T_i) Y_i}{1 - e(X_i)}\right]$$

<!-- eli5-skip: explained in prose above -->

Treated units are weighted by $1/e(x)$ and control units by $1/(1 - e(x))$. Units with extreme propensity scores get very high weights, which can cause high variance. **Clipping** the propensity scores (e.g., to [0.01, 0.99]) stabilizes the estimate.

???+ eli5 "🧸 Explain Like I'm 5"
    The danger is that a few unusual students get absurdly large influence. Suppose a charity tutors only a handful of kids; those rare cases receive an enormous weight **1/e(Xᵢ)** in the formula — as if one shy student's opinion counted as much as the whole choir — which makes the estimate jumpy. **Clipping** the propensity score to a narrow range stops any single student from shouting down everyone else, so the final estimate stays stable.

#### Difference-in-Differences (DiD)

DiD compares the change in outcomes over time between a treatment group and a control group:

$$\hat{\tau}_{\text{DiD}} = (\bar{Y}_{\text{treat, post}} - \bar{Y}_{\text{treat, pre}}) - (\bar{Y}_{\text{control, post}} - \bar{Y}_{\text{control, pre}})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The trick is to cancel out what would have happened anyway. Picture two neighborhoods whose house prices both climb 5% a year; one then gets a park and jumps 10%, so the extra 5% is the park's causal effect. The formula **(treated_post − treated_pre) − (control_post − control_pre)** subtracts the control's trend to strip out the shared background rise, leaving only the park's true impact. If the neighborhoods were already drifting apart, that subtraction is wrong — which is exactly why the parallel-trends assumption matters.

**Key assumption**: parallel trends — in the absence of treatment, the treatment and control groups would have followed the same trend over time.

```mermaid
graph LR
    subgraph "Before Treatment"
        A["Treatment group: Y = 100"] --- B["Control group: Y = 90"]
    end
    subgraph "After Treatment"
        C["Treatment group: Y = 130"] --- D["Control group: Y = 105"]
    end
    E["Treatment effect = (130-100) - (105-90) = 30 - 15 = 15"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**When to use DiD**: Policy changes, platform rollouts, marketing campaigns where you have before/after data and a natural control group.

#### Instrumental Variables (IV)

An **instrument** $Z$ is a variable that:
1. **Relevance**: $Z$ affects treatment $T$ ($\text{Cov}(Z, T) \neq 0$)
2. **Exclusion restriction**: $Z$ affects outcome $Y$ only through $T$ (not directly)

**Two-stage least squares (2SLS)**:
1. First stage: Regress $T$ on $Z$ to get predicted treatment $\hat{T}$.
2. Second stage: Regress $Y$ on $\hat{T}$ to get the causal effect.

$$\hat{\tau}_{\text{IV}} = \frac{\text{Cov}(Z, Y)}{\text{Cov}(Z, T)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The idea is to use a nudge that changes the cause but not the outcome directly. You want to know whether a taller basketball hoop causes more baskets, yet stronger players tend to pick taller hoops. Distance to the nearest gym is your **instrument Z**: it nudges which hoop height someone practices on through **Cov(Z, T)**, but doesn't affect shooting skill itself. Dividing the change in shooting **Cov(Z, Y)** by the change in hoop height **Cov(Z, T)** cancels the player-strength confound and isolates the pure causal effect.

**Classic example**: Estimating the effect of education on earnings. Education is endogenous (motivated people get more education and earn more). An instrument: distance to college (affects education but doesn't directly affect earnings).

**In ML**: If you want to estimate the effect of a recommendation on purchase, but the recommendation is endogenous (the model recommends items users are likely to buy), you can use a randomization seed or server-side randomness as an instrument.

#### Regression Discontinuity (RD)

When treatment is assigned based on a threshold on a continuous variable (a "running variable"), units just above and just below the threshold are similar — the only difference is treatment.

$$\hat{\tau}_{\text{RD}} = \lim_{x \to c^+} \mathbb{E}[Y \mid X = x] - \lim_{x \to c^-} \mathbb{E}[Y \mid X = x]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The strategy is to compare nearly identical people who were treated differently by a hair. A school admits every student scoring at least 90; a child who scored 90 and one who scored 89 are essentially the same, yet only the 90-scorer got in. Regression discontinuity compares outcomes right around the cutoff **c**, because students just above and below are almost twins. The jump **E[Y|X=c⁺] − E[Y|X=c⁻]** is therefore close to the true causal effect of admission.

**Examples**: Users with credit score $\geq 700$ get a loan offer. Students with test score $\geq 90$ get into a program. Compare outcomes just above vs. just below the cutoff.

### DAGs: Confounders, Colliders, Mediators

Directed acyclic graphs (DAGs) formalize causal relationships and identify which variables to adjust for.

```mermaid
graph TD
    subgraph "Confounder — must adjust"
        C1["Confounder Z"] --> C2["Treatment T"]
        C1 --> C3["Outcome Y"]
    end

    subgraph "Collider — do NOT adjust"
        D1["Treatment T"] --> D2["Collider Z"]
        D3["Outcome Y"] --> D2
    end

    subgraph "Mediator — path-specific"
        E1["Treatment T"] --> E2["Mediator M"]
        E2 --> E3["Outcome Y"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Confounder** ($Z \rightarrow T$, $Z \rightarrow Y$): A common cause of treatment and outcome. Must be adjusted for, or the estimate is biased. Example: user engagement causes both feature usage and retention.

**Collider** ($T \rightarrow Z$, $Y \rightarrow Z$): A common *effect* of treatment and outcome. Adjusting for a collider *opens* a spurious path and introduces bias. Example: both ad spend and product quality affect revenue. Conditioning on high revenue and looking at ad spend gives a misleading association.

**Mediator** ($T \rightarrow M \rightarrow Y$): A variable on the causal path from treatment to outcome. Adjusting for it blocks the causal effect you're trying to measure. Example: education → skills → earnings. Adjusting for skills removes the effect of education that works through skills.

**Backdoor criterion**: A set of variables $S$ satisfies the backdoor criterion if:
1. No variable in $S$ is a descendant of $T$
2. $S$ blocks every path between $T$ and $Y$ that has an arrow into $T$

If the backdoor criterion is satisfied, the causal effect is identifiable:

$$P(Y \mid \text{do}(T)) = \sum_s P(Y \mid T, S = s) P(S = s)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The goal is to answer 'what if everyone took the medicine?' **do(T)** — despite sicker people being more likely to choose it, which is a confounder **S**. The backdoor formula averages over every level of **S**, comparing, for people with the same health status **s**, the difference between treated and untreated. By stripping out that confounding, what remains is the true causal effect rather than mere association.

This formula adjusts for confounders by conditioning on the backdoor set $S$.

### Where Causal Inference Shows Up in ML

**Selection bias**: Training data is often selected non-randomly. A churn model trained on users who saw a retention campaign has selection bias — the treatment affected which users appear in the data.

**Feedback loops**: A recommendation model trained on its own past recommendations has confounded data. The model recommended items based on features, users clicked based on recommendations, and the new model learns from this biased signal. This is why off-policy evaluation and exploration matter (see [Bandits & Exploration](../../ml-system-design/recommendation-systems/bandits-and-exploration.md)).

**Marketing attribution**: Did the ad cause the conversion, or would the user have converted anyway? Last-click attribution (crediting the last ad the user saw) over-credits bottom-of-funnel ads. Incrementality testing (randomized holdouts) gives the true causal effect.

## Code Implementation

### Propensity Score Weighting

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

def generate_synthetic_data(n=5000, seed=42):
    """Generate synthetic data with a known treatment effect and confounders."""
    np.random.seed(seed)

    # Confounders
    age = np.random.normal(40, 10, n)
    engagement = np.random.normal(50, 15, n)

    # Treatment assignment depends on confounders (non-random)
    logit_p = -2 + 0.03 * age + 0.02 * engagement + np.random.normal(0, 0.5, n)
    prob_treatment = 1 / (1 + np.exp(-logit_p))
    treatment = (np.random.random(n) < prob_treatment).astype(int)

    # Outcome depends on treatment AND confounders
    true_effect = 5.0  # Known causal effect
    outcome = (
        20
        + true_effect * treatment
        + 0.3 * age
        + 0.5 * engagement
        + np.random.normal(0, 5, n)
    )

    return age, engagement, treatment, outcome, true_effect


def estimate_ate_ipw(age, engagement, treatment, outcome):
    """Estimate ATE using Inverse Propensity Weighting."""
    X = np.column_stack([age, engagement])

    # Step 1: Estimate propensity scores
    ps_model = LogisticRegression(max_iter=1000)
    ps_model.fit(X, treatment)
    propensity = ps_model.predict_proba(X)[:, 1]

    # Clip propensity to avoid extreme weights
    propensity = np.clip(propensity, 0.01, 0.99)

    # Step 2: IPW estimator
    weight_treated = treatment / propensity
    weight_control = (1 - treatment) / (1 - propensity)

    ate_ipw = np.mean(weight_treated * outcome) - np.mean(weight_control * outcome)

    return ate_ipw, propensity


def estimate_ate_naive(treatment, outcome):
    """Naive estimate (biased by confounders)."""
    return np.mean(outcome[treatment == 1]) - np.mean(outcome[treatment == 0])


def estimate_ate_regression(age, engagement, treatment, outcome):
    """Estimate ATE by regressing outcome on treatment + confounders."""
    X = np.column_stack([treatment, age, engagement])
    X_with_intercept = np.column_stack([np.ones(len(X)), X])
    beta = np.linalg.lstsq(X_with_intercept, outcome, rcond=None)[0]
    return beta[1]  # Coefficient on treatment


# Run
age, eng, treat, y, true_eff = generate_synthetic_data()

naive = estimate_ate_naive(treat, y)
ipw, prop = estimate_ate_ipw(age, eng, treat, y)
regression = estimate_ate_regression(age, eng, treat, y)

print(f"True treatment effect:  {true_eff:.2f}")
print(f"Naive estimate:         {naive:.2f} (biased)")
print(f"IPW estimate:           {ipw:.2f}")
print(f"Regression estimate:    {regression:.2f}")
print(f"\nPropensity score range: [{prop.min():.3f}, {prop.max():.3f}]")
print(f"Treatment rate: {treat.mean():.2%}")
```

## Interview Angle

**What interviewers ask:**

1. "Users who use feature X churn less — should we push feature X?" — Not necessarily. This is a classic confounding problem. Heavy users both engage with more features and churn less. To know if feature X *causes* lower churn, you need to either (a) run an A/B test that randomizes access to feature X, (b) use an observational method like propensity score matching to control for confounders, or (c) find an instrument. The naive correlation is not actionable.

2. "Explain instrumental variables in two minutes." — An instrument is a variable that affects the treatment but doesn't directly affect the outcome except through the treatment. Classic example: you want to know if education causes higher earnings, but motivated people get both more education and higher earnings. Distance to college is an instrument — it affects education (people near colleges are more likely to attend) but doesn't directly affect earnings. The IV estimate is: effect = (change in earnings from instrument) / (change in education from instrument).

3. "What's the difference between a confounder and a collider?" — A confounder is a common cause of treatment and outcome (e.g., engagement causes both feature usage and retention). You must adjust for it. A collider is a common effect of treatment and outcome (e.g., both ad spend and product quality cause high revenue). You must NOT adjust for it — conditioning on a collider opens a spurious path. The mnemonic: confounders bias your estimate if ignored; colliders bias your estimate if adjusted for.

4. "When would you use difference-in-differences?" — When you have a natural experiment: a treatment group and a control group, with before/after data for both. The key assumption is parallel trends — the groups would have followed the same trajectory without the treatment. DiD is common for policy evaluations (did a new feature change engagement?), marketing campaigns (did a promotion increase sales?), and platform changes (did an algorithm update affect creator earnings?).

5. "What is the backdoor criterion?" — It tells you which variables to adjust for to get a valid causal estimate. A set of variables satisfies the backdoor criterion if (a) none are descendants of the treatment, and (b) they block all non-causal paths between treatment and outcome. In practice: adjust for common causes of treatment and outcome, but not for mediators (on the causal path) or colliders (common effects).

6. "How does propensity score matching work?" — Estimate the probability of treatment given covariates (the propensity score) using a logistic regression or similar model. Match each treated unit to a control unit with a similar propensity score. The matched pairs are "as good as randomized" — they have similar covariate distributions but different treatments. Compare outcomes within pairs to estimate the causal effect.

**What they look for:**

- Can you articulate why correlation isn't causation with a concrete ML example?
- Do you understand when to use which observational method?
- Can you draw a DAG and identify confounders vs. colliders?
- Do you know the assumptions behind each method (ignorability, parallel trends, exclusion restriction)?

## Common Mistakes & Misconceptions

- **Adjusting for colliders**: If you condition on a common effect of treatment and outcome, you introduce bias. Classic example: studying the effect of skill on job performance, conditioned on getting hired. Both skill and performance affect hiring. Among the hired, the correlation between skill and performance is artificially attenuated.
- **Assuming propensity scores solve everything**: Propensity score methods require **unconfoundedness** — no unmeasured confounders. If there's an unmeasured variable that affects both treatment and outcome, propensity scores won't save you. This is the fundamental limitation of observational causal inference.
- **Using IPW with extreme propensity scores**: When $e(x)$ is close to 0 or 1, the weights $1/e(x)$ or $1/(1-e(x))$ explode. Always clip propensity scores and check the weight distribution.
- **Forgetting the parallel trends assumption in DiD**: DiD only works if the treatment and control groups would have followed the same trend without treatment. Check this by examining pre-treatment trends — they should be parallel.
- **Confusing the ATE with the ATT**: The ATE is the average effect for everyone. The ATT is the average effect for the treated. They can differ if the treatment effect varies across subgroups and the treated population is different from the overall population.

### Method Selection Guide

| Scenario | Best Method | Why |
|----------|------------|-----|
| Randomized experiment available | A/B test | Gold standard, no assumptions needed |
| Observational data, many covariates | Propensity score (IPW or matching) | Balances on a single score |
| Before/after policy change + control group | Difference-in-differences | Controls for time trends |
| Treatment is endogenous, valid instrument exists | Instrumental variables | Handles unmeasured confounders |
| Treatment assigned by threshold | Regression discontinuity | Natural experiment at the cutoff |
| No control group, aggregate data | Synthetic control | Constructs a counterfactual from weighted controls |

### Sensitivity Analysis

No observational method is guaranteed to be unbiased. **Sensitivity analysis** asks: "how strong would an unmeasured confounder need to be to explain away my result?"

**Rosenbaum bounds**: For propensity score matching, compute the odds ratio $\Gamma$ such that an unmeasured confounder with that strength would make the result insignificant. If $\Gamma = 3$, you'd need an unmeasured confounder that triples the odds of treatment to explain the result. If $\Gamma = 1.1$, the result is fragile.

**E-values**: The minimum strength of association (on the risk ratio scale) that an unmeasured confounder would need with both treatment and outcome to explain the observed effect. Larger E-values mean more robust results.

## Connections

- **[Uplift Modeling](uplift-modeling.md)** — Uses causal inference to predict *individual* treatment effects, enabling targeted interventions (e.g., which users to send a retention offer to).
- **[Bandits & Exploration](../../ml-system-design/recommendation-systems/bandits-and-exploration.md)** — Off-policy evaluation (IPS, doubly robust) comes from the propensity score framework. Exploration creates the variation needed for causal identification.
- **[A/B Testing](../../ml-system-design/model-serving/ab-testing.md)** — Randomized experiments are the gold standard for causal inference. Observational methods are what you use when experiments aren't possible.
- **[Advanced Experimentation](../../ml-system-design/framework/advanced-experimentation.md)** — Variance reduction (CUPED), sequential testing, and interference are extensions of the experimental framework.
- **[Bias and Fairness](../../genai/guardrails-safety/bias-fairness.md)** — Causal reasoning is central to fairness: is a protected attribute causing different outcomes, or is it mediated through legitimate factors?

## Where to go next

- Continue your journey with [Uplift Modeling](uplift-modeling.md)
- Explore [A/B Testing at Scale](../../ml-system-design/model-serving/ab-testing.md)
- See [Causal Reasoning in ML](../../ml-system-design/framework/evaluation-and-experimentation.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental problem of causal inference?", "options": ["We can never have enough data to estimate causal effects", "For any individual, we observe only one of the two potential outcomes (treated or control), never both", "Randomized experiments are too expensive to run", "Observational data is always biased"], "correct": 1, "explanation": "The fundamental problem is that for each unit, we observe Y_i(1) or Y_i(0), but never both. The individual treatment effect τ_i = Y_i(1) - Y_i(0) is unknowable for one person. We can only estimate average effects across populations."}, {"question": "What is a collider in a DAG, and should you adjust for it?", "options": ["A common cause of treatment and outcome — yes, you must adjust for it", "A common effect of treatment and outcome — no, adjusting for it opens a spurious path and introduces bias", "A variable on the causal path from treatment to outcome — yes, adjusting blocks the effect", "An instrument that affects treatment but not outcome — yes, use it for identification"], "correct": 1, "explanation": "A collider is a common effect of both treatment and outcome (e.g., both ad spend and product quality affect revenue). Conditioning on a collider (e.g., looking only at high-revenue products) opens a backdoor path and creates a spurious association between treatment and outcome."}, {"question": "What are the two key assumptions for an instrumental variable?", "options": ["It must be correlated with the outcome and uncorrelated with the treatment", "It must be relevant (affects treatment) and satisfy the exclusion restriction (affects outcome only through treatment)", "It must be randomized and have a large sample size", "It must be binary and measured without error"], "correct": 1, "explanation": "An instrument Z must (1) be relevant — correlated with treatment T, so Cov(Z,T) ≠ 0 — and (2) satisfy the exclusion restriction — affect outcome Y only through T, not directly. The IV estimate is Cov(Z,Y)/Cov(Z,T)."}, {"question": "Why might the naive estimate (mean difference between treated and control) be biased?", "options": ["Because the sample size is too small", "Because treatment assignment is not random — treated and control groups may differ in confounders that affect the outcome", "Because the outcome variable is measured with noise", "Because the treatment effect is always zero in observational data"], "correct": 1, "explanation": "When treatment is not randomized, treated and control groups may differ systematically. If a confounder (e.g., user engagement) affects both treatment assignment and outcome, the naive comparison captures the confounder’’’s effect along with the true treatment effect."}, {"question": "What assumption does difference-in-differences require?", "options": ["Treatment and control groups have the same baseline outcomes", "In the absence of treatment, treatment and control groups would have followed the same trend over time (parallel trends)", "The treatment effect is constant across all units", "The instrument is valid"], "correct": 1, "explanation": "DiD compares changes over time between groups. The parallel trends assumption says that without the treatment, both groups would have changed by the same amount. This is the key identifying assumption — if trends diverge before treatment, DiD is invalid."}]'></div>

<div class="flashcard-deck" data-deck-id="causal-inference-fundamentals" data-cards='[
  {"front": "What is the fundamental problem of causal inference?", "back": "For any individual, you observe only one of the two potential outcomes (treated or control), never both. The individual treatment effect is unknowable for one person, so we can only estimate average effects across populations."},
  {"front": "What is a confounder and why must you adjust for it?", "back": "A confounder is a common cause of both treatment and outcome. If ignored, it creates a spurious association between treatment and outcome. For example, user engagement causes both feature usage and retention, making it look like the feature causes retention."},
  {"front": "What is a collider and why should you NOT adjust for it?", "back": "A collider is a common effect of both treatment and outcome. Conditioning on a collider opens a spurious path and introduces bias. For example, both ad spend and product quality affect revenue. Looking only at high-revenue observations creates a false association between ad spend and product quality."},
  {"front": "How does difference-in-differences estimate causal effects?", "back": "DiD compares the change in outcomes over time between a treatment group and a control group. The formula subtracts the control trend from the treatment trend, isolating the causal effect. It assumes parallel trends: without treatment, both groups would have followed the same trajectory."},
  {"front": "What are the two key assumptions for an instrumental variable?", "back": "An instrument must be relevant (correlated with the treatment) and satisfy the exclusion restriction (affects the outcome only through the treatment). Distance to college is a classic instrument for estimating the effect of education on earnings."},
  {"front": "When would you use regression discontinuity?", "back": "When treatment is assigned based on a threshold on a continuous variable, such as credit score of 700 for a loan offer or test score of 90 for admission. Units just above and below the threshold are nearly identical, so comparing them estimates the causal effect."},
  {"front": "What is the backdoor criterion?", "back": "A set of variables satisfies the backdoor criterion if none are descendants of the treatment and they block all non-causal paths between treatment and outcome. Adjusting for this set makes the causal effect identifiable from observational data."}
]'></div>


