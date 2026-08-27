---
title: Hypothesis Testing
tags:
  - math-foundations
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Hypothesis Testing

## TL;DR

Hypothesis testing answers: "Could this result have happened by chance, or is there a real effect here?" You start with a **null hypothesis** — the boring assumption that nothing interesting is happening (e.g., "this new drug does nothing"). Then you collect data. The **p-value** is the probability of getting results at least this extreme if the null hypothesis were true. A p-value of 0.03 means: if the drug really did nothing, you would only see results this extreme or more extreme 3% of the time — unlikely enough to suspect the drug actually works. **Critical mistake**: a low p-value does NOT prove the effect is real or large. It only says the data would be surprising under the boring assumption.

## Foundational Intuition & Formal Theory

=== "Intuition"

    !!! tip "Hypothesis Testing as a Legal Trial"
        Think of hypothesis testing like a courtroom. The null hypothesis $H_0$ is "innocent until proven guilty." The data is the evidence. The $p$-value measures how surprising the evidence would be *if the defendant were actually innocent*. A small $p$-value means "this evidence would be very unlikely under innocence," giving us reason to reject $H_0$. But — and this is crucial — a small $p$-value does NOT prove guilt; it only says the evidence is inconsistent with innocence. And "failing to reject" is not the same as "accepting innocence."

    ???+ eli5 "🧸 Explain Like I'm 5"
        A p-value asks how often a fair setup would look this bad by pure luck.
        Picture a claw machine the owner claims is fair. You pull the lever and the claw grabs nothing — a
        dud. The **p-value** asks: "if the machine really were fair, how often would I get a dud this bad or
        worse?" If it is 0.03, a fair machine would produce such a lousy outcome only 3 times in 100. The
        formula **p = P(T ≥ t_obs | H₀)** reads: the probability that the test statistic **T** is at least as
        extreme as what we saw, assuming the null **H₀** is true. When that probability is tiny (below 0.05),
        you conclude the machine is probably rigged and reject the null. Crucially, the p-value does not say
        "97% sure it's rigged" — only that fair machines almost never do this badly.

    ???+ eli5 "🧸 Explain Like I'm 5"
        A confidence interval is a net you rebuild from each new catch, not a claim about one fish.
        Picture a fisherman casting to catch a fish whose exact spot is unknown. The interval is the net,
        stretching from a lower bound **L(X)** to an upper bound **U(X)**, both computed from the data. The
        formula **P(θ ∈ [L, U]) = 1 − α** says: if you repeated the trip many times, recalculating the
        net each time, 95 of 100 nets would contain the fish. For a concrete net, **x̄ ± 1.96 · σ/√n**, the
        centre is the sample average **x̄** and the half-width **1.96 · σ/√n** depends on how wobbly the
        data is (**σ**) and how many measurements you took (**n**). Once you compute real numbers like
        [9.6, 10.4], the fish is either in the net or not; the 95% is about the method, not this one catch.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Power analysis tells you how many subjects you need before a result is trustworthy.
        The formula for **n** says you need a bigger group when the effect you seek is tiny (small **δ**), when
        the data is noisy (large **σ²**), when you demand high confidence (small **α** means a bigger **z**), or
        when you want to be almost sure you'll spot the effect (high power means a bigger **z**). The numbers
        **z_{1−α/2}** and **z_{1−β}** are bell-curve thresholds marking where the tails start, and stricter
        confidence pushes them further apart. The formula doubles **2σ²** because you compare two groups,
        each with its own scatter. Doubling the effect size **δ** cuts the needed sample by four — big effects
        are far easier to catch.

    ???+ eli5 "🧸 Explain Like I'm 5"
        An A/B test is a contest between two lures, and the sample-size formula tells you how many casts each
        needs. For click rates (proportions) it uses the baseline catch rate **p₁**, the hoped-for rate **p₂**,
        the same confidence numbers **z**, and your desired power. For average values (dollars spent) it uses
        the variance **σ²** of the spending instead. Both share one structure: the gap between groups —
        **(p₁ − p₂)²** or **(μ₁ − μ₂)²** — sits in the denominator, so a smaller gap demands far
        more data; quadruple the precision and you need sixteen times the sample. The **z** numbers in the
        numerator encode your strictness: more confidence or higher power pushes them apart and raises the
        required sample.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Testing many things at once quietly multiplies your chance of a false alarm.
        Imagine you have **m** jars, each with a 5% chance of holding a fake coin. Check one jar and the
        false-find risk is 5%; check ten and the chance that at least one jar holds a fake jumps to about
        40%. That is the formula **1 − (1 − α)^m** at work. Each jar adds risk, but not by simple addition
        (not 10 × 5% = 50%, but close). When **α** is small the formula simplifies to roughly **mα**, which is
        why testing 20 hypotheses at α = 0.05 gives roughly a 100% chance of at least one false alarm.
        Bonferroni fights this by dividing the threshold by **m**; Benjamini-Hochberg takes a gentler route,
        controlling the fraction of false discoveries rather than any single one.

    ???+ eli5 "🧸 Explain Like I'm 5"
        A permutation test checks whether your original grouping was special by shuffling the labels.
        Picture two decks of cards labelled by group; shuffle the labels randomly many times, each time
        recomputing the difference between the shuffled groups. The formula **p = (1/B) Σ 1[|tᵢ| ≥
        |t_obs|]** counts how many shuffled differences are as extreme as your original difference **t_obs**.
        If almost none are, the original grouping was special — the groups are genuinely different. The
        **1[·]** is a counter that adds 1 when the inside condition is true and 0 otherwise. Dividing by **B**,
        the number of shuffles, turns the count into a proportion — the p-value. Because it assumes no bell
        curve or fixed distribution, it works for tiny samples and weird data shapes.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Bootstrapping fakes having many datasets by resampling the one you have.
        Picture a single jar of jellybeans: you reach in, grab a handful, note the colour mix, put them back,
        and repeat. Each grab is a bootstrap sample drawn *with replacement* from the original jar. For each
        sample you compute your statistic — say the average colour darkness. After many grabs you have a
        whole collection of averages. The bootstrap confidence interval **[θ̂*_(α/2), θ̂*_(1−α/2)]** just
        takes the middle chunk: chop off the lowest 2.5% and highest 2.5% of those averages, and the
        remaining 95% range is your interval. The stars on **θ̂*** mean "these are bootstrap estimates, not
        the original." No fancy formulas — just many random handfuls and a pair of scissors.

=== "Formal"

    ### Null and Alternative Hypotheses

    Every test starts with two competing hypotheses:

    - **Null hypothesis** $H_0$: The default claim (e.g., "the drug has no effect," "the coin is fair," "the two groups have the same mean")
    - **Alternative hypothesis** $H_1$ (or $H_a$): The challenger claim (e.g., "the drug works," "the coin is biased," "the means differ")

    The test is structured to either **reject** $H_0$ in favor of $H_1$, or **fail to reject** $H_0$ (not "accept" $H_0$).

    Types of alternatives:
    - **One-sided**: $H_1: \theta > \theta_0$ (directional)
    - **Two-sided**: $H_1: \theta \neq \theta_0$ (non-directional)

    ### $p$-Values: Definition and Interpretation

    The **$p$-value** quantifies surprise. It's the probability, under $H_0$, of seeing a test statistic at least as extreme as what you actually observed:

    $$p\text{-value} = P(\text{test statistic} \geq \text{observed} \mid H_0)$$

    In words: if the null were true, how often would random chance produce results this extreme? Formally, if $T(X)$ is the test statistic and $t_{\text{obs}}$ is its observed value:

    $$p = P(T(X) \geq t_{\text{obs}} \mid H_0)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        A quality inspector on a factory line assumes every batch is fine until the numbers
        say otherwise. The p-value asks: "if this batch really were fine, how often would
        random production noise give me a reading this bad or worse?" The first formula writes
        that question as a probability for any generic statistic. The second formula fills in
        the blanks: plug in your test number (T) and the observed reading (t_obs), then ask
        how likely the reading would be at least that large under a perfectly fine batch.
        If the answer is 3%, a fine batch would look this bad only 3 times in 100 — suspicious
        enough that you flag the batch. The cutoff (say 5%) is a policy choice you make before
        running the test, not something the data decides for you.

    Read this as the tail area of the null distribution beyond your observed statistic. We reject $H_0$ at significance level $\alpha$ if $p \leq \alpha$ (commonly $\alpha = 0.05$).

    **Correct interpretation**: "If $H_0$ were true, there is a $p$ chance of seeing data this extreme or more extreme."

    **Wrong interpretations** (very common):
    - ~~"$p$ is the probability that $H_0$ is true"~~
    - ~~"$1-p$ is the probability that $H_1$ is true"~~
    - ~~"$p$ is the probability of the data given $H_1$"~~

    ### Confidence Intervals

    A **$(1-\alpha)\times 100\%$ confidence interval** is a random interval $[L(X), U(X)]$ that captures the true parameter with probability $1-\alpha$ over repeated sampling:

    $$P(\theta \in [L(X), U(X)]) = 1 - \alpha$$

    The randomness comes from the data, not from $\theta$ — the parameter is fixed, the interval is random. For a $z$-test, the $95\%$ CI for the mean is:

    $$\bar{x} \pm z_{1-\alpha/2} \cdot \frac{\sigma}{\sqrt{n}}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        At an archery range, your arrows land in a slightly different spot every time because
        your aim wobbles. A confidence interval is the circle you draw such that if you came
        back to the same range many days and redrew the circle each day, the bullseye (the
        true value) would be inside your circle on 95 of those 100 days. The first formula
        just writes that "95 of 100 days" idea as a probability statement. The second formula
        tells you how big to draw the circle: the center is your current best guess (sample
        average), and the radius grows when your aim is more wobbly (bigger spread in the
        data) and shrinks when you fire more arrows (bigger sample). The number 1.96 is the
        magic multiplier that sets the circle at exactly the 95% level.

    where $z_{1-\alpha/2} \approx 1.96$ for $\alpha = 0.05$. Concretely, if your sample mean is 10, $\sigma = 2$, and $n = 100$, your 95% CI is $10 \pm 1.96 \cdot 0.2 = [9.608, 10.392]$.

    **Correct interpretation**: "If we repeated this experiment many times, 95% of the computed intervals would contain the true $\theta$."

    **Wrong interpretation**: ~~"There is a 95% probability that $\theta$ is in this interval"~~ (once computed, the interval either contains $\theta$ or doesn't — there's no probability about it in the frequentist framework).

    ### Type I and Type II Errors

    | | $H_0$ True | $H_0$ False |
    |---|---|---|
    | **Reject $H_0$** | Type I error (false positive), rate $\alpha$ | Correct (true positive), power $1 - \beta$ |
    | **Fail to reject $H_0$** | Correct (true negative) | Type II error (false negative), rate $\beta$ |

    - **Significance level** $\alpha$ = the false positive rate you are willing to accept — how often you'd wrongly reject a true null. Formally: $P(\text{reject } H_0 \mid H_0 \text{ true}) = \alpha$. You set this before the test, commonly $\alpha = 0.05$.
    - **Power** $= 1 - \beta$ = the probability of correctly detecting a real effect when one exists: $P(\text{reject } H_0 \mid H_1 \text{ true})$. Higher power means fewer missed effects.
    - **Effect size**: how large the difference really is, expressed in standard-deviation units (e.g., Cohen's $d = (\mu_1 - \mu_2) / \sigma$ where $\mu_1, \mu_2$ are the two group means and $\sigma$ is the standard deviation)

    Power analysis tells you the minimum sample size to reliably detect an effect. For a two-sample $z$-test, the formula combines four quantities — significance level, power, variance, and effect size:

    $$n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2 \cdot 2\sigma^2}{\delta^2}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        You want to spot a faint star through a telescope, but the night sky is noisy with
        light pollution. You need enough observation nights so the star's signal rises above
        the noise. The formula packs four knobs: how loud the noise is (σ²), how faint the
        star is (δ — a tiny δ means a very faint star), how sure you want to be before calling
        "I see it" (the z for α — stricter claims need a bigger z), and how rarely you want to
        miss a real star when it is there (the z for power). Squaring δ in the bottom means
        that halving the faintness you can detect quadruples the nights you need. Adding up
        the two z-scores first, then squaring them, bundles your false-alarm and miss-rate
        goals into one number in the numerator.

    The minimum detectable effect $\delta = \mu_1 - \mu_2$ determines the sample size. Suppose you want 80% power to detect a difference of $\delta = 0.5$ with $\sigma = 1$ at $\alpha = 0.05$. Then $z_{0.975} \approx 1.96$ and $z_{0.8} \approx 0.84$, giving $n \approx 2(1.96 + 0.84)^2 / 0.25 \approx 63$ per group.

    ### A/B Testing Math

    #### Sample Size Calculation

    For comparing two proportions $p_1$ vs $p_2$ (e.g., click-through rates on two button designs), the required number of users per variant is:

    $$n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2 \cdot (p_1(1-p_1) + p_2(1-p_2))}{(p_1 - p_2)^2}$$

    Here $z_{1-\alpha/2}$ and $z_{1-\beta}$ are z-score thresholds from the Normal distribution corresponding to your chosen significance and power levels. For a baseline conversion of 10% and a target of 12% (a 20% relative lift), with $\alpha=0.05$ and 80% power, you'd need roughly 4,400 users per variant.

    For comparing two means $\mu_1$ vs $\mu_2$ with common variance $\sigma^2$ (e.g., average revenue per user):

    $$n = \frac{2(z_{1-\alpha/2} + z_{1-\beta})^2 \sigma^2}{(\mu_1 - \mu_2)^2}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Two runners compete and you need to decide how many races to watch before you can
        be confident one is actually faster (not just luckier on that day). Both formulas
        answer "how many observations per group?" for two different kinds of races. The first
        covers races where you count wins (proportions — like click rates): each team's
        natural variability depends on its own win rate. The second covers races where you
        measure a score (means — like dollars spent): variability is the same fixed spread
        for both teams. In both cases, the gap between the two teams sits in the bottom — a
        tiny gap means you need far more races to tell them apart. The confidence and power
        numbers in the top say how sure you insist on being before calling a winner.

    Key insight: the sample size grows quadratically as the effect size shrinks — halving the effect you want to detect quadruples the required users.

    #### Sequential Testing

    Standard fixed-horizon tests inflate Type I error if you "peek" at results. **Sequential testing** methods control error under continuous monitoring:

    - **O'Brien-Fleming**: Very conservative early, becomes standard at the planned end
    - **Alpha spending function** (Lan-DeMets): Distributes the total $\alpha$ across looks
    - **Sequential probability ratio test (SPRT)**: Continues sampling until evidence is decisive

    The key constraint: at each look, the cumulative Type I error must stay $\leq \alpha$.

    #### Multiple Comparisons

    Testing $m$ hypotheses inflates the family-wise error rate (FWER) — the probability of at least one false rejection grows with $m$:

    $$P(\text{at least one false rejection}) = 1 - (1-\alpha)^m \approx m\alpha \text{ for small } \alpha$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Each time you scratch a lottery ticket, you have a small chance of a "win" — even if
        all the tickets are duds, scratching enough of them means at least one will look like
        a winner by accident. The formula counts this accumulating risk. The "not winning on
        any single ticket" chance is (1 − α), and multiplying it by itself m times gives the
        chance of no false alarms across all m tickets. Subtract that from 1 and you have the
        chance of at least one false alarm somewhere. For many tickets the shortcut (mα) is
        close enough — 20 tickets at 5% risk each give roughly 100% chance of one accidental
        winner. Bonferroni fixes this by making each ticket's false-alarm rate 20 times
        smaller so the combined risk stays at 5%.

    With $m = 10$ tests at $\alpha = 0.05$, the chance of at least one false positive is $1 - 0.95^{10} \approx 40\%$, not 5%.

    **Bonferroni correction**: Use $\alpha' = \alpha/m$ for each test. Controls FWER but is conservative.

    **Benjamini-Hochberg (BH)**: Controls the false discovery rate (FDR) instead of FWER:
    1. Order $p$-values: $p_{(1)} \leq p_{(2)} \leq \ldots \leq p_{(m)}$
    2. Find the largest $k$ such that $p_{(k)} \leq \frac{k}{m}\alpha$
    3. Reject $H_{(1)}, \ldots, H_{(k)}$

    FDR is less conservative and more appropriate for large-scale testing (e.g., genomics, feature selection).

    ### Permutation Tests

    Non-parametric test that doesn't assume a distribution for the test statistic:

    1. Compute the observed test statistic $t_{\text{obs}}$ (e.g., difference in means)
    2. Randomly permute the group labels many times (e.g., 10,000)
    3. Compute the test statistic $t_i$ for each permutation
    4. $p$-value = fraction of $t_i$ at least as extreme as $t_{\text{obs}}$

    Formally, the permutation $p$-value counts how many randomized statistics exceed the observed one:

    $$p = \frac{1}{B}\sum_{i=1}^B \mathbf{1}[|t_i| \geq |t_{\text{obs}}|]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        You want to know if two classroom sections genuinely differ on a quiz — or if the
        difference is just from who happened to be assigned where. So you write every
        student's name on a card, shuffle the deck, and randomly re-assign students to
        sections many times. Each shuffle is one fake experiment; compute the section gap
        for that shuffle. The formula counts how many shuffles produce a gap at least as
        big as the real one. Divide that count by the total number of shuffles (B) and you
        get the p-value: the fraction of random re-assignments that look at least as extreme
        as the actual assignment. The indicator "1[...]" is just a counter that adds 1 when
        the shuffled gap exceeds your real gap, and 0 otherwise.

    With $B = 10,000$ permutations, if only 23 exceed the observed statistic, the $p$-value is $23/10000 = 0.0023$.

    **Advantages**: Exact, no distributional assumptions, valid for small samples.

    ### Bootstrap

    Resample *with replacement* from the observed data to estimate sampling distributions:

    1. Draw $B$ bootstrap samples (each of size $n$ from the original $n$ observations)
    2. Compute the statistic of interest for each sample
    3. Use the distribution of bootstrap statistics for inference

    **Bootstrap confidence interval** (percentile method): Take the $\alpha/2$ and $1-\alpha/2$ quantiles of the bootstrap distribution:

    $$\text{CI}_{1-\alpha} = [\hat{\theta}^*_{(\alpha/2)}, \hat{\theta}^*_{(1-\alpha/2)}]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        You have one bag of name cards from a survey. You draw a handful with replacement,
        compute the average, put the cards back, and repeat hundreds of times. Each draw
        gives a slightly different average — write all of them down and sort the list. The
        bootstrap interval chops off the smallest 2.5% and the largest 2.5% of those
        averages. The middle 95% is your confidence interval: the range where your statistic
        lands most of the time when you re-run this sampling process. The stars on the
        formula just flag "these are bootstrap copies, not the real data." No bell-curve
        assumption needed — the shape of the interval comes entirely from the repeated
        sampling of your own data.

    If the bootstrap distribution of the mean is approximately Normal with center at $\bar{x}$, the percentile CI captures the sampling uncertainty without parametric assumptions.

## Visual Explanation

```mermaid
graph TD
    subgraph "Hypothesis Testing Framework"
        H0["Null Hypothesis H₀"]
        H1["Alternative Hypothesis H₁"]
        DATA["Observed Data"]
        TEST["Test Statistic T(X)"]
        PVAL["p-value = P(T ≥ t_obs | H₀)"]
    end

    subgraph "Decision"
        DEC1["p ≤ α → Reject H₀"]
        DEC2["p > α → Fail to Reject H₀"]
    end

    subgraph "Errors"
        T1["Type I: False Positive (α)"]
        T2["Type II: False Negative (β)"]
        POWER["Power = 1 - β"]
    end

    subgraph "A/B Testing"
        SS["Sample Size Calculation"]
        SEQ["Sequential Testing"]
        MULT["Multiple Comparisons<br/>Bonferroni / BH"]
    end

    subgraph "Non-Parametric"
        PERM["Permutation Test"]
        BOOT["Bootstrap"]
    end

    H0 --> TEST
    H1 --> TEST
    DATA --> TEST
    TEST --> PVAL
    PVAL --> DEC1
    PVAL --> DEC2
    DEC1 -->|"if H₀ true"| T1
    DEC2 -->|"if H₁ true"| T2
    POWER -->|"complement of"| T2
    SS -->|"determines"| POWER
    SEQ -->|"controls"| T1
    MULT -->|"controls"| T1

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **$p$-value**: $p = P(T(X) \geq t_{\text{obs}} \mid H_0)$
2. **Confidence interval**: $\bar{x} \pm z_{1-\alpha/2} \cdot \frac{\sigma}{\sqrt{n}}$
3. **Type I error**: $\alpha = P(\text{reject } H_0 \mid H_0 \text{ true})$
4. **Type II error**: $\beta = P(\text{fail to reject } H_0 \mid H_1 \text{ true})$
5. **Power**: $1 - \beta = P(\text{reject } H_0 \mid H_1 \text{ true})$
6. **Sample size (two-sample $z$-test)**: $n = \frac{2(z_{1-\alpha/2} + z_{1-\beta})^2 \sigma^2}{\delta^2}$
7. **Sample size (two proportions)**: $n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2 (p_1(1-p_1) + p_2(1-p_2))}{(p_1 - p_2)^2}$
8. **Bonferroni**: $\alpha' = \alpha / m$
9. **BH-FDR**: Reject $H_{(k)}$ for all $k \leq k^*$ where $k^* = \max\{k : p_{(k)} \leq \frac{k}{m}\alpha\}$
10. **Permutation $p$-value**: $p = \frac{1}{B}\sum_{i=1}^B \mathbf{1}[|t_i| \geq |t_{\text{obs}}|]$

## Code Implementation

```python
import numpy as np
from scipy import stats
from typing import Tuple, Optional

def two_sample_ttest(
    group1: np.ndarray,
    group2: np.ndarray,
    alpha: float = 0.05,
) -> dict:
    """Perform a two-sample t-test and return full results.

    Args:
        group1, group2: observed data for each group
        alpha: significance level

    Returns:
        Dictionary with test statistic, p-value, CI, and decision
    """
    t_stat, p_value = stats.ttest_ind(group1, group2)

    # Confidence interval for difference in means
    n1, n2 = len(group1), len(group2)
    mean_diff = np.mean(group1) - np.mean(group2)
    se = np.sqrt(np.var(group1, ddof=1)/n1 + np.var(group2, ddof=1)/n2)
    df = n1 + n2 - 2
    ci_lower = mean_diff - stats.t.ppf(1 - alpha/2, df) * se
    ci_upper = mean_diff + stats.t.ppf(1 - alpha/2, df) * se

    return {
        "t_statistic": t_stat,
        "p_value": p_value,
        "mean_difference": mean_diff,
        "ci_95": (ci_lower, ci_upper),
        "reject_h0": p_value <= alpha,
    }

def sample_size_ab_test(
    p1: float,
    p2: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Calculate required sample size per group for an A/B test on proportions.

    Args:
        p1: baseline conversion rate
        p2: expected conversion rate under treatment
        alpha: significance level (two-sided)
        power: desired statistical power

    Returns:
        Required sample size per group
    """
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)

    n = ((z_alpha + z_beta)**2 * (p1*(1-p1) + p2*(1-p2))) / (p1 - p2)**2
    return int(np.ceil(n))

def sample_size_mean_diff(
    delta: float,
    sigma: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Sample size for two-sample comparison of means.

    Args:
        delta: minimum detectable difference (μ₁ - μ₂)
        sigma: common standard deviation
        alpha: significance level (two-sided)
        power: desired statistical power

    Returns:
        Required sample size per group
    """
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)

    n = (2 * (z_alpha + z_beta)**2 * sigma**2) / delta**2
    return int(np.ceil(n))

def permutation_test(
    group1: np.ndarray,
    group2: np.ndarray,
    n_permutations: int = 10000,
    seed: int = 42,
) -> dict:
    """Non-parametric permutation test for difference in means.

    Args:
        group1, group2: observed data
        n_permutations: number of random permutations
        seed: random seed for reproducibility

    Returns:
        Dictionary with observed statistic and permutation p-value
    """
    rng = np.random.default_rng(seed)
    observed_diff = np.mean(group1) - np.mean(group2)

    combined = np.concatenate([group1, group2])
    n1 = len(group1)
    count = 0

    for _ in range(n_permutations):
        perm = rng.permutation(combined)
        perm_diff = np.mean(perm[:n1]) - np.mean(perm[n1:])
        if abs(perm_diff) >= abs(observed_diff):
            count += 1

    p_value = count / n_permutations

    return {
        "observed_difference": observed_diff,
        "p_value": p_value,
        "n_permutations": n_permutations,
    }

def bootstrap_ci(
    data: np.ndarray,
    statistic: callable = np.mean,
    alpha: float = 0.05,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Percentile bootstrap confidence interval.

    Args:
        data: observed sample
        statistic: function computing the statistic of interest
        alpha: significance level
        n_bootstrap: number of bootstrap resamples
        seed: random seed

    Returns:
        (point_estimate, ci_lower, ci_upper)
    """
    rng = np.random.default_rng(seed)
    point_est = statistic(data)

    boot_stats = np.array([
        statistic(rng.choice(data, size=len(data), replace=True))
        for _ in range(n_bootstrap)
    ])

    ci_lower = np.percentile(boot_stats, 100 * alpha / 2)
    ci_upper = np.percentile(boot_stats, 100 * (1 - alpha / 2))

    return point_est, ci_lower, ci_upper

def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg procedure for controlling FDR.

    Args:
        p_values: array of raw p-values
        alpha: FDR threshold

    Returns:
        Boolean array indicating which hypotheses to reject
    """
    m = len(p_values)
    sorted_idx = np.argsort(p_values)
    sorted_p = p_values[sorted_idx]

    # Find the largest k where p_(k) <= (k/m) * alpha
    thresholds = np.arange(1, m + 1) / m * alpha
    below = sorted_p <= thresholds

    if not np.any(below):
        return np.zeros(m, dtype=bool)

    max_k = np.max(np.where(below)[0])
    reject_sorted = np.zeros(m, dtype=bool)
    reject_sorted[:max_k + 1] = True

    # Unsort to original order
    reject = np.zeros(m, dtype=bool)
    reject[sorted_idx] = reject_sorted

    return reject

def ab_test_full_demo():
    """Complete A/B test workflow demonstration."""
    np.random.seed(42)

    # Step 1: Sample size calculation
    p_control, p_treatment = 0.10, 0.12  # 10% vs 12% conversion
    n_per_group = sample_size_ab_test(p_control, p_treatment)
    print(f"Required sample size per group: {n_per_group}")

    # Step 2: Simulate the experiment
    control = np.random.binomial(1, p_control, n_per_group)
    treatment = np.random.binomial(1, p_treatment, n_per_group)

    # Step 3: Analyze results
    result = two_sample_ttest(treatment.astype(float), control.astype(float))
    print(f"Observed difference: {result['mean_difference']:.4f}")
    print(f"p-value: {result['p_value']:.6f}")
    print(f"95% CI: ({result['ci_95'][0]:.4f}, {result['ci_95'][1]:.4f})")
    print(f"Reject H₀: {result['reject_h0']}")

    # Step 4: Permutation test for robustness
    perm_result = permutation_test(treatment.astype(float), control.astype(float))
    print(f"\nPermutation test p-value: {perm_result['p_value']:.4f}")

    # Step 5: Bootstrap CI
    boot_est, boot_lo, boot_hi = bootstrap_ci(
        treatment.astype(float) - control.astype(float)
    )
    print(f"Bootstrap CI: ({boot_lo:.4f}, {boot_hi:.4f})")

if __name__ == "__main__":
    ab_test_full_demo()
```

## Interview Angle

!!! info "What Interviewers Look For"
    - **"Determine the sample size for an A/B test"**: Walk through the formula, explain each term ($\alpha$, power, effect size, variance). Always ask about the minimum detectable effect.
    - **"A $p$-value of 0.03 means what exactly?"** It means *if $H_0$ were true*, there's a 3% chance of seeing data this extreme or more extreme. It is NOT the probability that $H_0$ is true.
    - **"What's the problem with multiple testing?"** Each test has a chance of false rejection; $m$ tests inflate the family-wise error rate to $\approx m\alpha$. Explain Bonferroni vs BH-FDR.
    - **"When would you use a permutation test instead of a $t$-test?"** When sample sizes are small, distributions are non-normal, or you want exact inference without distributional assumptions.
    - **"Explain confidence intervals correctly"**: 95% of *such intervals from repeated experiments* would contain the true parameter — not "95% probability the parameter is in this interval."

## Common Follow-Up Questions

!!! question "Q1: Can a large sample size make a trivial effect 'statistically significant'?"
    Yes. With enough data, even tiny, practically meaningless differences become statistically significant. This is why you should always report **effect sizes** alongside $p$-values, and distinguish **statistical significance** from **practical significance**. A confidence interval makes this clearer than a $p$-value alone.

!!! question "Q2: What's the difference between confidence intervals and credible intervals?"
    Confidence intervals (frequentist): "95% of intervals constructed this way contain the true parameter." Credible intervals (Bayesian): "Given the data and prior, there's a 95% probability the parameter lies in this interval." They can coincide numerically but have fundamentally different philosophical interpretations.

!!! question "Q3: Why is $p = 0.05$ the conventional threshold?"
    It's a historical convention from R.A. Fisher, not a principled cutoff. Fisher suggested 5% as "convenient" for agricultural experiments. In modern practice, many argue for $p = 0.005$ (Benjamin et al., 2018) or moving away from binary reject/don't-reject decisions entirely.

!!! question "Q4: How does sequential testing control Type I error when peeking?"
    Each interim analysis "spends" a portion of the total $\alpha$. The alpha-spending function ensures that the cumulative Type I error across all looks never exceeds $\alpha$. Without this correction, repeated peeking can inflate Type I error to nearly 100%.

## Common Mistakes & Misconceptions

!!! warning "Common Pitfalls"
    - **"The $p$-value is the probability that $H_0$ is true"**: This is the most common misinterpretation. $p = P(\text{data} \mid H_0)$, not $P(H_0 \mid \text{data})$. The latter requires Bayes' theorem and a prior.
    - **"Failing to reject $H_0$ means $H_0$ is true"**: Absence of evidence is not evidence of absence. Low power (small sample) can cause failure to reject even when $H_1$ is true.
    - **"Peeking at data and stopping when $p < 0.05$"**: This inflates Type I error dramatically. Use sequential testing methods if you need interim analyses.
    - **"Confidence interval = 95% probability the parameter is inside"**: In frequentist statistics, the parameter is fixed; the interval is random. 95% is the coverage probability over repeated experiments, not a statement about this specific interval.
    - **"Multiple testing without correction"**: Running 20 tests at $\alpha = 0.05$ expects 1 false rejection by chance. Always correct for multiple comparisons (Bonferroni, BH, or similar).

## Connections

- **[Probability Fundamentals](probability-fundamentals.md)**: $p$-values and confidence intervals are built on conditional probability and the probability axioms.
- **[A/B Testing](../../ml-system-design/model-serving/ab-testing.md)**: Hypothesis testing provides the mathematical framework for A/B test design and analysis.
- **[Bayesian Inference](bayesian-inference.md)**: Bayesian alternatives to hypothesis testing (credible intervals, Bayes factors) avoid many $p$-value pitfalls.
- **[Estimation Theory](estimation-theory.md)**: Confidence intervals connect to the sampling distribution of estimators; Cramér-Rao bound informs interval width.

## References

1. Wasserstein, R.L. & Lazar, N.A. (2016). "The ASA Statement on $p$-Values." *The American Statistician*, 70(2), 129–133.
2. Benjamin, D.J. et al. (2018). "Redefine Statistical Significance." *Nature Human Behaviour*, 2, 6–10.
3. Casella, G. & Berger, R.L. (2002). *Statistical Inference*, Chapter 8–9. Cengage.
4. Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
5. Efron, B. & Tibshirani, R.J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.

## Where to go next

- Continue your journey with [Estimation Theory](./estimation-theory.md)
- Explore [A/B Testing at Scale](../../ml-system-design/model-serving/ab-testing.md)
- See [Experimental Design](../../ml-system-design/framework/evaluation-and-experimentation.md)

## Walkthrough

???+ example "Step 1: A/B test setup"
    
    E-commerce A/B test: new checkout flow (B) vs current (A).
    
    Metric: conversion rate (purchase / visit).
    
    $H_0$: No difference in conversion rates ($p_A = p_B$).
    $H_1$: New flow improves conversion ($p_B > p_A$).
    
    Sample size: **1,000 users per group** (calculated for $\alpha = 0.05$, power = 0.80, MDE = 3%).

??? example "Step 2: Collect data and compute test statistic"
    
    Results:
    - Group A: 85 conversions out of 1,000 ($\hat{p}_A = 0.085$)
    - Group B: 112 conversions out of 1,000 ($\hat{p}_B = 0.112$)
    
    Pooled proportion: $\hat{p} = \frac{85 + 112}{2000} = 0.0985$
    
    Standard error: $SE = \sqrt{\hat{p}(1-\hat{p})(\frac{1}{n_A} + \frac{1}{n_B})} = \sqrt{0.0985 \times 0.9015 \times 0.002} = 0.0133$
    
    Z-statistic: $z = \frac{\hat{p}_B - \hat{p}_A}{SE} = \frac{0.027}{0.0133} = 2.03$

??? example "Step 3: Compute p-value"
    
    One-sided test: $p = P(Z \geq 2.03 \mid H_0)$
    
    Using standard normal CDF: $p = 1 - \Phi(2.03) = 1 - 0.9788 = 0.0212$
    
    At $\alpha = 0.05$: $p = 0.021 < 0.05$ → **Reject $H_0$**.
    
    Interpretation: if the null were true, there's only a 2.12% chance of observing a difference this extreme or more.
    
    BUT: also compute effect size. Difference = 2.7 percentage points. Practical significance matters too.

??? example "Step 4: Confidence interval"
    
    95% CI for the true difference $(p_B - p_A)$:

    $$\text{CI} = (\hat{p}_B - \hat{p}_A) \pm z_{0.975} \times SE = 0.027 \pm 1.96 \times 0.0133 = [0.001, 0.053]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    The interval does NOT contain 0, consistent with the significant p-value.
    
    But the lower bound is very close to 0 — the effect might be as small as 0.1%. Consider running a larger experiment.

??? example "Step 5: Multiple testing correction"
    
    Test **5 metrics** simultaneously: conversion, click-through, revenue, session duration, bounce rate.
    
    Bonferroni correction: $\alpha' = 0.05 / 5 = 0.01$.
    
    Only conversion ($p = 0.021$) and click-through ($p = 0.008$) are significant after Bonferroni.
    
    Benjamini-Hochberg (FDR = 0.05):
    ```text
    Sorted p-values: 0.008, 0.021, 0.310, 0.450, 0.720
    BH thresholds:    0.010, 0.020, 0.030, 0.040, 0.050
    Reject:          ✓      ✓      ✗      ✗      ✗
    ```
    
    BH rejects 2 hypotheses (conversion + click-through) — less conservative than Bonferroni (which rejects only click-through).


## Walkthrough

???+ example "Step 1: A/B test setup"
    
    E-commerce A/B test: new checkout flow (B) vs current (A).
    
    Metric: conversion rate (purchase / visit).
    
    $H_0$: No difference in conversion rates ($p_A = p_B$).
    $H_1$: New flow improves conversion ($p_B > p_A$).
    
    Sample size: **1,000 users per group** (calculated for $\alpha = 0.05$, power = 0.80, MDE = 3%).

??? example "Step 2: Collect data and compute test statistic"
    
    Results:
    - Group A: 85 conversions out of 1,000 ($\hat{p}_A = 0.085$)
    - Group B: 112 conversions out of 1,000 ($\hat{p}_B = 0.112$)
    
    Pooled proportion: $\hat{p} = \frac{85 + 112}{2000} = 0.0985$
    
    Standard error: $SE = \sqrt{\hat{p}(1-\hat{p})(\frac{1}{n_A} + \frac{1}{n_B})} = \sqrt{0.0985 \times 0.9015 \times 0.002} = 0.0133$
    
    Z-statistic: $z = \frac{\hat{p}_B - \hat{p}_A}{SE} = \frac{0.027}{0.0133} = 2.03$

??? example "Step 3: Compute p-value"
    
    One-sided test: $p = P(Z \geq 2.03 \mid H_0)$
    
    Using standard normal CDF: $p = 1 - \Phi(2.03) = 1 - 0.9788 = 0.0212$
    
    At $\alpha = 0.05$: $p = 0.021 < 0.05$ → **Reject $H_0$**.
    
    Interpretation: if the null were true, there's only a 2.12% chance of observing a difference this extreme or more.
    
    BUT: also compute effect size. Difference = 2.7 percentage points. Practical significance matters too.

??? example "Step 4: Confidence interval"
    
    95% CI for the true difference $(p_B - p_A)$:

    $$\text{CI} = (\hat{p}_B - \hat{p}_A) \pm z_{0.975} \times SE = 0.027 \pm 1.96 \times 0.0133 = [0.001, 0.053]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    The interval does NOT contain 0, consistent with the significant p-value.
    
    But the lower bound is very close to 0 — the effect might be as small as 0.1%. Consider running a larger experiment.

??? example "Step 5: Multiple testing correction"
    
    Test **5 metrics** simultaneously: conversion, click-through, revenue, session duration, bounce rate.
    
    Bonferroni correction: $\alpha' = 0.05 / 5 = 0.01$.
    
    Only conversion ($p = 0.021$) and click-through ($p = 0.008$) are significant after Bonferroni.
    
    Benjamini-Hochberg (FDR = 0.05):
    ```text
    Sorted p-values: 0.008, 0.021, 0.310, 0.450, 0.720
    BH thresholds:    0.010, 0.020, 0.030, 0.040, 0.050
    Reject:          ✓      ✓      ✗      ✗      ✗
    ```
    
    BH rejects 2 hypotheses (conversion + click-through) — less conservative than Bonferroni (which rejects only click-through).


## Knowledge Check

<div class="quiz" data-questions='[{"question": "A p-value of 0.03 means which of the following?", "options": ["There is a 3% probability that the null hypothesis is true", "If H₀ were true, there is a 3% chance of seeing data this extreme or more extreme", "There is a 97% probability that the alternative hypothesis is true", "The effect size is 3% of the standard deviation"], "correct": 1, "explanation": "The p-value is P(data | H₀), not P(H₀ | data). It measures how surprising the observed data would be if the null hypothesis were true. A small p-value means the evidence is inconsistent with H₀, but it does NOT tell you the probability that H₀ is true — that requires Bayes&#39; theorem and a prior."}, {"question": "What is the difference between the Benjamini-Hochberg procedure and Bonferroni correction?", "options": ["BH controls FWER while Bonferroni controls FDR", "Bonferroni controls FWER while BH controls FDR, making BH less conservative for large-scale testing", "They are identical procedures with different names", "BH requires independence while Bonferroni does not"], "correct": 1, "explanation": "Bonferroni controls the family-wise error rate (FWER) by using α/m per test, which is very conservative. BH controls the false discovery rate (FDR) — the expected fraction of false rejections among all rejections. BH is less conservative and more appropriate for large-scale testing like genomics or feature selection."}, {"question": "When would you use a permutation test instead of a t-test?", "options": ["When you have a very large sample size", "When sample sizes are small, distributions are non-normal, or you want exact inference without distributional assumptions", "When you need to control for multiple comparisons", "When the data has missing values"], "correct": 1, "explanation": "Permutation tests are non-parametric and make no distributional assumptions. They work by randomly permuting group labels to build a null distribution for the test statistic. This makes them exact for any sample size and distribution, ideal when t-test assumptions (normality, equal variance) are questionable."}, {"question": "What is the correct interpretation of a 95% confidence interval?", "options": ["There is a 95% probability that the true parameter lies in this interval", "95% of intervals constructed this way from repeated experiments would contain the true parameter", "The interval contains 95% of the data", "There is a 95% chance the interval was computed correctly"], "correct": 1, "explanation": "In frequentist statistics, the parameter is fixed (not random), and the interval is random. The 95% refers to the coverage probability of the procedure over repeated experiments: if you compute 100 such intervals from 100 independent experiments, about 95 will contain the true parameter. Once computed, a specific interval either contains θ or it doesn&#39;t — no probability attached."}]'></div>

<div class="flashcard-deck" data-deck-id="hypothesis-testing" data-cards='[
  {"front": "A p-value of 0.03 means what?", "back": "If the null hypothesis were true, there is a 3% chance of seeing data this extreme or more extreme. It is P(data | H0), not P(H0 | data)."},
  {"front": "What is the difference between Benjamini-Hochberg and Bonferroni correction?", "back": "Bonferroni controls FWER by using alpha/m per test (conservative). BH controls FDR, the expected fraction of false rejections among all rejections (less conservative)."},
  {"front": "When would you use a permutation test instead of a t-test?", "back": "When sample sizes are small, distributions are non-normal, or you want exact inference without distributional assumptions."},
  {"front": "What is the correct interpretation of a 95% confidence interval?", "back": "95% of intervals constructed this way from repeated experiments would contain the true parameter. A specific interval either contains theta or it does not."},
  {"front": "What is a Type I vs Type II error?", "back": "Type I: rejecting a true null hypothesis (false positive). Type II: failing to reject a false null hypothesis (false negative). Power = 1 - P(Type II)."},
  {"front": "What is the difference between a one-tailed and two-tailed test?", "back": "A one-tailed test checks for an effect in one direction only (greater or less than). A two-tailed test checks for any difference, splitting alpha across both tails."}
]'></div>

