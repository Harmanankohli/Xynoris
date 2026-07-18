---
title: Distributions
tags:
  - math-foundations
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Distributions

## TL;DR

A **probability distribution** is just a description of how likely each possible outcome is. Think of it as a histogram shape — where are outcomes likely to land, and how spread out are they? ML models use a small set of well-understood distribution shapes for different data types: **Bernoulli** for yes/no questions (coin flips, pass/fail), **Gaussian (Normal)** for continuous measurements (heights, temperatures, errors), **Poisson** for counting rare events (emails per hour, typos per page). The **Central Limit Theorem** is the reason the Gaussian appears everywhere: average enough independent random things together and the result always looks bell-shaped, regardless of what each individual thing looks like.

## Foundational Intuition & Formal Theory

=== "Intuition"

    !!! tip "Distributions Are Shape Descriptions for Uncertainty"
        Think of a probability distribution as a "shape" that describes where data tends to cluster and how it spreads out. Just as you'd describe a physical object by its center of mass (mean) and spread (variance), you describe a random variable by its moments. The key insight: most ML models don't invent new distributions — they cleverly combine a small set of well-understood ones. Knowing which distribution fits which data-generating process is half the battle.

    ???+ eli5 "🧸 Explain Like I'm 5"
        A single coin flip and a whole streak of flips are the same question asked once versus many times.
        Bernoulli models one peek: there are only two outcomes, "on" (coded **1**) or "off" (coded **0**),
        and the formula **p^x (1-p)^{1-x}** just picks the right piece — when **x** is 1 you get **p**,
        when **x** is 0 you get **1-p**. Binomial asks the same thing for many peeks: flip that switch **n**
        times and ask how many come up on. The extra **n-choose-k** piece counts the different orders in
        which you could land exactly **k** "on" results. Together they cover everything from a single trial
        to an A/B test with thousands of users.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Waiting for the first success is just a chain of failures ending in one win.
        You spin a wheel that lands on gold with chance **p** and keep spinning until you hit gold.
        The formula **(1-p)^{k-1} · p** chains **k-1** misses — each at chance **1-p** — and then
        one success at chance **p**. The expected number of spins **1/p** is large when **p** is small,
        because the chain of misses tends to be long. The key twist is the memoryless property: having
        spun five times with no gold does not make gold more likely on spin 6, which is exactly why the
        formula ignores how long you have already waited.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Counting events and waiting for the first one are the same process seen from two angles.
        Poisson answers "how many shooting stars in an hour?" when the average rate is **λ**; its
        formula **λ^k e^{-λ} / k!** gives the chance of exactly **k** stars. Geometric answers the
        opposite: "how many hours until the first star?" — it counts from 1 and stops at the first
        success, giving **(1-p)^{k-1} p**. Each hour without a star compounds the waiting chance, which is
        why the Geometric formula multiplies the miss chance over and over. Poisson cares about how many
        events fill a fixed window; Geometric cares about how many trials pass before one event lands.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The Normal (Gaussian) distribution is the classic bell curve. It has two knobs: the
        **center** (where the hump is) and the **spread** (how wide or narrow the hump is). Values
        close to the center are very likely; values far from the center are very unlikely, and the
        probability drops off the same way on both sides. The formula does three things: measure how
        far a value is from the center (in units of "how many standard spreads away"), turn that into
        a fast drop-off using the exponential function, and add a normalizing constant so all
        probabilities sum to 1. When you have many input features, the same idea extends: instead of
        measuring distance along one dimension, you measure distance in multiple dimensions at once,
        accounting for correlations between features.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Not knowing when something will happen splits into two kinds of uncertainty.
        Uniform says every moment in a fixed window is equally likely — like a toy where the fish could
        bite at any second between start and end, with no moment more special than another. Exponential says
        the event has no memory: if you have waited five minutes, the chance it happens in the next minute
        equals the chance when you first started. That memoryless property is why the rate **λ** gives a
        flat chance per unit time, and the waiting probability **e^{-λt}** simply counts how many of those
        flat chances have passed without success.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Beta and Gamma are clay you shape on the positive side of the number line.
        Beta lives on [0,1], so it is perfect for probabilities like a coin's head-chance. Two dials **α**
        and **β** shape it: turning both up clump the clay tightly in the middle, while turning one higher
        pulls it to a side. Gamma lives on (0,∞), so it fits waiting times and counts; its dials also
        control shape and spread, with **α** steering how concentrated the hump is and **β** stretching
        it along the line. Set **α = 1** and Gamma collapses to the Exponential — the simplest "how long
        until the next event" shape.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The exponential family is a single template that dozens of well-known distributions
        (Gaussian, Bernoulli, Poisson, Gamma…) all fit into by choosing different settings. Every
        member of the family has the same four ingredients: (1) a fixed base function of the data,
        (2) a set of "sufficient statistics" — summaries of the data that capture everything the
        parameters need to know (for Gaussian, these are just the sum and sum-of-squares), (3) the
        parameters themselves (like mean and variance), and (4) a normalizing function that makes
        probabilities sum to 1. The payoff of this unified form: you can derive properties like
        maximum likelihood estimation and Bayesian updating in a generic way that applies to all
        members, rather than re-deriving everything for each distribution separately.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The Central Limit Theorem says: average enough independent random things together and the
        result will always look bell-shaped (Gaussian), no matter how weird each individual thing
        looks. Roll a die once — you get a flat distribution (every number equally likely). Roll 30
        dice and average them — the distribution of averages is bell-shaped. Roll 1000 dice and
        average — even more so. The magic is two-fold: (1) the center of the bell is at the true
        expected value, and (2) the spread shrinks as you average more — doubling the sample size
        shrinks the uncertainty by a factor of about 1.4. This is why almost every statistical test
        (t-test, confidence intervals) assumes a bell curve, and it is also why batch normalization
        in neural networks effectively standardizes activations toward a bell-curve shape.

=== "Formal"

    ### Discrete Distributions

    #### Bernoulli

    Models a single binary trial with success probability $p$ — the simplest possible distribution:

    $$P(X = x) = p^x (1-p)^{1-x}, \quad x \in \{0, 1\}$$

    | Symbol | Meaning |
    |---|---|
    | $p$ | probability of success |
    | $x$ | outcome (1 = success, 0 = failure) |

    - **Mean**: $\mathbb{E}[X] = p$
    - **Variance**: $\text{Var}(X) = p(1-p)$
    - **Use case**: Single coin flip, logistic regression output

    If $p = 0.7$, then $P(X=1) = 0.7$ and $P(X=0) = 0.3$.

    #### Binomial

    Number of successes in $n$ independent Bernoulli trials — the coin flip count distribution:

    $$P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}, \quad k \in \{0, 1, \ldots, n\}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        A light switch either lands on (coded 1) or off (coded 0) when you flick it.
        The Bernoulli formula picks the right probability: when x=1 you get p (the on
        chance) and when x=0 you get 1-p (the off chance) — the exponent trick does
        the selection automatically. Binomial asks: if you flick n switches, how many
        end up on? The p^k and (1-p)^(n-k) parts multiply the chance of exactly k ons
        and n-k offs. But the switches can land in any order, so the "n choose k" factor
        counts how many different switch-orderings give you k ons. Together: probability
        equals (number of orderings) times (chance of each ordering). A/B tests use
        Binomial to ask "how many of n users clicked?" — if p=0.1 and n=100, the
        expected clicks are 10 and the variance is 9.

    | Symbol | Meaning |
    |---|---|
    | $n$ | number of trials |
    | $k$ | number of successes |
    | $p$ | success probability per trial |

    - **Mean**: $\mathbb{E}[X] = np$
    - **Variance**: $\text{Var}(X) = np(1-p)$
    - **Use case**: A/B test click counts, quality control

    Flip a fair coin 10 times. The probability of exactly 7 heads is $\binom{10}{7}(0.5)^7(0.5)^3 \approx 0.117$.

    #### Categorical

    Generalization of Bernoulli to $K$ outcomes — the multi-class one-hot distribution:

    $$P(X = k) = p_k, \quad \sum_{k=1}^{K} p_k = 1$$

    | Symbol | Meaning |
    |---|---|
    | $k$ | outcome index |
    | $p_k$ | probability of outcome $k$ |

    - **Mean**: Not directly defined (label encoding needed)
    - **Use case**: Classification targets, softmax outputs

    #### Multinomial

    Generalization of Binomial to $K$ categories over $n$ trials — the count vector distribution:

    $$P(X_1 = x_1, \ldots, X_K = x_K) = \frac{n!}{x_1! \cdots x_K!} \prod_{k=1}^{K} p_k^{x_k}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        A vending machine with K buttons: pressing one button is the Categorical
        distribution (just pick one outcome). Now press the buttons n times and count
        how many times you pressed each one — that's Multinomial. The formula counts
        every possible pressing sequence that gives the exact counts x_1, x_2, ..., x_K.
        The n! divided by x_1! times x_2! ... is the multinomial coefficient — it counts
        orderings, just like "n choose k" does for Binomial but for K categories instead
        of 2. The product of p_k raised to x_k gives the probability of any one specific
        sequence with those counts. Multiplying them: total number of orderings times
        the chance of each ordering equals the probability. In NLP this describes word
        count vectors in a document — how many times each word in a vocabulary appeared.

    | Symbol | Meaning |
    |---|---|
    | $x_k$ | count of outcome $k$ |
    | $p_k$ | probability of outcome $k$ |
    | $n$ | total trials |

    - **Mean**: $\mathbb{E}[X_k] = np_k$
    - **Use case**: Word counts in NLP, dice rolls

    Roll a fair 6-sided die 12 times. The probability of each face appearing exactly twice is $\frac{12!}{2!^6} (1/6)^{12} \approx 0.0035$.

    #### Poisson

    Models count data with rate parameter $\lambda$ — the "events per interval" distribution:

    $$P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}, \quad k \in \{0, 1, 2, \ldots\}$$

    | Symbol | Meaning |
    |---|---|
    | $\lambda$ | average event rate |
    | $k$ | number of events |

    - **Mean**: $\mathbb{E}[X] = \lambda$
    - **Variance**: $\text{Var}(X) = \lambda$ (mean = variance, equidispersion)
    - **Use case**: Event counts per time interval, website visits

    A website gets 5 visits per minute on average. The probability of exactly 8 visits in a minute is $\frac{5^8 e^{-5}}{8!} \approx 0.065$.

    #### Geometric

    Number of trials until first success — the waiting time distribution:

    $$P(X = k) = (1-p)^{k-1} p, \quad k \in \{1, 2, \ldots\}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Imagine a droplet counter watching rain fall into a puddle: Poisson counts how
        many drops land in exactly one minute. The lambda^k part says "there are k drops
        at rate lambda each," the k! divides by all the orderings of those k drops (since
        order doesn't matter for the count), and e^{-lambda} is the probability that no
        extra drops sneak in — it's the "everyone else stayed home" factor. Geometric
        switches the question from "how many?" to "how long until the first drop?" The
        (1-p)^{k-1} is the chain of k-1 dry trials, and the final p is the one success.
        Both formulas get smaller as k grows but do so differently: Poisson grows then
        falls (most mass near lambda), Geometric just falls from the start (earliest
        success is always most likely). Together they model count-based and
        time-until-first-event problems that appear throughout queuing theory and NLP.

    | Symbol | Meaning |
    |---|---|
    | $p$ | success probability per trial |
    | $k$ | trial number of first success |

    - **Mean**: $\mathbb{E}[X] = 1/p$
    - **Variance**: $\text{Var}(X) = (1-p)/p^2$
    - **Use case**: Waiting time modeling, memoryless processes

    For a fair coin ($p=0.5$), the expected number of flips to see the first heads is $1/0.5 = 2$. The variance is $(0.5)/(0.25) = 2$.

    ### Continuous Distributions

    #### Gaussian (Normal)

    The workhorse of statistics and ML — maximum entropy among distributions with fixed mean and variance:

    $$\mathcal{N}(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$$

    | Symbol | Meaning |
    |---|---|
    | $\mu$ | mean (center) |
    | $\sigma^2$ | variance (spread) |

    - **Mean**: $\mu$
    - **Variance**: $\sigma^2$
    - **Key properties**: Maximum entropy among distributions with fixed mean and variance; closed under linear transformations; marginals of multivariate Gaussian are Gaussian

    **Multivariate Gaussian** — the extension to $d$ features at once:

    $$\mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}, \boldsymbol{\Sigma}) = \frac{1}{(2\pi)^{d/2} |\boldsymbol{\Sigma}|^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})\right)$$

    where $\boldsymbol{\mu}$ is a $d$-dimensional mean vector (one center value per feature) and $\boldsymbol{\Sigma}$ is a $d \times d$ covariance matrix (capturing both the spread of each feature and the correlations between features). The term $(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})$ is the **Mahalanobis distance** — like Euclidean distance but scaled and rotated to account for the shape and orientation of the distribution. The constant $\frac{1}{(2\pi)^{d/2} |\boldsymbol{\Sigma}|^{1/2}}$ ensures all probabilities sum to 1.

    For a standard Normal $\mathcal{N}(0, 1)$, about 68% of values lie within 1 standard deviation of the mean, 95% within 2, and 99.7% within 3 — the famous "68-95-99.7 rule."

    #### Uniform

    Equal probability over $[a, b]$ — the "completely uninformative" continuous distribution:

    $$\text{Unif}(x \mid a, b) = \frac{1}{b - a} \cdot \mathbf{1}_{[a,b]}(x)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The Gaussian formula is a recipe for a bell shape. The (x - μ)² in the exponent
        measures how far you are from the center in standard-deviation units — the further
        you are, the larger this number, and the larger the exponent, the smaller the
        probability. The 1/(σ√2π) in front is just the right normalizing constant to
        make all probabilities add up to exactly 1. Multivariate Gaussian extends this
        to measuring distance across multiple features at once: instead of (x - μ)²,
        you use a vector difference scaled by the covariance matrix Σ — this is the
        Mahalanobis distance, which shrinks "far away" in directions of high variance
        and "stretches" in directions of low variance. Uniform is the simplest: the same
        height everywhere inside [a, b] and zero outside; the 1/(b-a) makes the total
        area equal to one. Uniform is the starting point when you have no information
        beyond "it must lie in this interval."

    | Symbol | Meaning |
    |---|---|
    | $a, b$ | interval bounds |
    | $\mathbf{1}$ | indicator function |

    - **Mean**: $(a+b)/2$
    - **Variance**: $(b-a)^2/12$

    #### Exponential

    Time between events in a Poisson process — the memoryless waiting distribution:

    $$\text{Exp}(x \mid \lambda) = \lambda e^{-\lambda x}, \quad x \geq 0$$

    | Symbol | Meaning |
    |---|---|
    | $\lambda$ | rate parameter |
    | $x$ | waiting time |

    - **Mean**: $1/\lambda$
    - **Variance**: $1/\lambda^2$
    - **Key property**: Memoryless: $P(X > s + t \mid X > s) = P(X > t)$

    If buses arrive at rate $\lambda = 0.1$ per minute (one every 10 min on average), the probability of waiting more than 15 minutes is $e^{-0.1 \cdot 15} \approx 0.223$.

    #### Beta

    Distribution over $[0, 1]$, conjugate prior for Bernoulli/Binomial:

    $$\text{Beta}(x \mid \alpha, \beta) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha, \beta)}$$

    where $B(\alpha, \beta) = \frac{\Gamma(\alpha)\Gamma(\beta)}{\Gamma(\alpha + \beta)}$ is the Beta function.

    | Symbol | Meaning |
    |---|---|
    | $\alpha, \beta$ | shape parameters |
    | $B(\alpha, \beta)$ | Beta function (normalizer) |

    - **Mean**: $\alpha / (\alpha + \beta)$
    - **Variance**: $\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$
    - **Use case**: Prior for probabilities, Bayesian A/B testing

    Beta(2, 2) is centered at 0.5 and spread out (weak belief in a fair coin). Beta(50, 50) is also centered at 0.5 but much tighter (strong belief). Beta(1, 1) = Uniform(0, 1).

    #### Gamma

    Distribution over positive reals, conjugate prior for Poisson rate:

    $$\text{Gamma}(x \mid \alpha, \beta) = \frac{\beta^\alpha}{\Gamma(\alpha)} x^{\alpha-1} e^{-\beta x}, \quad x > 0$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Exponential measures time until the first bus arrives: λ e^{-λx} starts high
        at x=0 (the bus might come right away) and falls exponentially (the longer you
        wait, the rarer it becomes). The memoryless property means a bus that's already
        five minutes late is no closer to arriving than when you first sat down. Beta
        is the distribution for probabilities themselves — things that must live between
        0 and 1. The x^{α-1} and (1-x)^{β-1} shape the curve: big α pulls mass toward
        1, big β pulls it toward 0, and equal values centre it at 0.5. B(α,β) is just
        the normalizing constant. Gamma generalises Exponential to "how long to wait
        for the α-th bus": the x^{α-1} factor gives it a hump rather than starting
        high. Setting α=1 collapses Gamma back to Exponential — they're the same bus,
        just the first one versus the k-th one.

    | Symbol | Meaning |
    |---|---|
    | $\alpha$ | shape parameter |
    | $\beta$ | rate parameter |
    | $\Gamma(\alpha)$ | Gamma function |

    - **Mean**: $\alpha / \beta$
    - **Variance**: $\alpha / \beta^2$
    - **Special cases**: $\text{Gamma}(1, \lambda) = \text{Exp}(\lambda)$; $\text{Gamma}(k/2, 1/2) = \chi^2_k$

    Gamma(2, 1) has mean 2. Gamma(10, 5) has mean 2 but is more concentrated (lower variance).

    ### The Exponential Family

    Many common distributions belong to the **exponential family**, unified by a canonical form where the sufficient statistics and natural parameters factor cleanly:

    $$p(x \mid \boldsymbol{\eta}) = h(x) \exp\left(\boldsymbol{\eta}^T \mathbf{T}(x) - A(\boldsymbol{\eta})\right)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Instead of memorising a separate formula for Gaussian, Poisson, Bernoulli, and
        Beta, the exponential family gives you one master template. The four ingredients
        are: h(x), a fixed base function of the data; T(x), a summary statistic that
        captures everything the parameters need from the data (for Gaussian this is just
        x and x²); η, the natural parameters (like log-odds for Bernoulli or log-rate
        for Poisson); and A(η), the log-partition function that acts as a normalizing
        constant. The dot product η^T T(x) in the exponent is what links parameters to
        data. Setting different values of η and T gives you a different distribution.
        The payoff: once you know a distribution is in the exponential family, you
        immediately get conjugate priors, sufficient statistics, and a convex log-
        likelihood "for free" — no separate derivation needed for each distribution.

    | Symbol | Meaning |
    |---|---|
    | $\boldsymbol{\eta}$ | natural (canonical) parameters |
    | $\mathbf{T}(x)$ | sufficient statistics |
    | $A(\boldsymbol{\eta})$ | log-partition function (normalizer) |
    | $h(x)$ | base measure |

    | Distribution | $\eta$ | $T(x)$ | $A(\eta)$ |
    |---|---|---|---|
    | Bernoulli | $\log\frac{p}{1-p}$ | $x$ | $\log(1+e^\eta)$ |
    | Gaussian (known $\sigma^2$) | $\mu/\sigma^2$ | $x$ | $\mu^2/(2\sigma^2)$ |
    | Poisson | $\log\lambda$ | $x$ | $e^\eta$ |

    **Why it matters**: Exponential family distributions have conjugate priors, admit natural sufficient statistics, and yield convex log-likelihoods — making estimation tractable.

    ### Moments

    The $k$-th **moment** of a random variable $X$ is $\mathbb{E}[X^k]$. The $k$-th **central moment** is $\mathbb{E}[(X - \mu)^k]$.

    Key derived quantities:
    - **Mean**: $\mu = \mathbb{E}[X]$ (first moment)
    - **Variance**: $\sigma^2 = \mathbb{E}[(X-\mu)^2]$ (second central moment)
    - **Skewness**: $\gamma_1 = \mathbb{E}\left[\left(\frac{X-\mu}{\sigma}\right)^3\right]$ (asymmetry)
    - **Kurtosis**: $\gamma_2 = \mathbb{E}\left[\left(\frac{X-\mu}{\sigma}\right)^4\right]$ (tail heaviness; Gaussian has $\gamma_2 = 3$)

    The **moment generating function** (MGF) $M_X(t) = \mathbb{E}[e^{tX}]$ uniquely determines the distribution and generates moments via $\mathbb{E}[X^k] = M_X^{(k)}(0)$.

    ### Central Limit Theorem (CLT)

    The CLT says sample means converge to a Gaussian regardless of the underlying distribution — this is why the Gaussian is everywhere:

    $$\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1) \quad \text{as } n \to \infty$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Take any random variable you like — it could be shaped like a triangle, a step,
        a ramp, or anything. Average n independent samples. The CLT says: as n grows,
        the distribution of those averages always looks more and more like a bell curve
        centred at the true mean μ. The formula standardises the average: subtract the
        true mean and divide by the standard error σ/√n. The result converges to a
        standard Normal (mean 0, variance 1). Two things to notice: (1) the denominator
        σ/√n shrinks as n grows, meaning the bell gets narrower — you become more and
        more certain of the true mean with more samples. (2) The convergence is in
        distribution — the bell approximation gets better, not perfect. This theorem
        justifies using a Gaussian for confidence intervals, t-tests, and the distribution
        of any averaged quantity in ML — including gradients averaged over mini-batches.

    where $\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$. Even if your data is exponential (skewed), the mean of 30 samples is approximately Normal.

    **Implications for ML**:
    - Justifies Gaussian assumptions for averages and estimators
    - Underlies confidence intervals and hypothesis tests
    - Explains why batch normalization works (centralizes activations)

    ### Conjugate Priors Table

    | Likelihood | Conjugate Prior | Posterior |
    |---|---|---|
    | Bernoulli / Binomial | Beta$(\alpha, \beta)$ | Beta$(\alpha + k, \beta + n - k)$ |
    | Poisson | Gamma$(\alpha, \beta)$ | Gamma$(\alpha + \sum x_i, \beta + n)$ |
    | Gaussian (known $\sigma^2$) | $\mathcal{N}(\mu_0, \sigma_0^2)$ | $\mathcal{N}(\mu_n, \sigma_n^2)$ with updated params |
    | Gaussian (known $\mu$) | Inv-Gamma$(\alpha, \beta)$ | Inv-Gamma$(\alpha + n/2, \beta + \sum(x_i-\mu)^2/2)$ |
    | Multinomial | Dirichlet$(\boldsymbol{\alpha})$ | Dirichlet$(\boldsymbol{\alpha} + \mathbf{n})$ |

## Visual Explanation

```mermaid
graph TD
    subgraph "Discrete Distributions"
        D1["Bernoulli<br/>Single binary trial"]
        D2["Binomial<br/>n Bernoulli trials"]
        D3["Categorical<br/>K outcomes, 1 trial"]
        D4["Multinomial<br/>K outcomes, n trials"]
        D5["Poisson<br/>Count data"]
        D6["Geometric<br/>Trials until success"]
    end

    subgraph "Continuous Distributions"
        C1["Gaussian<br/>Bell curve"]
        C2["Uniform<br/>Flat"]
        C3["Exponential<br/>Waiting time"]
        C4["Beta<br/>Probabilities"]
        C5["Gamma<br/>Positive reals"]
    end

    subgraph "Unifying Framework"
        EF["Exponential Family<br/>p(x|η) = h(x)exp(ηᵀT(x) - A(η))"]
    end

    D1 -->|"n trials"| D2
    D3 -->|"n trials"| D4
    D1 --> D3
    D5 -->|"limit"| C1
    D2 -->|"limit"| C1
    C1 --> EF
    D1 --> EF
    D5 --> EF
    C3 --> C5
    C4 -->|"conjugate to"| D1
    C5 -->|"conjugate to"| D5

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **Bernoulli**: $P(X=k) = p^k(1-p)^{1-k}$, mean $p$, variance $p(1-p)$
2. **Binomial**: $P(X=k) = \binom{n}{k}p^k(1-p)^{n-k}$, mean $np$
3. **Poisson**: $P(X=k) = \frac{\lambda^k e^{-\lambda}}{k!}$, mean $=$ variance $= \lambda$
4. **Gaussian**: $f(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$
5. **Multivariate Gaussian**: $f(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^T\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$
6. **Beta**: $f(x) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}$, mean $\frac{\alpha}{\alpha+\beta}$
7. **Exponential family**: $p(x\mid\boldsymbol{\eta}) = h(x)\exp(\boldsymbol{\eta}^T\mathbf{T}(x) - A(\boldsymbol{\eta}))$
8. **CLT**: $\frac{\bar{X}_n - \mu}{\sigma/\sqrt{n}} \xrightarrow{d} \mathcal{N}(0,1)$
9. **MGF**: $M_X(t) = \mathbb{E}[e^{tX}]$, moments from $M_X^{(k)}(0)$

<div class="equation-explorer" data-fn="(1/(s*Math.sqrt(2*Math.PI)))*Math.exp(-0.5*Math.pow((x-m)/s,2))" data-label="Gaussian PDF: f(x) = (1/σ√2π) exp(-(x-μ)²/2σ²)" data-xmin="-6" data-xmax="6" data-ymin="0" data-ymax="1" data-params='[{"name":"m","min":-3,"max":3,"default":0,"step":0.1,"label":"μ (mean)"},{"name":"s","min":0.1,"max":3,"default":1,"step":0.05,"label":"σ (std dev)"}]'></div>

## Code Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from typing import Tuple, List

def plot_discrete_distributions():
    """Visualize key discrete distributions side by side."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Bernoulli
    x = [0, 1]
    p = 0.7
    axes[0, 0].bar(x, [1 - p, p], color='steelblue')
    axes[0, 0].set_title(f"Bernoulli(p={p})")
    axes[0, 0].set_xticks(x)

    # Binomial
    n, p = 20, 0.3
    x = np.arange(0, n + 1)
    axes[0, 1].bar(x, stats.binom.pmf(x, n, p), color='steelblue')
    axes[0, 1].set_title(f"Binomial(n={n}, p={p})")

    # Poisson
    lam = 5
    x = np.arange(0, 20)
    axes[0, 2].bar(x, stats.poisson.pmf(x, lam), color='steelblue')
    axes[0, 2].set_title(f"Poisson(λ={lam})")

    # Geometric
    p = 0.3
    x = np.arange(1, 15)
    axes[1, 0].bar(x, stats.geom.pmf(x, p), color='steelblue')
    axes[1, 0].set_title(f"Geometric(p={p})")

    # Multinomial (2D heatmap)
    pvals = [0.2, 0.3, 0.5]
    axes[1, 1].bar(range(3), pvals, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    axes[1, 1].set_title("Categorical(K=3)")
    axes[1, 1].set_xticks(range(3))

    axes[1, 2].axis('off')
    plt.tight_layout()
    plt.savefig("discrete_distributions.png", dpi=150)
    plt.show()

def plot_continuous_distributions():
    """Visualize key continuous distributions."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    x = np.linspace(-5, 5, 1000)

    # Gaussian variants
    for mu, sigma, label in [(0, 1, "N(0,1)"), (0, 2, "N(0,4)"), (2, 1, "N(2,1)")]:
        axes[0, 0].plot(x, stats.norm.pdf(x, mu, sigma), label=label)
    axes[0, 0].set_title("Gaussian")
    axes[0, 0].legend()

    # Uniform
    x_u = np.linspace(-1, 3, 1000)
    axes[0, 1].fill_between(x_u, stats.uniform.pdf(x_u, 0, 2), alpha=0.5)
    axes[0, 1].set_title("Uniform(0, 2)")

    # Exponential
    x_e = np.linspace(0, 5, 1000)
    for lam in [0.5, 1, 2]:
        axes[0, 2].plot(x_e, stats.expon.pdf(x_e, scale=1/lam), label=f"λ={lam}")
    axes[0, 2].set_title("Exponential")
    axes[0, 2].legend()

    # Beta
    x_b = np.linspace(0, 1, 1000)
    for a, b in [(1, 1), (2, 5), (5, 2), (2, 2)]:
        axes[1, 0].plot(x_b, stats.beta.pdf(x_b, a, b), label=f"B({a},{b})")
    axes[1, 0].set_title("Beta")
    axes[1, 0].legend()

    # Gamma
    x_g = np.linspace(0, 10, 1000)
    for a, b in [(1, 1), (2, 1), (3, 1), (2, 2)]:
        axes[1, 1].plot(x_g, stats.gamma.pdf(x_g, a, scale=1/b), label=f"Γ({a},{b})")
    axes[1, 1].set_title("Gamma")
    axes[1, 1].legend()

    # CLT demonstration
    np.random.seed(42)
    sample_means = [np.mean(np.random.exponential(2, 30)) for _ in range(10000)]
    axes[1, 2].hist(sample_means, bins=50, density=True, alpha=0.7, color='steelblue')
    mu, sigma = np.mean(sample_means), np.std(sample_means)
    x_clt = np.linspace(mu - 4*sigma, mu + 4*sigma, 1000)
    axes[1, 2].plot(x_clt, stats.norm.pdf(x_clt, mu, sigma), 'r-', lw=2)
    axes[1, 2].set_title("CLT: Mean of 30 Exp(0.5) samples")

    plt.tight_layout()
    plt.savefig("continuous_distributions.png", dpi=150)
    plt.show()

def conjugate_update_demo():
    """Demonstrate conjugate prior updates for Beta-Binomial."""
    # Prior: Beta(2, 2) — mild belief in fair coin
    alpha_prior, beta_prior = 2, 2

    # Observe 7 heads, 3 tails
    heads, tails = 7, 3
    alpha_post = alpha_prior + heads
    beta_post = beta_prior + tails

    x = np.linspace(0, 1, 1000)
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(x, stats.beta.pdf(x, alpha_prior, beta_prior),
            'b--', lw=2, label=f"Prior: Beta({alpha_prior},{beta_prior})")
    ax.plot(x, stats.beta.pdf(x, alpha_post, beta_post),
            'r-', lw=2, label=f"Posterior: Beta({alpha_post},{beta_post})")

    ax.axvline(x=heads / (heads + tails), color='green', linestyle=':',
               label=f"MLE = {heads/(heads+tails):.2f}")
    ax.set_xlabel("θ (probability of heads)")
    ax.set_ylabel("Density")
    ax.set_title("Beta-Binomial Conjugate Update")
    ax.legend()
    plt.tight_layout()
    plt.savefig("conjugate_update.png", dpi=150)
    plt.show()

    print(f"Prior mean: {alpha_prior/(alpha_prior+beta_prior):.3f}")
    print(f"Posterior mean: {alpha_post/(alpha_post+beta_post):.3f}")
    print(f"MLE: {heads/(heads+tails):.3f}")

def demo_all():
    """Run all demonstrations."""
    plot_discrete_distributions()
    plot_continuous_distributions()
    conjugate_update_demo()

if __name__ == "__main__":
    demo_all()
```

## Interview Angle

!!! info "What Interviewers Look For"
    - **"Why do we assume Gaussian noise in linear regression?"** Because it maximizes entropy given a fixed mean and variance, and it makes the MLE equivalent to least squares. Also, CLT justifies it for aggregated noise sources.
    - **"When would you use a Beta prior?"** When modeling probabilities or proportions. It's the conjugate prior for Bernoulli/Binomial, enabling closed-form posterior updates.
    - **"What's the relationship between Poisson and Exponential?"** Poisson counts events in a fixed interval; Exponential models time between events. If events follow Poisson(λ), inter-event times are Exponential(λ).
    - **"Explain the exponential family and why it matters."** Unified framework admitting conjugate priors, sufficient statistics, and convex MLE. Most standard distributions are members.
    - **"State the CLT. Why is it important for ML?"** Sample means of i.i.d. variables converge to Gaussian regardless of the underlying distribution. Justifies Gaussian assumptions for estimators and confidence intervals.

## Common Follow-Up Questions

!!! question "Q1: What happens to the CLT when the data has infinite variance?"
    The classical CLT requires finite variance. For heavy-tailed distributions (e.g., Cauchy), the sample mean does not converge to a Gaussian. Instead, the **Generalized CLT** applies: sums of i.i.d. variables from distributions in the domain of attraction of a stable law converge to that stable law (which may not be Gaussian).

!!! question "Q2: Why is the Gaussian so prevalent in ML beyond the CLT?"
    Three reasons: (1) **Maximum entropy** — it makes the fewest assumptions beyond mean and variance. (2) **Mathematical convenience** — it's closed under marginalization, conditioning, and linear transformation. (3) **Central role in exponential family** — conjugate priors, sufficient statistics, and convex optimization all work cleanly.

!!! question "Q3: When would you use a Dirichlet distribution?"
    As a prior for multinomial parameters (e.g., topic proportions in LDA, class probabilities in classification). It's the multivariate generalization of Beta — a distribution over the probability simplex.

!!! question "Q4: What's the difference between Gamma and Exponential distributions?"
    Exponential is a special case of Gamma with shape $\alpha = 1$. Gamma models the sum of $\alpha$ independent Exponential random variables (Erlang distribution when $\alpha$ is integer). Use Gamma when you need more flexibility in shape than Exponential provides.

## Common Mistakes & Misconceptions

!!! warning "Common Pitfalls"
    - **Confusing Binomial and Multinomial**: Binomial has 2 outcomes; Multinomial generalizes to $K$ outcomes. Don't use Binomial for multi-class problems.
    - **Assuming Poisson for all count data**: Poisson assumes mean = variance (equidispersion). For overdispersed data ($\text{Var} > \text{mean}$), use Negative Binomial instead.
    - **Confusing PDF with probability**: For continuous distributions, $f(x)$ is a density, not a probability. $P(X = x) = 0$ for any specific $x$; only intervals have positive probability.
    - **Misapplying the CLT**: CLT requires i.i.d. and finite variance. Correlated data, heavy tails, or small samples can invalidate it.
    - **Thinking all symmetric distributions are Gaussian**: Student's $t$, uniform, and Laplace are symmetric but not Gaussian. The Gaussian is uniquely determined by its mean and variance among the exponential family.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"distributions","label":"Distributions","url":"./"},"next":[{"id":"bayesian-inference","label":"Bayesian Inference","url":"bayesian-inference.md"},{"id":"estimation-theory","label":"Estimation Theory","url":"estimation-theory.md"}],"prereqs":[{"id":"probability-fundamentals","label":"Probability Fundamentals","url":"probability-fundamentals.md","desc":"Probability axioms and rules"}],"related":[{"id":"linear-regression","label":"Linear Regression","url":"../../ml-fundamentals/supervised-learning/linear-regression.md","desc":"Gaussian noise and least squares"},{"id":"entropy-kl","label":"Entropy &amp; KL Divergence","url":"../information-theory/entropy-kl-divergence.md","desc":"Maximum entropy characterization"}]}'></div>

## References

1. Bishop, C.M. (2006). *Pattern Recognition and Machine Learning*, Chapter 2. Springer.
2. Murphy, K.P. (2012). *Machine Learning: A Probabilistic Perspective*, Chapter 2–3. MIT Press.
3. Casella, G. & Berger, R.L. (2002). *Statistical Inference*, Chapter 3. Cengage.
4. Kotz, S. & Nadarajah, S. (2004). *Multivariate t Distributions and Their Applications*. Cambridge University Press.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the relationship between the Poisson and Exponential distributions?", "options": ["They are the same distribution with different parameters", "Poisson counts events in a fixed interval; Exponential models time between events in a Poisson process", "Exponential is the continuous limit of Poisson", "They are conjugate priors for each other"], "correct": 1, "explanation": "If events follow a Poisson(λ) process (counting events per interval), the inter-event times follow an Exponential(λ) distribution. Poisson is discrete (counts); Exponential is continuous (waiting times). They model the same process from different perspectives."}, {"question": "Why is the Gaussian distribution considered the maximum entropy distribution among distributions with fixed mean and variance?", "options": ["It has the thinnest tails of any distribution", "It makes the fewest assumptions beyond the specified mean and variance, assigning the most spread-out probability mass possible", "It is the only distribution that can be parameterized by mean and variance", "It is the most computationally tractable distribution"], "correct": 1, "explanation": "Maximum entropy means the Gaussian is the \"least informative\" or most spread-out distribution consistent with fixed first and second moments. This is why it appears naturally as the default assumption when only mean and variance are known — it encodes minimal additional structure."}, {"question": "What condition must hold for the classical Central Limit Theorem to apply?", "options": ["The data must be normally distributed", "The data must be i.i.d. with finite variance", "The sample size must be at least 30", "The data must be symmetric"], "correct": 1, "explanation": "The CLT requires i.i.d. random variables with finite mean and variance. The sample mean converges to a Gaussian regardless of the underlying distribution. For heavy-tailed distributions with infinite variance (e.g., Cauchy), the classical CLT does not apply — the Generalized CLT involving stable distributions is needed instead."}, {"question": "What is the exponential family and why does it matter for ML?", "options": ["It is a family of exponential distributions only", "It is a unified framework for distributions that admit conjugate priors, sufficient statistics, and convex MLE", "It describes only discrete distributions", "It is a method for computing expectations"], "correct": 1, "explanation": "The exponential family includes most common distributions (Bernoulli, Gaussian, Poisson, etc.) in a single canonical form p(x|η) = h(x)exp(ηᵀT(x) - A(η)). Membership in this family guarantees nice properties: conjugate priors exist, natural sufficient statistics simplify inference, and the log-likelihood is convex, making MLE tractable."}]'></div>

<div class="flashcard-deck" data-deck-id="distributions" data-cards='[
  {"front": "What is the relationship between the Poisson and Exponential distributions?", "back": "Poisson counts events in a fixed interval. Exponential models time between events in a Poisson process. They model the same process from different perspectives."},
  {"front": "Why is the Gaussian considered the maximum entropy distribution with fixed mean and variance?", "back": "It makes the fewest assumptions beyond specified mean and variance, assigning the most spread-out probability mass possible while matching those moments."},
  {"front": "What condition must hold for the classical Central Limit Theorem to apply?", "back": "The data must be i.i.d. with finite variance. The sample mean converges to a Gaussian regardless of the underlying distribution."},
  {"front": "What is the exponential family and why does it matter for ML?", "back": "It is a unified framework for distributions (Bernoulli, Gaussian, Poisson, etc.) that admit conjugate priors, sufficient statistics, and convex MLE."},
  {"front": "What is a conjugate prior and why is it useful?", "back": "A conjugate prior ensures the posterior has the same distribution family as the prior. This enables closed-form Bayesian updating without numerical integration."},
  {"front": "What characterizes a heavy-tailed distribution and why does it matter?", "back": "Heavy-tailed distributions have infinite variance (e.g., Cauchy). The classical CLT does not apply; extremal events are more likely than under a Gaussian."}
]'></div>
