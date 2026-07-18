---
title: Estimation Theory
tags:
  - math-foundations
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Estimation Theory

## TL;DR

**Estimation theory** is about finding the best guess for unknown quantities given observed data. **MLE (Maximum Likelihood Estimation)** asks: "What parameter values would make the data I actually observed as probable as possible?" For example, if you flip a coin 100 times and get 60 heads, MLE says the best guess for the coin's bias is 60%. **MAP** is MLE with a starting belief (prior): if you believed the coin was fair, you would adjust the 60% estimate back toward 50%. Surprisingly, adding L2 regularization to a neural network is mathematically equivalent to using a Gaussian (bell-curve) prior belief about the weights — regularization is not a hack, it is Bayesian reasoning.

## Foundational Intuition & Formal Theory

=== "Intuition"

    !!! tip "Estimation as Optimization Meets Statistics"
        Think of estimation as answering: "Given data, what parameter values make this data most plausible?" MLE asks "what parameters maximize the probability of seeing this data?" while MAP asks "what parameters are most probable given both the data and my prior beliefs?" The beautiful insight: adding L2 regularization to your loss function is *exactly* the same as encoding a Gaussian prior belief about your parameters. Regularization isn't a hack — it's principled Bayesian reasoning.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Suppose you see five puddles on the sidewalk and want to guess how much it
        rained. Each puddle tells you something: a big puddle means more rain, a
        small puddle means less. The **likelihood** multiplies the probability of
        each puddle size under a guessed rain amount **θ**. If **θ = 3 mm** and
        puddle 1 is very likely at 3 mm but puddle 2 is very unlikely, the product
        will be small — that rain guess does not fit the data well. If **θ = 5 mm**
        and both puddles are reasonably likely, the product is bigger — a better
        fit. The formula **L(θ) = ∏ p(xᵢ | θ)** chains the "how-well-does-this-
        puddle-fit" scores together for every observation. The guess **θ** that
        makes the product biggest is the one that best explains all the data at
        once. This is the foundation of maximum likelihood estimation.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Multiplying thousands of tiny probabilities together gives a number so small
        it underflows to zero on a computer. Taking the **log** fixes that: the log
        of a product is a sum, so **log p(x₁|θ) + log p(x₂|θ) + …** replaces the
        messy product. This also makes the math cleaner because the log function
        turns the tallest mountain into the same mountain — maximising the product is
        identical to maximising the sum, but the sum is far easier to work with. The
        formula **ℓ(θ) = Σ log p(xᵢ | θ)** is the total log-probability of all
        observations under a guessed parameter **θ**. Find the **θ** that makes
        this sum biggest and you have the maximum likelihood estimate.

    ???+ eli5 "🧸 Explain Like I'm 5"
        You drop a hundred paintballs on a floor and want to find the centre of the
        splatter and how wide it spreads. The log-likelihood for a bell curve
        measures how well a guessed centre **μ** and spread **σ²** explain the
        pattern of splatters — the closer most balls are to the centre, the higher
        the score. Taking the derivative with respect to **μ** and setting it to
        zero leads to one simple answer: the best guess for the centre is the
        average position of all the splatters, **x̄**. Doing the same for **σ²**
        gives the average squared distance from each splatter to that centre. There
        is a catch: dividing by **n** systematically underestimates the true spread
        because the splatters are closer to their own average than to the real
        centre — a small bias that vanishes with more data but matters in small
        samples.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Counting raindrops that hit a window in one minute. If you watch for several
        minutes and record the counts, the Poisson MLE says: the best guess for the
        average rate is simply the average of the counts you observed — the sample
        mean. The formula **λ̂ = x̄** is the same as for Gaussian and Bernoulli,
        which is a surprising pattern: whenever you are estimating the average of
        something, the MLE is just the plain old average of your data. The log-
        likelihood for Poisson uses a factorial term that looks scary, but it drops
        out when you take the derivative, leaving only the simple average. So no
        matter whether you are estimating the centre of a bell curve, the success
        rate of a coin, or the arrival rate of raindrops, the MLE recipe is the same
        — compute the mean of your data.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Imagine you follow a recipe but adjust it to your own taste. The recipe's
        base amounts are the **prior** — what you believe before tasting. The first
        bite is the **data** — it tells you whether the dish needs more salt or less
        spice. MAP estimation blends both: start with the recipe, add the evidence
        from your taste buds, and pick the single best adjustment. The formula says:
        maximise the log-likelihood (how well the adjustment explains your taste
        data) plus the log-prior (how close you stay to the original recipe). The
        evidence term in the denominator just ensures everything stays properly scaled
        but does not affect which adjustment wins. MAP gives you one answer, unlike
        full Bayesian inference which keeps every possible adjustment weighted by
        its plausibility.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Fitting a line is just assuming each dot's scatter around it comes from a bell curve.
        Picture a cloud of scattered dots and a line drawn through them. The likelihood says each dot's
        vertical distance from the line is drawn from a Gaussian, so the best line is the one where the bell
        is tallest at every dot — which means the total squared distance from line to dots is as small as
        possible. Taking the log turns the messy product of many bell-curve heights into a simple sum of
        squared errors, which is why the squared-error loss appears naturally. The formula shows that
        finding the best line is the same as minimising the average squared distance from each dot to the
        line — a clean geometric problem.

    ???+ eli5 "🧸 Explain Like I'm 5"
        A Gaussian prior is a spring that prefers every weight near zero.
        The prior says the chance of a weight of a given size shrinks as the square of its distance from
        zero, exactly like a spring whose pull strengthens the further you stretch it. The dial **τ²** sets
        the spring's stiffness: a small **τ²** means a very stiff spring, so weights barely move from zero;
        a large **τ²** means a loose spring, so weights can roam before being pulled back. Multiply this
        prior by the data likelihood and the MAP estimate balances "explain the data well" against "don't
        stretch the spring too far" — which is exactly what Ridge regression does.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The chain of equations above tells one story: "regularisation is just a
        prior in disguise." The log-prior **−||w||²/(2τ²)** penalises large
        weights — it is a Gaussian bell centred at zero that says "weights should
        be small unless the data screams otherwise." The MAP objective mixes this
        penalty with the squared-error loss from the data. When you drop constants
        and rearrange, the two pieces merge into a single objective:
        **||y − Xw||² + λ||w||²**, where **λ = σ²/τ²**. That is exactly Ridge
        regression: prediction error plus a stiffness term that shrinks every
        weight toward zero. A smaller **τ²** (stronger belief that weights are
        tiny) makes **λ** bigger, pushing the weights harder. A larger **τ²** lets
        weights roam freely, which is why Ridge with small **λ** behaves like plain
        least squares. The closed-form solution **(X^T X + λI)^{−1} X^T y** is
        always available — no iterative optimisation needed.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Picture a tightrope walker holding a long balancing pole. Without the pole,
        even a tiny gust of wind knocks them off — this is the unregularised least
        squares solution, which can be extremely wobbly when you have many correlated
        features. The pole is the L2 penalty: it adds a cost for any large weight,
        forcing the walker to distribute their balance across many small corrections
        instead of betting everything on one big lean. The formula says: minimise the
        sum of the squared prediction errors plus the squared length of the weight
        vector times **λ** which controls how stiff the pole is. A larger **λ** means
        a stiffer pole — stronger regularisation, smaller weights, and less wobble at
        the cost of a slightly off-centre average position.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Bias is whether your estimator leans in a consistent direction.
        Picture stepping on a bathroom scale every morning. If it consistently reads 2 kg too heavy, the
        scale is **biased** by +2 kg. The formula **Bias = E[θ̂] − θ** says: take the average of all your
        readings over many days and subtract the true weight. A positive bias means the scale overestimates
        on average; a negative bias means it underestimates. An unbiased scale is not always right — it can
        be off by a lot on any single day — but its average reading matches the truth. Bias tells you whether
        the scale leans, not whether any one reading is close.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Bias is your average aim error across many guesses.
        Suppose you guess the weight of a pumpkin at a fair. If you always say 5 kg when it is really 4 kg,
        your guess is **biased** by +1 kg. The formula for bias is simply your average guess minus the true
        weight: positive means overestimate, negative means underestimate, zero means you are right on
        average. An unbiased estimator is not necessarily correct every time — it just does not lean in any
        direction over many tries. The variance formula then measures how much your guesses bounce around
        from one pumpkin to the next, even when your average aim is perfect.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Throw darts at a board. **Variance** measures how wide the cluster of
        darts is — a tight cluster means low variance, a scattered spray means high
        variance, regardless of where the bullseye is. **MSE** measures the average
        squared distance from each dart to the bullseye, combining two problems:
        off-centre aim (bias) and scattered throws (variance). The formula
        **MSE = Bias² + Variance** says total error splits cleanly into these two
        pieces. A biased archer who always hits the same spot off-centre can beat
        an unbiased archer whose darts fly everywhere, because the squared bias
        term may be small while the variance term is huge. This is why choosing an
        estimator is not just about removing bias — sometimes accepting a little
        bias in exchange for much lower variance gives a better overall result.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Total error splits cleanly into two separate problems: off-centre aim and scattered throws.
        Picture shooting arrows at a target. **Bias** is how far your average arrow lands from the bullseye
        — if every arrow lands left of centre, your aim is biased. **Variance** is how spread out your arrows
        are — if they scatter all over, your aim is wobbly. The **Mean Squared Error** combines both into the
        total distance from the bullseye. The formula **MSE = Bias² + Variance** says total error is the
        square of how off-centre you are plus how much you wobble. A biased archer who always hits the same
        off-centre spot can beat an unbiased archer whose arrows fly everywhere — which is why biased
        estimators like Ridge can have lower total error.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Fisher information is like the sharpness of a magnifying glass focused on
        the true parameter. If the log-likelihood curve has a razor-sharp peak at
        the true **θ**, even a tiny nudge away from **θ** causes a big drop in
        likelihood — the data strongly tells you where **θ** must be. The formula
        **I(θ) = E[(∂ log p / ∂θ)²]** measures this sharpness: it is the average
        squared slope of the log-likelihood. Steep slopes mean high information.
        A flat curve means the data barely distinguishes one **θ** from another,
        so your estimate will wobble. The equivalent second-derivative form
        **−E[∂² log p / ∂θ²]** measures curvature — a sharply curved peak also
        indicates high information. More data multiplies the information by **n**,
        making the peak even sharper and the estimate more precise.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Think of Fisher information like the resolution of a magnifying glass.
        A low-resolution lens blurs everything together — you cannot tell two nearby
        specks apart. A high-resolution lens shows sharp detail. Fisher information
        measures exactly that: how sharply the log-likelihood peaks around the true
        parameter. If the peak is razor-sharp, even a tiny change in the parameter
        causes a big change in the likelihood — you have lots of information and can
        estimate very precisely. If the peak is a flat plateau, many different
        parameter values are almost equally plausible, so your estimate wobbles. The
        formula computes this sharpness as the average curvature of the log-likelihood:
        more curvature = more information = tighter estimates.

    ???+ eli5 "🧸 Explain Like I'm 5"
        No unbiased estimator can beat a hard floor set by the data's information.
        Picture a high-jump bar that can never be lowered below a certain height — no athlete, however
        talented, can clear a lower bar. The Cramér-Rao bound is that bar for estimation: **Var(θ̂) ≥
        1/(nI(θ))** says no unbiased estimator can have variance below one divided by the total Fisher
        information **nI(θ)**. Fisher information grows with the number of observations **n** and with how
        sharply the data constrains **θ**, so more and better data lowers the bar. An estimator that lands
        exactly on the bar — like the sample mean for a bell curve — is **efficient** because it squeezes
        every drop of information from the data.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The bound is a limit on how precisely you can ever estimate, no matter your method.
        Picture a high-jump competition where the bar starts low and keeps rising. The Cramér-Rao bound is
        the lowest the bar can ever go — no matter how good you are, you cannot jump lower than this
        minimum. The formula says: the variance of any fair estimator must be at least one divided by the
        total Fisher information. Total Fisher information is how much the data tells you about what you are
        measuring: more data means more information, which pushes the bar lower and lets you estimate more
        precisely. An estimator that hits this bar exactly — the sample mean for a bell curve, for example
        — is called "efficient" because it makes the best possible use of every data point.

=== "Formal"

    ### Maximum Likelihood Estimation (MLE)

    Given i.i.d. data $\mathcal{D} = \{x_1, \ldots, x_n\}$ from distribution $p(x \mid \theta)$, the **likelihood function** quantifies how probable the data is for each parameter value.

    $$L(\theta) = p(\mathcal{D} \mid \theta) = \prod_{i=1}^n p(x_i \mid \theta)$$

    The likelihood function captures how probable the observed data is for each parameter value.

    | Symbol | Meaning |
    |---|---|
    | $\mathcal{D}$ | observed data |
    | $\theta$ | parameter(s) to estimate |
    | $p(x \mid \theta)$ | probability density of one data point given $\theta$ |

    The likelihood multiplies the probability of each data point — this product form is what makes the log transform so convenient.

    The **log-likelihood** converts the product to a sum, which is easier to work with and numerically stable:

    $$\ell(\theta) = \log L(\theta) = \sum_{i=1}^n \log p(x_i \mid \theta)$$

    MLE finds the parameter that maximizes the log-likelihood — the value that makes the data most probable:

    $$\hat{\theta}_{\text{MLE}} = \arg\max_\theta \, \ell(\theta) = \arg\max_\theta \sum_{i=1}^n \log p(x_i \mid \theta)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Imagine you're a chef trying to figure out the secret recipe that produced a dish you
        tasted. You have a list of possible recipes, and for each one you calculate the
        probability it would produce exactly the flavors you experienced. The likelihood L(θ)
        is that probability score — high score means this recipe could plausibly have made
        what you tasted. Since multiplying many tiny probabilities together causes numerical
        underflow, we take the log and add instead of multiply — same winner, easier math.
        MLE simply picks the recipe with the highest log-score: the one that makes your
        observed tasting experience most probable. No prior assumptions about which recipe
        was likely — just "which parameter best explains what I actually saw?"

    For a Gaussian distribution, the MLE has a simple closed-form solution.

    #### MLE for Gaussian

    For $x_i \sim \mathcal{N}(\mu, \sigma^2)$, the log-likelihood captures the fit via squared error:

    $$\ell(\mu, \sigma^2) = -\frac{n}{2}\log(2\pi) - \frac{n}{2}\log\sigma^2 - \frac{1}{2\sigma^2}\sum_{i=1}^n (x_i - \mu)^2$$

    Setting the derivative w.r.t. $\mu$ to zero gives the sample mean — intuitively, the center of the data that minimizes total squared distance:

    $$\frac{1}{\sigma^2}\sum_{i=1}^n (x_i - \mu) = 0 \implies \boxed{\hat{\mu}_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^n x_i = \bar{x}}$$

    For $\mu = 5$, $\sigma = 2$, and $n = 100$ data points, $\hat{\mu}_{\text{MLE}}$ will be close to 5 with standard error $\sigma/\sqrt{n} = 0.2$.

    Setting the derivative w.r.t. $\sigma^2$ to zero gives the MLE variance — the average squared deviation from the mean:

    $$-\frac{n}{2\sigma^2} + \frac{1}{2\sigma^4}\sum_{i=1}^n (x_i - \mu)^2 = 0 \implies \boxed{\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Picture darts thrown at a board. The Gaussian log-likelihood is a score that goes up
        when darts land close to the center (μ) and down when they land far away. To find
        the best center, pick the point that minimizes the total distance — that's just the
        average of where all the darts landed (sample mean). To find the best spread, measure
        the average squared distance of each dart from that center. The MLE variance divides
        by n (not n−1), which slightly underestimates the true spread because you measured
        distance from the estimated center — and the center was chosen to be as close as
        possible to your darts, so distances look artificially small. That's why textbooks
        use n−1 (Bessel's correction) to get an unbiased estimate of spread.

    This is the **biased** estimator (divides by $n$, not $n-1$). For $n=10$, it systematically underestimates the true variance by about 10%.

    #### MLE for Bernoulli

    For $x_i \sim \text{Bernoulli}(p)$, the log-likelihood sums the log-probabilities of each outcome:

    $$\ell(p) = \sum_{i=1}^n [x_i \log p + (1-x_i) \log(1-p)]$$

    Differentiating and solving gives the sample proportion:

    $$\sum_{i=1}^n \frac{x_i}{p} - \frac{n - \sum x_i}{1-p} = 0 \implies \boxed{\hat{p}_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^n x_i = \bar{x}}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Each flip is either heads (1) or tails (0). The log-likelihood adds up the
        log-probability of each observed outcome — log(p) for each head, log(1−p) for each
        tail. To find the p that makes the total score highest, ask: at what p do the
        "pushes toward higher p" (from the heads) exactly balance the "pushes toward lower
        p" (from the tails)? The answer is simply the fraction of heads. If you saw 73 heads
        in 100 flips, no other guess for p scores higher than 0.73 — that's where the
        log-likelihood peaks.

    If 73 out of 100 users click, $\hat{p}_{\text{MLE}} = 0.73$.

    #### MLE for Poisson

    For $x_i \sim \text{Poisson}(\lambda)$, the log-likelihood involves a factorial term that's constant w.r.t. $\lambda$:

    $$\ell(\lambda) = \sum_{i=1}^n [x_i \log\lambda - \lambda - \log(x_i!)]$$

    Solving $\frac{d\ell}{d\lambda} = 0$:

    $$\frac{\sum x_i}{\lambda} - n = 0 \implies \boxed{\hat{\lambda}_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^n x_i = \bar{x}}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The Poisson distribution asks: "how many events happen per time slot?" The log-
        likelihood rewards guesses that are consistent with what you observed — x_i log λ
        goes up when λ matches high counts, −λ penalizes guessing too high when counts were
        low. At the peak, the expected count per slot (λ) equals the actual average count
        per slot. Identical conclusion to the coin flip: the MLE rate is just the sample
        mean. Whether you're counting bus arrivals or website clicks, your best unbiased
        guess for the rate is simply the observed average.

    The MLE for all three distributions (Gaussian, Bernoulli, Poisson) is the sample mean — different distributions share this property when the mean is the parameter of interest. If the average page view count is 3.5 per day, the MLE rate is $\hat{\lambda} = 3.5$.

    ### Maximum A Posteriori (MAP) Estimation

    MAP incorporates a prior belief $p(\theta)$ and finds the single parameter value that is most probable given both the data and that prior:

    $$\hat{\theta}_{\text{MAP}} = \arg\max_\theta \, p(\theta \mid \mathcal{D}) = \arg\max_\theta \left[\log p(\mathcal{D} \mid \theta) + \log p(\theta)\right]$$

    ($\arg\max$ means "the value that makes the expression biggest.") To see why this is a sum of two logs, apply Bayes' theorem: the log posterior equals log likelihood + log prior − a constant. Since the constant doesn't depend on $\theta$, you can ignore it when maximizing:

    $$\underbrace{\log p(\theta \mid \mathcal{D})}_{\text{log posterior}} = \underbrace{\log p(\mathcal{D} \mid \theta)}_{\text{log likelihood}} + \underbrace{\log p(\theta)}_{\text{log prior}} - \underbrace{\log p(\mathcal{D})}_{\text{constant: ignore when optimizing}}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Think of MAP as a detective who has two sources of evidence: what the crime scene
        shows (the data, captured by the likelihood) and their background suspicion built
        from years of casework (the prior). MLE only looks at the crime scene. MAP adds: "and
        how plausible was this suspect before I saw the scene?" The decomposition says the
        log posterior is just the sum of those two scores minus a fixed number (the log
        evidence) that's the same for every suspect — so it doesn't change who ranks highest.
        The evidence term is like the total pool of cases: it normalizes everything but you
        can ignore it when picking the best suspect. The winner is whoever scores highest on
        (fits the data) + (was plausible beforehand).

    So MAP = maximize (how well the data is explained) + (how plausible the parameter was in the first place). The evidence term $\log p(\mathcal{D})$ is a fixed number that doesn't change which $\theta$ wins.

    ### L2 Regularization = MAP with Gaussian Prior

    **Theorem**: Ridge regression ($L2$ penalty) is equivalent to MAP estimation with a Gaussian prior on the weights. This is the key connection between statistics and ML practice.

    **Proof**: Start with linear regression: predictions are $\mathbf{X}\mathbf{w}$ (the data matrix $\mathbf{X}$ times the weight vector $\mathbf{w}$), and each error $\epsilon_i$ is drawn from a Gaussian with variance $\sigma^2$. The likelihood — how probable the targets $\mathbf{y}$ are given weights $\mathbf{w}$ — multiplies a Gaussian at each data point:

    $$p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}) = \prod_{i=1}^n \mathcal{N}(y_i \mid \mathbf{x}_i^\top\mathbf{w}, \sigma^2)$$

    Taking the log of this product (which turns multiplication into addition) gives the squared-error loss — the constants drop when maximizing:

    $$\log p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2$$

    Now add a Gaussian prior on $\mathbf{w}$ — a bell curve centered at zero that says "weights should be small unless the data strongly argues otherwise":

    $$p(\mathbf{w}) = \mathcal{N}(\mathbf{w} \mid \mathbf{0}, \tau^2 \mathbf{I})$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Think of fitting a line to noisy height-vs-weight data. The likelihood says "pick
        weights w that make the predictions close to the actual values" — which is just
        minimizing squared errors. Taking the log turns the Gaussian product into a sum of
        squared errors. The Gaussian prior says "I expect weights to be small unless the
        data strongly argues otherwise" — it's a bell curve centered at zero. Small τ²
        means the prior is tight: it pulls weights hard toward zero. Large τ² means the
        prior is loose: it barely resists large weights. Put these together: the MAP fit
        has to be good at predicting (low error) while keeping weights small (close to prior
        center). This is exactly the tug-of-war that defines ridge regression.

    | Symbol | Meaning |
    |---|---|
    | $\tau^2$ | prior variance — how large weights are expected to be; large $\tau^2$ = weak prior, small $\tau^2$ = strong pull toward zero |
    | $\mathbf{I}$ | identity matrix — weights are treated as independent (no correlations in the prior) |

    The log-prior is just a penalty on the sum of squared weights ($\|\mathbf{w}\|^2 = \sum_j w_j^2$), plus constants:

    $$\log p(\mathbf{w}) = -\frac{1}{2\tau^2}\|\mathbf{w}\|^2 + \text{constant}$$

    The MAP objective adds log-likelihood and log-prior. Dropping all constants (they don't affect which $\mathbf{w}$ wins), maximizing the MAP is the same as minimizing a regularized squared error:

    $$\hat{\mathbf{w}}_{\text{MAP}} = \arg\min_\mathbf{w} \left[\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2 + \frac{\sigma^2}{\tau^2}\|\mathbf{w}\|^2\right]$$

    Setting $\lambda = \sigma^2 / \tau^2$ gives exactly the ridge regression objective, with the closed-form solution:

    $$\boxed{\hat{\mathbf{w}}_{\text{MAP}} = (\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The log-prior is a penalty: the bigger the weights, the lower the prior score. When
        you add log-likelihood and log-prior and flip signs (maximizing the sum becomes
        minimizing the negative), the penalty term becomes λ times the sum of squared
        weights. So the MAP optimization is: minimize prediction errors + λ × (weight size).
        The ratio λ = σ²/τ² tells you how noisy the data is versus how strongly you believe
        weights should be small — noisy data (large σ²) means you lean more on the prior
        shrinkage. The closed-form solution adds λI to the X'X matrix before inverting.
        That λI "inflates" the diagonal, which prevents the matrix from being singular even
        when you have more features than data points — ridge regression is also a numerical
        fix for underdetermined systems.

    This is ridge regression. The regularization strength $\lambda = \sigma^2 / \tau^2$ is the ratio of noise variance to prior variance — stronger belief that weights are small (smaller $\tau^2$) gives larger $\lambda$ and heavier regularization. If $\sigma^2 = 1$ and $\tau^2 = 0.1$, then $\lambda = 10$.

    Similarly, **L1 regularization** (Lasso) corresponds to MAP with a **Laplace prior** — a sharper spike at zero that drives some weights all the way to zero, producing sparse solutions.

    ### Bias and Variance of Estimators

    An estimator $\hat{\theta}$ is a function of the data (itself a random variable). Its quality is measured by:

    **Bias** — how far the estimator is from the truth on average:

    $$\text{Bias}(\hat{\theta}) = \mathbb{E}[\hat{\theta}] - \theta$$

    An estimator is **unbiased** if $\text{Bias}(\hat{\theta}) = 0$.

    **Variance** — how much the estimator bounces around from sample to sample:

    $$\text{Var}(\hat{\theta}) = \mathbb{E}[(\hat{\theta} - \mathbb{E}[\hat{\theta}])^2]$$

    **Mean Squared Error** (bias-variance decomposition) combines both into one measure of total error:

    $$\text{MSE}(\hat{\theta}) = \mathbb{E}[(\hat{\theta} - \theta)^2] = \text{Bias}(\hat{\theta})^2 + \text{Var}(\hat{\theta})$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Picture a shooting range. Bias is whether your shots land left or right of the
        bullseye on average — a systematic pull in one direction. Variance is how spread out
        your shots are — even if centered on the bullseye, they might scatter widely. MSE
        combines both: it's the average squared distance from the true target, which accounts
        for both being off-center (bias) and being scattered (variance). A great sniper has
        low bias (shots cluster near center) and low variance (shots cluster near each other).
        You can sometimes trade one for the other: a slightly biased estimator that's much
        less scattered can have lower total MSE than an unbiased but wild one. The MLE for
        variance is slightly biased (divides by n instead of n−1) but that tiny bias often
        beats using n−1 when you only care about total MSE.

    | Estimator | Bias | Variance |
    |---|---|---|
    | $\hat{\mu}_{\text{MLE}} = \bar{x}$ | 0 | $\sigma^2/n$ |
    | $\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum(x_i - \bar{x})^2$ | $-\sigma^2/n$ | $2\sigma^4/(n-1)$ |
    | Unbiased variance ($n-1$) | 0 | $2\sigma^4/(n-1)$ |

    **Examples**:
    - $\hat{\mu}_{\text{MLE}} = \bar{x}$ is unbiased: $\mathbb{E}[\bar{x}] = \mu$
    - $\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum(x_i - \bar{x})^2$ is biased: $\mathbb{E}[\hat{\sigma}^2_{\text{MLE}}] = \frac{n-1}{n}\sigma^2$
    - The unbiased version divides by $n-1$ (Bessel's correction)

    MLE estimators are **asymptotically unbiased** — bias vanishes as sample size grows — and **asymptotically efficient** — they achieve the theoretical minimum variance (Cramér-Rao bound) as $n \to \infty$.

    ### Fisher Information and Cramér-Rao Bound

    The **Fisher information** $\mathcal{I}(\theta)$ measures how sharply the log-likelihood peaks at the true parameter: a sharp peak means the data pinpoints $\theta$ precisely. Mathematically, it's the expected squared slope (or equivalently, the expected curvature) of the log-likelihood:

    $$\mathcal{I}(\theta) = \mathbb{E}\left[\left(\frac{\partial \log p(x \mid \theta)}{\partial \theta}\right)^2\right] = -\mathbb{E}\left[\frac{\partial^2 \log p(x \mid \theta)}{\partial \theta^2}\right]$$

    For $n$ independent, identically distributed (i.i.d.) observations, total Fisher information just multiplies: $n\mathcal{I}(\theta)$. Doubling the sample size doubles what you learn.

    **Cramér-Rao Lower Bound** (CRLB): No matter how clever your estimator, there is a hard floor on how precisely you can estimate $\theta$. For any unbiased estimator $\hat{\theta}$:

    $$\text{Var}(\hat{\theta}) \geq \frac{1}{n\mathcal{I}(\theta)}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Fisher information is how sharply the log-likelihood peaks at the true θ. Imagine
        focusing a camera: if the lens snaps into focus very sharply at one spot, you have
        high Fisher information — the data pinpoints θ precisely. If the focus is gradual
        and blurry across many settings, you have low Fisher information — many θ values
        look about equally likely given the data. The Cramér-Rao bound says: the sharper
        the focus (higher Fisher information), the more precisely you can estimate, and the
        bound scales with n because more photos (data points) always sharpen the focus. No
        algorithm can be more precise than 1/(n·I(θ)) — that's the universe's hard cap on
        estimation precision for that data distribution. Estimators that hit the cap exactly
        (like the sample mean for a Gaussian) are called efficient: they waste no information.

    An estimator that hits this floor exactly is called **efficient** — it extracts the maximum possible information from the data.

    **Concrete example for the Gaussian mean**: Fisher information is $\mathcal{I}(\mu) = 1/\sigma^2$, so the CRLB says $\text{Var}(\hat{\mu}) \geq \sigma^2/n$. The sample mean $\bar{x}$ has exactly this variance — it is the Minimum Variance Unbiased Estimator (MVUE) for $\mu$. If $\sigma=2$ and $n=100$: the bound is $4/100 = 0.04$, and $\bar{x}$ achieves $0.04$ exactly.

## Visual Explanation

```mermaid
graph TD
    subgraph "Estimation Approaches"
        MLE["MLE<br/>θ̂ = argmax P(D|θ)"]
        MAP["MAP<br/>θ̂ = argmax P(θ|D)"]
        FULL["Full Bayesian<br/>P(θ|D) ∝ P(D|θ)P(θ)"]
    end

    subgraph "Regularization Connection"
        L2["L2 / Ridge<br/>||y-Xw||² + λ||w||²"]
        GAUSS_PRIOR["Gaussian Prior<br/>w ~ N(0, τ²I)"]
        L1["L1 / Lasso<br/>||y-Xw||² + λ||w||₁"]
        LAPLACE_PRIOR["Laplace Prior<br/>p(w) ∝ exp(-|w|/b)"]
    end

    subgraph "Estimator Quality"
        BIAS["Bias: E[θ̂] - θ"]
        VAR["Variance: E[(θ̂ - E[θ̂])²]"]
        MSE["MSE = Bias² + Variance"]
        CRLB["Cramér-Rao Bound<br/>Var(θ̂) ≥ 1/(nI(θ))"]
    end

    MAP -->|"drop prior"| MLE
    FULL -->|"point estimate"| MAP
    MAP ---|"Gaussian prior"| L2
    MAP ---|"Laplace prior"| L1
    GAUSS_PRIOR --> L2
    LAPLACE_PRIOR --> L1
    BIAS --> MSE
    VAR --> MSE
    CRLB -->|"lower bound on"| VAR

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **Likelihood**: $L(\theta) = \prod_{i=1}^n p(x_i \mid \theta)$
2. **Log-likelihood**: $\ell(\theta) = \sum_{i=1}^n \log p(x_i \mid \theta)$
3. **MLE**: $\hat{\theta}_{\text{MLE}} = \arg\max_\theta \sum_i \log p(x_i \mid \theta)$
4. **MAP**: $\hat{\theta}_{\text{MAP}} = \arg\max_\theta [\log p(\mathcal{D}\mid\theta) + \log p(\theta)]$
5. **Gaussian MLE mean**: $\hat{\mu} = \frac{1}{n}\sum x_i = \bar{x}$
6. **Gaussian MLE variance**: $\hat{\sigma}^2 = \frac{1}{n}\sum(x_i - \bar{x})^2$ (biased)
7. **L2 = MAP proof**: $\hat{\mathbf{w}}_{\text{MAP}} = (\mathbf{X}^T\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}$ with $\lambda = \sigma^2/\tau^2$
8. **Bias-variance**: $\text{MSE}(\hat{\theta}) = \text{Bias}^2(\hat{\theta}) + \text{Var}(\hat{\theta})$
9. **Fisher information**: $\mathcal{I}(\theta) = -\mathbb{E}\left[\frac{\partial^2 \log p(x\mid\theta)}{\partial \theta^2}\right]$
10. **Cramér-Rao bound**: $\text{Var}(\hat{\theta}) \geq \frac{1}{n\mathcal{I}(\theta)}$ for unbiased $\hat{\theta}$

## Code Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, optimize
from typing import Tuple, Callable

def mle_gaussian(data: np.ndarray) -> Tuple[float, float]:
    """Compute MLE estimates for Gaussian parameters.

    Args:
        data: i.i.d. samples from N(μ, σ²)

    Returns:
        (μ_mle, σ²_mle) — note σ²_mle is the biased estimator
    """
    n = len(data)
    mu_mle = np.mean(data)
    sigma2_mle = np.var(data, ddof=0)  # biased: divides by n
    return mu_mle, sigma2_mle

def mle_bernoulli(data: np.ndarray) -> float:
    """Compute MLE for Bernoulli parameter p."""
    return np.mean(data)

def mle_poisson(data: np.ndarray) -> float:
    """Compute MLE for Poisson rate λ."""
    return np.mean(data)

def map_gaussian_prior(
    X: np.ndarray,
    y: np.ndarray,
    lambda_reg: float,
) -> np.ndarray:
    """MAP estimation for linear regression with Gaussian prior (Ridge).

    Equivalent to minimizing ||y - Xw||² + λ||w||².

    Args:
        X: design matrix (n × d)
        y: target vector (n,)
        lambda_reg: regularization strength λ = σ²/τ²

    Returns:
        Weight vector w_map
    """
    d = X.shape[1]
    # Closed-form: w = (X^T X + λI)^{-1} X^T y
    return np.linalg.solve(X.T @ X + lambda_reg * np.eye(d), X.T @ y)

def compare_mle_map_linear_regression():
    """Visualize MLE vs MAP (Ridge) regression on ill-conditioned data."""
    np.random.seed(42)

    # Generate data with correlated features
    n, d = 50, 10
    X = np.random.randn(n, d)
    X[:, 1] = X[:, 0] + 0.01 * np.random.randn(n)  # nearly collinear
    true_w = np.array([3, -2] + [0] * (d - 2))
    y = X @ true_w + 0.5 * np.random.randn(n)

    # Add intercept
    X_aug = np.column_stack([np.ones(n), X])

    # MLE (ordinary least squares)
    w_mle = np.linalg.lstsq(X_aug, y, rcond=None)[0]

    # MAP (Ridge) with different λ values
    lambdas = [0.01, 1.0, 100.0]
    w_maps = {l: map_gaussian_prior(X_aug, y, l) for l in lambdas}

    # Plot coefficients
    fig, ax = plt.subplots(figsize=(12, 6))
    x_pos = np.arange(d + 1)
    width = 0.15

    ax.bar(x_pos - 2*width, w_mle, width, label='MLE', color='red', alpha=0.7)
    for i, l in enumerate(lambdas):
        ax.bar(x_pos + (i-1)*width, w_maps[l], width,
               label=f'MAP (λ={l})', alpha=0.7)

    true_aug = np.array([0] + list(true_w))
    ax.scatter(x_pos, true_aug, color='black', marker='x', s=100,
               zorder=5, label='True w')

    ax.set_xlabel("Coefficient index")
    ax.set_ylabel("Value")
    ax.set_title("MLE vs MAP (Ridge) Regression Coefficients")
    ax.legend()
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig("mle_vs_map.png", dpi=150)
    plt.show()

def fisher_information_gaussian(n_samples: int = 1000) -> None:
    """Demonstrate Fisher information and CRLB for Gaussian mean."""
    np.random.seed(42)
    true_mu, true_sigma = 5.0, 2.0
    n_trials = 10000

    sample_sizes = [5, 10, 20, 50, 100, 500]
    empirical_vars = []
    crlb_values = []

    for n in sample_sizes:
        # Compute sample mean for many trials
        means = [np.mean(np.random.normal(true_mu, true_sigma, n))
                 for _ in range(n_trials)]
        empirical_vars.append(np.var(means))

        # CRLB: σ²/n for Gaussian mean
        crlb_values.append(true_sigma**2 / n)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(sample_sizes, empirical_vars, 'bo-', label='Empirical Var(x̄)')
    ax.plot(sample_sizes, crlb_values, 'r--', lw=2, label='CRLB = σ²/n')
    ax.set_xlabel("Sample size n")
    ax.set_ylabel("Variance of estimator")
    ax.set_title("Fisher Information & Cramér-Rao Lower Bound")
    ax.legend()
    ax.set_xscale('log')
    ax.set_yscale('log')
    plt.tight_layout()
    plt.savefig("crlb_demo.png", dpi=150)
    plt.show()

    print("Empirical variance / CRLB ratio (should ≈ 1):")
    for n, emp, crlb in zip(sample_sizes, empirical_vars, crlb_values):
        print(f"  n={n:>3d}: {emp/crlb:.4f}")

def bias_variance_simulation():
    """Demonstrate bias-variance tradeoff for Gaussian variance estimators."""
    np.random.seed(42)
    true_mu, true_sigma2 = 0, 4.0
    n = 10
    n_trials = 50000

    biased_vars = []
    unbiased_vars = []

    for _ in range(n_trials):
        data = np.random.normal(true_mu, np.sqrt(true_sigma2), n)
        mean = np.mean(data)
        biased_vars.append(np.sum((data - mean)**2) / n)
        unbiased_vars.append(np.sum((data - mean)**2) / (n - 1))

    print(f"True σ² = {true_sigma2}")
    print(f"Biased estimator:    E[σ̂²] = {np.mean(biased_vars):.4f} "
          f"(bias = {np.mean(biased_vars) - true_sigma2:.4f})")
    print(f"Unbiased estimator:  E[σ̂²] = {np.mean(unbiased_vars):.4f} "
          f"(bias = {np.mean(unbiased_vars) - true_sigma2:.4f})")
    print(f"Biased MSE:   {np.mean([(v - true_sigma2)**2 for v in biased_vars]):.4f}")
    print(f"Unbiased MSE: {np.mean([(v - true_sigma2)**2 for v in unbiased_vars]):.4f}")

if __name__ == "__main__":
    # MLE demos
    data = np.random.normal(3, 1.5, 1000)
    mu, sigma2 = mle_gaussian(data)
    print(f"Gaussian MLE: μ={mu:.4f}, σ²={sigma2:.4f}")

    data_bern = np.random.binomial(1, 0.7, 1000)
    print(f"Bernoulli MLE: p={mle_bernoulli(data_bern):.4f}")

    data_pois = np.random.poisson(3.5, 1000)
    print(f"Poisson MLE: λ={mle_poisson(data_pois):.4f}")

    # MAP and regularization
    compare_mle_map_linear_regression()

    # Fisher information
    fisher_information_gaussian()

    # Bias-variance
    bias_variance_simulation()
```

## Interview Angle

!!! info "What Interviewers Look For"
    - **"Derive the MLE for a Gaussian"**: Take log-likelihood, differentiate, solve. You should be able to do this in under 2 minutes.
    - **"Show that Ridge regression is MAP with a Gaussian prior"**: Write the posterior, show it decomposes into least squares + L2 penalty, identify $\lambda = \sigma^2/\tau^2$. This is a classic question.
    - **"What's the bias-variance tradeoff in estimation?"**: MSE = Bias² + Variance. MLE is asymptotically unbiased but can have high variance in small samples. Biased estimators (e.g., Ridge) can have lower MSE by trading bias for variance reduction.
    - **"When would you prefer MAP over MLE?"** When you have meaningful prior information or when the problem is ill-posed (e.g., underdetermined systems, small sample sizes). MAP provides regularization through the prior.
    - **"State the Cramér-Rao bound and its significance"**: It's a lower bound on the variance of any unbiased estimator. MLE is asymptotically efficient (achieves this bound).

## Common Follow-Up Questions

!!! question "Q1: Why is the MLE variance estimator biased, and does it matter?"
    The MLE divides by $n$ instead of $n-1$. The bias is $-\sigma^2/n$, which vanishes as $n \to \infty$. In practice, the difference is negligible for large $n$, but for small samples, the unbiased estimator (Bessel's correction, dividing by $n-1$) is preferred. Note: the unbiased estimator has *higher* MSE than the biased one — this is a concrete example of the bias-variance tradeoff.

!!! question "Q2: Is MLE always consistent? Under what conditions does it fail?"
    MLE is consistent (converges to true $\theta$ as $n \to \infty$) under regularity conditions: identifiable parameters, smooth likelihood, true parameter in the interior of the parameter space. It fails for non-identifiable models (multiple $\theta$ give the same distribution) or when the true parameter is on the boundary.

!!! question "Q3: What's the relationship between MLE and cross-entropy loss?"
    For classification with $K$ classes, the cross-entropy loss $-\sum_i \sum_k y_{ik} \log p_{ik}$ is exactly the negative log-likelihood under a Categorical model. Minimizing cross-entropy = MLE for the class probabilities. This is why "training with cross-entropy" and "doing MLE" are the same thing.

!!! question "Q4: How does the choice of prior affect MAP estimation in high dimensions?"
    In high dimensions, the prior becomes increasingly important as a regularizer. A Gaussian prior shrinks all weights toward zero (Ridge). A Laplace prior induces sparsity (Lasso). An uninformative prior (e.g., Jeffreys prior) lets MAP collapse to MLE, which may overfit in high dimensions.

## Common Mistakes & Misconceptions

!!! warning "Common Pitfalls"
    - **Confusing MLE with MAP**: MLE maximizes $P(\mathcal{D}|\theta)$; MAP maximizes $P(\theta|\mathcal{D}) \propto P(\mathcal{D}|\theta)P(\theta)$. They coincide only with a uniform prior.
    - **Assuming unbiased estimators are always better**: The biased estimator $\hat{\sigma}^2_{\text{MLE}}$ has lower MSE than the unbiased one. Sometimes bias reduces total error.
    - **Forgetting that MLE variance divides by $n$, not $n-1$**: This is a common source of bugs. In Python, `np.var(data, ddof=0)` gives MLE; `ddof=1` gives the unbiased version.
    - **Confusing Fisher information with variance**: Fisher information measures how *sensitive* the likelihood is to $\theta$ — high information means the data is informative about $\theta$, leading to low estimation variance.
    - **Treating regularization as purely empirical**: L2 regularization has a precise Bayesian interpretation. Understanding this connection helps you choose regularization strategies principled.

## Connections

- **[Probability Fundamentals](probability-fundamentals.md)**: Bayes' theorem is the foundation of MAP estimation.
- **[Distributions](distributions.md)**: MLE and MAP derivations depend on specific distributional forms; conjugate priors enable closed-form MAP.
- **[Bayesian Inference](bayesian-inference.md)**: MAP is the point-estimate limit of full Bayesian inference.
- **[Regularization](../../ml-fundamentals/regularization.md)**: L2 = MAP with Gaussian prior; L1 = MAP with Laplace prior.
- **[Bias-Variance Tradeoff](../../ml-fundamentals/bias-variance-tradeoff.md)**: The decomposition MSE = Bias² + Variance directly applies to estimator quality.

## References

1. Casella, G. & Berger, R.L. (2002). *Statistical Inference*, Chapter 7. Cengage.
2. Bishop, C.M. (2006). *Pattern Recognition and Machine Learning*, Chapter 3.2–3.3. Springer.
3. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*, Chapter 3.4. Springer.
4. Lehmann, E.L. & Casella, G. (1998). *Theory of Point Estimation*. Springer.

## Where to go next

- Continue your journey with [Hypothesis Testing](./hypothesis-testing.md)
- Explore [Bayesian Inference](./bayesian-inference.md)
- See [Probabilistic Foundations](../../ml-fundamentals/probabilistic-foundations.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the MLE for the variance of a Gaussian distribution, and why is it biased?", "options": ["σ²_mle = (1/n)Σ(x_i - x̄)²; it divides by n instead of n-1", "σ²_mle = (1/(n-1))Σ(x_i - x̄)²; it is actually unbiased", "σ²_mle = Σ(x_i - μ)²; it uses the true mean instead of the sample mean", "σ²_mle = (1/n)Σx_i²; it does not subtract the mean"], "correct": 0, "explanation": "The MLE variance divides by n instead of n-1 (Bessel&#39;s correction). This makes it biased: E[σ²_mle] = (n-1)/n × σ². The bias is -σ²/n, which vanishes as n→∞. The unbiased estimator (dividing by n-1) has higher MSE despite being unbiased — a concrete example of the bias-variance tradeoff."}, {"question": "Prove that L2 regularization (Ridge regression) is equivalent to MAP estimation with what prior?", "options": ["Laplace prior p(w) ∝ exp(-|w|/b)", "Gaussian prior w ~ N(0, τ²I)", "Uniform prior p(w) ∝ 1", "Beta prior w ~ Beta(α, β)"], "correct": 1, "explanation": "With a Gaussian prior w ~ N(0, τ²I), the log prior is -||w||²/(2τ²). Combined with the Gaussian likelihood, the MAP objective becomes ||y - Xw||² + (σ²/τ²)||w||², which is exactly Ridge regression with λ = σ²/τ². L1 regularization (Lasso) corresponds to a Laplace prior."}, {"question": "What does the Cramér-Rao lower bound (CRLB) tell us about an unbiased estimator?", "options": ["It gives the maximum possible variance for any estimator", "It gives a lower bound on the variance: Var(θ̂) ≥ 1/(nI(θ))", "It tells us the bias of the estimator", "It bounds the MSE but not the variance"], "correct": 1, "explanation": "The CRLB states that for any unbiased estimator θ̂, Var(θ̂) ≥ 1/(nI(θ)), where I(θ) is the Fisher information. This is a fundamental limit — no unbiased estimator can beat it. An estimator achieving the bound is called efficient. MLE is asymptotically efficient."}, {"question": "What is the relationship between the cross-entropy loss and MLE in classification?", "options": ["They are unrelated", "Cross-entropy = negative log-likelihood under a Categorical model; minimizing cross-entropy = MLE", "MLE always uses squared error while cross-entropy is for classification", "Cross-entropy is a Bayesian alternative to MLE"], "correct": 1, "explanation": "For K-class classification, the cross-entropy loss is -Σ_i Σ_k y_ik log p_ik, which is exactly the negative log-likelihood under a Categorical distribution. Therefore, training neural networks with cross-entropy loss is equivalent to performing MLE for the class probabilities."}]'></div>

<div class="flashcard-deck" data-deck-id="estimation-theory" data-cards='[
  {"front": "What is the MLE for Gaussian variance and why is it biased?", "back": "sigma^2_MLE = (1/n) sum (x_i - x_bar)^2. It divides by n instead of n-1, making it biased with E[sigma^2_MLE] = (n-1)/n * sigma^2."},
  {"front": "What prior corresponds to L2 regularization (Ridge)?", "back": "L2 regularization is equivalent to MAP estimation with a Gaussian prior w ~ N(0, tau^2 I). L1 regularization corresponds to a Laplace prior."},
  {"front": "What does the Cramer-Rao lower bound tell us?", "back": "For any unbiased estimator, Var(theta_hat) >= 1/(n I(theta)), where I(theta) is the Fisher information. An estimator achieving this bound is called efficient."},
  {"front": "What is the relationship between cross-entropy loss and MLE in classification?", "back": "Cross-entropy = negative log-likelihood under a categorical model. Minimizing cross-entropy is equivalent to performing MLE for class probabilities."},
  {"front": "What is the bias-variance tradeoff in estimation?", "back": "MSE = Bias^2 + Variance. Reducing bias (e.g., MLE) can increase variance, and vice versa. The unbiased estimator of variance divides by n-1 but has higher MSE."},
  {"front": "What does it mean for an estimator to be consistent?", "back": "An estimator is consistent if it converges in probability to the true parameter value as sample size n approaches infinity. MLE is consistent under regularity conditions."}
]'></div>
