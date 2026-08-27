---
title: Bayesian Inference
tags:
  - math-foundations
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Bayesian Inference

## TL;DR

Standard ML finds a single "best" parameter value and uses it for all predictions. **Bayesian inference** is different: instead of one answer, it keeps a full distribution of possible answers and their likelihoods. Before seeing any data, you express your initial beliefs (the **prior**). After seeing data, you update those beliefs using Bayes' theorem to get the **posterior** — how likely each parameter value is, given everything you have observed. This gives you automatic uncertainty estimates: when the data is limited, predictions come with wide uncertainty bands; when data is abundant, the uncertainty collapses to a tight range. The main challenge is that computing the posterior is mathematically hard for complex models — which is why approximate methods (MCMC sampling, variational inference) are needed in practice.

## Foundational Intuition & Formal Theory

=== "Intuition"

    !!! tip "Bayesian Inference as Learning by Updating Beliefs"
        Imagine you're a doctor seeing a patient. Before any tests, you have a **prior** belief about the diagnosis based on prevalence. The test result is **data** that shifts your belief via the **likelihood**. Your updated belief is the **posterior**. If more tests arrive, the posterior becomes the new prior and you update again. Bayesian inference is this iterative belief-updating loop formalized mathematically. The key advantage: you don't just get a point estimate — you get a full distribution over plausible parameter values, naturally encoding your uncertainty.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Bayesian updating is just revising a guess when new evidence arrives. Picture a
        gardener who wants to know how much water a plant needs: they start with a rough
        guess — the **prior** — from the plant type and weather, then stick in a moisture
        meter for a reading — the **data**. The **likelihood** asks "if the soil really
        were at some moisture level, how probable is this reading?" The posterior (updated
        belief) is just the prior times that likelihood, rescaled so everything adds up:
        **posterior ∝ likelihood × prior**. The denominator is a normalising constant that
        averages the data's probability over every possible moisture level; in simple
        problems you can compute it, but in real ML the integral is usually too hard, which
        is why shortcuts like MCMC and variational inference exist.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The likelihood just answers "how well does a given guess **p** explain the flips
        I saw?" Say you flipped a coin **n** times and got **k** heads. The formula
        **C(n,k) · p^k · (1−p)^{n−k}** is the probability of that exact outcome if the
        true head-chance were **p**. The **C(n,k)** counts the orderings that yield **k**
        heads (flips 1-2-3, or 4-5-6, …); **p^k** is the chance of the **k** heads and
        **(1−p)^{n−k}** the chance of the remaining tails. Multiply them and you get how
        plausible this batch of flips is for any candidate **p** — which is exactly the
        ingredient the Beta-Binomial model feeds into Bayes' theorem.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The beauty of a conjugate prior is that the update is just counting. Imagine a jar
        of cookies, each with or without chocolate chips. Before looking you assign two
        imaginary numbers — chips and plain — that's your Beta prior. Grab a handful: some
        have chips, some don't. The Beta-Binomial rule says simply add the real chips to
        the first imaginary number and the real plain ones to the second. Started thinking
        the jar is half-and-half, found 7 chips out of 10, and your belief shifts toward
        70% but is still pulled a bit toward your original 50%. The more cookies you grab,
        the closer you land on the true mix and the more the prior fades.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The posterior mean is a tug-of-war between what you believed and what the data
        says. Your best guess for the coin's bias lands somewhere between the **prior
        mean** (**α/(α+β)**) and the data's suggestion (the **MLE**, **k/n**). The
        formula is a weighted average where each side's pull depends on its strength:
        your prior strength is **α + β** (bigger means the prior tugs harder), and the
        data strength is **n** (more flips means data tugs harder). With lots of data
        the weight **n/(α+β+n)** nears 1 and the prior fades; with just a few flips your
        original guess still matters a lot.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The two update formulas are the whole story: **1/τ_n² = 1/τ₀² + n/σ²** and
        **μ_n = τ_n²(μ₀/τ₀² + nẋ̄/σ²)**.
        The first formula works in "precision" (sharpness = 1/variance): **1/τ₀²** is how
        sharply the prior pins down **μ**, and **n/σ²** is how much information **n** data points
        provide (each observation worth **1/σ²** of precision). Adding them gives posterior
        precision **1/τ_n²** — more data means a narrower posterior regardless of what the
        data says. The second formula computes the posterior mean as a precision-weighted average
        of the prior guess **μ₀/τ₀²** and the data's push **nẋ̄/σ²**, then re-scales by **τ_n²**
        to convert back to mean units. When **n** is large, the **nẋ̄/σ²** term dominates and
        **μ_n ≈ ẋ̄**; when **n = 0**, **μ_n = μ₀** exactly — the posterior collapses to the
        prior.

    ???+ eli5 "🧸 Explain Like I'm 5"
        A Dirichlet prior update is just additive counting, one flavour at a time.
        Start with a rough guess of the flavour mix — a list of numbers, one per flavour.
        Then open the bag and count the actual candies: how many red, blue, green, yellow, and purple.
        The recipe is the world's simplest: add each colour's observed count to its matching prior number.
        If you guessed "any mix is equally likely" and then saw 10 reds and 5 blues, your updated belief
        becomes (11, 6, 1, 1, 1). This works for any number of categories, which is why it powers topic
        models that sort documents into themes and language models that predict the next word.

    ???+ eli5 "🧸 Explain Like I'm 5"
        MAP is a search for the single most plausible parameter value.
        Picture standing in a foggy mountain range and pointing at the tallest-looking spot — that is the
        **argmax**. The formula says: look at every possible parameter value, compute its plausibility given
        the data, and pick the one with the biggest number. This gives one answer but hides how confident
        you should be. If the peak is sharp, you can be sure; if the whole area is a flat plateau, many values
        are almost equally good, yet MAP reports just one. That is why MAP is fast but discards uncertainty —
        you get a single number instead of the full posterior picture.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Instead of picking one best guess, imagine having many paint cans each labelled
        with a candidate for the true colour. Each can has a weight — how much you
        trust it based on past data. The full Bayesian prediction blends all cans
        together, adding more from trusted ones and less from doubtful ones. The
        formula says: for every possible parameter value, ask "how likely is the new
        data under this value?" then multiply by "how plausible is this value after
        seeing the old data?" and add it all up. The result is a single prediction
        that automatically accounts for your uncertainty — unlike MAP, which ignores
        every candidate except the single best one.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Picture yourself exploring a cave with a flashlight. Your current spot is where
        you stand now, and you pick a random direction to step — the proposed new spot.
        The acceptance ratio **α** answers: "is this new spot worth moving to?" You
        check how plausible the new spot is by multiplying how well it explains the
        data times how reasonable it was to guess beforehand. Then do the same for
        your current spot. If the new spot is more plausible, the ratio is above 1 and
        you always move there. If less plausible, you sometimes move anyway, rolling a
        die to decide. That random "sometimes move even when worse" prevents getting
        stuck on a single peak and lets you explore the whole cave of possible
        explanations.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Gibbs sampling updates one unknown at a time while holding the rest fixed.
        Think of you and your friends each holding one piece of a jigsaw puzzle. To figure out your piece,
        you look at all the other pieces already in place and pick the one that fits best with them; then the
        next friend does the same using your newly placed piece. The formula **θ_j ~ p(θ_j | all others)** says:
        draw the j-th unknown from its exact conditional distribution, given the current guesses for
        everything else and the data. Because you sample from the true conditional — no guesswork, no
        proposal — every sample is accepted. The trade-off is that you must write down each conditional,
        which is not always possible.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Variational inference is sketching the true posterior from memory instead of measuring it exactly.
        Think of trying to draw a hidden mountain range using only a flashlight beam. Your sketch is the
        approximate distribution **q**, and the KL divergence **D_KL(q ‖ posterior)** measures your wrong
        guesses — it penalises putting ink where the real mountain has no ground. The formula says: pick
        the sketch parameters **ϕ** that minimise this penalty. Because the true shape is hard to compute,
        you never evaluate the KL directly; instead you maximise the ELBO, a stand-in that pulls your sketch
        closer to the real shape without ever needing the intractable normaliser.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The ELBO is a budget you split between explaining the data and staying cautious.
        Think of a weekly allowance you must divide between spending and saving. The first part,
        **expected log-likelihood**, is the fun from spending — how well your approximate beliefs explain
        what you saw. The second part, **KL from prior to variational posterior**, is the saving — it keeps
        your revised beliefs from drifting too far from what you thought before. The minus sign means saving
        costs some happiness, just as setting money aside reduces today's spending. The formula says: find
        beliefs that explain the data well without straying too far from your starting point. Every VAE
        trains by pushing this one number higher.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Think of a VAE as a two-step factory. First, an encoder squishes a photo
        into a short code **z** — a compressed summary. Then a decoder rebuilds the
        photo from that code. The ELBO scores the factory on two things: the
        **reconstruction** term asks "how well does the rebuilt photo match the
        original?" and the **KL** term asks "is the code staying close to a simple
        standard shape, like a sphere?" If the encoder produces codes that are
        scattered wildly, the KL penalty grows. If the decoder produces blurry
        photos, the reconstruction term drops. Training pushes both terms up at the
        same time, finding the sweet spot where the codes are compact and the
        photos are sharp. The reparameterisation trick — adding random noise
        **ε** to the code — lets the whole system be trained with backpropagation
        even though sampling is inherently random.

=== "Formal"

    ### Prior, Likelihood, and Posterior

    Bayes' theorem tells you how to update a belief when new data arrives. The posterior (what you believe after seeing the data) equals the likelihood (how probable the data is under your hypothesis) times the prior (what you believed before), divided by the marginal likelihood:

    $$\underbrace{p(\theta \mid \mathcal{D})}_{\text{posterior}} = \frac{\overbrace{p(\mathcal{D} \mid \theta)}^{\text{likelihood}} \cdot \overbrace{p(\theta)}^{\text{prior}}}{\underbrace{p(\mathcal{D})}_{\text{marginal likelihood}}}$$

    The posterior is your updated belief — it captures everything you know about the parameters after seeing the data.

    The **marginal likelihood** (also called the evidence) is a normalizing constant that makes the posterior sum to 1. It asks: "averaging over all possible parameter values, how probable is the observed data?" As an integral, it sums the likelihood across every possible $\theta$, weighted by how plausible each $\theta$ is under the prior:

    $$p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta) \, p(\theta) \, d\theta$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The top formula is the update rule written as a fraction: the posterior is just
        the likelihood times the prior, divided by a normalizing constant. Think of it
        like updating a shopping list. Your prior is your initial best guess about what
        you need. The data (what's already in the fridge) changes how likely each item
        seems. Multiply prior guess by "how consistent is the fridge with this guess,"
        divide by the sum of all such products, and you have a normalized updated
        shopping list — the posterior. The bottom formula shows why that divisor is
        hard: you must sum the likelihood-times-prior over every possible value of θ,
        and in real ML problems θ might be millions of neural network weights. You can't
        enumerate all possibilities, so instead you approximate by sampling (MCMC) or
        by fitting a simpler distribution (variational inference).

    This integral is the central computational challenge of Bayesian inference. When there are many parameters, each adding its own dimension to the integration, the integral becomes practically impossible to compute exactly — which is why we need approximations like MCMC and variational inference.

    **Prior choices**:
    - **Uninformative**: A flat prior $p(\theta) \propto 1$ — saying "all parameter values are equally plausible before seeing data." (The $\propto$ symbol means "proportional to"; you normalize later so probabilities sum to 1.)
    - **Weakly informative**: A broad distribution like $\mathcal{N}(0, 10^2)$ — gently nudging parameters toward zero without strong conviction
    - **Informative**: Encode real domain knowledge (e.g., using the posterior from a previous experiment as the next prior)

    ### Conjugate Priors

    A prior is **conjugate** to a likelihood when multiplying them together produces a posterior from the same family of distributions as the prior. The payoff: the update has a closed-form formula — you get the exact posterior without any numerical integration.

    #### Beta-Binomial

    The likelihood describes how probable the data is for a given success probability $p$:

    $$p(\mathcal{D} \mid p) = \binom{n}{k} p^k (1-p)^{n-k}$$

    This gives the probability of seeing exactly $k$ heads in $n$ coin flips if the true probability of heads is $p$.

    Prior: $p \sim \text{Beta}(\alpha, \beta)$

    Multiply the likelihood by the Beta prior, and the result stays a Beta — just with updated parameters:

    $$p(p \mid \mathcal{D}) \propto p^k(1-p)^{n-k} \cdot p^{\alpha-1}(1-p)^{\beta-1} = p^{\alpha+k-1}(1-p)^{\beta+n-k-1}$$

    This is the unnormalized posterior. The normalizing constant is the Beta function, and the normalized result is elegantly simple:

    $$\boxed{p \mid \mathcal{D} \sim \text{Beta}(\alpha + k, \, \beta + n - k)}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Imagine you're keeping two jars of marbles: a red jar (heads) and a blue jar (tails).
        Before any coin flips, you put α marbles in the red jar and β in the blue jar — that's
        your prior, your starting guess. After n coin flips, you just drop k more red marbles
        in and (n−k) more blue ones in. That's the entire update. The Beta distribution is just
        a way to describe "how likely is each success probability, given the counts in my jars?"
        More red marbles = you believe the coin is more biased toward heads. More total marbles
        = you're more confident overall (the distribution gets narrower). If you started with
        equal jars (α=β=2) and saw 3 heads in 5 flips, your jars become (5, 4) — still fairly
        balanced, but nudged slightly toward heads. As the number of flips grows huge, the data
        jars swamp the starting marbles and your belief locks in on the true bias. This is why
        Bayesian updating with conjugate priors feels mechanical: the math reduces to counting.

    Operationally, you just add successes to $\alpha$ and failures to $\beta$. Suppose your prior is Beta(2, 2) (weakly believing the coin is fair). After 3 heads in 5 flips, the posterior is Beta(5, 4). The posterior mean is 5/9 ≈ 0.56, between the prior mean of 0.5 and the MLE of 0.6.

    The posterior mean is a weighted average of prior mean and MLE:

    $$\mathbb{E}[p \mid \mathcal{D}] = \frac{\alpha + k}{\alpha + \beta + n} = \underbrace{\frac{\alpha + \beta}{\alpha + \beta + n}}_{\text{prior weight}} \cdot \underbrace{\frac{\alpha}{\alpha + \beta}}_{\text{prior mean}} + \underbrace{\frac{n}{\alpha + \beta + n}}_{\text{data weight}} \cdot \underbrace{\frac{k}{n}}_{\text{MLE}}$$

    The weight on the prior depends on $(\alpha + \beta)$ — your prior strength — relative to the sample size $n$. More data means less prior influence.

    #### Normal-Normal (Known Variance)

    Likelihood: $x_i \sim \mathcal{N}(\mu, \sigma^2)$ with known $\sigma^2$.

    Prior: $\mu \sim \mathcal{N}(\mu_0, \tau_0^2)$

    With a Normal prior and Normal likelihood (known variance), the posterior stays Normal — the variance shrinks and the mean shifts toward the data:

    $$\mu \mid \mathcal{D} \sim \mathcal{N}(\mu_n, \tau_n^2)$$

    The posterior mean $\mu_n$ and variance $\tau_n^2$ combine prior information with the observed data.

    These update formulas tell you exactly how:

    $$\frac{1}{\tau_n^2} = \frac{1}{\tau_0^2} + \frac{n}{\sigma^2}, \qquad \mu_n = \tau_n^2 \left(\frac{\mu_0}{\tau_0^2} + \frac{n\bar{x}}{\sigma^2}\right)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Think of precision (1/variance) as "votes of confidence." Your prior belief has some
        votes — say 1/τ₀² = 0.25 votes. Each new data point casts n/σ² additional votes.
        Posterior precision is just the total vote count: prior votes plus data votes. More
        data = more votes = tighter, more confident belief. The posterior mean is a weighted
        average of the prior mean and the sample mean, where the weights are the number of
        votes each side brings. If your prior is weak (few votes) and data is strong (many
        points), the posterior mean lands close to the sample mean. If data is noisy (large
        σ²), each point casts fewer votes and the prior still matters. This "precision adds
        up" rule is why Normal-Normal conjugacy is so handy: you never need to do any
        integration, just accumulate votes as data arrives.

    | Symbol | Meaning |
    |---|---|
    | $\mu_n$, $\tau_n^2$ | posterior mean and variance |
    | $\mu_0$, $\tau_0^2$ | prior mean and variance |
    | $\bar{x}$ | sample mean of the $n$ observations |
    | $\sigma^2$ | known observation variance |

    Run the numbers: prior $\mu \sim \mathcal{N}(0, 4)$, 10 data points with mean 2, $\sigma^2 = 1$. Posterior precision is $1/4 + 10/1 = 10.25$, so $\tau_n^2 \approx 0.098$ and $\mu_n = 0.098 \cdot (0 + 20) \approx 1.95$ — pulled strongly toward the data.

    **Precision** (the inverse of variance — how tightly peaked the distribution is) simply adds up: posterior precision = prior precision + $n \times$ data precision. Think of it as information accumulation: each new data point contributes $1/\sigma^2$ units of certainty, which is added directly to the prior's precision.

    #### Dirichlet-Multinomial

    The Dirichlet is the generalization of the Beta from 2 categories to $K$ categories.

    For $K$-category data with counts $\mathbf{n} = (n_1, \ldots, n_K)$:

    Prior: $\boldsymbol{\pi} \sim \text{Dirichlet}(\boldsymbol{\alpha})$

    Just like Beta-Binomial, but for $K$ categories — the posterior is still Dirichlet, with parameters updated by the observed counts:

    $$\boxed{\boldsymbol{\pi} \mid \mathcal{D} \sim \text{Dirichlet}(\boldsymbol{\alpha} + \mathbf{n})}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The Dirichlet is just the marble-jar trick with K jars instead of 2. Say you have
        three flavors of candy: strawberry, lemon, and mint. You start with α₁, α₂, α₃
        imaginary candies pre-loaded in each jar to represent your prior guess. Every time
        you actually see a strawberry candy come out, drop one real marble into jar 1. Same
        for lemon (jar 2) and mint (jar 3). At the end, each jar's count is αᵢ + nᵢ. The
        resulting Dirichlet distribution describes your belief about the true proportions of
        each flavor. If the jars are nearly equal, you believe the mix is balanced. If jar 1
        is twice the size of the others, you believe strawberry is twice as common. This is
        the backbone of topic models (LDA treats words like flavors) and language model
        smoothing (add a few phantom counts so rare words aren't assigned zero probability).

    Operationally, you just add each category's observed count to its corresponding prior parameter. This is the foundation of Bayesian models for categorical data, topic models (LDA), and language model smoothing.

    ### MAP vs Full Bayesian

    **MAP vs. Full Bayesian**: Maximum a posteriori (MAP) estimation is fast but discards uncertainty; full Bayesian is expensive but gives you calibrated confidence.

    MAP finds the single parameter value that maximizes the posterior — the single most plausible guess given the data:

    $$\hat{\theta}_{\text{MAP}} = \arg\max_\theta \, p(\theta \mid \mathcal{D})$$

    MAP gives you a point estimate. It discards the shape of the posterior — you lose all uncertainty information.

    Full Bayesian inference keeps the entire posterior and averages over it when making predictions:

    $$p(x_{\text{new}} \mid \mathcal{D}) = \int p(x_{\text{new}} \mid \theta) \, p(\theta \mid \mathcal{D}) \, d\theta$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        MAP is like asking "what's the single most likely weather setting?" and then using
        that one setting to forecast. Full Bayesian is like asking every possible weather
        machine to give a forecast, then blending all their predictions — where machines
        that fit past data better get more say in the blend. For a new event x_new, you
        imagine every possible θ (every possible "world setting"), ask how likely x_new would
        be in that world, and then weight by how plausible that world is given the data. The
        integral is that infinite weighted average. In practice, MCMC or variational inference
        approximates it. The payoff: your prediction automatically accounts for the fact that
        you're not certain which θ is right — so you get calibrated uncertainty, not just
        overconfident point estimates.

    Read this as: weigh each possible parameter value by its posterior probability, then average the predictions. Parameters with high posterior probability contribute more.

    **When to use each**:
    - **MAP**: High-dimensional parameters, computational constraints, need point estimates (e.g., neural network weights)
    - **Full Bayesian**: Small data, need calibrated uncertainty, safety-critical applications (e.g., medical diagnosis, autonomous driving)

    The **posterior predictive** from full Bayesian marginalizes over $\theta$, naturally capturing parameter uncertainty — MAP ignores this.

    ### MCMC: Markov Chain Monte Carlo

    When the posterior has no closed form, we sample from it using Markov chains.

    #### Metropolis-Hastings

    The foundational MCMC algorithm:

    1. Start at $\theta^{(0)}$
    2. For $t = 1, 2, \ldots$:
       - Propose $\theta^* \sim q(\theta^* \mid \theta^{(t)})$ (proposal distribution)
       - Compute how plausible the proposed $\theta^*$ is relative to the current $\theta^{(t)}$, adjusted by the proposal distribution:

    $$\alpha = \min\left(1, \frac{p(\mathcal{D} \mid \theta^*) p(\theta^*)}{p(\mathcal{D} \mid \theta^{(t)}) p(\theta^{(t)})} \cdot \frac{q(\theta^{(t)} \mid \theta^*)}{q(\theta^* \mid \theta^{(t)})}\right)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Metropolis-Hastings, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

       The ratio compares posterior (likelihood × prior) of the proposal and current point. The $q$ term corrects for any asymmetry in the proposal distribution.
       - Accept: $\theta^{(t+1)} = \theta^*$ with probability $\alpha$; otherwise $\theta^{(t+1)} = \theta^{(t)}$. If the proposed point is more plausible, the chain always moves there. If less plausible, it sometimes still moves — this random exploration is what gives the chain its ability to explore the full posterior.

    **Key property**: The chain's stationary distribution is exactly $p(\theta \mid \mathcal{D})$. After a **burn-in** period, samples approximate the posterior.

    #### Gibbs Sampling

    Gibbs sampling is a special case of MH that updates one parameter at a time. At each step, it picks parameter $j$ and draws a new value from its **conditional distribution** — the distribution of $\theta_j$ given the current values of every other parameter and the data:

    $$\theta_j^{(t+1)} \sim p(\theta_j \mid \theta_1^{(t+1)}, \ldots, \theta_{j-1}^{(t+1)}, \theta_{j+1}^{(t)}, \ldots, \theta_d^{(t)}, \mathcal{D})$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Gibbs Sampling, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    In plain English: fix everything else, update just $\theta_j$ from its exact conditional, then move to the next parameter. Since every sample comes from the exact conditional (not a proposal), every sample is accepted — no tuning needed.

    **Advantage**: 100% acceptance rate; no proposal distribution to tune.

    **Requirement**: You must be able to write down and sample from the conditional distribution of each parameter given all the others — not always possible for complex models.

    ### Variational Inference

    Instead of sampling, **variational inference** (VI) turns Bayesian inference into an optimization problem. The idea: replace the true (hard-to-compute) posterior $p(\theta \mid \mathcal{D})$ with a simpler approximate distribution $q(\theta; \phi)$ — parameterized by $\phi$ — and find the $\phi$ that makes $q$ as close as possible to the true posterior:

    $$\phi^* = \arg\min_\phi \, \text{KL}(q(\theta; \phi) \| p(\theta \mid \mathcal{D}))$$

    $\text{KL}(q \| p)$ (KL divergence) measures how different $q$ is from $p$: zero when they match, positive otherwise. Minimizing it drives $q$ toward the true posterior. The catch: you can't compute this KL directly because it requires evaluating the intractable posterior. The workaround is to maximize a surrogate — the **Evidence Lower Bound** (ELBO), which is easier to compute and is equivalent to minimizing the KL plus a constant:

    $$\text{ELBO}(\phi) = \mathbb{E}_{q(\theta;\phi)}[\log p(\mathcal{D} \mid \theta)] - \text{KL}(q(\theta;\phi) \| p(\theta))$$

    The ELBO has two parts: the expected log-likelihood (how well the model fits the data, averaged over $q$) minus the KL from prior to variational posterior (a regularizer that keeps $q$ close to the prior).

    **Derivation**: Start from the log marginal likelihood, which decomposes into the ELBO plus the KL between $q$ and the true posterior:

    $$\log p(\mathcal{D}) = \text{ELBO}(\phi) + \text{KL}(q \| p(\theta \mid \mathcal{D}))$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Imagine the evidence log p(D) is a fixed mountain peak — it doesn't move regardless
        of what you do. The ELBO is a base camp you set up on the mountain. The KL gap is
        the altitude difference between your camp and the peak: it's always non-negative
        (you can't camp above the summit). Maximizing the ELBO means raising your camp as
        high as possible — which automatically closes the KL gap and brings your approximate
        distribution q closer to the true posterior. The two-term ELBO formula shows the
        trade-off: the first term (expected log-likelihood) pulls q toward regions where the
        model fits the data well; the second term (KL from prior) pulls q back toward the
        prior so it doesn't overfit. VAEs directly maximize this same ELBO with neural
        networks as the encoder (q) and decoder (p), making variational inference scalable
        to images, text, and high-dimensional data.

    Since $\text{KL} \geq 0$, we have $\log p(\mathcal{D}) \geq \text{ELBO}(\phi)$. Maximizing ELBO tightens the bound and pushes $q$ toward the true posterior.

    **Mean-field assumption**: $q(\theta; \phi) = \prod_j q_j(\theta_j; \phi_j)$ — each parameter gets its own variational factor.

    ### Connection to VAEs (ELBO)

    The Variational Autoencoder (VAE) applies variational inference to latent variable models. The key twist: the variational distribution is conditioned on the input through an encoder network. With latent variables $\mathbf{z}$, data $\mathbf{x}$, and an encoder $q(\mathbf{z} \mid \mathbf{x}; \phi)$:

    $$\text{ELBO}(\phi, \theta) = \mathbb{E}_{q(\mathbf{z}\mid\mathbf{x};\phi)}[\log p(\mathbf{x} \mid \mathbf{z}; \theta)] - \text{KL}(q(\mathbf{z}\mid\mathbf{x};\phi) \| p(\mathbf{z}))$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Connection to VAEs ELBO, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    - **First term**: Reconstruction accuracy (decoder quality)
    - **Second term**: Regularization (encoder stays close to prior)

    Training maximizes ELBO over both encoder parameters $\phi$ and decoder parameters $\theta$. The reparameterization trick ($\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$, $\boldsymbol{\epsilon} \sim \mathcal{N}(0, \mathbf{I})$) enables backpropagation through the stochastic sampling.

## Visual Explanation

```mermaid
graph TD
    subgraph "Bayes' Theorem"
        PRIOR["Prior p(θ)"]
        LIKELIHOOD["Likelihood p(D|θ)"]
        POSTERIOR["Posterior p(θ|D)"]
        EVIDENCE["Evidence p(D) = ∫p(D|θ)p(θ)dθ"]
    end

    subgraph "Conjugate Priors"
        CB["Beta ↔ Binomial"]
        CN["Normal ↔ Normal (known σ²)"]
        CD["Dirichlet ↔ Multinomial"]
    end

    subgraph "Computation"
        MAP["MAP: argmax p(θ|D)"]
        MCMC["MCMC Sampling<br/>MH / Gibbs"]
        VI["Variational Inference<br/>min KL(q || p)"]
    end

    subgraph "Deep Learning"
        VAE["VAE<br/>ELBO = Recon - KL"]
        REPARAM["Reparameterization Trick"]
    end

    PRIOR --> POSTERIOR
    LIKELIHOOD --> POSTERIOR
    EVIDENCE --> POSTERIOR
    POSTERIOR --> MAP
    POSTERIOR --> MCMC
    POSTERIOR --> VI
    CB -->|"closed form"| POSTERIOR
    CN -->|"closed form"| POSTERIOR
    CD -->|"closed form"| POSTERIOR
    VI -->|"ELBO objective"| VAE
    VAE --> REPARAM
    MCMC -->|"exact asymptotically"| POSTERIOR
    VI -->|"approximate"| POSTERIOR

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **Bayes' theorem**: $p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta) \, p(\theta)}{p(\mathcal{D})}$ — posterior ∝ likelihood × prior, normalized by evidence.
2. **Beta-Binomial posterior**: $\text{Beta}(\alpha + k, \beta + n - k)$ — add successes to $\alpha$, failures to $\beta$.
3. **Normal-Normal posterior**: $\mu_n = \tau_n^2\!\left(\frac{\mu_0}{\tau_0^2} + \frac{n\bar{x}}{\sigma^2}\right)$, $\frac{1}{\tau_n^2} = \frac{1}{\tau_0^2} + \frac{n}{\sigma^2}$ — precisions add; mean is precision-weighted average.
4. **Dirichlet-Multinomial posterior**: $\text{Dir}(\boldsymbol{\alpha} + \mathbf{n})$ — add category counts to prior parameters.
5. **MH acceptance ratio**: $\alpha = \min\!\left(1, \frac{p(\theta^* \mid \mathcal{D}) \, q(\theta^{(t)} \mid \theta^*)}{p(\theta^{(t)} \mid \mathcal{D}) \, q(\theta^* \mid \theta^{(t)})}\right)$ — compare relative plausibility, adjust for proposal asymmetry.
6. **ELBO**: $\mathcal{L}(\phi) = \mathbb{E}_{q}[\log p(\mathcal{D} \mid \theta)] - \text{KL}(q(\theta;\phi) \| p(\theta))$ — fit minus regularization.
7. **ELBO decomposition**: $\log p(\mathcal{D}) = \text{ELBO} + \text{KL}(q \| p(\theta \mid \mathcal{D}))$ — evidence = bound + gap.
8. **VAE ELBO**: $\mathcal{L} = \mathbb{E}_{q(\mathbf{z}\mid\mathbf{x})}[\log p(\mathbf{x}\mid\mathbf{z})] - \text{KL}(q(\mathbf{z}\mid\mathbf{x}) \| p(\mathbf{z}))$ — reconstruction minus latent regularization.
9. **Posterior predictive**: $p(x_{\text{new}} \mid \mathcal{D}) = \int p(x_{\text{new}} \mid \theta) \, p(\theta \mid \mathcal{D}) \, d\theta$ — average predictions over all plausible parameters.

## Code Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from typing import Tuple, Callable

def beta_binomial_update(
    alpha_prior: float,
    beta_prior: float,
    successes: int,
    trials: int,
) -> Tuple[float, float]:
    """Closed-form Bayesian update for Beta-Binomial model.

    Args:
        alpha_prior, beta_prior: Beta prior parameters
        successes: number of successes observed
        trials: total number of trials

    Returns:
        (alpha_post, beta_post) parameters of posterior Beta
    """
    alpha_post = alpha_prior + successes
    beta_post = beta_prior + trials - successes
    return alpha_post, beta_post

def normal_normal_update(
    mu_prior: float,
    tau2_prior: float,
    data: np.ndarray,
    sigma2: float,
) -> Tuple[float, float]:
    """Closed-form Bayesian update for Normal likelihood, Normal prior.

    Args:
        mu_prior: prior mean
        tau2_prior: prior variance
        data: observed data points
        sigma2: known observation variance

    Returns:
        (mu_post, tau2_post) parameters of posterior Normal
    """
    n = len(data)
    x_bar = np.mean(data)

    # Precision = 1/variance; precisions add
    tau2_post = 1.0 / (1.0 / tau2_prior + n / sigma2)
    mu_post = tau2_post * (mu_prior / tau2_prior + n * x_bar / sigma2)

    return mu_post, tau2_post

def visualize_conjugate_updates():
    """Visualize Beta-Binomial and Normal-Normal sequential updates."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Beta-Binomial ---
    x = np.linspace(0, 1, 1000)
    alpha, beta = 2, 2  # prior

    datasets = [
        (3, 7, "After 3H, 7T"),
        (7, 3, "After +7H, +3T"),
        (20, 5, "After +20H, +5T"),
    ]

    axes[0].plot(x, stats.beta.pdf(x, alpha, beta), '--',
                 label=f"Beta({alpha},{beta})", lw=2)
    for s, f, label in datasets:
        alpha, beta = alpha + s, beta + f
        axes[0].plot(x, stats.beta.pdf(x, alpha, beta), lw=2, label=label)

    axes[0].set_xlabel("θ")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Beta-Binomial Sequential Updating")
    axes[0].legend(fontsize=8)

    # --- Normal-Normal ---
    mu_0, tau2_0 = 0, 4  # prior: N(0, 4)
    sigma2 = 1  # known observation variance

    x = np.linspace(-4, 4, 1000)
    axes[1].plot(x, stats.norm.pdf(x, mu_0, np.sqrt(tau2_0)), '--',
                 label=f"Prior N({mu_0},{tau2_0})", lw=2)

    # Observe data with true mean 2
    np.random.seed(42)
    data = np.random.normal(2, 1, 20)

    for n_obs in [1, 5, 10, 20]:
        mu_post, tau2_post = normal_normal_update(
            mu_0, tau2_0, data[:n_obs], sigma2
        )
        axes[1].plot(x, stats.norm.pdf(x, mu_post, np.sqrt(tau2_post)),
                     lw=2, label=f"n={n_obs}: N({mu_post:.2f},{tau2_post:.2f})")

    axes[1].axvline(x=2, color='red', linestyle=':', label='True μ=2')
    axes[1].set_xlabel("μ")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Normal-Normal Sequential Updating")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("conjugate_updates.png", dpi=150)
    plt.show()

def metropolis_hastings(
    log_target: Callable[[float], float],
    proposal_std: float,
    n_samples: int,
    x0: float = 0.0,
    burn_in: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Metropolis-Hastings sampler for a 1D target distribution.

    Args:
        log_target: log of the (unnormalized) target density
        proposal_std: standard deviation of Gaussian proposal
        n_samples: total samples to generate (including burn-in)
        x0: initial value
        burn_in: number of initial samples to discard
        seed: random seed

    Returns:
        Array of samples from the target distribution
    """
    rng = np.random.default_rng(seed)
    samples = np.zeros(n_samples)
    samples[0] = x0

    n_accepted = 0
    for t in range(1, n_samples):
        # Propose
        x_star = samples[t-1] + rng.normal(0, proposal_std)

        # Acceptance ratio (in log space)
        log_alpha = log_target(x_star) - log_target(samples[t-1])
        # Symmetric proposal: q(x|x*)/q(x*|x) = 1

        if np.log(rng.uniform()) < min(0, log_alpha):
            samples[t] = x_star
            n_accepted += 1
        else:
            samples[t] = samples[t-1]

    acceptance_rate = n_accepted / (n_samples - 1)
    print(f"MH acceptance rate: {acceptance_rate:.3f}")

    return samples[burn_in:]

def gibbs_bivariate_normal(
    rho: float = 0.8,
    n_samples: int = 5000,
    seed: int = 42,
) -> np.ndarray:
    """Gibbs sampler for bivariate normal with correlation ρ.

    Target: N(0, [[1, ρ], [ρ, 1]])

    Full conditionals:
        X₁ | X₂ ~ N(ρ*X₂, 1-ρ²)
        X₂ | X₁ ~ N(ρ*X₁, 1-ρ²)
    """
    rng = np.random.default_rng(seed)
    samples = np.zeros((n_samples, 2))
    samples[0] = [0, 0]

    for t in range(1, n_samples):
        # Sample X₁ | X₂
        samples[t, 0] = rng.normal(rho * samples[t-1, 1], np.sqrt(1 - rho**2))
        # Sample X₂ | X₁
        samples[t, 1] = rng.normal(rho * samples[t, 0], np.sqrt(1 - rho**2))

    return samples

def variational_inference_demo():
    """Variational inference for a simple Gaussian model.

    Model: x_i ~ N(μ, 1), μ ~ N(0, 1)
    VI: q(μ) = N(m, s²), optimize m and s
    """
    # True posterior (analytical, for comparison)
    # With prior N(0,1) and n observations with known σ²=1:
    # posterior precision = 1 + n, posterior mean = n*x̄/(1+n)
    np.random.seed(42)
    true_mu = 2.0
    data = np.random.normal(true_mu, 1, 20)
    x_bar = np.mean(data)
    n = len(data)

    # Analytical posterior
    post_prec = 1 + n
    post_var = 1 / post_prec
    post_mean = n * x_bar / post_prec

    # Variational inference via gradient ascent on ELBO
    def elbo(m, log_s, data, x_bar, n):
        """Compute ELBO for q(μ) = N(m, exp(2*log_s))."""
        s2 = np.exp(2 * log_s)
        # E_q[log p(D|μ)] = -n/2 * log(2π) - n/2 * E_q[(x̄-μ)²]
        # E_q[(x̄-μ)²] = (x̄-m)² + s²
        recon = -0.5 * n * ((x_bar - m)**2 + s2)
        # -KL(q || p) = 0.5*log(s²) - 0.5*(m² + s² - 1)
        kl = -0.5 * (m**2 + s2 - 1 - np.log(s2))
        return recon + kl

    # Simple grid search over m and log_s (for demonstration)
    m_grid = np.linspace(-1, 3, 200)
    log_s_grid = np.linspace(-2, 1, 200)
    M, LOG_S = np.meshgrid(m_grid, log_s_grid)

    ELBO = np.vectorize(lambda m, ls: elbo(m, ls, data, x_bar, n))(M, LOG_S)

    best_idx = np.unravel_index(np.argmax(ELBO), ELBO.shape)
    m_vi = m_grid[best_idx[1]]
    s_vi = np.exp(log_s_grid[best_idx[0]])

    print(f"Analytical posterior: N({post_mean:.4f}, {post_var:.4f})")
    print(f"VI approximation:     N({m_vi:.4f}, {s_vi**2:.4f})")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ELBO landscape
    axes[0].contour(M, np.exp(LOG_S), ELBO, levels=30)
    axes[0].plot(m_vi, s_vi, 'r*', markersize=15, label='VI optimum')
    axes[0].axvline(post_mean, color='green', linestyle='--', label='True posterior mean')
    axes[0].set_xlabel("m (mean of q)")
    axes[0].set_ylabel("s (std of q)")
    axes[0].set_title("ELBO Landscape")
    axes[0].legend()

    # Posterior comparison
    mu_range = np.linspace(-1, 4, 1000)
    true_post = stats.norm.pdf(mu_range, post_mean, np.sqrt(post_var))
    vi_post = stats.norm.pdf(mu_range, m_vi, s_vi)

    axes[1].plot(mu_range, true_post, 'g-', lw=2, label='True posterior')
    axes[1].plot(mu_range, vi_post, 'r--', lw=2, label='VI approximation')
    axes[1].axvline(true_mu, color='black', linestyle=':', label=f'True μ={true_mu}')
    axes[1].set_xlabel("μ")
    axes[1].set_ylabel("Density")
    axes[1].set_title("True Posterior vs VI Approximation")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("vi_demo.png", dpi=150)
    plt.show()

def run_all():
    """Run all Bayesian inference demonstrations."""
    visualize_conjugate_updates()

    # Metropolis-Hastings for N(3, 1) target
    log_target = lambda x: -0.5 * (x - 3)**2
    samples = metropolis_hastings(log_target, proposal_std=1.0, n_samples=10000)
    print(f"MH mean: {np.mean(samples):.4f} (true: 3.0)")
    print(f"MH std:  {np.std(samples):.4f} (true: 1.0)")

    # Gibbs for bivariate normal
    gibbs_samples = gibbs_bivariate_normal(rho=0.8, n_samples=10000)
    print(f"Gibbs correlation: {np.corrcoef(gibbs_samples[:,0], gibbs_samples[:,1])[0,1]:.4f} (true: 0.8)")

    variational_inference_demo()

if __name__ == "__main__":
    run_all()
```

## Interview Angle

!!! info "What Interviewers Look For"
    - **Bayesian vs. frequentist**: Choose Bayesian when you have meaningful prior information, need calibrated uncertainty estimates, have small data, or work in safety-critical domains. Frequentist is better for large-scale automated decisions where priors are hard to justify.
    - **"Explain variational inference"**: Approximate intractable posterior with a tractable family by maximizing ELBO = E_q[log likelihood] - KL(q || prior). Trade exactness for speed — VI is much faster than MCMC.
    - **"What's the ELBO and why does it matter?"** It's a lower bound on the log evidence. Maximizing it simultaneously fits the data (first term) and keeps the approximation close to the prior (second term). It's the training objective for VAEs.
    - **MCMC vs. VI**: MCMC is asymptotically exact but slow; VI is fast but approximate. MCMC for small-scale inference, VI for large-scale problems.
    - **"What's a conjugate prior and why is it useful?"** A prior that yields a posterior in the same family, enabling closed-form updates without integration. Beta-Binomial, Normal-Normal, Dirichlet-Multinomial are the big three.

## Common Follow-Up Questions

!!! question "Q1: What's the difference between the ELBO and the log marginal likelihood?"
    $\log p(\mathcal{D}) = \text{ELBO}(\phi) + \text{KL}(q(\theta;\phi) \| p(\theta \mid \mathcal{D}))$. Since KL $\geq 0$, the ELBO is a *lower bound* on the log evidence. Maximizing the ELBO is equivalent to minimizing the KL divergence between $q$ and the true posterior.

!!! question "Q2: Why does the VAE use the reparameterization trick?"
    The ELBO involves an expectation over $q(\mathbf{z} \mid \mathbf{x})$, which involves sampling. Standard gradients can't flow through stochastic nodes. The reparameterization $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$ moves the randomness to $\boldsymbol{\epsilon}$ (which doesn't need gradients), making $\mathbf{z}$ a deterministic function of $\phi$.

!!! question "Q3: How do you choose between MCMC and variational inference?"
    **MCMC**: When you need exact (asymptotically) posteriors, have moderate dimensions, and can afford computation time. **VI**: When you need fast inference, have large datasets or high dimensions, and can tolerate approximation. In practice, VI is used for neural network-based models (VAEs, Bayesian neural nets) and MCMC for smaller scientific models.

!!! question "Q4: What happens when the prior is misspecified?"
    With enough data, the likelihood dominates and the posterior converges to the truth regardless of the prior (Bernstein-von Mises theorem). In small samples, a bad prior can bias results. This motivates using weakly informative or hierarchical priors that are flexible enough to be "corrected" by data.

## Common Mistakes & Misconceptions

!!! warning "Common Pitfalls"
    - **Confusing MAP with full Bayesian inference**: MAP is a point estimate; it discards the shape of the posterior. Full Bayesian integrates over the posterior, providing calibrated uncertainty.
    - **Using uninformative priors blindly**: A "flat" prior on $\sigma$ is not flat on $\log\sigma$. Jeffreys priors are parameterization-invariant, but uniform priors are not.
    - **Ignoring MCMC diagnostics**: Always check convergence (R-hat < 1.01), effective sample size, and trace plots. Poor mixing leads to wrong posteriors.
    - **Treating VI posteriors as exact**: VI underestimates posterior variance (mode-seeking behavior). The approximation quality depends on the family $q$ chosen — mean-field assumes independence that may not hold.
    - **Conflating prior strength with prior width**: A $\mathcal{N}(0, 1000)$ prior is "weakly informative" in low dimensions but can cause problems in high dimensions where the prior volume grows exponentially.

## Connections

- **[Probability Fundamentals](probability-fundamentals.md)**: Bayes' theorem is the engine; this page is its full application.
- **[Distributions](distributions.md)**: Conjugate prior families (Beta-Binomial, Normal-Normal, Dirichlet-Multinomial) are distribution-specific closed-form solutions.
- **[Estimation Theory](estimation-theory.md)**: MAP estimation bridges Bayesian and frequentist approaches; the L2 = MAP proof connects regularization to priors.
- **[Entropy & KL Divergence](../information-theory/entropy-kl-divergence.md)**: KL divergence is the core of variational inference and the ELBO.
- **[Autoencoders & VAEs](../../deep-learning/architectures/autoencoders-vaes.md)**: The VAE is a direct application of variational inference with the ELBO as training objective.

## References

1. Gelman, A. et al. (2013). *Bayesian Data Analysis*, 3rd ed. CRC Press.
2. Bishop, C.M. (2006). *Pattern Recognition and Machine Learning*, Chapter 10–11. Springer.
3. Blei, D.M., Kucukelbir, A., & McAuliffe, J.D. (2017). "Variational Inference: A Review for Statisticians." *JASA*, 112(518), 859–877.
4. Kingma, D.P. & Welling, M. (2014). "Auto-Encoding Variational Bayes." *ICLR*.
5. Robert, C.P. (2007). *The Bayesian Choice*. Springer.
6. Neal, R.M. (2003). "Slice Sampling." *Annals of Statistics*, 31(3), 705–767.

## Where to go next

- Continue your journey with [Estimation Theory](./estimation-theory.md)
- Explore [Probabilistic Foundations](../../ml-fundamentals/probabilistic-foundations.md)
- See [Bayesian Methods in ML](../../ml-fundamentals/supervised-learning/naive-bayes.md)

## Walkthrough

???+ example "Step 1: Beta-Binomial — coin flipping"
    
    Coin flip with unknown bias $\theta$ (probability of heads).
    Prior: $\theta \sim \text{Beta}(2, 2)$ — weakly informed, peaked at 0.5.
    
    Prior mean: $E[\theta] = \frac{2}{2+2} = 0.50$, prior variance: $\frac{2 \times 2}{(2+2)^2(2+2+1)} = 0.05$
    
    Likelihood: $y \sim \text{Binomial}(n, \theta)$.

??? example "Step 2: Observe data and update"
    
    Flip the coin **n = 20** times, observe **k = 14** heads.
    
    Posterior: $\theta \mid y \sim \text{Beta}(\alpha_0 + k, \beta_0 + n - k) = \text{Beta}(2 + 14, 2 + 6) = \text{Beta}(16, 8)$
    
    Posterior mean: $\frac{16}{16+8} = 0.667$ (between prior 0.50 and MLE 0.70)
    Posterior variance: $\frac{16 \times 8}{(16+8)^2(16+8+1)} = 0.008$ — much more certain than prior.
    
    Credible interval (95%): $[0.472, 0.835]$ — using Beta quantiles.

??? example "Step 3: Sequential updating"
    
    Flip the coin another **30 times**, observe **22 heads**.
    
    Update posterior: $\text{Beta}(16 + 22, 8 + 8) = \text{Beta}(38, 16)$
    
    New posterior mean: $\frac{38}{38+16} = 0.704$
    
    Sequential result matches batch result: $\text{Beta}(2+14+22, 2+6+8) = \text{Beta}(38, 16)$. ✓
    
    After 50 flips: posterior $\text{Beta}(38, 16)$, 95% CI = $[0.575, 0.817]$.
    True bias $\theta = 0.65$ is within the credible interval.

??? example "Step 4: Normal-Normal — temperature measurement"
    
    Measure room temperature with a noisy thermometer.
    Prior: $\mu \sim \mathcal{N}(20, 4)$ (prior belief about Celsius temperature).
    
    Thermometer noise: $\sigma = 2$ (known).
    Three measurements: $x = [21.3, 19.8, 22.1]$.
    
    Precision-weighted update:

    $$\tau_n^2 = \left(\frac{1}{4} + \frac{3}{4}\right)^{-1} = 1.0, \quad \mu_n = 1.0 \times \left(\frac{20}{4} + \frac{3 \times 21.07}{4}\right) = 20.80$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    Posterior: $\mu \mid x \sim \mathcal{N}(20.80, 1.0)$ — 95% CI = $[18.84, 22.76]$.
    Compare: MLE = 21.07 (ignores prior), prior = 20.00 (ignores data). Posterior = precision-weighted compromise.


## Walkthrough

???+ example "Step 1: Beta-Binomial — coin flipping"
    
    Coin flip with unknown bias $\theta$ (probability of heads).
    Prior: $\theta \sim \text{Beta}(2, 2)$ — weakly informed, peaked at 0.5.
    
    Prior mean: $E[\theta] = \frac{2}{2+2} = 0.50$, prior variance: $\frac{2 \times 2}{(2+2)^2(2+2+1)} = 0.05$
    
    Likelihood: $y \sim \text{Binomial}(n, \theta)$.

??? example "Step 2: Observe data and update"
    
    Flip the coin **n = 20** times, observe **k = 14** heads.
    
    Posterior: $\theta \mid y \sim \text{Beta}(\alpha_0 + k, \beta_0 + n - k) = \text{Beta}(2 + 14, 2 + 6) = \text{Beta}(16, 8)$
    
    Posterior mean: $\frac{16}{16+8} = 0.667$ (between prior 0.50 and MLE 0.70)
    Posterior variance: $\frac{16 \times 8}{(16+8)^2(16+8+1)} = 0.008$ — much more certain than prior.
    
    Credible interval (95%): $[0.472, 0.835]$ — using Beta quantiles.

??? example "Step 3: Sequential updating"
    
    Flip the coin another **30 times**, observe **22 heads**.
    
    Update posterior: $\text{Beta}(16 + 22, 8 + 8) = \text{Beta}(38, 16)$
    
    New posterior mean: $\frac{38}{38+16} = 0.704$
    
    Sequential result matches batch result: $\text{Beta}(2+14+22, 2+6+8) = \text{Beta}(38, 16)$. ✓
    
    After 50 flips: posterior $\text{Beta}(38, 16)$, 95% CI = $[0.575, 0.817]$.
    True bias $\theta = 0.65$ is within the credible interval.

??? example "Step 4: Normal-Normal — temperature measurement"
    
    Measure room temperature with a noisy thermometer.
    Prior: $\mu \sim \mathcal{N}(20, 4)$ (prior belief about Celsius temperature).
    
    Thermometer noise: $\sigma = 2$ (known).
    Three measurements: $x = [21.3, 19.8, 22.1]$.
    
    Precision-weighted update:

    $$\tau_n^2 = \left(\frac{1}{4} + \frac{3}{4}\right)^{-1} = 1.0, \quad \mu_n = 1.0 \times \left(\frac{20}{4} + \frac{3 \times 21.07}{4}\right) = 20.80$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    Posterior: $\mu \mid x \sim \mathcal{N}(20.80, 1.0)$ — 95% CI = $[18.84, 22.76]$.
    Compare: MLE = 21.07 (ignores prior), prior = 20.00 (ignores data). Posterior = precision-weighted compromise.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "In the Beta-Binomial conjugate model, if the prior is Beta(α, β) and you observe k successes in n trials, what is the posterior?", "options": ["Beta(k, n-k)", "Beta(α + k, β + n - k)", "Beta(α + n, β + k)", "Beta(αk, β(n-k))"], "correct": 1, "explanation": "The posterior is Beta(α + k, β + n - k). The posterior mean is a weighted average of the prior mean α/(α+β) and the MLE k/n, with weights determined by the prior strength (α+β) relative to the data size n."}, {"question": "What is the key difference between MAP estimation and full Bayesian inference?", "options": ["MAP uses priors while full Bayesian does not", "MAP produces a point estimate by maximizing the posterior, while full Bayesian retains the entire posterior distribution", "MAP is only applicable to conjugate models", "Full Bayesian inference always requires MCMC sampling"], "correct": 1, "explanation": "MAP collapses the posterior to a single point (argmax), discarding the shape of the distribution. Full Bayesian inference retains the entire posterior p(θ|D) and integrates over uncertainty when making predictions via the posterior predictive distribution."}, {"question": "Why does the VAE use the reparameterization trick?", "options": ["To reduce the number of parameters in the model", "To enable backpropagation through stochastic sampling nodes by making z a deterministic function of parameters", "To speed up convergence of the ELBO optimization", "To ensure the prior p(z) is always Gaussian"], "correct": 1, "explanation": "Standard gradients cannot flow through stochastic nodes. The reparameterization z = μ + σ ⊙ ε (where ε ~ N(0,I)) moves the randomness to ε, making z a deterministic function of the variational parameters φ, which enables gradient-based optimization via backpropagation."}, {"question": "In variational inference, what does maximizing the ELBO simultaneously achieve?", "options": ["Minimizes the KL divergence from the prior to the posterior", "Maximizes the reconstruction accuracy (data fit) while keeping the approximation close to the prior", "Directly computes the exact posterior distribution", "Eliminates the need for a decoder network"], "correct": 1, "explanation": "The ELBO = E_q[log p(D|θ)] - KL(q(θ) || p(θ)). The first term encourages the approximation to explain the data well (reconstruction), while the second term regularizes it to stay close to the prior. Maximizing ELBO tightens the lower bound on the log evidence."}, {"question": "What is the key property of the Gibbs sampling acceptance rate, and what requirement must be met?", "options": ["Acceptance rate is always below 50%; requires a good proposal distribution", "Acceptance rate is 100%; requires ability to sample from each full conditional distribution", "Acceptance rate varies; requires symmetric proposals", "Acceptance rate is 100%; requires the target to be Gaussian"], "correct": 1, "explanation": "Gibbs sampling is a special case of Metropolis-Hastings where each variable is sampled conditioned on all others, giving a 100% acceptance rate. The requirement is that you must be able to sample from each full conditional p(θ_j | θ_{-j}, D). No proposal distribution tuning is needed."}]'></div>

<div class="flashcard-deck" data-deck-id="bayesian-inference" data-cards='[
  {"front": "In the Beta-Binomial conjugate model with prior Beta(alpha, beta), what is the posterior after k successes in n trials?", "back": "Beta(alpha + k, beta + n - k). The posterior mean is a weighted average of the prior mean and the MLE."},
  {"front": "What is the key difference between MAP estimation and full Bayesian inference?", "back": "MAP produces a point estimate by maximizing the posterior. Full Bayesian inference retains the entire posterior distribution and integrates over uncertainty."},
  {"front": "Why does the VAE use the reparameterization trick?", "back": "To enable backpropagation through stochastic sampling nodes. z = mu + sigma * epsilon rewrites z as a deterministic function of parameters plus independent noise."},
  {"front": "In variational inference, what does maximizing the ELBO achieve?", "back": "ELBO = E_q[log p(D|theta)] - KL(q(theta) || p(theta)). It maximizes reconstruction accuracy while keeping the approximation close to the prior."},
  {"front": "What is the acceptance rate of Gibbs sampling and what is required?", "back": "Gibbs sampling has a 100% acceptance rate. It requires the ability to sample from each full conditional distribution p(theta_j | theta_{-j}, D)."},
  {"front": "What is posterior predictive distribution?", "back": "p(x_new | D) = integral p(x_new | theta) p(theta | D) dtheta. It makes predictions by averaging over all plausible parameter values weighted by their posterior probability."}
]'></div>

