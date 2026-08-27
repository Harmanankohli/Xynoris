---
title: "Sampling Methods"
tags:
  - probability-statistics
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Sampling Methods

## TL;DR

Sometimes you need to know the average or typical value of something, but the math is too complicated to work out exactly — so instead you **sample** (generate lots of random examples) and use those examples to estimate the answer. This comes up constantly in Bayesian models where you want to know the range of plausible answers. Three main strategies: **rejection sampling** (generate proposals, throw away ones that don't fit your target well — simple but wasteful), **importance sampling** (keep all proposals but weight each one by how representative it is), and **MCMC / Markov Chain Monte Carlo** (build a random walk that gradually gravitates toward the region you care about — slower to set up but works in high dimensions). Each is a tradeoff between simplicity and how well it scales.

## Intuition

You want to know the average height of all teenagers, but you can only measure a few. Rejection sampling: stand in a park, guess which teenagers to measure, then reject ones that don't match your population distribution. Wasteful but simple.

Importance sampling: measure everyone in sight, then give each measurement a weight based on how representative they are. No rejection, but some weights are tiny (many teenagers in the park, few at the library — the library teens carry huge weight).

MCMC: start with one teenager, then "walk" to another who looks similar, then to another. After enough steps, the set of visited teenagers looks like a fair sample from the full population. The walking must obey rules (detailed balance) to converge to the right distribution.

```mermaid
graph TD
    subgraph "Sampling Problem"
        A["Target p(x) — intractable<br/>Want: E_p[f(x)]"]
    end
    subgraph "Methods"
        B["Rejection Sampling:<br/>Propose from q(x)<br/>Accept with prob p(x)/Mq(x)"]
        C["Importance Sampling:<br/>Sample from q(x)<br/>Weight each by p(x)/q(x)"]
        D["MCMC:<br/>Build chain with<br/>stationary distribution p(x)"]
    end
    subgraph "Dimensionality"
        E["Low-D: rejection okay<br/>IS can be efficient"]
        F["High-D: rejection fails<br/>MCMC essential"]
    end
    A --> B
    A --> C
    A --> D
    B --> E
    C --> E
    D --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### The Problem: Intractable Expectations

In Bayesian inference, we often need expectations under the posterior $p(z \mid x)$:

$$\mathbb{E}_{p(z|x)}[f(z)] = \int f(z) p(z|x) \, dz$$

But the posterior's normalizing constant $p(x) = \int p(x|z)p(z) \, dz$ is typically intractable. Sampling methods approximate the integral:

$$\mathbb{E}_{p(z|x)}[f(z)] \approx \frac{1}{N} \sum_{i=1}^N f(z_i), \quad z_i \sim p(z|x)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Suppose you want to know the average weight of apples in an orchard of 10,000 trees —
    way too many to weigh every apple. Instead you pick 200 apples at random and average
    them. The larger formula (the integral) is the exact answer you'd get if you could
    weigh every apple in continuous space. The sampling approximation (the sum) is what
    you actually compute: pick N apples from the distribution, apply your function f to
    each, and average. The law of large numbers guarantees that as N grows, the
    approximation converges to the true answer. The only catch is that you need to be
    able to draw those random apples directly from the distribution p(z|x) — and in
    Bayesian inference, that's often not possible. The three sampling methods (rejection,
    importance, MCMC) are three different workarounds for that constraint.

The challenge: we can evaluate $p(z|x)$ up to a constant (we can compute unnormalized density $\tilde{p}(z) = p(x|z)p(z)$) but cannot sample from it directly. All three methods leverage the unnormalized density.

### Rejection Sampling

Sample from a tractable **proposal distribution** $q(z)$, then accept/reject based on the target-to-proposal ratio:

1. Choose a proposal $q(z)$ and constant $M$ such that $M q(z) \geq \tilde{p}(z)$ for all $z$.
2. Sample $z \sim q(z)$ and $u \sim \text{Uniform}[0, M q(z)]$.
3. Accept $z$ if $u \leq \tilde{p}(z)$, otherwise reject and repeat.

The acceptance rate is proportional to $\int \tilde{p}(z) \, dz / M$ — if $M$ is too large (e.g., target is peaked and proposal is diffuse), almost all samples are rejected.

| Symbol | Meaning |
|---|---|
| $\tilde{p}(z)$ | unnormalized target density |
| $q(z)$ | proposal density (must be easy to sample) |
| $M$ | envelope constant: $M q(z) \geq \tilde{p}(z)$ |

**Mini-example:** Target is Beta(3, 9) (unnormalized). Proposal is Uniform[0, 1] with $M = \max_z \tilde{p}(z) / q(z) \approx 0.5 / 1 = 0.5$. E[acceptance rate] = $\int_0^1 \tilde{p}(z) dz / M = (1 / B(3, 9)) / 0.5 \approx 0.015$. Only ~1.5% of samples accepted.

???+ eli5 "🧸 Explain Like I'm 5"
    You want to catch only big blue fish from a lake, but your net catches every fish. Rejection sampling: toss the net, look at each fish you caught, throw back the small ones. You need a big enough net (M) to catch every possible big fish, but a bigger net means more small fish to throw back. In high-dimensional water, finding any big fish at all becomes nearly impossible.

### Importance Sampling

Instead of rejecting samples, keep everything but assign weights:

$$\mathbb{E}_p[f(z)] \approx \frac{1}{N} \sum_{i=1}^N w_i f(z_i), \quad w_i = \frac{\tilde{p}(z_i)}{q(z_i)}$$

where $z_i \sim q(z)$. Normalize weights for stability: $\tilde{w}_i = w_i / \sum w_j$.

If $q(z)$ is close to $p(z)$, all weights are similar and the estimator is efficient. If $q$ is far from $p$, some weights dominate — effective sample size $N_{\text{eff}} = (\sum w_i)^2 / \sum w_i^2$ drops.

| Symbol | Meaning |
|---|---|
| $w_i$ | importance weight |
| $\tilde{w}_i$ | normalized weight |
| $N_{\text{eff}}$ | effective sample size |

**Mini-example:** $p(z) \propto e^{-z^2/2}$ (Gaussian), $q(z) \propto e^{-z^2/4}$ (wider Gaussian). Sample $[0.1, 0.5, -0.3]$ from $q$. Weights: $w_i = p(z_i)/q(z_i) = e^{-z_i^2/2} / e^{-z_i^2/4} = e^{-z_i^2/4}$. For $z=2$, $e^{-4/4} \approx 0.368$ — lower weight because $q$ over-samples tails.

???+ eli5 "🧸 Explain Like I'm 5"
    You measured students in the hallway (easy to reach), but you wanted the school average. Hallway kids are different from library kids. Importance sampling says: keep every measurement, but give each a "how typical is this kid?" weight. A kid from the library gets extra weight because they're rare in the hallway. Done right, the weighted average matches the school average.

### Self-Normalized Importance Sampling

When $\tilde{p}$ is known only up to a normalizing constant:

$$\mathbb{E}_p[f(z)] \approx \frac{\sum_{i=1}^N w_i f(z_i)}{\sum_{i=1}^N w_i}, \quad w_i = \frac{\tilde{p}(z_i)}{q(z_i)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Standard importance sampling needs to know the normalizing constant of p(z) so
    it can compute exact weights. Self-normalized IS sidesteps this: just divide the
    weighted function values by the total of all the weights. Think of it as a customer
    satisfaction poll where you don't know how many people visited the restaurant — you
    don't need to. You ask 50 randomly intercepted diners, weight each review by how
    typical that diner is of your target customer, sum the weighted scores, and divide
    by the total weight. The denominator automatically scales everything correctly. This
    is slightly biased (the ratio of two estimates isn't the same as the estimate of a
    ratio) but the bias shrinks to zero as N grows, and it works even when you can only
    evaluate an unnormalized version of your target distribution.

This is biased for finite $N$ (ratio of expectations ≠ expectation of ratio) but consistent as $N \to \infty$. Most practical Bayesian applications use this form.

### Markov Chain Monte Carlo (MCMC)

MCMC builds a Markov chain whose stationary distribution is the target $p(z)$. After a **burn-in** period, the chain's states are (correlated) samples from $p(z)$.

#### Metropolis-Hastings Algorithm

1. Start at current state $z^{(t)}$.
2. Propose $z^* \sim q(z^* \mid z^{(t)})$ from a conditional proposal.
3. Compute acceptance probability:

$$A = \min\left(1, \frac{\tilde{p}(z^*) q(z^{(t)} \mid z^*)}{\tilde{p}(z^{(t)}) q(z^* \mid z^{(t)})}\right)$$

4. Accept $z^*$ with probability $A$, otherwise stay at $z^{(t)}$.

The acceptance ratio cancels the normalizing constant — we only need $\tilde{p}(z)$. The proposal $q$ can be anything, but efficiency depends on it being a good local approximation.

| Symbol | Meaning |
|---|---|
| $z^{(t)}$ | current state at iteration $t$ |
| $z^*$ | proposed next state |
| $q(z^* \mid z^{(t)})$ | proposal distribution (e.g., Gaussian centered at $z^{(t)}$) |
| $A$ | acceptance probability |

???+ eli5 "🧸 Explain Like I'm 5"
    MCMC is a curious explorer in a foggy landscape. You stand at your current spot. You pick a random direction and take a step. If the ground rises (higher probability), you happily move there. If it drops, you sometimes move anyway — you're curious about valleys too. But if it drops a lot, you usually stay put. After wandering for a long time, the places you've visited are distributed just like the landscape shape. This works even in high-dimensional fog.

#### Random Walk Metropolis (RWM)

The simplest proposal: $q(z^* \mid z^{(t)}) = \mathcal{N}(z^{(t)}, \sigma^2 I)$. Tune $\sigma$ to achieve acceptance rate ~0.234 (optimal for high-D). Too small: chain explores slowly. Too large: most proposals rejected.

#### Hamiltonian Monte Carlo (HMC)

HMC augments the parameter space with auxiliary momentum variables and simulates Hamiltonian dynamics. Proposals are far away with high acceptance probability:

$$H(z, r) = -\log \tilde{p}(z) + \frac{1}{2} r^T M^{-1} r$$

where $r$ is momentum and $M$ is the mass matrix. Simulate gradient-informed trajectories using leapfrog integration:

$$r \leftarrow r - \frac{\epsilon}{2} \nabla_z U(z), \quad z \leftarrow z + \epsilon M^{-1} r, \quad r \leftarrow r - \frac{\epsilon}{2} \nabla_z U(z)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of a blind explorer stumbling randomly, HMC gives the explorer a skateboard
    and a hill map. The Hamiltonian H is the total energy: potential energy (how uphill
    you are, which is low near high-probability regions) plus kinetic energy (how fast
    the skateboard is going). The explorer starts by kicking the skateboard in a random
    direction. Then leapfrog integration rolls them forward in small alternating steps
    — half-kick the skateboard, slide forward, half-kick again. Because the kick
    direction comes from the gradient of the hill, the skateboard naturally curves
    toward high-probability valleys rather than stumbling blindly. At the end of the
    trajectory, a standard accept/reject step corrects for any tiny numerical errors in
    the simulation. Result: proposals land far away from the start with near-100%
    acceptance, covering the distribution much faster than a random walk.

HMC explores high-dimensional posteriors much more efficiently than RWM by using gradient information.

**Mini-example (1D Gaussian target):** Target $p(z) \propto \exp(-z^2/2)$. RWM proposal: $q(z^* \mid z) = \mathcal{N}(z, 1)$. HMC: gradient $\nabla_z U = z$, so a momentum update is $r \leftarrow r - \epsilon z / 2$. HMC accepts at near 100% while taking larger steps.

#### Gibbs Sampling

A special case of MH where each coordinate is updated from its conditional distribution:

$$z_i^{(t+1)} \sim p(z_i \mid z_1^{(t+1)}, \dots, z_{i-1}^{(t+1)}, z_{i+1}^{(t)}, \dots, z_d^{(t)})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine five friends arranging themselves in a group photo. It's too hard to
    coordinate everyone at once, so the photographer goes one person at a time: "Given
    where everyone else is standing, where's the best spot for you?" Each person moves
    to the ideal position given the current positions of all the others. Then the next
    person goes. After cycling through everyone a few times, the group settles into a
    natural arrangement. That's Gibbs sampling — update one variable at a time from its
    conditional distribution while treating all others as fixed constants. The key
    requirement is that each "where's the best spot for you?" question must be answerable
    — the conditional distribution for each variable must be a known, sampleable form.
    Because each step draws from the exact conditional, the acceptance probability is
    always 1 — Gibbs never rejects.

The acceptance probability is always 1 — Gibbs sampling never rejects. Requires tractable conditional distributions.

### Rejection vs. Importance vs. MCMC

| Property | Rejection | Importance | MCMC |
|---|---|---|---|
| Samples are i.i.d. | Yes | Yes | No (correlated) |
| Requires good proposal | Yes | Yes | Moderate |
| Effective in high-D | No | No | Yes (with HMC) |
| Unbiased estimate | Yes | Yes (IS) / No (SNIS) | Yes (in limit) |
| Computational cost | Medium (wasteful) | Low | High |

### Effective Sample Size

MCMC samples are autocorrelated, so the effective number of independent samples is:

$$N_{\text{eff}} = \frac{N}{1 + 2\sum_{k=1}^\infty \rho_k}$$

???+ eli5 "🧸 Explain Like I'm 5"
    If you poll 100 people but they're all from the same family and hold identical
    opinions, you effectively have one independent data point, not 100. MCMC samples
    have the same problem: each state is similar to the previous state, so nearby samples
    aren't truly independent. The effective sample size formula counts how many
    genuinely independent samples your chain is worth. The autocorrelation ρ_k measures
    how similar a sample is to the one k steps earlier — high ρ means the chain moves
    slowly and most samples are near-duplicates. The denominator gets large when
    autocorrelation is high, shrinking N_eff well below N. A well-tuned MCMC chain
    targets N_eff / N around 0.3 to 0.5. Running multiple parallel chains and checking
    that they produce consistent N_eff values is a standard convergence check.

where $\rho_k$ is the autocorrelation at lag $k$. A well-tuned chain has $N_{\text{eff}} / N \approx 0.3\text{--}0.5$.

## Key Equations

1. **Importance Sampling Estimator** — weighted average from proposal distribution:

$$\mathbb{E}_p[f] \approx \frac{1}{N} \sum_{i=1}^N \frac{\tilde{p}(z_i)}{q(z_i)} f(z_i), \quad z_i \sim q(z)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.

   Each sample is reweighted by the density ratio. Works when $q(z) > 0$ wherever $\tilde{p}(z) > 0$.

2. **Metropolis-Hastings Acceptance Probability** — ensures detailed balance:

$$A(z^*, z^{(t)}) = \min\left(1, \frac{\tilde{p}(z^*) q(z^{(t)} \mid z^*)}{\tilde{p}(z^{(t)}) q(z^* \mid z^{(t)})}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.

   If the proposal is symmetric ($q(z^* \mid z) = q(z \mid z^*)$), this simplifies to $\min(1, \tilde{p}(z^*)/\tilde{p}(z^{(t)}))$.

3. **Effective Sample Size** — how many independent samples an MCMC chain is worth:

$$N_{\text{eff}} = \frac{N}{1 + 2\sum_{k=1}^\infty \rho_k}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.

4. **HMC Hamiltonian** — energy function that guides proposals:

$$H(z, r) = -\log \tilde{p}(z) + \frac{1}{2} r^T M^{-1} r$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.

   The gradient of $-\log \tilde{p}(z)$ provides the force that moves the proposal toward high-probability regions.

## Code Implementation

```python
import numpy as np
from scipy.stats import beta, norm, gaussian_kde
import matplotlib.pyplot as plt

# --- Rejection Sampling ---
def rejection_sample(target_logp, proposal, sample_proposal, M, n_samples=10000):
    """
    target_logp: function log of unnormalized target density
    proposal: function density of proposal distribution
    sample_proposal: function that samples from proposal
    M: envelope constant such that exp(target_logp(z)) <= M * proposal(z)
    """
    samples = []
    n_accepted = 0
    while len(samples) < n_samples:
        z = sample_proposal()
        u = np.random.uniform(0, M * proposal(z))
        if u <= np.exp(target_logp(z)):
            samples.append(z)
            n_accepted += 1
    return np.array(samples), n_accepted / n_samples * 100

# Target: Beta(3, 9)
def target_logp(z):
    if z < 0 or z > 1:
        return -np.inf
    return 2 * np.log(z) + 8 * np.log(1 - z)  # up to constant

M = 15.0  # envelope constant
samples, accept_rate = rejection_sample(
    target_logp,
    lambda z: 1.0,  # Uniform[0, 1]
    lambda: np.random.uniform(0, 1),
    M, n_samples=5000
)
print(f"Rejection sampling: acceptance rate = {accept_rate:.1f}%")

# --- Importance Sampling ---
def importance_sampling(target_logp, proposal_logp, sample_proposal, n_samples=10000):
    z = sample_proposal(n_samples)
    log_weights = target_logp(z) - proposal_logp(z)
    weights = np.exp(log_weights - np.max(log_weights))  # normalize for stability
    weights = weights / weights.sum()
    # Effective sample size
    n_eff = 1 / np.sum(weights**2)
    return z, weights, n_eff

# Target: N(0, 1), Proposal: N(0, 2) — wider
target = lambda z: -0.5 * z**2
proposal_logp = lambda z: -0.25 * z**2 - 0.5 * np.log(4 * np.pi)
sample_proposal = lambda n: np.random.randn(n) * 2

z, weights, n_eff = importance_sampling(target, proposal_logp, sample_proposal, 10000)
print(f"IS: Effective sample size = {n_eff:.0f} / 10000")

# Weighted mean
weighted_mean = np.sum(weights * z)
print(f"Weighted mean = {weighted_mean:.3f} (true: 0.0)")

# --- Metropolis-Hastings MCMC ---
def metropolis_hastings(target_logp, n_samples=10000, init=0.0, proposal_std=1.0):
    samples = np.zeros(n_samples)
    current = init
    current_logp = target_logp(current)
    n_accepted = 0

    for i in range(n_samples):
        # Propose from Gaussian centered at current
        proposal = current + np.random.randn() * proposal_std
        proposal_logp = target_logp(proposal)

        # Acceptance ratio (symmetric proposal, so q ratio = 1)
        log_alpha = proposal_logp - current_logp
        if np.log(np.random.uniform()) < log_alpha:
            current = proposal
            current_logp = proposal_logp
            n_accepted += 1

        samples[i] = current

    return samples, n_accepted / n_samples

# Target: mixture of two Gaussians
def mix_logp(z):
    return np.log(0.3 * norm.pdf(z, -2, 0.5) + 0.7 * norm.pdf(z, 2, 1.0))

samples_mh, accept_rate = metropolis_hastings(mix_logp, 20000, init=0.0, proposal_std=2.0)
print(f"MH: acceptance rate = {accept_rate:.1%}")

# Diagnose: trace plot and autocorrelation
def autocorr(x, max_lag=50):
    n = len(x)
    x = x - x.mean()
    acov = np.array([np.sum(x[:n-l] * x[l:]) / (n - l) for l in range(max_lag)])
    return acov / acov[0]

ac = autocorr(samples_mh[5000:], 100)  # after burn-in
print(f"MH: lag-1 autocorrelation = {ac[1]:.3f}")

# Effective sample size (simplified)
rho_sum = 2 * np.sum(ac[1:])
n_eff_mh = len(samples_mh[5000:]) / (1 + rho_sum) if rho_sum > -1 else len(samples_mh[5000:])
print(f"MH: N_eff = {n_eff_mh:.0f} / {len(samples_mh[5000:])}")

# --- Hamiltonian Monte Carlo (simplified 1D) ---
def hmc_1d(target_grad, target_logp, n_samples=2000, epsilon=0.1, L=10, init=0.0):
    """HMC for 1D with unit mass."""
    samples = np.zeros(n_samples)
    current_q = init
    n_accepted = 0

    for i in range(n_samples):
        current_p = np.random.randn()  # momentum
        q, p = current_q, current_p

        # Leapfrog integration
        p = p - epsilon * target_grad(q) / 2
        for _ in range(L - 1):
            q = q + epsilon * p
            p = p - epsilon * target_grad(q)
        q = q + epsilon * p
        p = p - epsilon * target_grad(q) / 2
        p = -p  # negate for symmetric proposal

        # Accept/reject
        current_H = -target_logp(current_q) + 0.5 * current_p**2
        proposed_H = -target_logp(q) + 0.5 * p**2
        if np.random.uniform() < np.exp(current_H - proposed_H):
            current_q = q
            n_accepted += 1

        samples[i] = current_q

    return samples, n_accepted / n_samples

# 1D Gaussian target
target_grad_1d = lambda q: q  # gradient of -log N(0,1) = q
target_logp_1d = lambda q: -0.5 * q**2

samples_hmc, hmc_accept = hmc_1d(target_grad_1d, target_logp_1d, 2000, epsilon=0.3, L=20)
print(f"HMC: acceptance rate = {hmc_accept:.1%}")
print(f"HMC: mean = {samples_hmc.mean():.3f}, std = {samples_hmc.std():.3f}")
```

## Interview Angle

!!! info "What Interviewers Want"
    - **Method selection:** "You need to sample from a 100-dimensional posterior. Which method? Why not rejection sampling?" Rejection sampling's acceptance rate is exponential in dimensionality — infeasible. MCMC (HMC) is the standard.
    - **Diagnosing MCMC:** "Your MCMC chain gives bimodal samples but you know the posterior is unimodal. What's wrong?" The chain hasn't mixed — proposal std is too small, or the chain is stuck in one mode. Run multiple chains, check R-hat.
    - **Importance sampling failure modes:** "When does importance sampling have high variance?" When the proposal is far from the target — a few samples get huge weights and dominate. Effective sample size captures this.

**Common question phrasings:**

- "Compare rejection sampling, importance sampling, and MCMC. When would you use each?"
- "How do you diagnose whether an MCMC chain has converged?"
- "Your importance sampling estimator has very high variance. What do you change?"

## Common Follow-Up Questions

- **Q: What is the curse of dimensionality for sampling methods?**
  A: In high dimensions, most of the probability mass concentrates in a thin shell far from the mode. Rejection sampling's acceptance rate drops as $O(\exp(-cd))$, and importance sampling's ESS collapses. MCMC with gradient information (HMC) is the only practical option for $d > 20$.

- **Q: How does simulated annealing relate to sampling?**
  A: Annealing runs MCMC while gradually cooling a temperature parameter: $p_T(z) \propto p(z)^{1/T}$. At high T the distribution is diffuse; at low T it concentrates on modes. Combined with MCMC, this creates Annealed Importance Sampling (AIS), which estimates the normalizing constant.

- **Q: How do you choose the proposal distribution in Metropolis-Hastings?**
  A: The optimal proposal for RWM in high-D has acceptance rate ~0.234. Tune the proposal variance to hit this. Adaptive MCMC can learn the proposal online, but must be used carefully to preserve ergodicity.

- **Q: What's the difference between burn-in and thinning?**
  A: Burn-in discards early samples that depend on the initial state (before the chain converges to stationary). Thinning keeps every k-th sample to reduce autocorrelation. Modern practice: don't thin unless memory-constrained — all samples (after burn-in) contribute to the estimate.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Confusing rejection sampling acceptance rate with MCMC acceptance rate. Rejection sampling wastes computation on rejected proposals. MCMC's "rejection" means staying put, which still contributes a sample (the same state is counted again).
    - **Mistake:** Not checking whether importance weights have bounded variance. If $\text{Var}_q[w(z)] = \infty$, the estimator has infinite variance and never converges. Ensure the proposal has heavier tails than the target.
    - **Mistake:** Using MCMC samples as if they're i.i.d. for standard error estimation. MCMC samples are correlated — use batch means or the ESS formula to compute standard errors.
    - **Mistake:** Running a single MCMC chain with a single initialization. Use multiple chains with overdispersed starting points and check $\hat{R} < 1.01$ (Gelman-Rubin diagnostic).
    - **Mistake:** Using slice sampling or Gibbs for problems with strong parameter correlations. HMC with a well-conditioned mass matrix is dramatically more efficient.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"sampling-methods","label":"Sampling Methods","url":"./"},"next":[{"id":"bayesian-inference","label":"Bayesian Inference","url":"./bayesian-inference.md"}],"prereqs":[{"id":"probability-fundamentals","label":"Probability Fundamentals","url":"./probability-fundamentals.md","desc":"Densities, expectations, conditional probability"},{"id":"distributions","label":"Distributions","url":"./distributions.md","desc":"Common probability distributions"}],"related":[{"id":"stochastic-processes","label":"Stochastic Processes","url":"./stochastic-processes.md","desc":"Markov chains"},{"id":"variational-inference","label":"Variational Inference","url":"../optimization/elbo-and-vi.md","desc":"VI as deterministic alternative to MCMC"},{"id":"generative-models","label":"Generative Models","url":"../../deep-learning/generative-models/index.md","desc":"Sampling from learned densities"}]}'></div>

## References

- Robert, C. & Casella, G. (2004). *Monte Carlo Statistical Methods.* (Comprehensive reference.)
- Neal, R. (2011). *MCMC Using Hamiltonian Dynamics.* (HMC chapter.)
- Brooks, S., Gelman, A., Jones, G., & Meng, X. (2011). *Handbook of Markov Chain Monte Carlo.*
- Gelman, A. et al. (2013). *Bayesian Data Analysis*, 3rd ed. Chapters 10-12.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is rejection sampling impractical in high dimensions?", "options": ["The proposal distribution becomes impossible to define", "The acceptance rate drops exponentially with dimensionality because the probability mass concentrates in a thin shell far from the mode", "Rejection sampling only works for discrete distributions", "High-dimensional rejection is computationally faster, not slower"], "correct": 1, "explanation": "In high dimensions, the target density is typically very peaked while the proposal spreads mass over a large volume. The envelope constant M required to cover the target grows exponentially with dimension, causing acceptance rate ~ O(exp(-cd)). For d=100, youd effectively never accept."}, {"question": "What is the effective sample size (ESS) and what does it measure in importance sampling?", "options": ["ESS is the number of samples you collected", "ESS = (sum w_i)^2 / sum w_i^2 measures how many independent samples the weighted set is worth. Low ESS means a few samples dominate", "ESS is the variance of the importance weights", "ESS is always equal to N for importance sampling"], "correct": 1, "explanation": "ESS quantifies the quality of importance sampling. If weights are uniform, ESS = N. If one weight dominates (99.9% of total mass), ESS ~ 1 — the estimate is driven by one sample with potentially high variance. ESS < N/10 indicates the proposal is poorly matched to the target."}, {"question": "What is the purpose of the acceptance ratio in Metropolis-Hastings?", "options": ["It rejects bad proposals to ensure convergence to the target distribution via detailed balance", "It makes the chain deterministic", "It ensures proposals are always accepted", "It estimates the normalizing constant"], "correct": 0, "explanation": "The acceptance ratio ensures detailed balance: P(z -> z^*) / P(z^* -> z) = p(z^*) / p(z). This guarantees the Markov chains stationary distribution is the target p(z). Without it, the chain would drift toward high-density regions without correct probability."}, {"question": "In importance sampling, why does the proposal need heavier tails than the target?", "options": ["Heavier tails ensure the importance weights have finite variance by avoiding very large ratios p(z)/q(z) when q(z) is tiny", "Heavier tails make sampling faster", "Heavier tails reduce the number of samples needed", "Heavier tails give unbiased estimates while lighter tails are biased"], "correct": 0, "explanation": "If the proposal q has lighter tails than the target p, then in the tails p(z) / q(z) can be enormous, giving infinite variance for the importance weights. A heavy-tailed proposal (e.g., Cauchy) ensures the ratio remains bounded or has finite variance."}, {"question": "How does Hamiltonian Monte Carlo (HMC) achieve better sampling efficiency than random walk Metropolis in high dimensions?", "options": ["HMC uses gradient information to propose far-away states with high acceptance probability, avoiding the inefficient random walk", "HMC samples each dimension independently", "HMC does not require a proposal distribution", "HMC always accepts proposals"], "correct": 0, "explanation": "Random walk Metropolis explores via a diffusion process: after T steps, the expected squared distance scales as O(T) with many rejected proposals. HMC augments with momentum and simulates Hamiltonian dynamics using gradients, achieving O(T^2) exploration with near-100% acceptance, making it dramatically more efficient in high dimensions."}]'></div>

<div class="flashcard-deck" data-deck-id="sampling-methods" data-cards='[
  {"front": "What is the key weakness of rejection sampling in high dimensions?", "back": "Acceptance rate drops exponentially with dimension. The envelope constant M grows exponentially, making the method impractical for d > 10."},
  {"front": "What does effective sample size (ESS) measure in importance sampling?", "back": "ESS = (sum w_i)^2 / sum w_i^2. It measures how many independent samples the weighted set is equivalent to. Low ESS means high variance estimates."},
  {"front": "What does the Metropolis-Hastings acceptance ratio guarantee?", "back": "It ensures detailed balance so the chains stationary distribution equals the target p(z). For symmetric proposals, A = min(1, p(z^*)/p(z))."},
  {"front": "Why must an importance sampling proposal have heavier tails than the target?", "back": "To keep importance weights p(z)/q(z) bounded. If q has lighter tails, p(z)/q(z) -> infinity in the tails, giving infinite variance."},
  {"front": "How does HMC outperform random walk Metropolis?", "back": "HMC uses gradients to propose long-distance moves with high acceptance. RWM diffuses O(T) while HMC achieves O(T^2) exploration of state space."},
  {"front": "What is the Gelman-Rubin R-hat diagnostic?", "back": "Run multiple chains from overdispersed starts. R-hat = sqrt(V_hat / W) where V_hat is pooled variance and W is within-chain variance. R-hat < 1.01 indicates convergence."},
  {"front": "What is the difference between burn-in and thinning?", "back": "Burn-in discards early samples before the chain reaches stationarity. Thinning keeps every k-th sample to reduce autocorrelation. Thinning is optional if memory is sufficient."}
]'></div>

