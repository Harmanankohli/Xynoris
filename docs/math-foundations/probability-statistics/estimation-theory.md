---
title: Estimation Theory
tags:
  - math-foundations
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Estimation Theory

## TL;DR

Estimation theory answers: "Given data, what parameter values make this data most plausible?" Maximum Likelihood Estimation (MLE) finds the parameters that maximize the probability of the observed data. Maximum A Posteriori (MAP) adds a prior — and L2 regularization is exactly MAP with a Gaussian prior. The bias-variance decomposition (MSE = Bias² + Variance) explains why biased estimators like Ridge can outperform unbiased ones. The Cramér-Rao lower bound sets a fundamental floor on how accurate any unbiased estimator can be.

## Intuition

!!! tip "Estimation as Optimization Meets Statistics"
    Think of estimation as answering: "Given data, what parameter values make this data most plausible?" MLE asks "what parameters maximize the probability of seeing this data?" while MAP asks "what parameters are most probable given both the data and my prior beliefs?" The beautiful insight: adding L2 regularization to your loss function is *exactly* the same as encoding a Gaussian prior belief about your parameters. Regularization isn't a hack — it's principled Bayesian reasoning.

## How It Works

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

For a Gaussian distribution, the MLE has a simple closed-form solution.

#### MLE for Gaussian

For $x_i \sim \mathcal{N}(\mu, \sigma^2)$, the log-likelihood captures the fit via squared error:

$$\ell(\mu, \sigma^2) = -\frac{n}{2}\log(2\pi) - \frac{n}{2}\log\sigma^2 - \frac{1}{2\sigma^2}\sum_{i=1}^n (x_i - \mu)^2$$

Setting the derivative w.r.t. $\mu$ to zero gives the sample mean — intuitively, the center of the data that minimizes total squared distance:

$$\frac{1}{\sigma^2}\sum_{i=1}^n (x_i - \mu) = 0 \implies \boxed{\hat{\mu}_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^n x_i = \bar{x}}$$

For $\mu = 5$, $\sigma = 2$, and $n = 100$ data points, $\hat{\mu}_{\text{MLE}}$ will be close to 5 with standard error $\sigma/\sqrt{n} = 0.2$.

Setting the derivative w.r.t. $\sigma^2$ to zero gives the MLE variance — the average squared deviation from the mean:

$$-\frac{n}{2\sigma^2} + \frac{1}{2\sigma^4}\sum_{i=1}^n (x_i - \mu)^2 = 0 \implies \boxed{\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2}$$

This is the **biased** estimator (divides by $n$, not $n-1$). For $n=10$, it systematically underestimates the true variance by about 10%.

#### MLE for Bernoulli

For $x_i \sim \text{Bernoulli}(p)$, the log-likelihood sums the log-probabilities of each outcome:

$$\ell(p) = \sum_{i=1}^n [x_i \log p + (1-x_i) \log(1-p)]$$

Differentiating and solving gives the sample proportion:

$$\sum_{i=1}^n \frac{x_i}{p} - \frac{n - \sum x_i}{1-p} = 0 \implies \boxed{\hat{p}_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^n x_i = \bar{x}}$$

If 73 out of 100 users click, $\hat{p}_{\text{MLE}} = 0.73$.

#### MLE for Poisson

For $x_i \sim \text{Poisson}(\lambda)$, the log-likelihood involves a factorial term that's constant w.r.t. $\lambda$:

$$\ell(\lambda) = \sum_{i=1}^n [x_i \log\lambda - \lambda - \log(x_i!)]$$

Solving $\frac{d\ell}{d\lambda} = 0$:

$$\frac{\sum x_i}{\lambda} - n = 0 \implies \boxed{\hat{\lambda}_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^n x_i = \bar{x}}$$

The MLE for all three distributions (Gaussian, Bernoulli, Poisson) is the sample mean — different distributions share this property when the mean is the parameter of interest. If the average page view count is 3.5 per day, the MLE rate is $\hat{\lambda} = 3.5$.

### Maximum A Posteriori (MAP) Estimation

MAP incorporates a prior $p(\theta)$, giving you the parameter value that's most probable given both data and prior knowledge:

$$\hat{\theta}_{\text{MAP}} = \arg\max_\theta \, p(\theta \mid \mathcal{D}) = \arg\max_\theta \left[\log p(\mathcal{D} \mid \theta) + \log p(\theta)\right]$$

The posterior decomposes into log-likelihood plus log-prior (the evidence term is constant w.r.t. $\theta$ and drops out):

$$\underbrace{\log p(\theta \mid \mathcal{D})}_{\text{log posterior}} = \underbrace{\log p(\mathcal{D} \mid \theta)}_{\text{log likelihood}} + \underbrace{\log p(\theta)}_{\text{log prior}} - \underbrace{\log p(\mathcal{D})}_{\text{constant w.r.t. } \theta}$$

The posterior decomposes into likelihood, prior, and a constant evidence term.

### L2 Regularization = MAP with Gaussian Prior

**Theorem**: Ridge regression ($L2$ penalty) is equivalent to MAP estimation with a Gaussian prior on the weights. This is the key connection between statistics and ML practice.

**Proof**: Consider linear regression $\mathbf{y} = \mathbf{X}\mathbf{w} + \boldsymbol{\epsilon}$ with $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$.

The likelihood multiplies the independent Gaussian noise contributions:

$$p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}) = \prod_{i=1}^n \mathcal{N}(y_i \mid \mathbf{x}_i^T\mathbf{w}, \sigma^2)$$

Taking logs gives the familiar squared-error loss:

$$\log p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2$$

Now place a Gaussian prior on $\mathbf{w}$ — this encodes a belief that weights tend to be small:

$$p(\mathbf{w}) = \mathcal{N}(\mathbf{w} \mid \mathbf{0}, \tau^2 \mathbf{I}) = \prod_j \frac{1}{\sqrt{2\pi\tau^2}}\exp\left(-\frac{w_j^2}{2\tau^2}\right)$$

The Gaussian prior places higher probability on weights closer to zero.

| Symbol | Meaning |
|---|---|
| $\tau^2$ | prior variance (how large weights are expected to be) |
| $\mathbf{I}$ | identity matrix (weights are independent a priori) |

The log-prior penalizes the squared L2 norm of the weights:

$$\log p(\mathbf{w}) = -\frac{d}{2}\log(2\pi\tau^2) - \frac{1}{2\tau^2}\|\mathbf{w}\|^2$$

The MAP objective maximizes the sum of log-likelihood and log-prior. Dropping constants, this becomes minimizing the sum of squared error and a penalty:

$$\hat{\mathbf{w}}_{\text{MAP}} = \arg\max_\mathbf{w} \left[-\frac{1}{2\sigma^2}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2 - \frac{1}{2\tau^2}\|\mathbf{w}\|^2\right]$$

Maximizing the posterior is equivalent to minimizing a regularized squared error.

$$= \arg\min_\mathbf{w} \left[\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2 + \frac{\sigma^2}{\tau^2}\|\mathbf{w}\|^2\right]$$

Letting $\lambda = \sigma^2 / \tau^2$ gives the ridge regression objective with a closed-form solution:

$$\boxed{\hat{\mathbf{w}}_{\text{MAP}} = \arg\min_\mathbf{w} \left[\|\mathbf{y} - \mathbf{X}\mathbf{w}\|^2 + \lambda\|\mathbf{w}\|^2\right] = (\mathbf{X}^T\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}}$$

This is exactly ridge regression. The regularization strength $\lambda = \sigma^2 / \tau^2$ balances data fit ($\sigma^2$) against prior confidence ($\tau^2$). A smaller $\tau^2$ (stronger prior belief in small weights) increases $\lambda$. For example, if $\sigma^2 = 1$ and $\tau^2 = 0.1$, then $\lambda = 10$ — strong regularization.

Similarly, **L1 regularization** (Lasso) corresponds to MAP with a **Laplace prior** $p(w_j) \propto \exp(-|w_j|/b)$.

### Bias and Variance of Estimators

An estimator $\hat{\theta}$ is a function of the data (itself a random variable). Its quality is measured by:

**Bias** — how far the estimator is from the truth on average:

$$\text{Bias}(\hat{\theta}) = \mathbb{E}[\hat{\theta}] - \theta$$

An estimator is **unbiased** if $\text{Bias}(\hat{\theta}) = 0$.

**Variance** — how much the estimator bounces around from sample to sample:

$$\text{Var}(\hat{\theta}) = \mathbb{E}[(\hat{\theta} - \mathbb{E}[\hat{\theta}])^2]$$

**Mean Squared Error** (bias-variance decomposition) combines both into one measure of total error:

$$\text{MSE}(\hat{\theta}) = \mathbb{E}[(\hat{\theta} - \theta)^2] = \text{Bias}(\hat{\theta})^2 + \text{Var}(\hat{\theta})$$

| Estimator | Bias | Variance |
|---|---|---|
| $\hat{\mu}_{\text{MLE}} = \bar{x}$ | 0 | $\sigma^2/n$ |
| $\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum(x_i - \bar{x})^2$ | $-\sigma^2/n$ | $2\sigma^4/(n-1)$ |
| Unbiased variance ($n-1$) | 0 | $2\sigma^4/(n-1)$ |

**Examples**:
- $\hat{\mu}_{\text{MLE}} = \bar{x}$ is unbiased: $\mathbb{E}[\bar{x}] = \mu$
- $\hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum(x_i - \bar{x})^2$ is biased: $\mathbb{E}[\hat{\sigma}^2_{\text{MLE}}] = \frac{n-1}{n}\sigma^2$
- The unbiased version divides by $n-1$ (Bessel's correction)

MLE estimators are **asymptotically unbiased** and **asymptotically efficient** (achieve the Cramér-Rao bound as $n \to \infty$).

### Fisher Information and Cramér-Rao Bound

The **Fisher information** quantifies how much information a single observation carries about $\theta$ — it's the curvature of the log-likelihood:

$$\mathcal{I}(\theta) = \mathbb{E}\left[\left(\frac{\partial \log p(x \mid \theta)}{\partial \theta}\right)^2\right] = -\mathbb{E}\left[\frac{\partial^2 \log p(x \mid \theta)}{\partial \theta^2}\right]$$

For $n$ i.i.d. observations, the total Fisher information is $n\mathcal{I}(\theta)$. A sharply peaked log-likelihood means high Fisher information — the data strongly constrains $\theta$.

**Cramér-Rao Lower Bound** (CRLB): For any unbiased estimator $\hat{\theta}$, the minimum possible variance is bounded by the inverse Fisher information:

$$\text{Var}(\hat{\theta}) \geq \frac{1}{n\mathcal{I}(\theta)}$$

This is a **fundamental limit**: no unbiased estimator can have variance below this bound. An estimator achieving the bound is called **efficient**.

**For the Gaussian mean**: $\mathcal{I}(\mu) = 1/\sigma^2$, so $\text{Var}(\hat{\mu}) \geq \sigma^2/n$. The sample mean achieves this bound — it is the Minimum Variance Unbiased Estimator (MVUE). If $\sigma=2$ and $n=100$, the CRLB says $\text{Var}(\hat{\mu}) \geq 4/100 = 0.04$, and the sample mean achieves exactly $0.04$.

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
