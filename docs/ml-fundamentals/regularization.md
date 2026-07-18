---
title: Regularization
tags:
  - ml-fundamentals
  - regularization
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Regularization

## Regularization Comparison

```mermaid
flowchart LR
    Overfit["Overfitting?"] --> L1["L1 Lasso<br/>Sparsity"]
    Overfit --> L2["L2 Ridge<br/>Shrinkage"]
    Overfit --> Drop["Dropout<br/>NN only"]
    Overfit --> Early["Early Stopping"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

When a model memorizes the training data instead of learning general patterns, it fails on new examples — this is called **overfitting**. Regularization is the fix: it adds a small penalty to the training process that discourages the model from making any single feature too important. **L1 (Lasso)** penalty is aggressive — it zeroes out features that do not matter (useful when you want to know *which* features to ignore). **L2 (Ridge)** penalty is gentler — it shrinks all feature weights but keeps them all active. **Elastic Net** is a mixture of both.

## Intuition

Imagine a student preparing for an exam. **No regularization** is like memorizing every detail of the textbook — you'll ace the practice test but struggle with new questions (overfitting). **Regularization** is like forcing yourself to focus on the key concepts and ignore minor details — you'll score slightly lower on practice but generalize much better to the real exam.

Mathematically, regularization tells the optimizer: "Minimize the training error, but also keep the model parameters small." Large parameters typically mean the model is fitting noise. By constraining the parameter magnitudes, we force the model to find simpler explanations for the data.

## How It Works

### The Core Idea

Standard empirical risk minimization minimizes only the training loss:

$$\min_w L(w) = \frac{1}{n} \sum_{i=1}^{n} \ell(y_i, f(x_i; w))$$


Regularization adds a penalty term $\Omega(w)$:

$$\min_w L(w) + \lambda \Omega(w)$$


???+ eli5 "🧸 Explain Like I'm 5"
    Penalizing complexity with numbers. Training loss L(w) = 0.15 (fits training set well). Weight vector w = [2.3, -15.7, 0.1, 8.9, -22.1] (5 features). L2 penalty: Ω(w) = 2.3² + 15.7² + 0.1² + 8.9² + 22.1² = 5.29 + 246.49 + 0.01 + 79.21 + 488.41 = 819.41. With λ=0.01: total objective = 0.15 + 0.01×819.41 = 0.15 + 8.19 = 8.34. Optimizer now balances: lowering L(w) (fit data better) vs lowering Ω(w) (shrink weights). Large weights (−22.1, −15.7) penalized heavily (squared). Solution: w_reg = [2.1, -8.3, 0.09, 6.2, -10.5], L(w_reg) = 0.22 (slightly worse fit), Ω(w_reg) = 189.4, total = 0.22 + 0.01×189.4 = 2.11 (much better objective). Increased λ=0.1: w shrinks more [1.5, -4.2, 0.05, 3.1, -5.8], L=0.35, Ω=58.3, total = 0.35 + 5.83 = 6.18. Trade-off: λ too small → overfit (memorize noise), λ too large → underfit (ignore signal).

The hyperparameter $\lambda$ controls the strength of the penalty. Higher $\lambda$ means more regularization (simpler model). $\lambda = 0$ recovers standard unregularized training.

### L2 Regularization (Ridge)

Penalizes the sum of squared weights:

$$\Omega(w) = \|w\|_2^2 = \sum_{j=1}^{d} w_j^2$$


For linear regression, the Ridge objective is:

$$\min_w \|Xw - y\|_2^2 + \lambda \|w\|_2^2$$


???+ eli5 "🧸 Explain Like I'm 5"
    Ridge closed-form solution. Dataset: n=100 samples, d=5 features. Design matrix X (100×5), target y (100×1). Unregularized OLS: w_OLS = (X^T X)^{-1} X^T y. Problem: X^T X might be singular (det ≈ 0) if features correlated. Example: feature 3 ≈ 2×feature 1 → X^T X = [[10, 0.5, 20, ...], [0.5, 8, 1, ...], [20, 1, 40, ...], ...] (row 3 ≈ 2×row 1). Det(X^T X) ≈ 0 → (X^T X)^{-1} undefined or numerically unstable (huge entries like ±10^8). Ridge fix: add λI = 0.1 × [[1,0,0,0,0], [0,1,0,0,0], ..., [0,0,0,0,1]]. New matrix: X^T X + λI = [[10.1, 0.5, 20, ...], [0.5, 8.1, 1, ...], [20, 1, 40.1, ...], ...]. Diagonal boost makes det > 0 → always invertible. Weights: w_ridge = (X^T X + 0.1I)^{-1} X^T y = [1.8, -3.2, 0.5, 2.1, -1.5] (smaller than w_OLS = [2.9, -18.3, 0.8, 15.2, -2.7]). All weights shrunk toward zero (squared penalty w_j²), but none exactly zero.

**Closed-form solution**: $w = (X^TX + \lambda I)^{-1}X^Ty$

**Key properties:**
- Shrinks all weights toward zero but never exactly to zero.
- Equivalent to placing a Gaussian prior on weights (MAP estimation).
- The added $\lambda I$ term makes the matrix invertible even when $X^TX$ is singular (multicollinearity).
- Differentiable everywhere — easy to optimize with gradient descent.

### L1 Regularization (Lasso)

Penalizes the sum of absolute weights:

$$\Omega(w) = \|w\|_1 = \sum_{j=1}^{d} |w_j|$$


For linear regression, the Lasso objective is:

$$\min_w \|Xw - y\|_2^2 + \lambda \|w\|_1$$


???+ eli5 "🧸 Explain Like I'm 5"
    Lasso is the stricter cousin of Ridge. Instead of squaring the weights, it charges a flat tax **λ‖w‖₁** on their absolute size, with each dial paying **|wⱼ|** per unit of magnitude. Settings that barely help get taxed all the way down to exactly zero, while genuinely useful ones survive. That built-in amputation makes Lasso a feature selector: it shrinks weights and then drops the useless ones entirely, producing a sparse model.

**Key properties:**
- Produces **sparse** solutions — many weights become exactly zero.
- Performs implicit feature selection (features with zero weight are excluded).
- Equivalent to placing a Laplace prior on weights.
- No closed-form solution — requires iterative methods (coordinate descent, proximal gradient).
- The diamond-shaped L1 constraint region has corners at the axes, making it likely the optimal solution lands on an axis (setting a weight to zero).

### Elastic Net

Combines L1 and L2:

$$\Omega(w) = \alpha \|w\|_1 + (1 - \alpha) \|w\|_2^2$$


???+ eli5 "🧸 Explain Like I'm 5"
    Elastic Net mixing L1 and L2. Features: f₁ and f₂ highly correlated (r=0.95), f₃ irrelevant. OLS: w = [8.3, -7.9, 0.5] (f₁ and f₂ fight, unstable). Lasso (α=1.0, λ=1.0): picks f₁ arbitrarily, drops f₂. Result: w_lasso = [3.2, 0.0, 0.0] (sparse, but lost f₂'s info). Ridge (α=0.0, λ=1.0): w_ridge = [2.1, 1.9, 0.3] (no sparsity, keeps weak f₃). Elastic Net (α=0.5, λ=1.0): penalty = 0.5×(|w₁|+|w₂|+|w₃|) + 0.5×(w₁²+w₂²+w₃²). L1 part (α=0.5) pushes toward sparsity. L2 part (1-α=0.5) groups correlated features. Result: w_elastic = [1.8, 1.6, 0.0] (f₁ and f₂ both kept with similar weights, f₃ zeroed). Best of both: grouped selection (correlated features shrink together) + sparsity (irrelevant features dropped). Tuning α: high α (→1.0) = more sparse, low α (→0.0) = more grouping.

Where $\alpha \in [0, 1]$ controls the mix. $\alpha = 1$ is pure Lasso, $\alpha = 0$ is pure Ridge.

**Why combine them?** Lasso can be unstable when features are correlated — it arbitrarily selects one feature from a correlated group. Elastic Net's L2 component encourages grouped selection (correlated features get similar weights).

### Dropout (Deep Learning)

For neural networks, dropout randomly sets a fraction $p$ of activations to zero during training. At test time, all activations are used but scaled by $(1-p)$.

**Effect**: Each forward pass trains a different sub-network. The ensemble effect reduces co-adaptation of neurons, acting as an implicit regularizer that reduces variance.

### Geometric Intuition

- **L2** constrains weights to lie within a hypersphere. The contour of the penalty is smooth, so the solution typically has all small but nonzero weights.
- **L1** constrains weights to lie within a diamond (in 2D) or cross-polytope (in higher dimensions). The corners and edges of this shape align with axes, making sparse solutions likely.

## Key Equations

**Ridge (L2) closed-form solution**:

$$\hat{w}_{\text{ridge}} = (X^TX + \lambda I)^{-1}X^Ty$$

Where:
- $X$ = design matrix ($n \times d$)
- $y$ = target vector
- $\lambda$ = regularization strength (hyperparameter)
- $I$ = identity matrix

**Elastic Net objective**:

$$\min_w \frac{1}{2n}\|Xw - y\|_2^2 + \lambda \left(\alpha \|w\|_1 + \frac{1-\alpha}{2}\|w\|_2^2\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Ridge adds a small penalty λI to the diagonal of X^TX before inverting. Without regularization,
    if two features are nearly identical, X^TX is nearly singular (can't invert cleanly) — Ridge
    inflates the diagonal to make it invertible, and shrinks all weights proportionally. The
    closed-form gives the exact solution in one step (no iteration needed). Elastic Net blends
    L1 and L2 penalties with mixing ratio α: α=1 is pure Lasso (sparse), α=0 is pure Ridge
    (smooth), α=0.5 gives both sparsity and stability. This is useful when you have correlated
    features where pure Lasso picks one arbitrarily.

Where:
- $\alpha$ = L1 ratio (mixing parameter in $[0,1]$)
- $\lambda$ = overall regularization strength

**Lasso subgradient condition** (for coordinate $j$):

$$\frac{\partial}{\partial w_j} L = 0 \implies w_j = \text{sign}(\hat{w}_j^{\text{OLS}}) \max(|\hat{w}_j^{\text{OLS}}| - \lambda, 0)$$


???+ eli5 "🧸 Explain Like I'm 5"
    Soft-thresholding operator (Lasso's signature). Weight j=2: OLS estimate ŵ₂^OLS = 3.5 (unregularized). Lasso λ=1.5. Soft-threshold formula: w₂ = sign(3.5) × max(|3.5| - 1.5, 0) = (+1) × max(2.0, 0) = +2.0. Shrunk from 3.5 to 2.0 (penalty subtracted). Weight j=4: ŵ₄^OLS = 0.8. Soft-threshold: w₄ = sign(0.8) × max(0.8 - 1.5, 0) = (+1) × max(-0.7, 0) = (+1) × 0 = 0.0. Below threshold → zeroed out. Weight j=5: ŵ₅^OLS = -2.3. Soft-threshold: w₅ = sign(-2.3) × max(2.3 - 1.5, 0) = (-1) × max(0.8, 0) = -0.8. Shrunk from -2.3 to -0.8. Summary: strong weights (|ŵ^OLS| > λ) shrink but survive; weak weights (|ŵ^OLS| ≤ λ) zero out. This is coordinate descent update rule for Lasso. Compare Ridge (no zeros): w_j = ŵ_j^OLS / (1 + λ) (continuous shrinkage, no thresholding).

This is the soft-thresholding operator — weights below $\lambda$ in magnitude are shrunk to exactly zero.

<div class="equation-explorer" data-fn="(x-1)*(x-1) + l*x*x" data-label="Regularized Loss = (w-1)² + λw² (target weight at w=1)" data-xmin="-1" data-xmax="2" data-ymin="0" data-ymax="5" data-params='[{"name":"l","min":0,"max":5,"default":1,"step":0.05,"label":"λ (regularization)"}]'></div>

## Code Implementation

### Scikit-learn

```python
import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

np.random.seed(42)
n, d = 100, 50
X = np.random.randn(n, d)
# True weights: only 5 features matter
w_true = np.zeros(d)
w_true[:5] = [3, -2, 1.5, -1, 0.5]
y = X @ w_true + np.random.randn(n) * 0.5

# Ridge Regression
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
print(f"Ridge CV MSE: {-cross_val_score(ridge, X, y, scoring='neg_mean_squared_error', cv=5).mean():.4f}")

# Lasso (sparse recovery)
lasso = make_pipeline(StandardScaler(), Lasso(alpha=0.1))
lasso.fit(X, y)
n_nonzero = np.sum(lasso[-1].coef_ != 0)
print(f"Lasso non-zero coefficients: {n_nonzero} (true: 5)")

# Elastic Net
elastic = make_pipeline(StandardScaler(), ElasticNet(alpha=0.1, l1_ratio=0.5))
print(f"ElasticNet CV MSE: {-cross_val_score(elastic, X, y, scoring='neg_mean_squared_error', cv=5).mean():.4f}")
```

### From Scratch

```python
import numpy as np

class RidgeRegression:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        n, d = X.shape
        # Closed-form: (X^T X + lambda I)^-1 X^T y
        self.weights = np.linalg.solve(
            X.T @ X + self.alpha * np.eye(d),
            X.T @ y
        )
        return self

    def predict(self, X):
        return X @ self.weights


class LassoRegression:
    """Coordinate descent for Lasso."""
    def __init__(self, alpha=0.1, max_iter=1000, tol=1e-4):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        n, d = X.shape
        self.weights = np.zeros(d)
        X = X / np.std(X, axis=0)  # standardize for fair comparison

        for iteration in range(self.max_iter):
            w_old = self.weights.copy()
            for j in range(d):
                # Residual without feature j
                residual = y - X @ self.weights + self.weights[j] * X[:, j]
                # Soft-thresholding
                rho = X[:, j] @ residual / n
                self.weights[j] = np.sign(rho) * max(abs(rho) - self.alpha, 0)

            if np.max(np.abs(self.weights - w_old)) < self.tol:
                break
        return self

    def predict(self, X):
        return X @ self.weights

# Usage
ridge = RidgeRegression(alpha=1.0).fit(X, y)
lasso = LassoRegression(alpha=0.1).fit(X, y)
print(f"Ridge non-zero weights: {np.sum(np.abs(ridge.weights) > 1e-6)}")
print(f"Lasso non-zero weights: {np.sum(np.abs(lasso.weights) > 1e-6)}")
```

## Interview Angle

**What interviewers ask:**
- "What's the difference between L1 and L2 regularization? When would you use each?"
- "Why does L1 produce sparse solutions but L2 doesn't?"
- "How does regularization connect to the bias-variance tradeoff?"
- "What's the probabilistic interpretation of L1 vs. L2?"

**What they look for:**
- Clear understanding that regularization adds bias but reduces variance, and that the net effect improves generalization.
- Geometric explanation for sparsity (diamond corners vs. smooth sphere).
- Probabilistic interpretation (L2 = Gaussian prior, L1 = Laplace prior).
- Practical knowledge: standardize features before regularizing (so the penalty is scale-invariant).

## Common Follow-Up Questions

1. **Why must you standardize features before regularization?**

   Without standardization, features with larger scales get penalized more, which is arbitrary. Regularization should treat all features equally.
2. **How do you choose $\lambda$?**

   Cross-validation. Try a log-spaced grid (e.g., $10^{-4}$ to $10^{4}$) and pick the value with best validation performance.
3. **What about L0 regularization?**

   L0 penalizes the count of nonzero weights, directly enforcing sparsity. But it's NP-hard to optimize, so L1 is used as a convex surrogate.
4. **Does regularization apply to neural networks?**

   Yes. Weight decay is L2 regularization on network weights. Dropout is a separate regularization technique specific to deep learning.

## Common Mistakes & Misconceptions

- **"L1 always finds the true features."** — Lasso is consistent (recovers true features) only under certain conditions (e.g., restricted isometry property). With highly correlated features, it can arbitrarily select one.
- **"Regularization only matters for small datasets."** — Even with large datasets, regularization helps when models are highly overparameterized (e.g., deep learning with millions of parameters).
- **"You should always regularize."** — If you have more data than parameters and no multicollinearity, unregularized models can work fine. Regularization is most valuable when $d \gg n$ or when features are correlated.
- **"Dropout is the same as L2."** — Dropout has different effects: it's multiplicative noise, not additive penalty, and it forces redundancy in learned representations.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"regularization","label":"Regularization","url":"./"},"next":[{"id":"dropout","label":"Dropout &amp; Regularization","url":"../deep-learning/training-practices/dropout-regularization.md","desc":"Deep learning regularization"}],"related":[{"id":"bias-variance","label":"Bias-Variance Tradeoff","url":"bias-variance-tradeoff.md","desc":"Primary tool for navigating this tradeoff"},{"id":"cross-validation","label":"Cross-Validation","url":"cross-validation.md","desc":"Select regularization hyperparameter \u03bb"},{"id":"hyperparameter-tuning","label":"Hyperparameter Tuning","url":"hyperparameter-tuning.md","desc":"Choosing \u03bb and \u03b1"},{"id":"probabilistic-foundations","label":"Probabilistic Foundations","url":"probabilistic-foundations.md","desc":"MAP estimation with priors"},{"id":"multivariable-calculus","label":"Multivariable Calculus","url":"../math-foundations/calculus/multivariable-calculus.md","desc":"Lagrange multipliers and constrained optimization"},{"id":"estimation-theory","label":"Estimation Theory","url":"../math-foundations/probability-statistics/estimation-theory.md","desc":"MLE + L2 = MAP with Gaussian prior"}]}'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does L1 regularization (Lasso) produce sparse solutions while L2 (Ridge) does not?", "options": ["L1 penalizes fewer features than L2", "The L1 constraint region is a diamond with corners on the axes, so the optimization is likely to hit a corner where some weights are exactly zero; the L2 spherical constraint has no corners", "L1 uses coordinate descent while L2 uses gradient descent", "L1 multiplies weights by zero during training while L2 divides them"], "correct": 1, "explanation": "Geometrically, L1 constrains weights to a diamond (cross-polytope) with sharp corners on the coordinate axes. The loss function&#39;s contours most often intersect the constraint at a corner, where one or more weights are exactly zero. L2&#39;s smooth spherical constraint has no corners, so weights are shrunk but rarely reach exactly zero."}, {"question": "What is the probabilistic interpretation of L2 regularization (Ridge)?", "options": ["L2 corresponds to placing a Laplace prior on the weights and computing the MAP estimate", "L2 corresponds to placing a Gaussian prior on the weights: w ~ N(0, (1/λ)I), and the MAP estimate is equivalent to the Ridge solution", "L2 has no probabilistic interpretation — it is purely an optimization heuristic", "L2 corresponds to maximizing the likelihood without any prior"], "correct": 1, "explanation": "With a Gaussian prior w ~ N(0, (1/λ)I), the MAP objective becomes log-likelihood + log-prior = -||Xw - y||² - λ||w||², which is exactly the Ridge regression objective. This connection shows regularization is principled Bayesian inference, not just a heuristic."}, {"question": "Why must you standardize features before applying regularization?", "options": ["Standardization is optional and only speeds up convergence", "Without standardization, features with larger scales get penalized more by the norm penalty, which is arbitrary — regularization should treat all features equally regardless of their units", "Standardization converts the regularization penalty from L1 to L2", "Standardization is required for the closed-form Ridge solution to exist"], "correct": 1, "explanation": "Regularization penalizes weight magnitudes. If feature X₁ is in meters (range 0.001-0.01) and X₂ is in kilometers (range 1000-10000), X₁ needs a much larger weight to have the same effect. Penalizing these weights equally is unfair. Standardizing ensures all features are on the same scale."}, {"question": "How does Elastic Net combine the benefits of L1 and L2 regularization?", "options": ["It applies L1 to half the features and L2 to the other half", "It uses the L1 penalty to encourage sparsity (feature selection) and the L2 penalty to handle correlated features by encouraging grouped selection of correlated features with similar weights", "It alternates between L1 and L2 at each training iteration", "It multiplies the L1 and L2 penalties together"], "correct": 1, "explanation": "Lasso alone can be unstable with correlated features — it arbitrarily picks one. Elastic Net&#39;s L2 component encourages correlated features to have similar weights (grouped selection), while the L1 component still drives irrelevant features to zero. The mixing parameter α controls the balance."}, {"question": "What is dropout in deep learning, and how does it relate to regularization?", "options": ["Dropout permanently removes neurons that are not useful", "Dropout randomly sets a fraction p of activations to zero during training, forcing the network to learn redundant representations and reducing co-adaptation — acting as an implicit regularizer", "Dropout is the same as L2 regularization applied to activations", "Dropout is only used during inference to speed up predictions"], "correct": 1, "explanation": "During training, dropout randomly zeros activations with probability p, so each forward pass uses a different sub-network. This prevents neurons from co-adapting (relying on specific other neurons) and creates an implicit ensemble effect. At test time, all activations are used but scaled by (1-p)."}]'></div>

<div class="flashcard-deck" data-deck-id="regularization" data-cards='[
  {"front": "What is the key difference between L1 and L2 regularization?", "back": "L1 (Lasso) drives some weights to exactly zero, performing implicit feature selection. L2 (Ridge) shrinks all weights toward zero but never to exactly zero."},
  {"front": "Why does L1 produce sparse solutions geometrically?", "back": "The L1 constraint region is a diamond with corners on the coordinate axes. The loss function contours most often intersect at a corner, setting some weights to zero."},
  {"front": "What is the probabilistic interpretation of L2 regularization?", "back": "L2 corresponds to placing a Gaussian prior on the weights. The MAP estimate with this prior is equivalent to the Ridge regression solution."},
  {"front": "Why must you standardize features before applying regularization?", "back": "Without standardization, features with larger scales get penalized more by the norm penalty, which is arbitrary. Regularization should treat all features equally."},
  {"front": "What is Elastic Net and when should you use it?", "back": "It combines L1 and L2 penalties. Use it when features are correlated, since Lasso arbitrarily selects one feature from a correlated group while Elastic Net groups them."},
  {"front": "How do you choose the regularization parameter lambda?", "back": "Via cross-validation with a log-spaced grid (e.g., from 10^{-4} to 10^{4}), picking the value with the best validation performance."},
  {"front": "What is the closed-form solution for Ridge regression?", "back": "w = (X^T X + lambda I)^{-1} X^T y. The added lambda I ensures the matrix is always invertible even when X^T X is singular due to multicollinearity."}
]'></div>

