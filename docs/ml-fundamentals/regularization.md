# Regularization

## TL;DR

Regularization is the technique of adding a penalty term to the loss function to discourage overly complex models. L1 (Lasso) encourages sparsity, L2 (Ridge) encourages small weights, and Elastic Net combines both. The core idea: trade a small increase in bias for a large decrease in variance to improve generalization.

## Intuition

Imagine a student preparing for an exam. **No regularization** is like memorizing every detail of the textbook — you'll ace the practice test but struggle with new questions (overfitting). **Regularization** is like forcing yourself to focus on the key concepts and ignore minor details — you'll score slightly lower on practice but generalize much better to the real exam.

Mathematically, regularization tells the optimizer: "Minimize the training error, but also keep the model parameters small." Large parameters typically mean the model is fitting noise. By constraining the parameter magnitudes, we force the model to find simpler explanations for the data.

## How It Works

### The Core Idea

Standard empirical risk minimization minimizes only the training loss:

$$\min_w L(w) = \frac{1}{n} \sum_{i=1}^{n} \ell(y_i, f(x_i; w))$$

Regularization adds a penalty term $\Omega(w)$:

$$\min_w L(w) + \lambda \Omega(w)$$

The hyperparameter $\lambda$ controls the strength of the penalty. Higher $\lambda$ means more regularization (simpler model). $\lambda = 0$ recovers standard unregularized training.

### L2 Regularization (Ridge)

Penalizes the sum of squared weights:

$$\Omega(w) = \|w\|_2^2 = \sum_{j=1}^{d} w_j^2$$

For linear regression, the Ridge objective is:

$$\min_w \|Xw - y\|_2^2 + \lambda \|w\|_2^2$$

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

**Key properties:**
- Produces **sparse** solutions — many weights become exactly zero.
- Performs implicit feature selection (features with zero weight are excluded).
- Equivalent to placing a Laplace prior on weights.
- No closed-form solution — requires iterative methods (coordinate descent, proximal gradient).
- The diamond-shaped L1 constraint region has corners at the axes, making it likely the optimal solution lands on an axis (setting a weight to zero).

### Elastic Net

Combines L1 and L2:

$$\Omega(w) = \alpha \|w\|_1 + (1 - \alpha) \|w\|_2^2$$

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

Where:
- $\alpha$ = L1 ratio (mixing parameter in $[0,1]$)
- $\lambda$ = overall regularization strength

**Lasso subgradient condition** (for coordinate $j$):

$$\frac{\partial}{\partial w_j} L = 0 \implies w_j = \text{sign}(\hat{w}_j^{\text{OLS}}) \max(|\hat{w}_j^{\text{OLS}}| - \lambda, 0)$$

This is the soft-thresholding operator — weights below $\lambda$ in magnitude are shrunk to exactly zero.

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

1. **Why must you standardize features before regularization?** — Without standardization, features with larger scales get penalized more, which is arbitrary. Regularization should treat all features equally.
2. **How do you choose $\lambda$?** — Cross-validation. Try a log-spaced grid (e.g., $10^{-4}$ to $10^{4}$) and pick the value with best validation performance.
3. **What about L0 regularization?** — L0 penalizes the count of nonzero weights, directly enforcing sparsity. But it's NP-hard to optimize, so L1 is used as a convex surrogate.
4. **Does regularization apply to neural networks?** — Yes. Weight decay is L2 regularization on network weights. Dropout is a separate regularization technique specific to deep learning.

## Common Mistakes & Misconceptions

- **"L1 always finds the true features."** — Lasso is consistent (recovers true features) only under certain conditions (e.g., restricted isometry property). With highly correlated features, it can arbitrarily select one.
- **"Regularization only matters for small datasets."** — Even with large datasets, regularization helps when models are highly overparameterized (e.g., deep learning with millions of parameters).
- **"You should always regularize."** — If you have more data than parameters and no multicollinearity, unregularized models can work fine. Regularization is most valuable when $d \gg n$ or when features are correlated.
- **"Dropout is the same as L2."** — Dropout has different effects: it's multiplicative noise, not additive penalty, and it forces redundancy in learned representations.

## Connections

- **[Bias-Variance Tradeoff](bias-variance-tradeoff.md)**: Regularization is the primary practical tool for navigating this tradeoff.
- **[Cross-Validation](cross-validation.md)**: Used to select the regularization hyperparameter $\lambda$.
- **[Hyperparameter Tuning](hyperparameter-tuning.md)**: Choosing $\lambda$ and $\alpha$ is a hyperparameter search problem.
- **[Probabilistic Foundations](probabilistic-foundations.md)**: Regularization corresponds to MAP estimation with specific priors (Gaussian for L2, Laplace for L1).
- **[Multivariable Calculus](../math-foundations/calculus/multivariable-calculus.md)**: Lagrange multipliers and constrained optimization — regularization is equivalent to constrained optimization with a norm ball.
- **[Estimation Theory](../math-foundations/probability-statistics/estimation-theory.md)**: Formal proof that MLE + L2 = MAP with Gaussian prior.
