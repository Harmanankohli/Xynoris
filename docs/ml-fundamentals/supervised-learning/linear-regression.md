# Linear Regression

## TL;DR

Linear Regression models the relationship between a continuous target variable and one or more features by fitting a straight line (or hyperplane) that minimizes the sum of squared prediction errors. It is the simplest parametric regression model and the starting point for understanding more complex algorithms. Despite its simplicity, it remains widely used due to interpretability, speed, and strong theoretical foundations.

## Intuition

Imagine you're trying to predict house prices based on square footage. You plot price vs. size on a scatter chart and draw the "line of best fit" through the data points. That line is what linear regression finds — the straight line that gets closest to all the points simultaneously.

Think of it like placing a ruler on a table scattered with dots and rotating/shifting it until the total distance from the ruler to every dot (squared, so positive and negative errors don't cancel) is minimized.

## How It Works

### The Model

Linear Regression assumes the target $y$ is a linear combination of the input features $\mathbf{x}$:

$$\hat{y} = \mathbf{w}^T \mathbf{x} + b = w_1 x_1 + w_2 x_2 + \cdots + w_n x_n + b$$

where $\mathbf{w}$ is the weight vector and $b$ is the bias (intercept).

### Training: Ordinary Least Squares (OLS)

The goal is to find $\mathbf{w}$ and $b$ that minimize the Mean Squared Error (MSE):

$$J(\mathbf{w}, b) = \frac{1}{m} \sum_{i=1}^{m} \left( y^{(i)} - \hat{y}^{(i)} \right)^2$$

**Closed-form solution (Normal Equation):**

By appending a column of 1s to $\mathbf{X}$ (absorbing $b$ into $\mathbf{w}$), we get:

$$\mathbf{w}^* = \left( \mathbf{X}^T \mathbf{X} \right)^{-1} \mathbf{X}^T \mathbf{y}$$

This gives the exact optimal weights in one computation — no iteration needed.

**Gradient Descent (iterative alternative):**

When the feature matrix is too large for matrix inversion ($O(n^3)$ complexity), gradient descent updates weights iteratively:

$$w_j := w_j - \alpha \frac{\partial J}{\partial w_j} = w_j - \alpha \frac{2}{m} \sum_{i=1}^{m} \left( \hat{y}^{(i)} - y^{(i)} \right) x_j^{(i)}$$

### Assumptions

1. **Linearity** — the relationship between features and target is linear.
2. **Independence** — observations are independent of each other.
3. **Homoscedasticity** — constant variance of residuals.
4. **Normality of residuals** — errors are normally distributed (needed for inference, not prediction).
5. **No multicollinearity** — features are not highly correlated with each other.

### Regularization Variants

When features are numerous or correlated, plain OLS overfits. Regularization adds a penalty:

- **Ridge (L2):** $\min \| \mathbf{y} - \mathbf{Xw} \|^2 + \lambda \| \mathbf{w} \|^2$ — shrinks weights toward zero, handles multicollinearity.
- **Lasso (L1):** $\min \| \mathbf{y} - \mathbf{Xw} \|^2 + \lambda \| \mathbf{w} \|_1$ — drives some weights exactly to zero (feature selection).
- **Elastic Net:** Combines L1 + L2, balancing sparsity and grouped feature retention.

## Key Equations

| Equation | Name | Variables |
|----------|------|-----------|
| $\hat{y} = \mathbf{w}^T\mathbf{x} + b$ | Prediction | $\mathbf{w}$: weights, $\mathbf{x}$: features, $b$: bias |
| $J = \frac{1}{m}\sum_{i=1}^m (y^{(i)} - \hat{y}^{(i)})^2$ | MSE Loss | $m$: number of samples |
| $\mathbf{w}^* = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ | Normal Equation | $\mathbf{X}$: design matrix ($m \times n$) |
| $w_j := w_j - \alpha \frac{\partial J}{\partial w_j}$ | Gradient Descent Update | $\alpha$: learning rate |
| $R^2 = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$ | Coefficient of Determination | $\bar{y}$: mean of $y$ |

## Code Implementation

### Scikit-Learn

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Generate sample data
np.random.seed(42)
X = 2 * np.random.rand(100, 3)
y = 4 + 3 * X[:, 0] + 1.5 * X[:, 1] - 2 * X[:, 2] + np.random.randn(100) * 0.5

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# OLS Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)
print(f"Weights: {model.coef_}, Bias: {model.intercept_:.3f}")
print(f"R² Score: {model.score(X_test, y_test):.4f}")

# Ridge Regression (L2)
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
print(f"Ridge R²: {ridge.score(X_test, y_test):.4f}")

# Lasso Regression (L1)
lasso = Lasso(alpha=0.1)
lasso.fit(X_train, y_train)
print(f"Lasso R²: {lasso.score(X_test, y_test):.4f}")
```

### From Scratch

```python
import numpy as np

class LinearRegressionScratch:
    def __init__(self, lr=0.01, n_iters=1000, reg=None, alpha=0.01):
        self.lr = lr
        self.n_iters = n_iters
        self.reg = reg        # None, 'ridge', or 'lasso'
        self.alpha = alpha    # regularization strength

    def fit(self, X, y):
        m, n = X.shape
        self.w = np.zeros(n)
        self.b = 0

        for _ in range(self.n_iters):
            y_pred = X @ self.w + self.b
            error = y_pred - y

            # Gradients
            dw = (2 / m) * (X.T @ error)
            db = (2 / m) * np.sum(error)

            # Regularization gradients
            if self.reg == 'ridge':
                dw += 2 * self.alpha * self.w
            elif self.reg == 'lasso':
                dw += self.alpha * np.sign(self.w)

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        return X @ self.w + self.b

    def score(self, X, y):
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot

# Usage
model = LinearRegressionScratch(lr=0.01, n_iters=1000, reg='ridge', alpha=0.1)
model.fit(X_train, y_train)
print(f"R² Score: {model.score(X_test, y_test):.4f}")
```

### Closed-Form (Normal Equation)

```python
def normal_equation(X, y):
    X_b = np.c_[np.ones((X.shape[0], 1)), X]  # add bias column
    w = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
    return w[0], w[1:]  # bias, weights

bias, weights = normal_equation(X_train, y_train)
print(f"Bias: {bias:.3f}, Weights: {weights}")
```

## Interview Angle

**What interviewers ask:**
1. "What are the assumptions of linear regression, and what happens when they're violated?"
2. "When would you use Ridge vs. Lasso vs. Elastic Net?"
3. "What's the difference between the normal equation and gradient descent? When would you prefer one over the other?"
4. "How do you interpret the coefficients?"

**What they look for:**
- Understanding that OLS is unbiased only under the Gauss-Markov assumptions.
- Knowledge of bias-variance tradeoff in regularization.
- Awareness that multicollinearity inflates coefficient variance (use VIF to detect).
- Ability to explain $R^2$ vs. adjusted $R^2$.

## Common Follow-Up Questions

1. **"What if the relationship isn't linear?"**
   Use polynomial features (polynomial regression), or switch to a non-linear model. Check residual plots for non-linearity.

2. **"How does Ridge regression prevent overfitting?"**
   The L2 penalty constrains the weight magnitudes, reducing model complexity. As $\lambda \to \infty$, all weights shrink toward zero. This trades a small increase in bias for a large reduction in variance.

3. **"Why is Lasso used for feature selection?"**
   The L1 penalty creates a diamond-shaped constraint region with corners on the axes, so the optimal solution often lands exactly on an axis — setting some weights to precisely zero.

4. **"What's the effect of outliers?"**
   OLS minimizes squared errors, so outliers with large residuals contribute disproportionately. Consider Huber loss, RANSAC, or removing outliers.

## Common Mistakes & Misconceptions

- **"Linear regression can only model linear relationships."** — False. With polynomial or interaction features, it can model non-linear patterns. The linearity is in the parameters, not the features.
- **"Higher $R^2$ always means a better model."** — Not necessarily. $R^2$ always increases with more features. Use adjusted $R^2$ or cross-validated metrics.
- **"Regularization is always better."** — Not when you have few features relative to samples and no multicollinearity. Regularization introduces bias.
- **"Normal equation always works."** — Fails when $\mathbf{X}^T\mathbf{X}$ is singular (multicollinearity or $n > m$). Use pseudoinverse or regularization.

## Connections

- **[Logistic Regression](./logistic-regression.md)** — Extends linear regression to classification via the sigmoid function.
- **[Gradient Boosting](./gradient-boosting.md)** — Decision trees can capture non-linearities that linear regression misses.
- **[Support Vector Machines](./svms.md)** — SVR uses a similar linear model for regression with a different loss function (epsilon-insensitive).
