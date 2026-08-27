---
title: Linear Regression
tags:
  - ml-fundamentals
  - supervised-learning
  - linear-regression
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Linear Regression

## Model Types

```mermaid
flowchart LR
    OLS["Ordinary Least Squares<br/>Closed Form"] --> Simple["Small n, p"]
    OLS --> Exact["Exact solution"]
    GD["Gradient Descent<br/>Iterative"] --> Large["Large n or p"]
    GD --> Online["Online/streaming"]
    GD --> NonLin["Non-linear extensions"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Linear Regression is the simplest prediction algorithm: draw the best straight line through your data, then use that line to predict new values. For example, given a house's size, the line predicts its price. "Best" means the line that makes the smallest total squared error across all training examples. Despite its simplicity, it is widely used in production because the predictions are easy to explain ("every extra square foot adds $200 to the price"), and the same math appears inside neural networks at the final prediction step.

## Intuition

Imagine you're trying to predict house prices based on square footage. You plot price vs. size on a scatter chart and draw the "line of best fit" through the data points. That line is what linear regression finds — the straight line that gets closest to all the points simultaneously.

Think of it like placing a ruler on a table scattered with dots and rotating/shifting it until the total distance from the ruler to every dot (squared, so positive and negative errors don't cancel) is minimized.

## How It Works

### The Model

Linear Regression assumes the target $y$ is a linear combination of the input features $\mathbf{x}$:

$$\hat{y} = \mathbf{w}^T \mathbf{x} + b = w_1 x_1 + w_2 x_2 + \cdots + w_n x_n + b$$


???+ eli5 "🧸 Explain Like I'm 5"
    The prediction **ŷ** is a weighted vote across all inputs. Each feature **xⱼ** gets a weight **wⱼ** that says how much it pulls the prediction up or down — a large positive **wⱼ** amplifies that feature's effect, a negative one reverses it. The bias **b** is the baseline before any feature is considered. Sum them all up and **ŷ = w^T x + b** is your best guess for the target.

where $\mathbf{w}$ is the weight vector and $b$ is the bias (intercept). The weights define how each input feature contributes to the prediction.

### Training: Ordinary Least Squares (OLS)

The goal is to find $\mathbf{w}$ and $b$ that minimize the Mean Squared Error (MSE):

$$J(\mathbf{w}, b) = \frac{1}{m} \sum_{i=1}^{m} \left( y^{(i)} - \hat{y}^{(i)} \right)^2$$


???+ eli5 "🧸 Explain Like I'm 5"
    **J(w, b)** adds up the squared gap between every prediction **ŷ^(i)** and the true answer **y^(i)**, then averages over all **m** examples. Squaring does two things: negatives can't cancel positives, and big misses hurt far more than small ones. Training minimizes **J** by sliding **w** and **b** until the line sits as close as possible to all training points.

**Closed-form solution (Normal Equation):**

By appending a column of 1s to $\mathbf{X}$ (absorbing $b$ into $\mathbf{w}$), we get:

$$\mathbf{w}^* = \left( \mathbf{X}^T \mathbf{X} \right)^{-1} \mathbf{X}^T \mathbf{y}$$


???+ eli5 "🧸 Explain Like I'm 5"
    **w* = (X^T X)^{-1} X^T y** is the one-shot formula for the best weights. **X^T X** encodes how the features co-vary with each other; **X^T y** encodes how each feature co-varies with the target. Inverting and multiplying gives the exact **w*** that minimizes the loss — no iteration, no learning rate to tune, just matrix algebra. It works as long as **X^T X** is invertible (fails under multicollinearity or when features outnumber samples).

This gives the exact optimal weights in one computation — no iteration needed.

**Gradient Descent (iterative alternative):**

When the feature matrix is too large for matrix inversion ($O(n^3)$ complexity), gradient descent updates weights iteratively:

$$w_j := w_j - \alpha \frac{\partial J}{\partial w_j} = w_j - \alpha \frac{2}{m} \sum_{i=1}^{m} \left( \hat{y}^{(i)} - y^{(i)} \right) x_j^{(i)}$$


???+ eli5 "🧸 Explain Like I'm 5"
    Each step nudges **wⱼ** in the direction that shrinks the loss. The gradient **∂J/∂wⱼ** is the average error **(ŷ^(i) − y^(i))** weighted by the feature value **xⱼ^(i)** across all **m** examples — it tells you which way is 'uphill.' Subtracting **α** times that gradient steps downhill. The learning rate **α** controls the step size: too large and you overshoot the minimum; too small and training crawls.

The learning rate $\alpha$ controls step size — too large and you overshoot, too small and training crawls.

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

## Math & Code

=== "Math"

    | Equation | Name | Variables |
    |----------|------|-----------|
    | $\hat{y} = \mathbf{w}^T\mathbf{x} + b$ | Prediction | $\mathbf{w}$: weights, $\mathbf{x}$: features, $b$: bias |
    | $J = \frac{1}{m}\sum_{i=1}^m (y^{(i)} - \hat{y}^{(i)})^2$ | MSE Loss | $m$: number of samples |
    | $\mathbf{w}^* = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ | Normal Equation | $\mathbf{X}$: design matrix ($m \times n$) |
    | $w_j := w_j - \alpha \frac{\partial J}{\partial w_j}$ | Gradient Descent Update | $\alpha$: learning rate |
    | $R^2 = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$ | Coefficient of Determination | $\bar{y}$: mean of $y$ |

=== "Code"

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

<div class="topic-nav" data-graph='{"current":{"id":"linear-regression","label":"Linear Regression","url":"./"},"next":[{"id":"logistic-regression","label":"Logistic Regression","url":"./logistic-regression.md","desc":"Extends to classification via sigmoid"}],"related":[{"id":"gradient-boosting","label":"Gradient Boosting","url":"./gradient-boosting.md","desc":"Non-linearities trees capture"},{"id":"svm","label":"Support Vector Machines","url":"./svms.md","desc":"SVR with epsilon-insensitive loss"},{"id":"regularization","label":"Regularization","url":"../regularization.md","desc":"Regularization Techniques"}]}'></div>

## Walkthrough

???+ example "Step 1: Set up a concrete dataset"
    
    We use the California housing dataset: **m = 1,000** samples, **n = 3** features (median income, house age, rooms per household).
    
    $$X \in \mathbb{R}^{1000 \times 3}, \quad y \in \mathbb{R}^{1000}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Initialize weights $\mathbf{w} = [0, 0, 0]^T$, bias $b = 0$, learning rate $\alpha = 0.01$.

??? example "Step 2: Forward pass — compute predictions"
    
    For each sample $i$, compute $\hat{y}^{(i)} = \mathbf{w}^T \mathbf{x}^{(i)} + b$.
    
    First 5 predictions (all zeros initially): $\hat{y} = [0, 0, 0, 0, 0]$
    True values: $y = [2.54, 3.12, 1.87, 2.95, 3.45]$
    
    MSE loss: $J = \frac{1}{1000} \sum_{i=1}^{1000} (y^{(i)} - \hat{y}^{(i)})^2 = 7.82$

??? example "Step 3: Compute gradients"
    
    Gradient for each weight $w_j$: $\frac{\partial J}{\partial w_j} = \frac{2}{1000} \sum_{i=1}^{1000} (\hat{y}^{(i)} - y^{(i)}) \cdot x_j^{(i)}$
    
    Computed gradients after first pass:
    - $\frac{\partial J}{\partial w_1} = -1.43$  (income feature)
    - $\frac{\partial J}{\partial w_2} = -0.67$  (age feature)
    - $\frac{\partial J}{\partial w_3} = -0.31$  (rooms feature)
    - $\frac{\partial J}{\partial b} = -2.79$

??? example "Step 4: Update weights"
    
    Gradient descent update: $w_j := w_j - \alpha \cdot \frac{\partial J}{\partial w_j}$
    
    After first update ($\alpha = 0.01$):
    ```text
    w1:  0.0000 → 0.0143
    w2:  0.0000 → 0.0067
    w3:  0.0000 → 0.0031
    b:   0.0000 → 0.0279
    Loss: 7.82 → 7.15
    ```

??? example "Step 5: Iterate until convergence"
    
    Repeat steps 2–4 for **100 epochs**:
    
    | Epoch | Loss | $w_1$ | $w_2$ | $w_3$ | $b$ |
    |-------|------|-------|-------|-------|-----|
    | 0     | 7.82 | 0.000 | 0.000 | 0.000 | 0.000 |
    | 10    | 2.41 | 0.089 | 0.041 | 0.019 | 0.172 |
    | 50    | 0.73 | 0.152 | 0.070 | 0.033 | 0.296 |
    | 100   | 0.42 | 0.176 | 0.082 | 0.038 | 0.343 |
    
    Loss decreased by **94.6%** from 7.82 to 0.42.

??? example "Step 6: Evaluate on test set"
    
    Hold-out test set (200 samples):
    - Test MSE: **0.44**
    - $R^2$ score: **0.87** (87% of variance explained by the 3 features)
    - 95% of residuals fall within $\pm 2 \times \text{RMSE} = \pm 1.33$


## Walkthrough

???+ example "Step 1: Set up a concrete dataset"
    
    We use the California housing dataset: **m = 1,000** samples, **n = 3** features (median income, house age, rooms per household).
    
    $$X \in \mathbb{R}^{1000 \times 3}, \quad y \in \mathbb{R}^{1000}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Initialize weights $\mathbf{w} = [0, 0, 0]^T$, bias $b = 0$, learning rate $\alpha = 0.01$.

??? example "Step 2: Forward pass — compute predictions"
    
    For each sample $i$, compute $\hat{y}^{(i)} = \mathbf{w}^T \mathbf{x}^{(i)} + b$.
    
    First 5 predictions (all zeros initially): $\hat{y} = [0, 0, 0, 0, 0]$
    True values: $y = [2.54, 3.12, 1.87, 2.95, 3.45]$
    
    MSE loss: $J = \frac{1}{1000} \sum_{i=1}^{1000} (y^{(i)} - \hat{y}^{(i)})^2 = 7.82$

??? example "Step 3: Compute gradients"
    
    Gradient for each weight $w_j$: $\frac{\partial J}{\partial w_j} = \frac{2}{1000} \sum_{i=1}^{1000} (\hat{y}^{(i)} - y^{(i)}) \cdot x_j^{(i)}$
    
    Computed gradients after first pass:
    - $\frac{\partial J}{\partial w_1} = -1.43$  (income feature)
    - $\frac{\partial J}{\partial w_2} = -0.67$  (age feature)
    - $\frac{\partial J}{\partial w_3} = -0.31$  (rooms feature)
    - $\frac{\partial J}{\partial b} = -2.79$

??? example "Step 4: Update weights"
    
    Gradient descent update: $w_j := w_j - \alpha \cdot \frac{\partial J}{\partial w_j}$
    
    After first update ($\alpha = 0.01$):
    ```text
    w1:  0.0000 → 0.0143
    w2:  0.0000 → 0.0067
    w3:  0.0000 → 0.0031
    b:   0.0000 → 0.0279
    Loss: 7.82 → 7.15
    ```

??? example "Step 5: Iterate until convergence"
    
    Repeat steps 2–4 for **100 epochs**:
    
    | Epoch | Loss | $w_1$ | $w_2$ | $w_3$ | $b$ |
    |-------|------|-------|-------|-------|-----|
    | 0     | 7.82 | 0.000 | 0.000 | 0.000 | 0.000 |
    | 10    | 2.41 | 0.089 | 0.041 | 0.019 | 0.172 |
    | 50    | 0.73 | 0.152 | 0.070 | 0.033 | 0.296 |
    | 100   | 0.42 | 0.176 | 0.082 | 0.038 | 0.343 |
    
    Loss decreased by **94.6%** from 7.82 to 0.42.

??? example "Step 6: Evaluate on test set"
    
    Hold-out test set (200 samples):
    - Test MSE: **0.44**
    - $R^2$ score: **0.87** (87% of variance explained by the 3 features)
    - 95% of residuals fall within $\pm 2 \times \text{RMSE} = \pm 1.33$


## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the five key assumptions of Ordinary Least Squares (OLS) linear regression?", "options": ["Linearity, independence, homoscedasticity, normality of residuals, no multicollinearity", "Linearity, stationarity, normality of features, equal class sizes, no outliers", "Independence, feature scaling, zero mean, unit variance, no missing values", "Linearity, monotonicity, homoscedasticity, feature orthogonality, Gaussian features"], "correct": 0, "explanation": "The five OLS assumptions are: (1) linear relationship between features and target, (2) independent observations, (3) constant variance of residuals (homoscedasticity), (4) normally distributed errors (for inference), and (5) no multicollinearity among features."}, {"question": "When would you prefer the normal equation over gradient descent for solving linear regression?", "options": ["When the number of features is very large (millions)", "When the feature matrix X^TX is singular", "When the dataset is small enough that matrix inversion is computationally feasible", "When you need L1 regularization"], "correct": 2, "explanation": "The normal equation computes w* = (X^TX)^{-1}X^Ty in one step with O(n^3) complexity for matrix inversion. It works well when n (features) is small to moderate. For very large feature sets, gradient descent is preferred since it scales better."}, {"question": "Why does Lasso regression perform feature selection while Ridge does not?", "options": ["Lasso uses a larger regularization parameter by default", "The L1 penalty&#39;s diamond-shaped constraint region has corners on the axes, so the optimal solution often lands exactly on an axis, setting some weights to zero", "Ridge has a mathematical guarantee of producing non-zero weights", "Lasso applies regularization to features individually while Ridge applies it globally"], "correct": 1, "explanation": "The L1 constraint region is a diamond (cross-polytope) with corners on the coordinate axes. The optimization objective&#39;s contours are most likely to intersect the constraint region at a corner, where one or more weights are exactly zero. Ridge&#39;s smooth spherical constraint has no corners."}, {"question": "What does an R-squared value of 0.85 mean?", "options": ["The model is 85% accurate in its predictions", "85% of the predictions are within one standard deviation of the true values", "85% of the variance in the target variable is explained by the model", "The model has a correlation of 0.85 with the true values"], "correct": 2, "explanation": "R² = 1 - (SS_res / SS_tot) represents the proportion of variance in the target that is explained by the model. An R² of 0.85 means the model accounts for 85% of the variability in y. Note: R² always increases with more features, so use adjusted R² for fair comparison."}, {"question": "What happens to the coefficient estimates when multicollinearity is present among features in OLS regression?", "options": ["The coefficients become biased but have lower variance", "The coefficients remain unbiased but have inflated variance, making them unstable", "The model automatically regularizes to handle the correlation", "The coefficient of determination (R²) decreases significantly"], "correct": 1, "explanation": "Under multicollinearity, OLS estimates remain unbiased (the Gauss-Markov theorem still holds) but their variance becomes very large. This makes coefficient estimates unstable — small changes in data cause large swings in the weights. Ridge regression addresses this by adding λI to X^TX, making it invertible."}]'></div>

<div class="flashcard-deck" data-deck-id="linear-regression" data-cards='[
  {"front": "What does linear regression assume about the relationship between features and target?", "back": "It assumes a linear relationship where the target y is a linear combination of input features plus a bias term, written as y-hat = w^T x + b."},
  {"front": "What is the closed-form solution for ordinary least squares linear regression?", "back": "The normal equation: w* = (X^T X)^{-1} X^T y. It computes the optimal weights in one step but requires inverting a matrix of size O(n^3)."},
  {"front": "When would you choose gradient descent over the normal equation?", "back": "When the number of features is very large (matrix inversion scales poorly) or when the data is too large to fit in memory for a single matrix computation."},
  {"front": "Why does Lasso regression produce sparse solutions while Ridge does not?", "back": "The L1 constraint region is a diamond with corners on the axes, so the optimal solution often lands on an axis setting weights to zero. The L2 spherical constraint has no corners."},
  {"front": "What are the five key assumptions of Ordinary Least Squares regression?", "back": "Linearity of the relationship, independence of observations, homoscedasticity (constant variance of residuals), normality of residuals (needed for inference), and no multicollinearity."},
  {"front": "How do you interpret the coefficient w_j in a linear regression model?", "back": "A one-unit increase in feature x_j changes the predicted target by w_j units, holding all other features constant. The sign indicates the direction of the effect."},
  {"front": "What does R-squared measure and what is its main limitation?", "back": "R-squared measures the proportion of variance in the target explained by the model. Its limitation is that it always increases with more features, so adjusted R-squared or cross-validation should be used instead."}
]'></div>

