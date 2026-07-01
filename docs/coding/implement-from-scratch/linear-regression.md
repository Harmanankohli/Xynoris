# Implement Linear Regression from Scratch

Linear regression predicts a continuous output by learning a linear relationship between input features and a target variable. It is the "hello world" of ML implementations and the foundation for understanding gradient-based optimization.

## The Math

Given inputs **X** (m samples, n features) and targets **y**, we learn weights **w** and bias **b** to minimize mean squared error:

```
ŷ = X·w + b
Loss = (1/2m) Σ(ŷ - y)²
```

Gradients:
```
∂Loss/∂w = (1/m) Xᵀ(ŷ - y)
∂Loss/∂b = (1/m) Σ(ŷ - y)
```

## Implementation

```python
import numpy as np

class LinearRegression:
    """Linear regression trained with batch gradient descent."""

    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []  # track loss at each step for debugging

    def fit(self, X, y):
        """
        Train the model.

        X: numpy array of shape (m, n) -- m samples, n features
        y: numpy array of shape (m,) -- target values
        """
        m, n = X.shape

        # Initialize weights to zeros (small random also works,
        # but zero-init is fine for a convex problem like this)
        self.weights = np.zeros(n)
        self.bias = 0.0

        for _ in range(self.n_iterations):
            # --- Forward pass ---
            y_pred = X.dot(self.weights) + self.bias  # shape (m,)

            # --- Compute loss (MSE with 1/2 for clean gradient) ---
            error = y_pred - y
            loss = np.mean(error ** 2) / 2
            self.loss_history.append(loss)

            # --- Compute gradients ---
            dw = X.T.dot(error) / m   # shape (n,)
            db = np.sum(error) / m     # scalar

            # --- Update parameters ---
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        """Return predictions for X."""
        return X.dot(self.weights) + self.bias
```

## Step-by-Step Walkthrough

### 1. Parameter Initialization
We set `weights` to a zero vector of length n and `bias` to 0. Linear regression has a convex loss surface, so initialization doesn't affect the final solution (only convergence speed). For non-convex problems (neural nets), initialization matters much more.

### 2. Forward Pass
`y_pred = X.dot(self.weights) + self.bias` computes the predicted output for every training sample in one matrix operation. `X.dot(self.weights)` is shape `(m, n) @ (n,) = (m,)`, and adding the bias broadcasts across all samples.

### 3. Error and Loss
`error = y_pred - y` gives the residual for each sample. The loss `np.mean(error**2) / 2` is the mean squared error with a 1/2 factor. This factor cancels when we differentiate, giving a cleaner gradient. We store the loss to verify convergence.

### 4. Gradient Computation
`dw = X.T.dot(error) / m` is the key line. `X.T` is shape `(n, m)`, `error` is shape `(m,)`, so the result is shape `(n,)` -- one gradient per weight. This is the vectorized form of `Σ xᵢ(y̅ᵢ - yᵢ)`. `db = np.sum(error) / m` is the average residual.

### 5. Parameter Update
Subtract `lr * gradient` from each parameter. This is vanilla gradient descent. The learning rate controls step size: too large and you overshoot; too small and convergence is slow.

## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Forward pass | O(m·n) | O(m) for predictions |
| Gradient computation | O(m·n) | O(n) for dw |
| Total per iteration | O(m·n) | O(m + n) |
| Full training (k iterations) | O(k·m·n) | O(m + n) |

For large datasets, consider stochastic gradient descent (SGD) which computes gradients on mini-batches, reducing per-iteration cost to O(batch_size · n).

## What the Interviewer Is Testing

1. **Can you translate math into code?** The gradient formulas are standard -- can you vectorize them correctly?
2. **Do you understand broadcasting?** Adding a scalar bias to a vector of predictions.
3. **Do you know why the 1/2 factor exists?** It simplifies the gradient. Candidates who include it without explanation miss a chance to show understanding.
4. **Can you verify correctness?** A good candidate checks: does loss decrease every iteration? Do predictions match a known library?
5. **Do you understand the training/predict split?** `fit()` learns parameters; `predict()` only does forward pass.

## Common Bugs Candidates Introduce

- **Forgetting to divide by m**: The gradient must be averaged over all samples. Without `/ m`, the effective learning rate scales with dataset size.
- **Transposing wrong in gradient**: `X.T.dot(error)` is correct. `X.dot(error)` has wrong shape -- this is the #1 shape mismatch bug.
- **Using the loss gradient sign wrong**: Updating with `weights += lr * dw` instead of `-=` moves *away* from the minimum.
- **Not vectorizing**: Implementing the inner loop over samples in Python is 100x slower and signals unfamiliarity with NumPy.
- **Ignoring feature scaling**: With features on very different scales, gradient descent converges slowly. A good candidate mentions standardization even if they don't implement it.
- **Predicting before fitting**: `predict()` called before `fit()` returns `None`-dot-product. Should either raise an error or document the precondition.
