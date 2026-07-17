---
title: Implement Linear Regression from Scratch
tags:
  - coding
  - implement-from-scratch
  - linear-regression
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Implement Linear Regression from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Perceptrons & MLPs](../../deep-learning/neural-network-basics/perceptrons-mlps.md)

Linear regression predicts a continuous output by learning a linear relationship between input features and a target variable. It is the "hello world" of ML implementations and the foundation for understanding gradient-based optimization.

???+ eli5 "🧸 Explain Like I'm 5"
    Linear regression is like finding the best-fit ruler across a scatter of dots. You lay a straight line through the cloud of points so that it misses as few dots by as little as possible. Once you have that line, you can predict — "if someone is 170cm tall, the line says they weigh about 68kg." Training means nudging the line's angle and position until the total miss distance is as small as possible.

## The Math

Given inputs **X** (m samples, n features) and targets **y**, we learn weights **w** and bias **b** to minimize mean squared error:

```text
ŷ = X·w + b
Loss = (1/2m) Σ(ŷ - y)²
```

Gradients:
```text
∂Loss/∂w = (1/m) Xᵀ(ŷ - y)
∂Loss/∂b = (1/m) Σ(ŷ - y)
```

=== "Full Implementation"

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

=== "Step-by-Step"

    ### 1. Parameter Initialization

    We set `weights` to a zero vector of length n and `bias` to 0. Linear regression has a convex loss surface, so initialization doesn't affect the final solution (only convergence speed). For non-convex problems (neural nets), initialization matters much more.

    ```python
        def __init__(self, learning_rate=0.01, n_iterations=1000):
            self.lr = learning_rate
            self.n_iterations = n_iterations
            self.weights = None
            self.bias = None
            self.loss_history = []  # track loss at each step for debugging
    ```

    ### 2. Forward Pass

    `y_pred = X.dot(self.weights) + self.bias` computes the predicted output for every training sample in one matrix operation. `X.dot(self.weights)` is shape `(m, n) @ (n,) = (m,)`, and adding the bias broadcasts across all samples.

    ```python
                # --- Forward pass ---
                y_pred = X.dot(self.weights) + self.bias  # shape (m,)
    ```

    ### 3. Error and Loss

    `error = y_pred - y` gives the residual for each sample. The loss `np.mean(error**2) / 2` is the mean squared error with a 1/2 factor. This factor cancels when we differentiate, giving a cleaner gradient. We store the loss to verify convergence.

    ```python
                # --- Compute loss (MSE with 1/2 for clean gradient) ---
                error = y_pred - y
                loss = np.mean(error ** 2) / 2
                self.loss_history.append(loss)
    ```

    ### 4. Gradient Computation

    `dw = X.T.dot(error) / m` is the key line. `X.T` is shape `(n, m)`, `error` is shape `(m,)`, so the result is shape `(n,)` -- one gradient per weight. This is the vectorized form of `Σ xᵢ(y̅ᵢ - yᵢ)`. `db = np.sum(error) / m` is the average residual.

    ```python
                # --- Compute gradients ---
                dw = X.T.dot(error) / m   # shape (n,)
                db = np.sum(error) / m     # scalar
    ```

    ### 5. Parameter Update

    Subtract `lr * gradient` from each parameter. This is vanilla gradient descent. The learning rate controls step size: too large and you overshoot; too small and convergence is slow.

    ```python
                # --- Update parameters ---
                self.weights -= self.lr * dw
                self.bias -= self.lr * db
    ```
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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is the loss function multiplied by 1/2 in linear regression?", "options": ["To normalize the loss to [0,1]", "To simplify the gradient by canceling the 2 from the derivative of the squared term", "To make the loss convex", "To prevent numerical overflow"], "correct": 1, "explanation": "The derivative of (1/2)(ŷ - y)² with respect to ŷ is (ŷ - y). Without the 1/2 factor, the gradient would have a coefficient of 2. The 1/2 cancels this, giving a cleaner gradient formula. It does not change the optimal solution."}, {"question": "What is the shape of the gradient dw = X.T.dot(error) / m when X is (m, n) and error is (m,)?", "options": ["(m, n)", "(n, m)", "(n,)", "(m,)"], "correct": 2, "explanation": "X.T has shape (n, m) and error has shape (m,). The dot product (n, m) @ (m,) yields shape (n,), which is one gradient value per weight. This is the vectorized form of the gradient across all samples."}, {"question": "What is the most common shape mismatch bug in linear regression gradient computation?", "options": ["Using X.dot(error) instead of X.T.dot(error)", "Forgetting to divide by m", "Using y_pred instead of error", "Adding bias to the gradient"], "correct": 0, "explanation": "X.dot(error) attempts (m, n) @ (m,) which has incompatible inner dimensions. The correct form X.T.dot(error) is (n, m) @ (m,). This is the number one shape mismatch bug candidates introduce."}, {"question": "Why is zero initialization acceptable for linear regression but not for neural networks?", "options": ["Linear regression uses a smaller learning rate", "Linear regression has a convex loss surface, so initialization does not affect the final solution", "Neural networks require He initialization by definition", "Zero initialization makes linear regression converge faster"], "correct": 1, "explanation": "Linear regression has a convex loss surface with a single global minimum, so any initialization converges to the same solution. Neural networks have non-convex loss surfaces where zero initialization causes symmetry — all neurons learn identical features."}, {"question": "What is the consequence of forgetting to divide the gradient by m (number of samples)?", "options": ["The model will not converge", "The effective learning rate scales with dataset size, causing instability on larger datasets", "The loss becomes negative", "The weights are updated in the wrong direction"], "correct": 1, "explanation": "Without dividing by m, the gradient is a sum rather than an average. This means larger datasets produce larger gradients, making the effective learning rate proportional to dataset size. Training becomes unstable as the dataset grows."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

# Generate synthetic data
np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)

# Add bias column
X_b = np.c_[np.ones((100, 1)), X]

# Normal equation (closed-form solution)
theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)
print('Closed-form solution:', theta_best.flatten())

# Gradient descent
learning_rate = 0.1
n_iterations = 1000
m = len(X_b)

theta = np.random.randn(2, 1)  # random initialization

for iteration in range(n_iterations):
    gradients = 2/m * X_b.T.dot(X_b.dot(theta) - y)
    theta = theta - learning_rate * gradients

print('Gradient descent solution:', theta.flatten())
print('Expected: [4, 3]')
"></div>

<div class="flashcard-deck" data-deck-id="linear-regression" data-cards='[{"front": "Why is the loss function multiplied by 1/2 in linear regression?", "back": "To simplify the gradient by canceling the 2 from the derivative of the squared term. It does not change the optimal solution."}, {"front": "What is the shape of dw = X.T.dot(error) / m when X is (m, n)?", "back": "Shape (n,) -- one gradient value per weight. X.T is (n, m), error is (m,), so the result is (n,)."}, {"front": "What is the most common shape mismatch bug in linear regression gradient computation?", "back": "Using X.dot(error) instead of X.T.dot(error). X.dot(error) has incompatible inner dimensions: (m, n) @ (m,) fails."}, {"front": "Why is zero initialization acceptable for linear regression but not neural networks?", "back": "Linear regression has a convex loss surface with a single global minimum. Neural networks are non-convex and zero init causes symmetry."}, {"front": "What happens if you forget to divide the gradient by m (number of samples)?", "back": "The effective learning rate scales with dataset size, causing instability on larger datasets since the gradient is a sum not an average."}, {"front": "What does the 1/2 factor in the loss function actually do?", "back": "It cancels the 2 that appears when differentiating the squared error, giving the clean gradient formula dw = X.T.dot(error) / m."}]'></div>
