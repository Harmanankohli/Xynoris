---
title: Implement Logistic Regression from Scratch
tags:
  - coding
  - implement-from-scratch
  - logistic-regression
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Implement Logistic Regression from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Perceptrons & MLPs](../../deep-learning/neural-network-basics/perceptrons-mlps.md)

Logistic regression is the standard binary classifier. Despite the name, it is a classification algorithm that uses the sigmoid function to map a linear combination of features to a probability. Understanding it deeply is prerequisite to understanding neural networks.

???+ eli5 "🧸 Explain Like I'm 5"
    Logistic regression is like a bouncer with a scoring clipboard. For each person, they add up clues (height, outfit, ID) with different weights, get a score, then squash that score through a function that turns any number into a probability between 0 and 1. Above 0.5, the person gets in. Training teaches the bouncer which clues matter most — by nudging the weights until the "yes/no" predictions match the correct answers.

## The Math

```text
z = X·w + b
ŷ = σ(z) = 1 / (1 + e⁻ᶻ)

Loss = -(1/m) Σ [y·log(ŷ) + (1-y)·log(1-ŷ)]   # binary cross-entropy
```

Gradients (surprisingly clean):
```text
∂Loss/∂w = (1/m) Xᵀ(ŷ - y)
∂Loss/∂b = (1/m) Σ(ŷ - y)
```

The gradient has the same form as linear regression -- this is not a coincidence. It comes from the specific choice of sigmoid + log loss.

=== "Full Implementation"

    ```python
    import numpy as np
    
    class LogisticRegression:
        """Binary classifier trained with gradient descent."""
    
        def __init__(self, learning_rate=0.01, n_iterations=1000):
            self.lr = learning_rate
            self.n_iterations = n_iterations
            self.weights = None
            self.bias = None
            self.loss_history = []
    
        @staticmethod
        def _sigmoid(z):
            """
            Numerically stable sigmoid.
            For large negative z, e^z overflows, so we use two formulas:
              z >= 0: 1 / (1 + e^-z)
              z < 0:  e^z / (1 + e^z)
            """
            result = np.where(
                z >= 0,
                1 / (1 + np.exp(-z)),
                np.exp(z) / (1 + np.exp(z))
            )
            return result
    
        def fit(self, X, y):
            """
            Train the model via gradient descent.
    
            X: shape (m, n)
            y: shape (m,) with values in {0, 1}
            """
            m, n = X.shape
            self.weights = np.zeros(n)
            self.bias = 0.0
    
            for _ in range(self.n_iterations):
                # --- Forward pass ---
                z = X.dot(self.weights) + self.bias  # shape (m,)
                y_pred = self._sigmoid(z)             # shape (m,)
    
                # --- Binary cross-entropy loss ---
                # Clip predictions to avoid log(0)
                eps = 1e-15
                y_pred_safe = np.clip(y_pred, eps, 1 - eps)
                loss = -np.mean(y * np.log(y_pred_safe) +
                               (1 - y) * np.log(1 - y_pred_safe))
                self.loss_history.append(loss)
    
                # --- Gradients ---
                error = y_pred - y  # shape (m,)
                dw = X.T.dot(error) / m  # shape (n,)
                db = np.sum(error) / m   # scalar
    
                # --- Update ---
                self.weights -= self.lr * dw
                self.bias -= self.lr * db
    
        def predict_proba(self, X):
            """Return probability of class 1."""
            z = X.dot(self.weights) + self.bias
            return self._sigmoid(z)
    
        def predict(self, X, threshold=0.5):
            """Return binary predictions."""
            return (self.predict_proba(X) >= threshold).astype(int)
    
    ```

=== "Step-by-Step"

    ### 1. The Sigmoid Function

    `σ(z) = 1/(1+e⁻ᶻ)` squashes any real number to (0, 1), interpretable as probability. The `np.where` version handles numerical stability: when z is very negative, `e⁻ᶻ` overflows, so we use the equivalent form `eᶻ/(1+eᶻ)` for those values. This is a detail interviewers watch for.

    ```python
        def _sigmoid(z):
            """
            Numerically stable sigmoid.
            For large negative z, e^z overflows, so we use two formulas:
              z >= 0: 1 / (1 + e^-z)
              z < 0:  e^z / (1 + e^z)
            """
            result = np.where(
                z >= 0,
                1 / (1 + np.exp(-z)),
                np.exp(z) / (1 + np.exp(z))
            )
            return result
    ```

    ### 2. Forward Pass

    Same as linear regression: compute `z = X·w + b`. Then apply sigmoid to get probabilities. The shape is `(m,)` -- one probability per sample.

    ```python
                # --- Forward pass ---
                z = X.dot(self.weights) + self.bias  # shape (m,)
                y_pred = self._sigmoid(z)             # shape (m,)
    ```

    ### 3. Binary Cross-Entropy Loss

    For a single sample: `-[y·log(ŷ) + (1-y)·log(1-ŷ)]`. When y=1, only the first term survives: `-log(ŷ)`, which penalizes confident wrong predictions heavily. When y=0, only the second term: `-log(1-ŷ)`. We `np.clip` to avoid `log(0) = -inf`.

    ```python
                # --- Binary cross-entropy loss ---
                # Clip predictions to avoid log(0)
                eps = 1e-15
                y_pred_safe = np.clip(y_pred, eps, 1 - eps)
                loss = -np.mean(y * np.log(y_pred_safe) +
                               (1 - y) * np.log(1 - y_pred_safe))
                self.loss_history.append(loss)
    ```

    ### 4. Gradient Computation

    `error = y_pred - y` is the probability residual. The gradient formula `X.T.dot(error)/m` is identical to linear regression's gradient. This elegant result comes from the derivative of the sigmoid canceling with terms from the log loss.

    ```python
                # --- Gradients ---
                error = y_pred - y  # shape (m,)
                dw = X.T.dot(error) / m  # shape (n,)
                db = np.sum(error) / m   # scalar
    ```

    ### 5. Decision Boundary

    `predict()` applies a threshold (default 0.5) to the probability. The decision boundary is the hyperplane where `σ(X·w + b) = 0.5`, which is where `X·w + b = 0`.
## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Sigmoid | O(m) | O(m) |
| Forward pass | O(m·n) | O(m) |
| Gradient | O(m·n) | O(n) |
| Per iteration | O(m·n) | O(m + n) |
| Full training | O(k·m·n) | O(m + n) |

Identical to linear regression -- the sigmoid adds only O(m) per iteration.

## What the Interviewer Is Testing

1. **Numerical stability in sigmoid**: Naive `1/(1+exp(-z))` overflows for large negative z. The `np.where` trick shows production awareness.
2. **Log loss understanding**: Can you derive or explain why cross-entropy is the right loss for classification? (It's the negative log-likelihood of a Bernoulli distribution.)
3. **Clipping log inputs**: `log(0)` is `-inf`. Candidates who forget clipping get NaN losses.
4. **Probability vs. prediction**: The model outputs probabilities; the threshold converts to class labels. Changing the threshold trades precision for recall.
5. **Why gradients match linear regression**: This is a great conceptual question. The sigmoid derivative `σ'(z) = σ(z)(1-σ(z))` combines with the log loss derivative to simplify.

## Common Bugs Candidates Introduce

- **Sigmoid overflow**: Using the naive formula without numerical stability. Test with `z = -1000` to catch this.
- **Not clipping log inputs**: Even with stable sigmoid, probabilities can be exactly 0 or 1 due to floating point. Always clip.
- **Wrong loss formula**: Writing `y*log(1-ŷ) + (1-y)*log(ŷ)` swaps the terms and maximizes loss instead of minimizing it.
- **Multi-class misuse**: Logistic regression as implemented here is strictly binary. For multi-class, you need softmax regression (one-vs-rest or softmax).
- **Threshold confusion**: Some candidates apply sigmoid twice (once in `predict_proba`, again in `predict`), which changes the effective threshold.
- **Forgetting sigmoid entirely**: Implementing linear regression's forward pass without the activation -- the model still "trains" but outputs unbounded values, not probabilities.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the sigmoid implementation use two different formulas for positive and negative z values?", "options": ["To improve computational speed", "To avoid numerical overflow: e^(-z) overflows for large negative z, so the equivalent form e^z/(1+e^z) is used instead", "To increase precision for small values", "To match the mathematical definition exactly"], "correct": 1, "explanation": "When z is very negative, e^(-z) becomes extremely large and overflows. The np.where trick uses 1/(1+e^(-z)) for z >= 0 and e^z/(1+e^z) for z < 0. Both are mathematically equivalent but avoid the overflow case."}, {"question": "Why are the gradient formulas for logistic regression identical to linear regression?", "options": ["They use the same loss function", "The sigmoid derivative σ&#39;(z) = σ(z)(1-σ(z)) combines with the log loss derivative to simplify to the same form", "It is a coincidence", "They share the same activation function"], "correct": 1, "explanation": "The derivative of binary cross-entropy with respect to z yields (ŷ - y), which has the same form as the MSE gradient in linear regression. This elegant simplification comes from the specific pairing of sigmoid activation with log loss."}, {"question": "What is the purpose of clipping predictions before computing the log loss?", "options": ["To speed up computation", "To prevent log(0) which equals negative infinity, causing NaN losses", "To normalize predictions to [0,1]", "To improve model accuracy"], "correct": 1, "explanation": "Even with a numerically stable sigmoid, floating-point arithmetic can produce exactly 0 or 1. Taking log(0) yields -inf, which propagates NaN through the loss. Clipping to [eps, 1-eps] avoids this."}, {"question": "Where is the decision boundary of a logistic regression classifier?", "options": ["Where ŷ = 0", "Where ŷ = 1", "Where σ(X·w + b) = 0.5, which means X·w + b = 0", "Where the loss is minimized"], "correct": 2, "explanation": "The sigmoid outputs 0.5 when its input is 0. The decision boundary is the hyperplane defined by X·w + b = 0. Points on one side are classified as class 0, and on the other side as class 1, assuming the default threshold of 0.5."}, {"question": "What happens if you apply sigmoid twice — once in predict_proba and again in predict?", "options": ["The model becomes more accurate", "The effective threshold changes from 0.5 to σ(0.5) ≈ 0.62, biasing predictions toward class 0", "It causes a runtime error", "Nothing changes because sigmoid is idempotent"], "correct": 1, "explanation": "Applying sigmoid twice maps the threshold through the sigmoid function: σ(0.5) ≈ 0.62. This means predictions must exceed 0.62 probability to be classified as class 1, effectively shifting the decision boundary and biasing toward class 0."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

# Generate synthetic data
np.random.seed(42)
X = np.random.randn(100, 2)
y = (X[:, 0] + X[:, 1] > 0).astype(int)

# Add bias column
X_b = np.c_[np.ones((100, 1)), X]

# Sigmoid function (numerically stable)
def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))

# Gradient descent
learning_rate = 0.1
n_iterations = 1000
m = len(X_b)
theta = np.random.randn(3, 1)

for iteration in range(n_iterations):
    # Forward pass
    z = X_b.dot(theta)
    y_pred = sigmoid(z)
    
    # Compute loss
    epsilon = 1e-15
    loss = -np.mean(y.reshape(-1, 1) * np.log(y_pred + epsilon) + 
                    (1 - y.reshape(-1, 1)) * np.log(1 - y_pred + epsilon))
    
    # Compute gradients
    gradients = (1/m) * X_b.T.dot(y_pred - y.reshape(-1, 1))
    
    # Update parameters
    theta = theta - learning_rate * gradients

# Predictions
y_pred_final = (sigmoid(X_b.dot(theta)) >= 0.5).flatten()
accuracy = np.mean(y_pred_final == y)
print(f'Training accuracy: {accuracy:.2%}')
print(f'Learned weights: {theta.flatten()}')
print(f'True weights should give decision boundary: x1 + x2 = 0')
"></div>

<div class="flashcard-deck" data-deck-id="logistic-regression" data-cards='[{"front": "Why does the sigmoid use two formulas for positive and negative z?", "back": "To avoid numerical overflow: e^(-z) overflows for large negative z, so the equivalent e^z/(1+e^z) is used instead."}, {"front": "Why are the gradient formulas for logistic regression identical to linear regression?", "back": "The sigmoid derivative sigma(z)(1-sigma(z)) combines with the log loss derivative to simplify to the same form (y_pred - y)."}, {"front": "What is the purpose of clipping predictions before computing log loss?", "back": "To prevent log(0) which equals -inf, causing NaN losses. Even stable sigmoid can produce exactly 0 or 1 due to floating point."}, {"front": "Where is the decision boundary of logistic regression?", "back": "Where sigma(X.w + b) = 0.5, which is equivalent to X.w + b = 0. Points on either side are classified differently."}, {"front": "What happens if you apply sigmoid twice in predict and predict_proba?", "back": "The effective threshold changes from 0.5 to sigma(0.5) approx 0.62, biasing predictions toward class 0."}, {"front": "What is the binary cross-entropy loss for a single sample where y=1?", "back": "The loss is -log(y_pred). Only the first term of the cross-entropy formula survives, heavily penalizing confident wrong predictions."}, {"front": "Why use np.clip(predictions, eps, 1-eps) before computing log loss?", "back": "To clamp predictions away from exactly 0 or 1, preventing log(0) errors while maintaining valid probability values."}]'></div>
