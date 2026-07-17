---
title: Implement a Neural Network from Scratch
tags:
  - coding
  - implement-from-scratch
  - neural-network
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Implement a Neural Network from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Perceptrons & MLPs](../../deep-learning/neural-network-basics/perceptrons-mlps.md)

A feedforward neural network with one hidden layer is the minimum viable deep learning model. Implementing it from scratch tests your understanding of forward propagation, backpropagation, and the chain rule -- the core mechanics behind all deep learning.

???+ eli5 "🧸 Explain Like I'm 5"
    A neural network is like a long telephone chain. You whisper a number at one end; each person transforms it and whispers it to the next. At the end, the network says its answer. If the answer is wrong, a "blame game" runs backwards through the chain — each person gets a tiny nudge so they'd whisper slightly differently next time. After thousands of examples, the chain gets good at the right answer.

## The Math

For a network with input layer (n₀), hidden layer (n₁), output layer (n₂):

**Forward pass**:
```text
Z₁ = X·W₁ + b₁       # hidden pre-activation
A₁ = ReLU(Z₁)         # hidden activation
Z₂ = A₁·W₂ + b₂      # output pre-activation
A₂ = softmax(Z₂)      # output probabilities
```

**Loss** (cross-entropy for K classes):
```text
L = -(1/m) Σᵢ Σₖ yᵢₖ log(a₂ᵢₖ)
```

**Backward pass** (chain rule, working backwards):
```text
dZ₂ = A₂ - Y                  # shape (m, K)
dW₂ = A₁ᵀ·dZ₂ / m            # shape (n₁, K)
db₂ = Σ dZ₂ / m               # shape (K,)
dZ₁ = dZ₂·W₂ᵀ ⊙ ReLU'(Z₁)   # shape (m, n₁)
dW₁ = Xᵀ·dZ₁ / m              # shape (n₀, n₁)
db₁ = Σ dZ₁ / m               # shape (n₁,)
```

=== "Full Implementation"

    ```python
    import numpy as np
    
    class NeuralNetwork:
        """
        Feedforward neural network with one hidden layer.
        For multi-class classification (softmax output + cross-entropy loss).
        """
    
        def __init__(self, input_size, hidden_size, output_size,
                     learning_rate=0.01):
            self.lr = learning_rate
    
            # He initialization for ReLU layers
            # Scales weights by sqrt(2/n_in) to keep variance stable
            self.W1 = np.random.randn(input_size, hidden_size) * \
                       np.sqrt(2.0 / input_size)
            self.b1 = np.zeros(hidden_size)
    
            self.W2 = np.random.randn(hidden_size, output_size) * \
                       np.sqrt(2.0 / hidden_size)
            self.b2 = np.zeros(output_size)
    
            # Cache for backward pass
            self._cache = {}
    
        @staticmethod
        def _relu(z):
            """ReLU activation: max(0, z)."""
            return np.maximum(0, z)
    
        @staticmethod
        def _relu_derivative(z):
            """Derivative of ReLU: 1 if z > 0, else 0."""
            return (z > 0).astype(float)
    
        @staticmethod
        def _softmax(z):
            """
            Numerically stable softmax.
            Subtract max for stability (prevents exp overflow).
            """
            shifted = z - np.max(z, axis=1, keepdims=True)
            exp_z = np.exp(shifted)
            return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
        def _one_hot(self, y, n_classes):
            """Convert integer labels to one-hot encoding."""
            m = len(y)
            one_hot = np.zeros((m, n_classes))
            one_hot[np.arange(m), y] = 1
            return one_hot
    
        def forward(self, X):
            """
            Forward pass: compute predictions and cache intermediates.
    
            X: shape (m, n₀)
            Returns: A₂, shape (m, K) -- class probabilities
            """
            # Hidden layer
            Z1 = X.dot(self.W1) + self.b1       # (m, n₁)
            A1 = self._relu(Z1)                 # (m, n₁)
    
            # Output layer
            Z2 = A1.dot(self.W2) + self.b2      # (m, K)
            A2 = self._softmax(Z2)              # (m, K)
    
            # Cache for backprop
            self._cache = {'X': X, 'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2}
            return A2
    
        def backward(self, y):
            """
            Backward pass: compute gradients and update weights.
    
            y: shape (m,) with integer class labels
            """
            m = len(y)
            X = self._cache['X']
            Z1 = self._cache['Z1']
            A1 = self._cache['A1']
            A2 = self._cache['A2']
    
            # One-hot encode labels
            Y = self._one_hot(y, A2.shape[1])    # (m, K)
    
            # Output layer gradients
            dZ2 = A2 - Y                         # (m, K)
            dW2 = A1.T.dot(dZ2) / m             # (n₁, K)
            db2 = np.sum(dZ2, axis=0) / m        # (K,)
    
            # Hidden layer gradients
            dA1 = dZ2.dot(self.W2.T)            # (m, n₁)
            dZ1 = dA1 * self._relu_derivative(Z1)  # (m, n₁)
            dW1 = X.T.dot(dZ1) / m              # (n₀, n₁)
            db1 = np.sum(dZ1, axis=0) / m        # (n₁,)
    
            # Update weights
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1
    
        def compute_loss(self, A2, y):
            """Cross-entropy loss."""
            m = len(y)
            Y = self._one_hot(y, A2.shape[1])
            # Clip to prevent log(0)
            A2_safe = np.clip(A2, 1e-15, 1 - 1e-15)
            loss = -np.sum(Y * np.log(A2_safe)) / m
            return loss
    
        def fit(self, X, y, epochs=100, batch_size=32):
            """
            Train with mini-batch gradient descent.
    
            X: shape (m, n₀)
            y: shape (m,) with integer labels
            """
            m = len(X)
            loss_history = []
    
            for epoch in range(epochs):
                # Shuffle data each epoch
                indices = np.random.permutation(m)
                X_shuffled = X[indices]
                y_shuffled = y[indices]
    
                # Mini-batch training
                for start in range(0, m, batch_size):
                    end = min(start + batch_size, m)
                    X_batch = X_shuffled[start:end]
                    y_batch = y_shuffled[start:end]
    
                    # Forward + backward on batch
                    A2 = self.forward(X_batch)
                    self.backward(y_batch)
    
                # Track loss on full dataset
                A2_full = self.forward(X)
                loss = self.compute_loss(A2_full, y)
                loss_history.append(loss)
    
            return loss_history
    
        def predict(self, X):
            """Return predicted class labels."""
            A2 = self.forward(X)
            return np.argmax(A2, axis=1)
    
    ```

=== "Step-by-Step"

    ### 1. He Initialization

    `W * sqrt(2/n_in)` initializes weights so that the variance of activations is preserved through layers. This prevents vanishing/exploding gradients in deep networks. For ReLU, He init is preferred over Xavier (`sqrt(1/n_in)`).

    ```python
        def __init__(self, input_size, hidden_size, output_size,
                     learning_rate=0.01):
            self.lr = learning_rate
            # He initialization for ReLU layers
            # Scales weights by sqrt(2/n_in) to keep variance stable
            self.W1 = np.random.randn(input_size, hidden_size) * \
                       np.sqrt(2.0 / input_size)
            self.b1 = np.zeros(hidden_size)
            self.W2 = np.random.randn(hidden_size, output_size) * \
                       np.sqrt(2.0 / hidden_size)
            self.b2 = np.zeros(output_size)
            # Cache for backward pass
            self._cache = {}
        @staticmethod
    ```

    ### 2. Forward Pass

    Two matrix multiplications, each followed by an activation. ReLU in the hidden layer introduces nonlinearity (without it, two linear layers collapse to one). Softmax in the output layer converts logits to probabilities that sum to 1.

    ```python
        def forward(self, X):
            """
            Forward pass: compute predictions and cache intermediates.
            X: shape (m, n₀)
            Returns: A₂, shape (m, K) -- class probabilities
            """
            # Hidden layer
            Z1 = X.dot(self.W1) + self.b1       # (m, n₁)
            A1 = self._relu(Z1)                 # (m, n₁)
            # Output layer
            Z2 = A1.dot(self.W2) + self.b2      # (m, K)
            A2 = self._softmax(Z2)              # (m, K)
            # Cache for backprop
            self._cache = {'X': X, 'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2}
            return A2
    ```

    ### 3. Softmax Stability

    Subtracting `np.max(z, axis=1)` before exponentiating prevents overflow. This doesn't change the result because `softmax(z) = softmax(z - c)` for any constant c.

    ```python
        def _softmax(z):
            """
            Numerically stable softmax.
            Subtract max for stability (prevents exp overflow).
            """
            shifted = z - np.max(z, axis=1, keepdims=True)
            exp_z = np.exp(shifted)
            return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    ```

    ### 4. Backward Pass (Backpropagation)

    The key insight: `dZ₂ = A₂ - Y` for softmax + cross-entropy. This elegant result comes from differentiating the loss with respect to the logits. For the hidden layer, we chain through: `dA₁ = dZ₂·W₂ᵀ`, then apply the ReLU derivative element-wise, then compute weight gradients.

    ```python
        def backward(self, y):
            """
            Backward pass: compute gradients and update weights.
            y: shape (m,) with integer class labels
            """
            m = len(y)
            X = self._cache['X']
            Z1 = self._cache['Z1']
            A1 = self._cache['A1']
            A2 = self._cache['A2']
            # One-hot encode labels
            Y = self._one_hot(y, A2.shape[1])    # (m, K)
            # Output layer gradients
            dZ2 = A2 - Y                         # (m, K)
            dW2 = A1.T.dot(dZ2) / m             # (n₁, K)
            db2 = np.sum(dZ2, axis=0) / m        # (K,)
            # Hidden layer gradients
            dA1 = dZ2.dot(self.W2.T)            # (m, n₁)
            dZ1 = dA1 * self._relu_derivative(Z1)  # (m, n₁)
            dW1 = X.T.dot(dZ1) / m              # (n₀, n₁)
            db1 = np.sum(dZ1, axis=0) / m        # (n₁,)
            # Update weights
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1
    ```

    ### 5. Mini-Batch Training

    Instead of computing gradients on the full dataset (expensive) or a single sample (noisy), mini-batches split the difference. Shuffling each epoch prevents the model from memorizing batch order.

    ```python
        def fit(self, X, y, epochs=100, batch_size=32):
            """
            Train with mini-batch gradient descent.
            X: shape (m, n₀)
            y: shape (m,) with integer labels
            """
            m = len(X)
            loss_history = []
            for epoch in range(epochs):
                # Shuffle data each epoch
                indices = np.random.permutation(m)
                X_shuffled = X[indices]
                y_shuffled = y[indices]
                # Mini-batch training
                for start in range(0, m, batch_size):
                    end = min(start + batch_size, m)
                    X_batch = X_shuffled[start:end]
                    y_batch = y_shuffled[start:end]
                    # Forward + backward on batch
                    A2 = self.forward(X_batch)
                    self.backward(y_batch)
                # Track loss on full dataset
                A2_full = self.forward(X)
                loss = self.compute_loss(A2_full, y)
                loss_history.append(loss)
            return loss_history
    ```
## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Forward (one sample) | O(n₀·n₁ + n₁·K) | O(n₁ + K) |
| Backward (one sample) | O(n₀·n₁ + n₁·K) | O(n₀·n₁ + n₁·K) for gradients |
| One epoch | O(m·(n₀·n₁ + n₁·K)) | O(batch_size · max(n₁, K)) |
| Full training | O(E·m·(n₀·n₁ + n₁·K)) | same |

## What the Interviewer Is Testing

1. **Chain rule fluency**: Can you derive `dZ₁` from `dZ₂`? The backward pass is pure calculus.
2. **Shape tracking**: Every matrix multiplication must have compatible dimensions. Can you verify shapes at each step?
3. **Why ReLU?**: It's simple and avoids the vanishing gradient problem of sigmoid/tanh. But dead neurons (always-zero activations) are a tradeoff.
4. **Initialization matters**: Zero init creates symmetry (all neurons learn the same thing). Random init breaks symmetry but must be scaled correctly.
5. **Mini-batch vs. batch vs. SGD**: Tradeoffs between gradient noise and computation cost.

## Common Bugs Candidates Introduce

- **Forgetting to average gradients**: Dividing by `m` (batch size) is essential. Without it, the effective learning rate grows with batch size.
- **Wrong derivative of ReLU**: Using `(z >= 0)` instead of `(z > 0)`. At exactly z=0, the derivative is technically undefined, but convention is 0.
- **Shape mismatch in backprop**: `A1.T.dot(dZ2)` requires A1 shape `(m, n₁)` and dZ2 shape `(m, K)`. Transposing the wrong matrix is the most common error.
- **Not caching intermediates**: Backprop needs Z1, A1, X from the forward pass. Forgetting to cache means recomputing or, worse, using stale values.
- **Softmax without stability**: `np.exp(large_number)` overflows to inf. The max-subtraction trick is mandatory.
- **One-hot encoding off-by-one**: `one_hot[arange(m), y] = 1` is correct. Using wrong axis or forgetting to zero-initialize first causes silent errors.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is He initialization preferred over Xavier initialization for ReLU networks?", "options": ["He initialization is faster to compute", "He initialization scales weights by sqrt(2/n_in), which accounts for ReLU zeroing out half the activations, preserving variance through layers", "Xavier initialization only works for sigmoid activations", "He initialization guarantees convergence"], "correct": 1, "explanation": "ReLU sets roughly half of its inputs to zero, halving the variance of activations. He initialization compensates by using sqrt(2/n_in) instead of Xavier&#39;s sqrt(1/n_in), keeping the variance of activations stable across layers and preventing vanishing/exploding gradients."}, {"question": "Why can two linear layers without activation functions be collapsed into a single layer?", "options": ["They have too many parameters", "A linear function composed with a linear function is still linear: W₂(W₁x + b₁) + b₂ = W&#39;x + b&#39;", "Linear layers always produce zero outputs", "The gradient becomes undefined"], "correct": 1, "explanation": "Matrix multiplication is associative: W₂(W₁x) = (W₂W₁)x = W&#39;x. Without a nonlinear activation between layers, the composition of two linear transformations is just another linear transformation. ReLU introduces the nonlinearity that gives neural networks their expressive power."}, {"question": "What is the elegant result of differentiating softmax + cross-entropy loss with respect to the logits?", "options": ["dZ₂ = A₂ · (1 - A₂)", "dZ₂ = A₂ - Y (the softmax output minus the one-hot target)", "dZ₂ = Y - A₂", "dZ₂ = log(A₂) - log(Y)"], "correct": 1, "explanation": "For softmax output with cross-entropy loss, the gradient with respect to the pre-activation logits simplifies to (A₂ - Y). This remarkably clean result is why softmax + cross-entropy is the standard pairing for multi-class classification."}, {"question": "What happens if you initialize all weights to zero in a neural network?", "options": ["Training converges faster", "All neurons learn identical features because they receive identical gradients (symmetry problem)", "The network cannot make predictions", "The gradients become infinity"], "correct": 1, "explanation": "Zero initialization causes all neurons in a layer to compute the same output and receive the same gradients. They update identically and remain symmetric throughout training. Random initialization breaks this symmetry so each neuron can learn different features."}, {"question": "Why does the ReLU derivative convention use (z > 0) instead of (z >= 0)?", "options": ["It is computationally faster", "At z = 0 the derivative is technically undefined, but convention assigns 0 to avoid activating dead neurons", "It produces better gradients", "(z >= 0) would cause a division by zero"], "correct": 1, "explanation": "ReLU is not differentiable at z = 0 (the left and right derivatives disagree). Convention uses 0 at the origin via (z > 0) rather than 1 via (z >= 0). Using (z >= 0) would treat zero-valued pre-activations as active, which can cause issues with dead neurons."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

# Generate spiral dataset
np.random.seed(42)
n_points = 100
X = np.zeros((n_points * 3, 2))
y = np.zeros(n_points * 3, dtype=int)

for class_idx in range(3):
    ix = range(n_points * class_idx, n_points * (class_idx + 1))
    r = np.linspace(0.0, 1, n_points)
    t = np.linspace(class_idx * 4, (class_idx + 1) * 4, n_points) + np.random.randn(n_points) * 0.2
    X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
    y[ix] = class_idx

# One-hot encode
Y = np.eye(3)[y]

# Neural network with one hidden layer
input_size = 2
hidden_size = 64
output_size = 3

# He initialization
W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
b1 = np.zeros(hidden_size)
W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2 / hidden_size)
b2 = np.zeros(output_size)

# Training
learning_rate = 0.1
losses = []

for epoch in range(1000):
    # Forward pass
    z1 = X.dot(W1) + b1
    a1 = np.maximum(0, z1)  # ReLU
    z2 = a1.dot(W2) + b2
    
    # Softmax with stability
    exp_z2 = np.exp(z2 - np.max(z2, axis=1, keepdims=True))
    a2 = exp_z2 / np.sum(exp_z2, axis=1, keepdims=True)
    
    # Cross-entropy loss
    loss = -np.mean(np.sum(Y * np.log(a2 + 1e-15), axis=1))
    losses.append(loss)
    
    # Backward pass
    dz2 = a2 - Y
    dW2 = a1.T.dot(dz2) / len(X)
    db2 = np.mean(dz2, axis=0)
    
    da1 = dz2.dot(W2.T)
    dz1 = da1 * (z1 > 0)  # ReLU derivative
    dW1 = X.T.dot(dz1) / len(X)
    db1 = np.mean(dz1, axis=0)
    
    # Update
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

# Predictions
z1 = X.dot(W1) + b1
a1 = np.maximum(0, z1)
z2 = a1.dot(W2) + b2
predictions = np.argmax(z2, axis=1)
accuracy = np.mean(predictions == y)

print(f'Final loss: {losses[-1]:.4f}')
print(f'Training accuracy: {accuracy:.2%}')
print(f'Loss decreased from {losses[0]:.4f} to {losses[-1]:.4f}')
"></div>

<div class="flashcard-deck" data-deck-id="neural-network" data-cards='[{"front": "Why is He initialization preferred over Xavier for ReLU networks?", "back": "He uses sqrt(2/n_in) instead of sqrt(1/n_in), compensating for ReLU zeroing out half the activations and preserving variance through layers."}, {"front": "Why can two linear layers without activation be collapsed into one layer?", "back": "Composition of linear functions is still linear: W2(W1x + b1) + b2 = (W2W1)x + (W2b1 + b2). Nonlinearity is essential for expressiveness."}, {"front": "What is the gradient of softmax plus cross-entropy with respect to logits?", "back": "dZ2 = A2 - Y (softmax output minus one-hot target). This clean result is why softmax and cross-entropy are standard paired."}, {"front": "What happens if you initialize all weights to zero?", "back": "All neurons learn identical features due to symmetry: they compute the same output, receive the same gradients, and update identically."}, {"front": "Why does the ReLU derivative use (z > 0) instead of (z >= 0)?", "back": "At z = 0 the derivative is technically undefined. Convention assigns 0 via (z > 0) rather than 1, avoiding activating dead neurons."}, {"front": "What is the purpose of the softmax stability trick (subtracting max)?", "back": "Subtracting np.max(z, axis=1) before exponentiation prevents overflow of exp(large_number). softmax(z) = softmax(z - c) for any constant c."}, {"front": "Why must data be shuffled each epoch during mini-batch training?", "back": "To prevent the model from memorizing batch order artifacts. Shuffling ensures independent batch composition across epochs."}]'></div>
