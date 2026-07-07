---
title: "Derivatives & Gradients"
tags:
  - math-foundations
  - calculus
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Derivatives & Gradients

## TL;DR

Derivatives measure how a function's output changes with respect to a single input. The gradient extends this to multivariate functions, producing a vector of all partial derivatives that points in the direction of steepest ascent. The chain rule lets us compose these derivatives through nested functions — the mathematical backbone of backpropagation in neural networks.

## Intuition

!!! tip "The Hiker Analogy"
    Imagine you are standing on a hilly terrain in dense fog. You want to reach the valley floor (minimum loss). At each step, you feel the slope under your feet — that local slope is the **derivative**. In multiple dimensions, you feel the slope in every direction simultaneously — that collection of slopes is the **gradient**. The chain rule is what lets you figure out how shifting your ankle affects your elevation when you are standing on a rock that is itself sitting on a hillside: you multiply the local slopes at each layer of the stack.

## How It Works

### Single-Variable Derivative

The derivative of $f(x)$ at point $x$ is defined as the limit of the difference quotient — the slope of the tangent line as the interval shrinks to zero:

$$
f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$

Geometrically, this is the slope of the tangent line to the curve at $(x, f(x))$. It tells you the instantaneous rate of change.

???+ eli5 "🧸 Explain Like I'm 5"
    Pick two spots on a slide that are practically on top of each other — as close as you
    can without being the same point. Measure the slope between them: that's the rise over
    the run for a teeny-tiny step. Now squeeze those two spots even closer and measure
    again. The number you approach as they get infinitely close is the derivative — the
    exact steepness at that single point, not averaged over a big distance.

### Partial Derivatives

When $f$ depends on multiple variables, $f : \mathbb{R}^n \to \mathbb{R}$, we take the derivative with respect to one variable while holding all others constant:

$$
\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_i, \ldots, x_n)}{h}
$$

Each partial derivative captures how $f$ changes when you wiggle exactly one input.

???+ eli5 "🧸 Explain Like I'm 5"
    Your cake recipe uses flour, sugar, and eggs. Bake two cakes that are identical except
    one has a tiny bit more sugar — the difference in taste is the "sugar partial." You
    changed exactly one thing and held everything else perfectly still. Now bake two more:
    identical except one has a different amount of flour. That's the "flour partial." Do
    this separately for every ingredient, and you know exactly which knob changes the cake
    the most and which barely matters.

### The Gradient Vector

The gradient collects all partial derivatives into a single vector — the direction of steepest ascent:

$$
\nabla f(\mathbf{x}) = \begin{bmatrix} \dfrac{\partial f}{\partial x_1} \\ \dfrac{\partial f}{\partial x_2} \\ \vdots \\ \dfrac{\partial f}{\partial x_n} \end{bmatrix}
$$

???+ eli5 "🧸 Explain Like I'm 5"
    You're holding a compass that points to the steepest uphill direction. But instead of
    north, this compass has a separate needle for every direction — left-right, forward-back,
    up-down. The gradient bundles all those needles into one arrow that says "this way is up!"
    The longer the arrow, the steeper the climb.

Key properties:

1. **Direction of steepest ascent**: $\nabla f(\mathbf{x})$ points in the direction where $f$ increases fastest.
2. **Magnitude equals rate of change**: $\|\nabla f(\mathbf{x})\|$ gives the slope in that steepest direction.
3. **Orthogonal to level sets**: $\nabla f(\mathbf{x})$ is perpendicular to the contour/surface where $f$ is constant.

### Directional Derivatives

The directional derivative measures the rate of change of $f$ along an arbitrary unit vector $\mathbf{u}$:

$$
D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x}) \cdot \mathbf{u} = \|\nabla f(\mathbf{x})\| \cos \theta
$$

where $\theta$ is the angle between $\nabla f$ and $\mathbf{u}$. This is maximized when $\mathbf{u}$ aligns with $\nabla f$ (steepest ascent) and minimized when $\mathbf{u} = -\nabla f / \|\nabla f\|$ (steepest descent — the direction gradient descent uses).

???+ eli5 "🧸 Explain Like I'm 5"
    You're on a hill and you pick a direction to walk — not straight up, but at an angle. The
    directional derivative is how steep the hill feels in that chosen direction. If you walk
    straight uphill, you get the full steepness. Walk sideways and it's flat. Walk backwards
    and you're going downhill.

### Chain Rule (Single Variable)

If $y = f(g(x))$, then:

$$
\frac{dy}{dx} = \frac{dy}{dg} \cdot \frac{dg}{dx} = f'(g(x)) \cdot g'(x)
$$

For a composition of $L$ functions $y = f_L \circ f_{L-1} \circ \cdots \circ f_1(x)$:

$$
\frac{dy}{dx} = \prod_{l=1}^{L} f_l'(\cdot)
$$

This product structure is where vanishing and exploding gradients come from — multiplying many derivatives together compounds the scaling.

???+ eli5 "🧸 Explain Like I'm 5"
    Your big sister gets a weekly allowance that depends on how many chores you both do. Your
    allowance depends on what she gets. So if you do one extra chore, the chain rule figures out
    how that tiny change ripples through your sister first, then to you: her change times your
    change. Stack ten people in that chain and a tiny ripple can grow huge — or shrink to nothing.

### Multivariate Chain Rule

If $\mathbf{z} = g(\mathbf{x})$ and $L = f(\mathbf{z})$, then for each component $x_j$:

$$
\frac{\partial L}{\partial x_j} = \sum_{i} \frac{\partial L}{\partial z_i} \cdot \frac{\partial z_i}{\partial x_j}
$$

In matrix form, if $\mathbf{z} = W\mathbf{x} + \mathbf{b}$ and $L = f(\mathbf{z})$:

$$
\frac{\partial L}{\partial \mathbf{x}} = W^\top \frac{\partial L}{\partial \mathbf{z}}, \qquad
\frac{\partial L}{\partial W} = \frac{\partial L}{\partial \mathbf{z}} \mathbf{x}^\top, \qquad
\frac{\partial L}{\partial \mathbf{b}} = \frac{\partial L}{\partial \mathbf{z}}
$$

These three identities are the workhorse equations of backpropagation.

???+ eli5 "🧸 Explain Like I'm 5"
    A toy factory has many machines in a row. Each machine stamps, paints, then packs. If the
    final box is crooked, you trace backwards: was it the packing machine, the painter, or the
    stamper? The multivariate chain rule is the math for tracing blame through many machines at
    once, where each machine's output feeds into several others.

### Gradient of MSE Loss

For mean squared error $L = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$ with linear model $\hat{y}_i = \mathbf{w}^\top \mathbf{x}_i$:

$$
\frac{\partial L}{\partial \hat{y}_i} = \frac{2}{n}(\hat{y}_i - y_i)
$$

Averaging across all samples and applying the chain rule through the linear predictor gives the full gradient:

$$
\frac{\partial L}{\partial \mathbf{w}} = \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i) \mathbf{x}_i = \frac{2}{n} X^\top (\hat{\mathbf{y}} - \mathbf{y})
$$

The same chain-rule decomposition works for cross-entropy loss, but with a different local derivative at the output.

???+ eli5 "🧸 Explain Like I'm 5"
    Your teacher grades a test by checking each answer: the bigger the mistake, the more points
    off. MSE gradient works the same way — it looks at every wrong answer, figures out how wrong
    each one is, and points the model in the direction that fixes the biggest errors first.
    It's like studying for a test by practicing the questions you got most wrong.

### Gradient of Cross-Entropy Loss

For binary cross-entropy $L = -\frac{1}{n} \sum_{i} [y_i \log \sigma(z_i) + (1-y_i)\log(1-\sigma(z_i))]$ where $\sigma(z) = \frac{1}{1+e^{-z}}$:

$$
\frac{\partial L}{\partial z_i} = \frac{1}{n}(\sigma(z_i) - y_i) = \frac{1}{n}(\hat{y}_i - y_i)
$$

This elegant result — identical in form to MSE on the logits — arises because $\sigma'(z) = \sigma(z)(1-\sigma(z))$ cancels the denominators exactly.

???+ eli5 "🧸 Explain Like I'm 5"
    A guessing game where you shout "A or B?" and the answer is yes or no. Cross-entropy's
    gradient is sneaky-clean: it's just "how wrong was your guess?" times "how sure did you
    sound?" If you were super confident and completely wrong, the fix is big. If you were
    unsure and slightly wrong, the fix is small. The math magically simplifies to just
    "your guess minus the right answer."

## Visual Explanation

```mermaid
flowchart LR
    subgraph Forward["Forward Pass"]
        X["Input x"] -->|"W₁, b₁"| Z1["z₁ = W₁x + b₁"]
        Z1 -->|"σ₁"| A1["a₁ = σ(z₁)"]
        A1 -->|"W₂, b₂"| Z2["z₂ = W₂a₁ + b₂"]
        Z2 -->|"σ₂"| Y["ŷ = σ₂(z₂)"]
        Y -->|"(y - ŷ)²"| L["Loss L"]
    end

    subgraph Backward["Backward Pass (Chain Rule)"]
        L -->|"∂L/∂ŷ"| GY["∂L/∂z₂"]
        GY -->|"W₂ᵀ"| GA1["∂L/∂a₁"]
        GA1 -->|"σ₁' ⊙"| GZ1["∂L/∂z₁"]
        GZ1 -->|"xᵀ"| GW1["∂L/∂W₁"]
    end

    style Forward fill:#e8f5e9,stroke:#43a047
    style Backward fill:#e3f2fd,stroke:#1e88e5
```

## Key Equations

1. **Single-variable derivative**: $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ — instantaneous rate of change.

2. **Gradient vector**: $\nabla f = \left[\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n}\right]^\top$ — collection of all partial derivatives.

3. **Directional derivative**: $D_{\mathbf{u}} f = \nabla f \cdot \mathbf{u}$ — rate of change along unit vector $\mathbf{u}$.

4. **Chain rule (scalar)**: $\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$ — compose derivatives through nested functions.

5. **Multivariate chain rule**: $\frac{\partial L}{\partial x_j} = \sum_i \frac{\partial L}{\partial z_i} \cdot \frac{\partial z_i}{\partial x_j}$ — sum over all paths.

6. **Linear layer gradients**: $\frac{\partial L}{\partial W} = \frac{\partial L}{\partial \mathbf{z}} \mathbf{x}^\top$ where $\mathbf{z} = W\mathbf{x} + \mathbf{b}$ — outer product form.

7. **MSE gradient**: $\frac{\partial L}{\partial \mathbf{w}} = \frac{2}{n} X^\top(\hat{\mathbf{y}} - \mathbf{y})$ — residual-weighted sum of inputs.

8. **Cross-entropy gradient**: $\frac{\partial L}{\partial z_i} = \frac{1}{n}(\hat{y}_i - y_i)$ — identical form to MSE on logits.

## Code Implementation

### Manual Gradient Computation

```python
import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def forward_and_grad_mse(X, y, w, b):
    """Linear regression with MSE loss — manual gradients."""
    n = X.shape[0]
    # Forward
    y_pred = X @ w + b  # (n,)
    loss = np.mean((y - y_pred) ** 2)

    # Backward (chain rule, step by step)
    dL_dyhat = 2.0 * (y_pred - y) / n          # (n,)
    dL_dw = X.T @ dL_dyhat                      # (d,)
    dL_db = np.sum(dL_dyhat)                     # scalar

    return loss, dL_dw, dL_db


def forward_and_grad_cross_entropy(X, y, w, b):
    """Binary logistic regression — manual gradients."""
    n = X.shape[0]
    # Forward
    z = X @ w + b                                # (n,)
    y_hat = sigmoid(z)
    eps = 1e-15
    loss = -np.mean(y * np.log(y_hat + eps) + (1 - y) * np.log(1 - y_hat + eps))

    # Backward — the sigmoid derivative cancels cleanly
    dL_dz = (y_hat - y) / n                     # (n,)
    dL_dw = X.T @ dL_dz                         # (d,)
    dL_db = np.sum(dL_dz)                        # scalar

    return loss, dL_dw, dL_db
```

### Autograd (PyTorch)

```python
import torch

def forward_and_grad_mse_torch(X, y, w, b):
    """Same MSE computation using PyTorch autograd."""
    X_t = torch.tensor(X, dtype=torch.float64, requires_grad=False)
    y_t = torch.tensor(y, dtype=torch.float64, requires_grad=False)
    w_t = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(b, dtype=torch.float64, requires_grad=True)

    y_pred = X_t @ w_t + b_t
    loss = torch.mean((y_t - y_pred) ** 2)
    loss.backward()

    return loss.item(), w_t.grad.numpy(), b_t.grad.numpy()


def forward_and_grad_cross_entropy_torch(X, y, w, b):
    """Binary cross-entropy using PyTorch autograd."""
    X_t = torch.tensor(X, dtype=torch.float64, requires_grad=False)
    y_t = torch.tensor(y, dtype=torch.float64, requires_grad=False)
    w_t = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(b, dtype=torch.float64, requires_grad=True)

    z = X_t @ w_t + b_t
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y_t)
    loss.backward()

    return loss.item(), w_t.grad.numpy(), b_t.grad.numpy()
```

### Gradient Checking

```python
def numerical_gradient(f, params, eps=1e-5):
    """Compute numerical gradient via central differences."""
    grads = []
    for p in params:
        grad = np.zeros_like(p)
        it = np.nditer(p, flags=['multi_index'])
        while not it.finished:
            idx = it.multi_index
            old_val = p[idx]

            p[idx] = old_val + eps
            loss_plus = f()

            p[idx] = old_val - eps
            loss_minus = f()

            grad[idx] = (loss_plus - loss_minus) / (2 * eps)
            p[idx] = old_val
            it.iternext()
        grads.append(grad)
    return grads
```

## Interview Angle

!!! info "What Interviewers Ask"
    - **"Walk me through the chain rule in a 3-layer neural network."** — They want to see you compose $\frac{\partial L}{\partial W^{(l)}} = \delta^{(l)} (a^{(l-1)})^\top$ layer by layer, explaining that $\delta^{(l)}$ depends on $\delta^{(l+1)}$ via the backward recurrence.
    - **"Why is the gradient of cross-entropy with sigmoid so clean?"** — Because $\sigma'(z) = \sigma(z)(1-\sigma(z))$ cancels the denominators in the log-derivative, yielding $\hat{y} - y$.
    - **"What happens if you replace MSE with cross-entropy for classification?"** — MSE gradient vanishes near saturated sigmoids; cross-entropy's gradient stays proportional to the error.
    - **"Compute the gradient of $f(W) = \|Wx - y\|^2$ with respect to $W$."** — Test whether you can do matrix calculus cleanly: $\frac{\partial f}{\partial W} = 2(Wx-y)x^\top$.

## Common Follow-Up Questions

**Q: Why does gradient descent use the *negative* gradient?**
A: The gradient $\nabla f$ points uphill. To minimize $f$, we step in the opposite direction: $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$. The learning rate $\eta$ controls step size.

**Q: What is the difference between a gradient and a Jacobian?**
A: The gradient $\nabla f$ applies when $f : \mathbb{R}^n \to \mathbb{R}$ (scalar output). The Jacobian $J$ applies when $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^m$ (vector output) — it is an $m \times n$ matrix where $J_{ij} = \frac{\partial f_i}{\partial x_j}$. The gradient is a special case of the transpose of the Jacobian for scalar-valued functions.

**Q: Can the gradient be zero without being a minimum?**
A: Yes. A zero gradient (critical point) can be a local minimum, local maximum, or saddle point. The second derivative (or Hessian eigenvalues) determines which: all positive eigenvalues means local minimum, all negative means maximum, mixed means saddle.

**Q: Why do we often use $\frac{1}{n}$ (mean) instead of $\frac{1}{2n}$ or just summing?**
A: Scaling the loss by a constant scales the gradient by the same constant. Using $\frac{1}{n}$ makes the loss and gradient invariant to dataset size (important for hyperparameter tuning). The $\frac{1}{2}$ in MSE ($\frac{1}{2n}\sum(y-\hat{y})^2$) is a convenience that cancels the 2 from the power rule.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Confusing gradient direction with gradient magnitude.** The direction tells you *where* to go; the magnitude tells you *how steep* it is. A large gradient in the wrong direction (perpendicular to what you want) is still useless.
    - **Forgetting that the chain rule multiplies, not adds.** For a composition $f(g(x))$, you *multiply* derivatives. This is why vanishing gradients occur: many small multipliers compound to near-zero.
    - **Assuming a zero gradient means you have found the global minimum.** Saddle points and plateaus also have zero (or near-zero) gradients. This is why second-order methods and momentum help.
    - **Computing $\frac{\partial L}{\partial W}$ without reshaping correctly.** In a linear layer $\mathbf{z} = W\mathbf{x}$, the gradient $\frac{\partial L}{\partial W}$ has the *same shape* as $W$. It is the outer product $\delta \mathbf{x}^\top$, not a dot product.

## Connections

- **[Backpropagation](../../deep-learning/neural-network-basics/backpropagation.md)** — The chain rule applied systematically through a computational graph, layer by layer.
- **[SGD Variants](../../deep-learning/optimization/sgd-variants.md)** — Gradient descent uses these gradients; adaptive methods (Adam, RMSProp) track gradient statistics.
- **[Loss Functions](../../deep-learning/neural-network-basics/loss-functions.md)** — The gradient depends entirely on which loss you choose; cross-entropy and MSE have very different gradient landscapes.
- **[Matrix Calculus](../linear-algebra/matrix-calculus.md)** — Extends these ideas to matrix-valued functions; essential for deriving conv layer and attention gradients.
- **[Computational Graphs](./computational-graphs.md)** — The data structure that makes automatic chain-rule application efficient.

## References

- Goodfellow, Bengio, Courville. *Deep Learning*, Chapter 6.5 (Derivatives) and Chapter 6.5.1 (Chain Rule).
- Boyd & Vandenberghe. *Convex Optimization*, Chapter 2.1 (Derivatives and Gradients).
- CS231n Notes: [Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/).

## Where to go next

- Continue your journey with [Computational Graphs](./computational-graphs.md)
- Explore [Matrix Calculus](../linear-algebra/matrix-calculus.md)
- See [Gradient-Based Optimization](../../deep-learning/optimization/sgd-variants.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is the gradient of cross-entropy with sigmoid so clean (yhat - y)?", "options": ["Because cross-entropy is a linear function", "Because the sigmoid derivative sigma(z)(1-sigma(z)) cancels the denominators in the log derivative", "Because the gradient is computed numerically rather than analytically", "Because cross-entropy ignores the sigmoid activation entirely"], "correct": 1, "explanation": "The sigmoid derivative sigma prime(z) = sigma(z)(1 - sigma(z)) exactly cancels the denominators that arise from differentiating log(sigma(z)) and log(1 - sigma(z)), yielding the elegant result (yhat - y) / n."}, {"question": "What is the difference between a gradient and a Jacobian?", "options": ["They are the same thing", "A gradient applies to scalar-valued functions (R^n to R), while a Jacobian applies to vector-valued functions (R^n to R^m) as an m x n matrix", "A Jacobian is the second derivative while a gradient is the first derivative", "A gradient is always a row vector while a Jacobian is always a column vector"], "correct": 1, "explanation": "The gradient nabla f is a vector of partial derivatives for f: R^n to R. The Jacobian is the generalization for f: R^n to R^m, forming an m x n matrix where J_ij = partial f_i / partial x_j. The gradient is a special case of the transposed Jacobian for scalar outputs."}, {"question": "Why does gradient descent use the negative gradient direction?", "options": ["To make the computation faster", "The gradient points uphill (steepest ascent), so the negative gradient points toward steepest descent to minimize the loss", "It is a mathematical convention with no practical reason", "To ensure the learning rate stays positive"], "correct": 1, "explanation": "The gradient nabla f points in the direction where f increases fastest. To minimize f, we step in the opposite direction: x = x - eta * nabla f(x). The learning rate eta controls step size."}, {"question": "Can a zero gradient guarantee you have found the global minimum?", "options": ["Yes, a zero gradient always means global minimum", "No, a zero gradient could be a local minimum, local maximum, or saddle point. You need the Hessian eigenvalues to classify it", "Only for convex functions", "Yes, if the learning rate is small enough"], "correct": 1, "explanation": "A zero gradient is a critical point, which can be a local minimum, local maximum, or saddle point. The Hessian determines which: all positive eigenvalues = local minimum, all negative = local maximum, mixed signs = saddle point. Momentum and second-order methods help escape saddle points."}]'>
</div>
