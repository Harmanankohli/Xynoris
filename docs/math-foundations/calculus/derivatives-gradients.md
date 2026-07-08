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
    Picture a rollercoaster. **x** is your position along the track, and **f(x)** is your
    height at that position — the output of whatever formula you are studying. Take one tiny
    step of size **h** further along the track; your new height is **f(x + h)**. Subtract
    the old height to get **f(x+h) − f(x)**: how much you rose or fell. Divide that by **h**
    (rise ÷ run) and you get the average slope over that tiny stretch. Now imagine shrinking
    **h** smaller and smaller — a metre, then a centimetre, then a hair's width, then
    infinitely small. The slope stops jittering and settles on one exact number. That settled
    number is the derivative **f′(x)**: the perfect steepness at exactly one point on the
    rollercoaster, not averaged over any stretch at all. Machines use this to know precisely
    which direction makes their output go up or down so they can adjust their settings.

### Partial Derivatives

When $f$ depends on multiple variables, $f : \mathbb{R}^n \to \mathbb{R}$, we take the derivative with respect to one variable while holding all others constant:

$$
\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_i, \ldots, x_n)}{h}
$$

Each partial derivative captures how $f$ changes when you wiggle exactly one input.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a pizza whose tastiness **f** depends on several ingredients: flour **x₁**, sauce
    **x₂**, cheese **x₃**, and so on — all collected into **x** (a list of amounts). A partial
    derivative **∂f/∂xᵢ** asks one specific question: "if I add just a tiny extra pinch **h**
    of ingredient **xᵢ** — keeping every other ingredient exactly the same — how much does the
    taste change?" You measure the taste difference **f(…xᵢ+h…) − f(…xᵢ…)**, then divide by
    **h** to get "taste change per unit of that ingredient." A big result means that ingredient
    is powerful; a small result means it barely matters. The subscript **i** just picks which
    ingredient you are testing — run the same experiment for every ingredient in turn and you
    have the full picture of which dial to turn for the biggest improvement.

### The Gradient Vector

The gradient collects all partial derivatives into a single vector — the direction of steepest ascent:

$$
\nabla f(\mathbf{x}) = \begin{bmatrix} \dfrac{\partial f}{\partial x_1} \\ \dfrac{\partial f}{\partial x_2} \\ \vdots \\ \dfrac{\partial f}{\partial x_n} \end{bmatrix}
$$

???+ eli5 "🧸 Explain Like I'm 5"
    Going back to the pizza: you've now tested every ingredient separately and written down
    "how much does the taste improve per extra gram?" for each one. The gradient **∇f(x)** is
    just that list bundled into a single arrow. Each slot in the list is one partial derivative
    **∂f/∂xᵢ** — one ingredient's taste-change score. The ingredient with the biggest number
    in the list swings the taste the most; the one with near-zero barely matters. Crucially,
    the gradient arrow *points in the direction of fastest improvement*: follow it and the
    pizza gets tastier as quickly as possible. Gradient descent does the opposite — it follows
    the *negative* gradient, going downhill on the loss landscape, because we want to shrink
    mistakes, not grow them.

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
    The gradient told you the steepest uphill direction. But what if you want to walk at an
    angle — not straight up, but diagonally? **u** is the direction you choose, written as a
    unit arrow (always length 1 so it only encodes *which way*, not *how far*). The dot product
    **∇f(x) · u** measures how much of the gradient's uphill force lines up with your chosen
    direction. **cos θ** is the alignment factor, where **θ** is the angle between the gradient
    and **u**. When **θ = 0** (you walk exactly uphill), cos θ = 1 — you feel the full slope.
    When **θ = 90°** (you walk sideways along a contour line), cos θ = 0 — perfectly flat
    underfoot. When **θ = 180°** (you walk downhill), cos θ = −1 — steepest descent.
    Gradient descent deliberately picks **θ = 180°** every step, because walking downhill
    on the loss landscape means reducing mistakes.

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
    Suppose **x** is how hard you pedal a bike, **g(x)** is the chain speed that pedalling
    produces, and **y = f(g(x))** is your actual road speed — a function of a function. If
    you pedal just a tiny bit harder (increase **x** by a sliver), the chain speeds up by
    **dg/dx** for each unit of extra pedalling. Then for each unit the chain speeds up, your
    road speed changes by **dy/dg**. The chain rule multiplies these two rates: pedal harder
    → chain faster (rate **dg/dx**), chain faster → road faster (rate **dy/dg**). Multiplied
    together they give the total road-speed change per pedal effort. Stack ten layers of this
    — ten functions nested inside each other, like in a deep neural network — and you multiply
    ten rates. If any single rate is less than 1 (a saturating activation, for example) the
    whole product shrinks toward zero. That's exactly where vanishing gradients come from.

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
    Now imagine **xⱼ** is one volume dial on a mixing board that feeds into *several* speakers
    at once — **z₁, z₂, z₃, …** Turning the dial changes every speaker. The final sound quality
    is **L**. To find the total effect of the dial on quality, you must add up every path:
    dial → speaker 1 → quality, *plus* dial → speaker 2 → quality, *plus* every other path.
    Each path contributes **∂L/∂zᵢ** (how much quality depends on speaker **i**) times
    **∂zᵢ/∂xⱼ** (how much speaker **i** depends on the dial). The Greek **Σ** just means "add
    up all those products." In a neural network, one weight **xⱼ** typically feeds into many
    neurons (**zᵢ**), so the multivariate chain rule automatically accounts for every path blame
    can travel. The three matrix formulas that follow — for **∂L/∂x**, **∂L/∂W**, and
    **∂L/∂b** — are compact shorthand for doing all those sums at once across every element.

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
    **L** is the overall wrongness score — bigger means more mistakes. **ŷᵢ** is what the model
    guessed for training example **i**, and **yᵢ** is the correct answer. The first formula,
    **∂L/∂ŷᵢ = (2/n)(ŷᵢ − yᵢ)**, reads: the blame for example **i** is proportional to how
    far off the guess was. If the model guessed 8 and the answer is 10, the gap is −2, so the
    gradient pushes the model to predict higher. If the gap is −0.01 the push is tiny — almost
    no correction needed. The **2** comes from the power-rule derivative of the square (the
    square is what makes big mistakes hurt much more than small ones), and dividing by **n**
    keeps the blame from growing with dataset size. The second formula, **∂L/∂w = (2/n)Xᵀ(ŷ−y)**,
    stacks all per-example blame signals and asks "which weight **w** caused which mistakes?" —
    the matrix **X** routes each example's blame back to the weights that produced it.

### Gradient of Cross-Entropy Loss

For binary cross-entropy $L = -\frac{1}{n} \sum_{i} [y_i \log \sigma(z_i) + (1-y_i)\log(1-\sigma(z_i))]$ where $\sigma(z) = \frac{1}{1+e^{-z}}$:

$$
\frac{\partial L}{\partial z_i} = \frac{1}{n}(\sigma(z_i) - y_i) = \frac{1}{n}(\hat{y}_i - y_i)
$$

This elegant result — identical in form to MSE on the logits — arises because $\sigma'(z) = \sigma(z)(1-\sigma(z))$ cancels the denominators exactly.

???+ eli5 "🧸 Explain Like I'm 5"
    Cross-entropy is used for yes/no decisions — "is this email spam?" **yᵢ** is the true
    label: 1 means yes, 0 means no. **σ(zᵢ)** — also called **ŷᵢ** — is the model's
    confidence: a number between 0 and 1, where 0.9 means "90% sure it's spam." The gradient
    **∂L/∂zᵢ = (1/n)(ŷᵢ − yᵢ)** is beautifully simple: *your confidence minus the truth*.
    If the model said 0.9 but the answer was 0 (not spam), the gradient is +0.9/n — a large
    push to reduce that over-confidence. If the model said 0.2 but the answer was 1 (it was
    spam), the gradient is −0.8/n — a large push to be more confident. Small mistakes produce
    small nudges; big confident mistakes produce big nudges. The reason it looks so clean is
    that the sigmoid function's own messiness cancels perfectly with the log-derivative of
    cross-entropy, leaving just this one subtraction — which is why cross-entropy + sigmoid
    is the standard combination for classification.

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
