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

A **derivative** answers the question: "If I nudge this one input by a tiny amount, how much does the output change?" It is the slope of a curve at a single point. The **gradient** is the same idea but for functions with many inputs — it is a list of slopes, one per input, that together point in the direction of fastest increase. The **chain rule** lets you chain these slope calculations through layers of nested computations, which is exactly what neural networks do when they learn from mistakes (backpropagation is just the chain rule applied in reverse).

## Foundational Intuition & Formal Theory

=== "Intuition"

    !!! tip "The Hiker Analogy"
        Imagine you are standing on a hilly terrain in dense fog. You want to reach the valley floor (minimum loss). At each step, you feel the slope under your feet — that local slope is the **derivative**. In multiple dimensions, you feel the slope in every direction simultaneously — that collection of slopes is the **gradient**. The chain rule is what lets you figure out how shifting your ankle affects your elevation when you are standing on a rock that is itself sitting on a hillside: you multiply the local slopes at each layer of the stack.

    ???+ eli5 "🧸 Explain Like I'm 5"
        A derivative is just a speedometer for a formula: it tells you how fast the output is
        changing right now, at one exact spot. Picture a rollercoaster car at position **x**; its
        height is **f(x)**. Nudge it forward by a tiny amount **h** so it reaches **x + h**, and
        its new height is **f(x + h)**. The difference **f(x+h) − f(x)** is how much it rose or
        fell, and dividing by **h** (rise ÷ run) gives the *average* steepness over that little
        stretch. Now shrink **h** to a hair, then smaller than anything: the average steepness
        stops wiggling and settles on one number — the derivative **f′(x)**. That is the true
        steepness at a single point, not averaged over any distance. A computer reads this
        speedometer to learn which tiny step makes its answer better or worse.

    ???+ eli5 "🧸 Explain Like I'm 5"
        A partial derivative asks a very narrow question: "if I touch *only one* knob and leave
        every other knob alone, how does the result move?" Take a pizza whose tastiness **f**
        depends on flour **x₁**, sauce **x₂**, cheese **x₃**, … all bundled into the list **x**.
        The partial **∂f/∂xᵢ** means: add one tiny extra pinch **h** of just ingredient **xᵢ**,
        measure the taste difference **f(…xᵢ+h…) − f(…xᵢ…)**, and divide by **h** to get "taste
        change per pinch of this one ingredient." A big number means that ingredient is a powerful
        lever; near zero means it barely matters. The subscript **i** just says which knob you
        turned. Do this for every ingredient in turn and you learn exactly which dial to twist for
        the biggest improvement — without disturbing the others.

    ???+ eli5 "🧸 Explain Like I'm 5"
        You've now tested every ingredient separately and written down "taste change per extra
        gram" for each — that list of numbers *is* the gradient **∇f(x)**, bundled into one arrow.
        Each slot is one partial derivative **∂f/∂xᵢ**, the lever-strength of a single ingredient.
        The biggest number points at the ingredient that swings the taste the most; a near-zero
        slot means that ingredient is irrelevant right now. The key trick: an arrow built this way
        automatically points in the direction of *fastest* improvement, so if you follow it the
        pizza gets tastier as quickly as possible. Gradient descent simply follows the *negative*
        gradient — downhill on the mistake landscape — because we want to shrink errors, not grow
        them.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The gradient points straight uphill, but usually you just want to know: "if I step in *this*
        direction instead, how fast do I go up?" That chosen direction is **u**, written as a unit
        arrow of length 1 so it only says *which way*, not how far. The dot product **∇f(x) · u**
        measures how much of the gradient's push lines up with your step, and **cos θ** is exactly
        that alignment, where **θ** is the angle between the gradient and **u**. Walk perfectly
        uphill (**θ = 0**, cos θ = 1) and you feel the full slope; walk sideways along a contour
        (**θ = 90°**, cos θ = 0) and it's dead flat; walk downhill (**θ = 180°**, cos θ = −1) and
        you drop as fast as possible. Gradient descent just picks **θ = 180°** every step, because
        stepping downhill on the loss landscape is how you shrink mistakes.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The chain rule is how you "pass the blame" through a chain of causes. Say **x** is how hard
        you pedal, **g(x)** is how fast the chain turns, and **y = f(g(x))** is your road speed —
        a result built on a result. Pedal a hair harder and the chain speeds up by **dg/dx** per
        unit of pedalling; each unit the chain speeds up pushes your road speed by **dy/dg**. The
        total effect of pedalling on road speed is just those two rates multiplied: pedal → chain
        (rate **dg/dx**) → road (rate **dy/dg**), so **dy/dx = dy/dg · dg/dx**. Stack ten such
        layers, as a deep network does, and you multiply ten rates. If even one rate is below 1 —
        a saturating activation, say — the whole product is dragged toward zero, which is precisely
        how vanishing gradients appear.

    ???+ eli5 "🧸 Explain Like I'm 5"
        When one cause feeds *many* effects, its total blame is the sum of all the paths it travels.
        Let **xⱼ** be one volume dial on a mixing board wired into several speakers **z₁, z₂, z₃, …**,
        and let **L** be the final sound quality. To find how much the dial hurts quality, add up
        every route: dial → speaker 1 → quality, *plus* dial → speaker 2 → quality, and so on.
        Each route contributes **∂L/∂zᵢ** (how much quality leans on speaker **i**) times
        **∂zᵢ/∂xⱼ** (how much that speaker leans on the dial); the Greek **Σ** is just "add them
        all up." In a network one weight **xⱼ** really does fan out to many neurons **zᵢ**, so this
        sum catches every path blame can take. The three matrix formulas — **∂L/∂x**, **∂L/∂W**,
        **∂L/∂b** — are the same sums done all at once, neatly, across every element.

    ???+ eli5 "🧸 Explain Like I'm 5"
        **L** is the total wrongness score, and the goal is to shrink it. For example **i**, the
        model guessed **ŷᵢ** but the truth was **yᵢ**, so the gap **ŷᵢ − yᵢ** is how far off it was.
        The first formula, **∂L/∂ŷᵢ = (2/n)(ŷᵢ − yᵢ)**, says the blame for that example is simply
        proportional to its error: guess 8 when the answer is 10 and the push is −2 (nudge the
        guess up); an error of −0.01 barely moves anything. The **2** is just the power-rule
        leftover from squaring the error — squaring is what makes big mistakes hurt far more than
        small ones — and dividing by **n** keeps the score fair no matter how many examples you
        train on. The second formula, **∂L/∂w = (2/n)Xᵀ(ŷ−y)**, gathers every example's blame and
        routes it back to the specific weights **w** that caused it, with **X** deciding who gets
        how much.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Cross-entropy is the loss for yes/no calls like "is this email spam?" The truth **yᵢ** is
        1 for yes, 0 for no, and the model's confidence **σ(zᵢ)** — also written **ŷᵢ** — is a
        number between 0 and 1 (0.9 means "90% sure"). The gradient **∂L/∂zᵢ = (1/n)(ŷᵢ − yᵢ)** is
        almost too neat: it is simply *your confidence minus the truth*. Guess 0.9 when the answer
        was 0, and you get a big +0.9/n shove to dial that over-confidence down; guess 0.2 when it
        was really 1, and a −0.8/n shove tells you to be more confident. Confident mistakes get big
        corrections, tiny mistakes get tiny ones. It looks this clean only because the sigmoid's own
        derivative cancels exactly with the log-derivative of cross-entropy — leaving one lone
        subtraction, which is why this pair is the default for classification.

=== "Formal"

    ### Single-Variable Derivative

    The derivative of $f(x)$ at point $x$ is defined as the limit of the difference quotient — the slope of the tangent line as the interval shrinks to zero:

    $$
    f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
    $$

    *where $f$ is the function being differentiated, $x$ is the point of evaluation, and $h$ is an infinitesimally small perturbation approaching zero.*

    Geometrically, this is the slope of the tangent line to the curve at $(x, f(x))$. It tells you the instantaneous rate of change.

    ### Partial Derivatives

    When $f$ takes multiple inputs (say $n$ numbers: $x_1, x_2, \ldots, x_n$) and returns one number, a **partial derivative** measures the effect of nudging just one input while holding the others fixed:

    $$
    \frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_i, \ldots, x_n)}{h}
    $$

    *where $x_i$ is the one input being varied, $h$ is a tiny step approaching zero, and all other inputs remain unchanged.*

    Read this as: "add a tiny amount $h$ to just input $i$, measure how much the output changes, and divide by $h$." Each partial derivative gives you the slope in one specific direction.

    ### The Gradient Vector

    The gradient stacks all partial derivatives into one vector. Each entry answers "how does $f$ change if I nudge this one input?":

    $$
    \nabla f(\mathbf{x}) = \begin{bmatrix} \dfrac{\partial f}{\partial x_1} \\ \dfrac{\partial f}{\partial x_2} \\ \vdots \\ \dfrac{\partial f}{\partial x_n} \end{bmatrix}
    $$

    *where $\mathbf{x} = (x_1, \ldots, x_n)$ is the vector of all inputs, and each entry $\frac{\partial f}{\partial x_i}$ is the slope in that one direction.*

    ???+ eli5 "🧸 Explain Like I'm 5"
        A stock market analyst wants to know how sensitive a company's stock price is
        to small changes in interest rates. They measure the price when interest rates
        are at r, then nudge rates by a tiny amount h and measure the new price. The
        change divided by h is the derivative — the sensitivity at that exact rate level.
        When the company's price depends on many factors (interest rate, oil price,
        exchange rate, …), the partial derivative for one factor holds all others fixed
        and measures the response to just that factor alone. Stack all those sensitivities
        into one list and you have the gradient: a vector telling you exactly which
        economic lever has the biggest effect on the stock price right now. Gradient
        descent simply follows the lever that, when pushed backward, shrinks the loss
        the fastest.

    Key properties:

    1. **Direction of steepest ascent**: $\nabla f(\mathbf{x})$ points where $f$ increases fastest — like an uphill compass.
    2. **Magnitude**: $\|\nabla f(\mathbf{x})\|$ (the length of the gradient vector) tells you *how steep* the hill is at that point.
    3. **Perpendicular to contour lines**: $\nabla f(\mathbf{x})$ always points at right angles to the lines of constant value — exactly why gradient descent heads straight for the valley instead of following the contours.

    ### Directional Derivatives

    The directional derivative measures the rate of change of $f$ along an arbitrary unit vector $\mathbf{u}$:

    $$
    D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x}) \cdot \mathbf{u} = \|\nabla f(\mathbf{x})\| \cos \theta
    $$

    *where $D_{\mathbf{u}} f(\mathbf{x})$ is the directional derivative, $\mathbf{u}$ is a unit vector specifying the direction ($\|\mathbf{u}\| = 1$), $\nabla f(\mathbf{x})$ is the gradient at $\mathbf{x}$, $\|\nabla f(\mathbf{x})\|$ is its magnitude, and $\theta$ is the angle between $\nabla f$ and $\mathbf{u}$.*

    ???+ eli5 "🧸 Explain Like I'm 5"
        A hiker on a dark mountain shines a flashlight in different directions to check
        the slope. The flashlight beam is the unit vector u — it points exactly one unit
        of length in your chosen direction. The dot product with the gradient tells you
        how much of the mountain's steepness is in the direction your flashlight is
        shining. Shine it straight up the steepest slope (θ = 0): the beam captures
        maximum steepness. Shine it sideways along a flat contour (θ = 90°): zero
        slope, you would walk level. Shine it straight downhill (θ = 180°): the most
        negative value, the fastest descent. Gradient descent always shines its
        flashlight at θ = 180° — straight downhill — to find the fastest way to reduce
        the loss.

    where $\theta$ is the angle between $\nabla f$ and $\mathbf{u}$. This is maximized when $\mathbf{u}$ aligns with $\nabla f$ (steepest ascent) and minimized when $\mathbf{u} = -\nabla f / \|\nabla f\|$ (steepest descent — the direction gradient descent uses).

    ### Chain Rule (Single Variable)

    If $y = f(g(x))$, then:

    $$
    \frac{dy}{dx} = \frac{dy}{dg} \cdot \frac{dg}{dx} = f'(g(x)) \cdot g'(x)
    $$

    *where $y = f(g(x))$ is the composite function, $g(x)$ is the inner function, $f$ is the outer function, $\frac{dy}{dg}$ is the derivative of $f$ with respect to its input, and $\frac{dg}{dx}$ is the derivative of $g$ with respect to $x$.*

    For a chain of $L$ functions — the output of each feeds into the next, like layers in a network ($y = f_L(f_{L-1}(\cdots f_1(x)\cdots))$) — the total derivative is the product of each layer's local derivative:

    $$
    \frac{dy}{dx} = \prod_{l=1}^{L} f_l'(\cdot)
    $$

    *where $L$ is the number of functions in the chain, $f_l'(\cdot)$ is the derivative of the $l$-th function evaluated at its own input, and $\prod$ means "multiply them all together."*

    ???+ eli5 "🧸 Explain Like I'm 5"
        Temperature conversions are a friendly example: start with a Celsius reading c,
        convert to Fahrenheit with f(c) = 1.8c + 32, then convert Fahrenheit to Kelvin
        with k(f) = f + 273. How does a one-degree change in Celsius affect Kelvin? The
        Celsius-to-Fahrenheit rate is 1.8 degrees per degree. The Fahrenheit-to-Kelvin
        rate is 1.0 degree per degree. Multiply them: 1.8 × 1.0 = 1.8 — one Celsius
        degree shifts Kelvin by 1.8. That multiplication is the chain rule. Add ten
        conversion steps (ten network layers) and you multiply ten rates together. If
        any of those rates is less than 1, the product shrinks at each step, which is
        exactly how gradients vanish in very deep networks.

    This product is where vanishing and exploding gradients come from: if many of those derivatives are less than 1, the product shrinks toward zero (vanishing); if many are greater than 1, it explodes.

    ### Multivariate Chain Rule

    If $\mathbf{z} = g(\mathbf{x})$ and $L = f(\mathbf{z})$, then for each component $x_j$:

    $$
    \frac{\partial L}{\partial x_j} = \sum_{i} \frac{\partial L}{\partial z_i} \cdot \frac{\partial z_i}{\partial x_j}
    $$

    *where $L$ is the scalar loss, $x_j$ is the $j$-th input variable, $\mathbf{z}$ is the vector of intermediate outputs (e.g., pre-activations), and the sum runs over all intermediate variables $z_i$ that depend on $x_j$.*

    In matrix form, if $\mathbf{z} = W\mathbf{x} + \mathbf{b}$ and $L = f(\mathbf{z})$:

    $$
    \frac{\partial L}{\partial \mathbf{x}} = W^\top \frac{\partial L}{\partial \mathbf{z}}, \qquad
    \frac{\partial L}{\partial W} = \frac{\partial L}{\partial \mathbf{z}} \mathbf{x}^\top, \qquad
    \frac{\partial L}{\partial \mathbf{b}} = \frac{\partial L}{\partial \mathbf{z}}
    $$

    *where $W$ is the weight matrix, $\mathbf{x}$ is the layer input vector, $\mathbf{b}$ is the bias vector, $\mathbf{z} = W\mathbf{x} + \mathbf{b}$ is the pre-activation output, $W^\top$ is the transpose of $W$, and $\frac{\partial L}{\partial \mathbf{z}}$ is the upstream gradient flowing back from the next layer.*

    ???+ eli5 "🧸 Explain Like I'm 5"
        Think of water flowing through a pipe network: one input pipe xⱼ feeds into
        several junction pipes z₁, z₂, z₃, each of which eventually drains into one
        final reservoir (the loss L). To find how much the input pipe xⱼ affects the
        reservoir level, add up every route: how much does z₁ affect the reservoir
        (∂L/∂z₁) times how much does xⱼ affect z₁ (∂z₁/∂xⱼ), plus the same for z₂,
        plus the same for z₃, and so on. The matrix formulas do all of this
        simultaneously for every input and every junction at once: Wᵀ routes the
        downstream gradients back to each input, the outer product ∂L/∂z · xᵀ tells
        every weight how much it contributed to every output, and the bias gradient is
        just the downstream error unchanged since bias adds the same amount to every
        output regardless of x.

    These three identities are the workhorse equations of backpropagation.

    ### Gradient of MSE Loss

    For mean squared error $L = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$ with linear model $\hat{y}_i = \mathbf{w}^\top \mathbf{x}_i$:

    $$
    \frac{\partial L}{\partial \hat{y}_i} = \frac{2}{n}(\hat{y}_i - y_i)
    $$

    *where $L$ is the MSE loss, $\hat{y}_i$ is the model's predicted value for example $i$, $y_i$ is the true label, and $n$ is the total number of training examples.*

    Averaging across all samples and applying the chain rule through the linear predictor gives the full gradient:

    $$
    \frac{\partial L}{\partial \mathbf{w}} = \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i) \mathbf{x}_i = \frac{2}{n} X^\top (\hat{\mathbf{y}} - \mathbf{y})
    $$

    *where $\mathbf{w}$ is the weight vector, $\mathbf{x}_i$ is the feature vector for example $i$, $X \in \mathbb{R}^{n \times d}$ is the design matrix (rows are examples), $\hat{\mathbf{y}} - \mathbf{y}$ is the residual vector, and $X^\top$ transposes $X$ to sum residuals weighted by features.*

    ???+ eli5 "🧸 Explain Like I'm 5"
        A tug-of-war team has one person per training example. Person i pulls with a
        force equal to their prediction error (ŷᵢ − yᵢ). Guess too high and they pull
        in the positive direction; guess too low and they pull the other way. The
        2/n scaling keeps the total pull fair no matter how many people are on the team.
        To find how much each model weight should shift, each person's pull is weighted
        by their own feature values — a person with a big feature value for weight j
        gives weight j a stronger tug. Xᵀ(ŷ − y) does all those weighted tugs at once
        for every weight simultaneously. A weight that repeatedly caused large errors
        in examples with large feature values gets the strongest pull to change, while
        a weight that barely affected the predictions barely moves.

    The same chain-rule decomposition works for cross-entropy loss, but with a different local derivative at the output.

    ### Gradient of Cross-Entropy Loss

    For binary cross-entropy $L = -\frac{1}{n} \sum_{i} [y_i \log \sigma(z_i) + (1-y_i)\log(1-\sigma(z_i))]$ where $\sigma(z) = \frac{1}{1+e^{-z}}$:

    $$
    \frac{\partial L}{\partial z_i} = \frac{1}{n}(\sigma(z_i) - y_i) = \frac{1}{n}(\hat{y}_i - y_i)
    $$

    *where $L$ is the binary cross-entropy loss, $z_i$ is the raw logit (pre-sigmoid score) for example $i$, $\sigma(z_i) = \hat{y}_i$ is the sigmoid-activated prediction, $y_i \in \{0, 1\}$ is the true label, and $n$ is the number of examples.*

    ???+ eli5 "🧸 Explain Like I'm 5"
        A spelling-test grader has a simple correction rule: the amount of red ink on
        each answer is just how overconfident you were. If you wrote the wrong letter
        with 90% confidence (ŷᵢ = 0.9, yᵢ = 0), the grader writes −0.9/n in the
        margin — a big correction telling you to be far less certain about that answer.
        If you wrote the right letter with 80% confidence (ŷᵢ = 0.8, yᵢ = 1), the
        grader writes +0.2/n — a small nudge to be slightly more confident. The
        elegance is that the sigmoid's own derivative (which involves ŷᵢ(1 − ŷᵢ))
        cancels exactly with the log-derivative from cross-entropy, leaving just this
        single clean subtraction. This is why sigmoid-plus-cross-entropy is the
        standard pair for binary classification: the gradient is perfectly readable.

    This elegant result — identical in form to MSE on the logits — arises because $\sigma'(z) = \sigma(z)(1-\sigma(z))$ cancels the denominators exactly.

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

linkStyle default stroke:#888,stroke-width:1.5px;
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

<div class="topic-nav" data-graph='{"current":{"id":"derivatives-gradients","label":"Derivatives &amp; Gradients","url":"./"},"next":[{"id":"comp-graphs","label":"Computational Graphs","url":"./computational-graphs.md"},{"id":"matrix-calculus","label":"Matrix Calculus","url":"../linear-algebra/matrix-calculus.md"}],"related":[{"id":"backpropagation","label":"Backpropagation","url":"../../deep-learning/neural-network-basics/backpropagation.md","desc":"Chain rule through computational graphs"},{"id":"sgd-variants","label":"SGD Variants","url":"../../deep-learning/optimization/sgd-variants.md","desc":"Gradient descent and adaptive methods"},{"id":"loss-functions","label":"Loss Functions","url":"../../deep-learning/neural-network-basics/loss-functions.md","desc":"Gradient landscapes of different losses"}]}'></div>

## References

- Goodfellow, Bengio, Courville. *Deep Learning*, Chapter 6.5 (Derivatives) and Chapter 6.5.1 (Chain Rule).
- Boyd & Vandenberghe. *Convex Optimization*, Chapter 2.1 (Derivatives and Gradients).
- CS231n Notes: [Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is the gradient of cross-entropy with sigmoid so clean (yhat - y)?", "options": ["Because cross-entropy is a linear function", "Because the sigmoid derivative sigma(z)(1-sigma(z)) cancels the denominators in the log derivative", "Because the gradient is computed numerically rather than analytically", "Because cross-entropy ignores the sigmoid activation entirely"], "correct": 1, "explanation": "The sigmoid derivative sigma prime(z) = sigma(z)(1 - sigma(z)) exactly cancels the denominators that arise from differentiating log(sigma(z)) and log(1 - sigma(z)), yielding the elegant result (yhat - y) / n."}, {"question": "What is the difference between a gradient and a Jacobian?", "options": ["They are the same thing", "A gradient applies to scalar-valued functions (R^n to R), while a Jacobian applies to vector-valued functions (R^n to R^m) as an m x n matrix", "A Jacobian is the second derivative while a gradient is the first derivative", "A gradient is always a row vector while a Jacobian is always a column vector"], "correct": 1, "explanation": "The gradient nabla f is a vector of partial derivatives for f: R^n to R. The Jacobian is the generalization for f: R^n to R^m, forming an m x n matrix where J_ij = partial f_i / partial x_j. The gradient is a special case of the transposed Jacobian for scalar outputs."}, {"question": "Why does gradient descent use the negative gradient direction?", "options": ["To make the computation faster", "The gradient points uphill (steepest ascent), so the negative gradient points toward steepest descent to minimize the loss", "It is a mathematical convention with no practical reason", "To ensure the learning rate stays positive"], "correct": 1, "explanation": "The gradient nabla f points in the direction where f increases fastest. To minimize f, we step in the opposite direction: x = x - eta * nabla f(x). The learning rate eta controls step size."}, {"question": "Can a zero gradient guarantee you have found the global minimum?", "options": ["Yes, a zero gradient always means global minimum", "No, a zero gradient could be a local minimum, local maximum, or saddle point. You need the Hessian eigenvalues to classify it", "Only for convex functions", "Yes, if the learning rate is small enough"], "correct": 1, "explanation": "A zero gradient is a critical point, which can be a local minimum, local maximum, or saddle point. The Hessian determines which: all positive eigenvalues = local minimum, all negative = local maximum, mixed signs = saddle point. Momentum and second-order methods help escape saddle points."}]'>
</div>

<div class="flashcard-deck" data-deck-id="derivatives-gradients" data-cards='[
  {"front": "Why is the gradient of cross-entropy with sigmoid so clean (yhat - y)?", "back": "The sigmoid derivative sigma(z)(1 - sigma(z)) cancels the denominators from differentiating log(sigma(z)) and log(1 - sigma(z)), yielding (yhat - y)/n."},
  {"front": "What is the difference between a gradient and a Jacobian?", "back": "The gradient applies to scalar-valued functions (R^n to R). A Jacobian applies to vector-valued functions (R^n to R^m) and is an m x n matrix."},
  {"front": "Why does gradient descent use the negative gradient direction?", "back": "The gradient points uphill (steepest ascent), so the negative gradient points toward steepest descent to minimize the loss."},
  {"front": "What does it mean if a point has zero gradient but is not a local minimum?", "back": "It could be a saddle point (some eigenvalues of the Hessian are positive, some negative) or a local maximum (all Hessian eigenvalues negative)."},
  {"front": "What is the chain rule for a composition f(g(x)) and why is it fundamental to deep learning?", "back": "d/dx f(g(x)) = f prime of (g(x)) times g prime of (x). Backpropagation applies the chain rule recursively through the computational graph to compute gradients of the loss with respect to all parameters."},
  {"front": "What is the derivative of the sigmoid function in terms of the sigmoid itself?", "back": "sigma prime of (z) = sigma(z) * (1 - sigma(z)). This elegant form makes gradient computation efficient and numerically stable for logistic regression and neural networks."}
]'></div>

