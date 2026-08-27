---
title: "Optimization Methods"
tags:
  - calculus
  - optimization
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Optimization Methods

## TL;DR

Training a neural network is really just searching for the weight values that minimize mistakes. **Gradient descent** is the search algorithm: at each step, measure the slope of the error (how quickly the error is rising or falling as you change each weight), then adjust weights in whichever direction reduces the error. Three main variants exist: **Full-batch** — compute the slope using all training data (accurate but very slow). **SGD** — compute the slope using just one example at a time (fast but noisy). **Mini-batch** — compute using a small group (32–512 examples), which is the practical sweet spot. **Adam** is a smarter version that automatically adjusts how big a step to take for each weight individually.

## Intuition

You're standing blindfolded on a mountain, trying to reach the valley floor. Full-batch GD checks the slope in every direction, calculates the exact downhill path, and takes one step. This is thorough but takes forever — you're still on the mountain a week later.

SGD says: tap your foot in just one random spot, get a noisy sense of the slope, and step. The step might be wrong, but you take so many steps that you average out the noise and wander downhill fast.

Mini-batch is the pragmatic middle: tap in a few spots (32–512), average them for a clearer signal, and step. You get enough signal to move efficiently and enough noise to escape shallow ditches.

```mermaid
graph TD
    subgraph "GD Variants"
        A["Full-Batch GD:<br/>∇ over all data"]
        B["SGD:<br/>∇ over 1 sample"]
        C["Mini-Batch:<br/>∇ over m samples"]
    end
    subgraph "Accelerations"
        D["SGD + Momentum:<br/>v = βv + (1-β)g"]
        E["Adam:<br/>Per-param LR + momentum"]
        F["AdamW:<br/>Decoupled weight decay"]
    end
    subgraph "Convergence"
        G["Convex: unique global min<br/>Guaranteed convergence"]
        H["Non-Convex: many local min<br/>Heuristics + annealing"]
    end
    A --> D
    B --> D
    C --> D
    D --> E
    E --> F
    F --> G
    F --> H

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Gradient Descent

The core update rule moves parameters opposite the loss gradient:

$$\theta_{t+1} = \theta_t - \alpha \nabla L(\theta_t)$$

Read this as: from your current position $\theta_t$, compute the steepest ascent direction $\nabla L$, flip it to descent, and move $\alpha$ fraction of that distance. Repeat until convergence.

| Symbol | Meaning |
|---|---|
| $\theta_t$ | parameters at step $t$ |
| $\alpha$ | learning rate — step size |
| $\nabla L(\theta_t)$ | gradient of loss w.r.t. $\theta_t$ |

**Mini-example:** $\theta_0 = [2.0, -1.0]$, $\nabla L = [0.4, -0.3]$, $\alpha = 0.1$. New $\theta = [1.96, -0.97]$.

???+ eli5 "🧸 Explain Like I'm 5"
    You're playing a game where you're blindfolded and have to find the lowest point in a giant bowl. You slide your foot in a little circle — the direction where the floor drops away fastest is the gradient. You take a step in that direction, then feel again. The learning rate is how big your step is — if you tiptoe, you'll never get there; if you leap, you'll fall on your face and bounce right out of the bowl.

### SGD vs. Mini-Batch vs. Full-Batch

| Property | Full-Batch (GD) | Mini-Batch | SGD |
|---|---|---|---|
| Samples per step | $N$ (all) | $m$ (e.g., 32–512) | 1 |
| Gradient noise | None | Moderate | High |
| Step time | Slow | Fast | Fastest |
| Convergence | Stable | Good | Oscillates |
| Escape local minima | Poor | Good | Best |

Mini-batch SGD is the practical choice for deep learning. The noise helps generalization — it pushes parameters out of sharp minima (which generalize poorly) toward flat minima.

### Momentum

Momentum accumulates past gradients to smooth the update trajectory:

$$v_{t+1} = \beta v_t + (1 - \beta)\nabla L(\theta_t)$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$\theta_{t+1} = \theta_t - \alpha v_{t+1}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a ball rolling down a hill. Without momentum, the ball moves exactly where
    the slope points right now. With momentum, the ball has built-up speed from where
    it was going before — so it keeps rolling in roughly the same direction even if the
    slope suddenly flattens. The velocity v accumulates past gradients: β is how much
    you trust your old speed (0.9 means "carry 90% of my old speed forward"). When
    gradients consistently push one direction, v builds up and the ball accelerates.
    When gradients flip direction (oscillating in a narrow valley), the opposing pushes
    cancel in v and the oscillation is damped. Two things momentum buys you: faster
    progress in consistent directions, and smoother paths in noisy terrain.

Read this as: build a velocity vector $v$ by blending the previous velocity with the current gradient. The parameter $\beta$ controls how much momentum — how much to trust past directions. Momentum helps cross plateaus and damps oscillation in narrow valleys.

**Mini-example:** $\beta = 0.9$, gradient consistently points right at 1.0. Velocity builds: $v_1 = 0.9 \cdot 0 + 0.1(1) = 0.1$, $v_2 = 0.9(0.1) + 0.1(1) = 0.19$, $v_3 = 0.271$, $v_4 = 0.344$. By step 10, $v \approx 1.0$ — you're moving at full speed.

| Symbol | Meaning |
|---|---|
| $v_t$ | velocity (exponential moving average of gradients) |
| $\beta$ | momentum coefficient (typical: 0.9 or 0.99) |
| $\alpha$ | learning rate |

### Adam (Adaptive Moment Estimation)

Adam combines momentum with per-parameter adaptive learning rates:

$$m_{t+1} = \beta_1 m_t + (1 - \beta_1)\nabla L(\theta_t)$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$v_{t+1} = \beta_2 v_t + (1 - \beta_2)(\nabla L(\theta_t))^2$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$\hat{m} = \frac{m_{t+1}}{1 - \beta_1^t}, \quad \hat{v} = \frac{v_{t+1}}{1 - \beta_2^t}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Adam keeps two running notebooks about every parameter. Notebook one (m) tracks the
    average direction the gradient has been pointing — like momentum. Notebook two (v)
    tracks how large the gradients usually are, by squaring each one before averaging.
    A parameter that always gets huge gradients will have a large v; one that gets tiny
    gradients will have a small v. The bias-corrected versions (m-hat, v-hat) are needed
    because both notebooks start at zero on step one, so early estimates are too small —
    dividing by (1 - β^t) inflates them back to their true expected value. Think of it
    like adjusting a poll whose early respondents were all from the same town — you
    reweight so the average reflects the real population, not the skewed early sample.

$$\theta_{t+1} = \theta_t - \alpha \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}$$

The first moment $m_t$ is the mean gradient (momentum). The second moment $v_t$ is the uncentered variance — it captures how large gradients typically are for each parameter. Dividing by $\sqrt{\hat{v}}$ normalizes each parameter's step by its historical gradient magnitude.

| Symbol | Meaning |
|---|---|
| $\beta_1$ | momentum decay (default 0.9) |
| $\beta_2$ | variance decay (default 0.999) |
| $\epsilon$ | small constant to prevent division by zero |
| $\hat{m}, \hat{v}$ | bias-corrected estimates |

**Mini-example:** A parameter with consistently small gradients (near 0.01) gets normalized by a small $\sqrt{\hat{v}}$ as well — the ratio remains reasonable. A parameter with gradient 100 gets normalized by ~100. Adam adapts.

???+ eli5 "🧸 Explain Like I'm 5"
    Adam is like having a smart walking stick that adjusts itself. If the slope under your left foot is always steep and under your right foot always gentle, a normal person would stumble. Adam gives each foot its own step size — left foot takes tiny steps when it's steep, right foot takes normal steps. Plus it remembers which way it was going (the momentum part). Put together, Adam walks smoothly over any terrain.

### AdamW: Decoupled Weight Decay

AdamW separates weight decay from the gradient update. In standard Adam, L2 regularization is added to the loss, then differentiated — which interacts with the adaptive learning rates and makes weight decay dependent on the gradient history. AdamW applies weight decay directly to the parameters:

$$\theta_{t+1} = \theta_t - \alpha \left(\frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon} + \lambda \theta_t\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    In standard Adam, when you want weights to stay small (weight decay), you add a
    penalty to the loss before computing gradients. The problem is that Adam then adapts
    that penalty using its own scaling — weights with small gradients get an outsized
    penalty, and weights with large gradients get an undersized one. AdamW fixes this
    by adding the shrinkage step separately, after Adam has done its regular update. The
    lambda times theta term just says "after each step, pull every weight slightly back
    toward zero by a fixed fraction." That fraction is always lambda, never multiplied
    by Adam's adaptive scales. Think of it as a restaurant bill where the service charge
    is a fixed flat fee — not a percentage of food that changes with what you ordered.
    Decoupling the two makes weight decay predictable and tuning simpler.

where $\lambda$ is the weight decay coefficient. This improves generalization and makes hyperparameter tuning simpler — $\lambda$ and $\alpha$ are decoupled.

### Convex vs. Non-Convex Optimization

**Convex landscapes** have one global minimum. Any local minimum is the global minimum. Gradient descent with a suitable learning rate converges to it. Examples: linear regression, logistic regression, SVMs (with convex losses).

**Non-convex landscapes** have multiple local minima, saddle points, and plateaus. Deep learning loss surfaces are highly non-convex. Convergence guarantees are weaker — we settle for "good enough" minima.

```mermaid
graph LR
    subgraph "Convex"
        A["One bowl<br/>Any descent → global min"]
    end
    subgraph "Non-Convex"
        B["Multiple bowls + ridges<br/>Saddles + plateaus"]
    end
    A --> C["Closed-form or guaranteed GD"]
    B --> D["Heuristics: momentum,<br/>scheduling, annealing"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Saddle points are particularly problematic in high dimensions. The gradient is near zero, but the curvature goes up in some directions and down in others. Gradient methods stall because they lack curvature information. Second-order methods (Newton, K-FAC) handle this but are computationally prohibitive.

### Convergence Analysis

For convex $L$ with $L$-smooth gradients (i.e., $\|\nabla L(x) - \nabla L(y)\| \leq L\|x - y\|$), gradient descent with $\alpha \leq 1/L$ converges at rate $O(1/k)$ for function value, and $O(1/k^2)$ with Nesterov acceleration.

For strongly convex functions (curvature bounded below by $\mu > 0$), convergence is **linear**: $O(\rho^k)$ for $\rho < 1$.

For non-convex, GD with appropriate schedule converges to a stationary point ($\nabla L \approx 0$) — not necessarily a minimum.

### Learning Rate Scheduling

- **Step decay:** Reduce LR by a factor every $k$ epochs. Simple, effective.
- **Cosine annealing:** $LR(t) = LR_{\min} + \frac{1}{2}(LR_{\max} - LR_{\min})(1 + \cos(\pi t/T))$
- **Warmup:** Linear increase from 0 to target LR — prevents early instability (especially for transformers).
- **Cyclical:** Periodically varies LR — helps escape local minima.

## Key Equations

1. **Gradient Descent Update** — moving parameters opposite the gradient:

$$\theta \leftarrow \theta - \alpha \nabla L(\theta)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.

2. **SGD with Momentum** — smoothing updates with velocity:

$$v \leftarrow \beta v + (1 - \beta)\nabla L(\theta), \quad \theta \leftarrow \theta - \alpha v$$

3. **Adam Update** — per-parameter adaptive learning rate with momentum:

$$m_{t+1} = \beta_1 m_t + (1 - \beta_1)g_t, \quad v_{t+1} = \beta_2 v_t + (1 - \beta_2)g_t^2$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$\theta_{t+1} = \theta_t - \alpha \frac{m_{t+1}/(1 - \beta_1^{t+1})}{\sqrt{v_{t+1}/(1 - \beta_2^{t+1})} + \epsilon}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine each weight in the network as a different road. Some roads are very hilly
    (large gradient swings every step); others are nearly flat (tiny gradient). With
    plain gradient descent you drive the same speed everywhere. Adam gives each road its
    own speed limit: the first line tracks your average direction (m, like momentum);
    the second line tracks how rough the road usually is by averaging the squared gradient
    (v). When you actually move (third line), you divide your intended step by the typical
    road roughness — steep, bumpy roads get small steps; smooth, flat roads get bigger
    steps. The division by (1 - β^t) at the front is an early-step correction, because
    both m and v start at zero and need a few steps to warm up to their true averages.

4. **Convergence Rate (Convex, L-smooth)** — how fast GD improves:

$$L(\theta_k) - L(\theta^*) \leq \frac{L\|\theta_0 - \theta^*\|^2}{2k}$$

???+ eli5 "🧸 Explain Like I'm 5"
    This equation is a guarantee card: after k steps of gradient descent on a well-behaved
    hill, your loss can be at most this much worse than the best possible loss. The gap
    shrinks as k grows — doubling the steps halves the gap, because of the 1 over 2k on
    the right. The numerator captures how bad your starting position was (distance squared
    to the best point, times how steep the hill can get). A gentle, smooth hill (small L)
    gives a tight guarantee; a steep, twisty hill (large L) gives a looser one. The
    formula says nothing about speed of individual steps — just about how small the total
    error can be made after k steps total. In practice, non-convex networks don't satisfy
    these conditions, but the O(1/k) intuition still guides choices like how many training
    iterations to run and when diminishing returns kick in.

   For $L$-smooth convex functions, GD reaches $\epsilon$ accuracy in $O(1/\epsilon)$ steps.

## Code Implementation

```python
import numpy as np
import matplotlib.pyplot as plt

# --- Optimization on a Simple 2D Function ---

def rosenbrock(x, y):
    """Rosenbrock banana function — non-convex, narrow valley."""
    return (1 - x)**2 + 100 * (y - x**2)**2

def rosenbrock_grad(x, y):
    dx = -2 * (1 - x) - 400 * x * (y - x**2)
    dy = 200 * (y - x**2)
    return np.array([dx, dy])

# --- Optimizers ---

class Optimizer:
    def __init__(self, lr=0.001):
        self.lr = lr
        self.t = 0

    def step(self, params, grads):
        raise NotImplementedError

class SGD(Optimizer):
    def step(self, params, grads):
        return params - self.lr * grads

class SGDMomentum(Optimizer):
    def __init__(self, lr=0.001, beta=0.9):
        super().__init__(lr)
        self.beta = beta
        self.v = None

    def step(self, params, grads):
        if self.v is None:
            self.v = np.zeros_like(params)
        self.v = self.beta * self.v + (1 - self.beta) * grads
        return params - self.lr * self.v

class Adam(Optimizer):
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None

    def step(self, params, grads):
        if self.m is None:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grads
        self.v = self.beta2 * self.v + (1 - self.beta2) * grads**2
        m_hat = self.m / (1 - self.beta1**self.t)
        v_hat = self.v / (1 - self.beta2**self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

# --- Training Loop ---
def train_2d(opt_class, lr, n_steps=1000, label=""):
    opt = opt_class(lr=lr)
    params = np.array([-1.5, 1.5])  # start point
    history = [params.copy()]

    for _ in range(n_steps):
        grads = rosenbrock_grad(params[0], params[1])
        params = opt.step(params, grads)
        history.append(params.copy())

    history = np.array(history)
    return history

# Compare optimizers
histories = {
    "SGD (lr=0.001)": train_2d(SGD, 0.001),
    "SGD (lr=0.01)": train_2d(SGD, 0.01),
    "Momentum (lr=0.001, β=0.9)": train_2d(lambda lr: SGDMomentum(lr, beta=0.9), 0.001),
    "Adam (lr=0.01)": train_2d(lambda lr: Adam(lr, beta1=0.9, beta2=0.999), 0.01),
}

for name, hist in histories.items():
    final_loss = rosenbrock(hist[-1, 0], hist[-1, 1])
    print(f"{name}: final pos={hist[-1]}, loss={final_loss:.4e}")

# --- PyTorch-Style Optimizers ---
"""
# In practice:
import torch
import torch.nn as nn

model = nn.Linear(10, 2)
x = torch.randn(32, 10)
y = torch.randn(32, 2)

# SGD
opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

# Adam
opt = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999))

# AdamW
opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

# Learning rate scheduler
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)

for epoch in range(100):
    opt.zero_grad()
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    opt.step()
    scheduler.step()
"""

# --- Learning Rate Schedules ---
def cosine_annealing(t, T, lr_max=0.01, lr_min=0.00001):
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos(np.pi * t / T))

def step_decay(t, drop_every=30, factor=0.1, lr_init=0.01):
    return lr_init * (factor ** (t // drop_every))

def warmup(t, warmup_steps=10, target_lr=0.01):
    return min(t / max(warmup_steps, 1), 1.0) * target_lr

# --- From Scratch: Full-Batch vs. Mini-Batch ---
np.random.seed(42)
X = np.random.randn(1000, 10)
w_true = np.random.randn(10)
y = X @ w_true + 0.1 * np.random.randn(1000)

def mse_loss(w, X, y):
    residual = X @ w - y
    return 0.5 * np.mean(residual**2)

def mse_grad(w, X, y):
    residual = X @ w - y
    return (X.T @ residual) / len(y)

w = np.zeros(10)
lr = 0.1
n_epochs = 100
batch_size = 32

for epoch in range(n_epochs):
    # Shuffle
    idx = np.random.permutation(len(X))
    X_shuffled, y_shuffled = X[idx], y[idx]

    for i in range(0, len(X), batch_size):
        X_batch = X_shuffled[i:i+batch_size]
        y_batch = y_shuffled[i:i+batch_size]
        grads = mse_grad(w, X_batch, y_batch)
        w = w - lr * grads

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: loss = {mse_loss(w, X, y):.6f}")
```

## Interview Angle

!!! info "What Interviewers Want"
    - **Trade-off fluency:** "Compare SGD, Momentum, Adam, and AdamW. When do you pick each?" Lead with the problem each solves: noise (SGD), oscillation (momentum), per-param scaling (Adam), decoupled decay (AdamW).
    - **Convergence intuition:** "Your loss curve plateaus. Diagnostics?" Possible causes: learning rate too small, saddle point (not a true minimum), saturated region of activation functions, gradient vanishing through deep layers.
    - **Hyperparameter tuning:** "How do you set the learning rate?" Range test (LR finder) + cosine annealing + warmup for transformers.

**Common question phrasings:**

- "Walk me through the differences between gradient descent variants."
- "Your model trains but the loss oscillates wildly. What do you change?"
- "Why does Adam require less LR tuning than SGD?"

## Common Follow-Up Questions

- **Q: Does momentum guarantee faster convergence?**
  A: Not always. In steep narrow valleys, momentum can overshoot and oscillate more. Nesterov momentum (look ahead before stepping) helps. For simple convex problems, momentum's benefit is marginal.

- **Q: Why does Adam sometimes generalize worse than SGD?**
  A: Adam normalizes each parameter's gradient by its running variance. Parameters with consistently small gradients get boosted step sizes, which can lead to sharp minima with poor generalization. AdamW and AMSGrad address this.

- **Q: What is the relationship between batch size and learning rate?**
  A: Larger batches give less noisy gradients, so you can use larger LRs. The linear scaling rule: double batch size → double LR. But beyond a certain batch size (typically ~2048), returns diminish and generalization can suffer.

- **Q: How does the loss landscape change with normalization layers?**
  A: BatchNorm and LayerNorm smooth the loss landscape, making optimization significantly easier. This is why modern deep networks can train with much larger LRs than older architectures.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Using the same learning rate for all parameters without per-layer tuning. Embedding layers often need higher LRs; attention layers need lower. Use different parameter groups.
    - **Mistake:** Not using weight decay with Adam — standard Adam couples weight decay with the adaptive LR. Use AdamW for decoupled weight decay.
    - **Mistake:** Setting the learning rate too high. The loss diverges to NaN. Too low: the loss barely moves. Use a learning rate finder to sweep orders of magnitude.
    - **Mistake:** Confusing weight decay with L2 regularization in Adam. They're identical for SGD but differ for adaptive methods. AdamW applies weight decay *after* the parameter update, not in the gradient.
    - **Mistake:** Thinking more iterations always improve the loss. For SGD, the gradient noise means the loss oscillates around the minimum — use LR decay or averaging (Polyak-Ruppert) to converge.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"optimization-methods","label":"Optimization Methods","url":"./"},"next":[{"id":"computational-graphs","label":"Computational Graphs","url":"./computational-graphs.md"}],"prereqs":[{"id":"derivatives-gradients","label":"Derivatives &amp; Gradients","url":"./derivatives-gradients.md","desc":"Chain rule and gradient computation"},{"id":"multivariable-calculus","label":"Multivariable Calculus","url":"./multivariable-calculus.md","desc":"Partial derivatives and gradients"}],"related":[{"id":"sgd-variants","label":"SGD Variants","url":"../../deep-learning/optimization/sgd-variants.md","desc":"Deep learning optimizers"},{"id":"numerical-stability","label":"Numerical Stability","url":"./numerical-stability.md","desc":"Gradient explosion and NaN"},{"id":"hyperparameter-tuning","label":"Hyperparameter Tuning","url":"../../ml-fundamentals/hyperparameter-tuning.md","desc":"LR schedules and optimizers"}]}'></div>

## References

- Robbins, H. & Monro, S. (1951). *A Stochastic Approximation Method*. (Original SGD paper.)
- Kingma, D. & Ba, J. (2014). *Adam: A Method for Stochastic Optimization.*
- Loshchilov, I. & Hutter, F. (2017). *Decoupled Weight Decay Regularization.* (AdamW.)
- Smith, L. N. (2017). *Cyclical Learning Rates for Training Neural Networks.*
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. Chapter 8.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key advantage of mini-batch SGD over full-batch GD and pure SGD?", "options": ["Mini-batch is always faster than full-batch and pure SGD", "Mini-batch balances gradient noise and computational efficiency — enough signal for stable updates, enough noise to escape poor local minima", "Mini-batch guarantees convex convergence rates", "Mini-batch requires no learning rate tuning"], "correct": 1, "explanation": "Full-batch is deterministic but slow; pure SGD is noisy but fast. Mini-batch (typically 32-512) gives a good gradient signal per step while adding enough noise to help generalization and escape sharp minima. It is the practical workhorse for deep learning."}, {"question": "Why does Adam require less learning rate tuning than SGD?", "options": ["Adam has a built-in learning rate finder", "Adam normalizes per-parameter updates by running variance estimates, making it more robust to different gradient scales across parameters", "Adam uses second-order derivatives which adapt naturally", "Adam automatically decays the learning rate"], "correct": 1, "explanation": "Adam maintains per-parameter adaptive learning rates via running estimates of gradient mean (m) and uncentered variance (v). Each parameter&#39;s step is normalized by sqrt(v), so a parameter with consistently large gradients gets smaller relative steps. This makes Adam more robust to LR choice across different architectures."}, {"question": "What is a key difference between Adam and AdamW?", "options": ["AdamW is simply Adam with a larger default learning rate", "AdamW decouples weight decay from the gradient-based adaptive updates, improving generalization", "AdamW removes momentum from Adam", "AdamW uses only the first moment, not the second"], "correct": 1, "explanation": "In standard Adam, L2 regularization is added to the loss before differentiation, coupling weight decay with the adaptive learning rates. AdamW applies weight decay directly to parameters after the update: theta -= lr * (adam_update + weight_decay * theta). This decoupling improves generalization and simplifies hyperparameter tuning."}, {"question": "What convergence rate does gradient descent achieve for L-smooth convex functions?", "options": ["O(1/k) — inverse linear in iterations", "O(1/sqrt(k))", "O(1/k^2) with Nesterov acceleration", "Both a and c are correct depending on variant"], "correct": 3, "explanation": "For L-smooth convex functions, standard gradient descent achieves O(1/k) convergence. With Nesterov acceleration (NAG), this improves to O(1/k^2). For strongly convex functions, convergence is linear: O(rho^k)."}, {"question": "Why are saddle points particularly problematic for gradient descent in high dimensions?", "options": ["Saddle points have zero gradient but positive curvature in all directions", "Saddles have near-zero gradients while having both positive and negative curvature directions — gradient methods stall because they lack curvature information", "Saddle points are rare in low dimensions but common in high-D loss landscapes", "Both b and c", "All of the above"], "correct": 3, "explanation": "In high dimensions, nearly all critical points are saddle points (the fraction of local minima decreases exponentially with dimension). At a saddle, the gradient is near zero, so GD stalls. Second-order methods (Newton, K-FAC) use curvature information to escape, but are too expensive for large models. Momentum helps by accumulating gradient through the flat region."}]'></div>

<div class="flashcard-deck" data-deck-id="optimization-methods" data-cards='[
  {"front": "What is the difference between full-batch GD, SGD, and mini-batch SGD?", "back": "Full-batch: gradient over all data (stable, slow). SGD: gradient over 1 sample (noisy, fast). Mini-batch: gradient over 32-512 samples (balanced, practical default)."},
  {"front": "How does momentum improve gradient descent?", "back": "Momentum accumulates past gradients as velocity: v = beta*v + (1-beta)*g. This smooths updates, damps oscillations in narrow valleys, and helps cross plateaus."},
  {"front": "What problem does Adam solve that SGD+momentum does not?", "back": "Adam adds per-parameter adaptive learning rates via running variance estimates. Parameters with small gradients get boosted steps; parameters with large gradients get damped steps. No more manual per-param LR tuning."},
  {"front": "What is the key innovation in AdamW?", "back": "AdamW decouples weight decay from the adaptive gradient update. In Adam, L2 reg is coupled; in AdamW, weight decay is applied directly to parameters. This improves generalization and simplifies tuning."},
  {"front": "Why are saddle points problematic for high-dimensional optimization?", "back": "In high D, most critical points are saddles (not minima). Gradient is near-zero but curvature goes both up and down. First-order GD stalls. Second-order methods help but are expensive."},
  {"front": "What is the convergence rate of GD for convex L-smooth functions?", "back": "O(1/k) for standard GD, O(1/k^2) with Nesterov acceleration. For strongly convex: linear O(rho^k). For non-convex: guaranteed convergence to stationary point only."},
  {"front": "How should you adjust learning rate with batch size?", "back": "Linear scaling rule: double batch size = double LR. But beyond ~2048 batch size, returns diminish and generalization may suffer. Use LR warmup for large batches."}
]'></div>

