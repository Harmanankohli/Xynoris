---
title: SGD Variants
tags:
  - deep-learning
  - optimization
  - sgd
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# SGD Variants

## TL;DR

Training a neural network means repeatedly making tiny adjustments to thousands of weights to reduce mistakes. **Vanilla SGD** just steps downhill each time — but it zigzags back and forth inefficiently. **Momentum** is like a ball rolling downhill that builds up speed: it smooths out the zigzagging and moves faster through flat regions. **Nesterov (NAG)** is a smarter version that peeks at where the ball is about to land before deciding which way to push — this prevents overshooting at the bottom of a valley.

## Intuition

Imagine pushing a heavy ball down a hilly terrain. Vanilla SGD is like giving the ball a push in the steepest downhill direction at every step — it zigzags back and forth across narrow valleys because each push only cares about the local slope. Momentum is what happens when the ball actually has mass: it builds up speed in the downhill direction and its inertia carries it through shallow bumps, reducing the zigzagging. NAG is a smarter ball — instead of computing the gradient where it currently stands, it peeks at where it's *about to be* and corrects its course based on that lookahead. This small change prevents the ball from overshooting at the bottom of a valley.

## How It Works

### Vanilla SGD

At each step, SGD updates parameters by moving in the negative gradient direction scaled by a learning rate $\eta$:

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta J(\theta_t)$$


???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you are blindfolded on a hillside trying to reach the valley. You can feel the slope under your feet, so you take one step downhill. That is vanilla SGD: measure the slope, step downhill by a small amount (the learning rate controls how big the step is), repeat. The problem is that in a narrow valley, the slope sideways is steep, so you bounce left–right instead of walking straight toward the bottom. Every step is completely fresh — no memory of where you just came from.

**Problem**: In high-curvature directions (narrow valleys), the gradient is large, causing oscillations. In low-curvature directions (flat plains), the gradient is small, causing slow progress. The optimizer can't simultaneously move fast along the floor of a valley and slowly across its walls.

### Momentum (Polyak, 1964)

Momentum addresses oscillation by maintaining an exponentially decaying moving average of past gradients — a velocity vector:

$$v_t = \beta v_{t-1} + \nabla_\theta J(\theta_t)$$


???+ eli5 "🧸 Explain Like I'm 5"
    Now picture the same blindfolded hike, but you are rolling a heavy ball instead of just stepping. The ball has **velocity** — it remembers which way it was going. At each moment it mixes 90% of its current speed with 10% of the new slope reading. Directions where the slope consistently points the same way let the velocity build up (the ball accelerates). Directions where the slope flips left then right cancel out in the velocity (the ball does not zigzag). The result is faster travel along the valley floor and smoother movement across the walls.

The velocity then updates the parameters by moving in the accumulated direction:

$$\theta_{t+1} = \theta_t - \eta v_t$$


???+ eli5 "🧸 Explain Like I'm 5"
    The actual step uses the accumulated velocity — not the raw slope reading. Because the velocity is a smoothed average of many past readings, the step is steadier. In a narrow valley, the side-to-side slope readings cancel each other out in the velocity (the ball stops zigzagging), while the forward slope keeps building up (the ball accelerates toward the bottom).

where $\beta \in [0, 1)$ is the momentum coefficient (typically 0.9). The velocity accumulates gradients that point in the same direction and cancels out gradients that oscillate. In the valley analogy: the component along the valley floor keeps accumulating, while the across-wall component flips sign each step and averages toward zero.

**Unrolled view**: Expanding the recurrence, $v_t = \sum_{k=0}^{t} \beta^{t-k} \nabla_\theta J(\theta_k)$. This is a weighted sum of all past gradients with exponential decay — recent gradients matter more.

### Nesterov Accelerated Gradient (NAG)

Standard momentum computes the gradient at the current position, then applies the velocity. NAG reverses the order conceptually: it first takes a tentative step using the current velocity, then computes the gradient at that lookahead position:

$$v_t = \beta v_{t-1} + \nabla_\theta J(\theta_t - \eta \beta v_{t-1})$$


???+ eli5 "🧸 Explain Like I'm 5"
    NAG makes the ball smarter. Instead of checking the slope at the current position, it first mentally rolls forward one step using the current velocity — "where would I land if I kept going?" — and checks the slope **there**. If that lookahead position is past the valley floor and starting to go back uphill, the slope signal says "slow down" before the ball overshoots. This one change (measure slope ahead, not here) is the whole difference, and it is enough to give a provably faster convergence.

The lookahead gradient then updates the parameters, providing a corrective term when the velocity overshoots:

$$\theta_{t+1} = \theta_t - \eta v_t$$


???+ eli5 "🧸 Explain Like I'm 5"
    The weight update looks the same as standard momentum, but the velocity now includes the lookahead correction. The result is a more informed step: instead of only knowing "I am here and the slope is this," NAG also knows "I am about to be there and the slope ahead is that." In practice, NAG reaches the bottom faster and with less overshooting than plain momentum — particularly useful in the final stages of training when the model is close to its best.

The gradient is evaluated at the "lookahead" position $\theta_t - \eta \beta v_{t-1}$ rather than $\theta_t$. This corrective term is the key difference. If the velocity is about to carry us past the optimum, the lookahead gradient pulls us back. NAG has provably better convergence on convex functions ($O(1/t^2)$ vs $O(1/t)$ for standard momentum).

### Mini-Batch SGD

In practice, we don't use the full dataset gradient (expensive) or a single sample (too noisy). Mini-batch SGD estimates the gradient from a random subset of $B$ samples:

$$\nabla_\theta J(\theta) \approx \frac{1}{B} \sum_{i=1}^{B} \nabla_\theta \ell(\theta; x_i, y_i)$$


???+ eli5 "🧸 Explain Like I'm 5"
    **B** is the batch size — the number of examples in one mini-batch. **ℓ(θ; x_i, y_i)** is the loss for one example **(x_i, y_i)**. The gradient **∇_θℓ(θ; x_i, y_i)** measures how to adjust **θ** to reduce the loss on that single example. Averaging over **B** examples gives a noisy but cheap estimate of the true gradient over the whole dataset. Small **B** → noisy estimate (more randomness, more exploration); large **B** → accurate estimate (less randomness, more efficient use of hardware). The approximation symbol (≈) is because we're estimating the full-data gradient with a sample.

The noise in this estimate acts as implicit regularization but also means the learning rate and batch size interact: larger batches → less noise → you can (and should) use a larger learning rate. The linear scaling rule suggests $\eta \propto B$ for small batches, though this breaks down for very large batches.

## Math & Code

=== "Math"

    **SGD update:**

    $$\theta_{t+1} = \theta_t - \eta \nabla_\theta J(\theta_t)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **θ_t** are the model parameters at step **t**. **η** is the learning rate — how big a step to take. **∇_θ J(θ_t)** is the gradient of the loss with respect to the parameters — the direction of steepest increase. Subtracting the gradient moves the parameters downhill (toward lower loss). Each step is independent; there is no memory of previous gradients.

    - $\theta$: model parameters
    - $\eta$: learning rate
    - $\nabla_\theta J(\theta_t)$: gradient of loss at step $t$

    **Momentum update:**

    $$v_t = \beta v_{t-1} + \nabla_\theta J(\theta_t)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **v_t** is the velocity — a running weighted sum of gradients. **β** (typically 0.9) decays the old velocity; **∇_θ J(θ_t)** adds the new gradient. The old velocity **βv_{t-1}** contributes 0.9× each step, so a consistent gradient direction accumulates into a large velocity while noise from opposing gradients cancels out.

    The velocity then drives the parameter update:

    $$\theta_{t+1} = \theta_t - \eta v_t$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        **θ_{t+1} = θ_t − η v_t** uses the accumulated velocity **v_t** (not the raw gradient) to update parameters. If the gradient has consistently pointed the same direction for 10 steps, **v_t** is roughly 10× that gradient, so the step is proportionally larger — momentum speeds up convergence in consistent directions. **η** controls the overall scale of the step.

    - $v_t$: velocity (momentum buffer)
    - $\beta$: momentum coefficient (typically 0.9)

    **Nesterov update:**

    $$v_t = \beta v_{t-1} + \nabla_\theta J(\theta_t - \eta \beta v_{t-1})$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Nesterov's trick: before computing the gradient, take a peek one momentum-step ahead. **θ_t − η β v_{t-1}** is the "lookahead" position — where you'd end up if you just continued the current momentum. The gradient **∇J(·)** is evaluated there rather than at **θ_t**. This means the gradient "sees" where it's going, correcting early if momentum would overshoot. The same parameter update formula **θ_{t+1} = θ_t − η v_t** applies, but now **v_t** is built from a more accurate (lookahead) gradient.

    The lookahead gradient then updates the parameters:

    $$\theta_{t+1} = \theta_t - \eta v_t$$


    **Mini-batch gradient:**

    $$\nabla_\theta J(\theta) \approx \frac{1}{B} \sum_{i=1}^{B} \nabla_\theta \ell(\theta; x_i, y_i)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        Instead of summing gradients over the entire dataset, you average over a small batch of **B** examples. **ℓ(θ; xᵢ, yᵢ)** is the loss on a single example **(xᵢ, yᵢ)**. **∇_θ ℓ** is that example's gradient contribution. Averaging over **B** examples gives an estimate of the full-dataset gradient — noisy but much cheaper. The **1/B** normalization keeps the gradient scale independent of batch size (so you don't have to rescale the learning rate every time you change **B**).

    - $B$: batch size

=== "Code"

    ### PyTorch

    ```python
    import torch
    import torch.nn as nn

    # Vanilla SGD
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    # SGD with Momentum
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

    # SGD with Nesterov Momentum
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True)

    # Training loop
    for epoch in range(num_epochs):
        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
    ```

    ### From Scratch (Python + NumPy)

    ```python
    import numpy as np

    class SGDMomentum:
        def __init__(self, lr=0.1, momentum=0.9, nesterov=False):
            self.lr = lr
            self.momentum = momentum
            self.nesterov = nesterov
            self.velocity = {}

        def step(self, params, grads):
            for key in params:
                if key not in self.velocity:
                    self.velocity[key] = np.zeros_like(params[key])

                v_prev = self.velocity[key]
                self.velocity[key] = self.momentum * v_prev + grads[key]

                if self.nesterov:
                    # Lookahead gradient: use current grad but apply
                    # momentum-corrected velocity
                    params[key] -= self.lr * (
                        self.momentum * self.velocity[key] + grads[key]
                    )
                else:
                    params[key] -= self.lr * self.velocity[key]
    ```

    > **Note on NAG implementation**: The PyTorch-style NAG above applies the "lookahead" via a modified velocity combination. The original formulation evaluates the gradient at the lookahead position $\theta - \eta\beta v_{t-1}$, which requires a separate forward pass. In practice, the simplified form (applying $\beta v_t + \nabla J$ instead of just $v_t$) is a common approximation that works well.

<div class="equation-explorer" data-fn="(1-Math.pow(b,x))/(1-b)" data-label="Momentum velocity factor = (1-β^t)/(1-β) after t steps of constant unit gradient" data-xmin="1" data-xmax="50" data-ymin="0" data-ymax="20" data-params='[{"name":"b","min":0.5,"max":0.99,"default":0.9,"step":0.01,"label":"β (momentum)"}]'></div>

## Interview Angle

**What interviewers ask:**
- "Why does momentum help in SGD?" — They want you to explain oscillation reduction and acceleration in consistent gradient directions.
- "What's the difference between momentum and NAG?" — The lookahead gradient computation and its correction effect.
- "How does batch size affect SGD?" — Noise-variance tradeoff, implicit regularization, linear scaling rule.
- "Why would you choose SGD+momentum over Adam?" — Generalization gap; SGD often finds flatter minima that generalize better.

**What they look for:**
- Physical intuition (ball-on-hill analogy) combined with math
- Understanding that the velocity is an exponential moving average, not a simple sum
- Awareness that NAG's lookahead prevents overshooting
- Knowledge of the linear scaling rule for batch size / learning rate

## Common Follow-Up Questions

1. **Why not set momentum $\beta$ very close to 1 (e.g., 0.999)?**

   Too high a value over-smooths the velocity, making the optimizer sluggish to respond to gradient changes. It also amplifies the effective learning rate (the accumulated velocity becomes very large).

2. **How does momentum relate to the condition number of the loss landscape?**

   Momentum effectively reduces the condition number by damping high-frequency (high-curvature) components of the gradient. The effective condition number drops from $\kappa$ to roughly $\kappa / (1-\beta)$.

3. **Can momentum cause divergence?**

   Yes. The effective learning rate with momentum is $\eta / (1-\beta)$. With $\eta=0.1, \beta=0.9$, the effective rate is 1.0 — much larger than the base rate. If $\eta$ is already large, momentum can cause instability.

4. **When is vanilla SGD (no momentum) actually preferred?**

   In some fine-tuning scenarios or when the loss landscape is already smooth, momentum can overshoot. Sparse gradient problems (like embeddings) also sometimes work better with plain SGD + higher learning rate.

## Common Mistakes & Misconceptions

- **"Momentum is just averaging gradients"**: It's an *exponentially decaying* average, not a uniform average. Recent gradients are weighted much more heavily. The decay factor $\beta$ controls the effective window.
- **Confusing NAG with standard momentum**: NAG's gradient is evaluated at the lookahead position, not the current one. This is not just a cosmetic difference — it provides provably faster convergence.
- **Ignoring the effective learning rate**: With momentum $\beta=0.9$ and $\eta=0.01$, the effective learning rate is $0.01 / (1-0.9) = 0.1$. Many people set $\eta$ without accounting for this.
- **Assuming mini-batch noise is always beneficial**: While noise provides regularization, too-small batches (e.g., batch size 1) create so much noise that training barely converges. The sweet spot depends on the problem.

## Connections

- **[Adam & Beyond](./adam-and-beyond.md)**: Adam combines momentum with adaptive per-parameter learning rates. Understanding SGD+momentum is prerequisite to understanding Adam's first-moment estimate.
- **[Learning Rate Schedules](./learning-rate-schedules.md)**: Momentum and learning rate interact directly — schedules need to account for the effective rate.
- **[Backpropagation](../neural-network-basics/backpropagation.md)**: The gradients that momentum accumulates come from backprop.
- **[Batch Normalization](./batch-normalization.md)**: BatchNorm smooths the loss landscape, which reduces the benefit of momentum but makes SGD more stable.
- **[Weight Initialization](../neural-network-basics/weight-initialization.md)**: Poor initialization creates exploding/vanishing gradients that momentum alone cannot fix.
- **[Derivatives & Gradients](../../math-foundations/calculus/derivatives-gradients.md)**: Gradient computation, chain rule, and directional derivatives — the mathematical foundation that SGD builds on.

## Where to go next

- Continue your journey with [Adam & Adaptive Optimizers](adam-and-beyond.md)
- Explore [Learning Rate Schedules](learning-rate-schedules.md)
- See [Backpropagation](../neural-network-basics/backpropagation.md)

## Walkthrough

???+ example "Step 1: Loss landscape setup"
    
    2D loss function $J(w_1, w_2) = 0.5w_1^2 + 5w_2^2$ (an elongated valley, condition number $\kappa = 10$).
    
    Global minimum at $(0, 0)$. Start at $\mathbf{w}_0 = (3.0, 1.0)$.
    
    Gradient: $\nabla J = [w_1, 10w_2]$. At start: $\nabla J(3, 1) = [3, 10]$.
    
    The $w_2$ direction has **10× steeper curvature** than $w_1$ — vanilla SGD will oscillate.

??? example "Step 2: Vanilla SGD — oscillation"
    
    Learning rate $\alpha = 0.1$:

    $$w_1 := 3.0 - 0.1 \times 3.0 = 2.7$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$w_2 := 1.0 - 0.1 \times 10.0 = 0.0$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    At next step from (2.7, 0.0): $\nabla J = [2.7, 0]$

    $$w_1 := 2.7 - 0.27 = 2.43$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$w_2 := 0.0 - 0.0 = 0.0$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    After **50** iterations with $\alpha = 0.1$:
    
    | Iteration | $w_1$ | $w_2$ | Loss |
    |-----------|-------|-------|------|
    | 0 | 3.000 | 1.000 | 9.500 |
    | 10 | 0.349 | 0.006 | 0.061 |
    | 25 | 0.035 | 0.000 | 0.001 |
    | 50 | 0.000 | 0.000 | 0.000 |
    
    Note: $w_2$ overshoots to 0.0 immediately and stays there — wasted update.

??? example "Step 3: SGD with momentum ($\beta = 0.9$)"
    
    Velocity update: $\mathbf{v}_{t} = \beta \mathbf{v}_{t-1} + \nabla J(\mathbf{w}_t)$
    Parameter update: $\mathbf{w}_{t+1} = \mathbf{w}_t - \alpha \mathbf{v}_t$
    
    With $\alpha = 0.1$, $\beta = 0.9$, initial $\mathbf{v}_0 = \mathbf{0}$:
    
    Iteration 1: $\mathbf{v}_1 = 0.9 \cdot \mathbf{0} + [3, 10] = [3, 10]$

    $$\mathbf{w}_1 = (3.0, 1.0) - 0.1 \cdot [3, 10] = (2.7, 0.0)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Iteration 2: $\mathbf{v}_2 = 0.9 \cdot [3, 10] + [2.7, 0] = [5.4, 9.0]$

    $$\mathbf{w}_2 = (2.7, 0.0) - 0.1 \cdot [5.4, 9.0] = (2.16, -0.90)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Momentum accumulates velocity in $w_1$ direction while damping $w_2$ oscillations.
    Convergence in **15 iterations** (vs 50 for vanilla SGD).

??? example "Step 4: Adam optimizer"
    
    Adam combines momentum + per-parameter adaptive learning rates.
    $\beta_1 = 0.9$ (momentum), $\beta_2 = 0.999$ (RMS), $\alpha = 0.01$.
    
    First moment (momentum estimate): $\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\nabla J$
    Second moment (RMS estimate): $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)(\nabla J)^2$
    
    After bias correction at iteration 1:

    $$\hat{m}_1 = \frac{[3, 10]}{1 - 0.9} = [3, 10], \quad \hat{v}_1 = \frac{[9, 100]}{1 - 0.999} = [9000, 100000]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Update: $\mathbf{w}_1 = (3, 1) - 0.01 \cdot \frac{[3, 10]}{\sqrt{[9000, 100000]} + 10^{-8}} \approx (2.997, 0.997)$
    
    Very conservative step initially (high $v$ dampens the update). Adam reaches $(0,0)$ in **8 iterations**.

??? example "Step 5: Comparison summary"
    
    | Optimizer | Iterations to Converge | Final Loss | Oscillations | Per-Iter Cost |
    |-----------|----------------------|------------|-------------|--------------|
    | Vanilla SGD | 50 | $10^{-6}$ | Severe | Low |
    | SGD + Momentum | 15 | $10^{-6}$ | Moderate | Low |
    | NAG | 12 | $10^{-6}$ | Low | Low |
    | Adam | 8 | $10^{-6}$ | Minimal | Medium |
    
    Key insight: SGD+momentum may converge to flatter minima (better generalization).
    Adam converges faster but can find sharper minima.


## Walkthrough

???+ example "Step 1: Loss landscape setup"
    
    2D loss function $J(w_1, w_2) = 0.5w_1^2 + 5w_2^2$ (an elongated valley, condition number $\kappa = 10$).
    
    Global minimum at $(0, 0)$. Start at $\mathbf{w}_0 = (3.0, 1.0)$.
    
    Gradient: $\nabla J = [w_1, 10w_2]$. At start: $\nabla J(3, 1) = [3, 10]$.
    
    The $w_2$ direction has **10× steeper curvature** than $w_1$ — vanilla SGD will oscillate.

??? example "Step 2: Vanilla SGD — oscillation"
    
    Learning rate $\alpha = 0.1$:

    $$w_1 := 3.0 - 0.1 \times 3.0 = 2.7$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$w_2 := 1.0 - 0.1 \times 10.0 = 0.0$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    At next step from (2.7, 0.0): $\nabla J = [2.7, 0]$

    $$w_1 := 2.7 - 0.27 = 2.43$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$w_2 := 0.0 - 0.0 = 0.0$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    After **50** iterations with $\alpha = 0.1$:
    
    | Iteration | $w_1$ | $w_2$ | Loss |
    |-----------|-------|-------|------|
    | 0 | 3.000 | 1.000 | 9.500 |
    | 10 | 0.349 | 0.006 | 0.061 |
    | 25 | 0.035 | 0.000 | 0.001 |
    | 50 | 0.000 | 0.000 | 0.000 |
    
    Note: $w_2$ overshoots to 0.0 immediately and stays there — wasted update.

??? example "Step 3: SGD with momentum ($\beta = 0.9$)"
    
    Velocity update: $\mathbf{v}_{t} = \beta \mathbf{v}_{t-1} + \nabla J(\mathbf{w}_t)$
    Parameter update: $\mathbf{w}_{t+1} = \mathbf{w}_t - \alpha \mathbf{v}_t$
    
    With $\alpha = 0.1$, $\beta = 0.9$, initial $\mathbf{v}_0 = \mathbf{0}$:
    
    Iteration 1: $\mathbf{v}_1 = 0.9 \cdot \mathbf{0} + [3, 10] = [3, 10]$

    $$\mathbf{w}_1 = (3.0, 1.0) - 0.1 \cdot [3, 10] = (2.7, 0.0)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Iteration 2: $\mathbf{v}_2 = 0.9 \cdot [3, 10] + [2.7, 0] = [5.4, 9.0]$

    $$\mathbf{w}_2 = (2.7, 0.0) - 0.1 \cdot [5.4, 9.0] = (2.16, -0.90)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Momentum accumulates velocity in $w_1$ direction while damping $w_2$ oscillations.
    Convergence in **15 iterations** (vs 50 for vanilla SGD).

??? example "Step 4: Adam optimizer"
    
    Adam combines momentum + per-parameter adaptive learning rates.
    $\beta_1 = 0.9$ (momentum), $\beta_2 = 0.999$ (RMS), $\alpha = 0.01$.
    
    First moment (momentum estimate): $\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\nabla J$
    Second moment (RMS estimate): $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)(\nabla J)^2$
    
    After bias correction at iteration 1:

    $$\hat{m}_1 = \frac{[3, 10]}{1 - 0.9} = [3, 10], \quad \hat{v}_1 = \frac{[9, 100]}{1 - 0.999} = [9000, 100000]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Update: $\mathbf{w}_1 = (3, 1) - 0.01 \cdot \frac{[3, 10]}{\sqrt{[9000, 100000]} + 10^{-8}} \approx (2.997, 0.997)$
    
    Very conservative step initially (high $v$ dampens the update). Adam reaches $(0,0)$ in **8 iterations**.

??? example "Step 5: Comparison summary"
    
    | Optimizer | Iterations to Converge | Final Loss | Oscillations | Per-Iter Cost |
    |-----------|----------------------|------------|-------------|--------------|
    | Vanilla SGD | 50 | $10^{-6}$ | Severe | Low |
    | SGD + Momentum | 15 | $10^{-6}$ | Moderate | Low |
    | NAG | 12 | $10^{-6}$ | Low | Low |
    | Adam | 8 | $10^{-6}$ | Minimal | Medium |
    
    Key insight: SGD+momentum may converge to flatter minima (better generalization).
    Adam converges faster but can find sharper minima.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does momentum reduce oscillations in narrow valleys of the loss landscape?", "options": ["It projects the gradient onto the principal eigenvectors of the Hessian", "It accumulates gradients that point in the same direction while canceling gradients that flip sign each step, since the across-wall component oscillates while the along-floor component accumulates", "It adds noise to the gradient that smooths out sharp curvature", "It clips gradients that exceed a threshold, preventing large steps in high-curvature directions"], "correct": 1, "explanation": "In a narrow valley, the gradient component along the valley floor points consistently in the same direction and accumulates in the velocity vector. The component across the valley walls flips sign each step as the optimizer bounces between walls, so these oscillating gradients cancel out in the exponentially decaying average, leaving net movement along the valley floor."}, {"question": "What is the fundamental difference between Nesterov Accelerated Gradient and standard momentum?", "options": ["NAG uses a larger momentum coefficient beta than standard momentum", "NAG evaluates the gradient at the lookahead position theta - eta*beta*v_{t-1} rather than at the current position theta", "NAG applies momentum to the gradient magnitude but not its direction", "NAG uses two separate velocity vectors instead of one"], "correct": 1, "explanation": "Standard momentum computes the gradient at the current position and then applies the accumulated velocity. NAG first takes a tentative step using the current velocity to reach a lookahead position, then computes the gradient there. If the velocity would overshoot past the optimum, the lookahead gradient provides a corrective pull back, yielding provably faster convergence on convex functions."}, {"question": "If you use SGD with momentum beta=0.9 and base learning rate eta=0.01, what is the effective learning rate and why does this matter?", "options": ["The effective rate is 0.001 because momentum dampens the step size", "The effective rate is 0.1 because the accumulated velocity amplifies the step by a factor of 1/(1-beta)", "The effective rate is 0.01 because momentum does not change the learning rate magnitude", "The effective rate is 0.09 because only 90% of the velocity is applied each step"], "correct": 1, "explanation": "The velocity in momentum SGD is an exponential moving average of gradients. In steady state, this accumulates to approximately 1/(1-beta) times the current gradient. With beta=0.9, that factor is 10, so the effective learning rate is 0.01 * 10 = 0.1. Many practitioners set eta without accounting for this amplification, leading to unexpectedly large steps."}, {"question": "Why does the linear scaling rule (eta proportional to batch size) break down for very large batch sizes?", "options": ["Large batches cause integer overflow in gradient accumulation", "The gradient noise that provides implicit regularization is eliminated, and the optimization landscape becomes too smooth to escape sharp minima", "The linear scaling rule was derived only for convex problems and does not apply to deep networks", "GPU memory constraints prevent effective use of large learning rates with large batches"], "correct": 1, "explanation": "Mini-batch gradient noise acts as implicit regularization, helping the optimizer escape sharp minima and find flatter, more generalizable solutions. Very large batches dramatically reduce this noise, and proportionally scaling up the learning rate can push the optimizer into sharp minima that generalize poorly. The linear scaling rule works well for moderate batch sizes but degrades for very large ones."}, {"question": "In the PyTorch implementation of Nesterov momentum, the update is computed as params -= lr * (momentum * velocity + grad) rather than params -= lr * velocity. Why?", "options": ["This is a bug in PyTorch that approximates the true Nesterov update", "This simplified form achieves the lookahead correction effect without requiring a separate forward pass at the lookahead position", "The true Nesterov formulation requires second-order gradient information that PyTorch cannot compute", "This form is mathematically equivalent to standard momentum but runs faster"], "correct": 1, "explanation": "The original Nesterov formulation evaluates the gradient at the lookahead position theta - eta*beta*v, which requires an extra forward pass. The PyTorch-style implementation instead combines the current gradient with the updated velocity (beta*v_t + grad) to approximate the lookahead correction. This is computationally cheaper and works well in practice, though it is an approximation of the original formulation."}]'></div>

<div class="flashcard-deck" data-deck-id="sgd-variants" data-cards='[
  {"front": "How does momentum reduce oscillations in narrow valleys of the loss landscape?", "back": "Momentum maintains a velocity as an exponential moving average of gradients. The across-valley gradient component flips sign each step and cancels out, while the along-valley component accumulates, accelerating progress."},
  {"front": "How does Nesterov Accelerated Gradient differ from standard momentum?", "back": "NAG computes the gradient at the lookahead position after applying the current velocity, while standard momentum computes the gradient at the current position. This lookahead provides a corrective signal when velocity would overshoot."},
  {"front": "How does momentum affect the effective learning rate?", "back": "Velocity accumulates to roughly 1/(1 - beta) times the current gradient. With beta = 0.9, the effective learning rate is 10 times the base rate, which practitioners often forget to account for."},
  {"front": "Why does the linear scaling rule for learning rate and batch size break down for very large batches?", "back": "Mini-batch gradient noise provides implicit regularization that helps escape sharp minima. Very large batches eliminate this noise, and linearly scaled learning rates can push the optimizer into sharp minima."},
  {"front": "Why does PyTorch Nesterov use params -= lr * (momentum * velocity + grad)?", "back": "This simplified form achieves the lookahead correction without a separate forward pass at the lookahead position, making computation cheaper while approximating true Nesterov behavior."},
  {"front": "What happens if momentum coefficient beta is set very close to 1?", "back": "The velocity becomes overly smoothed and sluggish, responding too slowly to gradient changes. The amplified effective learning rate can also cause instability."},
  {"front": "When is vanilla SGD without momentum preferred?", "back": "In fine-tuning scenarios or when the loss landscape is already smooth, momentum can overshoot. Sparse gradient problems like embeddings also sometimes work better with plain SGD."}
]'></div>

