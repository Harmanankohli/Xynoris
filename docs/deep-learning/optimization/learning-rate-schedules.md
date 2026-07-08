---
title: Learning Rate Schedules
tags:
  - deep-learning
  - optimization
  - learning-rate
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Learning Rate Schedules

## TL;DR

A fixed learning rate is rarely optimal throughout training. Learning rate schedules adjust the rate over time — typically starting with warmup (gradual increase), followed by decay (gradual decrease). The right schedule can mean the difference between convergence and divergence, and is often the single hyperparameter change that matters most after the initial learning rate choice.

## Intuition

Learning a new skill: in the beginning (warmup), you take small cautious steps because you don't yet understand the landscape. As you gain confidence, you increase your pace. As you approach mastery (decay), you make finer and finer adjustments. Jumping straight to full speed from the start (no warmup) causes you to overshoot and get disoriented — this is exactly what happens when a randomly initialized network receives large gradients and a full learning rate on step 1.

## How It Works

### Why Not a Fixed Learning Rate?

Two problems with a fixed rate:

1. **Early training**: Parameters are random, gradients are large and noisy. A large learning rate on random gradients can send parameters into bad regions of the loss landscape that are hard to escape.
2. **Late training**: As the model approaches a minimum, gradients shrink. The same learning rate that was appropriate early on now causes the optimizer to oscillate around the minimum instead of settling in.

Schedules solve both: small at the start, large in the middle, small at the end.

### Warmup

Warmup linearly (or gradually) increases the learning rate from near-zero to the target rate over the first $T_w$ steps:

$$\eta_t = \eta_{\text{target}} \cdot \frac{t}{T_w}, \quad t \leq T_w$$
<!-- eli5-skip: notation restatement -->

**Why warmup helps:**
- **Adam/AdamW**: The second moment estimate $v_t$ is very noisy in early steps (few samples), causing wild learning rate fluctuations. Warmup lets $v_t$ stabilize before the full learning rate is applied.
- **Large batch training**: The gradient estimate from a large batch is more accurate but takes larger steps. Warmup prevents the optimizer from taking massive steps with an unstable model.
- **Transformers**: Attention weights start random and need time to form sensible patterns before aggressive updates.

### Step Decay

The simplest decay: multiply the learning rate by $\gamma$ every $k$ epochs:

$$\eta_t = \eta_0 \cdot \gamma^{\lfloor t / k \rfloor}$$
<!-- eli5-skip: notation restatement -->

Common in ResNet training: divide by 10 every 30 epochs. Simple and effective but discontinuous — the sudden drop can cause a temporary spike in training loss.

### Cosine Annealing

Smoothly decays the learning rate following a cosine curve:

$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{\pi t}{T}\right)\right)$$
<!-- eli5-skip: notation restatement -->

where $T$ is the total number of steps. The rate starts at $\eta_{\max}$, decays slowly at first, accelerates through the middle, and slows again near the end. This is the default schedule for modern vision and language model training.

**Cosine Annealing with Warm Restarts (SGDR)**: Periodically reset the learning rate to $\eta_{\max}$ and restart the cosine decay. Each restart lets the optimizer explore a new trajectory, potentially escaping local minima. The restart period can stay fixed or increase (e.g., $T_i = T_0 \cdot 2^i$).

### Linear Decay

Simply interpolates linearly from $\eta_{\max}$ to 0 (or $\eta_{\min}$):

$$\eta_t = \eta_{\max} \cdot \left(1 - \frac{t}{T}\right)$$
<!-- eli5-skip: notation restatement -->

Used in BERT and many transformer training recipes. Simpler than cosine and works nearly as well.

### Cyclical Learning Rates (Smith, 2017)

Cycles the learning rate between a minimum and maximum on a triangular or sinusoidal schedule. The idea: periodically increasing the learning rate helps escape sharp minima and saddle points. Variants include:

- **Triangular**: Linear oscillation between bounds
- **Cyclical cosine**: Cosine oscillation

Less common in production but useful for exploring the loss landscape.

### One-Cycle Policy (Smith & Topin, 2019)

A single cycle that warms up from a low learning rate to a maximum, then decays:

1. Warmup phase: $\eta$ increases linearly from $\eta_{\min}$ to $\eta_{\max}$ over 30-40% of training.
2. Decay phase: $\eta$ decreases from $\eta_{\max}$ to $\eta_{\min}$ over the remaining steps.
3. Optional final decay: $\eta$ drops by another order of magnitude in the last few percent of steps.

The maximum learning rate is often 10x higher than the "typical" best learning rate. Combined with super-convergence, this can dramatically reduce training time.

### WSD Schedule (Warmup-Stable-Decay)

Used in training LLMs (e.g., MiniCPM, some Llama variants):

1. **Warmup**: Linear increase over first ~2-5% of steps.
2. **Stable**: Constant learning rate for ~80-90% of training.
3. **Decay**: Rapid decay (cosine or exponential) over the last ~5-10% of steps.

The insight: most of the training happens at a constant rate, and the final decay phase is where most of the "quality" improvement happens.

## Key Equations

**Linear warmup:**
$$\eta_t = \eta_{\text{target}} \cdot \frac{t}{T_w}, \quad t \leq T_w$$
<!-- eli5-skip: notation restatement -->

**Step decay:**
$$\eta_t = \eta_0 \cdot \gamma^{\lfloor t / k \rfloor}$$
<!-- eli5-skip: notation restatement -->

**Cosine annealing:**
$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{\pi t}{T}\right)\right)$$
<!-- eli5-skip: notation restatement -->

**Linear decay:**
$$\eta_t = \eta_{\max} \cdot \left(1 - \frac{t}{T}\right)$$
<!-- eli5-skip: notation restatement -->

These schedules all serve the same purpose — adjusting the learning rate over time to balance early exploration and late convergence:

## Code Implementation

### PyTorch

```python
import torch
from torch.optim.lr_scheduler import (
    StepLR, CosineAnnealingLR, LinearLR, SequentialLR, OneCycleLR
)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

# Step decay: multiply by 0.1 every 30 epochs
scheduler = StepLR(optimizer, step_size=30, gamma=0.1)

# Cosine annealing
scheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

# Linear warmup + cosine decay (common recipe)
warmup_scheduler = LinearLR(
    optimizer, start_factor=0.01, total_iters=1000
)
cosine_scheduler = CosineAnnealingLR(optimizer, T_max=9000, eta_min=1e-6)
scheduler = SequentialLR(
    optimizer,
    schedulers=[warmup_scheduler, cosine_scheduler],
    milestones=[1000]
)

# One-cycle policy
scheduler = OneCycleLR(
    optimizer, max_lr=0.01, total_steps=10000
)

# Training loop: call scheduler.step() per iteration or per epoch
for epoch in range(num_epochs):
    for batch_x, batch_y in dataloader:
        optimizer.zero_grad()
        loss = loss_fn(model(batch_x), batch_y)
        loss.backward()
        optimizer.step()
        scheduler.step()  # per-iteration for OneCycle and warmup
```

### From Scratch (Python + NumPy)

```python
import numpy as np
import math

class CosineAnnealingWarmup:
    def __init__(self, optimizer, warmup_steps, total_steps, eta_min=0.0):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.eta_min = eta_min
        self.base_lr = optimizer.lr
        self.step_count = 0

    def get_lr(self):
        if self.step_count < self.warmup_steps:
            # Linear warmup
            return self.base_lr * (self.step_count / self.warmup_steps)
        else:
            # Cosine decay
            progress = (self.step_count - self.warmup_steps) / (
                self.total_steps - self.warmup_steps
            )
            return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
                1 + math.cos(math.pi * progress)
            )

    def step(self):
        self.step_count += 1
        self.optimizer.lr = self.get_lr()


class StepDecay:
    def __init__(self, optimizer, step_size, gamma=0.1):
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma
        self.base_lr = optimizer.lr
        self.step_count = 0

    def step(self):
        self.step_count += 1
        self.optimizer.lr = self.base_lr * (
            self.gamma ** (self.step_count // self.step_size)
        )
```

## Interview Angle

**What interviewers ask:**
- "Why do we need learning rate warmup?" — Stabilize early training; Adam's second moment is noisy; large batch needs caution.
- "Compare cosine annealing vs step decay." — Smooth vs. discontinuous; cosine avoids the loss spike at decay boundaries.
- "What's the one-cycle policy and why does it work?" — Super-convergence; allows much higher peak learning rates; acts as implicit regularization.
- "How does learning rate interact with batch size?" — Linear scaling rule; larger batch = larger effective learning rate; warmup becomes more important.

**What they look for:**
- Understanding that the schedule shape matters less than the total number of steps and the peak/min learning rates
- Can explain why warmup is critical for Adam-based transformers
- Knows that the final decay phase is where most generalization improvement happens
- Awareness of the linear scaling rule and its limits

## Common Follow-Up Questions

1. **Why cosine over linear decay?** — Cosine decays slowly at the start and end, spending more time at higher learning rates (exploring) and having a gentler landing. Empirically it works slightly better, but the gap is small.

2. **How do you choose the warmup duration?** — Rule of thumb: 5-10% of total steps for cosine schedules, or a fixed number like 1000-5000 steps for large models. Too short warmup → instability; too long → wasted compute.

3. **Can you restart the schedule after loading a checkpoint?** — Yes, and you should. Set the scheduler's `last_epoch` to the saved step count. Some schedules (SGDR) explicitly use restarts as a feature.

4. **Why does the decay phase matter so much for LLMs?** — Research on WSD schedules shows that the "stable" phase builds general capabilities, while the rapid "decay" phase collapses the model into a specific task distribution, improving quality on the target metrics.

## Common Mistakes & Misconceptions

- **Calling `scheduler.step()` before `optimizer.step()`**: In PyTorch, the order should be: `optimizer.zero_grad()` → `loss.backward()` → `optimizer.step()` → `scheduler.step()`. Calling the scheduler first leads to an off-by-one error.
- **Not adjusting the schedule when resuming training**: If you restart training from a checkpoint but don't set `last_epoch`, the schedule resets and applies warmup again, wasting steps.
- **Using warmup with SGD when it's not needed**: Warmup is critical for Adam and large-batch training. For standard SGD on vision tasks with small batches, warmup provides minimal benefit.
- **"Cosine is always better than step decay"**: Step decay with well-chosen milestones works comparably for many tasks. Cosine is more convenient because it requires fewer hyperparameters (just $T$ and $\eta_{\min}$).
- **Confusing per-epoch and per-iteration scheduling**: Some schedules (OneCycle) are designed for per-iteration updates. Applying them per-epoch changes their behavior significantly.

## Connections

- **[SGD Variants](./sgd-variants.md)**: The effective learning rate with momentum is $\eta / (1-\beta)$. Schedules on $\eta$ affect this effective rate.
- **[Adam & Beyond](./adam-and-beyond.md)**: Adam's adaptive rates are not a substitute for scheduling. Adam + warmup + cosine decay is the modern default for transformers.
- **[Batch Normalization](./batch-normalization.md)**: BatchNorm's running statistics interact with learning rate changes — large LR changes can destabilize the running mean/variance.
- **[Distributed Training](../training-practices/distributed-training.md)**: Large-batch training requires linear scaling of the learning rate and longer warmup.
- **[Mixed Precision Training](../training-practices/mixed-precision.md)**: Loss scaling interacts with the learning rate — the effective step size is $\eta \cdot \text{scale\_factor}$ for gradients.

## Where to go next

- Continue your journey with [SGD Variants](sgd-variants.md)
- Explore [Adam & Beyond](adam-and-beyond.md)
- See [Hyperparameter Tuning](../../ml-fundamentals/hyperparameter-tuning.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is learning rate warmup particularly critical when training transformers with Adam/AdamW?", "options": ["Warmup is needed to compute the correct weight decay schedule", "Adam&#39;s second moment estimate v_t is very noisy in early steps due to few gradient samples, causing wild learning rate fluctuations that warmup allows to stabilize", "Warmup prevents the attention weights from collapsing to uniform distributions", "Transformers use a different loss function during the warmup phase that requires a smaller learning rate"], "correct": 1, "explanation": "Adam divides the learning rate by the square root of the second moment estimate v_t. In early training steps, v_t is estimated from very few gradient samples and is extremely noisy, causing large and erratic effective learning rates. Warmup lets v_t accumulate enough samples to stabilize before the full learning rate is applied."}, {"question": "What is the key difference between cosine annealing and step decay schedules?", "options": ["Cosine annealing always produces better final accuracy than step decay", "Cosine annealing decays smoothly without discontinuities, avoiding the sudden loss spike that can occur at step decay boundaries", "Step decay requires more hyperparameters to tune than cosine annealing", "Cosine annealing is only compatible with SGD while step decay works with any optimizer"], "correct": 1, "explanation": "Step decay multiplies the learning rate by a factor at fixed intervals, creating sudden drops that can cause temporary spikes in training loss as the optimizer readjusts. Cosine annealing follows a smooth cosine curve, providing a gradual transition that avoids these discontinuities. Empirically, cosine works slightly better, though the gap is small."}, {"question": "In the WSD (Warmup-Stable-Decay) schedule used for LLM training, what is the primary role of the final decay phase?", "options": ["It prevents the model from overfitting to the training data during the stable phase", "It collapses the model from building general capabilities into a specific task distribution, improving quality on target metrics", "It reduces the effective number of training steps needed to reach convergence", "It resets the optimizer state to allow fine-tuning on a different dataset"], "correct": 1, "explanation": "Research on WSD schedules shows that the long stable phase at constant learning rate builds general capabilities across the model. The rapid final decay phase then collapses these broad capabilities into performance on the target distribution, which is where most of the measurable quality improvement happens."}, {"question": "With the one-cycle policy, the maximum learning rate is often set to 10x the typical best learning rate. Why does this not cause divergence?", "options": ["The one-cycle policy uses a different optimizer that is more stable at high learning rates", "The high learning rate is only used briefly during the peak of the cycle, sandwiched between warmup and decay phases, which prevents divergence", "Gradient clipping is automatically applied when the learning rate exceeds the typical best rate", "The batch size is proportionally increased during the high learning rate phase"], "correct": 1, "explanation": "The one-cycle policy&#39;s super-convergence works because the high learning rate is only active near the cycle&#39;s peak for a short duration. The warmup phase builds stability before reaching the peak, and the decay phase immediately begins pulling the rate down. This brief exposure to a high learning rate encourages exploration without destabilizing training."}, {"question": "What is the correct order of operations in a PyTorch training loop with a learning rate scheduler?", "options": ["scheduler.step() → optimizer.zero_grad() → loss.backward() → optimizer.step()", "optimizer.zero_grad() → loss.backward() → scheduler.step() → optimizer.step()", "optimizer.zero_grad() → loss.backward() → optimizer.step() → scheduler.step()", "optimizer.zero_grad() → scheduler.step() → loss.backward() → optimizer.step()"], "correct": 2, "explanation": "The correct order is: zero gradients, compute loss and backpropagate, update parameters, then step the scheduler. Calling scheduler.step() before optimizer.step() creates an off-by-one error where the new learning rate is applied to the current update rather than the next one. This is one of the most common mistakes in PyTorch training code."}]'></div>
