---
title: "Concept Name"
tags:
  - category
  - "difficulty: beginner"
  - "company: google"
---

# [Concept Name]

## TL;DR

Gradient descent powers most neural network training. It finds loss-function minima by iteratively stepping opposite the gradient. You'll reach a minimum reliably — but the path and speed depend on your learning rate.

## Intuition

You're standing on a mountain in fog. You can't see the valley, but you feel the slope beneath your feet. Step downhill, re-check the slope, step again. That's gradient descent — no map, just local gradient information, and you'll reach a valley eventually.

!!! tip "Analogy"
    Gradient descent is like finding the lowest point in a dark room by feeling the floor. Step in the direction where the floor slopes down most steeply. Repeat. You'll hit a low point — maybe not the global minimum, but a valley worth finding.

## How It Works

Gradient descent works in three steps: compute the gradient (which direction is downhill), decide how far to step (the learning rate $\alpha$), and update your position. Repeat until you stop improving.

### Step 1: Compute the Gradient

Compute $\nabla L(\theta)$ — the partial derivatives of your loss with respect to every parameter. This tells you the steepest ascent direction. Flip the sign and you're pointing downhill.

### Step 2: Update the Parameters

$\theta \leftarrow \theta - \alpha \nabla L(\theta)$. Subtract a fraction of the gradient from your current parameters. The learning rate $\alpha$ controls step size — too large and you overshoot; too small and you crawl.

## Visual Explanation

```mermaid
graph TD
    A[Input] --> B[Process]
    B --> C[Output]
```

## Key Equations

> **Template note — For each equation, follow the STYLE.md pattern:**
> intuition sentence → equation → plain-terms sentence → symbol table → numeric mini-example.

1. **Loss Function:** The loss quantifies how wrong your predictions are. Mean squared error — average the squared differences between predicted and actual values:

   $$L(\theta) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

   Read this as: for each sample, penalize large errors quadratically. A prediction off by 2 costs 4× more than one off by 1.

   | Symbol | Meaning |
   |---|---|
   | $y_i$ | true value |
   | $\hat{y}_i$ | predicted value |
   | $n$ | number of samples |

   **Mini-example:** True values [2, 4, 6], predictions [2.5, 4.0, 5.5]. MSE = (0.25 + 0 + 0.25) / 3 = 0.167.

2. **Update Rule:** Move your parameters opposite the gradient:

   $$\theta \leftarrow \theta - \alpha \nabla L(\theta)$$

   Each step subtracts a fraction of the gradient from the current position. The gradient $\nabla L(\theta)$ points uphill; subtracting it points downhill.

   | Symbol | Meaning |
   |---|---|
   | $\alpha$ | learning rate — step size |
   | $\nabla L(\theta)$ | gradient of the loss w.r.t. parameters |

    **Mini-example:** Start at $\theta = [2.0, -1.0]$, $\nabla L = [0.4, -0.3]$, $\alpha = 0.1$. New $\theta = [2.0 - 0.04,\; -1.0 + 0.03] = [1.96, -0.97]$.

> **Template note — Add one ELI5 block per equation cluster:**
>
> ```markdown
> ???+ eli5 "🧸 Explain Like I'm 5"
>     Imagine you're walking up a bumpy hill wearing a blindfold. You slide your foot
>     around in a little circle to feel which way the ground rises fastest — that
>     direction is the gradient. The steeper the ground feels, the bigger the gradient.
>     Computers do the same foot-sliding trick with math so they know which way to walk
>     to get better at their job.
> ```

## Code Implementation

### Using Scikit-Learn

```python
from sklearn.model import Model

model = Model(hyperparam=value)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

### From Scratch

```python
import numpy as np

class ModelFromScratch:
    def __init__(self):
        # Initialize parameters
        pass

    def fit(self, X, y):
        # Training logic
        pass

    def predict(self, X):
        # Prediction logic
        pass
```

## Interview Angle

Interviewers ask about gradient descent in three ways. Expect to walk through the math, compare it to alternatives, and explain the intuition to a non-technical listener.

!!! info "What Interviewers Want to Hear"
    - **Speed vs. stability.** A large learning rate converges faster but may diverge. Walk through how you'd pick $\alpha$.
    - **Precision vs. throughput.** Full-batch GD is stable but slow; SGD is fast but noisy. Which fits the scenario?
    - **Local vs. global.** Gradient descent guarantees a local minimum, not the global one. When is that acceptable?

**Common question phrasings:**

- "Explain gradient descent as if I were a PM."
- "When would you use gradient descent vs. a closed-form solution?"
- "Walk me through the math for gradient descent in linear regression."

## Common Follow-Up Questions

- **Q: What happens if the loss surface has many local minima?**
  A: GD can get stuck. Momentum or Adam helps escape shallow valleys — you trade guaranteed convergence for better minima discovery.

- **Q: How does this scale to large datasets?**
  A: Full-batch GD doesn't — you'd compute gradients over millions of examples per step. Switch to mini-batch SGD: noisier updates but far cheaper per step. You trade precision for throughput.

- **Q: What about second-order methods?**
  A: Newton's method uses curvature for faster convergence but costs $O(n^3)$ per step. For deep learning, that's prohibitive. First-order GD trades per-step optimality for scalability.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Treating all gradient descent variants as interchangeable. Full-batch GD is deterministic but slow; SGD is fast but noisy; mini-batch sits in between. Pick the trade-off that fits your data size.
    - **Mistake:** Setting the learning rate too high — the loss diverges. Too low — training stalls. Tune it logarithmically across orders of magnitude.
    - **Mistake:** Forgetting to scale features. GD converges slowly when features have different scales — the loss surface becomes a narrow valley instead of a bowl.

## Connections

- **Prerequisite:** [Related Concept](../path/to/prerequisite.md)
- **Related:** [Another Concept](../path/to/related.md)
- **Next:** [Advanced Topic](../path/to/advanced.md)

## References

- [Paper Title](https://arxiv.org/abs/xxxx.xxxxx) — Author et al., Year
- [Blog Post Title](https://blog.example.com/post) — Author
- [Video Lecture](https://youtube.com/watch?v=xxxx) — Channel
