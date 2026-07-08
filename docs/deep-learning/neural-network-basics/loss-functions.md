---
title: Loss Functions
tags:
  - neural-networks
  - "difficulty: beginner"
  - "company: google"
  - "company: meta"
  - "company: amazon"
last_reviewed: 2026-07
---

# Loss Functions

## TL;DR

Choosing the wrong loss function is one of the most common silent failures in ML. The loss function tells the optimizer what "being wrong" means: squared errors for regression, cross-entropy for classification, ranking losses for recommendation. It quantifies how far predictions are from ground truth — and that choice determines whether your model converges to something useful.

## Intuition

A loss function is your model's report card. The model doesn't know if it's doing well or poorly — the loss function tells it exactly how bad each prediction is and in which direction to adjust.

!!! tip "Analogy"
    Imagine you're throwing darts at a target. MSE loss penalizes you by the *squared distance* from the bullseye — a miss by 4 inches is 16x worse than a miss by 1 inch. Cross-entropy loss penalizes you for being *confidently wrong* — saying "I'm 99% sure it's a cat" when it's a dog gets hammered much harder than saying "51% cat." The loss function defines what "missing the target" means.

## How It Works

### Regression Losses

**Mean Squared Error (MSE):**

$$\mathcal{L}_{\text{MSE}} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$
<!-- eli5-skip: notation restatement -->

The workhorse of regression. Penalizes large errors quadratically. Sensitive to outliers — one bad data point can dominate the loss. Under the assumption of Gaussian noise, minimizing MSE is equivalent to maximum likelihood estimation.

**Mean Absolute Error (MAE / L1 Loss):**

$$\mathcal{L}_{\text{MAE}} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$
<!-- eli5-skip: notation restatement -->

More robust to outliers than MSE because it penalizes linearly. The gradient is constant ($\pm 1$), which means it doesn't diminish for large errors like MSE — but it's not differentiable at zero.

**Huber Loss:**

$$\mathcal{L}_{\text{Huber}} = \begin{cases} \frac{1}{2}(y_i - \hat{y}_i)^2 & \text{if } |y_i - \hat{y}_i| \leq \delta \\ \delta|y_i - \hat{y}_i| - \frac{1}{2}\delta^2 & \text{otherwise} \end{cases}$$
<!-- eli5-skip: notation restatement -->

Best of both worlds: quadratic near zero (smooth gradients), linear for large errors (outlier robust). $\delta$ controls the transition point.

### Classification Losses

**Binary Cross-Entropy (BCE):**

$$\mathcal{L}_{\text{BCE}} = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\right]$$
<!-- eli5-skip: notation restatement -->

For binary classification with sigmoid output $\hat{y}_i \in (0,1)$. Heavily penalizes confident wrong predictions: if $y=1$ and $\hat{y}=0.01$, the loss is $-\log(0.01) = 4.6$.

**Categorical Cross-Entropy:**

$$\mathcal{L}_{\text{CE}} = -\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{K} y_{ik} \log(\hat{y}_{ik})$$
<!-- eli5-skip: notation restatement -->

For multi-class classification with softmax output. With one-hot labels, this simplifies to $-\log(\hat{y}_{i,c})$ where $c$ is the correct class.

**Focal Loss:**

$$\mathcal{L}_{\text{focal}} = -\frac{1}{n}\sum_{i=1}^{n} \alpha_t (1-p_t)^\gamma \log(p_t)$$
<!-- eli5-skip: notation restatement -->

where $p_t$ is the predicted probability for the true class. Down-weights easy examples (where the model is already confident) and focuses on hard examples. Crucial for imbalanced datasets (e.g., object detection where 99% of locations are background). $\gamma = 0$ recovers standard cross-entropy.

### Ranking / Metric Learning Losses

**Triplet Loss:**

The triplet loss pulls an anchor closer to a positive example while pushing it away from a negative example.

$$\mathcal{L}_{\text{triplet}} = \max\left(0, \|f(a) - f(p)\|^2 - \|f(a) - f(n)\|^2 + \alpha\right)$$
<!-- eli5-skip: notation restatement -->

The distance between anchor and positive is minimized, while the distance between anchor and negative is pushed beyond the margin $\alpha$.

This forces the anchor $a$ to be closer to the positive $p$ than to the negative $n$ by at least margin $\alpha$. Used in face verification, image retrieval.

**Contrastive Loss:**

$$\mathcal{L}_{\text{contrastive}} = y \cdot d^2 + (1-y) \cdot \max(0, m - d)^2$$
<!-- eli5-skip: notation restatement -->

where $d = \|f(x_1) - f(x_2)\|$ and $m$ is a margin. Pulls similar pairs together, pushes dissimilar pairs apart.

### KL Divergence

KL divergence measures the information lost when using $Q$ to approximate $P$.

$$D_{\text{KL}}(P \| Q) = \sum_{k} P(k) \log \frac{P(k)}{Q(k)}$$
<!-- eli5-skip: notation restatement -->

Measures how distribution $Q$ diverges from $P$. Used in knowledge distillation, VAEs, and RLHF. Not symmetric: $D_{\text{KL}}(P \| Q) \neq D_{\text{KL}}(Q \| P)$.

## Key Equations

1. **MSE:** $\mathcal{L} = \frac{1}{n}\sum(y_i - \hat{y}_i)^2$
   - Derivative: $\frac{\partial \mathcal{L}}{\partial \hat{y}_i} = \frac{2}{n}(\hat{y}_i - y_i)$

2. **Cross-Entropy:** $\mathcal{L} = -\sum_{k} y_k \log(\hat{y}_k)$
   - With softmax: $\frac{\partial \mathcal{L}}{\partial z_k} = \hat{y}_k - y_k$ (elegant cancellation)

3. **Huber Loss:** quadratic for $|e| \leq \delta$, linear otherwise
   - $\delta$ controls the transition

4. **Focal Loss:** $-\alpha_t(1-p_t)^\gamma \log(p_t)$
   - $\gamma$: focusing parameter (typically 2)

5. **KL Divergence:** $D_{\text{KL}}(P \| Q) = \sum P(k) \log \frac{P(k)}{Q(k)}$

## Code Implementation

### Using PyTorch

```python
import torch
import torch.nn as nn

# Regression
mse_loss = nn.MSELoss()
mae_loss = nn.L1Loss()
huber_loss = nn.HuberLoss(delta=1.0)

# Classification
bce_loss = nn.BCEWithLogitsLoss()  # sigmoid + BCE, numerically stable
ce_loss = nn.CrossEntropyLoss()     # softmax + CE, numerically stable

# Example: multi-class classification
logits = torch.randn(32, 10)        # raw model output (batch=32, classes=10)
labels = torch.randint(0, 10, (32,))  # integer class labels
loss = ce_loss(logits, labels)

# Example: binary classification
logits_binary = torch.randn(32, 1)
labels_binary = torch.randint(0, 2, (32, 1)).float()
loss_binary = bce_loss(logits_binary, labels_binary)
```

### From Scratch (NumPy)

```python
import numpy as np

class LossFunctions:
    @staticmethod
    def mse(y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2) / 2

    @staticmethod
    def mse_gradient(y_true, y_pred):
        return (y_pred - y_true) / y_true.shape[0]

    @staticmethod
    def binary_cross_entropy(y_true, y_pred):
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    @staticmethod
    def bce_gradient(y_true, y_pred):
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return (y_pred - y_true) / (y_pred * (1 - y_pred) * y_true.shape[0])

    @staticmethod
    def cross_entropy(y_true, y_pred):
        """y_true: (n_classes, m) one-hot, y_pred: (n_classes, m) softmax probs"""
        eps = 1e-15
        y_pred = np.clip(y_pred, eps, 1 - eps)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=0))

    @staticmethod
    def softmax_cross_entropy_gradient(y_true, y_pred):
        """Combined softmax + CE gradient (the elegant cancellation)"""
        return (y_pred - y_true) / y_true.shape[1]

# Usage
y_true = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # 3 samples, 3 classes
y_pred = np.array([[0.7, 0.1, 0.2], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]])
print("CE Loss:", LossFunctions.cross_entropy(y_true, y_pred))
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Why cross-entropy is preferred over MSE for classification (sharper gradients when wrong, probabilistic interpretation)
    - When to use Huber over MSE (outlier-robust regression)
    - Why BCE with logits is better than BCE with probabilities (numerical stability)
    - The softmax + cross-entropy gradient cancellation ($\hat{y} - y$)
    - How focal loss handles class imbalance

**Common question phrasings:**

- "Why use cross-entropy instead of MSE for classification?"
- "What loss function would you use for [specific scenario]?"
- "Derive the gradient of softmax + cross-entropy loss."
- "How do you handle class imbalance through the loss function?"

## Common Follow-Up Questions

- **Q: Why not use MSE for classification?**
  A: MSE with sigmoid/softmax has vanishing gradients when predictions are very wrong (sigmoid saturates). Cross-entropy's $-\log(\hat{y})$ provides strong gradients for wrong predictions. MSE also doesn't have a clean probabilistic interpretation for classification.

- **Q: Why is `BCEWithLogitsLoss` better than `BCELoss(sigmoid(x))`?**
  A: Computing $\log(\sigma(z))$ directly can underflow for large negative $z$. `BCEWithLogitsLoss` uses the log-sum-exp trick to compute $\log(\sigma(z)) = z - \log(1 + e^z)$ stably.

- **Q: How does focal loss work intuitively?**
  A: If the model already predicts the correct class with high probability ($p_t$ close to 1), $(1-p_t)^\gamma$ is near zero — the example contributes almost nothing to the loss. The model focuses its learning on hard, misclassified examples.

- **Q: When would you use KL divergence vs. cross-entropy?**
  A: Cross-entropy $H(P, Q) = H(P) + D_{\text{KL}}(P \| Q)$. When $P$ is fixed (true labels), minimizing cross-entropy is equivalent to minimizing KL divergence. Use KL explicitly when $P$ is also a distribution to match (knowledge distillation, VAEs).

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Applying softmax before `nn.CrossEntropyLoss` in PyTorch. The function expects raw logits and applies softmax internally. Double-softmaxing makes gradients tiny and training stalls.
    - **Mistake:** Using MSE for classification. It "works" but trains slower, converges worse, and lacks the probabilistic interpretation that cross-entropy provides.
    - **Mistake:** Ignoring class imbalance and using standard cross-entropy. If 95% of samples are class A, the model can achieve 95% accuracy by always predicting A. Use weighted cross-entropy, focal loss, or oversampling.
    - **Mistake:** Not clipping probabilities before computing $-\log(\hat{y})$. Without clipping, $\log(0) = -\infty$ produces NaN gradients. Always clip to a small epsilon.
    - **Mistake:** Confusing the loss function with the metric. You might optimize cross-entropy but report F1 score. They measure different things and can diverge.

## Connections

- **Prerequisite:** [Perceptrons & MLPs](./perceptrons-mlps.md), [Activation Functions](./activation-functions.md)
- **Related:** [Backpropagation](./backpropagation.md) (loss gradient is where backprop starts), [Classification Metrics](../../ml-fundamentals/evaluation-metrics/classification-metrics.md)
- **Next:** [SGD Variants](../optimization/sgd-variants.md), [Adam & Beyond](../optimization/adam-and-beyond.md)
- **Math Foundations:** [Entropy & KL Divergence](../../math-foundations/information-theory/entropy-kl-divergence.md) (why cross-entropy is a loss function, KL divergence)

## Where to go next

- Continue your journey with [Activation Functions](activation-functions.md)
- Explore [Backpropagation](backpropagation.md)
- See [Evaluation Metrics](../../ml-fundamentals/evaluation-metrics/classification-metrics.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is cross-entropy preferred over MSE for classification tasks?", "options": ["Cross-entropy is faster to compute", "Cross-entropy provides stronger gradients when predictions are confidently wrong, while MSE gradients vanish with saturating activations", "MSE cannot work with softmax outputs", "Cross-entropy always converges in fewer epochs"], "correct": 1, "explanation": "With sigmoid/softmax outputs, MSE gradients shrink when predictions are very wrong because the activation derivative approaches zero in saturation. Cross-entropy&#39;s -log(ŷ) provides strong gradients for wrong predictions, enabling faster learning. It also has a clean probabilistic interpretation as negative log-likelihood."}, {"question": "What is the elegant gradient cancellation that occurs when softmax is paired with cross-entropy loss?", "options": ["The gradients become zero, stopping training", "The gradient simplifies to ŷ - y (predicted minus true), avoiding the need to compute the softmax Jacobian", "The softmax and cross-entropy cancel out completely", "The gradient becomes the identity function"], "correct": 1, "explanation": "When computing the gradient of softmax + cross-entropy with respect to the logits, the softmax Jacobian and cross-entropy derivative simplify beautifully to just (ŷ - y). This avoids computing the full Jacobian matrix of softmax, making implementation simpler and numerically more stable."}, {"question": "How does focal loss address class imbalance?", "options": ["It oversamples the minority class", "It upsamples the loss for misclassified examples", "It down-weights easy examples (where the model is already confident) so training focuses on hard, misclassified examples", "It adds a regularization term to penalize majority class predictions"], "correct": 2, "explanation": "Focal loss multiplies the standard cross-entropy by (1-p_t)^γ, where p_t is the predicted probability for the true class. When the model is already confident (p_t close to 1), this factor approaches zero, effectively removing easy examples from the loss. This forces the model to focus on hard, misclassified examples."}, {"question": "Why is BCEWithLogitsLoss preferred over applying sigmoid followed by BCELoss?", "options": ["It runs on GPU while BCELoss does not", "It uses the log-sum-exp trick to compute log(σ(z)) stably, avoiding underflow for large negative z", "It uses a different loss function internally", "It requires less memory"], "correct": 1, "explanation": "Computing log(σ(z)) directly can underflow for large negative z values (σ(z) approaches 0, and log(0) is -∞). BCEWithLogitsLoss uses the identity log(σ(z)) = z - log(1 + e^z) with the log-sum-exp trick to maintain numerical stability."}, {"question": "When is KL divergence preferred over cross-entropy as a loss function?", "options": ["KL divergence is always preferred over cross-entropy", "When the target distribution P is fixed (true labels), they are equivalent; use KL explicitly when P is also a learned distribution to match", "KL divergence is preferred for binary classification only", "Cross-entropy is only used for regression tasks"], "correct": 1, "explanation": "Cross-entropy H(P,Q) = H(P) + D_KL(P||Q). When P is fixed (true labels), H(P) is constant, so minimizing cross-entropy equals minimizing KL divergence. KL divergence is preferred when both P and Q are distributions to optimize, such as in knowledge distillation or VAEs."}]'></div>
