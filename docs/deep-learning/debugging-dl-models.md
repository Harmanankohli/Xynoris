---
title: Debugging Deep Learning Models
tags:
  - debugging
  - "difficulty: advanced"
  - "company: google"
  - "company: meta"
  - "company: openai"
last_reviewed: 2026-07
---

# Debugging Deep Learning Models

## TL;DR

Deep learning models fail silently — they do not crash, they just give bad predictions. Debugging requires a systematic approach: verify the data pipeline, overfit a tiny batch, check gradient flow, inspect activations, and isolate each component. The key skill is knowing which failure mode you are seeing and having a checklist to diagnose it.

## Intuition

Imagine your car will not start. You do not randomly replace parts — you check the battery, then the fuel, then the ignition, then the starter. You follow a diagnostic sequence from most likely to least likely cause.

Debugging neural networks is the same. When a model does not train, the problem is almost always in one of a few places: the data (wrong labels, wrong preprocessing), the loss function (wrong reduction, wrong targets), the optimizer (learning rate too high/low), or the architecture (shape mismatches, vanishing gradients). A systematic approach eliminates each possibility in order.

!!! tip "Analogy"
    Debugging a neural network is like debugging any complex system: divide and conquer. Test each component in isolation, starting from the simplest possible case.

## How It Works

### The Debugging Checklist

**Phase 1: Sanity Checks (before training)**

1. **Verify data shapes and types.** Print the shape of one batch from your data loader. Confirm it matches what the model expects.
2. **Verify labels.** Print a few samples and their labels. Are they correct? Are they in the right range (e.g., 0-indexed for cross-entropy)?
3. **Verify the loss function.** Compute the loss on a known input-output pair by hand and compare.
4. **Verify the model outputs.** Run one forward pass with `torch.no_grad()` and check the output shape and range.

**Phase 2: Overfit a Tiny Batch**

5. **Take 2-10 samples.** The model should be able to memorize them perfectly. If training loss does not go to zero on a tiny batch, something is fundamentally wrong (bad loss, bad gradients, bad architecture).
6. **Check for NaN/Inf.** Monitor loss and gradient values. NaN means numerical instability (bad loss computation, exploding gradients, or division by zero).

**Phase 3: Gradient Diagnostics**

7. **Check gradient norms.** Gradients should be nonzero (not vanishing) and finite (not exploding). Plot gradient norms per layer over time.
8. **Check for frozen parameters.** Verify that all parameters you expect to be trainable actually have `requires_grad=True`.

**Phase 4: Scale Up**

9. **Train on the full dataset.** Monitor both training and validation loss. If training loss decreases but validation loss increases, you are overfitting.
10. **Check for data leakage.** If validation accuracy is suspiciously high, training samples may have leaked into validation.

**Phase 5: Hyperparameter Tuning**

11. **Learning rate sweep.** Try learning rates from $10^{-5}$ to $10^{-1}$ on a log scale. The optimal LR is typically where the loss decreases fastest in the first few epochs.
12. **Batch size.** Smaller batches add regularization noise; larger batches give smoother gradients. Both affect convergence.

## Visual Explanation

```mermaid
graph TD
    A[Model Not Training] --> B{Sanity Checks Pass?}
    B -->|No| C[Fix Data/Loss/Architecture]
    B -->|Yes| D{Overfits Tiny Batch?}
    D -->|No| E[Check Gradients, Loss, Forward Pass]
    D -->|Yes| F{Training Loss Decreases on Full Data?}
    F -->|No| G[LR too high/low, Data issues]
    F -->|Yes| H{Val Loss Decreases?}
    H -->|No| I["Overfitting: Regularize, Augment, Reduce Model"]
    H -->|Yes| J[Model is Working! Tune Hyperparameters]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **Gradient Norm Diagnostic:**

$$\|\nabla_\theta L\|_2 = \sqrt{\sum_{i} \left(\frac{\partial L}{\partial \theta_i}\right)^2}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **∇_θ L** is the gradient vector — one number per parameter **θᵢ** saying "how much does the loss change if I nudge this weight?" Each element **∂L/∂θᵢ** is one such sensitivity. Squaring each element, summing, and taking the square root gives the L2 norm **‖∇_θ L‖₂** — the overall "length" of the gradient vector. A very small norm means gradients are vanishing (model isn't learning); a very large norm means gradients are exploding (training will diverge). Typical healthy values are **10⁻³ to 10¹**.

   - Should be $\sim 10^{-3}$ to $10^{1}$ for healthy training
   - $\|\nabla\| \to 0$: vanishing gradients (dead neurons, too-deep network, bad activation)
   - $\|\nabla\| \to \infty$: exploding gradients (LR too high, no gradient clipping)

2. **Weight Update Ratio:**

$$r = \frac{\|\Delta \theta\|}{\|\theta\|}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **r** compares how much the weights changed to how big they currently are. **Δθ = η · ∇_θ L** is the weight update — learning rate **η** times the gradient — so **‖Δθ‖** is the size of the step taken. **‖θ‖** is the current magnitude of the weights. The ratio **r ≈ 10⁻³** means each update moves the weights by 0.1% of their current scale — a healthy signal. Much larger (> 10⁻¹) and updates are destabilizing; much smaller (< 10⁻⁵) and training has effectively stalled.

   - $\Delta \theta = \eta \cdot \nabla_\theta L$: the weight update magnitude
   - Healthy range: $r \approx 10^{-3}$
   - $r \gg 10^{-1}$: updates are too large, training is unstable
   - $r \ll 10^{-5}$: updates are too small, training stalls

3. **Activation Statistics:**

$$\text{Mean} = \frac{1}{|\mathcal{B}|} \sum_{x \in \mathcal{B}} a(x), \quad \text{Std} = \sqrt{\frac{1}{|\mathcal{B}|} \sum_{x \in \mathcal{B}} (a(x) - \text{Mean})^2}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    These are standard statistics computed over a mini-batch **ℬ** of inputs. **a(x)** is the activation value at a specific layer for input **x**. **Mean** averages those activations across the batch — healthy networks keep this near 0. **Std** measures the spread; a small Std means activations are collapsing (neurons all output the same thing), a large Std suggests explosion. **|ℬ|** is the batch size. Plotting Mean and Std per layer over training reveals where the network is healthy vs. dead or saturated.

   - Monitor per-layer mean and std of activations
   - Mean should be ~0, std should be stable across layers
   - Exploding or collapsing std indicates poor initialization or normalization

4. **Loss Baseline Comparison:**

$$L_{\text{random}} = -\log\left(\frac{1}{C}\right) = \log(C)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **C** is the number of classes. A randomly initialized model assigns equal probability **1/C** to every class. The cross-entropy loss for that uniform prediction is **−log(1/C) = log(C)**: for 10 classes that's **log(10) ≈ 2.3**, for 1000 classes it's **log(1000) ≈ 6.9**. This is your baseline: at the start of training, the model's loss should be **close to log(C)**. If it's much higher, initialization is wrong or the loss function has a bug. If it's much lower, the model is already "cheating" (data leakage, label imbalance, etc.).

   - $C$: number of classes
   - If your model's loss is worse than $\log(C)$ at the start, something is wrong with initialization or the loss function

## Code Implementation

### PyTorch Diagnostic Toolkit

```python
import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict

class ModelDiagnostics:
    """Comprehensive diagnostic toolkit for debugging deep learning models."""

    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.activation_stats = defaultdict(list)
        self.gradient_stats = defaultdict(list)

    def register_hooks(self):
        """Register forward and backward hooks to track activations and gradients."""
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                module.register_forward_hook(
                    lambda mod, inp, out, name=name:
                        self._log_activation(name, out)
                )
                module.register_full_backward_hook(
                    lambda mod, grad_in, grad_out, name=name:
                        self._log_gradient(name, grad_out[0])
                )

    def _log_activation(self, name, output):
        with torch.no_grad():
            self.activation_stats[f"{name}_mean"].append(output.mean().item())
            self.activation_stats[f"{name}_std"].append(output.std().item())
            self.activation_stats[f"{name}_dead"].append(
                (output == 0).float().mean().item()
            )

    def _log_gradient(self, name, grad):
        with torch.no_grad():
            self.gradient_stats[f"{name}_norm"].append(grad.norm().item())
            self.gradient_stats[f"{name}_mean"].append(grad.mean().item())

    def overfit_tiny_batch(self, dataset, n_samples=10, n_steps=500, lr=1e-3):
        """Verify the model can memorize a tiny batch."""
        tiny_x = torch.stack([dataset[i][0] for i in range(n_samples)])
        tiny_y = torch.tensor([dataset[i][1] for i in range(n_samples)])

        optimizer = torch.optim.SGD(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for step in range(n_steps):
            logits = self.model(tiny_x)
            loss = criterion(logits, tiny_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % 100 == 0:
                acc = (logits.argmax(1) == tiny_y).float().mean()
                print(f"Step {step}: loss={loss.item():.4f}, acc={acc.item():.2%}")

        final_acc = (self.model(tiny_x).argmax(1) == tiny_y).float().mean()
        assert final_acc > 0.99, f"Cannot overfit tiny batch! Acc={final_acc:.2%}"
        print("Tiny batch overfitting: PASSED")

    def check_loss_baseline(self, num_classes):
        """Compare initial loss to random-guess baseline."""
        baseline = np.log(num_classes)
        print(f"Random baseline loss: {baseline:.4f}")
        return baseline

    def check_weight_update_ratio(self, lr=1e-3):
        """Check if weight updates are in a healthy range."""
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                update = lr * param.grad.norm()
                ratio = update / (param.norm() + 1e-8)
                if ratio > 0.1:
                    print(f"WARNING: {name} update ratio={ratio:.4f} (too large)")
                elif ratio < 1e-5:
                    print(f"WARNING: {name} update ratio={ratio:.6f} (too small)")

    def print_summary(self):
        """Print activation and gradient statistics."""
        print("\n=== Gradient Norms (last step) ===")
        for name, vals in self.gradient_stats.items():
            if name.endswith("_norm"):
                print(f"  {name}: {vals[-1]:.6f}")

        print("\n=== Activation Stats (last step) ===")
        for name, vals in self.activation_stats.items():
            if name.endswith("_std"):
                print(f"  {name}: {vals[-1]:.6f}")
```

### Common Failure Modes and Fixes

```python
import torch

def diagnose_loss_not_decreasing(loss_history):
    """Diagnose why loss is not decreasing."""
    if len(loss_history) < 3:
        return "Not enough data to diagnose"

    if torch.isnan(torch.tensor(loss_history[-1])):
        return "NaN loss → check for log(0), division by zero, or exploding gradients"

    if loss_history[-1] > loss_history[0] * 0.9:
        return ("Loss barely decreased → "
                "LR too low, data not normalized, or labels are wrong")

    return "Loss is decreasing. Check validation loss for overfitting."


def diagnose_gradient_flow(model):
    """Check for vanishing or exploding gradients."""
    total_norm = 0.0
    layer_norms = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            norm = param.grad.norm().item()
            layer_norms[name] = norm
            total_norm += norm ** 2
    total_norm = total_norm ** 0.5

    print(f"Total gradient norm: {total_norm:.6f}")
    for name, norm in layer_norms.items():
        status = "OK"
        if norm < 1e-7:
            status = "VANISHING"
        elif norm > 1e3:
            status = "EXPLODING"
        if status != "OK":
            print(f"  {name}: {norm:.6f} ← {status}")

    return total_norm, layer_norms


def check_data_leakage(train_dataset, val_dataset):
    """Check if any training samples appear in the validation set."""
    train_hashes = set()
    for x, y in train_dataset:
        train_hashes.add(hash(x.numpy().tobytes()))
    leakage = 0
    for x, y in val_dataset:
        if hash(x.numpy().tobytes()) in train_hashes:
            leakage += 1
    if leakage > 0:
        print(f"WARNING: {leakage} samples found in both train and val!")
    else:
        print("No data leakage detected.")
    return leakage
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - A systematic debugging process, not random trial-and-error
    - The "tiny batch" test as the first real diagnostic step
    - Knowledge of common failure modes and their signatures (NaN loss, flat loss, oscillating loss)
    - Understanding of gradient flow diagnostics (vanishing/exploding)
    - How to detect and prevent data leakage
    - Practical experience: "I once had a model that wouldn't train and the issue was X"

**Common question phrasings:**

- "Your model's loss is NaN. How do you debug?"
- "You trained a model and get 99% validation accuracy on a medical imaging task. Is this good?"
- "Your training loss is flat from the first epoch. What could be wrong?"
- "Walk me through how you would debug a model that is not converging."

## Common Follow-Up Questions

- **Q: Loss is NaN. What do you check first?**
  A: (1) Learning rate too high (try 10x smaller). (2) Loss function taking log of zero (add epsilon). (3) Exploding gradients (add gradient clipping). (4) Bad data (check for NaN/Inf in inputs).

- **Q: Training loss decreases but validation loss increases. What do you do?**
  A: Classic overfitting. Options: add regularization (dropout, weight decay), use data augmentation, reduce model capacity, get more data, use early stopping.

- **Q: Validation accuracy is suspiciously high (e.g., 99% on a hard task). What do you check?**
  A: Data leakage. Check if training samples leaked into validation. Check if labels encode information about the split (e.g., filenames containing class names that differ between splits). Check if a data preprocessing step accidentally uses validation statistics.

- **Q: The model trains well but performs poorly on a specific subgroup. What is happening?**
  A: Likely a distribution shift or class imbalance issue. Check per-class accuracy, per-subgroup performance, and training data distribution. This may require rebalancing, targeted augmentation, or fairness-aware training.

- **Q: How do you debug a model in production that performs worse than expected?**
  A: Check for train-serve skew (different preprocessing, different data distributions), verify the model version is correct, check for data drift, and compare online metrics to offline evaluation metrics.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Randomly changing hyperparameters without a diagnostic process. Always form a hypothesis first ("the LR is too high because loss oscillates"), then test it.
    - **Mistake:** Not verifying data before blaming the model. Most bugs are data bugs: wrong labels, missing normalization, data leakage.
    - **Mistake:** Ignoring NaN/Inf values and continuing training. NaN propagates through all subsequent computations; the model is unrecoverable once NaN appears.
    - **Mistake:** Only looking at loss, not accuracy. Loss can decrease while accuracy plateaus if the model is becoming more confident on already-correct predictions.
    - **Mistake:** Not checking gradient flow. A model with dead neurons in every layer will show decreasing loss but terrible performance.
    - **Mistake:** Comparing to a weak baseline. If your model achieves 85% accuracy but a simple heuristic gets 83%, the model may not be learning meaningful features.

## Connections

- **Prerequisite:** [Backpropagation](./neural-network-basics/backpropagation.md), [Loss Functions](./neural-network-basics/loss-functions.md), [Activation Functions](./neural-network-basics/activation-functions.md)
- **Related:** [Weight Initialization](./neural-network-basics/weight-initialization.md), [Learning Rate Schedules](./optimization/learning-rate-schedules.md), [Batch Normalization](./optimization/batch-normalization.md)
- **Next:** [Distributed Training](./training-practices/distributed-training.md), [Mixed Precision Training](./training-practices/mixed-precision.md)

## References

- [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) — Andrej Karpathy, 2019
- [Practical Recommendations for Gradient-Based Training of Deep Architectures](https://arxiv.org/abs/1206.5533) — Bengio, 2012
- [Efficient BackProp](https://link.springer.com/chapter/10.1007/978-3-642-35289-8_3) — LeCun et al., 2012
- [Debugging Machine Learning Models](https://openreview.net/forum?id=SkMoQERKQr) — Chen et al., 2019

## Where to go next

- Continue your journey with [Backpropagation & Training](neural-network-basics/backpropagation.md)
- Explore [Weight Initialization](neural-network-basics/weight-initialization.md)
- See [Training at Scale](training-practices/distributed-training.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is the \"overfit a tiny batch\" test considered one of the most important debugging steps?", "options": ["It proves the model has enough capacity for the full dataset", "It verifies that the forward pass, loss computation, and gradient flow are all working correctly — if the model cannot memorize 2-10 samples, something is fundamentally broken", "It determines the optimal learning rate for the full training run", "It validates that the data augmentation pipeline is producing correct outputs"], "correct": 1, "explanation": "A model with a correct architecture, loss function, and gradient computation should easily memorize a handful of samples. If the training loss does not go to zero on a tiny batch, the problem is in the model code itself — not in the data, hyperparameters, or generalization. This isolates the core training pipeline from data-related issues."}, {"question": "A model achieves 99% validation accuracy on a medical imaging task that is known to be very difficult. What should you check first?", "options": ["Whether the model architecture is too large for the task", "Whether training samples have leaked into the validation set through data preprocessing or label encoding", "Whether the learning rate schedule is causing the model to converge too quickly", "Whether the batch size is too large, causing the model to overfit the training distribution"], "correct": 1, "explanation": "Suspiciously high validation accuracy on a hard task is a classic sign of data leakage. Common causes include: training samples appearing in the validation split, labels encoding split information (e.g., filenames), or preprocessing steps (like normalization) fitting on the entire dataset before splitting. Data leakage gives artificially inflated metrics that will not hold in production."}, {"question": "What does a weight update ratio r = ||Δθ|| / ||θ|| >> 10^{-1} indicate about training?", "options": ["The model is learning efficiently and will converge quickly", "The weight updates are too large relative to the weights themselves, causing training instability", "The gradients are vanishing and the model cannot learn", "The model has too many parameters for the given dataset size"], "correct": 1, "explanation": "A healthy weight update ratio is around 10^{-3}. When the ratio exceeds 10^{-1}, each update changes the weights by a significant fraction of their magnitude, causing the loss landscape to be traversed chaotically. This typically means the learning rate is too high and should be reduced, or gradient clipping should be applied."}, {"question": "Why is monitoring both training loss AND accuracy important during debugging?", "options": ["Accuracy is always a better metric than loss and should be preferred", "Loss can decrease while accuracy plateaus if the model becomes more confident on already-correct predictions, masking a real problem", "Training loss and accuracy always move in opposite directions, so monitoring both reveals optimization issues", "Accuracy requires less computation to track, making it a useful complement to loss monitoring"], "correct": 1, "explanation": "A model can decrease its loss by increasing confidence on samples it already classifies correctly, without improving its actual predictions. In this scenario, loss goes down but accuracy stays flat. Monitoring both metrics helps distinguish genuine learning from confidence calibration artifacts."}, {"question": "What is the random baseline loss for a classification problem with C classes, and why is it useful?", "options": ["It is 1/C, representing the expected accuracy of random guessing", "It is log(C), derived from -log(1/C), representing the cross-entropy loss of a uniform random classifier", "It is C, representing the entropy of the label distribution", "It is 0, because random guessing should produce no loss on average"], "correct": 1, "explanation": "A uniform random classifier assigns probability 1/C to each class. The cross-entropy loss for the correct class is -log(1/C) = log(C). If your model&#39;s initial loss exceeds this baseline, something is wrong with initialization or the loss function, because even random guessing should achieve this loss on average."}]'></div>

<div class="flashcard-deck" data-deck-id="debugging-dl-models" data-cards='[
  {"front": "Why is the overfit-a-tiny-batch test considered the most important debugging step?", "back": "It verifies that the forward pass, loss computation, and gradient flow all work correctly. If the model cannot memorize 2-10 samples, something fundamental is broken."},
  {"front": "What are healthy gradient norm ranges for deep learning?", "back": "Gradient norms should be roughly 10^{-3} to 10^{1}. Norms near zero indicate vanishing gradients; norms trending to infinity indicate exploding gradients."},
  {"front": "What does a weight update ratio r = ||delta_theta|| / ||theta|| >> 10^{-1} indicate?", "back": "Updates are too large and training is unstable. A healthy ratio is about 10^{-3}. Ratios above 10^{-1} mean the learning rate is too high; ratios below 10^{-5} mean training has stalled."},
  {"front": "What is the random baseline loss for cross-entropy classification?", "back": "L_random = -log(1/C) = log(C), where C is the number of classes. For 10 classes it is about 2.3; for 1000 classes it is about 6.9. If initial loss differs significantly, something is wrong."},
  {"front": "What are the first three checks when loss goes to NaN?", "back": "1) Learning rate too high (try 10x smaller), 2) Loss function taking log of zero (add epsilon), 3) Exploding gradients (add gradient clipping). Also check for NaN/Inf in inputs."},
  {"front": "How do you check for data leakage between train and validation sets?", "back": "Hash data samples and check for collisions between train and validation sets. Suspiciously high validation accuracy on a hard task is a classic sign of data leakage."},
  {"front": "What is the correct diagnostic sequence when a model is not training?", "back": "1) Sanity checks on data/loss/architecture, 2) Overfit tiny batch, 3) Check gradient norms, 4) Scale up to full dataset, 5) Check for overfitting, 6) Hyperparameter tuning."}
]'></div>


