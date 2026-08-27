---
title: Full Fine-Tuning
tags:
  - fine-tuning
  - "difficulty: intermediate"
  - "company: openai"
  - "company: google"
  - "company: meta"
last_reviewed: 2026-07
---

# Full Fine-Tuning

Updating every parameter of a pre-trained model on a downstream task dataset. The simplest and most powerful adaptation strategy when you have sufficient data and compute.

## TL;DR

Full fine-tuning takes a pre-trained model and continues gradient updates on all its weights using task-specific labeled data. It typically outperforms parameter-efficient methods when data is plentiful, but risks catastrophic forgetting and is expensive for large models. The learning rate is the single most important hyperparameter — too high destroys pre-trained representations, too low wastes compute on minimal progress.

## Intuition

Imagine a world-class chef who has mastered French cuisine. You want them to specialize in Thai cooking. You could teach them a few Thai recipes while keeping their foundational skills intact (fine-tuning with a small learning rate), or you could send them to culinary school and retrain them entirely from scratch (training from a random initialization).

Full fine-tuning is like immersing that chef in Thai cooking full-time — they will adapt everything they know, from knife techniques to flavor profiles, to the new cuisine. If the immersion is too aggressive, they might forget how to make a proper bechamel. If too gentle, they might never fully commit to the new style. The learning rate controls how aggressively the chef adapts.

The key insight is that pre-trained weights encode general-purpose knowledge (syntax, semantics, world facts for language; edges, textures, object parts for vision). Full fine-tuning preserves this knowledge while reshaping it for the target task — but there is no explicit mechanism to protect the original knowledge.

## How It Works

### The Standard Recipe

1. **Start from a pre-trained checkpoint** — a model trained on a large corpus (e.g., GPT on internet text, ResNet on ImageNet).
2. **Replace the task head** — swap the final classification/generation layer to match the target task's output dimension.
3. **Initialize the optimizer** — typically AdamW with a small learning rate ($1 \times 10^{-5}$ to $5 \times 10^{-5}$ for transformers).
4. **Train on task data** — run standard gradient descent on the labeled target dataset for a small number of epochs (1–5 is common).
5. **Evaluate and save** — use early stopping or validation-based model selection.

### Learning Rate Warmup and Scheduling

Fine-tuning almost always uses a learning rate schedule with warmup. Warmup prevents large gradient updates in early steps from disrupting pre-trained weights:

$$\text{lr}(t) = \text{lr}_{\text{peak}} \cdot \min\left(\frac{t}{T_{\text{warmup}}},\; f(t)\right)$$


where $f(t)$ is the decay schedule (linear decay, cosine annealing, or constant). A typical setup: 10% of total steps for warmup, cosine decay to 10% of peak LR.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to keep the model from changing too fast before it has figured out the new task. The learning rate **lr(t)** is how big a step the model takes on each update, and at the very start it sits near zero, then climbs to **lr_peak** across **T_warmup** steps. That gentle ramp — the warmup — matters because early in training the optimizer's running statistics are still unreliable, so a big step would fling the weights around and damage the useful pre-trained knowledge. Once warmup ends, the decay function **f(t)** eases the rate back down (often along a cosine curve) so the model can settle into a precise solution. The formula simply takes the smaller of the warmup ramp and the decay curve, guaranteeing the rate never jumps past **lr_peak**.

### Catastrophic Forgetting

When fine-tuning, the model can overwrite useful pre-trained knowledge. This is catastrophic forgetting — performance on the original task or general capabilities degrades. Mitigations include:

- **Small learning rates** — the most common defense
- **Fewer epochs** — fine-tune for 1–3 epochs, not hundreds
- **Regularization toward pre-trained weights** — add a penalty:

$$L_{\text{total}} = L_{\text{task}} + \lambda \|\theta - \theta_{\text{pretrained}}\|^2$$


This is called **L2-SP** or elastic weight consolidation (EWC) in more sophisticated variants.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is to let the model learn the new task without erasing what it already knew. The total loss **L_total** adds two pressures: **L_task** rewards getting the new examples right, while the penalty **λ‖θ − θ_pretrained‖²** measures how far the current weights **θ** have drifted from their original values and pushes back. The knob **λ** sets how hard that pull is — turn it up and the model barely moves from its starting skills; turn it down and it is free to explore the new task. This two-part loss is why the model can adapt while still remembering the general knowledge baked into its pre-trained weights, protecting against catastrophic forgetting.

- **Replay data** — mix in some pre-training data during fine-tuning

### Full Fine-Tuning vs. Alternatives

| Aspect | Full Fine-Tuning | LoRA / PEFT | Prompt Tuning |
|---|---|---|---|
| Parameters updated | All ($100\%$) | $< 1\%$ | $< 0.1\%$ |
| Storage per task | Full model copy | Small adapter | Tiny prompt |
| Data requirement | Moderate–High | Low–Moderate | Low |
| Performance ceiling | Highest | Close to full | Lower for hard tasks |
| Catastrophic forgetting risk | High | Low | Very low |

## Key Equations

### Standard Fine-Tuning Objective

This objective finds the parameter values that minimize the average loss over the labeled training examples, adapting the pre-trained model to the target task.

$$\theta^* = \arg\min_\theta \frac{1}{N} \sum_{i=1}^{N} \mathcal{L}(f_\theta(x_i), y_i)$$


Here $\theta$ includes all model parameters, $\mathcal{L}$ is the task loss (cross-entropy for classification, negative log-likelihood for generation), and $(x_i, y_i)$ are labeled examples from the target dataset.

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a teacher grading a stack of practice problems and wanting the student whose average mistakes are lowest. Each example contributes a loss **L(f_θ(xᵢ), yᵢ)** — how wrong the model is on that one pair — and averaging over all **N** examples gives the overall error. The model's goal is to find the weights **θ*** that make that average as small as possible; that is exactly what **argmin** means — search the space of weight settings and keep the one where the average loss bottoms out. In real training you don't brute-force the whole space; gradient descent hunts for that minimum step by step (see the next equation).

### Gradient Update

Gradient descent updates each parameter in the direction that reduces the loss, scaled by the learning rate.

$$\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Gradient Update, this is the rule for nudging the model after an error. It measures which direction would improve the result, then takes a controlled step so learning moves steadily instead of jumping around.


This simple update moves parameters toward lower loss; in practice, adaptive optimizers like AdamW refine it with momentum and per-parameter scaling.

In practice with AdamW:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$


This first-moment estimate tracks the moving average of gradients, analogous to momentum in SGD.




$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

This second-moment estimate tracks the moving average of squared gradients, adapting the learning rate per parameter.




$$\theta_t \leftarrow \theta_{t-1} - \eta \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    v_t tracks how "jumpy" each gradient has been lately — it's a running average of squared gradients.
    If a parameter's gradient is usually big, v_t will be big, so the step size η/√v_t shrinks —
    that parameter gets small careful steps. If gradients are small and consistent, v_t stays small
    and the step is larger. The update rule θ ← θ - η·(m̂/√v̂ + ε) + λθ combines three ideas:
    m̂ is momentum (past gradient direction), √v̂ + ε is the per-parameter speed limit, and λθ is
    weight decay — gently shrinking weights every step so they don't grow huge unless the data
    really wants them large.

This combines the bias-corrected momentum and adaptive learning rate with weight decay for the final parameter update.
where $g_t = \nabla_\theta \mathcal{L}$, $\hat{m}_t, \hat{v}_t$ are bias-corrected estimates, and $\lambda$ is the weight decay coefficient.

### Effective Number of Trainable Parameters

For a transformer with $L$ layers, hidden dimension $d$, and vocabulary $V$:

$$P_{\text{total}} = L(12d^2 + 13d) + Vd + d_{\text{out}}(d + 1)$$

For LLaMA-7B ($L=32$, $d=4096$, $V=32000$): approximately $6.7\text{B}$ parameters. Full fine-tuning updates all of them.

### Storage Cost

Each fine-tuned variant requires storing the full model. For a $\Phi$-parameter model stored in FP16:

$$\text{Storage per task} = 2\Phi \text{ bytes}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The parameter count formula adds up every weight matrix in every layer. Each transformer layer
    has attention and feed-forward weights totalling roughly 12d² numbers (d is the width of the
    model). Add the embedding table (V×d for every vocabulary word) and a small output head, and
    you get billions of numbers. Storage per task = 2Φ bytes because each number in FP16 takes
    2 bytes. LLaMA-7B has 7 billion weights × 2 bytes = 14 GB for ONE fine-tuned copy.
    If you fine-tune for 10 tasks you need 10 separate copies — 140 GB — which is why engineers
    prefer smaller parameter-efficient methods like LoRA.

LLaMA-7B requires $\approx 14\text{GB}$ per fine-tuned copy. With 10 tasks, that is $140\text{GB}$ — a major practical constraint that motivates parameter-efficient methods.

## Code Implementation

### Full Fine-Tuning with PyTorch

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, AdamW

def full_finetune(model_name, train_dataset, val_dataset, num_labels, epochs=3, lr=2e-5):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            inputs = tokenizer(batch["text"], padding=True, truncation=True,
                               return_tensors="pt").to(device)
            labels = batch["label"].to(device)

            outputs = model(**inputs, labels=labels)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                inputs = tokenizer(batch["text"], padding=True, truncation=True,
                                   return_tensors="pt").to(device)
                labels = batch["label"].to(device)
                outputs = model(**inputs)
                correct += (outputs.logits.argmax(-1) == labels).sum().item()
                total += labels.size(0)

        print(f"Epoch {epoch+1}: loss={total_loss/len(train_loader):.4f}, "
              f"val_acc={correct/total:.4f}")

    return model
```

### Parameter Counting Utility

```python
def count_trainable_params(model):
    """Count and display trainable vs frozen parameters."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    total = trainable + frozen
    print(f"Trainable: {trainable:,} ({100*trainable/total:.2f}%)")
    print(f"Frozen:    {frozen:,} ({100*frozen/total:.2f}%)")
    print(f"Total:     {total:,}")
    return trainable
```

### L2-SP Regularization (Penalizing Deviation from Pre-trained Weights)

```python
import copy

def finetune_with_l2sp(model, train_loader, optimizer, lambda_reg=0.1):
    """Fine-tune with L2 penalty toward pre-trained weights."""
    pretrained_state = copy.deepcopy(model.state_dict())

    model.train()
    for batch in train_loader:
        outputs = model(**batch)
        task_loss = outputs.loss

        # L2 penalty toward pre-trained weights
        reg_loss = 0
        for name, param in model.named_parameters():
            reg_loss += torch.norm(param - pretrained_state[name]) ** 2

        total_loss = task_loss + lambda_reg * reg_loss
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
```

## Interview Angle

**What interviewers ask:**
- "You have a pre-trained BERT and 10K labeled examples. Walk me through your fine-tuning setup." — They want to hear about learning rate choice, warmup, number of epochs, and evaluation strategy.
- "Your fine-tuned model performs well on the target task but terrible on the original task. What happened and how do you fix it?" — Catastrophic forgetting. Solutions: smaller LR, fewer epochs, regularization, or mix in pre-training data.
- "Why not just train from scratch?" — Data efficiency. Pre-trained models converge faster and generalize better with limited labeled data. Training from scratch requires orders of magnitude more data.
- "When would you choose full fine-tuning over LoRA?" — When you have sufficient data (tens of thousands of examples), compute budget, and need maximum performance. LoRA trades a small performance gap for massive savings in memory and storage.

**What they look for:**
- Principled learning rate selection (not just "I'd use 2e-5")
- Understanding that fine-tuning is not just "more training" — it requires different hyperparameters than pre-training
- Awareness of catastrophic forgetting and practical mitigations
- Knowledge of when full fine-tuning is overkill vs. necessary

## Common Follow-Up Questions

1. **How do you choose the learning rate?**

   Start with $1 \times 10^{-5}$ to $5 \times 10^{-5}$ for transformers. Run a learning rate finder (vary LR on a log scale, plot loss). If loss diverges, LR is too high. If loss barely decreases, LR is too low.
2. **How many epochs should you fine-tune for?**

   Typically 1–5 epochs for transformers. More epochs risks overfitting, especially with small datasets. Use early stopping on a validation set.
3. **What is discriminative learning rates?**

   Using different learning rates for different layer groups. Earlier layers (generic features) get smaller LR; later layers (task-specific features) get larger LR. Implemented via parameter groups in the optimizer.
4. **Can you fine-tune a model on a different modality?**

   Yes, but with modifications. For example, fine-tuning a language model for code requires a tokenizer extension and possibly embedding resizing. Cross-modal fine-tuning (e.g., vision-language) typically freezes most of the backbone.
5. **What happens if you fine-tune with too much data augmentation?**

   Augmentation acts as a regularizer. Too much can slow convergence or prevent the model from fitting the actual task distribution. Balance augmentation strength with dataset size.

## Common Mistakes & Misconceptions

- **Using the pre-training learning rate for fine-tuning.** Pre-training uses much higher LRs ($3 \times 10^{-4}$). Fine-tuning requires 10–100x smaller rates because the weights are already good — large updates destroy learned representations.
- **Fine-tuning for too many epochs.** Unlike training from scratch, more epochs almost always hurts. The model overfits quickly on small fine-tuning datasets. Stop at 1–3 epochs for most tasks.
- **Not using gradient clipping.** Pre-trained models can produce large gradient spikes when encountering out-of-distribution fine-tuning data. Clip gradients to norm 1.0 as a safety measure.
- **Forgetting to freeze layers for small datasets.** If you have fewer than 1,000 examples, consider freezing most of the model and only training the head. Full fine-tuning on tiny data guarantees overfitting.
- **Confusing fine-tuning with feature extraction.** Feature extraction freezes the backbone and only trains the head. Fine-tuning updates the backbone. These are different strategies for different data regimes, not interchangeable terms.

## Connections

- **[Transfer Learning](../../deep-learning/training-practices/transfer-learning.md)** — The broader framework that full fine-tuning sits within.
- **[LoRA & PEFT Methods](lora-peft.md)** — Parameter-efficient alternatives that avoid updating all weights.
- **[Instruction Tuning](instruction-tuning.md)** — A specific fine-tuning paradigm focused on following natural language instructions.
- **[RLHF & DPO](rlhf-dpo.md)** — Post-training alignment techniques applied after supervised fine-tuning.
- **[Learning Rate Schedules](../../deep-learning/optimization/learning-rate-schedules.md)** — Warmup and decay strategies critical to fine-tuning success.
- **[Adam & Beyond](../../deep-learning/optimization/adam-and-beyond.md)** — The optimizer family used in nearly all fine-tuning workflows.

## References

- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805) — Devlin et al., 2019
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) — Brown et al., 2020 (GPT-3)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Hu et al., 2021

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why must the learning rate for fine-tuning be 10-100x smaller than the pre-training learning rate?", "options": ["Smaller learning rates always train faster", "Pre-trained weights encode valuable general knowledge; large updates destroy these learned representations through catastrophic forgetting, so fine-tuning requires gentle adaptation", "The optimizer requires smaller learning rates for fine-tuning", "Smaller learning rates are required by the loss function"], "correct": 1, "explanation": "Pre-trained weights encode syntax, semantics, and world knowledge accumulated over massive training runs. A learning rate of 3e-4 (used in pre-training) would overwrite this knowledge. The 1e-5 to 5e-5 range preserves pre-trained representations while adapting to the target task."}, {"question": "What is the L2-SP regularization technique for mitigating catastrophic forgetting?", "options": ["It adds L2 regularization to prevent overfitting", "It adds a penalty term lambda * ||theta - theta_pretrained||^2 that penalizes deviation from pre-trained weights, keeping fine-tuned weights close to their original values", "It freezes all layers except the last one", "It doubles the learning rate for later layers"], "correct": 1, "explanation": "L2-SP (L2-SPace) adds a regularization term that penalizes the squared distance between current and pre-trained weights. This encourages the model to stay close to the pre-trained solution while still allowing task-specific adaptation. The hyperparameter lambda controls the strength of this constraint."}, {"question": "When should you choose full fine-tuning over parameter-efficient methods like LoRA?", "options": ["Always use full fine-tuning for best results", "When you have sufficient data (tens of thousands of examples), compute budget, and need maximum performance, as full fine-tuning updates all parameters and achieves the highest performance ceiling", "LoRA always matches full fine-tuning performance", "Full fine-tuning is only for research, not production"], "correct": 1, "explanation": "Full fine-tuning updates all parameters and achieves the highest performance ceiling, but requires significant compute and storage (one full model copy per task). LoRA updates less than 1% of parameters with near-full performance for many tasks. The choice depends on data availability, compute budget, and performance requirements."}, {"question": "What is the storage cost implication of full fine-tuning for multiple tasks?", "options": ["Storage is negligible", "Each fine-tuned variant requires a full model copy (e.g., 14GB for LLaMA-7B in FP16), so 10 tasks require 140GB of storage, motivating parameter-efficient methods for multi-task deployment", "Models can share parameters across tasks", "Storage cost is only relevant during training"], "correct": 1, "explanation": "Full fine-tuning creates a complete copy of all model weights for each task. For LLaMA-7B, this means ~14GB per task. With 10 downstream tasks, storage alone reaches 140GB. This is a major practical constraint that directly motivates LoRA and other PEFT methods that store only small adapters per task."}, {"question": "Why should you fine-tune for only 1-3 epochs rather than training for many epochs?", "options": ["More epochs always improve performance", "Unlike training from scratch, fine-tuning datasets are small relative to model capacity, so the model overfits quickly; 1-3 epochs with early stopping provides the best generalization", "The optimizer cannot run for more than 3 epochs", "GPU memory limits the number of epochs"], "correct": 1, "explanation": "Fine-tuning datasets are typically orders of magnitude smaller than pre-training data. With a model that has billions of parameters, even 1-3 passes through a small dataset can lead to overfitting. More epochs almost always hurts generalization. Use early stopping on a validation set to find the optimal stopping point."}]'></div>

<div class="flashcard-deck" data-deck-id="full-fine-tuning" data-cards='[
  {"front": "Why must the learning rate for fine-tuning be 10-100x smaller than pre-training?", "back": "Pre-trained weights encode valuable general knowledge. A pre-training LR of 3e-4 would overwrite this knowledge. Gentle adaptation with 1e-5 to 5e-5 preserves these representations while adapting to the target task."},
  {"front": "What is L2-SP regularization for mitigating catastrophic forgetting?", "back": "L2-SP adds a penalty lambda * ||theta - theta_pretrained||^2 penalizing deviation from pre-trained weights. This encourages staying close to the pre-trained solution while still allowing task-specific adaptation."},
  {"front": "When should you choose full fine-tuning over parameter-efficient methods like LoRA?", "back": "When you have sufficient data (tens of thousands of examples), compute budget, and need maximum performance. Full fine-tuning updates all parameters and achieves the highest performance ceiling."},
  {"front": "Why is warmup important in fine-tuning?", "back": "Warmup prevents large gradient updates in early steps from disrupting pre-trained weights. The LR ramps from near zero to peak over the warmup steps, allowing the optimizer statistics to stabilize before taking full steps."},
  {"front": "How do you choose the learning rate for fine-tuning a transformer?", "back": "Start with 1e-5 to 5e-5. Run a learning rate finder over a log scale and plot loss. If loss diverges, the LR is too high. If loss barely decreases, the LR is too low."},
  {"front": "What is the storage cost of full fine-tuning for multi-task serving?", "back": "Each fine-tuned variant requires storing the full model. For LLaMA-7B in FP16: ~14GB per copy. With 10 tasks, that is 140GB - a major practical constraint motivating parameter-efficient methods."},
  {"front": "What is discriminative learning rates in fine-tuning?", "back": "Using different learning rates for different layer groups. Earlier layers (generic features) get smaller LR; later layers (task-specific features) get larger LR. Implemented via parameter groups in the optimizer."}
]'></div>
