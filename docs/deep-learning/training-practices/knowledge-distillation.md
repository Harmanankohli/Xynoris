---
title: "Knowledge Distillation"
tags:
  - deep-learning
  - training-practices
  - knowledge-distillation
  - model-compression
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Knowledge Distillation

Knowledge distillation transfers the "knowledge" of a large, accurate model (teacher) into a smaller, faster model (student). The key insight: the teacher's soft probability outputs carry richer information than hard labels — they reveal which classes are similar, which are ambiguous, and how the model "thinks" about each example.

## TL;DR

Distillation is a primary strategy for reducing serving costs — a 7B student that captures 80% of a 70B teacher's capability at 10× lower cost is often the right production choice. Classic knowledge distillation (Hinton et al., 2015) trains a student model to match the teacher's softened outputs, using a temperature-scaled softmax to reveal inter-class relationships ("dark knowledge"). The student loss combines cross-entropy on hard labels with KL divergence on the teacher's softened distribution. Beyond logit matching, feature and attention distillation transfer intermediate representations. In the LLM era, distillation takes new forms: SFT on teacher-generated outputs, on-policy sequence-level distillation, and logit-level distillation for proprietary models.

## Intuition

A teacher who says "this image is a cat" gives you one bit of information. A teacher who says "this is 90% cat, 8% dog, 2% fox" gives you much more — you learn that cats are similar to dogs, that this particular image has some dog-like features, and that foxes are a distant third. The soft probabilities encode the teacher's learned "dark knowledge" about the structure of the problem.

Temperature scaling amplifies these soft probabilities. At temperature $T=1$, the teacher might output $[0.95, 0.03, 0.02]$. At $T=5$, it becomes $[0.45, 0.30, 0.25]$ — the relative differences between the non-target classes become much more visible.

## How It Works

### Classic Knowledge Distillation

The student is trained with a combined loss:

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{CE}}(y, \hat{y}_s) + (1 - \alpha) \cdot T^2 \cdot D_{\text{KL}}\left(\sigma(z_t/T) \| \sigma(z_s/T)\right)$$
<!-- eli5-skip: notation restatement -->

where:
- $z_s, z_t$: student and teacher logits
- $\sigma(z/T)$: softmax with temperature $T$
- $y$: hard labels
- $\hat{y}_s$: student predictions
- $\alpha$: balancing coefficient (typically 0.1–0.5)
- $T^2$: gradient scaling factor (compensates for temperature-induced gradient shrinkage)

```mermaid
graph LR
    A[Input x] --> B[Teacher Model]
    A --> C[Student Model]
    B --> D["Soft Labels σ(z_t/T)"]
    C --> E["Student Output σ(z_s/T)"]
    D --> F[KL Divergence Loss]
    E --> F
    C --> G[Hard Prediction]
    H[Ground Truth y] --> I[CE Loss]
    G --> I
    F --> J["Combined Loss (α·CE + (1-α)·T²·KL)"]
    I --> J
```

### Temperature Scaling

The softmax with temperature:

$$p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$
<!-- eli5-skip: notation restatement -->

- $T = 1$: Standard softmax (peaked)
- $T > 1$: Softer distribution (reveals dark knowledge)
- $T \to \infty$: Uniform distribution
- $T \to 0$: Hard argmax

Typical values: $T \in [3, 20]$. Higher $T$ reveals more inter-class structure but also amplifies noise.

### Feature Distillation

Instead of matching only the final logits, match intermediate representations:

$$\mathcal{L}_{\text{feat}} = \sum_l \|f_l^{\text{student}}(x) - g_l(f_l^{\text{teacher}}(x))\|^2$$
<!-- eli5-skip: notation restatement -->

where $g_l$ is an adaptation layer (linear projection) to align dimensions between teacher and student feature maps at layer $l$.

**FitNets** (Romero et al., 2015) pioneered this: the student's early layers are trained to match the teacher's middle layers, forcing the student to learn a more compact but informative representation.

### Attention Distillation

Transfer the teacher's attention patterns:

$$\mathcal{L}_{\text{attn}} = \sum_l \|A_l^{\text{student}} - A_l^{\text{teacher}}\|^2$$
<!-- eli5-skip: notation restatement -->

where $A_l$ is the attention map at layer $l$. This is particularly effective for transformer-based models, where attention patterns encode important structural knowledge about token relationships.

### Self-Distillation

The teacher and student are the same architecture. Methods include:

- **Label smoothing via distillation**: Use a previous checkpoint as the teacher
- **Born-again networks**: Train a model, use it as teacher, train a new model of the same size — the student often outperforms the teacher
- **Online distillation**: Teacher and student train simultaneously (e.g., Deep Mutual Learning)

The surprising finding: the student can exceed the teacher because the soft labels provide a smoother training signal than hard labels, acting as an implicit regularizer.

### LLM-Era Distillation

The landscape has shifted from logit-matching to several distinct approaches:

```mermaid
graph TD
    A[LLM Distillation] --> B[Logit Distillation]
    A --> C[SFT on Outputs]
    A --> D[On-Policy Distillation]
    A --> E[RL-Based Distillation]

    B --> B1[Match teacher token probabilities]
    B --> B2["Requires access to teacher logits"]
    C --> C1[Generate from teacher]
    C --> C2[Train student with SFT]
    C --> C3["Simple, widely used (Alpaca, Vicuna)"]
    D --> D1[Student generates, teacher scores]
    D --> D2["Student stays on-policy"]
    D --> D3["Avoids distribution shift"]
    E --> E1[DPO/KTO with teacher as preference]
    E --> E2["Aligns student to teacher behavior"]
```

**SFT on teacher outputs**: Generate responses from the teacher (GPT-4, Claude), fine-tune the student on these (response, instruction) pairs. This is the approach behind Alpaca, Vicuna, and many open-source models. Simple but suffers from distribution shift — the student never sees its own errors during training.

**Logit distillation**: Match the teacher's per-token probability distribution. Requires API access to teacher logits (available from some providers, not others). Preserves more information than SFT-on-outputs because it captures the teacher's uncertainty.

**On-policy distillation**: The student generates continuations, and the teacher provides token-level probabilities or sequence-level scores. The student learns from its own distributions, avoiding the distribution mismatch. KD-DPO and similar methods combine distillation with preference optimization.

### Distillation for Serving Cost

The economic argument is compelling:

| Scenario | Params | Latency | Quality (relative) |
|----------|--------|---------|-------------------|
| Teacher (70B) | 70B | ~100ms | 100% |
| Student (7B) without KD | 7B | ~15ms | ~75% |
| Student (7B) with KD | 7B | ~15ms | ~85-90% |

Distillation closes much of the quality gap between teacher and student while preserving the inference cost savings. In production, a 10× cost reduction with 90% quality retention is often the optimal tradeoff.

## Key Equations

### Standard KD Loss

The standard KD loss combines the hard label cross-entropy with a soft target KL divergence.

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{CE}}(y, \hat{y}_s) + (1 - \alpha) \cdot T^2 \cdot D_{\text{KL}}\left(\sigma(z_t/T) \| \sigma(z_s/T)\right)$$
<!-- eli5-skip: notation restatement -->

The temperature parameter controls how much the student focuses on fine-grained differences between classes.

### Temperature-Scaled Softmax

The temperature-scaled softmax flattens or sharpens the probability distribution.

$$p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$
<!-- eli5-skip: notation restatement -->

Higher temperatures produce softer probability distributions that reveal inter-class similarities.

### KL Divergence Between Soft Distributions

The KL divergence measures how much information is lost when using the student distribution to approximate the teacher.

$$D_{\text{KL}}(p_t \| p_s) = \sum_i p_t^{(i)} \log \frac{p_t^{(i)}}{p_s^{(i)}}$$
<!-- eli5-skip: notation restatement -->

This divergence is the core of the distillation loss, penalizing mismatches between teacher and student probabilities.

### Feature Distillation Loss

Feature distillation matches intermediate representations between student and teacher.

$$\mathcal{L}_{\text{feat}} = \sum_l \|g_l(f_l^{\text{student}}(x)) - f_l^{\text{teacher}}(x)\|^2$$
<!-- eli5-skip: notation restatement -->

The loss encourages the student's hidden states to align with the teacher's.

### On-Policy Sequence-Level KD

In on-policy sequence-level KD, the student learns from the teacher's sampled outputs.

$$\mathcal{L}_{\text{seq}} = -\sum_{t=1}^{T} \log p_{\text{student}}(y_t^{\text{teacher}} | y_{<t}^{\text{teacher}}, x)$$
<!-- eli5-skip: notation restatement -->

where $y^{\text{teacher}}$ is sampled from the teacher's distribution given the student's prefix.

## Code Implementation

### Knowledge Distillation Loss in PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class KDLoss(nn.Module):
    """Knowledge distillation loss: CE on hard labels + KL on soft labels."""

    def __init__(self, alpha=0.5, temperature=4.0):
        super().__init__()
        self.alpha = alpha
        self.T = temperature
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, labels):
        """
        Args:
            student_logits: (batch, num_classes) raw logits from student
            teacher_logits: (batch, num_classes) raw logits from teacher
            labels: (batch,) ground truth class indices
        """
        # Hard label loss
        loss_ce = self.ce_loss(student_logits, labels)

        # Soft label loss (KL divergence)
        p_teacher = F.log_softmax(teacher_logits / self.T, dim=-1)
        p_student = F.log_softmax(student_logits / self.T, dim=-1)
        loss_kl = F.kl_div(p_student, p_teacher, log_target=True, reduction='batchmean')

        # Combined loss (T^2 scaling compensates for gradient magnitude)
        loss = self.alpha * loss_ce + (1 - self.alpha) * (self.T ** 2) * loss_kl
        return loss


class DistillationTrainer:
    """Minimal distillation training loop."""

    def __init__(self, teacher, student, optimizer, alpha=0.5, temperature=4.0):
        self.teacher = teacher
        self.student = student
        self.optimizer = optimizer
        self.kd_loss = KDLoss(alpha=alpha, temperature=temperature)

        # Freeze teacher
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

    def train_step(self, inputs, labels):
        self.student.train()

        with torch.no_grad():
            teacher_logits = self.teacher(inputs)

        student_logits = self.student(inputs)
        loss = self.kd_loss(student_logits, teacher_logits, labels)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()


# Example usage
teacher = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 10))
student = nn.Sequential(nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))

optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
trainer = DistillationTrainer(teacher, student, optimizer, alpha=0.3, temperature=5.0)

# Simulated training
for epoch in range(5):
    x = torch.randn(32, 784)
    y = torch.randint(0, 10, (32,))
    loss = trainer.train_step(x, y)
    print(f"Epoch {epoch}: loss={loss:.4f}")
```

## Interview Angle

**What interviewers ask:**

- "How does knowledge distillation work?" — Train a small student model to match the soft outputs of a large teacher. The teacher's soft probabilities (at elevated temperature) encode richer information than hard labels — they reveal class similarities, ambiguities, and the teacher's learned structure. The loss combines cross-entropy on hard labels with KL divergence on softened distributions.
- "When is distillation better than fine-tuning?" — When you need a smaller model for serving efficiency and the teacher is significantly better than what you could train from scratch. Also when you have a proprietary teacher (API access) and want to transfer its capability to an open-source student. Fine-tuning adapts a model to a task; distillation compresses knowledge into a smaller model.
- "Why does temperature scaling help?" — At $T=1$, the teacher's softmax is often very peaked (e.g., [0.99, 0.005, 0.005]), giving the student almost no information about inter-class relationships. Higher $T$ softens the distribution, revealing the "dark knowledge" — which wrong answers are more plausible, which classes are similar. The $T^2$ factor in the loss compensates for the gradient magnitude reduction caused by softening.
- "What is dark knowledge?" — The information in the teacher's soft targets beyond the correct label. For an image of a BMW, the teacher might assign 0.001 to garbage truck and 0.00001 to carrot — this tells the student that BMWs are more similar to trucks than to vegetables. This relative ordering among wrong classes encodes the teacher's learned structure.
- "How is distillation used in the LLM era?" — Three main approaches: (1) SFT on teacher-generated outputs (Alpaca-style), simple but suffers from distribution shift; (2) logit distillation, requires teacher API access but preserves more information; (3) on-policy distillation, student generates and teacher scores, avoiding distribution mismatch. DPO with teacher preferences is a hybrid approach.
- "Can the student outperform the teacher?" — Yes, in some cases. Self-distillation (born-again networks) shows that soft labels act as implicit regularization, smoothing the loss landscape. The student can generalize better than the teacher because it learns from a smoother training signal.

**What they look for:**

- Clear explanation of the temperature mechanism and why it helps
- Understanding of the loss function (why $T^2$ scaling, why KL divergence)
- Knowledge of both classic and LLM-era distillation approaches
- Practical judgment: when to distill vs train from scratch vs fine-tune

## Common Mistakes & Misconceptions

- **Forgetting the $T^2$ gradient scaling**: Without it, the KL loss gradient shrinks as $T$ increases, making the soft label term negligible. The $T^2$ factor ensures the soft label loss contributes meaningfully regardless of temperature.
- **Using a too-weak teacher**: If the teacher isn't significantly better than the student, there's nothing useful to transfer. The teacher should have substantially higher accuracy or richer representations.
- **Ignoring distribution shift in SFT-on-outputs**: When the student only sees teacher-generated text, it never learns to recover from its own errors. On-policy distillation (student generates, teacher corrects) addresses this.
- **Assuming distillation always helps**: For simple tasks where the student can already achieve near-perfect accuracy, distillation adds complexity without benefit. It's most valuable when there's a significant quality gap.
- **Not freezing the teacher**: If teacher parameters receive gradients, the teacher can degrade during training. Always freeze the teacher and run it in eval mode.

### Distillation Approach Comparison

| Approach | Requires Teacher Logits? | Distribution Shift? | Information Preserved | Typical Use |
|----------|--------------------------|--------------------|-----------------------|-------------|
| **Classic KD (logits)** | Yes | No | High (full distribution) | Same-model compression |
| **SFT on outputs** | No | Yes | Medium (single sample) | LLM distillation (Alpaca) |
| **On-policy distillation** | Yes (or API) | No | High (student's own context) | LLM alignment |
| **Feature distillation** | Yes (intermediate) | No | Very high (representations) | Model compression |
| **Self-distillation** | Same model | No | Implicit regularization | Generalization boost |

## Connections

- **[Transfer Learning](transfer-learning.md)**: Distillation is a form of transfer learning where the "source" is the teacher model's knowledge rather than a pretrained checkpoint. Both aim to leverage existing knowledge for better performance.
- **[Regularization](../../ml-fundamentals/regularization.md)**: Soft labels from distillation act as implicit regularization, similar to label smoothing. Both prevent the student from becoming overconfident.
- **[Transformers](../architectures/transformers.md)**: DistilBERT and TinyBERT apply knowledge distillation to compress transformer models, reducing the number of layers and parameters while retaining most of the performance.
- **[Model Explainability](../../ml-fundamentals/model-explainability.md)**: Understanding what the teacher has learned (via explanations) can inform better distillation strategies — which layers to match, which features matter most.
- **[Mixed Precision](mixed-precision.md)**: Both distillation and mixed precision reduce inference cost. They're complementary — you can distill a model and then run it in FP16 for further savings.

## Where to go next

- Continue your journey with [Model Compression & Quantization](../../genai/inference-optimization/quantization.md)
- Explore [Transfer Learning](transfer-learning.md)
- See [Serving Frameworks](../../genai/inference-optimization/serving-frameworks.md)

## Knowledge Check

??? question "Why does the teacher's soft output contain more information than hard labels?"
    Hard labels provide only the correct class (one-hot). Soft labels provide the teacher's probability distribution over all classes, which encodes "dark knowledge" — which wrong classes are more plausible, which classes are similar, and how the teacher handles ambiguity. For example, a 90% cat / 8% dog / 2% truck output tells the student that cats and dogs are similar, while a hard "cat" label provides no such information.

??? question "Why do we multiply the KL loss by T²?"
    When temperature $T$ increases, the softmax outputs become softer (closer to uniform). This shrinks the gradient magnitude of the KL divergence by approximately $1/T^2$. Multiplying by $T^2$ compensates for this shrinkage, ensuring the soft label loss contributes meaningfully to the total loss regardless of the temperature setting.

??? question "What is the difference between logit distillation and SFT-on-outputs for LLMs?"
    Logit distillation matches the teacher's per-token probability distribution, requiring access to the teacher's logits. SFT-on-outputs generates responses from the teacher and trains the student with standard next-token prediction. Logit distillation preserves more information (the teacher's uncertainty) but requires API access to logits. SFT is simpler but suffers from distribution shift — the student never sees its own errors during training.

??? question "Can a student outperform its teacher through distillation? Why?"
    Yes. The teacher's soft labels act as implicit regularization, smoothing the loss landscape and preventing the student from becoming overconfident. In self-distillation (born-again networks), the student trained on the teacher's soft labels often outperforms the original teacher because it learns from a smoother training signal. This is analogous to how label smoothing improves generalization.

??? question "When would you choose distillation over fine-tuning a smaller model from scratch?"
    When you have access to a high-quality teacher that captures knowledge your training data alone cannot provide, when the task is complex enough that training a small model from scratch would underperform, or when you need to compress a proprietary model's capability into an open-source model for deployment. Fine-tuning is better when you have sufficient data and compute to train the small model directly.
