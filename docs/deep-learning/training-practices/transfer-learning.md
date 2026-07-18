---
title: Transfer Learning
tags:
  - training-practices
  - "difficulty: intermediate"
  - "company: google"
  - "company: openai"
  - "company: meta"
last_reviewed: 2026-07
---

# Transfer Learning

## Transfer Strategies

```mermaid
flowchart LR
    Pretrained["Pre-trained Model"] --> FE["Feature Extraction<br/>Freeze backbone"]
    Pretrained --> FT["Full Fine-Tune<br/>Update all"]
    Pretrained --> PEFT["PEFT<br/>LoRA, Adapters"]
    FE --> Small["Small dataset"]
    FT --> Large["Large dataset"]
    PEFT --> Efficient["Efficient adaptation"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Training from scratch is prohibitively expensive for most practitioners — transfer learning reuses a model trained on a large source dataset as the starting point for a new task with limited data. It is the default approach in modern deep learning, from ImageNet-pretrained CNNs to fine-tuned large language models.

## Intuition

Imagine you already speak Spanish and want to learn Italian. You do not start from zero; you already understand grammar structures, verb conjugations, and Romance language vocabulary. You only need to learn the differences. Transfer learning applies the same principle: knowledge gained from solving one problem transfers to a related problem.

A model trained on ImageNet has learned to detect edges, textures, shapes, and object parts. When you adapt it to classify medical images, those low-level and mid-level features are already useful. You only need to adjust the higher-level features specific to your domain.

!!! tip "Analogy"
    Transfer learning is like hiring an experienced employee and training them on your company's specifics, instead of hiring someone with no work experience and teaching them everything from scratch.

```mermaid
stateDiagram-v2
    [*] --> Pretrained: Train on source domain
    Pretrained --> Frozen: Freeze backbone layers
    Frozen --> NewHead: Replace classifier head
    NewHead --> FineTuned: Train new head
    FineTuned --> FullFT: Unfreeze all layers
    FullFT --> Adapted: Fine-tune entire model
    Adapted --> [*]: Deploy to target task
    NewHead --> [*]: Direct deployment
```

## How It Works

### Step 1: Choose a Pre-trained Model

Select a model trained on a large dataset relevant to your domain. Common choices:
- **Vision:** ResNet, EfficientNet, ViT (trained on ImageNet or LAION)
- **NLP:** BERT, GPT, T5, LLaMA (trained on large text corpora)
- **Audio:** Wav2Vec, Whisper (trained on audio data)

### Step 2: Feature Extraction (Freeze the Backbone)

Use the pre-trained model as a fixed feature extractor. Replace the final classification head with a new one matching your task's number of classes. Freeze all pre-trained layers so their weights are not updated.

This approach works well when your dataset is small and similar to the source domain.

### Step 3: Fine-Tuning (Unfreeze Some or All Layers)

Allow some or all pre-trained layers to be updated with a small learning rate. Typically, you fine-tune the later layers (task-specific features) more than the earlier layers (generic features like edges and textures).

**Strategies:**
- **Gradual unfreezing:** Start by training only the new head, then unfreeze one layer group at a time from top to bottom
- **Discriminative learning rates:** Use smaller learning rates for earlier layers, larger rates for later layers
- **Full fine-tuning:** Unfreeze everything with a single small learning rate

### Step 4: Domain Adaptation (When Needed)

If the source and target domains differ significantly, additional techniques like domain-adversarial training or feature alignment may be needed.

## Visual Explanation

```mermaid
graph TD
    subgraph "Pre-trained Model (Source Task)"
        A[Input] --> L1[Conv Layer 1 - Edges]
        L1 --> L2[Conv Layer 2 - Textures]
        L2 --> L3[Conv Layer 3 - Parts]
        L3 --> L4[Conv Layer 4 - Objects]
        L4 --> H1["Head: 1000 ImageNet Classes"]
    end
    subgraph "Transfer Learning (Target Task)"
        A2[Input] --> F1[Frozen Conv 1]
        F1 --> F2[Frozen Conv 2]
        F2 --> F3[Frozen Conv 3]
        F3 --> T1[Conv 4 - Fine-tuned]
        T1 --> H2["New Head: 10 Medical Classes"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **Feature Extraction (Frozen Backbone):**

$$\hat{y} = W_{\text{new}} \cdot f_{\theta_{\text{frozen}}}(x) + b_{\text{new}}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **f_{θ_frozen}(x)** is the pre-trained network's output for input **x** — a vector of learned features (e.g., a 2048-d embedding from ResNet). **θ_frozen** means these weights are locked — no gradients flow back into them. **W_new** and **b_new** are a new linear layer on top, the only parameters being trained. The pre-trained network is a fixed feature extractor; only the new classification head adapts to the target task. This works well when the source and target domains are similar.

   - $f_{\theta_{\text{frozen}}}(x)$: output of the frozen pre-trained feature extractor
   - $W_{\text{new}}, b_{\text{new}}$: trainable parameters of the new classification head
   - Only $W_{\text{new}}, b_{\text{new}}$ receive gradient updates

2. **Fine-Tuning with Discriminative Learning Rates:**

$$\theta_\ell \leftarrow \theta_\ell - \alpha_\ell \nabla_{\theta_\ell} L$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **θ_ℓ** is the parameter vector for layer **ℓ**. **∇_{θ_ℓ}L** is the gradient of the task loss with respect to layer **ℓ**'s parameters. **α_ℓ** is the learning rate specific to layer **ℓ**. The key idea: early layers (low **ℓ**) learned general features (edges, textures) and should change slowly — so **α_1** is small. Later layers (high **ℓ**) learned task-specific features and may need to adapt more — so **α_L** is larger. This prevents destroying the generic early features while allowing task-specific adaptation at the top.

   - $\theta_\ell$: parameters of layer $\ell$
   - $\alpha_\ell$: layer-specific learning rate, typically $\alpha_1 < \alpha_2 < \dots < \alpha_L$ (earlier layers learn slower)
   - $L$: task loss on the target dataset

3. **Effective Data Multiplier:**

$$D_{\text{eff}} \approx D_{\text{source}} + \beta \cdot D_{\text{target}}$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **D_source** is the information baked into the pre-trained weights from the source dataset (e.g., ImageNet). **D_target** is the size of your target dataset. **β > 1** captures the multiplier effect of transfer — each target example is worth more than if you trained from scratch, because the pre-trained features already provide a strong starting point. This is a rough conceptual formula, not a precise calculation, but it captures why transfer learning dramatically reduces the target data needed.

   - $D_{\text{source}}$: information from the source task (implicit in pre-trained weights)
   - $D_{\text{target}}$: target dataset size
   - $\beta > 1$: transfer amplification factor (transfer makes each target sample more valuable)

4. **Freezing Threshold Heuristic:**

$$\text{Freeze layers if } \frac{D_{\text{target}}}{D_{\text{source}}} < \tau$$

<!-- eli5-skip: explained in prose above -->

   ???+ eli5 "🧸 Explain Like I'm 5"
       **D_target / D_source** is the ratio of your target dataset size to the source dataset size. **τ** (tau) is a threshold — empirically around 0.1. If you have 1% as much data as the source was trained on, fine-tuning all layers risks catastrophic forgetting and overfitting. Freezing the backbone preserves the general features learned from the large source dataset. The rule: the smaller your target dataset relative to the source, the more layers you should freeze.

   - If target data is much smaller than source data, freeze more layers to prevent overfitting
   - $\tau$: empirical threshold (often around 0.1)

## Code Implementation

### Using PyTorch

```python
import torch
import torch.nn as nn
from torchvision import models

# --- Feature Extraction (frozen backbone) ---
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Freeze all layers
for param in model.parameters():
    param.requires_grad = False

# Replace classification head
num_classes = 10
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Only model.fc parameters will be updated
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)

# --- Fine-Tuning (gradual unfreezing) ---
def unfreeze_layers(model, num_layers_to_unfreeze):
    """Unfreeze the last N parameter groups."""
    params = list(model.parameters())
    for param in params[-num_layers_to_unfreeze:]:
        param.requires_grad = True

# Start: train head only
optimizer = torch.optim.Adam([
    {"params": model.fc.parameters(), "lr": 1e-3},
])

# After N epochs, unfreeze last block with lower LR
unfreeze_layers(model, 10)
optimizer = torch.optim.Adam([
    {"params": model.layer4.parameters(), "lr": 1e-4},
    {"params": model.fc.parameters(), "lr": 1e-3},
])

# --- Full fine-tuning with discriminative LR ---
model_full = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model_full.fc = nn.Linear(model_full.fc.in_features, num_classes)

optimizer = torch.optim.Adam([
    {"params": model_full.layer1.parameters(), "lr": 1e-5},
    {"params": model_full.layer2.parameters(), "lr": 1e-5},
    {"params": model_full.layer3.parameters(), "lr": 1e-4},
    {"params": model_full.layer4.parameters(), "lr": 1e-4},
    {"params": model_full.fc.parameters(), "lr": 1e-3},
], weight_decay=1e-4)
```

### From Scratch (NumPy)

```python
import numpy as np

class TransferLinearHead:
    """New classification head to attach to a frozen feature extractor."""
    def __init__(self, feature_dim, num_classes, lr=1e-3):
        self.W = np.random.randn(feature_dim, num_classes) * np.sqrt(2.0 / feature_dim)
        self.b = np.zeros(num_classes)
        self.lr = lr
        self.features = None

    def forward(self, features):
        self.features = features
        return features @ self.W + self.b

    def backward(self, grad_output):
        batch_size = grad_output.shape[0]
        grad_W = (self.features.T @ grad_output) / batch_size
        grad_b = grad_output.mean(axis=0)
        self.W -= self.lr * grad_W
        self.b -= self.lr * grad_b


def cosine_similarity(a, b):
    """Measure feature transferability between source and target."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


def select_finetuning_strategy(target_size, source_size):
    """Heuristic for choosing transfer strategy based on data availability."""
    ratio = target_size / source_size
    if ratio < 0.01:
        return "feature_extraction"  # Freeze everything, train head only
    elif ratio < 0.1:
        return "gradual_unfreeze"    # Unfreeze top layers gradually
    else:
        return "full_finetune"       # Unfreeze all with small LR
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - When to use feature extraction vs. fine-tuning (dataset size and similarity to source domain)
    - Why earlier layers transfer better than later layers (they capture generic features)
    - How discriminative learning rates prevent catastrophic forgetting
    - The relationship between transfer learning and foundation models / LLMs
    - Practical considerations: freezing batch norm layers, choosing which layers to unfreeze

**Common question phrasings:**

- "You have 500 labeled medical images. How do you build a classifier?"
- "Explain the difference between feature extraction and fine-tuning."
- "When does transfer learning fail?"
- "How does fine-tuning a language model relate to transfer learning?"

## Common Follow-Up Questions

- **Q: When does transfer learning hurt performance?**
  A: When the source and target domains are very different (e.g., natural images to spectrograms), the pre-trained features may be irrelevant or even harmful (negative transfer). In such cases, training from scratch or using domain-specific pre-training is better.

- **Q: How do you handle different input sizes when transferring?**
  A: For CNNs, you can replace or adapt the stem layer. For transformers, you can interpolate positional embeddings to match the new sequence length.

- **Q: What is the difference between fine-tuning and prompt tuning?**
  A: Fine-tuning updates model weights. Prompt tuning keeps the model frozen and only optimizes a small set of continuous prompt embeddings. Prompt tuning is more parameter-efficient but may underperform on distant tasks.

- **Q: How does transfer learning relate to multi-task learning?**
  A: Both share representations across tasks. Transfer learning is sequential (source then target), while multi-task learning trains on all tasks simultaneously. Transfer learning is more common when the source dataset is much larger than the target.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Using too high a learning rate when fine-tuning. Pre-trained weights are already good; a large learning rate can destroy useful representations (catastrophic forgetting).
    - **Mistake:** Not freezing batch normalization layers during fine-tuning on small datasets. BN running statistics can shift dramatically with small batches, degrading performance.
    - **Mistake:** Assuming transfer always helps. Negative transfer is real — if domains are unrelated, pre-trained features may be useless.
    - **Mistake:** Replacing the entire classifier head without matching the feature dimension. The new head's input dimension must match the backbone's output dimension.
    - **Mistake:** Fine-tuning all layers on a tiny dataset. This is the fastest path to overfitting. Freeze more layers when data is limited.

## Connections

- **Prerequisite:** [CNNs](../architectures/cnns.md), [Transformers](../architectures/transformers.md), [Loss Functions](../neural-network-basics/loss-functions.md)
- **Related:** [Data Augmentation](./data-augmentation.md), [Learning Rate Schedules](../optimization/learning-rate-schedules.md), [Weight Initialization](../neural-network-basics/weight-initialization.md)
- **Next:** [Distributed Training](./distributed-training.md), [Mixed Precision Training](./mixed-precision.md)
- **Related (research frontier):** [Transfer Learning Theory](transfer-learning-theory.md) — deep dive into negative transfer, domain adaptation, and the foundation model adaptation continuum.
- **Related (research frontier):** [Continual Learning](continual-learning.md) — learning new tasks without forgetting, critical for production LLMs and AI agents.
- **Related:** [Meta-Learning](meta-learning.md) — learning to learn, where transfer happens at the algorithm level (learning a learning procedure) rather than at the feature level.
- **Related:** [Multi-Task Learning](multi-task-learning.md) — simultaneous transfer across multiple related tasks, sharing representations through shared bottoms or expert networks.

## References

- [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792) — Yosinski et al., 2014
- [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146) — Howard & Ruder, 2018
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805) — Devlin et al., 2019
- [An Image is Worth 16x16 Words: Transformers for Image Recognition](https://arxiv.org/abs/2010.11929) — Dosovitskiy et al., 2020

## Where to go next

- Continue your journey with [Self-Supervised Learning](self-supervised-learning.md)
- Explore [Knowledge Distillation](knowledge-distillation.md)
- See [Fine-Tuning Strategies](../../genai/post-training/post-training-pipeline.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why do earlier layers of a pre-trained CNN transfer better to new tasks than later layers?", "options": ["Earlier layers have fewer parameters", "Earlier layers capture generic features like edges and textures that are useful across domains, while later layers capture task-specific features", "Later layers are more affected by vanishing gradients", "Earlier layers use larger learning rates during pre-training"], "correct": 1, "explanation": "Earlier layers learn low-level, domain-general features (edges, textures, color patterns) that are broadly useful. Later layers learn high-level, task-specific features (e.g., dog ears, car wheels) that may not transfer to a different domain. This is why gradual unfreezing starts from the top."}, {"question": "When should you use feature extraction (frozen backbone) vs. fine-tuning?", "options": ["Always fine-tune for best results", "Feature extraction when the target dataset is small and similar to the source; fine-tuning when the target dataset is larger or more different from the source", "Feature extraction is only for transformers, fine-tuning is for CNNs", "There is no practical difference between the two approaches"], "correct": 1, "explanation": "With a small, similar dataset, the pre-trained features are already relevant and fine-tuning risks overfitting. With a larger or more different dataset, the model needs to adapt its features to the new domain. The freezing threshold heuristic D_target/D_source < τ guides this decision."}, {"question": "What is catastrophic forgetting in the context of transfer learning?", "options": ["The model forgets how to do the source task during evaluation", "A high learning rate during fine-tuning destroys the useful pre-trained representations, causing the model to perform poorly on both source and target tasks", "The model overfits to the validation set", "The loss function becomes non-differentiable"], "correct": 1, "explanation": "Catastrophic forgetting occurs when fine-tuning with too high a learning rate overwrites the pre-trained weights, destroying useful representations learned from the source task. This is why discriminative learning rates (smaller for earlier layers) and gradual unfreezing are standard practices."}, {"question": "What is the difference between fine-tuning and prompt tuning for large language models?", "options": ["They are the same technique with different names", "Fine-tuning updates model weights; prompt tuning keeps the model frozen and only optimizes continuous prompt embeddings", "Prompt tuning always outperforms fine-tuning", "Fine-tuning only works for classification tasks"], "correct": 1, "explanation": "Fine-tuning updates the model&#39;s weight parameters on the target task. Prompt tuning freezes the model entirely and learns a small set of continuous prompt embeddings that steer the model&#39;s behavior. Prompt tuning is more parameter-efficient but may underperform on tasks very different from the pre-training objective."}, {"question": "Why should you freeze batch normalization layers during fine-tuning on small datasets?", "options": ["BN layers have too many parameters to update", "BN running statistics (mean and variance) can shift dramatically with small batches during fine-tuning, degrading the statistics learned during pre-training", "BN layers are not differentiable", "Freezing BN reduces training time significantly"], "correct": 1, "explanation": "Batch normalization tracks running mean and variance statistics. With small batches during fine-tuning, these statistics are noisy and can shift dramatically from the stable values accumulated during pre-training on a large dataset. Freezing BN layers preserves the pre-trained statistics."}]'></div>

<div class="flashcard-deck" data-deck-id="transfer-learning" data-cards='[
  {"front": "What is transfer learning and why is it effective?", "back": "Transfer learning reuses representations learned from a source task (e.g., ImageNet) to improve learning on a target task with limited data. Earlier layers capture domain-general features like edges and textures."},
  {"front": "When should you freeze vs fine-tune the backbone?", "back": "Freeze (feature extraction) when the target dataset is small and similar to source. Fine-tune when the target dataset is larger or significantly different from the source domain."},
  {"front": "What is catastrophic forgetting in fine-tuning?", "back": "Using too high a learning rate during fine-tuning overwrites pre-trained weights, destroying useful representations. Mitigated by discriminative learning rates and gradual unfreezing."},
  {"front": "How does prompt tuning differ from fine-tuning?", "back": "Fine-tuning updates model weights on the target task. Prompt tuning freezes the model and learns continuous prompt embeddings to steer model behavior, using far fewer parameters."},
  {"front": "Why freeze batch normalization layers during fine-tuning on small datasets?", "back": "BN running statistics shift dramatically with small batches, degrading the stable statistics learned during pre-training. Freezing preserves the pre-trained statistics."},
  {"front": "What is gradual unfreezing?", "back": "Fine-tuning starts with only the last layer trainable, then progressively unfreezes earlier layers. This preserves general features in early layers while adapting task-specific features in later layers."},
  {"front": "What determines how many layers to fine-tune?", "back": "The similarity between source and target tasks and the target dataset size. More dissimilar tasks and larger datasets benefit from fine-tuning more layers."}
]'></div>

