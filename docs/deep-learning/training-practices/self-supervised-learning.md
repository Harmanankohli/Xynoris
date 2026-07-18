---
title: "Self-Supervised Learning"
tags:
  - deep-learning
  - training-practices
  - self-supervised-learning
  - contrastive-learning
  - representation-learning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Self-Supervised Learning

Self-supervised learning (SSL) trains models on data-derived supervisory signals — no human labels required. It powers the foundation models that underpin modern NLP (BERT, GPT), vision (DINO, MAE), and multimodal AI (CLIP), learning general-purpose representations that transfer across tasks.

## TL;DR

**Self-supervised learning (SSL)** is how modern foundation models get their general knowledge before any fine-tuning. The key idea: create training labels automatically from the data itself, without any human annotation. For example, take a sentence, hide some words, and train the model to predict the hidden words — the "labels" are the original hidden words, no human needed. Or take an image, crop it two different ways, and train the model to recognize that both crops came from the same image. These self-generated tasks force the model to understand the structure of data deeply. BERT, GPT, CLIP, and almost every large pretrained model today uses some form of this. The result: a model with rich, general representations that can then be quickly adapted to many specific tasks with very little labeled data.

## Intuition

Imagine learning to play piano without a teacher. You could:
- **Pretext task**: Listen to a song, cover your ears for 10 seconds, and predict what notes you missed (masked modeling)
- **Contrastive**: Listen to two recordings of the same piece played by different pianists — learn that they're "the same" despite different styles (positive pair), and that they're different from a different piece (negative)
- **Non-contrastive**: Listen to two recordings of the same piece — learn that they're the same without needing to explicitly identify what makes them different from other pieces

Each approach forces the model to learn meaningful internal representations of music, which transfer to tasks like composition, transcription, or style analysis.

## How It Works

### Pretext Tasks

The simplest SSL approach: design a task where the input itself provides the supervision.

| Pretext Task | Domain | Prediction Target |
|-------------|--------|-------------------|
| Next-token prediction | Language | Next word/token |
| Masked language modeling | Language | Masked tokens (BERT) |
| Masked image modeling | Vision | Masked patches (MAE) |
| Relative patch prediction | Vision | Spatial relationship |
| Colorization | Vision | Color from grayscale |
| Inpainting | Any | Missing region |

**BERT (2019)**: Masks 15% of tokens and predicts them from context. Learns bidirectional representations, unlike left-to-right language models.

**MAE (Masked Autoencoder, 2022)**: Masks 75% of image patches. The encoder processes only visible patches (efficient), and the decoder reconstructs the masked patches from the encoded representation plus mask tokens. The high masking ratio forces the model to learn semantic understanding, not just low-level texture.

### Contrastive Learning: InfoNCE

Contrastive learning learns an embedding space where similar (positive) pairs are close and dissimilar (negative) pairs are far apart.

**InfoNCE loss** (van den Oord et al., 2018):

$$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\text{sim}(z_i, z_j^+) / \tau)}{\sum_{k=1}^{2N} \mathbb{1}_{[k \neq i]} \exp(\text{sim}(z_i, z_k) / \tau)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **z_i** is the embedding of an anchor image (after the encoder). **z_j⁺** is the embedding of a positive — a differently-augmented view of the same image. **sim(z_i, z_j⁺)** is the cosine similarity between them: +1 if they point the same direction, 0 if orthogonal. Dividing by **τ** (tau, temperature) sharpens or softens the distribution — smaller **τ** means the model must be more precise. The numerator pushes the anchor toward its positive. The denominator sums over all **2N−1** other embeddings in the batch (the negatives). The **𝟙[k≠i]** indicator just excludes the anchor itself. Minimizing the loss means: make the positive pair more similar than all negatives.

where:
- $z_i, z_j^+$: embeddings of a positive pair (two augmented views of the same image)
- $\tau$: temperature parameter (typically 0.05–0.5)
- $\text{sim}(u, v) = \frac{u^\top v}{\|u\| \|v\|}$: cosine similarity
- The denominator sums over all other samples (negatives)

Minimizing InfoNCE maximizes a lower bound on the mutual information $I(x; x^+)$ between the positive pair.

```mermaid
graph TD
    A[Image x] --> B[Augmentation 1]
    A --> C[Augmentation 2]
    B --> D[Encoder f]
    C --> D
    D --> E["Embedding z_i"]
    D --> F["Embedding z_j+"]
    E --> G["Cosine Similarity"]
    F --> G
    G --> H["InfoNCE Loss"]
    H --> I["Pull positives together, push negatives apart"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### SimCLR

SimCLR (Chen et al., 2020) is the canonical contrastive learning framework:

1. **Augment**: For each image, create two views via random crop, color jitter, blur, etc.
2. **Encode**: Both views pass through the same encoder (shared weights)
3. **Project**: A small MLP projects embeddings to a lower-dimensional space where the loss is applied
4. **Contrast**: InfoNCE loss with in-batch negatives (all other samples in the batch are negatives)

Key ingredients that matter:
- **Large batch size** (4096+): More negatives per batch → better gradient signal
- **Strong augmentation**: The augmentation policy must be diverse enough that the model can't shortcut (e.g., matching by color alone)
- **Projection head**: The MLP head discards information irrelevant to the contrastive task (like color), improving downstream transfer

### MoCo

Momentum Contrast (He et al., 2020) addresses SimCLR's batch size requirement:

- **Momentum encoder**: A slow-moving copy of the encoder (updated via EMA) provides consistent negative embeddings
- **Queue**: A FIFO queue of negative embeddings (65K+), decoupled from batch size
- **Two branches**: One augmented view goes through the online encoder; the other through the momentum encoder

$$\theta_{\text{momentum}} \leftarrow m \cdot \theta_{\text{momentum}} + (1 - m) \cdot \theta_{\text{online}}, \quad m = 0.999$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **θ_online** is the main encoder trained by gradient descent. **θ_momentum** is a slow-moving copy. **m = 0.999** means: keep 99.9% of the old momentum encoder, and update it with 0.1% of the current online encoder. The momentum encoder barely changes each step — it provides stable, consistent embeddings of past images stored in the queue. If it updated as fast as the online encoder, the negatives in the queue would be stale and misleading. The high **m** keeps the queue's embeddings consistent.

This allows effective contrastive learning with much smaller batch sizes (256 vs 4096).

### Non-Contrastive Methods

**BYOL** (Bootstrap Your Own Latent, 2020): No negatives at all. Uses an online network and a target network (momentum). The online network predicts the target's output. Without negatives, the model could collapse to a constant output — but the asymmetry (stop-gradient on target, predictor MLP on online) prevents this.

**DINO** (Self-Distillation with No Labels, 2021): Similar momentum distillation for vision transformers. The student network matches the teacher's output distribution (centered and sharpened). Emergent properties: attention maps automatically segment objects without any segmentation training.

**Why non-contrastive works**: The stop-gradient creates an implicit contrastive signal. The moving average teacher provides a slowly-changing target that the student must chase, preventing collapse. The predictor MLP adds asymmetry that breaks the symmetry between the two views.

### CLIP: Contrastive Multimodal

CLIP (Radford et al., 2021) extends contrastive learning to image-text pairs:

$$\mathcal{L}_{\text{CLIP}} = \frac{1}{2}\left(\mathcal{L}_{\text{img→txt}} + \mathcal{L}_{\text{txt→img}}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    CLIP computes two InfoNCE losses: **ℒ_img→txt** (for each image, how well does it retrieve its paired text vs. all other texts in the batch?) and **ℒ_txt→img** (for each text, how well does it retrieve its paired image?). Averaging the two makes the loss symmetric — both directions are equally trained. This means the shared embedding space must satisfy two simultaneous constraints: matching in both the image-to-text and text-to-image directions.

Each modality has its own encoder. Matching image-text pairs are positives; all other pairs in the batch are negatives. CLIP trains on 400M image-text pairs from the web, learning a shared embedding space where images and text can be compared directly.

This enables zero-shot classification: embed the image, embed text prompts ("a photo of a cat"), and classify by similarity.

### Training Embedding Models for Retrieval

Embedding models for search and retrieval (e.g., text embeddings for RAG) use SSL with critical practical refinements:

**In-batch negatives**: For a batch of $N$ (query, positive) pairs, the $N-1$ other positives serve as negatives for each query. This gives $N^2 - N$ negative pairs per batch for free.

**Hard negatives**: Random negatives are too easy — the model quickly learns to reject them. Hard negatives are semantically similar but incorrect matches (e.g., a query about "python" matched with a passage about "java" rather than "cooking"). Sources:
- BM25/TF-IDF top-k results that aren't the true match
- Cross-encoder reranking results
- In-batch hard negatives from the same topic cluster

**Mined hard negatives loss** (e.g., InfoNCE with hard negatives):

$$\mathcal{L} = -\log \frac{\exp(\text{sim}(q, d^+) / \tau)}{\exp(\text{sim}(q, d^+) / \tau) + \sum_{d^- \in \mathcal{N}} \exp(\text{sim}(q, d^-) / \tau)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **q** is the query embedding, **d⁺** is the positive document embedding (the correct match). **𝒩** is the set of negative documents — both random in-batch negatives and mined hard negatives. The numerator is the similarity between query and its correct document, exponentiated. The denominator adds up similarities to all negatives. Hard negatives in **𝒩** are important: they force the model to distinguish subtle differences rather than just separating completely unrelated documents.

where $\mathcal{N}$ includes both in-batch negatives and mined hard negatives.

**Training stages** for retrieval models typically follow a curriculum:
1. Pre-train with weak supervision (title-body pairs, click data)
2. Fine-tune with human-annotated query-document pairs + hard negatives
3. Optional: distill from a cross-encoder for additional quality

## Key Equations

### InfoNCE Loss

The InfoNCE loss maximizes similarity between positive pairs relative to all negative pairs in the batch.

$$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\text{sim}(z_i, z_j^+) / \tau)}{\sum_{k=1}^{2N} \mathbb{1}_{[k \neq i]} \exp(\text{sim}(z_i, z_k) / \tau)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **z_i** is the embedding of anchor view **i**. **z_j⁺** is the embedding of its positive pair (another view of the same image). **sim(·,·)** is cosine similarity. **τ** (tau) is temperature: smaller τ sharpens the distribution, making the model more decisive about which is the positive. The numerator **exp(sim(z_i, z_j⁺)/τ)** is how strongly the positive pair agrees. The denominator sums **exp(sim(z_i, z_k)/τ)** over all **2N** samples in the batch except **i** itself (the **𝟙_{k≠i}** indicator). Taking **−log(numerator/denominator)** converts this into a loss: minimized when the positive pair is far more similar than all negatives.

InfoNCE is a lower bound on the mutual information between the two views. Maximizing InfoNCE is equivalent to maximizing a lower bound on mutual information.

### Mutual Information Lower Bound

The mutual information between a sample and its positive pair is bounded below by the InfoNCE loss.

$$I(x; x^+) \geq \log(N) - \mathcal{L}_{\text{InfoNCE}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **I(x; x⁺)** is the mutual information between the two augmented views — how much knowing one view tells you about the other. **ℒ_InfoNCE** is the loss value (lower is better). **log(N)** is the maximum information possible given **N** negatives in the batch. The bound says: the true mutual information is at least **log(N) − ℒ_InfoNCE**. A lower InfoNCE loss means a higher lower bound — the model has learned to encode more shared information between views. More negatives (larger **N**) raises the ceiling, making the bound tighter and the training signal richer.

This bound tightens as the InfoNCE loss decreases, meaning better contrastive learning directly improves the mutual information estimate.

MoCo uses a momentum encoder to maintain a consistent representation of negatives. The momentum update stabilizes training by preventing the target encoder from changing too quickly. This momentum-based approach is what gives MoCo its large and consistent negative bank.

### MoCo Momentum Update

The momentum encoder parameters are updated as an exponential moving average of the online encoder.

$$\theta_{\text{momentum}} \leftarrow m \cdot \theta_{\text{momentum}} + (1 - m) \cdot \theta_{\text{online}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **θ_online** is the main encoder updated by gradients. **m** (momentum) is 0.999. Each step, the momentum encoder keeps 99.9% of its old value and absorbs 0.1% of the online encoder. This is an exponential moving average: the momentum encoder is effectively the online encoder averaged over the last ~1000 steps. Slow updates ensure that all the embeddings in the negative queue were computed by nearly the same encoder — keeping comparisons fair and consistent.

A high momentum value (typically 0.999) keeps the target encoder nearly frozen, providing stable targets.

CLIP extends contrastive learning to the vision-language setting with a symmetric loss. It uses paired image-text data instead of augmented views.

### CLIP Symmetric Loss

CLIP uses a symmetric contrastive loss that matches images to texts and texts to images.

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\left[\log \frac{\exp(\text{sim}(I_i, T_i)/\tau)}{\sum_j \exp(\text{sim}(I_i, T_j)/\tau)} + \log \frac{\exp(\text{sim}(T_i, I_i)/\tau)}{\sum_j \exp(\text{sim}(T_i, I_j)/\tau)}\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **I_i** is image **i**'s embedding, **T_i** is its paired text embedding. **sim(I_i, T_i)** is their cosine similarity. The first log term asks: given image **i**, how well does it retrieve its correct text **T_i** vs. all other texts **T_j** in the batch? The second log term asks the reverse: given text **i**, how well does it retrieve its correct image? Summing both and averaging over all **N** pairs with **τ** (temperature) means the model trains equally hard at both image-to-text and text-to-image retrieval. This is why CLIP embeds images and text in the same space.

The symmetric loss ensures both directions are aligned: images matched to their captions and captions matched to their images.

## Code Implementation

### InfoNCE Loss

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class InfoNCELoss(nn.Module):
    """InfoNCE loss for contrastive learning."""

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        """
        Args:
            z1: (batch, dim) embeddings from view 1
            z2: (batch, dim) embeddings from view 2
        Returns:
            InfoNCE loss (scalar)
        """
        batch_size = z1.shape[0]

        # L2 normalize
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)

        # Concatenate: [z1_0, z1_1, ..., z2_0, z2_1, ...]
        z = torch.cat([z1, z2], dim=0)  # (2N, dim)

        # Cosine similarity matrix
        sim = torch.mm(z, z.t()) / self.temperature  # (2N, 2N)

        # Mask out self-similarity
        mask = torch.eye(2 * batch_size, device=z.device).bool()
        sim.masked_fill_(mask, float('-inf'))

        # Positive pairs: (z1_i, z2_i) and (z2_i, z1_i)
        # z1_i is at index i, z2_i is at index i + N
        pos_indices = torch.cat([
            torch.arange(batch_size) + batch_size,
            torch.arange(batch_size)
        ])
        # Labels: for row i, the positive is at pos_indices[i]
        labels = pos_indices.to(z.device)

        loss = F.cross_entropy(sim, labels)
        return loss


# Example
z1 = torch.randn(32, 128)
z2 = torch.randn(32, 128)
loss_fn = InfoNCELoss(temperature=0.07)
loss = loss_fn(z1, z2)
print(f"InfoNCE loss: {loss.item():.4f}")
```

## Interview Angle

**What interviewers ask:**

- "How are embedding models trained?" — Using contrastive learning with in-batch negatives and mined hard negatives. The model learns to embed queries and documents into a shared space where relevant pairs have high similarity. Training typically involves a pre-training phase on weak supervision (click data, title-body pairs) followed by fine-tuning on human-annotated query-document pairs with hard negative mining.
- "Contrastive vs non-contrastive SSL?" — Contrastive methods (SimCLR, MoCo) use explicit negatives and the InfoNCE loss to push apart dissimilar pairs. Non-contrastive methods (BYOL, DINO) avoid explicit negatives, using momentum encoders and stop-gradient to prevent collapse. Non-contrastive methods are simpler (no negative sampling) but more sensitive to architecture and augmentation choices. Both learn high-quality representations; contrastive methods give more control over the embedding geometry.
- "What is InfoNCE and what does it optimize?" — InfoNCE is a contrastive loss that maximizes the similarity between positive pairs relative to all negatives. It's a lower bound on the mutual information between the two views. The temperature parameter controls how sharp the similarity distribution is — lower temperature makes the model more confident in distinguishing positives from negatives.
- "Why do hard negatives matter for retrieval models?" — Random negatives are too easy and provide weak gradient signal. The model quickly learns to reject obviously irrelevant documents and stops improving. Hard negatives (semantically similar but incorrect) force the model to learn fine-grained distinctions. Without hard negatives, retrieval models tend to learn topical matching rather than precise semantic matching.
- "What is the role of augmentation in contrastive learning?" — Augmentations define what the model should be invariant to. Random crop forces invariance to position; color jitter forces invariance to color; blur forces invariance to texture. The augmentation policy must be strong enough that the model can't shortcut (e.g., matching by low-level statistics) but not so strong that the positive pairs share no semantic content.
- "How does CLIP enable zero-shot classification?" — CLIP learns a shared embedding space for images and text. For zero-shot classification, embed the image and text prompts ("a photo of a cat", "a photo of a dog"), then classify by cosine similarity. No task-specific training needed — the model generalizes because it was trained on diverse image-text pairs.

**What they look for:**

- Clear understanding of the contrastive learning pipeline (augment → encode → project → contrast)
- Knowledge of why hard negatives are essential for retrieval
- Ability to explain InfoNCE and its connection to mutual information
- Understanding of the difference between contrastive and non-contrastive approaches

## Common Mistakes & Misconceptions

- **Using weak augmentation**: The model can shortcut by matching low-level statistics (color histograms, textures) rather than learning semantic features. Augmentation must be strong enough to prevent this.
- **Too few negatives**: Contrastive learning needs many negatives to provide meaningful gradient signal. SimCLR's requirement for batch size 4096+ is not arbitrary — fewer negatives lead to poor representations.
- **Confusing pretraining quality with downstream quality**: A model with low pretraining loss may not transfer well. The projection head in SimCLR discards information (like color) that hurts the contrastive task but might help downstream tasks. Evaluate on downstream tasks, not just pretraining loss. The common practice is to discard the projection head after pretraining and use only the encoder for downstream tasks.
- **Ignoring the temperature parameter**: Temperature in InfoNCE controls the hardness of the contrastive task. Too low = the model becomes overly sensitive to hard negatives and may overfit. Too high = the task is too easy and the model doesn't learn fine-grained distinctions.
- **Not understanding why non-contrastive methods don't collapse**: The common intuition "without negatives, the model collapses to constant output" is incomplete. The stop-gradient, predictor MLP, and momentum update create an asymmetry that makes the constant solution unstable — the model is forced to learn meaningful representations to minimize the prediction error.
- **Ignoring the projection head**: In SimCLR, the projection head discards information (like color) that is useful for downstream tasks but hurts the contrastive objective. Always use the encoder (before the projection head) for downstream tasks, not the projected embeddings.
- **Not tuning temperature for the downstream task**: The temperature used during pretraining may not be optimal for fine-tuning. Consider tuning temperature separately when adapting the pretrained model to a specific downstream task.
- **Pretraining on irrelevant data**: SSL pretraining on data that's too different from the target domain can hurt rather than help. Always validate that pretraining improves downstream performance.
- **Not using enough augmentation diversity**: Using only one or two augmentation types creates shortcuts. A diverse augmentation policy (crop + color + blur + noise + masking) forces the model to learn more robust features.

## Connections

- **[Autoencoders & VAEs](../architectures/autoencoders-vaes.md)**: MAE is a self-supervised method that uses an autoencoder architecture with masking. VAEs can also be used for self-supervised pretraining via the learned latent space.
- **[Transformers](../architectures/transformers.md)**: BERT is the original self-supervised transformer. DINO and MAE are SSL methods specifically designed for vision transformers.
- **[Regularization](../../ml-fundamentals/regularization.md)**: SSL acts as implicit regularization — the pretext task constrains the model to learn features that are useful for reconstruction/prediction, preventing overfitting to spurious patterns.
- **[Transfer Learning](transfer-learning.md)**: SSL pretraining produces general-purpose representations that transfer to downstream tasks. This is the standard workflow: pretrain with SSL, then fine-tune on labeled data.
- **[Active Learning](../../ml-fundamentals/active-learning-weak-supervision.md)**: SSL can reduce the need for labeled data, complementing active learning which selects the most informative samples to label.
- **[Knowledge Distillation](knowledge-distillation.md)**: CLIP-style contrastive learning and knowledge distillation both transfer knowledge between modalities or models. The contrastive framework in CLIP can be viewed as distilling visual-textual alignment.

### SSL Method Comparison

| Method | Type | Negatives | Key Innovation | Best For |
|--------|------|-----------|----------------|----------|
| **SimCLR** | Contrastive | In-batch | Large batch + strong augmentation | Vision, when compute is available |
| **MoCo** | Contrastive | Queue (65K) | Momentum encoder, small batches | Vision, limited compute |
| **BYOL** | Non-contrastive | None | Stop-gradient + predictor MLP | Vision, no negative mining |
| **DINO** | Non-contrastive | None | Self-distillation + ViT | Vision, emergent segmentation |
| **CLIP** | Contrastive | In-batch (cross-modal) | Image-text alignment | Zero-shot classification |
| **BERT** | Masked modeling | N/A | Masked token prediction | Language pretraining |
| **MAE** | Masked modeling | N/A | Mask 75% of image patches | Vision pretraining, efficiency |

### Why Augmentation Policy Matters

The augmentation policy defines what invariances the model learns. Too weak and the model shortcuts; too strong and positive pairs lose semantic content:

- **Random crop**: Forces invariance to position — the model must recognize objects regardless of where they appear
- **Color jitter**: Forces invariance to color — prevents matching by color histograms
- **Gaussian blur**: Forces invariance to texture — the model must use shape and structure
- **Solarization**: Prevents trivial solutions based on pixel intensity ordering

SimCLR's augmentation policy (random crop + color jitter + blur + grayscale) was carefully tuned. Weaker augmentation (crop only) leads to shortcuts; stronger augmentation (heavy distortion) destroys semantic content.

## Where to go next

- Continue your journey with [Transfer Learning](transfer-learning.md)
- Explore [Data Augmentation](data-augmentation.md)
- See [Pretraining Objectives](../../genai/pretraining/pretraining-objectives.md)

## Knowledge Check

??? question "What does the InfoNCE loss optimize and what is the role of temperature?"
    InfoNCE maximizes a lower bound on the mutual information between positive pairs. It works by making the similarity of positive pairs much higher than that of negative pairs in the embedding space. Temperature $\tau$ controls the sharpness of the similarity distribution — lower temperature makes the model more sensitive to the hardest negatives, while higher temperature treats all negatives more uniformly.

??? question "Why does SimCLR require large batch sizes while MoCo does not?"
    SimCLR uses in-batch negatives, so all other samples in the batch serve as negatives. Larger batches provide more negatives and better gradient signal. MoCo decouples the number of negatives from the batch size using a FIFO queue (65K+ embeddings) and a momentum encoder that provides consistent negative representations regardless of batch size.

??? question "How does BYOL avoid representation collapse without negative pairs?"
    BYOL uses three sources of asymmetry: (1) stop-gradient on the target network prevents gradient flow that would push both networks to the same constant, (2) the predictor MLP on the online network creates an information bottleneck that the target doesn't have, and (3) the momentum update makes the target change slowly, giving the online network a moving target to chase. Together, these make the constant solution unstable.

??? question "Why are hard negatives important for training retrieval embeddings?"
    Random negatives are too easy — the model quickly learns to reject them and stops improving its fine-grained discrimination ability. Hard negatives (semantically similar but incorrect) force the model to distinguish between subtly different passages, learning the precise semantic matching that retrieval requires rather than just topical matching.

??? question "How does CLIP enable zero-shot classification without task-specific training?"
    CLIP learns a shared embedding space for images and text by contrasting matching vs non-matching image-text pairs during pretraining. At inference, embed an image and text prompts ("a photo of a cat", "a photo of a dog"), then classify by cosine similarity. The model generalizes because the shared space captures semantic relationships between visual and textual concepts.

<div class="flashcard-deck" data-deck-id="self-supervised-learning" data-cards='[
  {"front": "What does the InfoNCE loss optimize?", "back": "InfoNCE maximizes a lower bound on the mutual information between positive pairs. It makes the similarity of positive pairs much higher than that of negatives. The temperature parameter controls the sharpness of the similarity distribution."},
  {"front": "Why does SimCLR require large batch sizes while MoCo does not?", "back": "SimCLR uses in-batch negatives (all other samples are negatives), so larger batches provide better gradient signal. MoCo decouples negatives from batch size using a FIFO queue (65K+) and a momentum encoder for consistent representations."},
  {"front": "How does BYOL avoid collapse without explicit negatives?", "back": "Three sources of asymmetry: (1) stop-gradient on the target network, (2) a predictor MLP on the online network, and (3) slow momentum updates. These make the constant-output collapse solution unstable, forcing meaningful representations."},
  {"front": "Why are hard negatives essential for training retrieval embeddings?", "back": "Random negatives are too easy and provide weak gradient signal. Hard negatives (semantically similar but incorrect matches) force the model to learn fine-grained semantic discrimination beyond simple topical matching."},
  {"front": "What is the role of augmentation in contrastive learning?", "back": "Augmentations define what the model should be invariant to: random crop = position invariance, color jitter = color invariance, blur = texture invariance. The policy must be strong enough to prevent shortcuts but not so strong it destroys semantic content."},
  {"front": "How does CLIP enable zero-shot classification?", "back": "CLIP learns a shared embedding space for images and text by contrasting matched vs non-matched pairs. At inference, embed the image and text prompts for each class, then classify by cosine similarity. No task-specific training needed."}
]'></div>

