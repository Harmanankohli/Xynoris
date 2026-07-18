---
title: "Modern Vision Backbones"
tags:
  - deep-learning
  - architectures
  - vision
  - vit
  - "difficulty: advanced"
  - "company: google"
  - "company: meta"
  - "company: openai"
last_reviewed: 2026-07
---

# Modern Vision Backbones

## TL;DR

Vision Transformers (ViT) replaced CNNs as the default vision backbone by treating image patches like token sequences and feeding them through a standard transformer encoder. The inductive-bias trade-off is stark: CNNs hard-code locality and translation equivariance; ViTs learn them from data — which requires 10–100× more data but saturates at higher performance. DINOv2 makes self-supervised ViT features the "just use the backbone" default. SAM and SAM-2 turned segmentation into a foundation-model task: promptable, zero-shot, generalizing across domains. At interview depth, you need to know ViT internals, why it needs more data, and where Swin's hierarchical structure still wins.

???+ eli5 "🧸 Explain Like I'm 5"
    Compare two ways to recognize a cat photo. **CNN**: Slide a 3×3 magnifying glass across every pixel, detecting edges (1st layer), then combining edges into curves/textures (2nd layer), then combining those into ears/whiskers/nose (3rd layer). Built-in assumption: nearby pixels form patterns. Works with 10K training images. **ViT**: Chop the 224×224 image into 196 patches (16×16 each), treat each patch as a "word", run BERT-style transformer. Every patch attends to every other patch — top-left corner directly compares with bottom-right. No built-in locality. Needs 100M images to learn "nearby patches usually matter", but then surpasses CNNs because it discovers relationships CNNs can't (long-range spatial dependencies).

## Intuition

A CNN marches filters across an image, exploiting locality at every layer. A ViT cuts the image into fixed-size patches, flattens each into a vector, and runs the standard transformer — exactly like BERT runs on word tokens. No convolutions, no built-in notion that nearby pixels are related. The transformer learns position through added position embeddings.

The trade-off: CNNs get a strong inductive bias for free (nearby pixels matter, translations preserve meaning), which makes them sample-efficient. ViTs have to learn these from data, which requires more data but eventually surpasses CNNs because they don't have the CNN's built-in assumptions that can become limitations.

!!! tip "Analogy"
    CNNs are like someone learning photography by memorizing regional styles. ViTs learn by understanding the full composition from the start — patches as notes, position embeddings as the staff. CNNs learn faster initially; ViTs overtake when enough examples teach them composition.

## How It Works

### ViT: Patchify → Tokens → Transformer

The Vision Transformer [Dosovitskiy et al., 2021] is elegant in its simplicity:

1. **Patchify**: split an image $x$ (height $H$ × width $W$ × channels $C$) into patches of size $P \times P$, resulting in $N = HW/P^2$ patches. Flatten each patch into a vector of dimension $P^2 C$.
2. **Linear projection**: project each flattened patch to the transformer dimension $D$: $x_p$ is then an $N \times D$ matrix (one $D$-dimensional embedding per patch).
3. **Position embeddings**: add learnable position embeddings to retain spatial information: $z_0 = [x_{\text{class}}; x_p^1; \ldots; x_p^N] + E_{\text{pos}}$.
4. **Transformer encoder**: standard transformer with alternating multi-head self-attention and MLP blocks, with LayerNorm and residual connections.
5. **Classification head**: the output token corresponding to the learnable `[CLS]` embedding (or global average pooling) is fed to an MLP classifier.

The key insight: everything is borrowed from NLP. No image-specific architectural components needed beyond the patch embedding.

**Data appetite.** ViT underperforms ResNets when pre-trained on ImageNet-1K (1.3M images). It matches or surpasses them when pre-trained on ImageNet-21K or JFT-300M (300M images). The inductive bias of CNNs is valuable when data is scarce; when data is abundant, the bias becomes a bottleneck.

**DeiT (Data-efficient Image Transformers)** [Touvron et al., 2021] fixes this with training tricks: knowledge distillation from a CNN teacher, a distillation token, aggressive augmentation (RandAugment, MixUp, CutMix), and repeated augmentation. DeiT-S matches ResNet-152 on ImageNet with only 1.3M images.

### Inductive Bias Trade-off vs. CNNs

| Property | CNNs | ViTs |
|---|---|---|
| Locality | Hard-coded (kernel size) | Learned (attention can attend to any patch) |
| Translation equivariance | Built-in (weight sharing) | Learned (position embeddings + data) |
| Parameter efficiency | High at small scale | High at large scale |
| Data requirement | Low | High (10-100×) |
| Saturation point | Lower accuracy ceiling | Higher accuracy ceiling |

CNNs win when you have limited data or need fast deployment. ViTs win when you have enough data (or strong augmentation) and want the best possible performance. In 2026, most vision systems use ViT variants; CNNs survive in mobile/on-device settings.

### Self-Supervised Vision: DINOv2

DINOv2 [Oquab et al., 2024] learns visual features without labels by self-distillation: a student ViT is trained to match the output of a teacher ViT on different augmentations of the same image. The teacher is an exponential moving average of the student.

The result: features that work well across many downstream tasks (classification, segmentation, depth estimation, retrieval) without fine-tuning. In 2026, the advice is simple: use a DINOv2 ViT backbone as your frozen feature extractor, then train a lightweight head for your task. It beats most supervised features for dense prediction tasks.

**Contrast with supervised pre-training**: supervised ViTs learn features specific to the training classes. DINOv2 learns scene-level and object-level features that generalize more broadly. The model discovers segmentation-like attention maps without ever seeing segmentation masks.

### Segmentation: Semantic, Instance, Promptable

The vision field has three levels of segmentation understanding:

- **Semantic segmentation**: assign a class label to every pixel (road, car, pedestrian). Models like DeepLab, UPerNet.
- **Instance segmentation**: detect and delineate each individual object instance (car 1, car 2, car 3). Mask R-CNN is the canonical architecture.
- **Panoptic segmentation**: unifies semantic + instance — assign both a class label and an instance ID to every pixel.

**SAM (Segment Anything Model)** [Kirillov et al., 2023] introduced a new paradigm: promptable segmentation. Given a point, box, or rough mask, SAM can segment any object in any image without fine-tuning. It is a foundation model for segmentation:

- Image encoder: MAE-pretrained ViT (heavy, can be cached).
- Prompt encoder: positional encodings for points/boxes, coarse mask embedding.
- Mask decoder: lightweight transformer that outputs multiple mask candidates.

**SAM-2** extends this to video: a memory mechanism tracks objects across frames, enabling consistent segmentation with minimal per-frame prompting.

Where the existing [object detection pages](../../ml-system-design/computer-vision/object-detection-systems.md) cover R-CNN, YOLO, and detection pipelines, SAM and SAM-2 sit alongside detection — they solve a related but distinct problem. Use SAM when you need to segment arbitrary objects without training; use detection when you need specific pre-defined classes with bounding boxes.

### Hierarchical ViTs: Swin

Swin Transformer [Liu et al., 2021] brings a hierarchical structure to ViTs:

- **Shifted windows**: self-attention is computed within non-overlapping local windows, then shifted in alternating layers to enable cross-window connections.
- **Hierarchical feature maps**: patch merging layers downsample spatial resolution (like a CNN's pooling), producing feature maps at 1/4, 1/8, 1/16, 1/32 scales — compatible with FPN and U-Net architectures.

Swin is the ViT for dense prediction tasks (segmentation, detection) where hierarchical multi-scale features matter. Plain ViTs produce a single-scale feature map; Swin's hierarchical design makes it a drop-in replacement for CNNs in architectures like Mask R-CNN and DeepLab.

### ViT as VLM Encoder

Almost every vision-language model in 2026 uses a ViT as the visual encoder — from CLIP and LLaVA to GPT-4V and Gemini. The ViT encodes images into visual token sequences that are then cross-attended or projected into the language model's embedding space.

The choice of ViT variant matters: CLIP uses a standard ViT with contrastive pre-training; LLaVA uses a CLIP ViT followed by a projection MLP. Scaling the ViT improves VLM performance, especially for fine-grained visual reasoning.

## Visual Explanation

```mermaid
graph TD
    subgraph "ViT Forward Pass"
        I[Image H×W×C] --> P[Patchify: N patches]
        P --> L["Linear Projection: N × D"]
        L --> PE["+ Position Embeddings"]
        PE --> CLS["+ [CLS] Token"]
        CLS --> T[Transformer Encoder × L]
        T --> O["Output: [CLS] features + patch tokens"]
    end

    subgraph "Swin Transformer"
        I2[Image] --> W1[Window Attention Layer 1]
        W1 --> SW[Shifted Window Attention]
        SW --> PM[Patch Merging: downsample]
        PM --> W2[Window Attention Layer 2]
        W2 --> O2["Multi-scale feature pyramid"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

```mermaid
graph LR
    subgraph "CNN vs ViT Inductive Bias"
        CNN[CNN] --> CL[Locality: Hard-coded kernel]
        CNN --> TE[Translation equiv: Built-in]
        CL --> L1[Sample efficient at small scale]
        TE --> L1
        ViT[ViT] --> NL[Locality: Learned via attention]
        ViT --> NTE[Translation equiv: Learned via data]
        NL --> H1[Higher data requirement]
        NTE --> H1
        NL --> H2[Higher accuracy ceiling at large scale]
        NTE --> H2
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - **ViT architecture cold**: patchify → linear projection → position embeddings → [CLS] token → standard transformer. Know it equation-free but structurally.
    - **Data appetite**: why ViT needs more data (no built-in translation equivariance), and how DeiT fixes it (distillation + augmentations).
    - **DINOv2**: self-supervised ViT features are the best universal backbone. Know why they beat supervised features for dense prediction.
    - **SAM**: promptable segmentation as a foundation model. Contrast with traditional instance segmentation.

**Common question phrasings:**

- "ViT vs CNN on a dataset of 50K images — which do you pick and why?"
- "Explain the inductive bias trade-off between CNNs and Vision Transformers."
- "How does SAM segment anything? Walk through the architecture."
- "When would you use Swin instead of a standard ViT?"
- "Your segmentation model works well on COCO but fails on medical images — how can SAM help?"
- "What makes DINOv2 features better than supervised ViTs for segmentation?"
- "Why do all vision-language models use ViTs instead of CNNs?"
- "How many FLOPs does a ViT save compared to an equivalently-sized ResNet at large scale?"

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Claiming ViT is always better than CNN**: On small data (<1M images), a CNN or DeiT (distilled) beats plain ViT. ViT's advantage requires large data or strong regularization.
    - **Forgetting position embeddings**: Without them, a ViT is permutation-invariant — shuffling patches gives the same output. The position embedding is as important as the patch embedding.
    - **Confusing SAM with instance segmentation models**: SAM segments arbitrary objects from prompts, not pre-defined categories. It doesn't classify — it delineates. If you need "find all cars," you still need detection or a segmented ViT-based classifier on top.
    - **Assuming Swin replaces all ViTs**: Swin's shifted-window attention trades global receptive field for hierarchical features. For tasks needing global context (like CLIP-style image-text matching), standard ViT still wins.
    - **Overstating ViT's computational efficiency**: A ViT-L/16 costs ~1.5× more FLOPs than a ResNet-152 to match accuracy. The savings come at deployment (throughput) not at training.

## Connections

- **[CNNs](cnns.md)**: The predecessor architecture. Understand the CNN → ViT transition as inductive bias → data-driven learning.
- **[Transformers](transformers.md)**: ViT is a standard transformer applied to patches. All architectural details (attention heads, MLP ratio, LayerNorm) transfer directly.
- **[Object Detection Systems](../../ml-system-design/computer-vision/object-detection-systems.md)**: ViTs are now the backbone in modern detection (DETR, ViTDet). The hierarchical Swin backbone integrates naturally with FPN architectures.
- **[Vision-Language Models](../../genai/multimodal/vision-language-models.md)**: ViTs are the standard visual encoder in CLIP, LLaVA, and multimodal LLMs.
- **[Self-Supervised Learning](../training-practices/self-supervised-learning.md)**: DINOv2, MAE, and CLIP are self-supervised or weakly-supervised ViT pre-training methods.
- **[Diffusion Models](../../genai/multimodal/diffusion-models.md)**: ViTs are increasingly used as the U-Net backbone in diffusion models (DiT).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the Vision Transformer require significantly more pre-training data than a comparable CNN?", "options": ["ViT has more parameters than a CNN of the same depth", "CNNs have built-in inductive biases (locality and translation equivariance) that make them sample-efficient; ViTs lack these biases and must learn them from data", "ViT uses a different optimizer that requires more data", "ViT\u2019s attention mechanism is inherently less data-efficient than convolution"], "correct": 1, "explanation": "CNNs hard-code two strong inductive biases through weight sharing and local receptive fields: nearby pixels matter and objects are recognizable regardless of position. ViTs have no such built-in assumptions \u2014 the attention mechanism can attend to any patch, and position information is learned via embeddings. This flexibility requires more data to learn the locality and equivariance that CNNs get for free. DeiT fixes this with knowledge distillation and aggressive augmentation."}, {"question": "In the Swin Transformer, what is the purpose of shifted window attention?", "options": ["It reduces the total number of attention layers", "It introduces cross-window connections by shifting the window partition in alternating layers, allowing information to flow between windows while keeping computation local", "It reduces memory usage by skipping attention computation in some windows", "It converts global attention to local attention"], "correct": 1, "explanation": "Swin\u2019s window attention computes self-attention within local windows (e.g., 7\u00d77 patches) for efficiency. But pure window attention isolates each window with no cross-window information flow. Alternating layers shift the window partition, so patches from different windows interact in the shifted configuration. This gives Swin both efficient local computation and global connectivity across layers."}, {"question": "How does SAM (Segment Anything Model) differ from traditional instance segmentation models like Mask R-CNN?", "options": ["SAM is only for video segmentation; Mask R-CNN handles images", "SAM is a promptable foundation model that can segment arbitrary objects from prompts (points, boxes, masks) without fine-tuning; Mask R-CNN requires class-specific training data and predicts fixed categories", "SAM uses a CNN backbone while Mask R-CNN uses ViT", "SAM requires millions of fine-tuning examples per new domain"], "correct": 1, "explanation": "Mask R-CNN is trained on a fixed set of classes (e.g., COCO\u2019s 80 categories) and outputs bounding boxes + segmentation masks with class labels. SAM is a promptable segmentation model: given a point, box, or rough mask, it segments the corresponding object without knowing its class. SAM\u2019s image encoder (ViT) processes the image once; the lightweight prompt decoder handles interaction. SAM generalizes zero-shot to domains it wasn\u2019t trained on."}, {"question": "What makes DINOv2 features especially useful for dense prediction tasks like depth estimation?", "options": ["DINOv2 features are trained specifically for depth estimation", "The self-supervised distillation objective encourages the model to learn scene-level and object-level representations, giving features that capture spatial structure without supervision", "DINOv2 uses a larger ViT than supervised models", "DINOv2 explicitly predicts depth during pre-training"], "correct": 1, "explanation": "DINOv2 uses self-supervised knowledge distillation where a student ViT matches the output of an exponentially-averaged teacher on different augmentations. Without any supervision, the model learns to segment scenes into coherent regions and represent spatial layout \u2014 the attention maps resemble segmentation masks. These spatially-aware features transfer exceptionally well to dense prediction tasks (depth, segmentation, surface normals) without fine-tuning."}, {"question": "Your team has 100K medical images and must classify diseases. Should you use a ViT or a CNN?", "options": ["ViT \u2014 it always outperforms CNNs", "CNN or DeiT \u2014 with 100K images, the data is too small for a plain ViT to learn its positional and locality structure from scratch. A CNN with pre-training or a knowledge-distilled DeiT is more appropriate", "Neither \u2014 use a ResNet-50", "CNN for the backbone, ViT for the classification head"], "correct": 1, "explanation": "Plain ViTs underperform CNNs when pre-trained on fewer than ~10M images. With 100K images, a ViT would need strong regularization (DeiT-style augmentation, distillation) or pre-training on a larger dataset. A CNN pre-trained on ImageNet or a DeiT-B/16 (which uses distillation from a CNN teacher) would be the better choice for this data regime. The ViT advantage emerges at internet-scale data."}]'>
</div>

<div class="flashcard-deck" data-deck-id="modern-vision-backbones" data-cards='[
  {"front": "Why does ViT require significantly more pre-training data than a comparable CNN?", "back": "CNNs have built-in inductive biases of locality and translation equivariance that make them sample-efficient. ViTs lack these biases and must learn them from data, requiring 10-100x more examples."},
  {"front": "What is the purpose of shifted window attention in Swin Transformer?", "back": "It introduces cross-window connections by shifting the window partition in alternating layers, allowing information flow between local windows while keeping per-window computation local."},
  {"front": "How does SAM differ from traditional instance segmentation models like Mask R-CNN?", "back": "SAM is a promptable foundation model segmenting arbitrary objects from prompts without fine-tuning. Mask R-CNN requires class-specific training data and predicts fixed categories."},
  {"front": "What makes DINOv2 features useful for dense prediction tasks?", "back": "Self-supervised distillation encourages learning scene-level and object-level representations without supervision. Features transfer exceptionally well to depth, segmentation, and surface normals."},
  {"front": "Should you use ViT or CNN for a 100K medical image classification task?", "back": "Use a CNN or DeiT. Plain ViTs underperform CNNs when pre-trained on fewer than ~10M images. A pre-trained CNN or DeiT with distillation is more appropriate for 100K images."},
  {"front": "Why do vision-language models use ViTs as visual encoders?", "back": "ViTs produce tokenized visual representations that align with tokenized text representations. Patch tokens can be directly cross-attended or projected into the language model embedding space."},
  {"front": "What happens if you remove position embeddings from a ViT?", "back": "The ViT becomes permutation-invariant, meaning shuffling image patches produces the same output. Position embeddings are as important as patch embeddings for spatial understanding."}
]'></div>
