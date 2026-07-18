---
title: Text-to-Image Generation
tags: [multimodal, stable-diffusion, controlnet, ip-adapter, dreambooth, lora, dall-e, flux]
last_reviewed: 2026-07
---

# Text-to-Image Generation

## TL;DR

Text-to-image systems turn natural language descriptions into images. **Stable Diffusion** popularized the text-encoder → denoiser → VAE-decoder pipeline. **ControlNet** adds structural conditioning; **IP-Adapter** injects image features as visual prompts. Fine-tuning methods like **DreamBooth**, **Textual Inversion**, and **LoRA** customize models for specific subjects or styles. **DALL-E**, **Flux**, and **Midjourney** represent frontier proprietary systems. Evaluation uses **FID** and **CLIP score**.

## Intuition

Think of a text-to-image model as a commission artist. The **text prompt** is the client's brief. The **text encoder** (CLIP) translates the brief into a language the artist understands. The **denoiser** is the artist who starts with a blank canvas covered in static and gradually reveals the image. **ControlNet** is like giving the artist a sketch or reference photo alongside the brief — it doesn't change what the artist draws, but it constrains *how* they draw it (the pose, the edges, the depth). **LoRA/DreamBooth** is like training the artist on a specific subject's portfolio so they can draw that subject on command.

## How It Works

### The Stable Diffusion Pipeline

```mermaid
flowchart TD
    P["A cat in a field of flowers"] --> TE[CLIP Text Encoder]
    TE --> CA[Cross-Attention Conditioning]
    N[Random Noise zT] --> UN[UNet Denoiser]
    CA --> UN
    T[Timestep t] --> UN
    UN -->|Iterate T times| Z0[Clean Latent z₀]
    Z0 --> DEC[VAE Decoder]
    DEC --> IMG[Generated Image 512×512]

linkStyle default stroke:#888,stroke-width:1.5px;
```

1. **Text encoding**: CLIP text encoder converts the prompt to a sequence of embeddings
2. **Denoising loop**: Starting from random noise $\mathbf{z}_T$, the U-Net predicts and removes noise at each timestep, conditioned on text via cross-attention
3. **Decoding**: The VAE decoder maps the clean latent $\mathbf{z}_0$ to pixel space

### ControlNet

ControlNet adds spatial conditioning to an existing diffusion model without retraining the base model:

```mermaid
flowchart TD
    I[Input Image] --> EX[Condition Extractor\nCanny/Depth/Pose]
    EX --> CN[Trainable Copy\nof UNet Encoder]
    CN -->|Zero convolution| M[Merge into\nBase UNet]
    T[Text Prompt] --> M
    M --> O[Conditioned Output]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Key mechanism**: The ControlNet branch mirrors the U-Net encoder. Its outputs are added to the base U-Net via **zero convolutions** ($3\times3$ convolutions initialized to zero), so at the start of training, the ControlNet has no effect — training starts from the base model's behavior.

Supported conditions: Canny edges, depth maps, human pose (OpenPose), segmentation maps, scribbles, line art, normal maps.

### IP-Adapter

IP-Adapter injects a reference image as a "visual prompt" alongside text. Instead of encoding the image through CLIP's text encoder, it:

1. Extracts image features from CLIP's image encoder
2. Projects them through a learned MLP
3. Injects them into the U-Net via **decoupled cross-attention** — a separate cross-attention layer that attends to image features, parallel to the text cross-attention

$$\text{Attention} = \text{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}_t^T}{\sqrt{d}}\right)\mathbf{V}_t + \text{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}_i^T}{\sqrt{d}}\right)\mathbf{V}_i$$


This lets the model combine text guidance ("a painting of a cat") with visual style guidance (a reference image's aesthetic) independently.

???+ eli5 "🧸 Explain Like I'm 5"
    IP-Adapter lets one picture and one sentence both steer the drawing. The math splits attention into two parallel streams: one reads the text (using text keys and values) and the other reads the same question against the reference image's keys and values. Their results are simply added, so the written description and the reference photo each pull the image in their own direction. Neither one drowns out the other, and you get a picture that follows both your words and the photo's look.

### Fine-Tuning Methods

| Method | What it trains | Data needed | Best for |
|--------|---------------|-------------|----------|
| **DreamBooth** | Full U-Net (or LoRA) | 3-5 images of subject | Subject personalization ("my dog as an astronaut") |
| **Textual Inversion** | New token embedding only | 3-5 images of subject/style | Lightweight style/concept capture |
| **LoRA** | Low-rank matrices in attention layers | 10-50 images | Style transfer, efficient adaptation |

**LoRA** decomposes weight updates as $\mathbf{W} = \mathbf{W}_0 + \mathbf{B}\mathbf{A}$ where $\mathbf{B}$ is $d \times r$, $\mathbf{A}$ is $r \times d$, and rank $r \ll d$. For a $4096 \times 4096$ weight matrix, full fine-tuning updates 16.7M parameters; LoRA with $r = 4$ updates 32K parameters.

???+ eli5 "🧸 Explain Like I'm 5"
    LoRA freezes the giant model and bolts on a tiny, swappable update. Instead of rewriting millions of numbers in the full original weight matrix, it adds two thin matrices whose product holds the new skill. Because the shared inner dimension is tiny (the rank), these two slim layers store only thousands of numbers instead of millions. The model then reads the original weights plus that small update, so you can teach a new style or subject without retraining the whole thing.

### DALL-E Evolution

| Version | Architecture | Key innovation |
|---------|-------------|----------------|
| **DALL-E 1** | dVAE + autoregressive Transformer | First large-scale text-to-image (12B params, discrete tokens) |
| **DALL-E 2** | CLIP → Prior → Diffusion decoder | CLIP-guided diffusion, "unCLIP" architecture |
| **DALL-E 3** | Diffusion + improved captioning | Tightly integrated with ChatGPT, caption improvement pipeline |

### Evaluation Metrics

**FID (Fréchet Inception Distance)**: Compares the distribution of generated images to real images in Inception-v3 feature space. Lower is better. Measures quality + diversity but doesn't measure text alignment.

**CLIP Score**: Measures cosine similarity between the generated image's CLIP embedding and the text prompt's CLIP embedding. Higher means better text alignment. Doesn't measure image quality.

$$\text{CLIP Score} = \frac{1}{N} \sum_{i=1}^{N} \max(0, \cos(\text{CLIP}_{\text{img}}(x_i), \text{CLIP}_{\text{txt}}(y_i)))$$


**Human evaluation** remains the gold standard — ELO ratings from head-to-head comparisons (as in Chatbot Arena but for images).

## Key Equations

**ControlNet zero convolution output**:

$$\mathbf{y} = \mathcal{F}(\mathbf{x}; \Theta) + \mathcal{Z}(\mathcal{F}(\mathbf{x} + \mathcal{C}(\mathbf{c}); \Theta_c))$$

where $\mathcal{Z}$ is zero convolution (initialized so $\mathcal{Z}(\cdot) = 0$ at training start), $\mathcal{C}$ is the condition encoder, and $\Theta_c$ are trainable ControlNet parameters.

**LoRA weight update**:

$$\mathbf{h} = \mathbf{W}_0 \mathbf{x} + \frac{\alpha}{r} \mathbf{B}\mathbf{A}\mathbf{x}$$

???+ eli5 "🧸 Explain Like I'm 5"
    ControlNet adds conditioning to a frozen diffusion model by running a parallel copy of the
    encoder with learnable weights Θ_c. The condition c (e.g. a depth map or edge image) is encoded
    by C and added to the inputs. The parallel encoder's outputs go through Z (zero convolution) —
    initialized to output zero — so at training start the ControlNet adds nothing, and the base model
    is preserved. As training progresses, Z learns non-zero values that add useful structure. The
    LoRA equation h = W₀x + (α/r)·BAx shows the same zero-start principle: BA starts near zero
    (randomly initialized small matrices), and (α/r) scales how strong the adaptation grows.
    Both methods inject controllable change without destroying the base model.

where $\alpha$ is a scaling factor, $r$ is the rank, and $\frac{\alpha}{r}$ controls adaptation strength.

## Code Implementation

### ControlNet with Diffusers

```python
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from diffusers.utils import load_image
import cv2
import numpy as np

# Load condition (e.g., Canny edges)
image = load_image("input.jpg")
canny = cv2.Canny(np.array(image), 100, 200)

controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16
)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16,
).to("cuda")

image = pipe(
    prompt="a beautiful landscape painting",
    image=canny,
    num_inference_steps=30,
    guidance_scale=7.5,
).images[0]
```

### LoRA Fine-Tuning with Diffusers

```python
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from peft import LoraConfig, get_peft_model

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16
)

# Configure LoRA
lora_config = LoraConfig(
    r=4,
    lora_alpha=16,
    target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    lora_dropout=0.1,
)

# Apply to UNet
pipe.unet = get_peft_model(pipe.unet, lora_config)
pipe.unet.print_trainable_parameters()
# trainable params: 32,768 || all params: 859,520,064 || trainable%: 0.004%
```

### DreamBooth Training (Conceptual)

```python
# DreamBooth trains the full model on a specific subject
# Key: use a rare token identifier (e.g., "sks") + class name
training_prompt = "a photo of sks dog playing in the park"
class_prompt = "a photo of dog playing in the park"  # prior preservation

# Loss combines:
# 1. Reconstruction loss on subject images with subject prompt
# 2. Prior preservation loss on class images with class prompt
# This prevents the model from forgetting how to draw generic dogs
```

## Interview Angle

- **"Walk me through the Stable Diffusion pipeline"** — Text prompt → CLIP encoding → U-Net iterative denoising in latent space conditioned via cross-attention → VAE decoding to pixels.
- **"How does ControlNet work without changing the base model?"** — Trainable encoder copy + zero convolutions. Zero init means no effect at training start; model learns to inject conditioning gradually.
- **"LoRA vs full fine-tuning?"** — LoRA adds low-rank update matrices to attention layers, training ~0.01% of parameters. Faster, smaller checkpoints, composable (stack multiple LoRAs), but slightly less expressive than full fine-tuning.
- **"How do you evaluate text-to-image quality?"** — FID for distributional quality, CLIP score for text alignment, human evaluation for overall preference. No single metric captures everything.

## Common Follow-Up Questions

1. How do you handle multi-concept composition (e.g., "my dog AND my cat in a specific style")?
2. What's the difference between SD 1.5, SDXL, and SD3 in terms of architecture?
3. How does negative prompting work technically?
4. What are the ethical concerns around text-to-image models (bias, copyright, deepfakes)?
5. How do consistency models achieve single-step generation?

## Common Mistakes

- **Ignoring the text encoder**: CLIP's text encoder has a 77-token limit in SD 1.5. Prompts longer than ~75 words get truncated. SDXL uses OpenCLIP with longer context.
- **Over-complicating prompts**: Diffusion models respond to weighted concepts, not precise instructions. "A beautiful sunset over the ocean, golden hour, detailed" works better than a paragraph of specifications.
- **Confusing ControlNet with img2img**: Img2img starts from a noised version of the input image. ControlNet uses the input as a structural guide while generating from random noise.
- **Not using negative prompts**: Negative prompts ("blurry, bad anatomy, watermark") significantly improve quality by steering away from common artifacts.

## Connections

- **→ [Diffusion Models](diffusion-models.md)**: The underlying generative mechanism — forward/reverse diffusion, DDPM, latent diffusion.
- **→ [Vision-Language Models](vision-language-models.md)**: CLIP provides text conditioning; the text encoder is a frozen CLIP model.
- **→ [Speech & Audio](speech-audio.md)**: Audio diffusion models (AudioLDM) apply the same latent diffusion architecture to spectrograms.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does ControlNet use zero convolutions to connect its branch to the base U-Net?", "options": ["Zero convolutions reduce the parameter count of the ControlNet branch", "Zero initialization ensures ControlNet has no effect at the start of training, so the model begins from the base model behavior and learns to inject conditioning gradually", "Zero convolutions are required for the spatial conditioning to work correctly", "Zero convolutions enable faster inference by skipping unnecessary computations"], "correct": 1, "explanation": "Zero convolutions (3×3 convolutions initialized to zero) ensure that the ControlNet branch output is exactly zero at training start. This means the base model behavior is preserved initially, and the model gradually learns to incorporate the spatial conditioning signal. Without this, randomly initialized ControlNet outputs would disrupt the pre-trained base model."}, {"question": "How does IP-Adapter inject a reference image as a visual prompt without modifying the text conditioning path?", "options": ["It replaces the text encoder with a CLIP image encoder entirely", "It adds a separate cross-attention layer that attends to image features, running in parallel with the existing text cross-attention", "It concatenates image features with text embeddings before the cross-attention layer", "It fine-tunes the entire U-Net on paired image-style data"], "correct": 1, "explanation": "IP-Adapter uses decoupled cross-attention: a new cross-attention layer processes image features independently from the text cross-attention. The outputs are summed: Attention = Softmax(QK_t^T/√d)V_t + Softmax(QK_i^T/√d)V_i. This lets text and image guidance contribute independently without interfering with each other."}, {"question": "What is the key difference between DreamBooth and LoRA for customizing diffusion models?", "options": ["DreamBooth only works with SDXL while LoRA works with any model", "DreamBooth fine-tunes the full U-Net (or a full LoRA) on a specific subject, while LoRA adds low-rank update matrices to attention layers for efficient style/concept adaptation", "DreamBooth requires thousands of images while LoRA needs only a few", "DreamBooth produces a new model while LoRA only modifies the text encoder"], "correct": 1, "explanation": "DreamBooth trains the full model on 3-5 images of a specific subject using a rare token identifier plus a prior preservation loss. LoRA decomposes weight updates as low-rank matrices (W = W₀ + BA), training only ~0.01% of parameters across attention layers. LoRA is more parameter-efficient and composable, while DreamBooth captures more detailed subject fidelity."}, {"question": "Why does FID alone not fully evaluate text-to-image model quality?", "options": ["FID is only computed on ImageNet and cannot generalize to other domains", "FID measures distributional quality (generated vs real image distributions) but does not measure whether the generated image matches the text prompt", "FID requires a discriminator network that is expensive to train", "FID can only compare models trained on the same dataset"], "correct": 1, "explanation": "FID computes the Fréchet distance between generated and real image distributions in Inception-v3 feature space, measuring quality and diversity. However, a model could generate high-quality, diverse images that don&#39;t match the prompt at all and still score well on FID. CLIP score (text-image alignment) and human evaluation are needed to complement FID."}, {"question": "What is the architectural evolution from DALL-E 1 to DALL-E 3?", "options": ["DALL-E 1 used diffusion, DALL-E 2 used GANs, DALL-E 3 returned to diffusion", "DALL-E 1 used a discrete VAE + autoregressive Transformer, DALL-E 2 used CLIP-guided diffusion, and DALL-E 3 improved the text understanding pipeline with better captioning", "Each version simply scaled up the same architecture with more parameters", "DALL-E 1 was text-only, DALL-E 2 added images, DALL-E 3 added video"], "correct": 1, "explanation": "DALL-E 1 tokenized images with a discrete VAE and used an autoregressive Transformer. DALL-E 2 introduced the unCLIP architecture (CLIP embedding → prior → diffusion decoder). DALL-E 3 kept the diffusion core but improved the text-image alignment through a caption improvement pipeline integrated with ChatGPT, addressing the text comprehension bottleneck."}]'></div>
<div class="flashcard-deck" data-deck-id="text-to-image" data-cards='[{"front": "What are the three components of the Stable Diffusion pipeline?", "back": "CLIP text encoder converts prompt to embeddings. U-Net denoiser iteratively removes noise in latent space conditioned on text via cross-attention. VAE decoder maps clean latent to pixel space."}, {"front": "How does ControlNet add spatial conditioning without retraining the base model?", "back": "A trainable copy of the U-Net encoder connects via zero convolutions initialized to zero. At training start the branch has no effect. The model gradually learns to inject conditioning while base weights stay frozen."}, {"front": "What is IP-Adapter decoupled cross-attention mechanism?", "back": "IP-Adapter adds a separate cross-attention layer for image features in parallel with text cross-attention. Their outputs are summed, letting text and image guidance contribute independently without interference."}, {"front": "How do DreamBooth, Textual Inversion, and LoRA differ?", "back": "DreamBooth trains the full U-Net with 3-5 images. Textual Inversion trains only a new token embedding with 3-5 images. LoRA trains low-rank matrices in attention layers with 10-50 images, most efficient."}, {"front": "How is text-to-image generation evaluated?", "back": "FID measures distributional quality versus real images. CLIP Score measures text alignment via cosine similarity. Human evaluation with ELO ratings from head-to-head comparisons remains the gold standard."}, {"front": "Why does ControlNet use zero convolutions?", "back": "Zero convolutions are 3x3 convs initialized to zero, ensuring the ControlNet output is exactly zero at training start. This preserves base model behavior while the model gradually learns to incorporate conditioning."}]'></div>


