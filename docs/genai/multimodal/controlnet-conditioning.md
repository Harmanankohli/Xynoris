---
title: "ControlNet and Conditioning"
tags:
  - multimodal
  - generative-ai
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# ControlNet and Conditioning

## TL;DR

**ControlNet** is an add-on for image generation models (like Stable Diffusion) that gives you precise spatial control: instead of just writing a text prompt, you can also provide a skeleton, edge map, depth map, or pose outline and the model will generate an image that follows that exact structure. The key trick: the original model is frozen, and ControlNet trains a separate "shadow copy" of the model's architecture that learns to interpret the spatial guide and inject that guidance into the main model's processing. This way you get pixel-precise control over where things appear without retraining the base model. **LoRA** provides a lighter alternative for style control (e.g., "generate in this artist's style") but doesn't give you the spatial precision that ControlNet does — the two serve different purposes and are often combined in production pipelines.

## Intuition

ControlNet is like giving a diffusion model a blueprint alongside a text description. The text says "a castle on a hill," but the blueprint (an edge map or depth map) says *exactly* where the castle walls, towers, and hill should be. The model follows the blueprint for structure while the text fills in appearance. The base model doesn't need to change — ControlNet learns to interpret the blueprint and inject this interpretation at the right places in the model's processing.

Zero convolution is ControlNet's secret sauce: start with a layer that does nothing (zero weights), and let it gradually learn what to do. This ensures the conditioning signal doesn't overwhelm the base model's pre-trained features at the start of training — the base model stays stable and the conditioning network learns around it.

LoRA is different: instead of a blueprint, it's like giving the model a new art style guide (e.g., "paint like Van Gogh"). You freeze all the original weights and train a small set of rank-reduced matrices that adjust the model's behavior. The adjustments are tiny (rank 4–64 instead of full 1024) — but because they're applied to every layer, they can shift the output distribution significantly.

```mermaid
flowchart TD
    subgraph ControlNet["ControlNet Architecture"]
        PROMPT[Text Prompt] --> UNET[Base UNet 🧊 Frozen]
        COND[Conditioning Input<br/>Edge/Depth/Pose] --> ENC[Trainable Encoder<br/>Copy of UNet first half 🌀]
        ENC --> ZC[Zero Conv Layers]
        ZC --> ADD[Add to Base UNet Features]
        UNET --> ADD
        ADD --> REST[UNet Second Half 🧊 Frozen]
        REST --> OUT[Generated Image]
    end

    subgraph LoRA["LoRA Fine-Tuning"]
        LPROMPT[Text Prompt] --> LUNET[Base Model 🧊 Frozen]
        LPROMPT --> LORA[LoRA Adapters 🌀 Trainable]
        LORA -->|ΔW = BA| LUNET
        LUNET --> LOUT[Generated Image]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### ControlNet Architecture

Given a pre-trained diffusion model $\boldsymbol{\epsilon}_\theta$, ControlNet creates a trainable copy $\boldsymbol{\epsilon}_c$ that mirrors the encoder part of the U-Net. The key mechanism is zero convolution $\mathcal{Z}$:

$$ \mathbf{y}_c = \mathcal{Z}(\mathbf{F}(\mathbf{x} + \mathcal{Z}(\mathbf{c}))) + \mathbf{x} $$


| Symbol | Meaning |
|--------|---------|
| $\mathbf{c}$ | conditioning input (edge map, depth, pose, etc.) |
| $\mathbf{F}$ | trainable encoder block (copy of base U-Net encoder) |
| $\mathcal{Z}$ | zero-initialized $1\times1$ convolution |
| $\mathbf{x}$ | feature map from base U-Net |
| $\mathbf{y}_c$ | output feature map injected back into base U-Net |

Read this as: the conditioning input $\mathbf{c}$ passes through a zero convolution (which starts as identity with no effect), then through the trainable copy of the U-Net encoder, then through another zero convolution before being added back to the base model's features. At initialization, $\mathcal{Z}(\cdot) = 0$ so $\mathbf{y}_c = \mathbf{x}$ — the base model is completely unaffected. As training progresses, $\mathcal{Z}$ learns to scale the conditioning signal appropriately.

???+ eli5 "🧸 Explain Like I'm 5"
    ControlNet is a teacher's assistant who whispers hints during a test. The test (base model) is fully trained and shouldn't change. The assistant (ControlNet) reads the rule book (conditioning input) and whispers corrections to the student's answers. The crucial part: the assistant's whispers start at zero volume (zero convolution), so at first the student works unaided. Over practice, the assistant learns exactly when and how loudly to whisper. The student never changes — only the assistant learns.

$$ \mathcal{L} = \mathbb{E}_{\mathbf{z}_0, t, \mathbf{c}_t, \mathbf{c}_f, \boldsymbol{\epsilon}} \left[ \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, t, \mathbf{c}_t, \mathbf{c}_f) \|^2 \right] $$


where $\mathbf{c}_t$ is the text conditioning and $\mathbf{c}_f$ is the ControlNet spatial conditioning (edge map, depth, etc.). The loss is the standard diffusion noise-prediction MSE, but the model now receives both text and spatial conditioning.

### Zero Convolution Initialization

A zero convolution is a $1\times 1$ convolution with weights $\mathcal{W} = \mathbf{0}$ and bias $\mathbf{b} = \mathbf{0}$. At initialization:

$$ \mathcal{Z}(\mathbf{x}) = \mathbf{0} \cdot \mathbf{x} + \mathbf{0} = \mathbf{0} $$

This means the ControlNet output is zero at the start of training. The gradient through $\mathcal{Z}$ is:

$$ \frac{\partial \mathcal{L}}{\partial \mathcal{W}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \cdot \mathbf{x}^T $$

???+ eli5 "🧸 Explain Like I'm 5"
    Zero convolution is a clever training trick. At initialization, all weights and biases are
    literally zero, so Z(x) = 0 no matter what x is. This means ControlNet adds nothing to the
    base diffusion model at the start — the model behaves exactly as if ControlNet isn't there.
    The gradient ∂L/∂W = ∂L/∂y · x^T shows that the weight update depends on x, the base model's
    features (not noise), so learning starts from a meaningful signal. Over training, the weights
    slowly grow from zero, letting the conditioning ramp up gently without corrupting the base
    model's already-good features. It's like slowly dialing up the volume on a new instrument
    rather than blasting it at full volume from the first note.

Since $\mathcal{W} = \mathbf{0}$, $\mathbf{x}$ is the base model's feature — not noise — so the gradient provides a meaningful learning signal immediately. The zero convolution learns to ramp up its output gradually as training progresses, preventing the random conditioning signal from corrupting the base model's feature statistics.

**Why not just concatenate the conditioning to the input?** Concatenation would change the input channel dimension, requiring the base model to be modified and retrained. Zero convolution adds the conditioning signal at multiple feature levels (not just the input) without modifying the base model.

### ControlNet Conditioning Types

| Type | Input | What It Controls | Preprocessing |
|------|-------|-----------------|---------------|
| **Canny edge** | Edge map | Structure, object boundaries | Canny edge detector |
| **Depth** | Depth map | Spatial layout, occlusion | MiDaS / ZoeDepth |
| **Normal** | Surface normal map | Surface orientation, lighting | Omnidata |
| **OpenPose** | Pose skeleton | Human pose, body keypoints | OpenPose / DWPose |
| **MLSD** | Line segments | Straight lines, architecture | M-LSD |
| **HED** | Soft edge boundary | Soft structure, no hard edges | HED edge detector |
| **Segmentation** | Semantic map | Per-region semantics | SAM / OneFormer |
| **Scribble** | User scribble | Rough user guidance | Hand-drawn / HED threshold |

### LoRA for Diffusion

LoRA (Low-Rank Adaptation) freezes the base model weights $W_0$ (a $d \times k$ matrix) and learns a low-rank update $\Delta W$:

$$ W = W_0 + \Delta W = W_0 + BA $$

Here $B$ is $d \times r$ and $A$ is $r \times k$, with rank $r \ll \min(d, k)$ — much smaller than either dimension.

???+ eli5 "🧸 Explain Like I'm 5"
    LoRA avoids modifying the base model directly. Instead of changing the big weight matrix W_0
    (d×k = perhaps 1024×1024 = 1M parameters), it learns a tiny correction ΔW = BA, where B is
    d×r and A is r×k with r as small as 4. For r=4, that's 1024×4 + 4×1024 = 8,192 parameters
    — 99% fewer than full fine-tuning. The key insight is that the meaningful changes to a
    pre-trained model's weights during fine-tuning tend to lie in a low-dimensional subspace, so
    you can capture most of the adaptation with a rank-4 or rank-16 update. At inference, merge
    the update in: W = W_0 + α·BA, where α scales how strongly the LoRA influences the output.

| Symbol | Meaning |
|--------|---------|
| $W_0$ | frozen pre-trained weight matrix |
| $B$, $A$ | trainable low-rank matrices |
| $r$ | rank (typically 4–64) |

Read this as: instead of fine-tuning all $d \times k$ parameters, LoRA factorizes the update into a product of two small matrices. For a $1024 \times 1024$ weight matrix ($\sim 10^6$ params), a rank-4 LoRA has $1024 \times 4 + 4 \times 1024 = 8192$ — a 99.2% reduction. Despite this massive compression, LoRA can achieve competitive results with full fine-tuning because the updates to pre-trained features are naturally low-rank.

At inference, the LoRA weights can be merged into the base model: $W = W_0 + \alpha \cdot BA$, where $\alpha$ controls the adaptation strength. Multiple LoRAs can be composed (style LoRA + subject LoRA + pose LoRA) by summing their updates.

**LoRA vs. ControlNet:**

| Aspect | ControlNet | LoRA |
|--------|------------|------|
| **Control type** | Spatial (edges, depth, pose) | Semantic (style, subject, concept) |
| **Parameters** | ~300M (full encoder copy) | ~3M (rank-4 across layers) |
| **Training data** | Paired (condition, image) | Unpaired or few-shot (subject images) |
| **Inference** | Extra forward pass through ControlNet | Negligible (merged into weights) |
| **Multiple conditions** | Stack multiple ControlNets | Compose multiple LoRAs with weighted sums |
| **Precision** | Pixel-level spatial control | Concept-level semantic shift |

## Code Implementation

### ControlNet Zero Convolution

```python
import torch
import torch.nn as nn

class ZeroConv2d(nn.Module):
    """Zero-initialized convolution that starts as identity (outputs zero)."""
    def __init__(self, in_channels, out_channels, kernel_size=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return self.conv(x)

class ControlNetBlock(nn.Module):
    """A single ControlNet block: trainable copy of a base UNet block + zero convs."""
    def __init__(self, base_block, channels):
        super().__init__()
        # Copy the base block's architecture (trainable copy)
        self.trainable_block = base_block.__class__(*base_block.args, **base_block.kwargs)
        self.trainable_block.load_state_dict(base_block.state_dict())
        self.trainable_block.requires_grad_(True)

        # Zero convolutions for conditioning injection
        self.zero_conv_in = ZeroConv2d(3, channels)  # from conditioning image
        self.zero_conv_out = ZeroConv2d(channels, channels)

    def forward(self, base_features, conditioning):
        """Inject conditioning into base model features."""
        cond_features = self.zero_conv_in(conditioning)
        cond_features = self.trainable_block(cond_features)
        cond_features = self.zero_conv_out(cond_features)
        return base_features + cond_features

class ControlNet(nn.Module):
    """Simplified ControlNet wrapper — trains encoder copy, freezes base."""
    def __init__(self, base_unet, num_blocks=4):
        super().__init__()
        # Freeze base model
        for param in base_unet.parameters():
            param.requires_grad_(False)
        self.base_unet = base_unet

        # Add ControlNet blocks at multiple scales
        self.control_blocks = nn.ModuleList()
        channels_list = [320, 640, 1280, 1280]  # typical SD channels per block
        for i in range(num_blocks):
            block = ControlNetBlock(base_unet.down_blocks[i], channels_list[i])
            self.control_blocks.append(block)

    def forward(self, z_t, t, text_embed, conditioning):
        """
        z_t: noisy latent [B, 4, H, W]
        conditioning: spatial condition [B, 3, H, W] (edge map, depth, etc.)
        """
        # Base UNet forward (encoder only)
        features = []
        h = z_t
        for i, block in enumerate(self.base_unet.down_blocks):
            h = block(h, t, text_embed)
            # Inject conditioning via ControlNet
            cond_resized = nn.functional.interpolate(conditioning, size=h.shape[-2:])
            h = self.control_blocks[i](h, cond_resized)
            features.append(h)

        # Middle block + decoder (frozen)
        h = self.base_unet.mid_block(h, t, text_embed)
        for i, block in enumerate(self.base_unet.up_blocks):
            h = block(h, features[-(i+1)], t, text_embed)

        # Output projection
        return self.base_unet.out(h)
```

### LoRA for Diffusion

```python
class LoRALayer(nn.Module):
    """Low-rank adaptation layer applied to a frozen linear/conv layer."""
    def __init__(self, in_features, out_features, rank=4, alpha=1.0):
        super().__init__()
        self.alpha = alpha
        self.scaling = alpha / rank

        # Low-rank matrices: A (init normal), B (init zeros)
        self.A = nn.Parameter(torch.randn(in_features, rank) * 0.01)
        self.B = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x):
        # ΔW = BA, applied as x @ (BA)^T = (x @ A @ B)
        delta = x @ self.A @ self.B * self.scaling
        return delta

def apply_lora_to_attention(base_model, rank=4, alpha=1.0):
    """Replace QKV projection weights with W + BA in each attention layer."""
    for name, module in base_model.named_modules():
        if "attn" in name and hasattr(module, "to_q"):
            # LoRA for query projection
            q_layer = module.to_q
            lora_q = LoRALayer(
                q_layer.in_features, q_layer.out_features,
                rank=rank, alpha=alpha,
            )
            # Original forward: y = Wx
            # New forward: y = Wx + BAx
            original_forward = q_layer.forward

            def lora_forward(x, lora=lora_q, orig=original_forward):
                return orig(x) + lora(x)

            q_layer.forward = lora_forward
            q_layer.register_parameter("lora_A", lora_q.A)
            q_layer.register_parameter("lora_B", lora_q.B)

    return base_model

def merge_lora_weights(base_model, lora_state_dict, alpha=1.0):
    """Permanently merge LoRA weights into base model for inference."""
    for name, param in base_model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            continue  # skip LoRA params

        lora_A_name = name.replace(".weight", ".lora_A")
        lora_B_name = name.replace(".weight", ".lora_B")

        if lora_A_name in lora_state_dict and lora_B_name in lora_state_dict:
            A = lora_state_dict[lora_A_name]
            B = lora_state_dict[lora_B_name]
            delta_W = (A @ B) * (alpha / A.shape[1])
            param.data += delta_W.T.reshape(param.shape)

    return base_model
```

### Training ControlNet

```python
def train_controlnet(base_unet, controlnet, dataloader, optimizer, num_epochs=10):
    """Standard diffusion fine-tuning with ControlNet conditioning."""
    for epoch in range(num_epochs):
        for batch in dataloader:
            images = batch["image"]  # clean images
            cond = batch["condition"]  # edge maps, depth, etc.
            text_embeds = batch["text_embedding"]

            # Sample noise and timesteps
            noise = torch.randn_like(images)
            t = torch.randint(0, base_unet.num_timesteps, (images.shape[0],))

            # Forward process: add noise
            alpha_bar = base_unet.alpha_bars[t]
            z_t = alpha_bar.sqrt() * images + (1 - alpha_bar).sqrt() * noise

            # Predict noise with ControlNet
            predicted_noise = controlnet(z_t, t, text_embeds, cond)

            # MSE loss (standard diffusion objective)
            loss = nn.functional.mse_loss(predicted_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if step % 1000 == 0:
                print(f"Epoch {epoch}, Step {step}: Loss = {loss.item():.4f}")
```

## Interview Angle

- **"Why does ControlNet freeze the base model instead of fine-tuning it?"** — Fine-tuning the base model on conditioning data would cause catastrophic forgetting of the base model's capabilities. Freezing preserves all pre-trained knowledge. ControlNet learns to *interface* with the base model's features, not replace them. The zero convolutions ensure that at initialization, the base model is completely unaffected — training starts from a stable point and adds conditioning capability without degradation.
- **"What is special about zero convolution and why can't you use random initialization?"** — Random initialization would inject random noise into the base model's features at the start of training, causing the base model to adjust its features to accommodate random noise — destabilizing training and losing pre-trained knowledge. Zero initialization ensures the ControlNet output starts as zero: the base model sees no change. The gradient through zero convolution is $\partial L / \partial \mathcal{W} = (\partial L / \partial y) \cdot x^T$, which is non-zero because $x$ (base feature) is meaningful. The weights learn from zero at their own pace.
- **"How does LoRA achieve competitive results with < 1% of parameters?"** — Weight updates in overparameterized models are naturally low-rank. The pre-trained features are already good — they just need small adjustments. LoRA constrains the update to rank $r$, which captures the most important directions of change. The rank hyperparameter controls the expressiveness: $r=1$ captures only the dominant adaptation direction; $r=64$ captures more nuance but adds more parameters. In practice, $r=4-16$ is sufficient for most style/subject adaptations.
- **"Compare ControlNet and LoRA — when would you use each?"** — Use ControlNet for spatial control: "generate this exact pose" (OpenPose), "follow this depth map" (depth), "preserve these edges" (canny). Use LoRA for semantic/subject control: "generate in this art style" (style LoRA), "generate this specific person" (subject LoRA), "add this concept consistently" (concept LoRA). They are complementary: ControlNet handles *where*, LoRA handles *what*. Modern pipelines use both simultaneously.
- **"How do you combine multiple ControlNets?"** — Each ControlNet is a separate trainable copy injected at different features. The outputs of multiple ControlNets are summed (or concatenated and then projected) before being added to the base model features. The base model receives conditioning from all ControlNets simultaneously. Union ControlNet (U-Net) showed that pre-trained ControlNets can be combined post-hoc without retraining by simple summation of their outputs.
- **"What is IP-Adapter and how does it differ from ControlNet?"** — IP-Adapter (Image Prompt Adapter) injects image features as an additional cross-attention condition, similar to how text prompts are injected. Instead of spatial conditioning (like ControlNet), it provides image-level semantic conditioning: "generate in the style of this reference image." It uses a decoupled cross-attention mechanism with separate key/value projections for IP-Adapter features. It's more like LoRA (semantic conditioning) than ControlNet (spatial conditioning).
- **"How would you train a ControlNet for a new conditioning type?"** — (1) Define the preprocessing pipeline (e.g., for a new edge detector, run it on the training images to create condition-input pairs). (2) Follow the standard ControlNet training procedure with the base model frozen and zero-conv-initialized trainable copy. (3) Use the same data as the base model was trained on for general-domain conditioning, or use domain-specific data for specialized conditioning. (4) Train for ~10K–50K steps depending on dataset size.
- **"What is the trade-off between prompt adherence and conditioning adherence in ControlNet?"** — When both text prompt and ControlNet condition are provided, they can conflict. If the text says "a red car" but the edge map shows a horse shape, the model must choose. The weight of the ControlNet condition vs. the text condition is controlled by the guidance scale ratio. High ControlNet weight = strict spatial adherence, potentially overriding the text. Low ControlNet weight = text dominates, potentially ignoring the condition. The ideal balance depends on the task.

## Common Mistakes & Misconceptions

- **Assuming ControlNet modifies the base model**: ControlNet never touches the base model's weights. It is a separate network that adds its output to the base model's features. The base model remains fully frozen — this is why ControlNet can be used with any fine-tuned version of the base model.
- **Treating zero convolution as a learned gating mechanism**: Zero convolution doesn't learn to "gate" the conditioning — it learns a non-linear transformation of the conditioning signal. The zero initialization ensures this transformation starts from zero, but after training, the convolution weights are non-zero and the output is a learned function of the conditioning, not a gated copy.
- **Confusing LoRA rank with model quality**: Higher rank doesn't always mean better quality. Rank determines the expressiveness of the adaptation. For simple style transfers, rank 4 is sufficient. For complex subject adaptation (e.g., a specific character with accessories), rank 16–64 may help. Raising rank beyond what's needed adds parameters without improvement and increases overfitting risk on small datasets.
- **Forgetting to merge LoRA weights at inference**: Running LoRA unmerged (as separate adapters) at inference causes a 2× slowdown because each layer executes both the base and LoRA path. Merging the LoRA weights into the base model ($W = W_0 + \alpha BA$) eliminates this overhead entirely. Only keep them separate if you need dynamic switching between LoRAs.
- **Overlapping ControlNet conditions**: Using multiple ControlNets that encode similar information (e.g., Canny edges + HED edges) causes the model to double-count structural constraints, potentially degrading quality. Either use one structural ControlNet or ensure the conditions encode complementary information (e.g., Canny + Depth).
- **Believing ControlNet works with any diffusion model**: ControlNet is specifically designed for U-Net-based diffusion models (SD 1.5, SDXL). DiT-based models (SD3, Flux) have different architectures (transformers without U-Net encoders). Conditioning in DiTs uses different mechanisms — concatenation of conditioning latents with the noise latents (SD3), or adaptive layer norm with conditioning embeddings (Flux).

## Connections

- **[Diffusion Models](diffusion-models.md)**: ControlNet and LoRA are conditioning mechanisms on top of diffusion models. The base architecture (U-Net, DDPM, classifier-free guidance) is unchanged.
- **[Conditional GANs](../../deep-learning/architectures/conditional-gans.md)**: ControlNet is the diffusion-era successor to cGAN conditioning. Instead of concatenating the condition to the GAN input, ControlNet injects it via zero-convolution into U-Net features.
- **[Text-to-Image Generation](text-to-image.md)**: ControlNet is the primary spatial conditioning method for text-to-image models. Understanding the base text-to-image pipeline is essential for understanding ControlNet.
- **[Inpainting & Editing](inpainting-editing.md)**: ControlNet can be used for spatially-precise editing — provide a mask as the conditioning input to restrict generation to a region. Combined with SDEdit, it enables mask-guided editing with spatial constraints.
- **[3D Generation](3d-generation.md)**: ControlNet conditions (depth, normal maps) are used in 3D generation pipelines to constrain geometry. Pose ControlNet guides 3D human generation; depth ControlNet guides NeRF optimization.
- **[Vision-Language Models](vision-language-models.md)**: CLIP provides the text embeddings for text-to-image diffusion. IP-Adapter extends this with image embeddings from a vision encoder.
- **[Generative Evaluation Metrics](../evaluation/generative-evaluation-metrics.md)**: Evaluating ControlNet requires both FID (overall quality) and CLIP Score (prompt alignment) plus task-specific metrics (edge adherence for canny ControlNet, depth accuracy for depth ControlNet).
- **[StyleGAN](../../deep-learning/architectures/stylegan.md)**: StyleGAN's AdaIN-based style injection was the precursor to modern conditioning methods. ControlNet's zero-convolution injection is analogous to AdaIN but in feature space rather than per-channel normalization.

## Knowledge Check

<div class="quiz" data-questions='[
    {"question": "Why does ControlNet use zero-initialized convolutions rather than random initialization?", "options": ["Zero initialization ensures the ControlNet output starts as zero so the base model is unaffected at the start of training, preventing random noise from corrupting pre-trained features", "Zero initialization reduces the total number of trainable parameters in ControlNet", "Zero initialization enables faster training convergence by removing the need for warmup", "Zero initialization allows ControlNet to be smaller than the base model"], "correct": 0, "explanation": "If the convolution weights were randomly initialized, the ControlNet output would inject random noise-like signals into the base model&#39;s features at the start of training. The base model would then adapt to these random signals, degrading its pre-trained capabilities. Zero initialization (W=0, b=0) ensures ControlNet output is zero at initialization — the base model sees no change and remains stable."},
    {"question": "How does LoRA achieve parameter-efficient fine-tuning?", "options": ["By pruning 90% of the model weights and fine-tuning only the remaining 10%", "By factorizing weight updates as ΔW = BA where B and A are low-rank matrices, reducing trainable parameters from d×k to r×(d+k) where r ≪ min(d,k)", "By only fine-tuning the bias terms and keeping all weight matrices frozen", "By training a smaller separate model that predicts weight updates for the base model"], "correct": 1, "explanation": "LoRA constrains the weight update ΔW to be low-rank: ΔW = BA where B ∈ ℝ^(d×r) and A ∈ ℝ^(r×k). For a 1024×1024 layer (10⁶ params), rank-4 LoRA has 1024×4 + 4×1024 = 8192 params — a 99.2% reduction. This works because pre-trained feature updates are naturally low-rank; the most important adaptation directions can be captured in a few dimensions."},
    {"question": "What is the key architectural difference between ControlNet and LoRA in how they modify model behavior?", "options": ["ControlNet fine-tunes the base model while LoRA freezes it", "ControlNet adds spatial conditioning via a trainable network copy injected through zero convolutions; LoRA adds lightweight weight updates via low-rank factorization applied directly to the base models layers", "ControlNet modifies the attention mechanism while LoRA modifies the MLP layers", "ControlNet is only for text-to-image while LoRA is only for image-to-image"], "correct": 1, "explanation": "ControlNet freezes the base model, creates a trainable copy of its encoder, and injects conditioning via zero convolutions at multiple feature scales. This provides spatial control but requires storing the full encoder copy (~300M params). LoRA also freezes the base model but adds small rank-decomposed matrices to existing layers (typically attention projections), changing the model&#39;s behavior without providing spatial conditioning. ControlNet handles where, LoRA handles what."},
    {"question": "When would you choose LoRA over ControlNet for conditioning a diffusion model?", "options": ["When you need precise spatial control, such as following a specific depth map or pose skeleton", "When you need semantic/subject adaptation without spatial requirements — e.g., generating in a specific art style or generating a consistent character", "When you have less than 10 training examples available", "When you need faster inference speed than ControlNet can provide"], "correct": 1, "explanation": "LoRA excels at semantic-level adaptation: art styles (anime, watercolor, photorealistic), specific subjects (a particular person, a branded object), or consistent concepts (a made-up creature). It does not provide spatial control — it shifts the overall output distribution. For spatial precision (edges, depth, pose), ControlNet is necessary. They are complementary: use both when you need &#39;this character in that pose.&#39;"},
    {"question": "Why can&#39;t you naively concatenate conditioning input (like an edge map) to the noisy latent in a diffusion model?", "options": ["Concatenation changes the input channel dimension, requiring architectural modifications and retraining of the base model from scratch", "Concatenation works fine and is actually the standard approach — no modifications needed", "Concatenation only works for text conditioning but not for image conditioning because of dimension mismatch", "Concatenation causes the model to overfit to the conditioning signal and lose unconditional generation capability"], "correct": 0, "explanation": "The base diffusion model expects a 4-channel input (noisy latent from VAE). Concatenating a 3-channel condition would make it 7 channels, changing the first convolution layer&#39;s architecture. This requires modifying and retraining the base model. ControlNet avoids this by injecting conditioning at multiple feature levels within the U-Net encoder, not at the input — no base model modification needed. In contrast, SD3/Flux do use concatenation because their DiT architecture is designed for it from the start."}
]'></div>

