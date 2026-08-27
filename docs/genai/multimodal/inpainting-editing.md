---
title: "Inpainting and Editing"
tags:
  - multimodal
  - generative-ai
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Inpainting and Editing

## TL;DR

Inpainting fills missing or masked image regions with plausible content. Diffusion-based inpainting works by replacing the unmasked region with known pixels at each denoising step — the model fills only the hole while preserving context. **Outpainting** extends this to expand images beyond their original boundaries by masking outside the canvas. **Diffusion-based editing** methods go further: **SDEdit** adds noise to an input image then denoises toward a target prompt; **instruct-pix2pix** fine-tunes on paired edit instructions for instruction-guided editing; **DDIM inversion** inverts the sampling process to recover the latent noise that generated an image, then edits in latent space. The core trade-off across all methods is edit faithfulness (does the edit match the instruction?) vs. image consistency (does it preserve the unedited content?).

## Intuition

Inpainting is the digital equivalent of a museum restorer filling in a damaged section of a painting. The restorer studies the surrounding brushstrokes, color palette, and composition, then paints content that matches the original artist's style. Diffusion inpainting does the same: at each denoising step, it "looks" at the unmasked region for context and generates content for the masked region that is statistically consistent.

Outpainting is like asking an artist to extend a photo beyond its frame — what's to the left of this doorway? The artist infers the scene extension from the visible context.

Editing via SDEdit is like taking a photo, scribbling over it with a marker, and asking "make this look like a watercolor painting." The model starts from your marked-up image and gradually removes the scribbles while steering toward the desired style. Instruct-pix2pix is like telling an editor "make the sky sunset" and having the editor change only the sky while keeping everything else intact.

!!! tip "Analogy"
    Inpainting is a game of telephone with a picture. You show someone the top half of a photo and ask them to complete the bottom half, then compare to the original. The good ones (diffusion models) are excellent at this — they've seen millions of complete images and know what bottoms typically look like given the top context.

## How It Works

### Diffusion-Based Inpainting

The standard approach for diffusion inpainting blends known pixels at each reverse step. Given a binary mask $m$ where $m_i = 1$ for known pixels and $m_i = 0$ for masked (to inpaint) pixels:

$$ \hat{\mathbf{x}}_{t-1} \sim p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) $$

This line isolates the intermediate quantity that the next equation solves or substitutes.



$$ \mathbf{x}_{t-1} = m \odot \underbrace{\text{forward}(\mathbf{x}_0, t-1)}_{\text{known region}} + (1 - m) \odot \underbrace{\hat{\mathbf{x}}_{t-1}}_{\text{generated region}} $$


| Symbol | Meaning |
|--------|---------|
| $m$ | binary mask (1 = known, 0 = masked) |
| $\mathbf{x}_0$ | original input image |
| $\mathbf{x}_t$ | noisy image at timestep $t$ |
| $\text{forward}(\mathbf{x}_0, t)$ | forward process sample at step $t$ |

Read this as: at each denoising step, generate the entire image unconditionally, then overwrite the unmasked region with the known pixels at the correct noise level for that timestep. The model only gets to hallucinate the masked region, but it sees the full noisy context.

???+ eli5 "🧸 Explain Like I'm 5"
    You have a coloring book page. Someone erased a section. At each step: (1) you guess what the full page looks like. (2) Where the page was NOT erased, you copy the original coloring exactly (at the right blur level for this round). (3) Where it WAS erased, you keep your guess. Repeat 50 times, gradually sharpening. The erased region gets filled in while the rest stays faithful to the original. The mask tells you "only guess here — the rest is already known."

```mermaid
flowchart TD
    I[Original Image x₀] --> M[Mask m]
    I --> F[Forward Process to t]
    M --> F
    F -->|Noisy x_t with masked region| R[Reverse Process t→0]
    R -->|At each step: blend known pixels| FILL[Filled Image]
    FILL --> O[Output: x₀ with inpainted region]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### SDEdit: Editing via Noising and Denoising

SDEdit adds a controlled amount of noise to an input image and then denoises it with a diffusion model conditioned on a target prompt:

$$ \mathbf{x}_t \sim \mathcal{N}(\sqrt{\bar{\alpha}_t} \cdot \mathbf{x}_{\text{input}}, (1 - \bar{\alpha}_t) \mathbf{I}) $$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$ \mathbf{x}_0 \approx \text{DDIM}(\mathbf{x}_t, c_{\text{target}}) $$

???+ eli5 "🧸 Explain Like I'm 5"
    SDEdit controls edit strength through noise level t. The first formula adds Gaussian noise to the
    input image: the mean is sqrt(ᾱ_t)·x_input (the input image scaled down) and the variance is
    (1-ᾱ_t)I (noise added). At low t, ᾱ_t≈1, so x_t looks like the original image with a tiny bit
    of noise — only small edits are possible. At high t, ᾱ_t≈0, so x_t is nearly pure noise —
    the reverse pass can change almost anything. The second formula then denoises from x_t with the
    target prompt using DDIM's deterministic reverse process. Low t = faithful to input; high t =
    faithful to prompt. The t knob is the edit-strength control.

where $t$ controls the edit strength: small $t$ = small noise = minor edits; large $t$ = heavy noise = major structural changes.

| Symbol | Meaning |
|--------|---------|
| $\mathbf{x}_{\text{input}}$ | input image to edit |
| $c_{\text{target}}$ | target text prompt |
| $t$ | noise level (controls edit strength) |

Read this as: add Gaussian noise to the input until it's at timestep $t$, then run the reverse process conditioned on the target prompt. The noise erases some features; the reverse process fills them in according to the target prompt. Higher $t$ destroys more of the original structure, allowing larger edits.

**Mini-example:** Input is a photo of a red car. Target prompt is "a blue car." Set $t = 200$ (low noise): add slight noise to the red car, denoise toward "blue car." The car shape stays the same, color changes to blue. Set $t = 600$ (high noise): add heavy noise, the car shape may change to a different model or even a different object entirely. The $t$ knob trades between faithfulness to the input (low $t$) and flexibility for the edit (high $t$).

### Instruct-Pix2Pix: Instruction-Guided Editing

Instruct-Pix2Pix fine-tunes on a dataset of (input image, edit instruction, target image) triples generated by GPT-3 + a text-to-image model. It uses a conditional diffusion model where the condition is the concatenation of the input image and the instruction embedding:

$$ \mathcal{L} = \mathbb{E}_{\mathbf{x}, c_I, c_T, \boldsymbol{\epsilon}, t} \left[ \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, c_I, c_T) \|^2 \right] $$

where $c_I$ is the CLIP embedding of the input image and $c_T$ is the embedding of the edit instruction. The model must learn which parts of the image to change based on the instruction alone — no mask needed.

The key insight: by training on synthetic edit pairs, the model learns to localize edits. When the instruction says "make the sky sunset," the model learns to change only the sky region because it saw many examples where "sky" corresponds to the upper portion of the image. No user-provided mask required.

### DDIM Inversion

DDIM (Denoising Diffusion Implicit Models) offers a deterministic reverse process. This means you can **invert** it: given an image $x_0$, find the noise latent $x_T$ that, when denoised with DDIM, reproduces $x_0$ exactly.

$$ \mathbf{x}_{t+1} = \sqrt{\bar{\alpha}_{t+1}} \left( \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t} \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{\bar{\alpha}_t}} \right) + \sqrt{1 - \bar{\alpha}_{t+1}} \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) $$

???+ eli5 "🧸 Explain Like I'm 5"
    Instruct-Pix2Pix's loss trains a diffusion model to take two conditioning signals at once: the
    CLIP embedding of the input image c_I and the text instruction c_T. The loss is the standard
    diffusion MSE — predict the noise ε that was added to x_t given both conditioning signals — but
    the model must learn which image regions to change using only the text instruction as a guide.
    DDIM inversion goes the other direction: given a real photo x_0, it runs the DDIM forward step
    repeatedly to find x_T. The formula takes the current noisy image x_t, predicts what noise was
    added, subtracts it to estimate x_0, then re-noisifies to x_{t+1}. Running this from t=0 to T
    gives the inversion. Once you have x_T, you can edit by swapping the text conditioning and
    running DDIM backward — the image changes while preserving structure encoded in x_T.

This is the DDIM forward (inversion) step. Given $x_0$, iterate this to get $x_T$. Then edit by modifying the latent (changing the CLIP embedding, modifying cross-attention maps) and run DDIM reverse to get the edited image.

The trade-off: DDIM inversion is lossy for most real-world images because $x_0$ was not generated by the diffusion model. The inverted $x_T$ doesn't perfectly reconstruct $x_0$ — you get reconstruction errors. Methods like **Null-text Inversion** and **Negative-prompt Inversion** reduce this error by optimizing the unconditional embedding during inversion.

## Code Implementation

### Diffusion Inpainting (RePaint Style)

```python
import torch
import torch.nn as nn

def diffusion_inpaint(model, image, mask, num_steps=50):
    """Diffusion-based inpainting using RePaint-style blending.
    model: diffusion denoiser (predicts noise)
    image: torch.Tensor [1, 3, H, W] in [0, 1]
    mask: torch.Tensor [1, 1, H, W], 1 = known, 0 = to inpaint
    """
    model.eval()
    T = model.num_timesteps
    timesteps = torch.linspace(T - 1, 0, num_steps).long()

    # Start from pure noise in the masked region, known image in unmasked
    x = torch.randn_like(image)
    x = mask * image + (1 - mask) * x  # initialize known pixels

    for t in timesteps:
        t_batch = t.expand(image.shape[0])

        # Predict noise
        predicted_noise = model(x, t_batch)

        # DDPM reverse step: x_{t-1} from x_t
        alpha_t = model.alphas[t]
        alpha_bar_t = model.alpha_bars[t]
        beta_t = 1 - alpha_t

        # Predict x_0 from x_t
        x0_pred = (x - (1 - alpha_bar_t).sqrt() * predicted_noise) / alpha_bar_t.sqrt()

        # Compute x_{t-1} (simplified DDPM step)
        mean = (1 / alpha_t.sqrt()) * (x - (beta_t / (1 - alpha_bar_t).sqrt()) * predicted_noise)
        noise = torch.randn_like(x) if t > 0 else 0
        x_prev = mean + beta_t.sqrt() * noise

        # Blend: known region from forward process at t-1, unknown from prediction
        if t > 0:
            # Forward process sample for known region at timestep t-1
            alpha_bar_prev = model.alpha_bars[t - 1]
            known_part = alpha_bar_prev.sqrt() * image + (1 - alpha_bar_prev).sqrt() * torch.randn_like(image)
            generated_part = x_prev

            # Resize mask to match if needed
            x = mask * known_part + (1 - mask) * generated_part
        else:
            x = mask * image + (1 - mask) * x_prev

    return x

def sdedit_edit(model, input_image, target_prompt, noise_level=0.4, num_steps=50):
    """SDEdit: add noise then denoise toward target prompt."""
    model.eval()

    # Add controlled noise
    T = model.num_timesteps
    t_start = int(noise_level * T)  # timestep to start denoising from

    alpha_bar = model.alpha_bars[t_start]
    noise = torch.randn_like(input_image)
    x_t = alpha_bar.sqrt() * input_image + (1 - alpha_bar).sqrt() * noise

    # Denoise from t_start to 0 with target prompt
    timesteps = torch.linspace(t_start - 1, 0, num_steps).long()
    x = x_t

    for t in timesteps:
        t_batch = t.expand(input_image.shape[0])
        predicted_noise = model(x, t_batch, target_prompt)

        alpha_t = model.alphas[t]
        beta_t = 1 - alpha_t

        mean = (1 / alpha_t.sqrt()) * (x - (beta_t / (1 - model.alpha_bars[t]).sqrt()) * predicted_noise)
        noise = torch.randn_like(x) if t > 0 else 0
        x = mean + beta_t.sqrt() * noise

    return x

# Simplified DDIM inversion
def ddim_invert(model, x0, num_steps=50):
    """Invert DDIM: find x_T that produces x0."""
    model.eval()
    T = model.num_timesteps
    timesteps = torch.linspace(0, T - 1, num_steps).long()  # forward!

    x = x0
    for i in range(len(timesteps) - 1):
        t = timesteps[i]
        t_next = timesteps[i + 1]
        t_batch = t.expand(x0.shape[0])

        pred_noise = model(x, t_batch)

        alpha_bar_t = model.alpha_bars[t]
        alpha_bar_next = model.alpha_bars[t_next]

        # DDIM forward (inversion) step
        x0_pred = (x - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()
        x = alpha_bar_next.sqrt() * x0_pred + (1 - alpha_bar_next).sqrt() * pred_noise

    return x

# Mask-guided editing with cross-attention control
def edit_with_ca_control(model, x0, source_prompt, target_prompt, mask, num_steps=50):
    """Edit image by modifying cross-attention maps during DDIM sampling.
    Keeps attention maps for source tokens in unmasked region,
    uses target tokens in masked region.
    """
    # Invert to get initial noise
    xT = ddim_invert(model, x0, num_steps)

    # Denoise with modified cross-attention
    x = xT
    timesteps = torch.linspace(T - 1, 0, num_steps).long()

    for t in timesteps:
        t_batch = t.expand(x0.shape[0])

        # Run both source and target prompts
        noise_source = model(x, t_batch, source_prompt)
        noise_target = model(x, t_batch, target_prompt)

        # Blend: source noise outside mask, target noise inside mask
        noise_pred = (1 - mask) * noise_target + mask * noise_source

        # DDIM step
        alpha_bar_t = model.alpha_bars[t]
        # ... (standard DDIM update with noise_pred)

    return x
```

## Interview Angle

- **"How does diffusion inpainting differ from traditional inpainting methods?"** — Traditional methods use texture synthesis (copy-paste patches from known regions) or edge-connect (complete edges then fill). Diffusion models generate semantically plausible content — they don't just copy textures, they understand what should be there. For example, filling a missing eye region: traditional methods might produce a skin-colored blob; diffusion produces a realistic eye.
- **"How does SDEdit control edit strength?"** — The noise level $t$ controls how much of the original structure is destroyed. Low $t$ (e.g., 0.1 × T): only adds slight noise, denoising produces a very similar image with minor changes (color shift, style transfer). High $t$ (e.g., 0.7 × T): destroys most structure, allowing major compositional changes. This is a single knob for the edit faithfulness vs. flexibility trade-off.
- **"Why does DDIM inversion have reconstruction errors for real images?"** — DDIM inversion assumes the image was generated by the diffusion model. Real images have distribution that doesn't exactly match the model's learned distribution. During inversion, the ODE approximation accumulates errors. Methods like Null-text Inversion optimize the unconditional embedding to minimize these errors, and Negative-prompt Inversion uses classifier-free guidance with inverted prompts to improve reconstruction.
- **"How does instruct-pix2pix learn to edit without a mask?"** — It trains on a synthetic dataset of (input, instruction, output) triples. The model learns implicit localization from the instruction text: "make the sky sunset" correlates with the upper image region across thousands of examples. The model doesn't need an explicit mask because it learned the mapping from instruction text to spatial region. This is limited by the training data distribution — unusual instructions may produce unexpected edits.
- **"What's the trade-off between inpainting and outpainting?"** — Inpainting fills interior masked regions where context surrounds the hole on all sides. Outpainting extends boundaries where context exists on only one or two sides. Outpainting is harder because there's less conditioning information. Both use the same blending mechanism but with different mask geometries.
- **"How would you edit a specific object in an image without affecting the background?"** — (1) DDIM inversion + cross-attention editing: invert to $x_T$, modify cross-attention maps so the object's tokens only affect the object region (using attention masking or prompt-to-prompt). (2) Mask-guided editing: segment the object, use inpainting on the mask with a new prompt. (3) Instruct-pix2pix: provide an instruction like "change the chair to a sofa" — the model handles localization implicitly.
- **"What is prompt-to-prompt editing?"** — It edits images by manipulating cross-attention maps during the reverse diffusion process. The key insight: cross-attention maps between text tokens and image pixels reveal which words control which pixels. To change "a dog" to "a cat," you keep attention maps for all tokens except "dog→cat," so only the object changes. This enables fine-grained, mask-free editing.

## Common Mistakes & Misconceptions

- **Confusing inpainting with outpainting**: They use the same mechanism but different mask shapes. Inpainting: hole in the center. Outpainting: hole outside the original boundaries. The outpainting mask is larger and has less context.
- **Forgetting to blend at every step**: Naive approaches do one forward pass to generate the inpainted region and paste it in. Diffusion inpainting must blend at *every* denoising step, not just at the end. Blending at each step ensures the generated region is consistent with the known region at every noise level.
- **Using too high a noise level in SDEdit**: Setting $t$ too high destroys too much structure, resulting in an image that doesn't resemble the input. Setting $t$ too low means the edit doesn't take effect. The optimal $t$ depends on the desired edit magnitude — color changes need $t=0.1-0.3$, style changes need $t=0.4-0.6$, object replacement needs $t=0.6-0.8$.
- **Believing DDIM inversion is lossless**: It's not. The reconstruction is approximate, especially for out-of-distribution images. The error grows with the number of inversion steps increasing the inversion steps reduces the ODE approximation error but increases compute.
- **Assuming instruct-pix2pix works for arbitrary instructions**: The model is limited by its training data distribution. If your instruction is rare or ambiguous in the training set, the edit will fail. Safety instructions (like "make the person smile") are more reliable than geometric instructions (like "move the cup to the left").
- **Ignoring mask boundary artifacts**: The boundary between inpainted and known regions can be visible. Methods like LaMa use gated convolutions and fast Fourier transforms to handle boundaries better. Inpainting with diffusion naturally handles boundaries better because the blending happens at every step, but visible seams still occur at very low noise levels.

## Connections

- **[Diffusion Models](diffusion-models.md)**: Inpainting, SDEdit, and DDIM inversion all build on the core diffusion framework. The forward and reverse processes are the same; only the conditioning and blending differ.
- **[Text-to-Image Generation](text-to-image.md)**: Instruct-pix2pix fine-tunes a text-to-image model for editing. Text-to-image capabilities determine the quality of prompt-guided edits.
- **[ControlNet & Conditioning](controlnet-conditioning.md)**: ControlNet adds spatial conditioning (canny edges, depth maps, pose) to diffusion models, enabling spatially-aware editing. Combining ControlNet with inpainting gives pixel-precise control over edited regions.
- **[Vision-Language Models](vision-language-models.md)**: CLIP provides the text conditioning that enables prompt-guided editing. CLIP embeddings encode both image and text in a shared space for instruction understanding.
- **[Generative Evaluation Metrics](../evaluation/generative-evaluation-metrics.md)**: FID measures overall quality, CLIP Score measures prompt alignment, LPIPS measures perceptual similarity to the original. All three are relevant for editing evaluation.
- **[Flow Matching](flow-matching.md)**: Modern flow-matching models (Flux, SD3) use deterministic rectified flows, which have cleaner inversion properties than DDIM — less reconstruction error, more reliable editing.
- **[3D & Spatial AI](3d-and-spatial-ai.md)**: Neural fields and 3D representations enable viewpoint-consistent editing of 3D scenes, extending 2D inpainting/editing to 3D.

## Knowledge Check

<div class="quiz" data-questions='[
    {"question": "Why must diffusion inpainting blend known pixels into the generated result at every denoising step rather than only at the end?", "options": ["Blending at every step ensures the generated region stays consistent with the known region at each noise level, preventing boundary artifacts", "The forward process can only be applied to the known region at each individual timestep", "Blending at every step reduces the total number of denoising steps required", "The model can only generate the masked region when the known region is provided at every step"], "correct": 0, "explanation": "At each denoising step, the known region must be at the correct noise level for that timestep. If you only blend at the end, the known region (which has no noise) would be inconsistent with the generated region (which was created from noise). Blending ensures both regions are at the same noise level at every step, producing a seamless transition at the mask boundary."},
    {"question": "How does SDEdit control the strength of an edit?", "options": ["By adjusting the classifier-free guidance scale during denoising", "By varying the noise level t added to the input image before denoising toward the target prompt", "By changing the number of timesteps in the denoising process", "By interpolating between the input image and the target prompt in pixel space"], "correct": 1, "explanation": "SDEdit adds noise at level t to the input image, then denoises from timestep t toward the target prompt. Higher t destroys more of the original structure, allowing larger edits. Lower t preserves more of the input, producing subtle changes. The noise level controls the edit faithfulness vs. flexibility trade-off directly."},
    {"question": "What causes reconstruction errors in DDIM inversion for real images?", "options": ["The DDIM forward process is stochastic and cannot be inverted deterministically", "Real images do not perfectly match the diffusion models learned distribution, and the ODE approximation accumulates errors during inversion", "DDIM inversion requires the exact noise schedule used during training, which is typically unknown", "The VAE encoder in latent diffusion models discards phase information that is needed for inversion"], "correct": 1, "explanation": "DDIM inversion assumes the image lies exactly on the models learned manifold. Real images have a slightly different distribution. During the inversion ODE, this distribution mismatch causes the model to predict noise that diverges from the true reverse path. The error accumulates over steps. Methods like Null-text Inversion optimize the unconditional embedding to minimize this accumulated error."},
    {"question": "How does instruct-pix2pix learn to edit images without requiring user-provided masks?", "options": ["It uses a pretrained segmentation model to automatically mask the relevant region based on the instruction", "It trains on synthetic (input, instruction, output) triples and learns implicit localization: the instruction text correlates with specific spatial regions across training examples", "It applies the edit to every pixel equally, relying on the instruction to specify which changes are visible", "It uses attention rollouts from the CLIP text encoder to identify the spatial region corresponding to the instruction"], "correct": 1, "explanation": "Instruct-pix2pix generates training data using GPT-3 to create edit instructions and a text-to-image model to create the edited outputs. The model learns that instructions like make the sky sunset\" correlate with the upper portion of images. It doesn&#39;t need a mask because it learned the spatial mapping from instruction text to edit region from thousands of synthetic examples. However, this limits it to instructions well-represented in the training distribution."},
    {"question": "What is the core trade-off in diffusion-based image editing?", "options": ["Training speed vs. inference speed", "Edit faithfulness (does the edit match the instruction?) vs. image consistency (does it preserve unedited content?)", "Output resolution vs. generation diversity", "Model size vs. edit precision"], "correct": 1, "explanation": "All editing methods face the faithfulness vs. consistency trade-off. A strong edit (high guidance scale, high noise level in SDEdit) better matches the target prompt but may change unintended parts of the image. A conservative edit preserves the original better but may not fully realize the instruction. This manifests in SDEdit as the noise level t, in guidance-based methods as the CFG scale, and in attention-based methods as the injection strength."}
]'></div>

