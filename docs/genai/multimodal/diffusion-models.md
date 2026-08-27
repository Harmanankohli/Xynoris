---
title: Diffusion Models
tags: [multimodal, diffusion, ddpm, stable-diffusion, unet, dit, classifier-free-guidance, ddim]
last_reviewed: 2026-07
---

# Diffusion Models

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Autoencoders & VAEs](../../deep-learning/architectures/autoencoders-vaes.md)

## TL;DR

Diffusion models generate data by learning to reverse a gradual noising process. The **forward process** adds noise until data becomes pure noise; the **reverse process** learns to denoise step-by-step. **DDPM** formalized this with a tractable training objective. **Latent diffusion** (Stable Diffusion) operates in a compressed latent space via a VAE. **Classifier-free guidance** trades diversity for fidelity by interpolating between conditional and unconditional predictions.

## Intuition

Imagine erasing a pencil drawing by slowly smudging it — after enough smudges, it's just gray blur. Now imagine training a neural net to *un-smudge* one step at a time: given a slightly smudged drawing, it predicts what the cleaner version looked like one step earlier. If you chain enough un-smudging steps starting from pure static, you get a clean drawing that never existed.

The key insight: it's easier to learn small denoising steps than to generate a complete image from scratch (which is what GANs try to do). Each step only needs to remove a tiny bit of noise — a much simpler function to learn.

## How It Works

### Forward Process (Diffusion)

Starting from clean data $\mathbf{x}_0$, we add noise progressively. At each step $t$, we slightly dim the previous image (multiply by $\sqrt{1-\beta_t}$, a number just under 1) and add a small burst of Gaussian noise:

$$q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t; \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1},\, \beta_t \mathbf{I})$$


The noise schedule $\beta_t$ controls how much noise is added at each step. Using the reparameterization trick, we can jump directly to any timestep without simulating every step in between — the noisy image at step $t$ is just a fixed blend of the clean image and random noise:

$$q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\, (1 - \bar{\alpha}_t)\mathbf{I})$$


The cumulative product $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$ where $\alpha_t = 1 - \beta_t$. As $T \to \infty$, $\mathbf{x}_T$ approaches isotropic Gaussian noise. This closed-form forward process lets us train without simulating every step.

???+ eli5 "🧸 Explain Like I'm 5"
    The forward process is the easy, boring direction: take a real image and bury it in noise, step by step, until it's pure static. The clever trick: you don't have to replay every step to reach step t. There's a closed-form formula — a specific blend of the original image and random noise, controlled by a noise schedule parameter at time t — that jumps directly to any noise level in one shot. This makes training fast: for each training example, randomly pick a noise level, corrupt the image directly to that level, and ask the model to undo it. No need to simulate a thousand steps during training.

### Reverse Process (Denoising)

The model learns to reverse each noisy step: given a noisy image $\mathbf{x}_t$, predict the slightly cleaner image $\mathbf{x}_{t-1}$. The true reverse is mathematically intractable, so DDPM approximates it with a Gaussian whose mean $\boldsymbol{\mu}_\theta$ is predicted by a neural network with parameters $\theta$:

$$p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t),\, \sigma_t^2 \mathbf{I})$$


The model predicts the mean of the reverse distribution at each timestep.

### DDPM Training Objective

Instead of predicting $\mathbf{x}_{t-1}$ directly, the model predicts the **noise** $\boldsymbol{\epsilon}$ that was added:

$$\mathcal{L}_{\text{simple}} = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \|^2 \right]$$


This is equivalent to learning a weighted combination of all denoising terms.

???+ eli5 "🧸 Explain Like I'm 5"
    The reverse process is the interesting direction: start from pure noise and clean it one step at a time. At each step the model looks at the current noisy image and guesses what noise was added to create it. Subtract that estimated noise and you get a slightly less noisy image. Repeat 50 to 1,000 times and you arrive at a sharp photo. The model is trained to make this noise prediction accurate across all noise levels, from nearly-pure-noise (early steps) to nearly-clean-image (late steps). Learning to predict noise is equivalent to learning to reverse the forward process.

```mermaid
flowchart LR
    subgraph Forward["Forward Process"]
        X0["x₀\nclean"] -->|+noise β₁| X1["x₁"]
        X1 -->|+noise β₂| X2["x₂"]
        X2 -->|"... "| XT["xT\npure noise"]
    end
    subgraph Reverse["Reverse Process (learned)"]
        XT2["xT"] -->|-noise| XR1["xT-1"]
        XR1 -->|-noise| XR2["xT-2"]
        XR2 -->|"..."| X02["x₀\ngenerated"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Latent Diffusion (Stable Diffusion)

Running diffusion on raw pixels ($512 \times 512 \times 3$) is expensive. Latent diffusion compresses the image first:

1. **VAE encoder** maps image $\mathbf{x}$ to latent $\mathbf{z} = \mathcal{E}(\mathbf{x})$ (typically $64 \times 64 \times 4$)
2. **Diffusion runs in latent space** — the U-Net denoises $\mathbf{z}_t$ conditioned on text embeddings
3. **VAE decoder** maps clean latent back to pixel space $\hat{\mathbf{x}} = \mathcal{D}(\mathbf{z}_0)$

This is $64\times$ fewer spatial elements than pixel-space diffusion.

```mermaid
flowchart TD
    I[Image 512×512] -->|VAE Encoder| L[Latent 64×64×4]
    L -->|Add noise| LN[Noisy Latent]
    LN --> UN[UNet Denoiser]
    T[Text Prompt] --> CLIP[CLIP Encoder]
    CLIP -->|Cross-attention| UN
    Timestep -->|Embedding| UN
    UN -->|Predicted noise| CL2[Clean Latent]
    CL2 -->|VAE Decoder| O[Generated Image 512×512]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### U-Net vs DiT

| Aspect | U-Net | DiT |
|--------|-------|-----|
| Architecture | Conv encoder-decoder with skip connections | Transformer with adaptive layer norm (adaLN-Zero) |
| Conditioning | Cross-attention for text, timestep via sinusoidal embedding | Modulated attention, timestep via adaLN |
| Scaling | Moderate (1-2B params) | Better (4-8B+ params) |
| Used in | Stable Diffusion 1.5/2/XL | SD3, Flux, SORA |

DiT replaces the U-Net backbone with a Vision Transformer, using adaptive layer norm (adaLN-Zero) to inject timestep and class information. It scales more predictably with compute.

### Classifier-Free Guidance (CFG)

During training, the model randomly drops the conditioning (text) with some probability (e.g., 10%), learning both conditional $\boldsymbol{\epsilon}_\theta(\mathbf{z}_t, c)$ and unconditional $\boldsymbol{\epsilon}_\theta(\mathbf{z}_t, \emptyset)$ predictions. At inference:

$$\hat{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, \emptyset) + w \cdot (\boldsymbol{\epsilon}_\theta(\mathbf{z}_t, c) - \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, \emptyset))$$


where $w$ is the guidance scale. $w = 1$ is standard sampling; $w > 1$ (typically 7-12) amplifies the conditioning signal at the cost of diversity. $w < 1$ gives more diverse but less prompt-faithful images.

???+ eli5 "🧸 Explain Like I'm 5"
    Classifier-free guidance is a trick to make the model follow your text prompt more closely. During training, randomly drop the prompt ~10% of the time so the model learns to generate both with and without a prompt. At generation time, run the model twice: once with your prompt (conditional) and once without (unconditional). Then push the generation extra far in the direction the prompt suggested, beyond what the conditional run alone would give. The guidance scale is the knob: high scale = slavishly follows the prompt but less creative variety; low scale = more diversity but may drift from the prompt. Most images use 7–10.

### DDIM: Faster Sampling

DDPM requires $T = 1000$ sequential steps. DDIM (Denoising Diffusion Implicit Models) reformulates the reverse process as a non-Markovian process that allows **skipping steps**:

$$\mathbf{x}_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \underbrace{\left( \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{\bar{\alpha}_t}} \right)}_{\text{"predicted } \mathbf{x}_0\text{"}} + \sqrt{1 - \bar{\alpha}_{t-1} - \sigma_t^2}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) + \sigma_t \boldsymbol{\epsilon}_t$$

???+ eli5 "🧸 Explain Like I'm 5"
    For DDIM: Faster Sampling, this formula controls how much individual information can leak. Stronger privacy hides people better but adds more noise; weaker privacy keeps answers cleaner but protects less.


Setting $\sigma_t = 0$ makes the process deterministic — the same noise always produces the same image. DDIM with 50 steps often matches DDPM with 1000 steps.

## Key Equations

**Forward process (closed form)**:

$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

**DDPM loss**:

$$\mathcal{L}_{\text{simple}} = \mathbb{E}_{t \sim \mathcal{U}[1,T],\, \boldsymbol{\epsilon} \sim \mathcal{N}} \left[ \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \|^2 \right]$$

**Classifier-free guidance** ($w = 1$ is standard conditional; $w > 1$ amplifies conditioning):

$$\hat{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, \emptyset) + w\,(\boldsymbol{\epsilon}_\theta(\mathbf{z}_t, c) - \boldsymbol{\epsilon}_\theta(\mathbf{z}_t, \emptyset))$$

???+ eli5 "🧸 Explain Like I'm 5"
    The three core diffusion equations work together. The forward process x_t = sqrt(ᾱ_t)·x_0 +
    sqrt(1-ᾱ_t)·ε blends the original image x_0 with pure noise ε: at t=0 you have the clean image,
    at t=T pure noise. ᾱ_t is a schedule that shrinks the image contribution and grows the noise
    contribution as t increases. Training then teaches the network ε_θ to predict which noise was
    added, minimizing ‖ε − ε_θ(x_t, t)‖² — a plain MSE between true and predicted noise. The CFG
    formula steers generation: run the denoiser twice — once with the text prompt c, once without
    (∅ = unconditioned), then amplify the difference by w. w=1 is normal; w=7 makes the output
    much more tightly matched to the prompt at the cost of diversity.

**Fréchet Inception Distance (FID)** — generation quality metric:

$$\text{FID} = \| \boldsymbol{\mu}_r - \boldsymbol{\mu}_g \|^2 + \text{Tr}\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g)^{1/2}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    FID measures how similar generated images are to real ones by comparing their distributions in
    feature space rather than pixel space. Run both real and generated images through a pretrained
    Inception network to get feature vectors. Compute the mean (μ) and covariance (Σ) of each set.
    FID sums two gaps: the squared distance between the means (are the average features in the same
    place?) and the trace term (are the shapes/spreads of the distributions similar?). Lower FID is
    better — FID=0 means the generated distribution is identical to real. Human-quality generations
    typically score FID<10; poor generators score FID>100. The Inception features capture perceptual
    quality: sharpness, diversity, realism — not just pixel matching.

FID compares the feature distributions of real and generated images using a pretrained Inception network.

## Code Implementation

### DDPM Training Loop

```python
import torch
import torch.nn as nn

def ddpm_loss(model, x0, t, noise=None):
    """Compute DDPM simplified training loss."""
    if noise is None:
        noise = torch.randn_like(x0)

    # Forward process: add noise
    alpha_bar = get_alpha_bar(t)  # precomputed schedule
    x_t = alpha_bar.sqrt() * x0 + (1 - alpha_bar).sqrt() * noise

    # Predict noise
    predicted_noise = model(x_t, t)

    return nn.functional.mse_loss(predicted_noise, noise)

# Training loop
for epoch in range(num_epochs):
    for x0 in dataloader:
        t = torch.randint(0, T, (x0.shape[0],))
        loss = ddpm_loss(unet, x0, t)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
```

### DDIM Sampling

```python
@torch.no_grad()
def ddim_sample(model, shape, steps=50, eta=0.0, cfg_scale=7.5, cond=None):
    """DDIM sampling with classifier-free guidance."""
    x = torch.randn(shape)
    timesteps = torch.linspace(T - 1, 0, steps).long()

    for i, t in enumerate(timesteps):
        t_batch = t.expand(shape[0])

        # Classifier-free guidance
        noise_cond = model(x, t_batch, cond)
        noise_uncond = model(x, t_batch, None)
        noise_pred = noise_uncond + cfg_scale * (noise_cond - noise_uncond)

        # DDIM update
        alpha_bar_t = get_alpha_bar(t)
        alpha_bar_prev = get_alpha_bar(timesteps[i + 1]) if i + 1 < len(timesteps) else torch.tensor(1.0)

        x0_pred = (x - (1 - alpha_bar_t).sqrt() * noise_pred) / alpha_bar_t.sqrt()
        sigma = eta * ((1 - alpha_bar_prev) / (1 - alpha_bar_t) * (1 - alpha_bar_t / alpha_bar_prev)).sqrt()
        dir_xt = (1 - alpha_bar_prev - sigma**2).sqrt() * noise_pred
        x = alpha_bar_prev.sqrt() * x0_pred + dir_xt + sigma * torch.randn_like(x)

    return x
```

## Interview Angle

- **"Why diffusion over GANs?"** — More stable training (no mode collapse, no adversarial min-max), better coverage of the data distribution, controllable generation via guidance. GANs are faster at inference (single forward pass) but harder to train.
- **"Why latent diffusion over pixel diffusion?"** — Compute. A $512\times512$ image has 786K pixels; a $64\times64\times4$ latent has 16K elements. The VAE handles high-frequency details; diffusion handles structure.
- **"What does classifier-free guidance do?"** — It amplifies the conditioning signal by extrapolating away from the unconditional prediction. Higher $w$ = more prompt adherence but less diversity and potential artifacts.
- **"DDPM vs DDIM?"** — DDPM is stochastic (1000 steps, different output each time). DDIM is deterministic and fast (50 steps, same output for same noise). DDIM enables interpolation in latent space.

## Common Follow-Up Questions

1. How does the noise schedule ($\beta_t$) affect generation quality?
2. Why does CFG create artifacts at very high guidance scales?
3. How does inpainting work with diffusion models?
4. What's the role of the VAE in Stable Diffusion — what information is lost in compression?
5. How do consistency models distill diffusion into single-step generators?

## Common Mistakes

- **Confusing forward and reverse processes**: Forward is fixed (add noise); reverse is learned (remove noise). The training objective is to approximate the reverse.
- **Ignoring the VAE bottleneck**: Latent diffusion's quality ceiling is bounded by the VAE's reconstruction quality. Fine details (text, small faces) often fail at the VAE level, not the diffusion level.
- **Over-guidancing**: CFG scale > 15 typically produces oversaturated, artifact-heavy images. The sweet spot is usually 5-10 for SD, 3-5 for Flux.
- **Treating diffusion as slow**: Modern schedulers (DPM-Solver, Consistency Models) achieve 4-8 step generation with near-DDPM quality.

## Connections

- **→ [Text-to-Image](text-to-image.md)**: Stable Diffusion is a latent diffusion model; ControlNet and other conditioning mechanisms build on this.
- **→ [Vision-Language Models](vision-language-models.md)**: CLIP provides the text conditioning signal for diffusion models.
- **→ [Video Understanding](video-understanding.md)**: Video diffusion models (Sora, Runway) extend image diffusion to temporal dimension.
- **[Video Generation & World Models](video-generation-world-models.md)** — Extends diffusion to temporal generation, covering Sora, Runway, and world model approaches.
- **[Diffusion Sampler from Scratch](../../coding/genai-from-scratch/diffusion-sampler.md)** — Implement DDPM and DDIM sampling loops from scratch to build intuition.
- **[Flow Matching & Rectified Flow](flow-matching.md)** — The paradigm that replaced DDPM as the default generative approach — deterministic velocity fields and 1-4 step sampling.
- **[Flow Matching vs. Diffusion](../comparisons/flow-matching-vs-diffusion.md)** — Side-by-side comparison of training objectives, sampling speed, and when to use each.
- **[3D & Spatial AI](3d-and-spatial-ai.md)** — Diffusion extends to 3D generation (DreamFusion, 3D Gaussian Splatting) for spatial content creation.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In DDPM, what does the model learn to predict during training?", "options": ["The clean image x₀ directly", "The noise ε added at each timestep", "The reverse transition probability q(x_{t-1}|x_t)", "The noise schedule β_t"], "correct": 1, "explanation": "DDPM simplifies the training objective by predicting the noise ε that was added during the forward process, rather than predicting x_{t-1} directly. The loss is MSE between the true noise and the predicted noise: L = E[‖ε - ε_θ(x_t, t)‖²]. This reparameterization makes training stable and tractable."}, {"question": "Why does latent diffusion (Stable Diffusion) operate in a compressed latent space instead of pixel space?", "options": ["Pixel space diffusion produces blurry outputs", "Latent space has better semantic structure for text conditioning", "It reduces spatial elements by ~64×, making high-resolution generation practical", "The VAE decoder adds perceptual details that diffusion cannot generate"], "correct": 2, "explanation": "A 512×512 image has ~786K spatial elements, while a 64×64×4 latent has ~16K elements — roughly 64× fewer. This massive reduction in dimensionality makes diffusion computationally feasible at high resolutions. The VAE handles fine-grained pixel details while the diffusion model handles structure and semantics."}, {"question": "What is the effect of setting σ_t = 0 in DDIM sampling?", "options": ["The sampling becomes stochastic with higher diversity", "The sampling becomes deterministic — same noise always produces the same image", "The sampling requires more steps to converge", "The model outputs are identical to DDPM with 1000 steps"], "correct": 1, "explanation": "When σ_t = 0 in the DDIM formulation, the stochastic term disappears and the reverse process becomes fully deterministic. This means the same initial noise z_T always generates the same image, enabling latent space interpolation and reproducible generation. DDIM with 50 steps often matches DDPM quality with 1000 stochastic steps."}, {"question": "Why does classifier-free guidance (CFG) with very high guidance scales (w > 15) produce artifacts?", "options": ["The unconditional prediction becomes dominant and collapses to a mode", "The model amplifies the conditioning signal to the point of oversaturation and loss of diversity", "High guidance scales cause numerical instability in the U-Net", "The text encoder embeddings get amplified beyond their training distribution"], "correct": 1, "explanation": "CFG extrapolates away from the unconditional prediction toward the conditional one via ε̂ = ε(z_t, ∅) + w·(ε(z_t, c) - ε(z_t, ∅)). At very high w, this extrapolation pushes the denoised output into out-of-distribution regions, causing oversaturated colors, high-frequency artifacts, and mode collapse. The sweet spot is typically w ∈ [5, 12]."}, {"question": "What architectural advantage does DiT have over U-Net as a diffusion backbone?", "options": ["DiT uses skip connections that preserve fine spatial details better", "DiT processes images as patch tokens, enabling scaling laws similar to language Transformers", "DiT requires fewer parameters to achieve the same generation quality", "DiT eliminates the need for classifier-free guidance"], "correct": 1, "explanation": "DiT treats images as sequences of patches (like ViT) and uses adaptive layer norm (adaLN-Zero) to inject conditioning. This Transformer-based architecture scales more predictably with compute following scaling laws, enabling 4-8B+ parameter models (SD3, Flux, Sora). U-Net scaling plateaus due to its convolutional inductive biases."}]'></div>
<div class="flashcard-deck" data-deck-id="diffusion-models" data-cards='[{"front": "What does a DDPM model learn to predict during training?", "back": "The model learns to predict the noise epsilon added during the forward process, not the clean image directly. The loss is MSE between actual noise and predicted noise at a randomly sampled timestep."}, {"front": "Why does latent diffusion operate in a compressed space?", "back": "A 512x512 image has about 786K spatial elements while a 64x64x4 latent has about 16K elements, a 64x reduction. This makes high-resolution generation computationally feasible."}, {"front": "What does classifier-free guidance do and how does it work?", "back": "CFG amplifies the conditioning signal by extrapolating away from the unconditional prediction. During training the prompt is randomly dropped 10% of the time. At inference both conditional and unconditional predictions are interpolated."}, {"front": "What is the difference between DDPM and DDIM sampling?", "back": "DDPM is stochastic with 1000 steps. DDIM reformulates the reverse process as non-Markovian, allowing deterministic sampling with step skipping (50 steps often match 1000-step DDPM quality)."}, {"front": "How does U-Net in diffusion compare to DiT?", "back": "U-Net uses convolutional encoder-decoder with skip connections. DiT replaces this with a Vision Transformer using adaptive layer norm for conditioning. DiT scales better to larger parameter counts."}, {"front": "What is the Frechet Inception Distance and what does it measure?", "back": "FID compares feature distributions of real and generated images in Inception-v3 space using mean and covariance. Lower values indicate better quality and diversity. It measures distributional similarity, not text alignment."}, {"front": "How does the forward process allow jumping to any timestep directly?", "back": "Using the reparameterization trick: x_t = sqrt(alpha_bar_t) times x_0 + sqrt(1 - alpha_bar_t) times epsilon. The cumulative product alpha_bar_t allows computing the noisy image at any timestep directly."}]'></div>


