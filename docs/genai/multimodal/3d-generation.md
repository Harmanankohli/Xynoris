---
title: "3D Generation"
tags:
  - multimodal
  - generative-ai
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# 3D Generation

## TL;DR

3D generation creates 3D assets from text, images, or video. **NeRF** (Neural Radiance Fields) pioneered this by learning a continuous function mapping 3D coordinates and viewing direction to color and density — enabling photorealistic novel-view synthesis from sparse inputs. **Score Distillation Sampling (SDS)** repurposes pre-trained 2D diffusion models as 3D critics: it optimizes a 3D representation so that renders from any angle match what the 2D diffusion model considers realistic. **Multi-view diffusion** (Zero-1-to-3, MVDream, CAT3D) fine-tunes diffusion models to generate consistent multi-view images of an object, which can then be lifted to 3D via reconstruction. The core challenge is 3D consistency: each method must ensure that different views of the same object look coherent, which is fundamentally harder than 2D generation.

## Intuition

Generating 3D content is like sculpting blindfolded — you can't see the whole object at once; you feel it from different angles and must ensure each angle is consistent with the others. 2D generation is painting a single canvas; 3D generation is creating an object that looks correct from every angle.

NeRF says: treat the 3D scene as a volume of glowing particles. For any point in space and any viewing direction, predict the color and opacity of the particle at that location. To render an image, shoot a ray through the volume, sample points along it, and composite the colors weighted by opacity.

SDS says: take a pre-trained 2D diffusion model that knows what "a dragon" looks like. Start with a blob of 3D material (a NeRF, mesh, or Gaussian cloud). Render it from a random camera angle. Compare the rendered image to what the diffusion model expects for "a dragon" from that angle. Use the difference to update the 3D material. Repeat — the blob gradually shapes itself into a dragon that looks good from all angles.

Multi-view diffusion says: instead of optimizing a 3D representation directly, train a diffusion model that generates multiple consistent views simultaneously. Because it sees multiple views at once, the model learns 3D consistency by construction. Then reconstruct the 3D asset from the generated views.

```mermaid
flowchart TD
    subgraph SDS_SLERP["Score Distillation Sampling"]
        T[Text Prompt] --> D[2D Diffusion Model]
        R[Rendered View] --> D
        D -->|Score: how realistic is this view?| GRAD[Gradient Update]
        GRAD --> OPT[Optimize 3D Representation]
        OPT --> R
    end

    subgraph MV["Multi-View Diffusion"]
        T2[Text / Image] --> DM[Multi-View Diffusion Model]
        DM --> V1[View 1]
        DM --> V2[View 2]
        DM --> V3[View 3]
        V1 --> RECON[3D Reconstruction]
        V2 --> RECON
        V3 --> RECON
        RECON --> MESH[3D Mesh / NeRF / GS]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### NeRF: Neural Radiance Fields

NeRF represents a scene as a continuous 5D function:

$$ F_\Theta: (\mathbf{x}, \mathbf{d}) \to (\mathbf{c}, \sigma) $$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$ \mathbf{x} = (x, y, z) \text{ (a 3D point)}, \quad \mathbf{d} = (\theta, \phi) \text{ (viewing direction on the unit sphere)} $$

| Symbol | Meaning |
|--------|---------|
| $\mathbf{x}$ | 3D position in the scene |
| $\mathbf{d}$ | viewing direction (unit vector) |
| $\mathbf{c} = (r, g, b)$ | emitted color at that position from that direction |
| $\sigma$ | volume density (opacity) at that position |
| $F_\Theta$ | MLP with parameters $\Theta$ (typically 8-layer ReLU) |

NeRF uses positional encoding of both $\mathbf{x}$ and $\mathbf{d}$ to represent high-frequency detail (analogous to NeRF using a Fourier feature mapping):

$$ \gamma(p) = \left( \sin(2^0 \pi p), \cos(2^0 \pi p), \ldots, \sin(2^{L-1} \pi p), \cos(2^{L-1} \pi p) \right) $$

???+ eli5 "🧸 Explain Like I'm 5"
    NeRF represents a scene as a function F_Θ that takes a 3D position (x, y, z) and a viewing
    direction (θ, φ — which way you're looking) and outputs a color (r, g, b) and density σ (how
    opaque the space is at that point). It's like asking: "if I stand here and look that way, what
    color do I see, and how much does the material block my view?" The positional encoding γ(p)
    helps the MLP capture fine detail: instead of feeding raw coordinates, it maps each number p to
    a sequence of sines and cosines at different frequencies (2^0, 2^1, ..., 2^{L-1}). Low
    frequencies capture coarse structure; high frequencies capture texture and sharp edges. Without
    it, the MLP would output blurry scenes because MLPs prefer smooth, low-frequency functions.

To render a pixel, cast a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ and compute the expected color via volume rendering:

$$ C(\mathbf{r}) = \int_{t_n}^{t_f} T(t) \, \sigma(\mathbf{r}(t)) \, \mathbf{c}(\mathbf{r}(t), \mathbf{d}) \, dt $$

This line isolates the intermediate quantity that the next equation solves or substitutes.



$$ T(t) = \exp\left(-\int_{t_n}^{t} \sigma(\mathbf{r}(s)) \, ds\right) $$


| Symbol | Meaning |
|--------|---------|
| $C(\mathbf{r})$ | rendered color for ray $\mathbf{r}$ |
| $T(t)$ | accumulated transmittance along the ray |
| $\sigma(\mathbf{r}(t))$ | density at point $t$ |
| $\mathbf{c}(\mathbf{r}(t), \mathbf{d})$ | color at point $t$ viewed from direction $\mathbf{d}$ |
| $t_n$, $t_f$ | near and far bounds of the ray |

Read this as: march along the ray, accumulating the transmittance $T(t)$ (fraction of light that reaches point $t$ without being blocked). The final pixel color is the integral over $t$ of the color at each point weighted by the density at that point and the transmittance accumulated to reach it.

???+ eli5 "🧸 Explain Like I'm 5"
    NeRF fills a 3D box with tiny invisible particles that glow. Each particle has a color and a transparency. To render an image, you shoot a ray into the box from the camera. Wherever the ray hits a particle, the particle glows, and you see its color. If a particle is transparent (density=0), you see through it to the particles behind. If it's opaque (density=1), it blocks everything behind. NeRF learns what color and transparency to assign to every particle everywhere in the box so the renderings from all camera angles match real photos.

**Training:** For each training image, sample rays through the image plane. For each ray, sample 3D points $t_i$ along it. For each point, query NeRF to get $(\mathbf{c}_i, \sigma_i)$. Composite via numerical integration (discrete sum over samples). Compute MSE loss against the ground-truth pixel color. Backpropagate.

### Score Distillation Sampling (SDS)

DreamFusion introduced SDS to generate 3D from text without any 3D training data. The core idea: treat a pre-trained 2D diffusion model as a critic that evaluates how realistic a rendered image looks from any angle.

$$ \nabla_\phi \mathcal{L}_{\text{SDS}}(\phi, \mathbf{x} = g(\phi)) = \mathbb{E}_{t, \boldsymbol{\epsilon}} \left[ w(t) \left( \hat{\boldsymbol{\epsilon}}_\theta(\mathbf{z}_t; \mathbf{y}, t) - \boldsymbol{\epsilon} \right) \frac{\partial \mathbf{x}}{\partial \phi} \right] $$


| Symbol | Meaning |
|--------|---------|
| $\phi$ | parameters of the 3D representation (e.g., NeRF weights, mesh vertices) |
| $g(\phi)$ | differentiable renderer that produces image $\mathbf{x}$ from parameters $\phi$ |
| $\mathbf{z}_t$ | noised version of rendered image $\mathbf{x}$ at timestep $t$ |
| $\hat{\boldsymbol{\epsilon}}_\theta$ | diffusion model U-Net predicting noise |
| $\mathbf{y}$ | text conditioning (prompt) |
| $w(t)$ | weighting function based on noise level |
| $\boldsymbol{\epsilon}$ | ground-truth noise added to $\mathbf{x}$ |

Read this as: render the 3D scene from a random camera angle. Add noise to the rendered image. Ask the diffusion model what noise it predicts given your text prompt. The difference between the predicted noise and the actual noise tells you how "off" the rendered image is from what the diffusion model expects. Backpropagate this error through the renderer into the 3D representation. Over many angles and noise levels, the 3D representation converges to a scene that looks like the prompt from every angle.

The key insight: you don't need 3D data. The 2D diffusion model already encodes "what things should look like from any angle" — SDS extracts that knowledge into 3D.

**Limitations of SDS:**
- **Over-saturation and over-smoothing**: SDS tends toward over-saturated colors and smooth surfaces because it averages over multiple noise levels.
- **Janus problem**: The model often produces objects with multiple faces (fronts on all sides) because the 2D diffusion model prefers front-facing features from any angle. This requires prompt engineering ("front view of a dragon, back view") or multi-view conditioning.
- **Slow optimization**: Optimizing a NeRF from scratch typically takes hours per scene.

### Multi-View Diffusion

Instead of optimizing a 3D representation with a 2D critic, generate consistent multi-view images and reconstruct:

**Zero-1-to-3:** Fine-tune a diffusion model on the Objaverse dataset to take a single input image + relative camera pose and generate the object from the target pose:

$$ \hat{\mathbf{x}}_t = \text{DM}(\mathbf{x}_t, t, c_{\text{input}}, \text{R}, \text{T}) $$

???+ eli5 "🧸 Explain Like I'm 5"
    Multi-view diffusion conditioning extends standard diffusion conditioning with camera geometry.
    DM(x_t, t, c_input, R, T) takes the noisy target-view image x_t, the timestep t, the CLIP
    embedding of the input image c_input (what the object looks like from the reference view), plus
    the relative rotation R and translation T (how the camera moved between the reference and target
    view). The model learns to imagine "if the object looks like this from the front, what does it
    look like from 45° to the right?" — a form of 3D reasoning from pure 2D training data. The
    rotation and translation are often encoded as Plücker coordinates or as angle-elevation pairs,
    giving the model a geometric language for camera position.

where $c_{\text{input}}$ is the CLIP embedding of the input image, and $\text{R}, \text{T}$ encode the relative camera rotation and translation.

**MVDream:** Extend this to generate 4 views simultaneously using cross-attention between views, ensuring consistency. The model $f_\theta$ takes noise $\mathbf{z}_t^{(i)}$ for $i=1..N$ views and predicts separate noise residuals $\boldsymbol{\epsilon}_\theta^{(i)}$, with cross-view attention layers that propagate information between views.

**CAT3D:** Generate many views (5-50) by first generating a sparse set with a multi-view model, then using them to create a 3D representation (NeRF/3D Gaussian), then rendering novel views from the representation, and iteratively improving.

```mermaid
flowchart LR
    IMG[Input Image] --> CLIP[CLIP Encoder]
    CLIP --> C[Conditioning]
    POSE[(R,T)] --> C
    C --> DM[Multi-View Diffusion]
    DM --> V1[Novel View 1]
    DM --> V2[Novel View 2]
    DM --> V3[Novel View 3]
    V1 --> RECON[3D Reconstruction]
    V2 --> RECON
    V3 --> RECON
    RECON --> GS[3D Gaussian / NeRF]
    GS --> RENDER[Novel Views from Any Angle]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

### NeRF Volume Rendering

```python
import torch
import torch.nn as nn

class NeRF(nn.Module):
    """Minimal NeRF MLP with positional encoding."""
    def __init__(self, pos_enc_dim=60, dir_enc_dim=24, hidden=256):
        super().__init__()
        self.pos_enc_dim = pos_enc_dim  # L=10 for positions
        self.dir_enc_dim = dir_enc_dim  # L=4 for directions

        # Position encoding MLP (density)
        self.pts_linears = nn.ModuleList([
            nn.Linear(pos_enc_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        ])
        self.density_head = nn.Linear(hidden, 1)  # sigma output
        self.density_head.sigmoid = nn.Sigmoid()

        # Direction encoding MLP (color, conditioned on features from density MLP)
        self.color_in = nn.Linear(hidden + dir_enc_dim, hidden // 2)
        self.color_linears = nn.ModuleList([
            nn.Linear(hidden // 2, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 3),
            nn.Sigmoid(),  # RGB [0, 1]
        ])

    def positional_encode(self, x, L):
        """Sinusoidal positional encoding."""
        encoding = [x]
        for i in range(L):
            encoding.append(torch.sin(2**i * torch.pi * x))
            encoding.append(torch.cos(2**i * torch.pi * x))
        return torch.cat(encoding, dim=-1)

    def forward(self, pts, dirs):
        """pts: [N_rays * N_samples, 3], dirs: [N_rays * N_samples, 3]"""
        pts_enc = self.positional_encode(pts, L=10)  # [..., 60]
        dirs_enc = self.positional_encode(dirs, L=4)  # [..., 24]

        # Density branch
        h = pts_enc
        for layer in self.pts_linears:
            h = layer(h)
        sigma = self.density_head(h)  # raw density

        # Color branch: concat features with direction encoding
        h_color = self.color_in(torch.cat([h, dirs_enc], dim=-1))
        for layer in self.color_linears:
            h_color = layer(h_color)

        return h_color, sigma

def volume_render(nerf, rays_o, rays_d, near=2.0, far=6.0, n_samples=64):
    """Render a batch of rays through a NeRF model.
    rays_o: [N_rays, 3] ray origins
    rays_d: [N_rays, 3] ray directions (unit vectors)
    """
    N_rays = rays_o.shape[0]

    # Stratified sampling along rays
    z_vals = torch.linspace(near, far, n_samples)
    z_vals = z_vals[None, :].expand(N_rays, -1)
    mids = 0.5 * (z_vals[:, :-1] + z_vals[:, 1:])
    upper = torch.cat([mids, z_vals[:, -1:]], dim=-1)
    lower = torch.cat([z_vals[:, :1], mids], dim=-1)
    z_vals = lower + (upper - lower) * torch.rand_like(z_vals)

    # Points along rays
    pts = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[:, :, None]  # [N_rays, N_samples, 3]
    dirs = rays_d[:, None, :].expand_as(pts)

    # Query NeRF
    flat_pts = pts.reshape(-1, 3)
    flat_dirs = dirs.reshape(-1, 3)
    rgb, sigma = nerf(flat_pts, flat_dirs)

    rgb = rgb.reshape(N_rays, n_samples, 3)
    sigma = sigma.reshape(N_rays, n_samples)

    # Volume rendering (numerical integration)
    dists = z_vals[:, 1:] - z_vals[:, :-1]  # [N_rays, N_samples-1]
    dists = torch.cat([dists, torch.full((N_rays, 1), 1e10)], dim=-1)

    alpha = 1 - torch.exp(-sigma * dists)  # opacity
    transmittance = torch.cat([
        torch.ones((N_rays, 1)),
        torch.cumprod(1 - alpha + 1e-10, dim=-1)[:, :-1],
    ], dim=-1)

    rendered_rgb = (transmittance[:, :, None] * alpha[:, :, None] * rgb).sum(dim=1)
    rendered_depth = (transmittance * alpha * z_vals).sum(dim=1)

    return rendered_rgb, rendered_depth

# Training NeRF
nerf = NeRF()
optimizer = torch.optim.Adam(nerf.parameters(), lr=5e-4)

for step in range(100000):
    rays_o, rays_d, target_pixels = sample_random_rays()  # from training images
    rendered_rgb, _ = volume_render(nerf, rays_o, rays_d)
    loss = nn.functional.mse_loss(rendered_rgb, target_pixels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### SDS Loss Implementation

```python
def sds_loss(diffusion_model, renderer, phi, text_embedding, guidance_scale=100.0):
    """Compute Score Distillation Sampling loss.
    phi: 3D representation parameters (e.g., NeRF weights)
    renderer: differentiable renderer g(phi) -> image [B, 3, H, W]
    text_embedding: CLIP text embedding for the prompt
    """
    # Render from a random camera
    camera = sample_random_camera()
    image = renderer(phi, camera)  # [1, 3, H, W] in [0, 1]

    # Normalize to [-1, 1]
    image = image * 2 - 1

    # Add noise at random timestep
    t = torch.randint(0, diffusion_model.num_timesteps, (1,))
    noise = torch.randn_like(image)
    alpha_bar = diffusion_model.alpha_bars[t]
    z_t = alpha_bar.sqrt() * image + (1 - alpha_bar).sqrt() * noise

    # Predict noise with diffusion model (conditioned on text)
    predicted_noise = diffusion_model(z_t, t, text_embedding)

    # SDS gradient (w(t) * (predicted_noise - noise))
    w_t = 1 - alpha_bar  # weight decreases with timestep
    grad_sds = w_t * (predicted_noise - noise)

    # Backpropagate through the renderer
    # In practice, manual gradient scaling avoids full autograd through renderer
    image.backward(gradient=grad_sds)

    return grad_sds.norm().item()
```

## Interview Angle

- **"How does NeRF represent a 3D scene?"** — NeRF uses a coordinate-based MLP that maps $(x, y, z, \theta, \phi) \to (r, g, b, \sigma)$. Positional encoding (sinusoidal embeddings at multiple frequencies) is crucial for representing high-frequency detail — without it, the MLP produces only low-frequency blobs. The density $\sigma$ depends only on position, while color depends on both position and viewing direction, enabling view-dependent effects like reflections.
- **"Why is SDS clever and what are its limitations?"** — SDS is clever because it repurposes 2D diffusion models as 3D critics without any 3D training data. The diffusion model already encodes "this view of a dragon should look like X" — SDS extracts that into 3D by optimizing over noise levels and camera angles. Limitations: (1) Janus problem — the model grows faces on all sides because the 2D critic always prefers front-facing features; (2) over-saturation and smooth surfaces due to averaging over noise; (3) slow optimization (hours per asset); (4) the 2D critic doesn't enforce strict 3D consistency.
- **"How does multi-view diffusion solve the Janus problem?"** — By generating multiple views simultaneously, the model must commit to a consistent 3D interpretation. If view A shows a front face and view B shows a back, they must agree on what's front and back. Cross-view attention layers propagate information between views during generation, ensuring consistency. MVDream trains with 4 simultaneous views; CAT3D iteratively generates more views to reduce uncertainty.
- **"Compare NeRF and 3D Gaussian Splatting for generation:"** — NeRF: implicit representation, high quality, slow rendering (minutes per frame), harder to edit. 3D Gaussian: explicit representation (tens of thousands of colored Gaussian blobs), real-time rendering (30+ FPS), easier to edit and animate, slightly lower quality. For generation, SDS works with both representations, but Gaussian splatting is increasingly preferred because it's faster to optimize and render.
- **"What's the role of the differentiable renderer in 3D generation?"** — The renderer must be differentiable to backpropagate the 2D loss (SDS or reconstruction) into the 3D representation parameters. NeRF is naturally differentiable (volume rendering is a weighted sum). Mesh renderers require approximate gradients (e.g., rasterization-based differentiable renderers like Nvdiffrast). The choice of renderer determines what 3D representations you can optimize.
- **"How would you generate 3D from a single image?"** — (1) Zero-1-to-3: feed the image + target pose to a multi-view diffusion model to generate a novel view. (2) Generate multiple novel views from different angles. (3) Reconstruct 3D from the generated views using a 3D reconstruction model (NeRF, Gaussian Splatting, or a fast feed-forward model like LRM/Large Reconstruction Model). The quality depends on the consistency of the generated views.
- **"What is the Janus problem and how do you mitigate it?"** — The Janus problem: SDS-based text-to-3D produces objects with multiple front-facing faces (like Janus, the two-faced god). This happens because the 2D diffusion model always prefers front-facing features — from any camera angle, "a face" looks best as a front view. Mitigations: (1) Prompt engineering ("back view of a person's head"), (2) Multi-view conditioning (MVDream), (3) Asymmetric guidance (penalizing front-face features from back-view angles), (4) 3D priors from pretrained 3D models.
- **"What's the trade-off between optimization-based (SDS) and feed-forward (multi-view + reconstruction) approaches?"** — SDS: general (any text prompt), slow (hours), no 3D training data needed. Feed-forward: fast (seconds once the multi-view model is trained), but requires large 3D datasets (Objaverse, 3D-Future) and may not generalize to unusual prompts. SDS also tends toward lower quality due to the averaging-over-noise issue.

## Common Mistakes & Misconceptions

- **Confusing NeRF with 3D generation**: NeRF is a 3D representation, not a generative model. It can reconstruct a scene from images but doesn't generate novel content. SDS is what makes NeRF generative (by using a 2D diffusion model to guide optimization).
- **Treating SDS as a simple fine-tuning loss**: SDS is not computing a reconstruction error — it's computing a distributional discrepancy between the rendered image and what the diffusion model considers realistic. The gradient direction can be noisy and sometimes destructive (pushing the 3D representation toward unrealistic outputs).
- **Ignoring camera distribution in SDS**: The quality of SDS optimization depends heavily on the camera distribution. If you sample too few elevation angles, the top of the object won't converge. If you don't sample enough back views, the back will be a blurry mess or grow a face (Janus). A spherical uniform camera distribution is critical.
- **Believing multi-view diffusion guarantees 3D consistency**: Multi-view models produce consistent views for simple objects but can fail for complex geometries (thin structures, reflective surfaces, transparent objects). The reconstruction step also introduces error. Generated views may look consistent individually but be geometrically inconsistent when lifted to 3D.
- **Overlooking the NeRF positional encoding**: Without high-frequency positional encoding, NeRF produces only smooth, low-frequency blobs. The number of encoding frequencies L controls the maximum representable detail. For generative 3D from SDS, using too many frequencies leads to noise; too few leads to blur. Finding the right frequency bandwidth is crucial.
- **Assuming 3D generation replaces 3D artists**: Current methods produce good results for simple objects and broad categories but fail for complex scenes, precise geometric requirements, or interactive applications. They are tools for concepting and prototyping, not production-ready asset creation for most applications.

## Connections

- **[Diffusion Models](diffusion-models.md)**: SDS uses a 2D diffusion model as the critic; multi-view diffusion fine-tunes a diffusion model for multi-view generation. Both depend on the diffusion framework.
- **[ControlNet & Conditioning](controlnet-conditioning.md)**: ControlNet enables spatial conditioning that can guide 3D generation (e.g., conditioning NeRF optimization on depth maps or edge maps from a reference view).
- **[Inpainting & Editing](inpainting-editing.md)**: 3D scene editing extends 2D editing to 3D — edit the NeRF or Gaussian splatting representation so changes are consistent across views.
- **[Text-to-Image Generation](text-to-image.md)**: Text-to-image models provide the 2D prior for SDS. Better text-to-image models = better SDS-based 3D generation.
- **[Flow Matching](flow-matching.md)**: Flow-matching models (SD3, Flux) have cleaner properties for SDS — their ODE-based sampling reduces the variance of SDS gradients compared to SDE-based diffusion, leading to faster and more stable 3D convergence.
- **[3D & Spatial AI](3d-and-spatial-ai.md)**: Broader context on 3D representation learning, neural fields, and spatial intelligence.
- **[Video Generation](video-generation-world-models.md)**: Video generation shares the temporal consistency challenge with 3D's multi-view consistency. Models like Sora combine spatial and temporal understanding.

## Knowledge Check

<div class="quiz" data-questions='[
    {"question": "What does the NeRF neural network map as input and output?", "options": ["A 2D image to a 3D mesh", "A 3D position (x,y,z) and viewing direction (θ,φ) to color (r,g,b) and density σ", "A text prompt to a 3D volume", "Multiple images to a point cloud"], "correct": 1, "explanation": "NeRF learns a 5D function F_Θ: (x, y, z, θ, φ) → (r, g, b, σ). The 3D position determines the density σ (opacity at that point), while both position and viewing direction determine the color c — this view-dependence enables reflections and specular effects. This continuous function represents the scene as a neural field."},
    {"question": "How does Score Distillation Sampling (SDS) generate 3D content without 3D training data?", "options": ["By using a GAN trained on 3D meshes as a discriminator", "By repurposing a pre-trained 2D diffusion model as a critic: it renders the 3D scene from random angles, adds noise, and uses the diffusion models noise prediction as a gradient signal to update the 3D representation", "By training a transformer on synthetic 3D datasets generated from CAD models", "By autoencoding 2D images into a 3D latent space"], "correct": 1, "explanation": "SDS computes ∇L_SDS = E[w(t)(ε_θ(z_t; y, t) - ε) ∂x/∂φ]. It renders a 3D scene from a random angle, adds noise, asks the diffusion model what noise it predicts (conditioned on the prompt), and uses the difference between predicted and actual noise as the gradient to update the 3D representation. The diffusion model already knows how things should look from any angle — no 3D training data needed."},
    {"question": "What is the Janus problem in text-to-3D generation and why does it occur?", "options": ["The model produces objects that look like the Roman god Janus; it occurs due to overfitting on mythological training data", "The model generates objects with multiple front-facing features (e.g., a face on both sides of a head) because the 2D diffusion model always prefers front-facing features from any camera angle", "The model uses too many parameters and collapses to a single mode; it occurs when the learning rate is too high", "The model generates only 2D projections and fails to lift them to 3D; it occurs due to poor camera sampling"], "correct": 1, "explanation": "The Janus problem creates multi-faced objects because the 2D diffusion model serving as critic has a front-view bias — from any angle, what looks best is a front-facing feature. A portrait model always prefers the front of a face, so optimizing from all angles grows faces everywhere. Solutions include multi-view conditioning (generating consistent views simultaneously), prompt engineering, and asymmetric guidance that penalizes front features from back views."},
    {"question": "How does multi-view diffusion (e.g., MVDream) differ from SDS optimization?", "options": ["Multi-view diffusion uses a 3D GAN instead of a diffusion model", "Multi-view diffusion generates consistent multi-view images simultaneously via a fine-tuned diffusion model with cross-view attention, then reconstructs 3D from those views — rather than optimizing a 3D representation directly", "Multi-view diffusion produces higher resolution outputs but requires pre-computed depth maps", "Multi-view diffusion requires 2D training data while SDS requires 3D training data"], "correct": 1, "explanation": "SDS optimizes a 3D representation (NeRF/mesh/GS) directly using a 2D diffusion models opinion as the loss. Multi-view diffusion generates multiple consistent images simultaneously using cross-view attention, then lifts them to 3D via reconstruction. The trade-off: SDS is general (any prompt) but slow and prone to artifacts; multi-view diffusion is fast at inference (seconds) but requires large 3D training datasets and may not generalize to unusual prompts."},
    {"question": "Why is positional encoding critical for NeRF?", "options": ["Positional encoding compresses the MLP size by reducing the input dimension", "Without high-frequency sinusoidal encoding, NeRF produces only smooth, low-frequency blobs because MLPs are biased toward low-frequency functions (spectral bias)", "Positional encoding enables NeRF to process batch inputs more efficiently on GPU", "Positional encoding removes the need for viewing direction input"], "correct": 1, "explanation": "Neural networks have a spectral bias toward learning low-frequency functions first — a phenomenon known as F-Principle or spectral bias. Without positional encoding (γ(p) = (sin(2⁰πp), cos(2⁰πp), ..., sin(2^Lπp), cos(2^Lπp))), the NeRF MLP cannot represent the high-frequency texture details required for sharp novel views. The encoding projects inputs onto multiple frequency sinusoids, making high-frequency details learnable. L=10 for position, L=4 for direction is standard."}
]'></div>

