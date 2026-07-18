---
title: "3D Vision"
tags:
  - computer-vision
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# 3D Vision

## TL;DR

3D vision reconstructs three-dimensional scenes from two-dimensional images. **Neural Radiance Fields (NeRF)** encode a scene as a continuous 5D function (3D position + 2D viewing direction) mapping to color and density, rendered via volumetric ray marching. **3D Gaussian Splatting** represents scenes as collections of anisotropic 3D Gaussians that are rasterized in real time. NeRF achieves photorealism at the cost of slow rendering; Gaussian Splatting trades some quality for interactive frame rates. Both have transformed AR/VR, robotics, and visual effects — but neither solves the general problem of 3D from a single image (which requires learned priors).

## Intuition

Traditional 3D reconstruction (SfM, MVS) uses feature matching across multiple views to build point clouds. NeRF takes a radically different approach: it overfits a neural network to a specific scene, learning a continuous volumetric representation. Given a 3D coordinate and a viewing direction, the network outputs the color and opacity at that point. To render a novel view, you shoot rays through the scene, sample points along each ray, accumulate color and density — like volumetric cloud rendering but with a neural density field.

3D Gaussian Splatting replaces the neural field with explicit 3D Gaussians — think of them as fuzzy ellipsoids that emit and occlude light. Building the representation (fitting Gaussians to an SfM point cloud) takes hours, but rendering is just sorting and rasterizing splats.

!!! tip "Analogy"
    NeRF is like storing every memory of a room as a single mathematical function: tell me where you're looking from and in what direction, and I'll tell you exactly what color you should see. Gaussian splatting is more like putting thousands of tiny, squishy, glowing balls in the room — each ball has a color and a shape, and when you look from a new angle, the balls just get rearranged on your screen. The balls render instantly; the function takes time to compute.

## Key Equations

### 1. NeRF Volume Rendering

NeRF represents a scene as a continuous function $F_\theta$ mapping a 5D coordinate to color $\mathbf{c}$ and density $\sigma$:

$$F_\theta: (\mathbf{x}, \mathbf{d}) \to (\mathbf{c}, \sigma)$$

where $\mathbf{x} = (x, y, z)$ is the 3D position and $\mathbf{d} = (\theta, \phi)$ is the viewing direction.

For a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, the expected color is computed via volumetric rendering:

$$C(\mathbf{r}) = \int_{t_n}^{t_f} T(t) \cdot \sigma(\mathbf{r}(t)) \cdot \mathbf{c}(\mathbf{r}(t), \mathbf{d}) \, dt$$

???+ eli5 "🧸 Explain Like I'm 5"
    NeRF is a neural network that remembers a 3D scene. Give it any 3D point (x,y,z) and
    any viewing direction, and it tells you the color and "fogginess" (density σ) at that
    spot. To render an image, you shoot one ray per pixel into the scene. Along each ray,
    you sample many points, ask the network "what color and density here?", then blend them.
    The transmittance T(t) is how much light has made it through without being absorbed so
    far — dense objects block the view of things behind them. The integral sums up all the
    colored light contributions along the ray, weighted by density and transmittance. The
    whole network is trained purely from 2D photos taken from many angles — no 3D supervision.

where $T(t) = \exp\left(-\int_{t_n}^{t} \sigma(\mathbf{r}(s)) \, ds\right)$ is the accumulated transmittance along the ray.

Read this as: march along the ray from the near plane $t_n$ to the far plane $t_f$. At each point, $\sigma$ tells you how opaque the material is, and $\mathbf{c}$ tells you its color. The transmittance $T(t)$ represents how much light reaches that point without being blocked by material closer to the camera. The integral says: sum up all the colored light emitted along the ray, weighted by how much of it reaches the camera.

| Symbol | Meaning |
|---|---|
| $\mathbf{x}$ | 3D position $(x, y, z)$ |
| $\mathbf{d}$ | viewing direction $(\theta, \phi)$ |
| $\sigma$ | volume density (opacity) |
| $\mathbf{c}$ | emitted RGB color |
| $T(t)$ | cumulative transmittance — fraction of light reaching point $t$ |

**Mini-example:** A ray passes through empty space for 90% of its path ($\sigma \approx 0$, $T \approx 1$), then hits an opaque surface at $t = 0.9$ ($\sigma = 100$, $\mathbf{c} = [1, 0, 0]$). The integral accumulates near-zero contribution until $t=0.9$, where the large $\sigma$ and high transmittance produce a sharp red spike. The pixel is rendered red.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine shining a laser pointer into a foggy room. The laser beam travels through the fog, and at each point some light bounces back to your eyes. Where the fog is thin, the beam passes through. Where the fog is thick, you see a bright spot. But fog in front of thick fog blocks your view of what's behind. NeRF does this in reverse: it asks "if I fired a laser from my eye through this pixel, what color would I see?" by checking the "fogginess" (density) and "color" at many points along the path, and stacking them up from front to back.

### 2. 3D Gaussian Representation

3D Gaussian Splatting represents the scene as a set of 3D Gaussians. Each Gaussian is defined by its mean $\mu$ (position) and covariance matrix $\Sigma$ (shape, orientation, scale):

$$G(\mathbf{x}) = e^{-\frac{1}{2}(\mathbf{x} - \mu)^T \Sigma^{-1} (\mathbf{x} - \mu)}$$

Each Gaussian also has an opacity $\alpha$ and spherical harmonic coefficients for view-dependent color.

The covariance matrix is decomposed for optimization as:

$$\Sigma = R S S^T R^T$$

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of a neural network at every point, 3D Gaussian Splatting represents the scene as
    millions of tiny 3D blobs (Gaussians). Each blob has a center position μ, a shape given by
    Σ (a covariance matrix that defines whether the blob is a flat disc, a long thin tube, or
    a sphere), an opacity α, and a color that can vary with viewing direction. The covariance
    is split into rotation R (which direction the blob is oriented) and scale S (how wide in
    each direction) — this ensures it stays a valid covariance matrix during gradient descent.
    Rendering is just projecting these blobs to 2D and alpha-blending them from front to back
    — no ray marching, so it's 100-1000x faster than NeRF at inference.

where $R$ is a rotation matrix (parameterized as a quaternion) and $S$ is a diagonal scaling matrix.

Read this as: each Gaussian is a fuzzy blob. Its center is $\mu$. The covariance $\Sigma$ describes how the blob is stretched, rotated, and scaled. The level sets are ellipsoids.

**Mini-example:** A tree's leaf canopy can be represented by hundreds of small green Gaussians ($\mu$ at leaf positions, $\Sigma$ matching leaf cluster sizes). A trunk uses fewer, larger brown Gaussians with higher opacity. To render, all Gaussians are projected to 2D, sorted by depth, and alpha-composited.

## How It Works

### NeRF: Neural Radiance Fields

NeRF overfits an MLP to a single scene from multiple posed images:

1. **Ray sampling:** For each pixel in a training image, march a ray through the scene. Sample $N$ points along the ray (stratified sampling — coarse then fine).
2. **MLP evaluation:** At each sample point, feed the 5D coordinate into the MLP to get $(\sigma, \mathbf{c})$.
3. **Volumetric rendering:** Numerically integrate the radiance along the ray to get the pixel color.
4. **Loss:** Minimize mean-squared error between rendered and ground-truth pixel colors.

Key innovations:
- **Positional encoding ($\gamma$):** Map coordinates to higher-dimensional Fourier features $\gamma(p) = [\sin(2^0 p), \cos(2^0 p), ..., \sin(2^{L-1} p), \cos(2^{L-1} p)]$. Without this, the MLP cannot represent high-frequency detail.
- **Hierarchical sampling:** Coarse network samples 64 points; fine network samples 128 points biased toward regions with high density — concentrates computation on surfaces.

### 3D Gaussian Splatting

1. **Initialization:** Start from a sparse point cloud (from SfM). Each point becomes a Gaussian with identity covariance.
2. **Optimization:** Iteratively adjust $\mu$, $\Sigma$, $\alpha$, and colors using a photometric loss (L1 + D-SSIM). Densify: split Gaussians with large gradients (they're in under-detailed regions) and prune Gaussians with near-zero opacity.
3. **Rendering:** For a given view, project all Gaussians to 2D (using a differentiable rasterizer), sort by depth, and alpha-composite front-to-back using:

$$C = \sum_{i=1}^{N} \mathbf{c}_i \alpha_i T_i, \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Rendering the color of a pixel from 3D Gaussians works like stacking transparent slides
    on a projector. Sort the blobs from front to back. The first blob contributes its color
    multiplied by its opacity α_1 — if it's nearly opaque, it covers most of the pixel. T_i
    is "how much light has passed through all previous blobs without being stopped" — it's the
    product of (1−α_j) for all blobs closer to the camera. So blob i contributes c_i · α_i ·
    (fraction of light still available). Sum these contributions: dense opaque blobs dominate;
    semi-transparent ones layer through. This is the same alpha-compositing formula used in
    Photoshop, applied in 3D.

### NeRF vs. Gaussian Splatting

| Aspect | NeRF | 3D Gaussian Splatting |
|---|---|---|
| Representation | Continuous MLP | Explicit Gaussians |
| Training time | Hours to days | 30 mins - 1 hour |
| Rendering speed | Seconds per frame (~30M rays) | 100+ FPS (real-time) |
| Novel view quality | State-of-the-art photorealism | Competitive |
| Memory | Small MLP (~5 MB) | Hundreds of MB (10M+ Gaussians) |
| Editability | Difficult | Direct (move/split/remove Gaussians) |

## Code Implementation

### NeRF-Style Positional Encoding

```python
import torch
import torch.nn as nn
import math

class PositionalEncoder(nn.Module):
    """Positional encoding for NeRF coordinates."""
    def __init__(self, num_frequencies=10, input_dim=3):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.input_dim = input_dim
        output_dim = input_dim + 2 * input_dim * num_frequencies
        self.register_buffer('freq_bands',
                             2.0 ** torch.linspace(0, num_frequencies - 1,
                                                   num_frequencies))

    def forward(self, x):
        # x: (..., input_dim)
        encodings = [x]
        for freq in self.freq_bands:
            encodings.append(torch.sin(x * freq))
            encodings.append(torch.cos(x * freq))
        return torch.cat(encodings, dim=-1)

class NeRFMLP(nn.Module):
    """Simple NeRF MLP (minus view dependence)."""
    def __init__(self, pos_enc_dim=63, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(pos_enc_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.density_head = nn.Linear(hidden_dim, 1)
        self.color_head = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.ReLU(),
            nn.Linear(128, 3), nn.Sigmoid()
        )

    def forward(self, x):
        features = self.net(x)
        density = torch.abs(self.density_head(features))  # density >= 0
        color = self.color_head(features)
        return color, density
```

### Volume Rendering Function

```python
def volume_render(ray_origins, ray_directions, model,
                  encoder, near=2.0, far=6.0, n_samples=64):
    """
    ray_origins: (H*W, 3)
    ray_directions: (H*W, 3)
    Returns: rendered colors (H*W, 3)
    """
    device = ray_origins.device
    # Stratified sampling along rays
    t = torch.linspace(near, far, n_samples, device=device)
    t = t.unsqueeze(0).expand(ray_origins.shape[0], -1)

    # Sample points
    points = ray_origins.unsqueeze(1) + t.unsqueeze(-1) * \
             ray_directions.unsqueeze(1)  # (N_rays, N_samples, 3)

    # Encode and predict
    points_enc = encoder(points.view(-1, 3))
    colors, densities = model(points_enc)
    colors = colors.view(-1, n_samples, 3)
    densities = densities.view(-1, n_samples, 1)

    # Volume rendering
    dists = t[:, 1:] - t[:, :-1]
    dists = torch.cat([dists, torch.full_like(dists[:, :1], 1e10)], dim=1)
    alpha = 1 - torch.exp(-densities.squeeze(-1) * dists)

    transmittance = torch.cumprod(1 - alpha + 1e-10, dim=1)
    transmittance = torch.cat([torch.ones_like(transmittance[:, :1]),
                               transmittance[:, :-1]], dim=1)

    weights = transmittance * alpha
    rendered = (weights.unsqueeze(-1) * colors).sum(dim=1)
    return rendered
```

## Interview Angle

**What interviewers ask:**

- "How does NeRF represent a 3D scene and how is it different from traditional 3D reconstruction?"
- "Explain the volume rendering integral in NeRF."
- "Why does NeRF use positional encoding?"
- "How does 3D Gaussian Splatting differ from NeRF in both representation and rendering?"
- "What are the limitations of NeRF for real-world deployment?"
- "How would you extend NeRF to handle dynamic scenes?"
- "What is the trade-off between implicit (NeRF) and explicit (Gaussian Splatting) representations?"

**What they look for:**
- Understanding that NeRF is view-dependent — the color depends on both position AND viewing direction (specular effects)
- Knowledge of the difference between implicit (MLP weights) and explicit (list of Gaussians) scene representations
- Awareness of practical constraints: NeRF is too slow for real-time; Gaussian splatting needs large GPU memory

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Thinking NeRF can handle any scene. NeRF requires dense multi-view coverage and static scenes. Dynamic scenes, reflective surfaces, and thin structures all break the basic model.
    - **Mistake:** Confusing NeRF's positional encoding with Transformer positional encoding. NeRF uses Fourier features to map coordinates to a higher-dimensional space so the MLP can learn high-frequency detail. Same name, different purpose.
    - **Mistake:** Expecting Gaussian splatting to handle large, unbounded scenes out of the box. It needs careful initialization from SfM and struggles with distant views.
    - **Mistake:** Thinking 3D reconstruction is solved. NeRF and Gaussian splatting require posed multi-view input and a static scene. Generalizable 3D from a single image remains open research.

## Connections

- **Prerequisite:** [Convolutions Deep Dive](convolutions-deep-dive.md) — Volume rendering uses ray sampling concepts; CNN features guide MonoSDF
- **Related:** [Depth Estimation](depth-estimation.md) — Both produce 3D information; depth is a 2.5D representation (one depth per pixel), 3D vision is fully 3D
- **System Design:** [Video Analysis Pipelines](../../ml-system-design/computer-vision/video-analysis-pipelines.md) — 3D reconstruction from video streams

## References

- [NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis](https://arxiv.org/abs/2003.08934) — Mildenhall et al., 2020
- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://arxiv.org/abs/2308.04079) — Kerbl et al., 2023
- [Instant NGP: Instant Neural Graphics Primitives with a Hash Encoding](https://arxiv.org/abs/2201.05989) — Müller et al., 2022

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What input does the NeRF MLF take and what does it output?", "options": ["A 2D image and outputs a 3D mesh", "A 5D coordinate (3D position + 2D viewing direction) and outputs color and volume density at that point", "A set of 3D points and outputs camera poses", "A depth map and outputs a surface reconstruction"], "correct": 1, "explanation": "NeRF&#39;s MLP F_theta maps a 5D coordinate (x, y, z, theta, phi) to an RGB color c and volume density sigma. The density determines how opaque the material is at that point; the color is view-dependent to handle specular effects."}, {"question": "Why does NeRF require positional encoding of input coordinates?", "options": ["To compress the input for faster training", "Without positional encoding, the MLP cannot represent high-frequency details (textures, edges) — it converges to a blurry approximation of the scene", "To handle different input resolutions", "To encode the viewing direction as a separate feature"], "correct": 1, "explanation": "MLPs are biased toward learning low-frequency functions. Mapping coordinates through sinusoidal encodings at multiple frequencies gives the network access to high-frequency features, enabling it to represent fine textures and sharp edges."}, {"question": "What is the fundamental trade-off between NeRF and 3D Gaussian Splatting?", "options": ["NeRF renders faster but trains slower", "NeRF produces higher quality images but is much slower to render (seconds vs 100+ FPS); Gaussian Splatting is real-time but less photorealistic and uses more memory", "Gaussian Splatting cannot handle color; NeRF can", "They are equivalent in both quality and speed"], "correct": 1, "explanation": "NeRF uses a continuous MLF that requires hundreds of MLP evaluations per ray for each pixel — this gives high quality but is slow. Gaussian Splatting stores the scene as explicit Gaussians that can be rasterized in parallel on the GPU, enabling real-time rendering at the cost of higher memory usage and slightly lower quality."}, {"question": "What is the volume rendering integral computing in NeRF?", "options": ["The average depth along the ray", "The expected color of a pixel by integrating color and density along the ray, weighted by transmittance", "The surface normal at each point", "The distance to the nearest surface"], "correct": 1, "explanation": "The integral C(r) = integral T(t) * sigma(t) * c(t) dt computes the expected color of the pixel: for each point along the ray, the color c is weighted by the density sigma (how much material is there) and the transmittance T (how much light reaches that point without being blocked by material closer to the camera)."}, {"question": "What is a key limitation of both NeRF and 3D Gaussian Splatting?", "options": ["They cannot handle color", "They require dense multi-view coverage of a static scene with known camera poses — they cannot generalize to novel scenes without retraining", "They require specialized hardware", "They only work on synthetic data"], "correct": 1, "explanation": "Both NeRF and Gaussian splatting overfit to a single scene using posed images. They don&#39;t generalize to new scenes without retraining from scratch. They also assume the scene is static — moving objects cause artifacts. Both require accurate camera poses (from SfM), which can fail on textureless or repetitive scenes."}]'></div>

