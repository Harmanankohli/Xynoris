---
title: "Video Generation & World Models"
tags:
  - genai
  - multimodal
  - video-generation
  - world-models
  - flow-matching
  - latent-video-diffusion
  - dit
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Video Generation & World Models

## TL;DR

Video generation extends image diffusion to the temporal dimension by operating on **spatiotemporal latent tensors** — compressing video frames into a latent space via a VAE, then denoising with a **DiT (Diffusion Transformer)** backbone that attends across both spatial and temporal dimensions. **Flow matching** has largely replaced DDPM-style objectives for video generation, offering simpler training, faster sampling, and better scaling. Conditioning extends beyond text to include reference images, camera trajectories, and depth maps. **World models** frame video generation as learning a physics simulator — given the current state and an action, predict the next state. This connects video generation to robotics, autonomous driving, and game simulation. Evaluation remains challenging: FVD measures distributional quality, but physics consistency, temporal coherence, and human preference require multi-dimensional assessment.

## Intuition

Generating a video is like generating a flip-book animation. Each frame must be internally consistent (a realistic image), but frames must also be *temporally* coherent — objects move smoothly, physics holds, and nothing appears or disappears randomly. The model needs to understand 3D structure, motion, and cause-and-effect, not just 2D texture.

The key architectural insight: treat video as a 3D tensor (height × width × time) and build a model that attends across all three dimensions. The VAE compresses this tensor into a spatiotemporal latent, and the diffusion model denoises it. Flow matching simplifies the training objective: instead of predicting noise (DDPM), you learn a velocity field that transports noise to data in straight lines.

## How It Works

### Latent Video Diffusion

The pipeline mirrors image latent diffusion but with temporal compression:

1. **Video VAE**: Compresses raw video $(T \times H \times W \times 3)$ into a spatiotemporal latent $(t \times h \times w \times c)$. The temporal compression factor $f_t$ (typically 4-8×) reduces the number of frames the diffusion model must process. Spatial compression $f_s$ (typically 8×) is the same as image VAEs.

2. **Diffusion in latent space**: A DiT backbone denoises the latent tensor. Attention is computed across flattened spatiotemporal patches — each patch is a small cube of the video latent.

3. **VAE decoder**: Reconstructs the full video from the denoised latent.

```mermaid
flowchart TD
    V["Raw Video\nT×H×W×3"] -->|Video VAE Encoder| L["Spatiotemporal Latent\nt×h×w×c"]
    L -->|Add noise| LN["Noisy Latent"]
    LN --> DiT["DiT Backbone\n(spatiotemporal attention)"]
    T["Text Prompt"] --> T5["T5 Encoder"]
    T5 -->|Cross-attention| DiT
    Timestep -->|adaLN| DiT
    DiT -->|Predicted velocity| CL["Clean Latent"]
    CL -->|Video VAE Decoder| O["Generated Video\nT×H×W×3"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### DiT for Video

The DiT architecture extends to video by treating each frame's latent as a sequence of spatial patches, then adding temporal attention:

| Component | Image DiT | Video DiT |
|-----------|-----------|-----------|
| Patches | 2D spatial patches | 3D spatiotemporal patches (or 2D patches + temporal attention) |
| Attention | Spatial self-attention | Alternating spatial and temporal attention, or full 3D attention |
| Conditioning | adaLN-Zero with timestep + text | adaLN-Zero with timestep + text + optional camera/frame embeddings |
| Parameters | 2-8B | 2-30B (larger due to temporal dimension) |

Common design patterns:
- **Spatial-temporal factorization**: Alternate between spatial attention (within a frame) and temporal attention (across frames at the same spatial position). More efficient than full 3D attention.
- **Temporal positional encoding**: Learned or sinusoidal embeddings for frame index, helping the model distinguish early vs. late frames.
- **Causal attention**: Each frame can only attend to previous frames (and itself), not future frames. This enables autoregressive video extension.

### Flow Matching

Flow matching has become the dominant training objective for video generation, replacing DDPM-style noise prediction. The key idea:

Instead of learning to reverse a discrete noise process, learn a **continuous velocity field** $\mathbf{v}_\theta(\mathbf{x}_t, t)$ that transports samples from noise $\mathbf{x}_0 \sim \mathcal{N}(0, I)$ to data $\mathbf{x}_1 \sim p_{\text{data}}$ along straight-line paths:

$$\mathbf{x}_t = (1 - t)\,\mathbf{x}_0 + t\,\mathbf{x}_1$$


The model learns to predict the velocity that moves from the noise distribution toward the data distribution.

$$\mathbf{v}_\theta(\mathbf{x}_t, t) \approx \mathbf{x}_1 - \mathbf{x}_0$$


The training objective is simply:

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t, \mathbf{x}_0, \mathbf{x}_1} \left[ \| \mathbf{v}_\theta(\mathbf{x}_t, t) - (\mathbf{x}_1 - \mathbf{x}_0) \|^2 \right]$$


???+ eli5 "🧸 Explain Like I'm 5"
    Flow matching teaches a model a single fixed direction from noise to a real video. Picture a handful of TV static and a finished stack of movie frames: the model draws an invisible straight line between them and learns the direction of travel — 'move from the noise toward the video frame as fast as possible.' Because that line is straight, a few big leaps reach the goal instead of hundreds of tiny steps. This is exactly why flow matching samples video far faster than DDPM-style noise prediction.

**Why flow matching replaced DDPM for video**:
- **Simpler objective**: Predict the velocity (data - noise), not the noise itself. No variance schedule to tune.
- **Straight-line paths**: The optimal transport paths are straight lines, which are easier to learn and require fewer function evaluations (steps) at inference.
- **Better scaling**: Empirically scales better to high-dimensional outputs like video.
- **Fewer steps**: ODE solvers (Euler, midpoint) achieve good quality in 10-30 steps vs. 50+ for DDPM.

```mermaid
graph LR
    subgraph DDPM["DDPM-style"]
        N0["Noise x₀"] -->|"curved path\n(noise schedule)"| D1["Data x₁"]
    end
    subgraph FM["Flow Matching"]
        N1["Noise x₀"] -->|"straight line\n(velocity field)"| D2["Data x₁"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Conditioning Mechanisms

Video generation models support multiple conditioning signals:

**Text conditioning**: T5 or CLIP text embeddings injected via cross-attention or adaLN. This is the primary conditioning modality.

**Image conditioning**: A reference image (first frame, style reference) is encoded and injected via:
- Concatenation with the noisy latent (for first-frame conditioning)
- Cross-attention with the image's latent features
- IP-Adapter-style image embeddings

**Camera conditioning**: For 3D-aware generation, camera parameters (extrinsics, intrinsics, or Plücker coordinates) are embedded and injected via adaLN or concatenation. This enables camera control — orbit, pan, zoom.

**Depth/pose conditioning**: Similar to ControlNet for images, depth maps or pose skeletons can guide video generation for controllable motion.

### World Models

World models reframe video generation as **action-conditioned prediction**: given the current observation (video frame) and an action, predict the next observation. This connects generative video to simulation:

```mermaid
flowchart LR
    S0["State s₀\n(image)"] --> WM["World Model"]
    A0["Action a₀\n(steer left)"] --> WM
    WM --> S1["Predicted s₁\n(next frame)"]
    S1 --> WM2["World Model"]
    A1["Action a₁\n(accelerate)"] --> WM2
    WM2 --> S2["Predicted s₂"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Key applications:

| Application | System | Approach |
|------------|--------|----------|
| Autonomous driving | GAIA-1, DriveDreamer, Genie | Video prediction conditioned on sensor input + driving actions |
| Robotics | UniSim, Genie 2 | Action-conditioned video prediction for sim-to-real |
| Gaming | GameNGen, Genie | Interactive game simulation from video generation |
| General simulation | Sora, World Labs | Physics-consistent video generation as implicit simulator |

The "world model" framing implies the model learns an implicit physics engine — understanding gravity, collisions, object permanence, and cause-effect. Current models approximate this but struggle with long-horizon consistency.

### Evaluation of Generative Video

| Metric | What It Measures | Limitations |
|--------|-----------------|-------------|
| **FVD** (Fréchet Video Distance) | Distributional quality (like FID but with video features) | Doesn't capture temporal coherence or physics |
| **IS** (Inception Score) | Quality and diversity of individual frames | Ignores temporal dimension entirely |
| **Human eval** | Preference ranking, realism scores | Expensive, subjective, low reproducibility |
| **Physics consistency** | Object permanence, gravity, collisions | No standard metric; requires physics engine oracle |
| **CLIP-temporal score** | Text-video alignment across frames | Doesn't measure motion quality |
| **VBench** | Multi-dimensional: subject consistency, motion smoothness, temporal flickering | Comprehensive but complex |

## Key Equations

**Flow matching objective**:

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t \sim \mathcal{U}[0,1],\, \mathbf{x}_0 \sim \mathcal{N},\, \mathbf{x}_1 \sim p_{\text{data}}} \left[ \| \mathbf{v}_\theta((1-t)\mathbf{x}_0 + t\mathbf{x}_1, t) - (\mathbf{x}_1 - \mathbf{x}_0) \|^2 \right]$$

**Flow matching inference (Euler ODE)**:

$$\mathbf{x}_{t+\Delta t} = \mathbf{x}_t + \Delta t \cdot \mathbf{v}_\theta(\mathbf{x}_t, t)$$

**FVD (Fréchet Video Distance)**:

$$\text{FVD} = \| \boldsymbol{\mu}_r - \boldsymbol{\mu}_g \|^2 + \text{Tr}\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g)^{1/2}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Flow matching trains a network v_θ to predict the velocity pointing from noise x_0 to data x_1.
    At time t, the training sample is (1-t)x_0 + t·x_1 — a straight-line blend between noise and
    real video, ranging from pure noise at t=0 to real video at t=1. The target velocity is simply
    (x_1 - x_0): the direction from noise to data. The MSE loss pushes the network to learn this
    vector field. At inference, the Euler ODE integrates the learned field in small steps Δt:
    x_{t+Δt} = x_t + Δt·v_θ(x_t, t), starting from pure noise and stepping toward the video.
    FVD evaluates generation quality the same way FID evaluates images — comparing feature
    distributions of real vs. generated videos — but using video features (from I3D or similar)
    that capture motion and temporal coherence, not just individual frame quality.

Same as FID but computed on video feature embeddings (typically from a video classifier or I3D network).

## Code Implementation

### Flow Matching Training Objective

```python
import torch
import torch.nn as nn

def flow_matching_loss(model, x1, noise=None):
    """
    Flow matching loss: learn velocity field from noise to data.
    x1: clean data (batch of video latents)
    model: predicts v(x_t, t) given noisy sample and timestep
    """
    if noise is None:
        noise = torch.randn_like(x1)

    # Sample timestep uniformly
    t = torch.rand(x1.shape[0], device=x1.device)

    # Interpolate: x_t = (1 - t) * noise + t * x1
    t_expand = t.view(-1, 1, 1, 1, 1)  # for video: (B, 1, 1, 1, 1)
    x_t = (1 - t_expand) * noise + t_expand * x1

    # Target velocity: x1 - noise (straight-line direction)
    target_velocity = x1 - noise

    # Predict velocity
    pred_velocity = model(x_t, t)

    return nn.functional.mse_loss(pred_velocity, target_velocity)
```

### Flow Matching Sampling (Euler ODE)

```python
@torch.no_grad()
def flow_matching_sample(model, shape, n_steps=20, device="cuda"):
    """
    Sample from flow matching model using Euler ODE solver.
    shape: (batch, channels, frames, height, width) for video
    """
    # Start from pure noise
    x = torch.randn(shape, device=device)
    dt = 1.0 / n_steps

    for i in range(n_steps):
        t = torch.full((shape[0],), i * dt, device=device)
        v = model(x, t)
        x = x + dt * v  # Euler step

    return x
```

### Simulating World Model Rollout

```python
class ToyWorldModel(nn.Module):
    """Minimal action-conditioned world model for demonstration."""
    def __init__(self, state_dim=64, action_dim=4, hidden_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        hidden = self.encoder(x)
        next_state = self.decoder(hidden)
        return next_state + state  # residual prediction

def rollout(model, initial_state, actions):
    """Roll out a sequence of actions through the world model."""
    states = [initial_state]
    state = initial_state
    for action in actions:
        state = model(state, action)
        states.append(state)
    return torch.stack(states)

# Example: 10-step rollout with random actions
model = ToyWorldModel()
s0 = torch.randn(1, 64)
actions = [torch.randn(1, 4) for _ in range(10)]
trajectory = rollout(model, s0, actions)
print(f"Trajectory shape: {trajectory.shape}")  # (11, 1, 64)
```

## Interview Angle

- **"How does video generation differ from image generation?"** — Video adds a temporal dimension that requires (1) temporal coherence across frames, (2) understanding of motion and physics, and (3) much larger compute/memory due to the extra dimension. Architecturally, this means temporal attention layers and spatiotemporal VAEs. The training objective (flow matching) is similar, but the latent space is 3D.
- **"Why did flow matching replace DDPM for video generation?"** — Flow matching uses straight-line interpolation paths (optimal transport), which are easier to learn in high-dimensional video space. The objective is simpler (predict velocity, no noise schedule), scales better with compute, and requires fewer inference steps (10-20 vs 50+). Empirically, all major video generators (Sora, Runway Gen-3, Kling) use flow matching.
- **"What is a world model and how does it relate to video generation?"** — A world model predicts future states given current states and actions. Video generation is a natural formulation: the "state" is a video frame, the "action" is a control signal, and the model predicts the next frame. This makes video generators implicit physics simulators, useful for robotics (sim-to-real), autonomous driving (scenario simulation), and gaming (interactive environments).
- **"Design the data pipeline for a video generation model"** — (1) Curate video-text pairs from web data (LAION-style filtering + aesthetic scoring). (2) Extract temporal segments (2-16 seconds). (3) Caption each segment with a video captioner (not per-frame captions — need motion descriptions). (4) Train a spatiotemporal VAE on the video corpus. (5) Train the DiT on VAE-encoded latents with flow matching. (6) Fine-tune with high-quality data and RLHF/preference optimization.
- **"How do you evaluate video generation quality?"** — No single metric suffices. Use VBench for multi-dimensional automated evaluation (subject consistency, motion smoothness, temporal flickering, aesthetic quality). FVD for distributional quality. Human eval for preference ranking. Physics consistency checks (object permanence, gravity) require specialized probes. CLIP-temporal for text-video alignment.

## Common Mistakes

- **Ignoring temporal compression**: The video VAE's temporal compression factor ($f_t$) determines how many frames the diffusion model sees. If $f_t = 8$, a 4-second video at 24fps (96 frames) becomes 12 latent frames. This is a massive compute savings but limits temporal resolution.
- **Training on per-frame captions**: Video models need motion-aware captions ("a cat jumps from the table to the chair"), not per-frame descriptions ("a cat is on a table"). Poor captions lead to static, image-like videos.
- **Overlooking the VAE bottleneck**: Like image diffusion, the video VAE's reconstruction quality limits the final output. Video VAEs must handle temporal artifacts (flickering, motion blur) that image VAEs don't encounter.
- **Confusing FVD with quality**: FVD measures distributional similarity, not per-video quality. A model can have good FVD but produce videos with physics violations, temporal incoherence, or low aesthetic quality.
- **Treating world models as solved**: Current world models (including Sora) struggle with long-horizon consistency — objects may change color, disappear, or violate physics after several seconds. The "world model" framing is aspirational, not achieved.

## Connections

- **→ [Diffusion Models](../multimodal/diffusion-models.md)**: Video diffusion extends image diffusion principles. Understanding DDPM, DDIM, and latent diffusion is prerequisite.
- **→ [Text-to-Image](../multimodal/text-to-image.md)**: Text conditioning and guidance mechanisms (CFG) transfer directly to video.
- **→ [Vision-Language Models](../multimodal/vision-language-models.md)**: CLIP/T5 provide text embeddings for conditioning video generation.
- **→ [VLA & Robotics Foundation Models](vla-robotics-foundation-models.md)**: World models enable sim-to-real transfer for robotics by generating synthetic training data.
- **→ [Agent Evaluation](../evaluation/agent-evaluation.md)**: Evaluating world models requires physics consistency benchmarks, similar to evaluating agents on trajectory quality.
- **→ [Flow Matching](flow-matching.md)**: Flow matching offers deterministic 1-4 step sampling as an alternative to DDPM's iterative denoising for video generation.
- **→ [3D & Spatial AI](3d-and-spatial-ai.md)**: Spatial understanding from 3D models informs video generation's handling of 3D scene consistency across frames.

## Knowledge Check

??? question "What is the key difference between the DDPM and flow matching training objectives?"
    DDPM trains a model to predict the noise $\boldsymbol{\epsilon}$ added at each timestep, with a discrete noise schedule ($\beta_t$). Flow matching trains a model to predict the velocity $\mathbf{v} = \mathbf{x}_1 - \mathbf{x}_0$ along continuous straight-line interpolation paths between noise and data. Flow matching has no noise schedule to tune and uses fewer inference steps.

??? question "Why does the video VAE apply temporal compression?"
    Raw video has many frames (e.g., 96 frames for 4 seconds at 24fps). Processing all frames in the diffusion model is prohibitively expensive. Temporal compression (typically 4-8×) reduces the number of latent frames the diffusion model must denoise, making computation tractable while preserving the essential temporal structure.

??? question "What does it mean for a video generation model to be a 'world model'?"
    It means the model can be conditioned on actions and used to predict future video frames — effectively simulating how the world responds to interventions. For example, given a driving scene and a "turn left" action, the model generates the resulting view. This makes it an implicit physics simulator, useful for planning, training, and testing in robotics and autonomous driving.

??? question "How does spatial-temporal factorization in video DiT work?"
    Instead of full 3D attention over all spatiotemporal patches (quadratic in $T \times H \times W$), the model alternates between spatial attention (within each frame, attending to all spatial patches) and temporal attention (across frames at each spatial position). This reduces complexity from $O((T \cdot H \cdot W)^2)$ to $O(T \cdot (H \cdot W)^2 + (H \cdot W) \cdot T^2)$.

??? question "Name two failure modes of current video generation models."
    (1) Temporal incoherence — objects changing color, disappearing, or duplicating across frames. (2) Physics violations — objects passing through each other, gravity not working, or impossible motions. Both stem from the model learning statistical patterns from data rather than explicit physics rules.
<div class="flashcard-deck" data-deck-id="video-generation-world-models" data-cards='[{"front": "How does video generation extend image diffusion to the temporal dimension?", "back": "Video is treated as a 3D tensor (height, width, time). A VAE compresses frames into spatiotemporal latents, and a DiT backbone attends across both spatial and temporal dimensions. Flow matching replaces DDPM for simpler training."}, {"front": "What is the key advantage of flow matching over DDPM for video generation?", "back": "Flow matching learns a deterministic velocity field that transports noise to data along straight paths, enabling 1-4 step sampling. Diffusion requires 50-1000 steps. Flow matching also scales better and trains more stably."}, {"front": "How are world models related to video generation?", "back": "World models frame video generation as learning a physics simulator. Given the current state and an action, the model predicts the next state. This connects video generation to robotics, autonomous driving, and game simulation."}, {"front": "What conditioning signals can guide video generation beyond text?", "back": "Reference images provide appearance conditioning. Camera trajectories control viewpoint. Depth maps provide geometric structure. Pose sequences control human motion. Multiple conditions can be combined via adapters."}, {"front": "How is video generation quality evaluated?", "back": "FVD (Frechet Video Distance) measures distributional quality. Beyond that, physics consistency, temporal coherence, and human preference require multi-dimensional assessment. No single metric captures all aspects."}, {"front": "What architectures dominate modern video generation?", "back": "DiT (Diffusion Transformer) backbones that attend across space and time, operating on spatiotemporal latent tensors. Models like Sora, Runway Gen-3, and Kling use variants of this approach with different conditioning mechanisms."}]'></div>

