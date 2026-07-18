---
title: "3D & Spatial AI"
tags:
  - genai
  - multimodal
  - 3d
  - nerf
  - gaussian-splatting
  - "difficulty: advanced"
  - "company: meta"
  - "company: google"
last_reviewed: 2026-07
---

# 3D & Spatial AI

## TL;DR

3D AI is the pipeline from scene representation to generation to understanding. Representations evolved from explicit (meshes, voxels, point clouds) to implicit (NeRF: a neural field mapping coordinates to density and color) to hybrid (3D Gaussian splatting: explicit Gaussians with differentiable rendering). NeRF produces novel views with photorealistic quality from sparse inputs; Gaussian splatting renders in real-time by trading ray marching for rasterization. Text-to-3D is viable via score distillation from pre-trained diffusion models. Spatial intelligence ties these methods to world models, robotics perception, and AR/VR. Honest scope note: this topic is asked at Meta Reality Labs, autonomy, and world-model teams — it is skippable for most LLM-focused roles.

## Intuition

You have a dozen photos of a scene — a statue in a plaza. From these photos, you want to generate a representation so you can walk around the statue, see it from any angle, even edit the lighting. NeRF answers this by learning a continuous function that maps any 3D location and viewing direction to color and opacity. Gaussian splatting answers it differently: place thousands of fuzzy 3D blobs (Gaussians) in space, each with a color and opacity, and render by projecting them onto the image plane.

The representation choice matters for performance. NeRF looks better at the cost of minutes per frame. Gaussian splatting renders in real-time (30+ FPS) with slightly lower quality.

!!! tip "Analogy"
    NeRF is like sculpting from marble — the shape is a smooth, continuous form that looks perfect from any angle but is slow to carve. Gaussian splatting is like building with LEGO bricks — thousands of small colored blocks that assemble into a recognizable shape, fast to build and quick to render, with visible block structure up close.

## How It Works

### Representations

**Meshes** are explicit 3D surfaces: vertices (points in 3D), edges (connections), and faces (polygons). Standard in graphics, excellent for rendering with existing GPU pipelines, but hard to generate from 2D images directly.

**Voxels** are 3D grids: a volumetric array of occupancy or color values. Simple to store and process with 3D convolutions, but resolution is cubic in memory — a 256^3 grid has 16.8M voxels.

**Point clouds** are unorganized sets of 3D points from LiDAR or multi-view stereo. Memory-efficient (10^5–10^6 points) but lack surface connectivity. Processed with PointNet, PointNet++, or transformers.

### NeRF: Neural Radiance Fields

NeRF [Mildenhall et al., 2020] represents a scene as a neural network F_Θ that maps a 3D position x ∈ ℝ^3 and viewing direction d ∈ 𝕊^2 to density σ ∈ ℝ^+ and RGB color c ∈ [0, 1]^3:

$$F_\Theta: (\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$$

<!-- eli5-skip: explained in prose above -->

Read this as: at every point in space, and from every direction you look, the network predicts how much matter is there (density) and what color it appears from that direction. The density depends only on position; the color depends on both position and viewing direction (to capture effects like specular highlights).

To render a pixel for a camera ray r(t) = o + td, NeRF approximates the volume rendering integral:

$$C(\mathbf{r}) = \int_{t_n}^{t_f} T(t) \cdot \sigma(\mathbf{r}(t)) \cdot \mathbf{c}(\mathbf{r}(t), \mathbf{d}) \, dt$$

<!-- eli5-skip: explained in prose above -->

where the transmittance T(t) = exp(-∫ σ ds) is the fraction of light that reaches the camera without being blocked. The integral accumulates color and opacity along the ray, weighted by how much light survives to each point.

| Symbol | Meaning |
|---|---|
| r(t) | ray from camera origin o in direction d at depth t |
| σ(r(t)) | density at point along the ray |
| c(r(t), d) | color at that point, viewed from direction d |
| T(t) | transmittance — fraction of light reaching the camera without absorption |
| C(r) | rendered pixel color |

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine looking through a stack of frosted glass sheets toward a light. Each sheet has a color and a fogginess. The light's final color depends on: is it blocked by foggy sheets before it? What color are the sheets it passes through? The formula adds up all the sheets' colors from front to back, each dimmed by how much foggy glass came before. T(t) is your "how far can I see?" — if there's smoke between you and the light, you see less of the light. NeRF learns the exact fogginess and color of every point in space so it can compute the correct color down any line of sight.

In practice, the integral is approximated by hierarchical sampling: coarse sampling on a uniform grid, then fine sampling near surfaces. NeRF trains per-scene (one network per scene) by minimizing the MSE between rendered and ground-truth pixel colors from known camera poses.

**Positional encoding** is critical: without it, the network learns only low-frequency functions (smooth blobs). Encoding coordinates with sinusoids of varying frequencies lets NeRF represent high-frequency detail (texture, edges).

### 3D Gaussian Splatting

3D Gaussian Splatting (3DGS) [Kerbl et al., 2023] took the graphics community by storm by achieving real-time novel-view synthesis (30+ FPS at 1080p) with quality comparable to NeRF.

Instead of a neural network, the scene is represented as an explicit set of 3D Gaussians. Each Gaussian has:

- A mean position μ ∈ ℝ^3
- A covariance matrix Σ (parameterized as rotation R and scaling s for differentiability)
- An opacity α
- A color via spherical harmonics (view-dependent)

Rendering projects each Gaussian onto the image plane via a splatting operation: the 3D Gaussian is transformed to 2D camera coordinates, then alpha-composited in depth order using a tile-based rasterizer.

**Why it won on speed:**
- NeRF requires ray marching through a neural network — hundreds of MLP evaluations per pixel.
- 3DGS rasterizes Gaussians like triangles — matrix multiplications and alpha blending, all parallelized on GPU.
- Training is also faster: 3DGS optimizes Gaussian parameters in minutes, while NeRF takes hours.

The trade-off: 3DGS has higher memory (millions of Gaussians at ~50 bytes each) and can show artifacts in under-sampled regions. NeRF's continuous representation fills gaps more gracefully.

### Text/Image-to-3D Generation

**Score Distillation Sampling (SDS)** [Poole et al., 2023, DreamFusion]: optimize a 3D representation (typically NeRF or a 3D feature grid) to match a text prompt. At each step, render the 3D scene from a random viewpoint, add noise, denoise with a pre-trained text-to-image diffusion model, and backpropagate the difference into the 3D representation:

$$\nabla_\Theta \mathcal{L}_{\text{SDS}} = \mathbb{E}_{t, \epsilon} \left[ w(t) \cdot (\hat{\epsilon}_\phi(x_t; y, t) - \epsilon) \cdot \frac{\partial x}{\partial \Theta} \right]$$

<!-- eli5-skip: explained in prose above -->

where x is the rendered image, Θ are the 3D parameters, ε̂_φ is the denoising U-Net, and y is the text prompt. The term (ε̂ - ε) is the "score" signal that pushes the rendered image toward the text-conditioned distribution.

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine sculpting clay while a friend with a picture holds up a reference. You sculpt, take a photo of your clay from a random angle, and show it to your friend. Your friend says "make it look more like this" by scribbling red marks where your clay photo doesn't match the picture. You follow those marks to improve the clay. SDS does this automatically: the diffusion model is the friend, the rendered image is the clay photo, and the red marks are the difference between the noisy and denoised images.

SDS produces impressive 3D objects from text but has issues: oversaturation, the Janus problem (multiple faces on objects), and long optimization (hours).

**Multi-view diffusion** [Zero-1-to-3, MVDream] fine-tunes a 2D diffusion model to generate multiple consistent views of the same object. These views feed into a 3D reconstruction model (NeRF or 3DGS). Multi-view approaches are faster (minutes vs. hours) and more consistent than SDS.

### Spatial Intelligence

Spatial AI connects 3D representations to:

- **World models**: generative models that predict future states of a 3D environment. Links to [video generation and world models](video-generation-world-models.md).
- **Robotics perception**: robots need 3D understanding for grasping, navigation, manipulation. Links to [VLA and robotics foundation models](vla-robotics-foundation-models.md).
- **AR/VR**: 3DGS's real-time rendering makes it the preferred representation for AR glasses and VR scene capture.

### Honest Scope Note

3D AI is asked at Meta Reality Labs, autonomy teams (Waymo, Tesla), world-model groups (Google DeepMind, OpenAI), and NeRF-adjacent research roles (NVIDIA, Adobe). It is almost never asked in general LLM or applied ML interviews. If you are targeting frontier-model teams or standard ML engineering roles, this page is a lower priority than the rest of MT-6.

## Visual Explanation

```mermaid
graph TD
    subgraph "3D Representations"
        M[Meshes] --> G[Graphics: Fast rendering]
        V[Voxels] --> C[3D CNNs: Memory heavy]
        P[Point Clouds] --> N[PointNet: Efficient]
        NERF[NeRF: MLP (x,d) -> (s,c)] --> R[Ray Marching: Slow, quality]
        GS[Gaussians: 3D blobs] --> Z[Rasterization: Real-time]
    end
    subgraph "Text-to-3D"
        T[Text] --> SDS[Score Distillation]
        T --> MV[Multi-view Diffusion]
        SDS --> NERF
        MV --> NERF
        MV --> GS
    end
    subgraph "Applications"
        NERF --> AR[AR/VR]
        GS --> AR
        NERF --> ROB[Robotics]
        GS --> WM[World Models]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - **NeRF vs. Gaussian splatting**: NeRF is a continuous neural field that looks better but is slow. 3DGS is explicit, rasterizes like graphics, and runs in real-time. The field flipped because rendering speed matters for interactive applications.
    - **Volume rendering intuition**: "accumulate color and opacity along the ray, weighted by transmittance." Understand what it does, not the integral.
    - **Score distillation**: "use a pre-trained image diffusion model as a critic on rendered views of a 3D scene."

**Common question phrasings:**

- "NeRF vs. Gaussian splatting — why did real-time rendering flip the field?"
- "Explain volume rendering in NeRF as if I were a graphics engineer."
- "How would you generate a 3D model from a single image?"
- "Your AR system needs to place a virtual sofa in a room — what representation and why?"
- "Describe the Janus problem in SDS and how to fix it."
- "How does spatial AI relate to world models?"
- "What is the trade-off between implicit (NeRF) and explicit (3DGS) scene representations?"

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Confusing NeRF with a generative model**: NeRF is scene-specific — it overfits to one scene. Not a generative model.
    - **Assuming Gaussian splatting is strictly better**: 3DGS is faster but uses more memory (2–4 GB per scene) and shows artifacts in sparse-view settings.
    - **Underestimating camera pose importance**: Both NeRF and 3DGS require accurate camera poses (typically from COLMAP). Without known poses, neither works.
    - **Mistaking SDS for end-to-end 3D generation**: SDS optimizes one 3D asset per prompt (slow). True feed-forward text-to-3D is still research.
    - **Forgetting the 2D-to-3D gap**: 2D diffusion models produce inconsistent multi-view outputs. Multi-view diffusion and SDS are workarounds, not solutions.

## Connections

- **[Video Generation & World Models](video-generation-world-models.md)**: NeRF and world models share the goal of predicting visual structure from new viewpoints/times.
- **[VLA & Robotics Foundation Models](vla-robotics-foundation-models.md)**: 3D representations are the perception component of vision-language-action models.
- **[Diffusion Models](diffusion-models.md)**: Score distillation and multi-view diffusion rely on pre-trained diffusion models.
- **[CNNs](../../deep-learning/architectures/cnns.md)**: Neural fields use MLPs, but extensions use 3D CNNs for grid-based representations (tri-plane, hash grids).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental difference between NeRF and 3D Gaussian splatting as scene representations?", "options": ["NeRF uses a neural network (implicit), Gaussian splatting uses explicit 3D Gaussian primitives", "NeRF is for video, Gaussian splatting is for images", "NeRF requires a GPU, Gaussian splatting runs on CPU", "They are equivalent representations with different training procedures"], "correct": 0, "explanation": "NeRF represents a scene implicitly as the weights of an MLP mapping (x, d) to (density, color). 3DGS represents a scene explicitly as a set of 3D Gaussian blobs with position, covariance, opacity, and color. This drives NeRF\u2019s slower rendering (ray marching through MLP) vs. 3DGS\u2019s fast rendering (rasterization like graphics)."}, {"question": "In NeRF\u2019s volume rendering equation C(r) = \u222b T(t) \u00b7 \u03c3(t) \u00b7 c(t) dt, what does T(t) represent?", "options": ["The color at point t", "The transmittance \u2014 the probability that light travels from point t to the camera without being blocked", "The depth of point t", "The viewing direction at point t"], "correct": 1, "explanation": "T(t) = exp(-\u222b \u03c3(s) ds) is the accumulated transmittance from the camera to point t. It represents how much light survives through the intervening medium. If the medium is dense (high \u03c3), T(t) is small and little light from point t reaches the camera."}, {"question": "Why does 3D Gaussian splatting render much faster than NeRF?", "options": ["3DGS uses a smaller neural network than NeRF", "3DGS rasterizes Gaussians onto the image plane like triangles in a graphics pipeline, avoiding the per-pixel MLP evaluations required by NeRF\u2019s ray marching", "3DGS only renders every other pixel", "3DGS pre-computes all possible views at training time"], "correct": 1, "explanation": "NeRF requires evaluating the MLP hundreds of times per pixel along each camera ray. 3DGS projects all 3D Gaussians onto the image plane in one pass using tile-based rasterization, sorts by depth, and alpha-composites \u2014 all operations that map efficiently to GPU parallelization. No per-pixel network evaluations are needed at render time."}, {"question": "What problem does Score Distillation Sampling (SDS) solve in text-to-3D generation?", "options": ["SDS generates 3D meshes directly from text without any 2D models", "SDS uses a pre-trained 2D diffusion model as a critic to guide optimization of a 3D representation, enabling text-conditioned 3D generation without 3D training data", "SDS replaces NeRF with a faster rendering method", "SDS eliminates the need for camera pose estimation"], "correct": 1, "explanation": "Large-scale 3D training data does not exist. SDS bridges this gap by using a 2D diffusion model trained on image-text pairs as a critic: render a 3D scene from a random view, add noise, denoise with the diffusion model, and backpropagate the residual into the 3D parameters. The 2D model provides the 3D supervision signal for free."}, {"question": "You are building an AR application that must render virtual objects onto a live camera feed at 60 FPS. Which 3D representation is most appropriate?", "options": ["NeRF with its continuous neural field", "Voxels with 3D CNNs", "3D Gaussian splatting because it rasterizes at real-time speeds and supports the 60 FPS requirement", "Point clouds with surface reconstruction"], "correct": 2, "explanation": "NeRF requires ray marching through an MLP, taking minutes per frame. Voxels and point clouds need additional surface processing and lack real-time rendering pipelines. 3D Gaussian splatting directly rasterizes Gaussians onto the image plane using GPU-parallel operations, achieving 30-150+ FPS at HD resolution, making it the only practical choice for real-time AR rendering."}]'>
</div>
<div class="flashcard-deck" data-deck-id="3d-and-spatial-ai" data-cards='[{"front": "How have 3D scene representations evolved?", "back": "From explicit (meshes, voxels, point clouds) to implicit (NeRF: a neural field mapping coordinates to density and color) to hybrid (3D Gaussian splatting: explicit Gaussians with differentiable rendering)."}, {"front": "What is the trade-off between NeRF and Gaussian splatting?", "back": "NeRF produces higher quality novel views but takes minutes per frame to render. Gaussian splatting renders in real-time (30+ FPS) with slightly lower quality, trading ray marching for rasterization."}, {"front": "How does text-to-3D generation work?", "back": "Score distillation sampling (SDS) from pre-trained 2D diffusion models provides the training signal. A 3D representation (NeRF or Gaussians) is optimized so its rendered views match the text description through the diffusion model."}, {"front": "What is the plenoxel representation?", "back": "A explicit voxel grid that stores density and color at each voxel. It bridges the gap between implicit NeRF (expensive but high quality) and explicit representations, providing faster training than NeRF with better quality than meshes."}, {"front": "How does 3D Gaussian splatting achieve real-time rendering?", "back": "Thousands of 3D Gaussians with learnable parameters (position, covariance, color, opacity) are rasterized (not ray-marched) onto the image plane. This GPU-friendly computation enables 30+ FPS rendering."}, {"front": "What is spatial intelligence in the context of AI?", "back": "The ability to perceive, understand, reason about, and interact with the 3D physical world. It connects 3D representations to world models, robotics perception, AR/VR, and autonomous driving."}]'></div>


