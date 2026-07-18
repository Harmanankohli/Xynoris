---
title: "Media GenAI Interview Guide"
tags:
  - company-guides
  - media-genai
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Media GenAI Interview Guide

The creative and media GenAI category — Runway, Midjourney, Pika, and Luma — builds AI-native tools for image, video, and 3D generation. These companies sit at the intersection of deep research (diffusion models, video architectures) and consumer product (creative tools used by millions). The interview bar reflects that duality — you need research depth and GPU-systems engineering in equal measure. Runway, based in NYC, is the most established with a roughly 20-day interview process and a mature product line. Midjourney operates with a small, research-heavy team and minimal public information about hiring. Pika and Luma are earlier-stage with rapidly evolving processes. This guide covers the archetype, with company-specific detail where public information exists.

???+ eli5 "🧸 Explain Like I'm 5"
    Runway, Midjourney, Pika, and Luma are Photoshop for the AI era — you describe a scene and they generate a video or image. The hard part is that video generation requires enormous GPU clusters and split-second inference. Their interviews probe whether you understand diffusion models (how noise is gradually removed to reveal an image) and whether you can optimize that process to be fast enough for real users.

```mermaid
flowchart LR
  A[Application] --> B[Recruiter Screen]
  B --> C[Technical Screen]
  C --> D[Onsite]
  D --> E[Reference Checks]
  E --> F[Offer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "Phone Screen"
    ## Interview Process
    
    | Stage | Format | Duration | Focus |
    |-------|--------|----------|-------|
    | Recruiter Screen | Phone/Video | 30 min | Background, motivation, role fit |
    | Technical Screen | Video + editor or portfolio review | 60 min | Coding, ML depth, or research discussion |
    | Onsite / Virtual Loop | 3–5 interviews | 45–60 min each | Coding, ML system design, research depth, product sense, culture |
    | Reference Checks | External | 1 week | Professional references |
    
    Runway's process spans roughly 20 days from first call to offer. Research roles require deeper diffusion and video-model knowledge. Engineering roles focus more on systems for serving generation workloads. Midjourney, Pika, and Luma have less public interview data — expect a similar structure but with more variability.
    
    ### Technical Screen
    
    A 60-minute interview that varies by role:
    
    - **Research roles**: Discussion of your prior work in diffusion models, video generation, or related areas. May include implementing a simplified version of a core algorithm (noise scheduling, U-Net forward pass, latent encoding).
    - **Engineering roles**: Coding problem (medium difficulty) plus questions about serving infrastructure: "How would you serve a video generation model to millions of users?" or "Design a queuing system for long-running generation jobs."
    - **ML roles**: A blend of ML fundamentals and practical questions about training and serving generative models.

=== "Onsite Technical"
    ### Coding Rounds
    
    Coding interviews at media GenAI companies are medium difficulty with a domain flavor:
    
    - Implement a diffusion sampling loop (DDPM, DDIM)
    - Build a video frame interpolation utility
    - Write a batched image preprocessing pipeline
    - Implement a simple U-Net block (convolution, skip connections, normalization)
    - Optimize a data loading pipeline for large image/video datasets
    
    ### ML Research Round
    
    Research roles require depth in generative modeling:
    
    - **Diffusion models**: DDPM, DDIM, latent diffusion — the mathematical foundations and implementation details
    - **Video generation**: Architectural approaches (temporal attention, 3D convolution, autoregressive vs diffusion-based), training on video data at scale
    - **Image generation**: GANs vs diffusion models, super-resolution, inpainting, style transfer
    - **Evaluation**: FID, CLIP score, human evaluation protocols — how to measure generation quality beyond automated metrics
    
    ## Key Technical Topics
    
    ### Diffusion Models at Interview Depth
    
    You should understand the full pipeline, not just the high-level idea:
    
    - **DDPM (Denoising Diffusion Probabilistic Models)**: Forward process (adding noise), reverse process (denoising), noise schedule, training objective (predicting noise or predicting x0)
    - **DDIM (Denoising Diffusion Implicit Models)**: Non-Markovian sampling that enables fewer steps — the reparameterization trick and its implications for speed
    - **Latent diffusion**: Operating in a compressed latent space (via a VAE encoder/decoder) rather than pixel space — why this is more efficient and how it affects quality
    - **Classifier-free guidance**: Training with conditional and unconditional objectives, then interpolating at inference for stronger conditioning
    - **Noise scheduling**: Linear, cosine, and learned schedules — how the schedule affects generation quality and speed
    
    ### Video Generation Architecture Survey
    
    Video generation is an active research area with multiple competing approaches:
    
    - **Temporal attention**: Extending image diffusion with attention across frames — how to handle the quadratic cost of full spatiotemporal attention
    - **3D convolution**: Using 3D U-Net or 3D convolution layers to capture temporal dynamics
    - **Autoregressive approaches**: Generating video frame-by-frame with a transformer, conditioned on previous frames
    - **Hybrid approaches**: Combining diffusion for spatial quality with autoregressive or temporal models for coherence
    - **Latent video models**: Extending latent diffusion to video (e.g., encoding video into a spatiotemporal latent space)
    
    ### GPU-Heavy Serving for Image and Video
    
    Serving generative models is fundamentally different from serving text LLMs:
    
    - **Long-running jobs**: A single video generation can take 30 seconds to several minutes. Job scheduling must handle timeouts, retries, and priority queues.
    - **GPU memory pressure**: Video models require significant VRAM. Serving multiple concurrent requests requires careful memory management, model offloading, or model sharding.
    - **Batching strategies**: Unlike token streaming, you cannot easily batch in-progress requests. Micro-batching within a single generation and batching across independent requests are different problems.
    - **Storage and CDN**: Generated media must be stored and served efficiently. Image/video output is large — compression, caching, and delivery infrastructure matter.
    - **Cost economics**: GPU cost per generation is high. Understanding the cost-quality-speed tradeoff is critical for pricing and product decisions.
    
    ### Creative Tool Product Sense
    
    Understanding the product dimension differentiates strong candidates:
    
    - **Controllability vs quality tradeoff**: Users want both — can you generate what they imagine while maintaining visual quality?
    - **Iterative workflows**: Creators refine and regenerate. Tools must support rapid iteration, not just one-shot generation.
    - **Prompt engineering as UX**: How do you design interfaces that help users express creative intent to generative models?
    - **Evaluation beyond metrics**: Automated metrics (FID, CLIP score) do not fully capture creative quality. Human evaluation, user retention, and downstream usage are better signals.
    
    ## Preparation Checklist
    
    - [ ] Study diffusion models in depth: DDPM, DDIM, latent diffusion, classifier-free guidance
    - [ ] Review video generation architectures: temporal attention, 3D convolution, autoregressive approaches
    - [ ] Understand GPU-heavy serving: long-running job scheduling, memory management, cost optimization
    - [ ] Practice implementing diffusion sampling loops and U-Net blocks from scratch
    - [ ] Study evaluation methods: FID, CLIP score, human evaluation protocols
    - [ ] Review the [Multimodal](../genai/multimodal/index.md) section of this guide for cross-cutting topics
    - [ ] Build or contribute to a generative-model project to demonstrate practical experience
    - [ ] Research the specific company product: use Runway, try Pika, study Midjourney outputs
    - [ ] Prepare product sense: how to evaluate generation quality, creative workflows, controllability
    
    ## Resources
    
    - [Denoising Diffusion Probabilistic Models (Ho et al.)](https://arxiv.org/abs/2006.11239)
    - [Denoising Diffusion Implicit Models (Song et al.)](https://arxiv.org/abs/2010.02502)
    - [High-Resolution Image Synthesis with Latent Diffusion Models (Rombach et al.)](https://arxiv.org/abs/2112.10752)
    - [Classifier-Free Diffusion Guidance (Ho & Salimans)](https://arxiv.org/abs/2207.12598)
    - [Runway Research Blog](https://runwayml.com/research/)
    - [Glassdoor: Runway NYC Interview Data](https://www.glassdoor.com/Interview/Runway-NYC-Interview-Questions-E5638023.htm)
    - [Scoutify: Runway ML Interview Data](https://scoutify.com/companies/runway-ml/interview/)

=== "System Design"
    ### System Design Round
    
    Design rounds focus on GPU-heavy serving for image and video generation:
    
    - Design a serving system for a video generation model that handles 10M+ requests per day
    - Design a job scheduling system for long-running video generation (minutes per request vs milliseconds for text)
    - Design a model-variant management system for serving multiple fine-tuned models (styles, resolutions)
    - Design a content moderation pipeline for generated media at scale
    - Design a real-time image editing tool with sub-second latency (latent-space operations)
    
    The key distinction from text-LLM serving: image and video generation jobs are long-running (seconds to minutes), GPU-memory intensive, and have high variance in output size. Batching strategies differ fundamentally from token streaming.

=== "Behavioral"
    ### Product Sense and Culture Round
    
    Media GenAI companies care about creative product intuition:
    
    - How would you evaluate whether a generated video is "good"?
    - What metrics matter for a creative tool — latency, quality, diversity, controllability?
    - How do you handle the tradeoff between generation speed and quality for different use cases?
    - How do you think about serving creators vs enterprise customers?
    
    ## What They Value
    
    - **Research depth in generative models**: Understanding diffusion, video architectures, and the mathematical foundations — not just using pre-built pipelines.
    - **Systems thinking for GPU-heavy serving**: Can you design systems that serve expensive, long-running generation jobs to millions of users at acceptable cost?
    - **Creative product intuition**: Understanding what creators need, not just what is technically possible. The best technical solution that does not serve the user is worthless.
    - **Comfort with rapid iteration**: Media GenAI is evolving fast — architectures, training techniques, and product paradigms shift frequently. Adaptability matters more than expertise in any single approach.
    
    ## Frequently Asked Questions
    
    **How does Runway compare to Midjourney in terms of interview difficulty?**
    Runway has a more structured process with clearer expectations. Midjourney has less public information and a smaller team, so the process is more variable. Technical depth expectations are similar — both require strong generative-model knowledge for research roles.
    
    **Do I need a background in video generation specifically?**
    Not necessarily, but you should understand the core concepts. A strong background in image diffusion models, 3D vision, or temporal modeling transfers well. The field is young enough that deep video-specific expertise is rare.
    
    **What programming languages and frameworks are used?**
    Python is standard. PyTorch is the dominant framework. Some roles may require experience with CUDA for kernel optimization, or with serving frameworks (Triton Inference Server, custom queue-based systems).
    
    **Is this a good career path compared to LLM-focused companies?**
    Media GenAI is a specialized niche with strong demand and limited talent supply. The technical skills (diffusion models, GPU-heavy serving, generative evaluation) transfer to adjacent fields (3D generation, audio, robotics simulation). The tradeoff is a smaller market compared to text LLMs.
    
    **What is the compensation like?**
    Runway and Midjourney offer competitive salaries for the startup stage. Base salaries range from $180K to $300K+ for senior roles, with equity that varies by company stage and valuation.
    
    ## Knowledge Check
    
    <div class="quiz" data-questions='[{"question": "What is the key difference between DDPM and DDIM sampling?", "options": ["DDPM is for images, DDIM is for video", "DDPM uses a stochastic (random) reverse process requiring many steps; DDIM uses a deterministic non-Markovian process that enables fewer sampling steps", "DDIM produces lower quality than DDPM", "They are identical algorithms"], "correct": 1, "explanation": "DDPM (Denoising Diffusion Probabilistic Models) uses a stochastic reverse process that requires hundreds to thousands of denoising steps. DDIM (Denoising Diffusion Implicit Models) reformulates the reverse process as deterministic and non-Markovian, enabling generation with far fewer steps (10–50) while maintaining comparable quality. This reparameterization is what makes diffusion models practical for real-time applications."}, {"question": "Why do most modern video and image generation models operate in latent space rather than pixel space?", "options": ["Pixel space is too small to capture detail", "Latent space (compressed via a VAE) reduces computational cost and memory requirements while preserving semantic information, enabling higher-resolution generation", "Latent space produces better colors", "Pixel-space models cannot be trained on GPUs"], "correct": 1, "explanation": "Operating directly in pixel space for high-resolution images or video is extremely expensive — the dimensionality is too high for diffusion models to process efficiently. Latent diffusion encodes images/video into a compressed latent space using a VAE encoder, runs the diffusion process there, then decodes back to pixels. This dramatically reduces compute and memory costs while preserving the semantic and perceptual quality of the output."}, {"question": "How does serving generative media models differ from serving text LLMs?", "options": ["It is essentially the same — both use token streaming", "Generative media jobs are long-running (seconds to minutes), GPU-memory intensive, and have high output-size variance — requiring fundamentally different batching, scheduling, and storage strategies", "Generative media does not require GPUs", "Text LLMs are harder to serve than media models"], "correct": 1, "explanation": "Text LLM inference is characterized by fast token-by-token streaming with KV-cache management. Generative media (image, video) inference involves long-running jobs that saturate GPU memory for seconds to minutes, produce large output files, and have high variance in generation time. This requires priority-based job queues, different batching strategies (micro-batching within generation), careful GPU memory management, and storage/CDN infrastructure for serving large media files."}]'></div>

