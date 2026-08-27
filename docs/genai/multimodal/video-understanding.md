---
title: Video Understanding
tags: [multimodal, video, sora, video-llm, temporal, action-recognition, video-generation]
last_reviewed: 2026-07
---

# Video Understanding

## TL;DR

Video is the hardest modality — it adds **temporal dimension** to spatial understanding, creating challenges in representation, compute, and evaluation. **Video LLMs** extend vision-language models to handle video by sampling frames and aggregating temporal features. Key tasks: **captioning**, **temporal grounding** (finding when something happens), **action recognition**, and **video QA**. Architecture patterns include uniform frame sampling + spatial pooling, slow-fast encoders, and temporal attention. **Video generation** (Sora, Runway, Kling, Pika) extends image diffusion to 3D (spatial + temporal), generating coherent multi-second clips. **VideoMAE** applies masked autoencoding for self-supervised video pre-training.

## Intuition

A photo is a frozen moment; a video is a story told across time. Understanding video requires answering questions that a single frame cannot: "Did the ball go over or under the table?" requires tracking the ball across frames. "What happened after the person stood up?" requires temporal reasoning.

The fundamental tension: video has massive information density (30 frames/second × spatial resolution) but models have finite compute. Every video model must choose what to keep and what to compress along both spatial and temporal axes.

## How It Works

### Temporal Challenges

| Challenge | Why it's hard | Example |
|-----------|--------------|---------|
| **Volume** | 1 min of 30fps 720p video = 1.8B pixels | 1000× more than a single image |
| **Temporal reasoning** | Understanding causality, action sequences | "Why did the glass break?" requires the preceding event |
| **Long-range context** | Events minutes apart need to be connected | "What motivated the character's decision in the ending?" |
| **Redundancy** | Adjacent frames are nearly identical | 95%+ of frames are redundant information |

### Video LLMs

Video LLMs extend vision-language models to handle sequences of frames:

**Frame Sampling Strategies**:
- **Uniform sampling**: Extract $N$ frames uniformly (e.g., 8-32 frames). Simple but may miss fast events.
- **Keyframe extraction**: Use scene detection or temporal attention to select informative frames.
- **Dense sampling**: Process all frames (expensive, used for short clips < 10s).

**Architecture Patterns**:

```mermaid
flowchart TD
    V[Video\n100 frames] --> FS[Frame Sampling\n8-32 frames]
    FS --> VE[Visual Encoder\nCLIP ViT per frame]
    VE --> TA[Temporal Aggregation]
    TA --> PROJ[Projection]
    PROJ --> LLM[LLM\nVideo-LLaVA]
    Q["Question: What happens\nafter the ball bounces?"] --> LLM
    LLM --> A["Answer: It hits the wall\nand rolls back"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Model | Frame sampling | Temporal aggregation | LLM backbone |
|-------|---------------|---------------------|--------------|
| **Video-LLaVA** | Uniform 8 frames | Learned pooling tokens | LLaMA |
| **InternVideo2** | Multi-scale sampling | Cross-attention | InternLM |
| **VideoChat2** | Dense + sparse | Spatial-temporal tokens | Mistral |
| **LLaVA-NeXT-Video** | Dynamic frame count | AnyRes tiling + pooling | Vicuna |

### Video-LLaVA

Video-LLaVA extends LLaVA's architecture:

1. **Visual encoder**: CLIP ViT-L/14 processes each frame independently
2. **Language binding**: A shared projection MLP maps all frame features into the LLM's token space
3. **Temporal modeling**: The LLM's self-attention implicitly captures temporal relationships across frame tokens
4. **Training**: Two-stage like LLaVA — first align video-text (video-caption pairs), then instruction-tune on video QA data

The key insight: the LLM's attention mechanism already handles sequence modeling. By concatenating frame tokens in temporal order, the LLM can learn temporal reasoning without explicit temporal modules.

### Temporal Grounding

Given a text query ("a person opens the fridge and takes out milk"), find the start and end timestamps in a long video. Approaches:

1. **Proposal-based**: Generate candidate temporal segments, score each against the text query
2. **Proposal-free**: Predict start/end probabilities per frame, use boundary detection
3. **LLM-based**: Video LLMs with timestamp tokens — generate `<|0:12.5|>` as output

### VideoMAE

VideoMAE applies masked autoencoding to video with extremely high masking ratios (90%+):

- **Why high masking?** Video has massive temporal redundancy. Adjacent frames are nearly identical, so the model can reconstruct masked frames from visible ones using temporal continuity.
- **Architecture**: 3D ViT encoder on tubelet patches (spatial + temporal)
- **Training**: Mask 90% of space-time patches, reconstruct them. The encoder learns spatiotemporal representations without labels.

### Video Generation

Video generation extends image diffusion to the temporal dimension:

**Sora (OpenAI)**:
- Treats video as a sequence of spacetime patches (like ViT treats images as spatial patches)
- Diffusion Transformer (DiT) architecture operating on these patches
- Generates up to 1-minute coherent videos at various resolutions and aspect ratios
- Key innovation: learns physics, 3D consistency, and long-range coherence from data alone

**Architecture patterns for video diffusion**:

```mermaid
flowchart TD
    T[Text Prompt] --> TE[Text Encoder]
    N[Random Noise\nT×H×W×C] --> UN[3D UNet / DiT]
    TE --> UN
    T2[Timestep] --> UN
    UN -->|Iterate| V[Clean Video Latent]
    V --> DEC[Video Decoder]
    DEC --> VID[Generated Video]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| System | Architecture | Duration | Resolution |
|--------|-------------|----------|------------|
| **Sora** | DiT on spacetime patches | Up to 60s | Up to 1080p |
| **Runway Gen-3** | Diffusion + temporal layers | 5-10s | 720p |
| **Kling** | 3D spatiotemporal DiT | 5-10s | 1080p |
| **Pika** | Diffusion + temporal attention | 3-4s | 720p |

**Key technical challenges**:
- **Temporal consistency**: Objects shouldn't flicker or change identity between frames
- **Physics plausibility**: Objects should obey gravity, collision, etc.
- **Long-range coherence**: The narrative should make sense over seconds/minutes
- **Compute cost**: Video generation is $O(T \times H \times W)$ — 30fps × 1080p × 30s = massive

## Key Equations

**Video classification objective** (cross-entropy over temporal predictions):

$$\mathcal{L} = -\sum_{t=1}^{T} \log P(y_t \mid \mathbf{x}_{1:t})$$


**Temporal attention** for aggregating frame-level features:

$$\text{Attn}(\mathbf{Q}_t, \mathbf{K}_{1:T}, \mathbf{V}_{1:T}) = \text{Softmax}\left(\frac{\mathbf{Q}_t \mathbf{K}_{1:T}^T}{\sqrt{d}}\right) \mathbf{V}_{1:T}$$


where $\mathbf{Q}_t$ is the query from frame $t$ attending to all frames' keys and values.

???+ eli5 "🧸 Explain Like I'm 5"
    To answer a question about an event, the model gathers evidence from every frame. Think of watching a clip and asking 'what happened after the ball bounced?' Your eyes check every frame to track the ball. Temporal attention does the same: a query from the current frame looks at all other frames' stored keys and values, and the frames holding the ball's path answer loudest. That links the bounce frame to the wall-hit frame, so the model answers even though no single frame tells the whole story.

**VideoMAE reconstruction loss** (on masked patches only):

$$\mathcal{L} = \frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \| \hat{\mathbf{x}}_i - \mathbf{x}_i \|_2^2$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


where $\mathcal{M}$ is the set of masked spacetime patches (90%+ of total).

## Code Implementation

### Video Frame Extraction + Video LLM Inference

```python
import av
import torch
from transformers import LlavaNextVideoProcessor, LlavaNextVideoForConditionalGeneration

def extract_frames(video_path, num_frames=32):
    """Extract uniformly sampled frames from video."""
    container = av.open(video_path)
    stream = container.streams.video[0]
    total_frames = stream.frames
    indices = torch.linspace(0, total_frames - 1, num_frames).long()

    frames = []
    for i, frame in enumerate(container.decode(video=0)):
        if i in indices:
            frames.append(frame.to_ndarray(format="rgb24"))
        if len(frames) == num_frames:
            break
    return torch.tensor(np.stack(frames))  # [T, H, W, 3]

model = LlavaNextVideoForConditionalGeneration.from_pretrained(
    "llava-hf/LLaVA-NeXT-Video-7B-hf",
    torch_dtype=torch.float16,
    device_map="auto",
)
processor = LlavaNextVideoProcessor.from_pretrained(
    "llava-hf/LLaVA-NeXT-Video-7B-hf"
)

video_frames = extract_frames("video.mp4", num_frames=32)

conversation = [
    {"role": "user", "content": [
        {"type": "video"},
        {"type": "text", "text": "Describe what happens in this video step by step."},
    ]},
]
prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
inputs = processor(text=prompt, videos=video_frames, return_tensors="pt").to("cuda")

output = model.generate(**inputs, max_new_tokens=300)
print(processor.decode(output[0], skip_special_tokens=True))
```

### Video Classification with VideoMAE

```python
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

processor = VideoMAEImageProcessor.from_pretrained("MCG-NJU/videomae-base")
model = VideoMAEForVideoClassification.from_pretrained("MCG-NJU/videomae-base")

# Load 16 frames from video
frames = extract_frames("action.mp4", num_frames=16)
inputs = processor(list(frames), return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    predicted_class = logits.argmax(-1).item()
    print(model.config.id2label[predicted_class])
```

## Interview Angle

- **"How do you handle video in an LLM?"** — Sample frames (uniform or keyframe), encode each with a visual encoder, concatenate tokens in temporal order, let the LLM's attention model temporal relationships. Trade-off: more frames = better temporal coverage but more compute.
- **"What makes video generation harder than image generation?"** — Temporal consistency (objects must persist), physics (things should fall, collide), narrative coherence (events should causally connect), and compute (30× more frames per second).
- **"How does Sora work?"** — Treats video as spacetime patches, uses a Diffusion Transformer to denoise them. Learns 3D consistency and physics from data. Scales to 1-minute videos.
- **"VideoMAE vs CLIP for video understanding?"** — VideoMAE learns spatiotemporal features via self-supervised reconstruction (good for action recognition). CLIP-based models are trained with language supervision (good for video QA and captioning).

## Common Follow-Up Questions

1. How do you handle long videos (10+ minutes) without running out of memory?
2. What's the role of optical flow vs learned temporal features?
3. How do video generation models maintain character consistency across frames?
4. What evaluation metrics work for video generation (FVD, human eval)?
5. How do you do temporal grounding in hour-long videos efficiently?

## Common Mistakes

- **Uniform sampling misses fast events**: A 30-second video with a key event at second 15 and uniform 8-frame sampling might miss it. Use dense sampling for short clips or keyframe detection for long ones.
- **Treating video as independent frames**: Processing each frame independently loses temporal information. At minimum, use temporal attention or 3D convolutions.
- **Ignoring compute scaling**: Processing 32 frames is ~32× the cost of processing 1 image. Budget for this in production systems — use fewer frames or lower resolution.
- **Confusing video QA with video captioning**: Captioning describes everything; QA answers specific questions. Models optimized for captioning may hallucinate details not in the video when asked specific questions.

## Connections

- **→ [Vision-Language Models](vision-language-models.md)**: Video LLMs build on VLM architectures — same visual encoders, same LLM backbone, with temporal aggregation added.
- **→ [Diffusion Models](diffusion-models.md)**: Video generation extends image diffusion to 3D (space + time). The same noise scheduling and guidance mechanisms apply.
- **→ [Multimodal RAG](multimodal-rag.md)**: Video RAG requires temporal grounding — retrieving specific moments, not just documents.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why can Video LLMs often avoid explicit temporal modeling modules and still understand video?", "options": ["Video understanding does not actually require temporal reasoning", "The LLM self-attention mechanism already handles sequence modeling — by concatenating frame tokens in temporal order, it implicitly captures temporal relationships", "Explicit temporal modules are too expensive to train", "Frame-level features already encode all temporal information"], "correct": 1, "explanation": "Video-LLaVA demonstrated that simply concatenating visual tokens from sampled frames in temporal order and feeding them to the LLM is sufficient. The LLM&#39;s self-attention naturally models relationships between tokens at different positions, which correspond to different frames. This avoids the need for specialized temporal attention or 3D convolutions while leveraging the LLM&#39;s powerful sequence modeling."}, {"question": "Why does VideoMAE use an extremely high masking ratio (90%+) compared to BERT (15%) or MAE for images (75%)?", "options": ["Video models are smaller and need more aggressive regularization", "Video has massive temporal redundancy — adjacent frames are nearly identical, so masked frames can be reconstructed from visible ones using temporal continuity", "Higher masking ratios always produce better representations regardless of modality", "Video patches are smaller than image patches, so more must be masked to achieve the same difficulty"], "correct": 1, "explanation": "Adjacent video frames share 95%+ of their content. A model can reconstruct a masked frame almost perfectly from its temporal neighbors using motion continuity. This means 75% masking (as in image MAE) is too easy — the model just copies nearby frames. At 90%+, the model must learn meaningful spatiotemporal representations to fill in large gaps."}, {"question": "What is the key technical challenge that makes video generation fundamentally harder than image generation?", "options": ["Video requires higher resolution than images", "Video generation must maintain temporal consistency — objects must persist with consistent identity across frames while obeying physics and narrative coherence", "Video models cannot use diffusion and must use GANs", "Video requires text conditioning while image generation does not"], "correct": 1, "explanation": "Image generation produces a single coherent frame. Video generation must produce many frames that are jointly consistent: objects shouldn&#39;t flicker or change identity, physics should be plausible (gravity, collisions), and events should causally connect across time. This temporal consistency requirement scales compute cost linearly with duration while making the optimization landscape much more complex."}, {"question": "How does Sora represent video to enable diffusion-based generation?", "options": ["It converts video to audio spectrograms and generates those", "It treats video as sequences of spacetime patches (analogous to ViT spatial patches) and uses a Diffusion Transformer to denoise them", "It generates video frame-by-frame using autoregressive image generation", "It uses a 3D GAN with temporal discriminator for consistency"], "correct": 1, "explanation": "Sora extends the Vision Transformer patch concept to 3D spacetime patches — small cuboids spanning both spatial and temporal dimensions. A Diffusion Transformer (DiT) operates on these patches, treating video denoising as the same mathematical framework as image diffusion but extended to the temporal axis. This enables learning 3D consistency and physics from data."}, {"question": "Why might uniform frame sampling be problematic for video QA on videos with fast events?", "options": ["Uniform sampling is computationally more expensive than keyframe extraction", "A fast event occurring between sampled frames will be completely missed, leading the model to answer based on incomplete visual evidence", "Uniform sampling always produces too many frames for the LLM context window", "Uniform sampling introduces temporal artifacts in the visual encoder"], "correct": 1, "explanation": "If a 30-second video has a key event at second 17 and you uniformly sample 8 frames (at 0, 4.3, 8.6, 12.9, 17.1, 21.4, 25.7, 30.0s), you might capture it — but a momentary event at second 15.5 could fall between frames at 12.9 and 17.1. Dense sampling for short clips or keyframe detection for long videos addresses this by ensuring informative frames are included."}]'></div>
<div class="flashcard-deck" data-deck-id="video-understanding" data-cards='[{"front": "What are the main challenges in video understanding?", "back": "Volume (1 min of 30fps video has 1.8B pixels), temporal reasoning (understanding causality across frames), long-range context (connecting events minutes apart), and redundancy (95%+ of frames are nearly identical)."}, {"front": "What are the key architecture patterns for Video LLMs?", "back": "Uniform frame sampling plus spatial pooling, slow-fast encoders (one stream for detail, one for motion), and temporal attention that attends across frames. Each makes different compute-quality trade-offs."}, {"front": "What is temporal grounding in video?", "back": "Finding the specific moment in a video when an event occurs. Given a query like when did the person pick up the cup, the model outputs a start and end timestamp. This requires both spatial and temporal localization."}, {"front": "How does VideoMAE enable self-supervised video pre-training?", "back": "VideoMAE applies masked autoencoding where a high proportion of video patches are masked and the model learns to reconstruct them. The spatiotemporal masking strategy forces learning both spatial appearance and temporal dynamics."}, {"front": "What is the difference between video understanding and video generation architectures?", "back": "Understanding uses encoders that compress video to a compact representation for classification or QA. Generation uses decoder architectures (diffusion or autoregressive) that produce pixel or token outputs from noise."}, {"front": "How do you evaluate video understanding models?", "back": "Benchmarks include action recognition (Kinetics, UCF-101), temporal grounding (ActivityNet, Charades-STA), video QA (NExT-QA, TGIF-QA), and captioning (VATEX, MSVD). Each tests different aspects of temporal comprehension."}, {"front": "What is the slow-fast encoder architecture?", "back": "Two parallel streams: a slow pathway processes every frame at high spatial resolution for detailed appearance, and a fast pathway processes every few frames at lower resolution for motion cues. Outputs are fused for final predictions."}]'></div>


