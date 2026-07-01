---
title: Video Understanding
tags: [multimodal, video, sora, video-llm, temporal, action-recognition, video-generation]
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

**VideoMAE reconstruction loss** (on masked patches only):
$$\mathcal{L} = \frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \| \hat{\mathbf{x}}_i - \mathbf{x}_i \|_2^2$$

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
