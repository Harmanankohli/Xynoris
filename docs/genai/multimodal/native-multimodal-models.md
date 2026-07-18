---
title: "Native Multimodal / Omni Models"
tags:
  - genai
  - multimodal
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Native Multimodal / Omni Models

## TL;DR

The industry is shifting from **modular multimodal** (separate per-modality encoders stitched to an LLM — the 2023-2024 approach) to **native multimodal / omni models** (a single model jointly trained on text, image, audio, and video from scratch — the 2025-2026 paradigm). Native models share representations across modalities, avoid information loss from modality-specific bottlenecks, and enable truly cross-modal reasoning. The trade-off: they're dramatically harder to train, more expensive to run, and still lag specialized models on unimodal benchmarks. Several architectural families have emerged — early fusion (Gemini), late fusion with shared backbone, Thinker-Talker (Qwen3.5-Omni), diffusion/flow-matching heads, and discrete tokenization (Chameleon) — each making different bets on the compute-quality-latency triangle.

???+ eli5 "🧸 Explain Like I'm 5"
    Older multimodal AI worked like translators: a vision model described the image in words, then a text model answered. Native multimodal skips the translation — one model sees, hears, and reads all at once, the way a person does. It can reason across modalities ("the person in this photo sounds like they're singing from the audio") without losing nuance in the hand-off. The cost: training from scratch on all modalities simultaneously is enormously expensive.

## Intuition

Modular multimodal is like assembling a team of specialists who pass notes to a generalist. You hire a vision expert (image encoder), an audio expert (audio encoder), and a writer (LLM). The vision expert writes a description of what they see; the writer reads it and responds. The problem: the writer never *sees* the image — they only read the vision expert's notes. Nuance, spatial relationships, and visual details get lost in translation.

Native multimodal is like raising a child who learns to see, hear, read, and speak simultaneously from birth. When they look at a photo, they don't need someone to describe it — they *see* it directly with the same neural circuitry that reads text. The distinction between "encoding" and "reasoning" blurs because the model builds shared concepts — a "dog" in text, an image of a dog, and the sound of barking are all patterns in the same representational space.

The catch: raising that child is *much* harder. You need diverse multimodal data at scale, careful curriculum scheduling, and massive compute. And sometimes the specialist team still outperforms the polymath on narrowly focused tasks.

## The Paradigm Shift: Modular vs Native

### Modular Multimodal (2023-2024)

```text
User Input
    │
    ├── Text ──────────┐
    ├── Image ──► Image Encoder ──► Projection ──┐
    ├── Audio ──► Audio Encoder ──► Projection ──┼──► LLM ──► Text Output
    └── Video ──► Video Encoder ──► Projection ──┘
```

Each modality has a dedicated encoder (usually pretrained in isolation). Outputs are projected to the LLM's embedding space via adapters or cross-attention. The LLM never sees raw pixels or waveforms — only the encoder's interpretation. Generation is almost always text-only.

**Strengths**: Easy to build (leverage existing pretrained encoders), interchangeable components (swap in a better vision encoder without retraining the LLM), strong unimodal performance.

**Weaknesses**: Information bottleneck at the projection layer, no cross-modal reasoning (the LLM can't ask the vision encoder "what's in the top-left corner?"), limited to text output.

### Native Multimodal (2025-2026)

```text
User Input
    │
    ├── Text ──────────┐
    ├── Image ─────────┼──► Unified Backbone ───► Multimodal Output
    ├── Audio ─────────┘         │                ├── Text
    └── Video ───────────────────┘                ├── Image
                                                  ├── Audio
                                                  └── Video
```

Inputs of any modality are tokenized (or embedded) and fed into a single backbone trained jointly on all modalities. The model can both understand and generate across modalities. Representations are shared — the model learns cross-modal concepts intrinsically.

**Strengths**: Rich cross-modal reasoning, no information bottleneck, unified architecture, any-to-any generation capability.

**Weaknesses**: Extremely expensive to train, requires carefully balanced multimodal data, harder to scale, often lags specialized models on unimodal benchmarks.

### Side-by-Side Comparison

```mermaid
flowchart LR
    subgraph Modular["Modular (2023-2024)"]
        direction TB
        T1[Text] --> LLM[LLM]
        I1[Image] --> VE[Vision Encoder] --> Proj1[Projection] --> LLM
        A1[Audio] --> AE[Audio Encoder] --> Proj2[Projection] --> LLM
        LLM --> Out1[Text Only]
    end

    subgraph Native["Native (2025-2026)"]
        direction TB
        T2[Text] --> Backbone[Unified Backbone]
        I2[Image] --> Tokenize --> Backbone
        A2[Audio] --> Tokenize --> Backbone
        V2[Video] --> Tokenize --> Backbone
        Backbone --> Decode[Multimodal Decoder]
        Decode --> OutT[Text]
        Decode --> OutI[Image]
        Decode --> OutA[Audio]
        Decode --> OutV[Video]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Architectural Approaches

There is no single "native multimodal architecture" — researchers have converged on several distinct families, each with a different answer to the fundamental question: *how do you represent and process multiple modalities in one model?*

### Early Fusion (Gemini 2.5 Pro)

Tokenize everything — text, image, audio, video frames — into a unified vocabulary and feed them into a single transformer decoder. No special modality encoders, no projection layers. The model learns modality-agnostic representations from scratch.

- **Input**: Images are patchified and encoded as token sequences. Audio is represented as spectrogram patches or tokenized via a codec. Video is sampled frames, each patchified.
- **Processing**: A single causal transformer processes the interleaved token sequence. Attention operates across modality boundaries naturally — a text token can attend to image patches in the same context window.
- **Output**: Autoregressive token generation. For non-text output, generated tokens are decoded into pixels or waveforms via a detokenizer (e.g., a ViT decoder or audio codec decoder).

**Key insight**: Early fusion is the most "native" approach — the model has no architectural bias toward any modality. It's also the most compute-intensive because the context length balloons (a single image can be 256-1024 tokens; a video frame sequence can be 10K+ tokens).

### Late Fusion with Shared Backbone

Separate modality-specific encoders feed into a shared transformer backbone that processes fused representations. Unlike modular approaches (where projections feed *into* the LLM), the backbone here is jointly trained from scratch and the encoders are lightweight learned modules, not frozen pretrained behemoths.

- The backbone learns shared multimodal representations through joint training.
- Encoders are trained end-to-end with the backbone, so they learn to produce representations optimized for cross-modal reasoning.
- Modality-specific heads (or adapters) can be added for generation tasks.

**When to use**: When you want more native multimodal capability but don't want to tokenize raw pixels into the transformer's context window (which is expensive). The shared backbone is shorter than a full early-fusion sequence, reducing compute cost.

### Thinker-Talker (Qwen3.5-Omni)

A two-model architecture that separates *understanding* (Thinker) from *generation* (Talker):

- **Thinker**: A dense transformer that processes all modalities — text, image, audio, video. It builds rich cross-modal representations but doesn't generate output directly.
- **Talker**: A lightweight model (often a smaller transformer or a decoder-only LLM) that takes the Thinker's final hidden states and generates text, or produces latents that drive modality-specific decoders.

**Why separate them?** The Thinker can be deep and expensive because it processes once per input. The Talker is fast and optimized for low-latency generation. This decouples reasoning depth from generation speed — critical for real-time applications.

Qwen3.5-Omni specifically uses the Thinker for understanding *and* can route to multiple Talker variants depending on the output modality. Thinker produces shared representations; Talker decodes them into the target modality.

### Diffusion / Flow-Matching Heads

For non-text generation (images, audio, video), many native multimodal models attach diffusion or flow-matching decoders instead of autoregressive token generation. This approach recognizes that autoregressive generation works well for text but is suboptimal for continuous modalities:

- **Image generation**: A diffusion head conditioned on the backbone's hidden states. The model understands the prompt natively (via the unified backbone) and generates pixels via iterative denoising.
- **Audio generation**: A flow-matching head that produces waveform samples conditioned on the backbone's multimodal understanding.
- **Video generation**: A spatiotemporal diffusion head that generates frames autoregressively in time, with each frame conditioned on both the backbone's understanding and previously generated frames.

**Why diffusion/flow?** Autoregressive token prediction for images requires either discrete tokens (which lose quality) or massive vocabularies. Diffusion directly models the continuous pixel distribution, producing higher-quality outputs. The trade-off: generation is slower (multiple denoising steps) and requires a separate decoder network.

### Discrete Tokenization (Chameleon)

The Chameleon approach (Meta) tokenizes *everything* — including images — into discrete tokens from a unified vocabulary. Images are encoded via a VQ-VAE into visual tokens, which sit alongside text tokens in the same embedding space and are processed by a single transformer.

- **Unified vocabulary**: Text uses a standard BPE tokenizer; images use a learned VQ-VAE codebook. Both produce discrete token ids.
- **Single transformer**: All token ids (regardless of modality) are processed by the same causal transformer with the same embedding table.
- **Generation by sampling**: To generate an image, sample visual tokens autoregressively, then decode them back to pixels via the VQ-VAE decoder.

**Key trade-off**: The VQ-VAE codebook limits image quality (you're compressing pixels to a discrete grid). But the unified token space enables true cross-modal reasoning — the model can "think" in visual tokens and "speak" in text tokens within the same sequence.

## Key Models

### Gemini 2.5 Pro (Google)

- **Architecture**: Early fusion — everything tokenized into a unified sequence.
- **Modalities**: Text, image, audio, video input; text output (image/audio generation via separate tools).
- **Context window**: Up to 1M tokens (largest in production).
- **Key innovation**: Trained from scratch on multimodal data with a curriculum — starts with text, introduces images, then audio/video as training progresses.
- **Trade-off**: Excellent cross-modal reasoning (best-in-class on MMMU, Video-MME), but expensive to serve long contexts.

### GPT-4o (OpenAI)

- **Architecture**: Early fusion decoder with separate modality encoders trained end-to-end.
- **Modalities**: Text, image, audio input; text and audio output.
- **Key innovation**: Real-time voice mode — audio input is processed natively (not ASR → text → LLM → TTS), enabling emotional and tonal understanding.
- **Trade-off**: OpenAI hasn't published architectural details, but GPT-4o's voice capabilities suggest native audio processing. Image understanding is strong but still below specialized vision models.

### Qwen3.5-Omni (Alibaba)

- **Architecture**: Thinker-Talker.
- **Modalities**: Text, image, audio, video input; text, image, audio output.
- **Key innovation**: Separates understanding (Thinker) from generation (Talker), enabling real-time multimodal interaction. The Talker can be swapped for latency-critical applications.
- **Trade-off**: The Thinker-Talker separation means the Talker has limited context of the Thinker's full representation — some cross-modal nuance may be lost in translation.

### Baichuan Omni 1.5

- **Architecture**: Late fusion with shared backbone + multimodal output heads.
- **Modalities**: Text, image, audio input; text, image, audio output.
- **Key innovation**: Efficient multimodal training with a modality-balanced data mixture and progressive training curriculum.
- **Trade-off**: Competes well on cost-effectiveness but doesn't match Gemini or GPT-4o on complex reasoning.

## Training Considerations

### Data Mixing

Training a native multimodal model requires deciding *how much data from each modality* at each training stage. Get this wrong and the model collapses — too much text and it ignores images; too many images and it forgets grammar.

**Common strategies**:

- **Curriculum scheduling**: Start with text-only data (cheapest, most abundant), gradually introduce image-text pairs, then audio, then video. Each stage assumes the model has mastered the previous modality.
- **Loss weighting**: Modality-specific loss terms are weighted to prevent any single modality from dominating. The weights are typically tuned empirically — too high a weight on image loss and the model's text perplexity explodes.
- **Dynamic mixing**: Adjust the data ratio during training based on per-modality loss. If audio loss is decreasing slower than text loss, increase the audio data fraction.

**Practical ratios** (from published recipes): ~60-70% text, ~15-20% image-text, ~5-10% audio, ~5-10% video. These vary widely by model and stage.

### Tokenization Per Modality

- **Text**: BPE tokenizer (standard). 32K-256K vocabulary.
- **Image**: Options include VQ-VAE tokenizer (discrete tokens, 4K-64K vocabulary, 16×16 or 32×32 grid per image), or patch embeddings (continuous, no discrete tokenization but incompatible with unified vocabularies).
- **Audio**: Audio codec tokens (e.g., EnCodec, SoundStream, DAC) — typically 8-32 tokens per 10ms of audio. Multiple parallel streams (residual vector quantization).
- **Video**: Frame-by-frame image tokens + temporal compression. 1 second of 24fps video at 16×16 patches per frame = ~6K tokens.

**Tokenization hyperparameters drastically affect context length.** A 30-second video at 24fps with 256 patches per frame = 184K tokens. Without efficiency tricks (token compression, stride sampling), the context window overflows.

### Compute Trade-Offs

| Approach | Training Compute | Inference Cost | Multimodal Quality |
|----------|----------------|---------------|-------------------|
| Early fusion | $$$$ (long sequences) | $$$ (long context) | Best cross-modal |
| Late fusion+backbone | $$$ (shorter sequences) | $$ | Good |
| Thinker-Talker | $$$ | $ (fast Talker) | Very good (depends on bottleneck) |
| Diffusion heads | $$$ (+denoising) | $$$ (multiple steps) | Best generation quality |
| Discrete tokenization | $$ (VQ-VAE overhead) | $ (standard AR) | Good (VQ bottleneck) |

???+ eli5 "🧸 Explain Like I'm 5"
    This table compares five ways to build a model that understands and generates multiple modalities.
    Early fusion trains on everything at once (best quality, highest cost). Late fusion uses a
    pretrained backbone and adds a fusion layer (cheaper). Thinker-Talker splits the model into a
    slow thinker (reasoning) and a fast talker (generation) — cheap at inference but tricky to train.
    Diffusion heads add a separate denoising model for image/video generation (best image quality,
    but inference requires many diffusion steps). Discrete tokenization converts images to tokens
    (like words) so the LLM can generate them autoregressively — simplest, but VQ-VAE loses detail.

### Evaluation

Evaluating native multimodal models is an open problem — existing benchmarks are either unimodal (MMLU for text, ImageNet for vision) or test limited cross-modal capability (MMMU, MMBench, Video-MME).

**Key benchmarks**:
- **MMMU**: College-level multimodal understanding (text + image). Tests reasoning across modalities.
- **Video-MME**: Video understanding with temporal reasoning. Requires the model to understand changes over time.
- **AudioBench**: Audio understanding and reasoning.
- **OmniBench**: Cross-modal reasoning across all modalities.

**Known failure modes**: Native models tend to score lower on pure unimodal benchmarks than specialized models — a native model may score 90% on MMLU while a text-only model of similar size scores 92%. The gap narrows with scale.

## Code Implementation

```python
"""
Multimodal Modality Router — detects input modality and routes to appropriate encoder.

This is a simplified router for educational purposes. Production multimodal models
use learned routing (attention-based, not rule-based), but the conceptual flow is similar.
"""

import io
import wave
import struct
from typing import Literal
import numpy as np
from PIL import Image

# try:
#     import torch
#     import torch.nn as nn
#     import torch.nn.functional as F
#     import torchaudio
#     import librosa
#     from transformers import AutoTokenizer, AutoImageProcessor
# except ImportError:
#     print("Install torch, torchaudio, librosa, transformers, Pillow for full functionality")

Modality = Literal["text", "image", "audio", "video", "unknown"]


def detect_modality(raw_input: bytes, filename_hint: str = "") -> Modality:
    """Detect the modality of raw input bytes using file signatures and content analysis.

    Args:
        raw_input: Raw bytes of the input.
        filename_hint: Optional filename extension for disambiguation.

    Returns:
        The detected modality.
    """
    # File signature (magic bytes) based detection
    if raw_input[:8] == b"\x89PNG\r\n\x1a\n" or raw_input[:2] in (b"\xff\xd8",):
        return "image"
    if raw_input[:4] == b"RIFF":
        return "audio"
    if raw_input[:4] == b"ftyp":
        return "video"
    if raw_input[:3] == b"\x00\x00\x00":
        # Could be MP4 or other video container
        if len(raw_input) > 100:
            return "video"
        return "unknown"

    # Heuristic: if the input is valid UTF-8 and under 10KB, treat as text
    try:
        decoded = raw_input.decode("utf-8")
        if len(decoded) < 10_000:
            return "text"
        # Very long "text" might be a document — still text for routing
        return "text"
    except UnicodeDecodeError:
        pass

    # Fall back to filename hint
    if filename_hint:
        ext = filename_hint.lower().split(".")[-1]
        image_exts = {"jpg", "jpeg", "png", "webp", "gif", "bmp"}
        audio_exts = {"wav", "mp3", "flac", "ogg", "m4a", "aac"}
        video_exts = {"mp4", "avi", "mov", "mkv", "webm"}
        if ext in image_exts:
            return "image"
        if ext in audio_exts:
            return "audio"
        if ext in video_exts:
            return "video"
        if ext in {"txt", "md", "html", "json", "py", "js", "ts"}:
            return "text"

    return "unknown"


def preprocess_text(text: str) -> dict:
    """Tokenize text input for a multimodal encoder.

    In a native multimodal model, this would produce token ids compatible with
    the unified vocabulary. Here we return a mock representation.
    """
    return {
        "modality": "text",
        "tokens": text.split(),  # placeholder — real models use BPE/Unigram
        "length": len(text),
    }


def preprocess_image(image_bytes: bytes) -> dict:
    """Load, resize, and patchify image input.

    In a real model, this produces patches or VQ-VAE tokens aligned with
    the model's unified embedding space.
    """
    try:
        img = Image.open(io.BytesIO(image_bytes))
    except Exception:
        return {"modality": "image", "error": "cannot decode"}

    # Mock: return grid dimensions (real models patchify into 16x16 patches)
    w, h = img.size
    patch_size = 16
    num_patches_h = h // patch_size
    num_patches_w = w // patch_size
    return {
        "modality": "image",
        "shape": (h, w),
        "num_patches": num_patches_h * num_patches_w,
        "patches_shape": (num_patches_h, num_patches_w),
    }


def preprocess_audio(audio_bytes: bytes) -> dict:
    """Parse PCM audio and compute spectral features.

    Real multimodal models use audio codec tokenizers (like EnCodec) that
    produce discrete tokens at ~8-32 tokens per 10ms frame.
    """
    try:
        with io.BytesIO(audio_bytes) as buf:
            with wave.open(buf, "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                sample_rate = wf.getframerate()
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return {"modality": "audio", "error": "cannot decode"}

    duration = len(samples) / sample_rate
    return {
        "modality": "audio",
        "sample_rate": sample_rate,
        "duration_s": round(duration, 2),
        "num_samples": len(samples),
    }


class MultimodalRouter:
    """Routes input to the appropriate preprocessing pipeline.

    In a production native multimodal model, this routing is learned (attention-based),
    not hardcoded. The router conceptually represents the modality-agnostic frontend
    that prepares arbitrary inputs for the unified backbone.
    """

    def __init__(self):
        self.encoders = {
            "text": lambda x: preprocess_text(x),
            "image": lambda x: preprocess_image(x),
            "audio": lambda x: preprocess_audio(x),
        }

    def route(self, raw_input: bytes, filename_hint: str = "") -> tuple:
        """Route input to the correct encoder based on detected modality.

        Returns:
            (modality, preprocessed_output) tuple.
        """
        modality = detect_modality(raw_input, filename_hint)
        if modality == "unknown":
            print(f"Unknown modality — defaulting to text")
            modality = "text"

        if modality not in self.encoders:
            raise ValueError(f"No encoder for modality: {modality}")

        processed = self.encoders[modality](raw_input)
        return modality, processed


def demo():
    """Demonstrate the router with synthetic inputs."""
    router = MultimodalRouter()

    # Text input
    text_bytes = b"What is the capital of France?"
    mod, out = router.route(text_bytes)
    assert mod == "text"
    print(f"Detected: {mod} | tokens: {out['tokens'][:5]}...")

    # Image input (PNG signature only — not a real image)
    img_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
    mod, out = router.route(img_bytes)
    print(f"Detected: {mod} | shape: {out['shape']}")

    # Audio input (RIFF header only — not real audio)
    wav_header = b"RIFF" + struct.pack("<I", 36) + b"WAVE"
    audio_bytes = wav_header + b"\x00" * 100
    mod, out = router.route(audio_bytes)
    print(f"Detected: {mod} | duration: {out['duration_s']}s")

    # Unknown input — defaults to text
    unknown_bytes = b"\x00\x01\x02\x03" * 10
    mod, out = router.route(unknown_bytes)
    print(f"Detected: {mod} (fallback)")


if __name__ == "__main__":
    demo()
```

## Interview Angle

- **"Compare modular and native multimodal approaches. When would you choose one over the other?"** — Modular (separate encoders + LLM) is cheaper to train, easier to swap components, and stronger on unimodal benchmarks. Native is better for cross-modal reasoning, avoids the projection bottleneck, and enables any-to-any generation. Choose modular when you have limited compute or need best-in-class unimodal performance. Choose native when cross-modal reasoning is the core requirement (e.g., video understanding, voice assistants that understand tone).
- **"What are the main architectural families for native multimodal models?"** — (1) Early fusion (Gemini): tokenize everything into a unified sequence. (2) Late fusion with shared backbone: separate lightweight encoders feeding a jointly trained transformer. (3) Thinker-Talker (Qwen3.5-Omni): deep Thinker for understanding, fast Talker for generation. (4) Diffusion/flow-matching heads: attach diffusion decoders for image/audio/video generation. (5) Discrete tokenization (Chameleon): VQ-VAE tokenizes images into discrete tokens in a unified vocabulary with text.
- **"How do you handle the context length explosion when tokenizing images and video into a unified sequence?"** — Several strategies: aggressive patch size (32×32 instead of 16×16), stride sampling for video (one frame every 4-6 frames), token compression via pooling (compress 2×2 patches into 1 token), and sliding window attention. Gemini uses a 1M token context but most interactions use far fewer — the model dynamically allocates tokens based on input complexity.
- **"How do you balance training data across modalities? What happens if you get the ratios wrong?"** — Typical ratios are ~60-70% text, ~15-20% image-text, ~5-10% audio, ~5-10% video, adjusted via curriculum (start with text, gradually introduce other modalities). If image ratio is too high, text perplexity degrades (the model "forgets" language). If audio ratio is too low, the model struggles with accent variation and background noise. Dynamic loss weighting helps — monitor per-modality loss and adjust the data mixture during training.
- **"Why not just scale up modular multimodal? What's the fundamental limitation?"** — The information bottleneck. The projection layer between encoder and LLM is a narrow pipe — the LLM only sees what the encoder chooses to represent. If you ask a modular model "what color is the third car from the left in the parking lot?", the encoder may not have encoded that specific detail. A native model, seeing the raw patches, can attend to that region directly. The bottleneck is architectural, not a scaling problem.
- **"How do you evaluate a native multimodal model given that existing benchmarks are mostly unimodal?"** — Use multimodal benchmarks (MMMU, Video-MME, OmniBench) but combine with unimodal benchmarks to check for regression. Also build task-specific evals for your use case — e.g., if building a voice assistant, test emotion recognition, accent robustness, and interruption handling. The absence of good cross-modal benchmarks is a known gap; the community is actively working on it (MMMU-Pro, OmniBench v2).
- **"Describe the training pipeline for a native multimodal model. What's the hardest part?"** — Data collection (aligned multimodal data is scarce), curriculum design (which modality to introduce when), and training stability (balancing gradients from different modalities). The hardest part is probably data mixing — a suboptimal ratio can waste millions of dollars in training compute. Most teams run small-scale mixing experiments (100-1000 GPU-hours) before launching the full training run.
- **"Tokenization across modalities — what's the challenge?"** — Each modality has a different "natural tokenization." Text uses BPE (discrete, variable length). Images want patch embeddings (continuous, fixed grid). Audio wants codec tokens (multiple parallel streams). Video adds a temporal dimension. Aligning these into a single token space without losing information or exploding the context length is the core challenge. Chameleon's approach (VQ-VAE for all modalities) is elegant but loses fine-grained visual detail. Gemini's approach (patch embeddings + text tokens in the same sequence) preserves detail but increases context length dramatically.

## Common Mistakes

- **Treating native multimodal as a drop-in replacement for modular.** Native models have different strengths and weaknesses. Don't replace a working modular system just because native is trendier. Measure whether the cross-modal reasoning gain justifies the cost.
- **Ignoring the context length explosion.** A 30-second video clip can produce 100K+ tokens. If your model has a 128K context window, one long video fills the entire context, leaving no room for the conversational history. Plan token budgets per modality.
- **Training on unbalanced modality mixtures without monitoring per-modality loss.** The model will silently overfit to the dominant modality and regress on others. Monitor loss per modality independently during training and adjust the data ratio dynamically.
- **Assuming native multimodal means "one model to rule them all."** Even the best native models (Gemini 2.5 Pro, GPT-4o) underperform specialized models on certain tasks — GPT-4o is weaker than Whisper on noisy speech recognition; Gemini 2.5 Pro lags CLIP on fine-grained visual classification. Use specialized models where unimodal accuracy is critical.
- **Evaluating only on multimodal benchmarks.** A native model that scores well on MMMU but regresses 5 points on MMLU may not be better for your users, who mostly interact via text. Always evaluate on your actual task distribution.

## System Design Angle

A native multimodal model in production typically has this architecture:

```text
Input → Modality Detection → Unified Backbone → Task Routing
                                                    │
                                          ┌─────────┼──────────┐
                                          ▼         ▼          ▼
                                        Text      Image      Audio
                                        Decoder   Decoder    Decoder
```

Key design decisions:

1. **Modality detection**: Use a lightweight classifier (or file-signature detection) to route input to the right processing pipeline. In truly native models, this is integrated — the backbone sees byte-level input and learns modality distinctions internally.

2. **Token budget allocation**: Allocate context window tokens per modality. For a 128K context model, you might reserve 64K for the current input, 32K for conversation history, and 32K for retrieved context.

3. **Latency vs. quality**: Native multimodal models are inherently slower than modular ones because the backbone processes more tokens. Use a two-pass approach: fast pass (subsampled input) for initial response, then refine with full input.

4. **Caching**: Modality-specific intermediate representations can be cached. If a user sends the same image twice, reuse the backbone's processed representation.

5. **Graceful degradation**: If the backbone can't process a modality (e.g., very long video), fall back to a modular pipeline (extract frames, process with standalone image model, feed descriptions to an LLM).

## Connections

- **→ [Any-to-Any Generation](any-to-any-generation.md)**: Native multimodal models enable true any-to-any generation — a single model that both understands and generates across all modalities. The architectural choices described here (early fusion vs. Thinker-Talker vs. diffusion heads) directly determine generation capability.
- **→ [Multimodal Embeddings](../../genai/rag/embedding-models.md)**: Native models learn shared multimodal embedding spaces implicitly through joint training, unlike contrastive approaches (CLIP) that align separate embedding spaces.
- **→ [Vision-Language Models](./vision-language-models.md)**: VLMs are a special case of multimodal models (text + image). Native multimodal generalizes this to arbitrary modality pairs.
- **→ [Audio Generation](./speech-audio.md)**: Native multimodal models with audio capabilities typically use codec-based tokenization and flow-matching decoders for audio generation.
- **→ [Video Understanding](./video-understanding.md)**: Video is the hardest modality for native models due to context length and temporal reasoning requirements.
- **→ [Model Compression](../../deep-learning/model-compression/index.md)**: The compute cost of native multimodal models makes compression critical — quantization, pruning, and distillation are active research areas for omni models.
- **→ [Training at Scale](../../genai/pretraining/training-infrastructure.md)**: The training recipes for native multimodal models (data mixing, curriculum, loss weighting) are extensions of large-scale training techniques.

## Knowledge Check

<div class="quiz" data-questions='[{"question":"What is the fundamental limitation of modular multimodal approaches (separate per-modality encoders + LLM)?","options":["They cannot process images at all","The projection layer creates an information bottleneck — the LLM only sees what the encoder chooses to represent","They require 10x more training data than native models","They cannot generate text output"],"correct":1,"explanation":"In modular approaches, the encoder decides what information to pass to the LLM through the projection layer. If the encoder didn&rsquo;t encode a specific detail (e.g., the color of the third car), the LLM has no way to access it. Native models process raw patches and can attend to any region directly."},{"question":"Which architectural approach separates understanding (deep processing across modalities) from generation (fast output production)?","options":["Early fusion (Gemini)","Late fusion with shared backbone","Thinker-Talker (Qwen3.5-Omni)","Discrete tokenization (Chameleon)"],"correct":2,"explanation":"Thinker-Talker uses a deep Thinker model for cross-modal understanding and a lightweight Talker model for generation. This decouples reasoning depth from generation speed, enabling real-time interaction."},{"question":"Why do many native multimodal models attach diffusion or flow-matching heads for image generation instead of using autoregressive token prediction?","options":["Diffusion is cheaper to train","Autoregressive token prediction requires discrete visual tokens, which lose quality due to the VQ-VAE compression bottleneck","Diffusion models are smaller","Autoregressive models cannot condition on text"],"correct":1,"explanation":"Autoregressive image generation requires tokenizing pixels into discrete codes (via VQ-VAE), which introduces compression artifacts that limit quality. Diffusion directly models the continuous pixel distribution, producing higher-quality outputs at the cost of slower generation."},{"question":"What is the typical data ratio strategy for training a native multimodal model?","options":["Equal amounts of text, image, audio, and video data","100% multimodal data (image-text pairs, audio-text pairs) — no unimodal data","~60-70% text, ~15-20% image-text, ~5-10% audio, ~5-10% video, introduced via curriculum starting with text","Text-only first, then switch entirely to multimodal data for the second half of training"],"correct":2,"explanation":"Most published recipes use a curriculum: start with abundant text data (60-70% of total), then gradually introduce image-text pairs, audio, and video. The exact ratios are tuned empirically by monitoring per-modality loss during training."},{"question":"Why do native multimodal models often score lower on pure unimodal benchmarks (e.g., MMLU) compared to similarly sized text-only models?","options":["Multimodal training data is lower quality than text data","The model allocates representational capacity across modalities, so it is slightly less specialized for any single modality","Native models have fewer parameters allocated to text processing","Unimodal benchmarks are not designed to test native models fairly"],"correct":1,"explanation":"Because the model must learn representations for all modalities, its representational capacity is distributed. A text-only model of similar size can dedicate all its capacity to language patterns, while a native model reserves some capacity for visual, audio, and video patterns."}]'></div>
<div class="flashcard-deck" data-deck-id="native-multimodal-models" data-cards='[{"front": "What is the paradigm shift from modular to native multimodal models?", "back": "Modular models use separate per-modality encoders stitched to an LLM (2023-2024). Native models are a single model jointly trained on text, image, audio, and video from scratch (2025-2026), sharing representations across modalities."}, {"front": "What are the architectural families of native multimodal models?", "back": "Early fusion (Gemini), late fusion with shared backbone, Thinker-Talker (Qwen3.5-Omni), diffusion/flow-matching heads, and discrete tokenization (Chameleon). Each makes different compute-quality-latency trade-offs."}, {"front": "What is the key challenge in building any-to-any native multimodal models?", "back": "Unifying fundamentally different generation processes: autoregressive for text, diffusion for images, codec-based for audio, and spatiotemporal for video. Forcing all through one head produces mediocre results in some modalities."}, {"front": "How does a Thinker-Talker architecture work?", "back": "A thinker model processes all modalities and produces latent representations. A talker model generates output tokens conditioned on the thinker latents. This separation allows different architectures optimized for understanding versus generation."}, {"front": "What is discrete tokenization for multimodal models?", "back": "All modalities are converted to discrete tokens: images via VQ-VAE, audio via EnCodec, video via spatiotemporal VQ. A single autoregressive Transformer processes all token sequences, enabling unified next-token prediction."}, {"front": "Why are native multimodal models harder to train than modular ones?", "back": "They require diverse multimodal data at scale, careful curriculum scheduling across modalities, massive compute, and risk of catastrophic forgetting across modalities. They also lag specialized models on unimodal benchmarks."}, {"front": "How does early fusion differ from late fusion in multimodal architecture?", "back": "Early fusion concatenates tokens from all modalities at the input layer, allowing full cross-modal attention from the start. Late fusion processes modalities separately and fuses mid-way through the network."}]'></div>


## Sources

- Gemini 2.5 Pro Technical Report (Google DeepMind, 2025): *A Multimodal Model with 1M Context Window*
- Qwen3.5-Omni Technical Report (Alibaba, 2026): *Thinker-Talker Architecture for Any-to-Any Understanding*
- Chameleon (Meta, 2024): *Mixed-Modal Early Fusion Foundation Models*
- Baichuan Omni 1.5 (Baichuan Inc., 2025): *Efficient Native Multimodal Training*
- GPT-4o System Card (OpenAI, 2024-2025)
- MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark (2024)
- OmniBench: Towards The Future of Universal Omni-Modality AI (2025)

