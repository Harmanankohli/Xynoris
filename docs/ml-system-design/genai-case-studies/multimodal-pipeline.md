---
title: "Design a Multimodal Customer Support Pipeline"
tags:
  - genai
  - system-design
  - multimodal
  - customer-support
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Design a Multimodal Customer Support Pipeline

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Native Multimodal Models](../../genai/multimodal/native-multimodal-models.md)
    - [Any-to-Any Generation](../../genai/multimodal/any-to-any-generation.md)
    - [Voice AI Assistant](voice-ai-assistant.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A multimodal support pipeline lets a customer send a screenshot of a broken screen, a voice note saying "it keeps crashing," and a text question — all in one conversation. The system detects what type of input each message is, routes it to the right model (vision model for the screenshot, speech model for the audio, text model for the message), maintains the shared context, and replies in whatever modality makes most sense. The engineering challenge is keeping all those pipelines in sync within a 2-3 second response window.

## Problem Statement

> **Interviewer prompt:** Design a customer support system that handles text, images, audio, and video input. Customers can upload screenshots of errors, record voice descriptions of problems, share screen recordings, and type messages — all within a single conversation thread. The system must route each message to the appropriate processing pipeline, maintain context across modalities, and respond in the same modality the customer used. Target <2 second response time for text, <3 seconds for image, and near-real-time for voice/video. Handle 5,000 concurrent conversations.

## TL;DR

This is a multimodal routing system where the core design decision is **native multimodal vs. modular pipeline**. We choose a modular pipeline for independent scaling of each modality, with a unified cross-modal state manager to maintain conversation context. The hard parts are real-time audio/video processing, modality switching mid-conversation, and evaluation across different modalities with a shared scoring framework.

## Clarifying Questions to Ask

- **Modality priority**: Are all modalities equally important, or is text primary with image/audio/video as supplementary? Most support interactions start with text; images and audio are used when text isn't enough.
- **Real-time requirements**: Is audio/video processed synchronously (wait for response) or asynchronously (transcribe first, respond later)? Near-real-time voice needs streaming; async can batch.
- **Modality switching**: Can a customer start with text, then send an image, then switch to voice? The system must maintain context across modality switches.
- **Agent handoff**: Does the AI handle all modalities, or does it escalate to human agents for complex issues? In production, AI handles Tier 1; humans handle escalations.
- **Storage and compliance**: Must all interactions be recorded and searchable? Support systems typically require 90-day retention for quality assurance.

## High-Level Architecture

```mermaid
graph TD
    A[Customer Message] --> B{Modality Router}
    B -->|Text| C[Text Pipeline<br/>Intent + Sentiment + NER]
    B -->|Image| D[Image Pipeline<br/>OCR + Object Detection + Screenshot Analysis]
    B -->|Audio| E[Audio Pipeline<br/>ASR + Emotion + Speaker Diarization]
    B -->|Video| F[Video Pipeline<br/>Frame Extraction + Screen Recording Analysis]

    C --> G[Unified Context Builder]
    D --> G
    E --> G
    F --> G

    G --> H[LLM Reasoner<br/>Cross-Modal Context]
    H --> I{Response Modality Selector}

    I -->|Text| J[Text Response]
    I -->|Image| K[Image Generator<br/>Diagrams / Annotations]
    I -->|Audio| L[TTS Engine]
    I -->|Video| M[Video Assembler]

    N[Conversation State<br/>Manager] --> G
    O[Tool Executor<br/>Lookup / CRM / Ticket] --> H

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **multimodal intent resolution system** with routing, reasoning, and response generation:

1. **Modality routing**: Classify incoming message modality (or combination). Route to specialized processing pipeline.
2. **Per-modality processing**: Extract structured information from each modality — intent, entities, sentiment, visual context, spoken content.
3. **Cross-modal context fusion**: Maintain a unified conversation state that captures information from all modalities in chronological order.
4. **Response generation**: Generate a response in the appropriate modality, preserving context from previous turns in any modality.

### Native Multimodal vs. Modular Pipeline

| Approach | Pros | Cons |
|----------|------|------|
| **Native multimodal model** (GPT-4o, Gemini) | Single model, simpler architecture, emergent cross-modal reasoning | Expensive, harder to fine-tune per modality, vendor lock-in |
| **Modular pipeline** (specialized models per modality) | Independent scaling, cheaper per modality, easier to swap components | Complex orchestration, modality binding (losing cross-modal context) |
| **Hybrid** (modular routing + unified LLM) | Best of both — specialized extractors + cross-modal LLM reasoning | Two code paths, extra latency for orchestration |

**Our choice:** Hybrid. Specialized models for modality-specific extraction, a unified LLM for cross-modal reasoning, and modality-specific generators for response.

### Latency Budget

| Modality | Target | Breakdown |
|----------|--------|-----------|
| Text | <2s | Intent classification (100ms) + LLM reasoning (800ms) + generation (500ms) |
| Image | <3s | OCR/object detection (500ms) + LLM reasoning (1s) + generation (500ms) |
| Audio | <3s | ASR (500ms) + emotion (200ms) + LLM (1s) + TTS (500ms) |
| Video | <10s | Frame extraction (2s) + per-frame analysis (3s) + aggregation (1s) + LLM (2s) + response (1s) |

### Evaluation Metrics

| Metric | Target |
|--------|--------|
| Intent classification accuracy | >95% per modality |
| Cross-modal context retention | >90% (can the system reference an image from 5 turns ago?) |
| Response appropriateness (human eval) | >4.0/5.0 |
| Latency (p50, per modality) | Per budget above |
| Escalation rate | <20% |
| CSAT score | >4.0/5.0 |
| Modality routing accuracy | >99% |

## Step 2: Data

### Modality-Specific Training Data

| Modality | Data Type | Volume | Labels |
|----------|-----------|--------|--------|
| Text | Support transcripts | 1M conversations | Intent, sentiment, resolution status |
| Image | Screenshots of errors | 100K images | Error type, UI element bounding boxes, text regions |
| Audio | Voice support calls | 50K hours | Transcript, emotion, speaker labels |
| Video | Screen recordings | 10K recordings | Frame-level action labels, timestamps |

### Cross-Modal Training Data

- **Modality-switching conversations**: 20K conversations where customers switch modalities mid-conversation (e.g., text → image → text).
- **Multi-modal reference resolution**: 10K examples where one turn references content from a previous different-modality turn (e.g., "Look at the screenshot I sent earlier").
- **Response modality selection**: 50K examples labeled with which modality the response should use.

### Data Augmentation

- **Text**: Back-translation for multilingual support.
- **Image**: Synthetic error screenshots by injecting errors into UI mockups. Augment with varying resolutions, aspect ratios, and quality levels.
- **Audio**: Add background noise (cafe, street, car) at varying SNRs. Pitch shift for voice diversity.
- **Video**: Speed up/slow down, crop, add compression artifacts.

## Step 3: Model

### Modality Routing

- **Model**: Lightweight classifier (DistilBERT, 67M params). Classifies into: `text_only`, `image_only`, `audio_only`, `video_only`, `text_image`, `text_audio`.
- **Input**: Message metadata (MIME type, file size, content type) + 200-token text preview if available.
- **Output**: Modality tag + confidence. Low confidence (<0.9) routes to text-only as fallback.
- **Latency**: <20ms on CPU.

### Text Pipeline

- **Intent classification**: Fine-tuned BERT-base (110M) on 50 support intents. <50ms.
- **Sentiment**: DistilBERT sentiment classifier. <20ms.
- **NER**: Extract product names, account numbers, error codes. Custom spaCy model. <30ms.

### Image Pipeline

- **OCR**: TrOCR (base, 200M) or PaddleOCR for text extraction from screenshots. Handles multiple languages. <300ms on GPU.
- **Object detection**: YOLOv8 (medium) for detecting UI elements (buttons, error dialogs, fields). <100ms.
- **Screenshot classification**: Fine-tuned ViT (base) to classify screenshot type: `error_dialog`, `settings_page`, `confirmation_screen`, `loading_state`. <50ms.
- **Full pipeline**: <500ms total on a T4 GPU.

### Audio Pipeline

- **ASR**: Whisper Large-v3 or Deepgram Nova-2 (API). Streaming for real-time, batch for uploaded audio. WER target <8%.
- **Emotion detection**: Wav2Vec2-base fine-tuned on emotion (neutral, frustrated, angry, confused, happy). <100ms per 2s window.
- **Speaker diarization**: PyAnnote or RIVA for multi-speaker detection (customer vs. agent on recorded calls).
- **Full pipeline**: <500ms for 30s audio clip.

### Video Pipeline

- **Frame extraction**: Extract keyframes at 1 FPS (or scene-change detection with PySceneDetect). 60s video → 5–10 frames.
- **Frame analysis**: Run image pipeline (OCR + detection) on each keyframe.
- **Temporal aggregation**: Classify the video type: `screen_recording`, `physical_product_issue`, `how_to_guide`. Then aggregate frame-level insights.
- **Full pipeline**: <5s for 60s video.

### Unified LLM Reasoner

- **Model**: GPT-4o, Gemini 1.5 Pro, or Llama-3.2-90B (self-hosted). All support interleaved text + images.
- **Context construction**: Build a unified prompt that orders all content chronologically, regardless of modality:

```text
Conversation history:
[Turn 1 - Text] "I can't log into my account."
[Turn 2 - Image] [Screenshot: error dialog "Invalid session token"]
[Turn 3 - Audio] [Transcription: "I tried resetting my password but it still doesn't work"]
[Turn 4 - Text] "What should I do?"

Current query: [Text] Reply with step-by-step instructions.
```

- **Cross-modal reference resolution**: The model must be able to reference information across modalities. Prompt engineering tip: assign IDs to each modality turn and reference them explicitly.

### Response Modality Selector

- **Model**: Small classifier (DeBERTa-v3-base) on the LLM output + conversation context.
- **Decision logic**: Match customer's modality by default. Switch to text for complex multi-step instructions. Switch to image for annotated diagrams. Switch to audio for spoken reassurance.

### Response Generators

| Modality | Model | Latency |
|----------|-------|---------|
| Text | LLM (same as reasoner) | <500ms |
| Image | Stable Diffusion 3.5 + layout template | <2s |
| Audio | ElevenLabs or XTTS-v2 | <500ms (streaming) |
| Video | Pre-composed template + dynamic overlays | <5s |

## Step 4: Serving & Inference

### Request Flow

```text
Customer sends message + image (5K concurrent conversations)
  → Modality router: text_image (99.9% confidence): ~20ms
  → Parallel processing:
      Text pipeline: intent→password_reset, sentiment→frustrated, entities→[account_id]: ~100ms
      Image pipeline: OCR→"Invalid session token", detection→[error_dialog], type→error: ~400ms
  → Unified context builder: append to conversation state: ~10ms
  → LLM reasoner: cross-modal reasoning with 5-turn history: ~800ms (TTFT)
  → Response modality selector: choose text (complex instructions): ~20ms
  → Text response generation: ~400ms
  → Total: ~1.7s (within 2s budget)
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Concurrent conversations | 5,000 |
| Messages per conversation | 8 (avg) |
| Messages per second | ~400 (avg), ~800 (peak) |
| Modality distribution | 60% text, 25% text+image, 10% audio, 5% video |
| LLM calls per second | ~400 |
| Image pipeline calls per second | ~120 |
| ASR calls per second | ~40 |
| TTS calls per second | ~20 |

### Infrastructure

- **Text pipeline**: CPU serving (64 cores), BERT models on ONNX Runtime. 4 instances handle 800 QPS.
- **Image pipeline**: 4× T4 GPUs. Each handles 30 image pipeline calls/second. Total: 120 calls/second.
- **Audio pipeline**: 4× A10G GPUs for ASR (Whisper). Each handles 10 streams/second. Total: 40 streams/second.
- **LLM**: 8× A100 GPUs with vLLM (continuous batching). Each handles ~50 requests/second.
- **State store**: Redis Cluster (8 nodes) for conversation state. TTL: 24 hours. ~2GB per hour of active conversations.

### Routing Strategy: Unified vs. Specialized Processing

| Strategy | When to Use | Trade-off |
|----------|-------------|-----------|
| Unified (one model for all) | Small scale, simple use cases | Expensive per call, hard to optimize |
| Specialized per modality + LLM | Scale, diverse modalities, cost-sensitive | Complex orchestration, but each component is optimized |

At 400 QPS, a unified model (GPT-4o) would cost ~$3,000/day in API fees. The modular pipeline with self-hosted specialized models costs ~$500/day in GPU compute — a 6× savings.

## Step 5: Edge Cases

### Modality Switching Mid-Conversation

The hardest edge case. Customer starts with text, then sends an image, then records audio.

**Solution:** The Conversation State Manager stores every turn with its modality and extracted content. The unified prompt includes all turns in chronological order with modality tags. The LLM reasoner must reference "the screenshot you sent" or "as you mentioned in your voice message" correctly.

**Testing:** Build a synthetic evaluation set of 1,000 conversations with modality switches. Measure cross-modal reference accuracy.

### Audio/Video Real-Time Constraints

Audio and video have tighter latency requirements than text. Solutions:

- **Streaming ASR**: Send partial transcripts every 200ms. The LLM can start reasoning before the customer finishes speaking.
- **Pre-emptive processing**: For video, start frame extraction and analysis while the customer is still recording.
- **TTS streaming**: Start speaking the first sentence while generating the second. Streaming TTS achieves 150ms time-to-first-audio.

### Multi-Modal in One Message

Customer sends "Look at this [image]" in a single message. The modality router must detect this as `text_image` (dual modality).

**Solution:** The router checks for file attachments + text. If both exist, route to the combined pipeline. The unified context builder interleaves all content from a single turn.

### Low-Quality Images

Customer takes a photo of their screen with a phone camera — blurry, angled, poor lighting.

**Solution:** Image preprocessing pipeline: auto-rotate, denoise, enhance contrast, super-resolution (Real-ESRGAN) for text regions. If OCR confidence < 0.8, request a clearer image.

### Evaluation Across Modalities

How do you evaluate a system that handles text, images, audio, and video? A single accuracy metric doesn't capture modality-specific quality.

**Evaluation framework:**

1. **Per-modality metrics**: Intent accuracy (text), OCR accuracy (image), WER (audio), action recognition (video).
2. **Cross-modal metrics**: Can the system answer a question about an image from 5 turns ago? Can it reference audio content in a text response?
3. **End-to-end metrics**: Task completion rate, CSAT, escalation rate — measured per modality path.
4. **Human evaluation**: Sample 100 conversations per day, scored on: correctness, modality appropriateness, naturalness, efficiency.

## Common Mistakes

1. **Unified model for everything**: One model for all modalities seems simpler but is expensive and hard to optimize per modality. Start modular, unify only at the reasoning layer.
2. **Ignoring modality routing errors**: A misrouted message (text → image pipeline) wastes compute and confuses the system. Always include a fallback path.
3. **No cross-modal context**: If each modality pipeline has its own state, the system can't reference "the screenshot you sent earlier" from the text turn. Build a unified conversation state.
4. **Poor handling of low-quality media**: Real-world images are blurry, audio is noisy, video is shaky. Build preprocessing and confidence thresholds.
5. **Synchronous video processing**: Waiting for the full video to process before responding adds 5–10s latency. Stream frames and respond as soon as enough context is available.
6. **No modality-specific evaluation**: Text accuracy doesn't measure image OCR quality. Build a multi-axis evaluation framework from day one.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | 5K concurrent conversations, text/image/audio/video, <2–3s latency |
| 3–7 min | Modality Routing | Classifier, fallback paths, combined modality detection |
| 7–11 min | Per-Modality Processing | Text (intent/NER), image (OCR/detection), audio (ASR/emotion), video (frames/aggregation) |
| 11–15 min | Cross-Modal Context | Unified conversation state, chronological interleaving, reference resolution |
| 15–19 min | Response Generation | Modality selection, text/image/audio/video generators, streaming TTS |
| 19–23 min | Scale & Cost | 400 QPS, modular vs unified economics, self-hosted vs API |
| 23–27 min | Edge Cases | Modality switching, real-time audio/video, low-quality media, cross-modal evaluation |
| 27–30 min | Evaluation | Per-modality metrics, cross-modal recall, human eval, CSAT |

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Clear justification for modular vs. native multimodal based on scale and cost
    - Deep understanding of modality routing and fallback paths
    - Unified conversation state design — how to maintain context across arbitrary modality switches
    - Realistic latency budgets and cost estimates for each modality
    - Awareness that evaluation must be multi-axis, not a single metric

**Common question phrasings:**

- "Design a customer support system that handles text, images, audio, and video."
- "How do you maintain context when a customer switches from text to image to audio?"
- "Compare native multimodal models vs modular pipelines for customer support."
- "How would you evaluate a multimodal customer support system?"

## Connections

- **Prerequisite:** [Native Multimodal Models](../../genai/multimodal/native-multimodal-models.md) — understanding what unified models offer
- **Related:** [Any-to-Any Generation](../../genai/multimodal/any-to-any-generation.md) — generating responses across modalities
- **Related:** [Voice AI Assistant](voice-ai-assistant.md) — real-time audio pipeline specifics
- **Next:** [RAG Enterprise Search](rag-enterprise-search.md) — text-based retrieval patterns

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary advantage of a modular multimodal pipeline over a native multimodal model at scale?", "options": ["Modular pipelines are simpler to implement", "Specialized models per modality are cheaper and independently scalable, achieving ~6x cost savings at 400 QPS", "Native models don&#39;&#39;t support images", "Modular pipelines have lower latency"], "correct": 1, "explanation": "At scale, a unified model like GPT-4o costs ~$3K/day in API fees, while self-hosted specialized models (BERT + YOLOv8 + Whisper + Mistral) cost ~$500/day. Each component can also be independently scaled, swapped, and optimized without affecting other modalities."}, {"question": "How does the system maintain context when a customer switches from text to image to audio mid-conversation?", "options": ["Each modality pipeline stores its own separate state", "A unified Conversation State Manager stores every turn chronologically with modality tags, and the LLM reasoner references all turns regardless of modality", "Context is reset on each modality switch", "Only the most recent turn is stored"], "correct": 1, "explanation": "The unified conversation state stores every turn with its modality tag and extracted content in chronological order. The LLM prompt includes all turns with explicit modality markers. This enables cross-modal reference resolution — answering questions about a screenshot from 5 turns ago or referencing something said in an audio message."}, {"question": "What is the role of the Response Modality Selector?", "options": ["It determines which customer support agent should handle the response", "It classifies the LLM output to determine which modality the response should use, defaulting to matching the customer&#39;&#39;s modality but switching to text for complex instructions", "It selects which GPU to use for generation", "It filters inappropriate responses"], "correct": 1, "explanation": "The selector matches the customer&#39;&#39;s modality by default for consistency, but switches to text when the response contains complex multi-step instructions that are better read than spoken, or to image when annotated diagrams would be more helpful."}, {"question": "Why is video the most challenging modality for latency?", "options": ["Video files are always too large to process", "Video requires frame extraction (2s), per-frame analysis (3s), temporal aggregation (1s), and LLM reasoning (2s) — totaling ~8-10s even with optimization", "Video cannot be processed by LLMs", "Video requires human review"], "correct": 1, "explanation": "Video processing involves multiple sequential steps: extracting keyframes at 1 FPS, running OCR/detection on each frame, aggregating frame-level insights temporally, then feeding to the LLM. This pipeline with streaming and parallelism still takes 5-10s for a 60s video."}, {"question": "What happens when the modality router has low confidence (<0.9) about the modality?", "options": ["The message is rejected", "It routes to text-only as a safe fallback, since text processing is the cheapest and most reliable modality", "It escalates to a human agent", "It randomly selects a modality pipeline"], "correct": 1, "explanation": "Text-only is the safe fallback because text processing is the cheapest, most reliable, and most understood modality. The customer can always clarify by providing additional context. This avoids costly misrouting errors where an image pipeline tries to process a text-only message."}]' />

<div class="flashcard-deck" data-deck-id="multimodal-pipeline" data-cards='[{"front": "What is the primary advantage of a modular multimodal pipeline over a native multimodal model at scale?", "back": "Specialized models per modality are cheaper and independently scalable, achieving approximately 6x cost savings at 400 QPS ($500/day vs $3,000/day for GPT-4o)."}, {"front": "How does the system maintain context when a customer switches modalities mid-conversation?", "back": "A unified Conversation State Manager stores every turn chronologically with modality tags. The LLM prompt includes all turns with explicit modality markers for cross-modal reference resolution."}, {"front": "What is the role of the Response Modality Selector?", "back": "It classifies the LLM output to determine which modality the response should use, defaulting to matching the customer's modality but switching to text for complex multi-step instructions."}, {"front": "What is the latency budget for each modality in the pipeline?", "back": "Text <2s, Image <3s, Audio <3s, Video <10s. Each modality's budget breaks down into specialized processing stages with specific latency allocations."}, {"front": "How does the system handle low-quality images like blurry phone photos?", "back": "An image preprocessing pipeline auto-rotates, denoises, enhances contrast, and applies super-resolution (Real-ESRGAN) for text regions. If OCR confidence < 0.8, a clearer image is requested."}, {"front": "What are the four axes of the multimodal evaluation framework?", "back": "Per-modality metrics (intent accuracy, OCR accuracy, WER, action recognition), cross-modal metrics (can the system reference content from 5 turns ago), end-to-end metrics (task completion, CSAT), and human evaluation."}]'></div>


## Sources

- [Native Multimodal Models](../../genai/multimodal/native-multimodal-models.md)
- [Any-to-Any Generation](../../genai/multimodal/any-to-any-generation.md)
- [Voice AI Assistant](voice-ai-assistant.md)
- [GPT-4o Technical Report](https://openai.com/index/hello-gpt-4o/)
- [Gemini 1.5 Technical Report (Google, 2024)](https://arxiv.org/abs/2403.05530)
- [Whisper: Robust Speech Recognition (Radford et al.)](https://arxiv.org/abs/2212.04356)
