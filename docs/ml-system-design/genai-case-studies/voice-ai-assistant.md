---
title: "Design a Voice AI Assistant"
tags:
  - genai
  - voice-ai
  - asr
  - tts
  - real-time
  - telephony
  - customer-service
last_reviewed: 2026-07
---

# Design a Voice AI Assistant

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Speech & Audio](../../genai/multimodal/speech-audio.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A voice AI assistant for customer service replaces the phone tree: you speak, it understands your words (ASR), figures out the right response via an LLM, and speaks back with a natural voice (TTS) — all in under 1 second. The hard engineering constraint is latency: ASR, LLM, and TTS each take time, and users get frustrated at any pause longer than a second. The system must pipeline these stages — starting TTS before the LLM has finished its full response — to feel conversational.

## Problem Statement

> **Interviewer prompt:** Design a real-time voice AI assistant for customer service that handles phone calls. The system must process streaming speech (ASR), generate intelligent responses via an LLM, and deliver natural-sounding speech (TTS) — all within a conversational turn-taking framework. Target <1 second end-to-end latency per turn, support mid-conversation function calling (e.g., look up order status), and handle 10K concurrent calls.

## Clarifying Questions to Ask

- **Telephony**: Is this PSTN/SIP-based (traditional phone), WebRTC (browser), or both? Must we integrate with an existing IVR or call center platform?
- **Interruptions**: Can the user interrupt the AI mid-sentence (barge-in)? How should the system handle overlapping speech?
- **Emotion**: Must the system detect caller emotion (frustration, confusion) and adapt its behavior?
- **Escalation**: When and how does the system hand off to a human agent? Seamless transfer with context?
- **Languages**: Monolingual or multilingual? If multilingual, is language auto-detected or selected by the caller?

## High-Level Architecture

```mermaid
graph TD
    A[Phone Call<br/>SIP / WebRTC] --> B[Media Server<br/>Twilio / FreeSWITCH]
    B --> C[Streaming ASR<br/>Deepgram / Whisper]
    C --> D[Partial Transcript]
    D --> E[Turn Detector<br/>VAD + Semantic]
    E -->|Turn complete| F[LLM Response<br/>Generator]
    F --> G[Function Calling<br/>Tool Execution]
    G -->|Tool result| F
    F -->|Final response| H[Streaming TTS<br/>ElevenLabs / XTTS]
    H --> I[Audio Stream<br/>to Caller]
    B --> I

    J[Emotion Detector] --> D
    J --> F

    K[Conversation State<br/>Manager]
    K --> F
    K --> L[CRM / Order DB]

    M[Escalation<br/>Manager]
    F --> M
    M -->|Transfer| N[Human Agent<br/>with Context]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **real-time multimodal conversational system** with three core ML components and a control layer:

1. **Automatic Speech Recognition (ASR)**: Streaming speech-to-text with partial results, optimized for low latency.
2. **Language Model (LLM)**: Response generation with function calling for real-time information retrieval.
3. **Text-to-Speech (TTS)**: Streaming speech synthesis with natural prosody and emotion.
4. **Turn management**: Voice Activity Detection (VAD) + semantic understanding to detect turn boundaries, including barge-in handling.

### Latency Budget

```text
Target: <1 second from user stops speaking to AI starts responding

User stops speaking
  → VAD detects silence: 200ms (configurable)
  → ASR finalizes transcript: 100ms
  → Turn detection + LLM first token: 300ms
  → TTS first audio chunk: 150ms
  → Network jitter buffer: 100ms
  → Total: ~850ms
```

### Evaluation Metrics

| Metric | Target |
|--------|--------|
| End-to-end latency (turn) | <1 sec (p50), <1.5 sec (p99) |
| ASR Word Error Rate (WER) | <8% |
| Task completion rate | >75% |
| Caller satisfaction (CSAT) | >4.0/5.0 |
| Escalation rate | <25% |
| Barge-in handling accuracy | >90% |
| Emotion detection accuracy | >80% |
| Concurrent calls | 10,000 |

## Step 2: Data

### Audio Pipeline

- **Input format**: 8kHz μ-law (PSTN) or 16kHz PCM (WebRTC). Resample to 16kHz PCM for ASR.
- **Codec**: G.711 for PSTN, Opus for WebRTC. Transcode at the media server.
- **Buffering**: 20ms audio frames. Accumulate until VAD detects speech onset, then stream to ASR.

### ASR Training / Fine-tuning Data

- **Base model**: Whisper Large-v3 or Deepgram Nova-2 (API). Fine-tune on domain-specific audio.
- **Domain adaptation**: 10K hours of customer service calls with transcripts. Include product names, account numbers, and domain jargon.
- **Noise robustness**: Augment training data with background noise (cafe, car, street) at varying SNRs.

### Conversation Training Data

- **Historical calls**: 100K+ transcribed customer service calls with resolution labels.
- **Intent taxonomy**: 50+ customer intents (order_status, return_request, billing_question, complaint, etc.).
- **Function call annotations**: 20K examples of (transcript, expected_tool_call, result) triples for fine-tuning the LLM's function calling.

### TTS Voice Data

- **Voice cloning**: 30 minutes of clean audio from a professional voice actor.
- **Base model**: ElevenLabs, Azure Neural TTS, or open-source XTTS-v2.
- **SSML support**: Control pauses, emphasis, pronunciation for domain-specific terms.

## Step 3: Model

### Streaming ASR

- **Model**: Deepgram Nova-2 (API, fastest) or Whisper Large-v3 (self-hosted, most accurate).
- **Streaming**: Use WebSocket-based streaming. ASR returns partial transcripts every 200ms as the user speaks.
- **Endpointing**: Detect end-of-turn via silence duration (>500ms of silence after speech → turn complete).
- **Latency**: ~100ms from final audio frame to finalized transcript.

### Turn Detection

- **VAD (Voice Activity Detection)**: Silero VAD or WebRTC VAD. Detects speech vs. silence in real-time.
- **Semantic turn detection**: The LLM predicts whether the user has finished their thought (vs. pausing mid-sentence). Uses the partial transcript + silence duration as input.
- **Barge-in**: If the user starts speaking while the AI is generating TTS, immediately stop TTS and switch to listening mode. Detect barge-in via VAD on the caller's audio stream.

### LLM Response Generator

- **Model**: GPT-4o-mini (API) or Llama-3-8B (self-hosted). Optimized for short, conversational responses.
- **Prompt template**:

```text
You are a helpful customer service voice assistant for {company_name}.
Keep responses concise (1-3 sentences). Speak naturally — avoid bullet points, lists, or markdown.
If you need to look up information, use the available tools.
If you cannot help, offer to transfer to a human agent.

Conversation so far:
{conversation_history}

Customer just said: {latest_transcript}
```

- **Streaming generation**: Start TTS as soon as the first sentence is complete. Don't wait for the full response.
- **Function calling**: Define tools for common actions:

```json
{
  "tools": [
    {"name": "lookup_order", "parameters": {"order_id": "string"}},
    {"name": "check_balance", "parameters": {"account_id": "string"}},
    {"name": "process_return", "parameters": {"order_id": "string", "reason": "string"}},
    {"name": "transfer_to_agent", "parameters": {"reason": "string"}}
  ]
}
```

### Streaming TTS

- **Model**: ElevenLabs (API, highest quality) or XTTS-v2 (self-hosted, lower cost).
- **Streaming**: Accept text chunks (sentence-by-sentence) and stream audio back. First audio chunk within 150ms of receiving text.
- **Prosody control**: Adjust speaking rate, pitch, and emphasis based on content (questions vs. statements) and detected emotion.
- **Latency**: ~150ms for first audio chunk, real-time streaming thereafter.

### Emotion Detection

- **Model**: Fine-tuned Wav2Vec2-base on emotional speech data. Classifies into: neutral, happy, frustrated, confused, angry.
- **Input**: 2-second audio windows from the caller's stream.
- **Output**: Emotion label + confidence. Fed to the LLM as context for tone adaptation.

## Step 4: Serving & Inference

### Call Flow

```text
Incoming call (10K concurrent, ~100 new calls/sec)
  → Media server accepts SIP/WebRTC connection: ~50ms
  → ASR streaming session created: ~20ms
  → Welcome message (pre-cached TTS): immediate
  → User speaks → streaming ASR → partial transcripts
  → VAD detects silence (500ms) → turn complete
  → LLM processes transcript + context: ~300ms (TTFT)
  → LLM streams response → TTS streams audio
  → Audio plays to caller in real-time
  → Repeat for each turn (avg 5 turns per call)
  → Call ends or escalates to human agent
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Concurrent calls | 10,000 |
| New calls per second | 100 |
| Average call duration | 3 minutes |
| Average turns per call | 5 |
| ASR instances | 50 (GPU, streaming) |
| LLM calls per second | ~500 (5 turns × 100 calls/sec) |
| TTS instances | 30 (GPU, streaming) |
| Media servers | 20 (CPU, handles SIP/WebRTC) |
| End-to-end latency (p50) | <1 sec |
| End-to-end latency (p99) | <1.5 sec |

### Infrastructure

- **Media server**: FreeSWITCH or Twilio (managed). Handles SIP registration, audio routing, codec transcoding.
- **ASR**: Deepgram API (managed) or self-hosted Whisper on A10G GPUs. Each GPU handles ~200 concurrent streams.
- **LLM**: vLLM on 4× A100 GPUs with continuous batching. Or API calls to GPT-4o-mini.
- **TTS**: ElevenLabs API or self-hosted XTTS-v2 on A10G GPUs. Each GPU handles ~300 concurrent streams.
- **State store**: Redis for call state + conversation history. TTL: 1 hour post-call.

!!! warning "Cost at Scale"
    At 10K concurrent calls with managed APIs (Deepgram + GPT-4o-mini + ElevenLabs), costs can exceed $50K/month. Self-hosting ASR and TTS on dedicated GPUs reduces this by 60–80%, but requires GPU infrastructure management.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **ASR accuracy**: 1K hours of test audio with reference transcripts. Measure WER overall and per-intent.
- **Response quality**: 500 conversation transcripts evaluated by humans. Score accuracy, helpfulness, naturalness.
- **Function calling**: 2K test cases with expected tool calls. Measure exact match and parameter accuracy.
- **TTS quality**: MOS (Mean Opinion Score) test with 100 listeners. Target: >4.0/5.0.

### Online Metrics

- **Task completion rate**: % of calls where the customer's issue is resolved without escalation.
- **CSAT**: Post-call survey (1-5 scale). Target: >4.0.
- **Average handle time**: Total call duration. Target: <3 minutes.
- **Escalation rate**: % of calls transferred to human agents. Target: <25%.
- **Barge-in success rate**: % of barge-in events handled correctly (AI stops speaking, listens).

### Continuous Improvement

- **Transcript mining**: Cluster failed calls (low CSAT, escalation). Identify common failure patterns.
- **ASR error analysis**: Track ASR errors by domain term. Add custom vocabulary for frequently misrecognized words.
- **Response tuning**: A/B test different prompt templates, response lengths, and tones.

## Step 6: Edge Cases & Scale

### Interruptions & Barge-in

- When the caller starts speaking while the AI is talking, immediately stop TTS playback and switch to listening.
- Flush the TTS buffer to avoid playing stale audio.
- If the interruption is brief (<500ms), treat it as a false positive and resume TTS.

### Background Noise & Accents

- ASR must handle background noise (street, car, cafe). Use noise-robust models and audio preprocessing (noise suppression via RNNoise).
- Accent diversity: Fine-tune ASR on diverse accent data. Track WER by accent and flag disparities.

### Network Latency & Jitter

- Audio jitter buffer: 50–100ms to smooth out network fluctuations.
- If network latency exceeds 300ms, degrade gracefully by increasing VAD silence threshold (allow longer pauses before assuming turn end).

### Multi-Language

- Auto-detect language from the first 5 seconds of speech using a language identification model.
- Switch ASR and TTS to the detected language. LLM handles multilingual via system prompt.

### Call Recording & Compliance

- Record all calls for quality assurance and compliance. Store recordings encrypted with 90-day retention.
- Disclose recording at the start of the call (pre-cached TTS message).
- PCI-DSS: If handling payment info, pause recording during credit card entry and use DTMF for secure input.

### Escalation to Human Agent

- Transfer triggers: customer explicitly requests human, AI fails 3 consecutive turns, detected frustration >0.8 confidence, policy requirement (e.g., legal dispute).
- Transfer flow: Warm transfer — AI briefs the human agent with conversation summary before connecting the caller.
- Context handoff: Pass full transcript, extracted entities, emotion trajectory, and attempted actions.

## Common Mistakes

1. **No streaming pipeline**: Processing the full audio before responding adds 2–5 seconds of latency. Always stream ASR → LLM → TTS.
2. **Ignoring barge-in**: If the AI keeps talking when the user tries to interrupt, the experience feels robotic. Implement barge-in detection from day one.
3. **Long AI responses**: Voice responses should be 1-3 sentences. Bullet points and long explanations don't work in audio.
4. **No domain vocabulary**: ASR will misrecognize product names, account numbers, and jargon. Add custom vocabulary and pronunciation guides.
5. **Synchronous tool calls**: Making the caller wait while the AI looks up order info adds latency. Stream the first part of the response while the tool call executes.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | 10K concurrent calls, <1s latency, voice AI for customer service |
| 3–7 min | Audio Pipeline | SIP/WebRTC → media server → streaming ASR → partial transcripts |
| 7–11 min | Turn Management | VAD, semantic turn detection, barge-in handling, silence thresholds |
| 11–15 min | LLM Response | Streaming generation, function calling, concise voice-optimized prompts |
| 15–19 min | TTS Delivery | Streaming synthesis, prosody control, emotion-aware tone |
| 19–23 min | Scale & Infrastructure | 10K concurrent calls, GPU allocation, API vs. self-hosted cost tradeoff |
| 23–27 min | Edge Cases | Barge-in, background noise, accents, network jitter, multi-language |
| 27–30 min | Evaluation & Escalation | Task completion, CSAT, warm transfer to human, continuous improvement |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the voice AI pipeline use streaming ASR that returns partial transcripts every 200ms rather than waiting for the user to finish speaking?", "options": ["Streaming ASR is cheaper than batch ASR", "Partial transcripts enable the LLM to begin processing intent before the turn is complete, reducing end-to-end latency toward the <1s target", "Streaming is required by the SIP protocol specification", "Partial transcripts improve ASR accuracy compared to full-utterance processing"], "correct": 1, "explanation": "In a latency-sensitive voice system, waiting for the full utterance before starting LLM processing would add hundreds of milliseconds. Streaming ASR provides partial transcripts in real-time, allowing downstream components (turn detection, intent classification) to begin work early. While the LLM typically waits for the finalized transcript to avoid processing incomplete sentences, the partial results enable semantic turn detection and faster overall pipeline throughput."}, {"question": "What is the purpose of semantic turn detection beyond simple Voice Activity Detection (VAD), and why is it needed?", "options": ["VAD cannot detect speech at all; semantic detection is the only way to know the user is speaking", "VAD only detects silence vs speech; semantic detection understands whether the user has finished their thought vs paused mid-sentence", "Semantic detection replaces VAD entirely for better accuracy", "VAD is too computationally expensive for real-time use"], "correct": 1, "explanation": "VAD detects whether audio contains speech or silence, but a silence gap does not necessarily mean the user has finished their turn — they may be pausing mid-sentence (\"I need to check my...\"). Semantic turn detection uses the partial transcript and silence duration to predict whether the thought is complete. This prevents the AI from prematurely responding during natural pauses, which would feel like constant interruption to the caller."}, {"question": "Why does the architecture recommend streaming the first sentence of the LLM response to TTS rather than waiting for the full response?", "options": ["TTS models cannot process more than one sentence at a time", "Starting TTS with the first sentence while the LLM generates the rest hides LLM latency behind audio playback, reducing perceived response time", "Full responses exceed the TTS model maximum input length", "Streaming is required for emotion detection to work"], "correct": 1, "explanation": "The LLM may take 300-500ms to generate a complete 2-3 sentence response. By sending the first sentence to TTS as soon as it is generated (~150ms after the LLM starts), the system begins playing audio to the caller while the remaining sentences are still being generated. This overlapping execution (LLM generation and TTS playback in parallel) reduces the perceived latency from user-stop-speaking to audio-starts-playing toward the <1s target."}, {"question": "What is a warm transfer in the context of escalating to a human agent, and why is it preferred over a cold transfer?", "options": ["Warm transfer connects immediately while cold transfer puts the caller on hold", "Warm transfer briefs the human agent with conversation summary and context before connecting the caller, avoiding the customer repeating themselves", "Warm transfer uses a higher quality audio codec", "Warm transfer is cheaper because it uses fewer compute resources"], "correct": 1, "explanation": "A warm transfer means the AI generates a summary of the conversation (issue, attempted solutions, extracted entities, emotion trajectory) and delivers it to the human agent before the caller is connected. This way the agent already understands the context and the customer does not need to repeat their issue. A cold transfer would just connect the caller without context, leading to a poor experience and longer handle time."}, {"question": "Why does the system recommend self-hosting ASR and TTS on dedicated GPUs rather than using managed APIs at 10K concurrent calls?", "options": ["Managed APIs do not support streaming", "At 10K concurrent calls, managed API costs can exceed $50K/month; self-hosting reduces costs by 60-80%", "Self-hosted models have lower latency than managed APIs", "Managed APIs cannot handle concurrent connections"], "correct": 1, "explanation": "At the scale of 10K concurrent calls with ~5 turns each, the volume of ASR transcription, LLM calls, and TTS synthesis is enormous. Per-minute API pricing from managed services (Deepgram, ElevenLabs) accumulates to over $50K/month. Self-hosting the same models on dedicated A10G GPUs eliminates per-call pricing and reduces costs by 60-80%, though it introduces the operational burden of GPU infrastructure management. The tradeoff favors self-hosting at this scale."}]'></div>

<div class="flashcard-deck" data-deck-id="voice-ai-assistant" data-cards='[{"front": "Why does the voice AI pipeline use streaming ASR with partial transcripts every 200ms?", "back": "Partial transcripts enable the LLM to begin processing intent before the turn is complete, reducing end-to-end latency toward the <1s target. Waiting for full utterance would add hundreds of milliseconds."}, {"front": "What is the purpose of semantic turn detection beyond simple VAD?", "back": "VAD only detects silence vs speech. Semantic turn detection uses the partial transcript and silence duration to predict whether the user has finished their thought vs paused mid-sentence, preventing premature responses."}, {"front": "How does the system handle barge-in when the user interrupts the AI?", "back": "When the caller starts speaking while AI is talking, immediately stop TTS playback, flush the TTS buffer, and switch to listening mode. Brief interruptions (<500ms) may be treated as false positives."}, {"front": "What is the end-to-end latency budget breakdown for a voice turn?", "back": "VAD detects silence (200ms), ASR finalizes transcript (100ms), LLM first token (300ms), TTS first audio chunk (150ms), network jitter buffer (100ms) = ~850ms total."}, {"front": "How does the system handle tool calls without adding latency for the caller?", "back": "Stream the first part of the response while the tool call executes asynchronously. The response acknowledges the action before waiting for the result."}, {"front": "What is the warm transfer flow when escalating to a human agent?", "back": "The AI briefs the human agent with a conversation summary before connecting the caller. Context includes full transcript, extracted entities, emotion trajectory, and attempted actions."}]'></div>

