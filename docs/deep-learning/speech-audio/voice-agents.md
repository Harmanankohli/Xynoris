---
title: "Voice Agents"
tags:
  - speech-audio
  - agentic-systems
  - "difficulty: advanced"
  - "company: openai"
  - "company: google"
last_reviewed: 2026-07
---

# Voice Agents

## TL;DR

Voice agents chain **Voice Activity Detection (VAD)** → **ASR** → **LLM** → **TTS** into a real-time speech-to-speech pipeline. The hard constraint is **latency**: users perceive >500ms round-trip as unnatural. Each component must stream — start TTS on the first LLM token, don't wait for the full response. **Turn-taking** is the unsolved design problem: when do you decide the user has finished speaking? Too early (barge-in fails) or too late (uncomfortable silence). Modern voice agents (GPT-4o, Gemini 2.0) move from cascade to **native speech-to-speech** — a single model handles audio in, audio out, with emotion, interruption, and prosody.

## Intuition

A voice agent is like a walkie-talkie conversation where both people are impatient. You need to know exactly when the other person stops talking (VAD + turn-taking), understand what they said (ASR), think of a reply (LLM), and say it back (TTS) — all while the other person might interrupt you. The cascade architecture is like having four people in a bucket brigade passing buckets; each hand-off adds latency. A native speech-to-speech model is like one person who can listen and talk without passing notes.

```mermaid
flowchart LR
    MIC[Microphone] --> VAD[Voice Activity Detection\n~50ms]
    VAD -->|speech chunk| ASR[Streaming ASR\nRNN-T / Chunked Whisper\n~200ms]
    ASR -->|text prefix| LLM[LLM\nStreaming Generation\n~200ms TTFT]
    LLM -->|first token| TTS[Streaming TTS\nHiFi-GAN\n~100ms first chunk]
    TTS --> SPK[Speaker Output\n<500ms total]
    VAD -.->|silence detected| LLM
    LLM -.->|barge-in cancel| ASR

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Deep Dives

### Voice Activity Detection (VAD)

VAD determines whether someone is speaking. It's the cheapest component (50ms budget) but drives the entire pipeline:

**Energy-based VAD:** Simple threshold on signal energy. Fails in noisy environments.

$$E(t) = \sum_{n=t}^{t+N} x[n]^2, \quad \text{VAD}(t) = \begin{cases} \text{speech}, & E(t) > \theta \\ \text{silence}, & \text{otherwise} \end{cases}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Audio is a stream of numbers that wiggle up and down — big wiggles mean loud sound, tiny
    wiggles mean silence. Energy-based VAD sums up the squared wiggles in a short window of N
    samples. Squaring makes the number always positive and amplifies big wiggles over small ones.
    If the total is above a threshold θ, declare "someone is speaking." Below θ, declare
    "silence." It's the simplest possible approach — works fine in a quiet room, breaks down
    when a fan or TV is running because background noise also has energy. Neural VAD (like
    Silero) learns to distinguish speech energy patterns from noise patterns.

Read this as: sum the squared samples in a window. If the energy is above a threshold, label it as speech.

**ML-based VAD (Silero, WebRTC):** A small DNN (often a GRU) trained on labeled speech/non-speech data. Robust to noise, learns to distinguish speech from music, coughs, and door slams.

**Key design decisions:**
- Hangover time: how long to stay in "speech" mode after energy drops (typically 200-500ms). Prevents clipping between words.
- Threshold: sensitive vs. specific trade-off. Too sensitive → false accepts (noise triggers ASR). Too specific → false rejects (user speech is cut off).

### Turn-Taking and Endpointing

When does the user finish speaking? Three approaches:

- **Silence-based:** After N milliseconds of VAD silence (typically 500-800ms), assume turn is complete. Simple but feels unnatural — humans pause for 200ms between sentences.
- **Endpoint detection:** Train a model to predict turn-end from prosodic features (pitch drop, phrase-final lengthening). More accurate but complex.
- **Semantic endpointing:** Use the partial ASR output — if the transcript looks complete ("I want to book a flight to..."), start generating. Risky: ASR errors or incomplete clauses trigger early responses.

**Barge-in:** The user interrupts the agent. The system must:
1. Detect speech during TTS output
2. Stop TTS immediately
3. Start listening to the interruption
4. (Optionally) decide whether to continue the interrupted response or start fresh

### Streaming Architecture

Each component streams partial results:

**Streaming ASR (RNN-T):**
- Outputs words as they are spoken, not after the utterance ends
- Prediction network conditions on previous words for language modeling
- State can be cached between chunks — no re-encoding

**Streaming LLM:**
- Speculative decoding reduces TTFT (time-to-first-token)
- Prefix caching: if the user query is similar to a previous one, skip recomputation
- Start TTS on the first response token, not the full response

**Streaming TTS:**
- Generate audio chunks as tokens arrive from the LLM
- Low-latency vocoders (HiFi-GAN) can generate 10ms chunks with ~5ms computation
- Adjust speaking rate to buy thinking time (filled pauses, "um" insertion)

### Latency Budget


This equation gives the formal version of the idea in Latency Budget.

$$L_{\text{total}} = L_{\text{VAD}} + L_{\text{TTS}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    A voice agent is a pipeline with four stages, each introducing delay. VAD must decide you've
    stopped speaking before ASR can transcribe. ASR must finish before the LLM can respond. The
    LLM must generate at least a few tokens before TTS can start speaking. The total latency is
    the sum of these waits. In practice you stream: ASR pushes partial text to the LLM as it
    transcribes; the LLM pushes first tokens to TTS as they generate; TTS starts playing the
    first audio chunk before it finishes synthesizing. This cuts perceived latency from 2-3
    seconds (batch pipeline) to under 500ms (streaming), because users hear the first word much
    sooner even if the full answer isn't ready.

Earliest usable response: LLM first-token + TTS first-chunk. Target: <500ms total perceived latency.

| Component | Latency | Optimization |
|-----------|---------|-------------|
| VAD | 20-50ms | Tiny DNN, frame-level processing |
| ASR | 100-200ms | Streaming RNN-T, beam search pruning |
| LLM | 100-300ms TTFT | Speculative decoding, KV cache |
| TTS | 50-100ms first chunk | Pre-warm vocoder, generate while LLM runs |

**Trade-off: Quality vs. Latency.** A larger ASR model (Whisper large) gives lower WER but adds 500ms. Use a distilled model (Distil-Whisper) for streaming, fall back to large for post-hoc refinement.

### Native Speech-to-Speech (GPT-4o, Gemini 2.0)

The cascade architecture has fundamental limits: each component is independently optimized, errors propagate (ASR error → wrong LLM input → wrong TTS output), and prosody/emotion from the user's voice is lost (ASR discards tone, pitch, emotion).

Native speech-to-speech models process audio tokens directly:

$$P(y_{\text{audio}} \mid x_{\text{audio}}) = \prod_{t=1}^{T} P(\text{token}_t \mid \text{token}_{<t}, x_{\text{audio}})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Traditional voice assistants convert speech → text → LLM → text → speech (4 steps, lots
    of latency, losing emotion at every conversion). Native speech-to-speech models skip the
    text entirely: they tokenize your audio using a neural codec (like EnCodec, which compresses
    audio into discrete tokens the way BPE compresses text), then autoregressively predict the
    next audio token given all previous tokens plus your input audio. The probability product
    just says "generate each audio token one at a time, conditioning on context." The payoff:
    the model hears and preserves your laughing tone, your urgency, your hesitation — and
    responds with matching emotional audio, without losing those signals in a text bottleneck.

In plain terms: the model receives audio tokens (from a neural codec like EnCodec), and generates audio tokens autoregressively. No intermediate text step. This preserves emotion, tone, and speaking rate — the model can laugh, whisper, or speed up.

**Architecture:**

```mermaid
flowchart TD
    AUDIO_IN[Audio Input] --> ENC[Audio Encoder\nEnCodec / Whisper]
    ENC --> AUDIO_TOK[Audio Tokens\n~75Hz]
    AUDIO_TOK --> LLM[Transformer\nMultimodal]
    LLM --> TEXT_OUT[Text Output]
    LLM --> AUDIO_DEC[Audio Decoder\nEnCodec Decoder / HiFi-GAN]
    AUDIO_DEC --> AUDIO_OUT[Audio Output]
    TEXT[Text Input] --> LLM

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Challenges:**
- Expensive: processing audio tokens at 75Hz × 8 quantizers = 600 tokens/second
- Training data: requires paired audio-audio data (question in audio, answer in audio)
- Evaluation: no clear metric like WER for speech-to-speech quality

## Code Implementation

### Silero VAD

```python
import torch
import torchaudio

# Load Silero VAD model (tiny, ~1.8M parameters)
model, utils = torch.hub.load(repo_or_dir="snakers4/silero-vad", model="silero_vad")
(get_speech_ts, _, _, _, _) = utils

# Process audio file
waveform, sr = torchaudio.load("conversation.wav")
if sr != 16000:
    waveform = torchaudio.functional.resample(waveform, sr, 16000)

# Get speech timestamps
speech_timestamps = get_speech_ts(waveform, model, sampling_rate=16000)
for ts in speech_timestamps:
    print(f"Speech: {ts['start'] / 16000:.2f}s - {ts['end'] / 16000:.2f}s")
```

### Real-Time Voice Pipeline (Mock)

```python
import queue
import threading
import time
import whisper
import torchaudio
from TTS.api import TTS

class VoiceAgent:
    def __init__(self):
        self.vad_model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
        self.asr_model = whisper.load_model("distil-medium.en")
        self.tts = TTS("tts_models/en/ljspeech/vits")
        self.audio_queue = queue.Queue()
        self.running = True

    def vad_loop(self, audio_stream):
        """Simulate VAD — in production, read from microphone."""
        while self.running:
            chunk = audio_stream.read(1600)  # 100ms at 16kHz
            speech_prob = self.vad_model(torch.from_numpy(chunk), 16000).item()
            if speech_prob > 0.5:
                self.audio_queue.put(chunk)

    def asr_loop(self):
        """Process speech chunks as they arrive."""
        audio_buffer = []
        while self.running:
            if not self.audio_queue.empty():
                audio_buffer.append(self.audio_queue.get())
            time.sleep(0.01)

            # After 500ms of silence, transcribe
            if audio_buffer and self.audio_queue.empty() \
                    and len(audio_buffer) * 0.1 > 0.5:
                full_audio = np.concatenate(audio_buffer)
                result = self.asr_model.transcribe(full_audio)
                user_text = result["text"]
                print(f"User: {user_text}")

                # Generate response (in production: LLM call)
                response_text = f"I heard you say: {user_text}"
                print(f"Agent: {response_text}")

                # TTS
                self.tts.tts_to_file(text=response_text, file_path="response.wav")
                audio_buffer = []

    def run(self, audio_stream):
        vad_thread = threading.Thread(target=self.vad_loop, args=(audio_stream,))
        asr_thread = threading.Thread(target=self.asr_loop)
        vad_thread.start()
        asr_thread.start()
```

### Barge-In Detection

```python
class BargeInDetector:
    def __init__(self, threshold=0.5, hangover_ms=200):
        self.threshold = threshold
        self.hangover_samples = int(16000 * hangover_ms / 1000)
        self.silence_counter = 0
        self.agent_speaking = False

    def process_chunk(self, audio_chunk):
        if not self.agent_speaking:
            return False

        energy = np.sum(audio_chunk ** 2) / len(audio_chunk)
        if energy > self.threshold:
            self.silence_counter = 0
            return True  # User interrupted
        else:
            self.silence_counter += len(audio_chunk)
            if self.silence_counter > self.hangover_samples:
                return False
            return False

    def start_agent_speech(self):
        self.agent_speaking = True
        self.silence_counter = 0

    def stop_agent_speech(self):
        self.agent_speaking = False
```

## Interview Angle

- **"Design a real-time voice agent pipeline with <500ms latency."** — Chain: VAD (Silero, 50ms) → Streaming RNN-T ASR (100ms first-word) → Streaming LLM with speculative decoding (200ms TTFT) → HiFi-GAN TTS (50ms first chunk). Pipeline parallelism: start TTS on first LLM token, overlap VAD with ASR, cache encoder states between chunks.
- **"How does turn-taking work in voice agents?"** — Silence-based: 500-800ms of VAD silence triggers endpoint. Semantic: partial ASR transcript signals completion. Prosodic: pitch drop and phrase-final lengthening indicate turn-end. The optimal system combines all three with a learned decision model.
- **"What happens when the user interrupts the agent?"** — Barge-in: VAD detects speech during TTS output, stops TTS immediately, re-encodes interruption as ASR input, and the dialogue system decides whether to continue the interrupted response or start fresh. The interruption transcript is prepended to the dialogue context.
- **"Compare cascade vs. native speech-to-speech."** — Cascade: proven, modular, easier to debug, each component can be swapped. Errors propagate: ASR drop → wrong LLM input. Loses prosody and emotion. Native: preserves tone and emotion, no error propagation, but expensive to train, hard to evaluate, and opaque.
- **"What metrics matter for voice agents?"** — End-to-end latency (P50 and P95), interruption accuracy, turn-taking sensitivity (false accepts vs. false rejects), ASR WER on the voice agent's audio distribution, and user satisfaction (CSAT) — the most important and hardest to measure.
- **"How do you handle background noise in voice agents?"** — Noise suppression frontend (RNNoise, DTLN), robust VAD (ML-based, not energy-based), multi-channel ASR with beamforming if multiple mics, and training augmentation: add noise at inference time to match the deployment environment.
- **"What's the role of VAD in the pipeline cost?"** — VAD is the cheapest component (~1% of compute) but the most strategically important. Every false accept adds unnecessary ASR cost. Every false reject loses user input. Optimize VAD for your specific noise profile.
- **"How would you evaluate a voice agent in production?"** — A/B testing with holdout metrics: task completion rate, average conversation turns, first-call resolution, and CSAT. Monitor component-level metrics (ASR WER, TTFT, TTS DMOS) for debugging but optimize for the overall user experience.

## Common Mistakes

- **Ignoring the acoustic environment.** A voice agent tuned on clean office audio fails in a car, restaurant, or factory. Test on your actual deployment conditions, with your actual microphones.
- **Designing for silence-based turn-taking only.** Humans pause for 200-500ms naturally. A 700ms silence detector adds an unnatural delay. Use adaptive thresholds based on the user's speaking rate.
- **Not handling partial ASR output.** Streaming ASR produces partial transcripts that end mid-sentence or mid-word. The LLM must handle incomplete input gracefully.
- **Treating each pipeline component independently.** VAD false accept → ASR cost. ASR error → LLM hallucination. LLM verbosity → TTS delay. Optimize across components, not within them.
- **Synchronizing pipeline stages naively.** If you wait for each component to finish before starting the next, latency adds up linearly. Pipeline parallelism: start TTS on the first LLM token, stream ASR output to LLM as it arrives.

## Connections

- **→ [Speech Recognition](../speech-audio/speech-recognition.md):** Streaming ASR (RNN-T, chunked Whisper) is the first major stage.
- **→ [Text-to-Speech](../speech-audio/text-to-speech.md):** Low-latency neural vocoders (HiFi-GAN) enable streaming speech output.
- **→ [Audio Fundamentals](../speech-audio/audio-fundamentals.md):** VAD and noise suppression start with basic signal processing.
- **→ [Audio Language Models](../speech-audio/audio-language-models.md):** Native speech-to-speech models replace the entire cascade with audio tokens.
- **→ [Speaker Recognition](../speech-audio/speaker-recognition.md):** Voice agents can use speaker recognition for personalization ("Hey Siri, who am I?").
- **→ [Multimodal Speech & Audio](../../genai/multimodal/speech-audio.md):** The overview covers the latency budget and real-time pipeline diagram.

## References

- [Silero VAD: Pre-trained Enterprise-grade Voice Activity Detector](https://github.com/snakers4/silero-vad) — Lightweight, production-ready VAD
- [OpenAI, GPT-4o System Card (2024)](https://openai.com/index/gpt-4o-system-card/) — Native speech-to-speech system
- [Radford et al., Robust Speech Recognition via Large-Scale Weak Supervision (Whisper, 2023)](https://cdn.openai.com/papers/whisper.pdf) — ASR component
- [Wang et al., Voice Activity Detection in the Wild via Weak Supervision (2023)](https://arxiv.org/abs/2305.16295) — ML-based VAD

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What is the target total latency for a real-time voice agent pipeline?",
    "options": [
      "Under 2 seconds — acceptable for most use cases",
      "Under 500ms — below this threshold, conversations feel natural and responsive",
      "Under 100ms — must be imperceptible like wired audio",
      "Under 1 second — the boundary between \"real-time\" and \"slow\""
    ],
    "correct": 1,
    "explanation": "The target is under 500ms end-to-end perceived latency. Research shows humans begin to notice conversational delay above ~500ms. Each component contributes: VAD (~50ms), ASR (100-200ms), LLM (100-300ms TTFT), TTS (50-100ms). Pipeline parallelism is essential."
  },
  {
    "question": "What is barge-in in the context of voice agents?",
    "options": [
      "The agent&#39;s ability to talk over background noise",
      "The user interrupting the agent while it is speaking, requiring immediate TTS stop and re-listening",
      "The method of merging multiple microphone inputs into one signal",
      "A data augmentation technique where noise is added to training audio"
    ],
    "correct": 1,
    "explanation": "Barge-in is the user interrupting. The system must detect speech during TTS output (via VAD), stop TTS immediately, encode the interruption, and decide whether to continue the interrupted response or restart. It&#39;s a critical UX feature — without it, users feel ignored."
  },
  {
    "question": "Why does error propagation hurt cascade voice agents more than native speech-to-speech models?",
    "options": [
      "Cascade models have more parameters, making errors more likely",
      "Each component in a cascade is independently optimized — an ASR error misleads the LLM, which misleads the TTS, cascading the mistake through the pipeline",
      "Cascade models run on separate devices, introducing network errors",
      "Error propagation only affects turn-taking, not transcription quality"
    ],
    "correct": 1,
    "explanation": "In a cascade, errors compound: if ASR mishears \"I&#39;m feeling great\" as \"I&#39;m feeling eight,\" the LLM generates nonsense, and TTS speaks it. Native speech-to-speech models learn end-to-end from audio to audio, avoiding intermediate text representation that discards prosody and introduces transcription errors."
  },
  {
    "question": "What is the \"hangover time\" in VAD?",
    "options": [
      "The time after speech ends before the VAD switches back to silence, preventing mid-word pauses from cutting off speech",
      "The delay between audio capture and VAD processing",
      "The minimum duration of silence required before the VAD activates",
      "The computational overhead of running an ML-based VAD"
    ],
    "correct": 0,
    "explanation": "Hangover time (typically 200-500ms) keeps the VAD in &#39;speech&#39; mode after energy drops below threshold. Without it, natural pauses between words or syllables would be misclassified as silence, causing the ASR to reset mid-utterance."
  },
  {
    "question": "How does native speech-to-speech (GPT-4o, Gemini 2.0) differ architecturally from cascade voice agents?",
    "options": [
      "Native models replace ASR with direct waveform processing, skipping the encoder step",
      "Native models process audio tokens from a neural codec directly, without an intermediate text representation, preserving emotion, tone, and prosody",
      "Native models use a larger ASR model combined with a smaller LLM for faster inference",
      "Native models rely on text internally but add prosody prediction as a separate head"
    ],
    "correct": 1,
    "explanation": "Native speech-to-speech models encode audio into discrete tokens (via EnCodec), process them with a multimodal Transformer, and decode back to audio. No intermediate text step means tone, emotion, speaking rate, and background sounds are preserved — the model can laugh, whisper, or sing naturally."
  }
]'></div>

