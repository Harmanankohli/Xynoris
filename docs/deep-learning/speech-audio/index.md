---
title: "Speech & Audio"
tags:
  - speech-audio
  - deep-learning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Speech & Audio

## TL;DR

Speech AI has three pillars: recognizing speech (ASR), generating speech (TTS), and modeling speech natively (Audio LMs). Each transformed from multi-stage pipelines to end-to-end neural models over the last decade. **Whisper** dominates ASR with a 680K-hour-trained encoder-decoder. **VITS** produces natural waveform output via variational inference and adversarial training. **EnCodec** compresses audio into discrete tokens at 75Hz, enabling LLM-style generation. The frontier is real-time streaming speech-to-speech — chaining VAD → ASR → LLM → TTS under a 500ms latency budget.

## Section Map

This section covers the complete speech and audio deep learning stack, from signal processing fundamentals to production voice agents.

---

### [Audio Fundamentals](audio-fundamentals.md)

Waveforms, sampling theory, the Fourier Transform, spectrograms, mel-frequency features, and every audio representation you'll encounter in speech ML. Start here if you don't know the difference between sample rate and bit depth, or why 80-band log-Mel spectrograms are the universal input format.

### [Speech Recognition](speech-recognition.md)

How machines transcribe speech to text. Covers CTC (Connectionist Temporal Classification), encoder-decoder attention models (Whisper), RNN-Transducers, and end-to-end ASR. Includes streaming vs. offline trade-offs and WER analysis.

### [Text-to-Speech](text-to-speech.md)

Teaching machines to speak. From concatenative synthesis (1980s) to neural models: Tacotron 2, FastSpeech, VITS, and neural vocoders (HiFi-GAN, WaveGlow). Voice cloning, prosody control, and the zero-shot vs. fine-tuning trade-off.

### [Voice Agents](voice-agents.md)

Production voice assistant pipelines. Voice Activity Detection (VAD), turn-taking algorithms, streaming ASR-LLM-TTS cascades, and the 500ms latency budget. Architectures for interrupt handling and barge-in.

### [Audio Language Models](audio-language-models.md)

Neural audio codecs (EnCodec, SNAC, DAC) that turn waveforms into discrete token sequences. Audio LMs (AudioGen, MusicGen, VALL-E) that generate audio autoregressively. The bridge between speech and text LLMs.

### [Speaker Recognition](speaker-recognition.md)

Speaker verification ("is this the claimed person?"), speaker identification ("who is this?"), and diarization ("who spoke when?"). x-vectors, d-vectors, and modern end-to-end speaker embedding models.

---

## How These Pages Connect

```mermaid
graph TD
    FUND[Audio Fundamentals] --> ASR[Speech Recognition]
    FUND --> TTS[Text-to-Speech]
    FUND --> SPK[Speaker Recognition]
    FUND --> ALM[Audio Language Models]
    ASR --> VA[Voice Agents]
    TTS --> VA
    ALM --> VA
    SPK --> VA
    ALM --> ASR
    ALM --> TTS
    TTS --> SPK

linkStyle default stroke:#888,stroke-width:1.5px;
```

Audio fundamentals are the prerequisite for everything. ASR and TTS are the two primary tasks, each feeding into voice agents. Audio LMs represent the convergence — they can do ASR, TTS, and generation in a unified framework. Speaker recognition is a cross-cutting concern that plugs into voice agents for personalization.

---

## Common Mistakes Across Speech & Audio

- **Treating audio as text with different preprocessing.** Speech has temporal structure (rate, rhythm, prosody) that text discards. Models that operate on raw waveforms capture this; Mel-spectrogram models lose phase information.
- **Ignoring the streaming requirement.** A model that achieves 2% WER offline but takes 5 seconds to process is useless for real-time applications. Design for streaming from the start.
- **Underestimating audio preprocessing.** Resampling, channel mixing, normalization, and VAD all affect downstream quality more than the model choice in many cases.
- **Confusing speaker identity with content.** ASR should be speaker-invariant; speaker recognition should be content-invariant. Architectures that try to do both (joint ASR + speaker ID) face a fundamental representation-conflict problem.

## References

- [TorchAudio Documentation](https://pytorch.org/audio/stable/) — PyTorch audio processing library
- [ESPnet](https://github.com/espnet/espnet) — End-to-end speech processing toolkit
- [Hugging Face Audio Course](https://huggingface.co/learn/audio-course) — Practical audio ML tutorials
