---
title: Speech & Audio
tags: [multimodal, asr, whisper, tts, mel-spectrogram, encodec, voice-cloning, audio-llm]
---

# Speech & Audio

## TL;DR

Speech AI covers **ASR** (speech-to-text), **TTS** (text-to-speech), and **Audio LLMs** (models that understand/generate speech natively). Traditional ASR used HMMs + GNNs; modern ASR is end-to-end (CTC, attention, transducer). **Whisper** is the dominant open ASR model — a Transformer encoder-decoder trained on 680K hours with weak supervision. TTS has evolved from concatenative/statistical to neural — **VITS** (end-to-end TTS with variational inference), **XTTS** (multilingual zero-shot TTS), and voice cloning systems. **EnCodec** compresses audio into discrete tokens via a neural codec, enabling LLM-style autoregressive audio generation. **Audio LLMs** (GPT-4o, Gemini, Qwen-Audio) natively process and generate speech within a single model. Real-time voice pipelines chain ASR → LLM → TTS with latency optimizations.

## Intuition

Speech is just another signal — a 1D waveform sampled at 16-44kHz. The challenge is that raw waveforms are long (16,000 samples per second) and contain intertwined information: what was said (content), who said it (speaker), how it was said (emotion/prosody), and background noise. Every speech system must disentangle these factors to some degree.

ASR is like a court stenographer — it only cares about *what* was said. TTS is like an actor — it takes a script and performs it with natural rhythm and emotion. Audio LLMs are like a bilingual interpreter who can listen, understand, and respond in the same medium.

## How It Works

### ASR: Automatic Speech Recognition

**Traditional pipeline** (pre-2015):
Audio → MFCC/Filterbank features → GMM-HMM alignment → N-gram language model → Text

**End-to-end ASR** collapses this into a single model:

| Approach | Architecture | Alignment | Example |
|----------|-------------|-----------|---------|
| **CTC** | Encoder + CTC loss | Monotonic, no explicit alignment | Wav2Vec 2.0 |
| **Attention** | Encoder-Decoder | Learned soft alignment | Whisper |
| **Transducer** | Encoder + Predictor + Joint | Streaming, monotonic | RNN-T (Google) |

### Whisper

Whisper is an encoder-decoder Transformer trained with **weak supervision** on 680K hours of internet audio (not curated datasets):

```mermaid
flowchart LR
    A[Audio 30s] --> ME[Log-Mel\nSpectrogram\n80 bands]
    ME --> ENC[Transformer\nEncoder]
    ENC --> DEC[Transformer\nDecoder]
    T[Previous tokens\n<|startoftranscript|>\n<|en|>\n<|transcribe|>] --> DEC
    DEC --> O["The quick brown fox..."]
```

**Key design choices**:
- Input: 30-second chunks, converted to 80-band log-Mel spectrograms (16kHz audio, 25ms window, 10ms hop)
- Multi-task: One model handles transcription, translation, language detection, and timestamp prediction via special tokens
- Training: Predicts all text + special tokens autoregressively, including timestamps like `<|0.00|>...<|5.24|>`

### Mel Spectrogram

The Mel spectrogram is the standard audio representation for nearly all modern speech models:

1. **STFT** (Short-Time Fourier Transform): Window the signal, apply FFT → complex spectrogram
2. **Power spectrogram**: $|X(f, t)|^2$
3. **Mel filterbank**: Apply triangular filters spaced on the Mel scale (perceptually motivated — humans perceive pitch logarithmically)
4. **Log scale**: $\log(\text{Mel}(X) + \epsilon)$ — compresses dynamic range

$$\text{Mel}(f) = 2595 \cdot \log_{10}\left(1 + \frac{f}{700}\right)$$

Typical dimensions: 80 Mel bins × ~100 frames per second of audio.

### TTS: Text-to-Speech

**VITS (Variational Inference with adversarial learning for end-to-end TTS)**:

```mermaid
flowchart TD
    T[Text] --> TE[Text Encoder\nTransformer]
    TE --> DP[Duration\nPredictor]
    DP --> US[Upsampler\nLength Regulator]
    US --> DE[Decoder\nHiFi-GAN]
    DE --> W[Waveform]
    Z[Normalizing Flow] --> DE
    SPK[Speaker Embedding] --> DE
```

- End-to-end: text → waveform in a single model
- Uses variational autoencoder with normalizing flow for the latent space
- HiFi-GAN decoder generates waveforms from latent representations
- Speaker embedding enables multi-speaker and zero-shot voice cloning

**Voice cloning approaches**:

| Method | How it works | Data needed |
|--------|-------------|-------------|
| **Zero-shot** (XTTS, Bark) | Speaker embedding from 3-10s reference audio | Seconds |
| **Few-shot** (Tortoise, VALL-E) | Fine-tune on 1-5 min of target speaker | Minutes |
| **Fine-tuned** (Coqui, ElevenLabs) | Full TTS fine-tuning on target speaker | Hours |

### EnCodec and Audio Tokens

EnCodec (Meta) compresses audio into discrete tokens, enabling LLM-style generation:

1. **Encoder**: Raw waveform → latent representation at 75Hz (vs 16,000Hz raw)
2. **Residual Vector Quantization (RVQ)**: Multiple quantizer layers, each refining the residual of the previous one. Typically 8 quantizers × codebook size 1024
3. **Decoder**: Quantized latent → reconstructed waveform

This gives a vocabulary of $1024^8$ possible codes per frame, but in practice each quantizer independently selects from 1024 codes. Models like **AudioGen**, **MusicGen**, and **VALL-E** generate audio by predicting these token sequences autoregressively.

### Audio LLMs

Audio LLMs extend text LLMs to natively process speech input and/or generate speech output:

**Architecture patterns**:
- **Cascade**: ASR → Text LLM → TTS (most common, separates concerns)
- **Native**: Single model handles audio tokens directly (GPT-4o, Gemini)
- **Hybrid**: Text LLM with audio adapter (Qwen-Audio, SALMONN)

GPT-4o and Gemini 2.0 process audio as a continuous stream with native speech generation — no intermediate text step, enabling real-time conversation with emotion, interruption handling, and singing.

### Real-Time Voice Pipeline

```mermaid
flowchart LR
    MIC[Microphone] --> VAD[Voice Activity\nDetection]
    VAD -->|speech chunk| ASR[ASR\nWhisper]
    ASR -->|text| LLM[LLM\nGPT-4o]
    LLM -->|response text| TTS[TTS\nVITS/XTTS]
    TTS -->|audio| SPK[Speaker]
    LLM -.->|stream tokens| TTS
```

**Latency budget** (target < 500ms total):
- VAD: ~50ms
- ASR: ~100-200ms (streaming)
- LLM TTFT: ~100-300ms (streaming)
- TTS: ~50-100ms (streaming, first chunk)

Key optimization: **streaming** — start TTS on the first LLM token, don't wait for the full response.

## Key Equations

**CTC loss** (Connectionist Temporal Classification):
$$\mathcal{L}_{\text{CTC}} = -\log \sum_{\pi \in \mathcal{B}^{-1}(y)} \prod_{t=1}^{T} P(\pi_t \mid \mathbf{x})$$

where $\pi$ is an alignment path, $\mathcal{B}$ is the blank-removal mapping, and $y$ is the target sequence.

**Whisper's multi-task loss**:
$$\mathcal{L} = -\sum_{t=1}^{T} \log P(y_t \mid y_{<t}, \mathbf{x}_{\text{audio}})$$

where $y$ includes both text tokens and special tokens (timestamps, language, task).

**EnCodec reconstruction + commitment loss**:
$$\mathcal{L} = \| \hat{\mathbf{x}} - \mathbf{x} \|_1 + \| \text{sg}[\mathbf{z}] - \mathbf{e} \|_2^2 + \| \mathbf{z} - \text{sg}[\mathbf{e}] \|_2^2$$

## Code Implementation

### Whisper Transcription

```python
import whisper

model = whisper.load_model("medium")

# Transcribe audio
result = model.transcribe("audio.mp3", language="en")
print(result["text"])

# With timestamps
for segment in result["segments"]:
    print(f"[{segment['start']:.1f}s -> {segment['end']:.1f}s] {segment['text']}")
```

### Mel Spectrogram with Torchaudio

```python
import torchaudio

waveform, sample_rate = torchaudio.load("audio.wav")

mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=sample_rate,
    n_mels=80,
    n_fft=400,       # 25ms window at 16kHz
    hop_length=160,   # 10ms hop
)
mel_spec = mel_transform(waveform)           # [1, 80, T]
log_mel = torch.log(mel_spec + 1e-9)        # compress dynamic range
```

### EnCodec Tokenization

```python
from encodec import EncodecModel
import torchaudio

model = EncodecModel.encodec_model_24khz()
model.set_target_bandwidth(6.0)  # kbps

waveform, sr = torchaudio.load("audio.wav")
# Resample to 24kHz if needed
if sr != 24000:
    waveform = torchaudio.functional.resample(waveform, sr, 24000)

# Encode to discrete tokens
with torch.no_grad():
    encoded = model.encode(waveform.unsqueeze(0))
    # encoded: list of (codes, scales) per frame
    codes = encoded[0][0]  # shape: [1, n_quantizers, n_frames]
    # codes[:, 0, :] = first quantizer (coarsest)
    # codes[:, -1, :] = last quantizer (finest)

# Decode back to audio
decoded = model.decode(encoded)
reconstructed_audio = decoded[0]
```

## Interview Angle

- **"Compare ASR approaches"** — CTC is simple and streaming but needs external LM. Attention is accurate but non-streaming. Transducer (RNN-T) is streaming + accurate, used in production (Google Assistant).
- **"Why is Whisper so good?"** — Scale (680K hours of diverse data), weak supervision (noisy internet data works at scale), multi-task training (transcription + translation + timestamps share representations).
- **"How does voice cloning work?"** — Extract speaker embedding from reference audio (x-vector or speaker encoder), condition the TTS decoder on it. Zero-shot works because the model learns a speaker-agnostic content representation.
- **"What are audio tokens?"** — Neural codecs (EnCodec) compress audio into discrete tokens at ~75Hz. This enables autoregressive LLM-style generation for audio.

## Common Follow-Up Questions

1. How does streaming ASR work (CTC vs Transducer vs Whisper's chunked approach)?
2. What's the difference between speaker verification, speaker identification, and speaker diarization?
3. How do audio LLMs handle real-time conversation with turn-taking?
4. What are the failure modes of TTS (pronunciation errors, prosody collapse, hallucination)?
5. How does music generation differ from speech generation architecturally?

## Common Mistakes

- **Ignoring audio preprocessing**: Whisper expects 16kHz mono audio. Feeding 44kHz stereo without resampling gives garbage. Always normalize sample rate and channels.
- **Confusing ASR quality with WER**: Word Error Rate penalizes all errors equally. Substituting "there" for "their" is WER-impacting but semantically harmless. Use semantic error rate (SemER) for downstream tasks.
- **Overlooking latency in voice pipelines**: A 500ms ASR + 500ms LLM + 500ms TTS pipeline has 1.5s latency — feels like talking to someone on the moon. Stream each component.
- **Treating Mel spectrogram as the only option**: Raw waveform models (wav2vec 2.0) can outperform Mel-based models because Mel loses phase information. The representation choice depends on the task.

## Connections

- **→ [Vision-Language Models](vision-language-models.md)**: Audio LLMs follow the same adapter pattern — audio encoder → projection → LLM.
- **→ [Text-to-Image](text-to-image.md)**: Audio diffusion (AudioLDM) applies latent diffusion to Mel spectrograms, same architecture as image diffusion.
- **→ [Embedding Models](../rag/embedding-models.md)**: Speech embeddings (x-vectors, wav2vec features) serve the same role as text embeddings in retrieval systems.
