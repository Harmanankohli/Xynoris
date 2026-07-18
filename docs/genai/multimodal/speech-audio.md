---
title: Speech & Audio
tags: [multimodal, asr, whisper, tts, mel-spectrogram, encodec, voice-cloning, audio-llm]
last_reviewed: 2026-07
---

# Speech & Audio

## TL;DR

Speech AI covers **ASR** (speech-to-text), **TTS** (text-to-speech), and **Audio LLMs** (models that natively process speech). **Whisper** is the dominant open ASR model — a Transformer encoder-decoder trained on 680K hours. TTS has evolved from concatenative to neural with models like VITS and XTTS. **EnCodec** compresses audio into discrete tokens for LLM-style generation. Real-time voice pipelines chain ASR → LLM → TTS with latency optimizations.

## Intuition

Speech is just another signal — a 1D waveform sampled at 16-44kHz. The challenge is that raw waveforms are long (16,000 samples per second) and contain intertwined information: what was said (content), who said it (speaker), how it was said (emotion/prosody), and background noise. Every speech system must disentangle these factors to some degree. The fundamentals of audio representation — sampling, FFT, and spectrograms — are covered in depth in the [Audio Fundamentals](../../deep-learning/speech-audio/audio-fundamentals.md) section.

ASR is like a court stenographer — it only cares about *what* was said. TTS is like an actor — it takes a script and performs it with natural rhythm and emotion. Audio LLMs are like a bilingual interpreter who can listen, understand, and respond in the same medium.

## How It Works

### ASR: Automatic Speech Recognition

**Traditional pipeline** (pre-2015):
Audio → MFCC/Filterbank features → GMM-HMM alignment → N-gram language model → Text

**End-to-end ASR** collapses this into a single model — see the [Speech Recognition](../../deep-learning/speech-audio/speech-recognition.md) page for a full treatment of each approach.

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
    T["Previous tokens<br/>&lt;|startoftranscript|&gt;<br/>&lt;|en|&gt;<br/>&lt;|transcribe|&gt;"] --> DEC
    DEC --> O["The quick brown fox..."]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Key design choices**:
- Input: 30-second chunks, converted to 80-band log-Mel spectrograms (16kHz audio, 25ms window, 10ms hop)
- Multi-task: One model handles transcription, translation, language detection, and timestamp prediction via special tokens
- Training: Predicts all text + special tokens autoregressively, including timestamps like `<|0.00|>...<|5.24|>`

### Mel Spectrogram

The Mel spectrogram is the standard audio representation for nearly all modern speech models. The [Audio Fundamentals](../../deep-learning/speech-audio/audio-fundamentals.md) page covers STFT, power spectrograms, and the Mel filterbank in much greater depth, including a from-scratch Python implementation.

1. **STFT** (Short-Time Fourier Transform): Window the signal, apply FFT → complex spectrogram
2. **Power spectrogram**: $|X(f, t)|^2$
3. **Mel filterbank**: Apply triangular filters spaced on the Mel scale (perceptually motivated — humans perceive pitch logarithmically)
4. **Log scale**: $\log(\text{Mel}(X) + \epsilon)$ — compresses dynamic range

$$\text{Mel}(f) = 2595 \cdot \log_{10}\left(1 + \frac{f}{700}\right)$$


Typical dimensions: 80 Mel bins × ~100 frames per second of audio.

???+ eli5 "🧸 Explain Like I'm 5"
    The Mel scale rescales frequency so it matches how humans actually hear. Your ear tells a low rumble from a mid voice easily, but mixes up two very high whistles — so low frequencies get many bins and high ones few. The conversion formula stretches small frequencies and compresses large ones around a breakpoint near 700 Hz. Feeding raw waves through this warping gives the model a picture that highlights the sounds people care about, which makes speech recognition far easier.

### TTS: Text-to-Speech

Modern TTS has evolved from concatenative synthesis through Tacotron to end-to-end models like VITS. The [Text-to-Speech](../../deep-learning/speech-audio/text-to-speech.md) page covers the full taxonomy, including FastSpeech, HiFi-GAN, and zero-shot voice cloning (XTTS).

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

linkStyle default stroke:#888,stroke-width:1.5px;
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

EnCodec (Meta) compresses audio into discrete tokens, enabling LLM-style generation. The [Audio Language Models](../../deep-learning/speech-audio/audio-language-models.md) page covers EnCodec, SNAC, and how models like MusicGen, VALL-E, and AudioLM leverage these tokens for generation.

1. **Encoder**: Raw waveform → latent representation at 75Hz (vs 16,000Hz raw)
2. **Residual Vector Quantization (RVQ)**: Multiple quantizer layers, each refining the residual of the previous one. Typically 8 quantizers × codebook size 1024
3. **Decoder**: Quantized latent → reconstructed waveform

This gives a vocabulary of $1024^8$ possible codes per frame, but in practice each quantizer independently selects from 1024 codes. Models like **AudioGen**, **MusicGen**, and **VALL-E** generate audio by predicting these token sequences autoregressively.

### Audio LLMs

Audio LLMs extend text LLMs to natively process speech input and/or generate speech output. The [Audio Language Models](../../deep-learning/speech-audio/audio-language-models.md) page dives deeper into autoregressive audio generation, latent diffusion for audio (AudioLDM), and the three integration patterns.

**Architecture patterns**:
- **Cascade**: ASR → Text LLM → TTS (most common, separates concerns)
- **Native**: Single model handles audio tokens directly (GPT-4o, Gemini)
- **Hybrid**: Text LLM with audio adapter (Qwen-Audio, SALMONN)

GPT-4o and Gemini 2.0 process audio as a continuous stream with native speech generation — no intermediate text step, enabling real-time conversation with emotion, interruption handling, and singing.

### Real-Time Voice Pipeline

Voice agents chain VAD → ASR → LLM → TTS in a streaming pipeline. The [Voice Agents](../../deep-learning/speech-audio/voice-agents.md) page covers turn-taking, barge-in, endpoint detection, and the full latency budget analysis.

```mermaid
flowchart LR
    MIC[Microphone] --> VAD[Voice Activity\nDetection]
    VAD -->|speech chunk| ASR[ASR\nWhisper]
    ASR -->|text| LLM[LLM\nGPT-4o]
    LLM -->|response text| TTS[TTS\nVITS/XTTS]
    TTS -->|audio| SPK[Speaker]
    LLM -.->|stream tokens| TTS

linkStyle default stroke:#888,stroke-width:1.5px;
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

???+ eli5 "🧸 Explain Like I'm 5"
    Three audio model losses, each training a different component. CTC handles the alignment
    problem: audio frames and text tokens don't line up one-to-one, so CTC sums over all possible
    alignments π that collapse to the target text y (removing blanks and repeated tokens), asking
    the model to assign high joint probability to the correct ones. Whisper uses plain language
    model cross-entropy: given all previous output tokens and the audio, predict the next token —
    exactly the same loss as a text LM, but conditioned on audio features. EnCodec trains a neural
    audio codec: the L1 reconstruction term pushes the decoded audio x̂ close to the original x,
    while the commitment loss (the two squared terms) forces the encoder output z to "commit" to
    the nearest codebook entry e — sg[·] stops gradients so one side commits without pulling the
    other around.

The EnCodec loss combines reconstruction quality with commitment to the codebook.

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

- **→ [Audio Fundamentals](../../deep-learning/speech-audio/audio-fundamentals.md)**: Deep dive into waveforms, sampling theory, FFT, STFT, Mel spectrograms, and from-scratch Python implementation.
- **→ [Speech Recognition](../../deep-learning/speech-audio/speech-recognition.md)**: Full treatment of CTC, Whisper, RNN-Transducer, streaming ASR, and WER analysis.
- **→ [Text-to-Speech](../../deep-learning/speech-audio/text-to-speech.md)**: Tacotron 2, VITS, FastSpeech, HiFi-GAN vocoder, and zero-shot voice cloning.
- **→ [Voice Agents](../../deep-learning/speech-audio/voice-agents.md)**: Turn-taking, barge-in, endpoint detection, streaming pipeline parallelism, and the 500ms latency budget.
- **→ [Audio Language Models](../../deep-learning/speech-audio/audio-language-models.md)**: EnCodec, SNAC, RVQ, autoregressive audio generation, MusicGen, VALL-E, and AudioLDM.
- **→ [Speaker Recognition](../../deep-learning/speech-audio/speaker-recognition.md)**: Speaker verification, identification, diarization, x-vectors, ECAPA-TDNN, and margin-based losses.
- **→ [Vision-Language Models](vision-language-models.md)**: Audio LLMs follow the same adapter pattern — audio encoder → projection → LLM.
- **→ [Text-to-Image](text-to-image.md)**: Audio diffusion (AudioLDM) applies latent diffusion to Mel spectrograms, same architecture as image diffusion.
- **→ [Embedding Models](../rag/embedding-models.md)**: Speech embeddings (x-vectors, wav2vec features) serve the same role as text embeddings in retrieval systems.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why was Whisper able to achieve strong ASR performance despite training on noisy, uncurated internet audio?", "options": ["It uses a much larger model than all prior ASR systems", "It uses a specialized denoising preprocessing pipeline that cleans the audio before training", "Scale (680K hours) and weak supervision compensate for data noise — diverse, large-scale data overcomes individual sample quality issues", "It only trains on the cleanest 10% of the data after filtering"], "correct": 2, "explanation": "Whisper demonstrated that scale and diversity matter more than data curation for ASR. With 680K hours of weakly supervised internet audio, the model learns robust representations that generalize across accents, noise conditions, and domains. Individual noisy samples contribute useful signal when averaged over massive scale."}, {"question": "What is the key architectural difference between CTC-based and attention-based ASR?", "options": ["CTC uses convolutional layers while attention uses recurrent layers", "CTC enforces monotonic alignment with blank tokens while attention learns soft alignment between input and output sequences", "CTC requires a language model while attention does not", "CTC processes raw waveforms while attention processes spectrograms"], "correct": 1, "explanation": "CTC (Connectionist Temporal Classification) assumes monotonic alignment — each output token corresponds to a forward-moving position in the input, with blank tokens handling alignment gaps. Attention-based models (like Whisper) learn soft, non-monotonic alignment via cross-attention, allowing the decoder to attend to any part of the input when predicting each token."}, {"question": "How does EnCodec enable LLM-style autoregressive audio generation?", "options": ["It converts audio to MIDI format which LLMs can process natively", "It compresses audio into discrete tokens via residual vector quantization (RVQ), creating a finite vocabulary for autoregressive prediction", "It converts audio to text phonemes that an LLM generates", "It uses a GAN to generate audio from text embeddings"], "correct": 1, "explanation": "EnCodec encodes audio into discrete tokens at 75Hz using RVQ with multiple quantizer layers, each refining the residual of the previous one. This creates a token sequence that autoregressive models (MusicGen, VALL-E) can predict next-token-style, leveraging the same Transformer architecture used for text generation."}, {"question": "In a real-time voice pipeline (ASR → LLM → TTS), why is streaming critical for achieving low latency?", "options": ["Streaming reduces the total compute cost of each component", "Streaming allows the TTS to start generating audio from the first LLM token instead of waiting for the full response, keeping end-to-end latency under 500ms", "Streaming eliminates the need for voice activity detection", "Streaming improves ASR accuracy by processing smaller chunks"], "correct": 1, "explanation": "Without streaming, each component must complete before the next starts: ASR full output → LLM full response → TTS full audio. This sequential pipeline easily exceeds 1.5 seconds. Streaming enables pipelining — TTS begins synthesis as soon as the first LLM tokens arrive, overlapping computation and keeping perceived latency under 500ms."}, {"question": "Why does a Mel spectrogram use perceptually-motivated frequency spacing instead of linear frequency bins?", "options": ["Linear spacing would require too many frequency bins to represent the full spectrum", "Humans perceive pitch logarithmically — the Mel scale maps frequencies to match human auditory perception, allocating more resolution to lower frequencies", "Linear spacing causes aliasing artifacts in the reconstructed audio", "The Mel scale reduces the computational cost of the STFT by half"], "correct": 1, "explanation": "The Mel scale reflects how humans perceive sound: we distinguish small frequency differences at low pitches (e.g., 200Hz vs 300Hz) much better than at high pitches (e.g., 8000Hz vs 8100Hz). Triangular filters spaced on the Mel scale compress high frequencies and expand low frequencies, matching this perceptual nonlinearity and producing representations that are more informative for speech models."}]'></div>
<div class="flashcard-deck" data-deck-id="speech-audio" data-cards='[{"front": "What are the three main ASR architectural approaches?", "back": "CTC uses monotonic alignment via blank tokens, simple and streaming. Attention uses soft learned alignment via encoder-decoder, accurate but non-streaming. Transducer is streaming plus accurate, used in production."}, {"front": "Why was Whisper able to achieve strong ASR with noisy internet data?", "back": "Scale of 680K hours and weak supervision compensate for data noise. Diverse large-scale data overcomes individual sample quality issues. Multi-task training shares representations across transcription and translation."}, {"front": "How does voice cloning work in modern TTS systems?", "back": "A speaker embedding is extracted from reference audio and used to condition the TTS decoder. Zero-shot cloning uses 3-10 seconds of audio. The model learns a speaker-agnostic content representation."}, {"front": "What is EnCodec and how does it enable audio token generation?", "back": "EnCodec compresses audio into discrete tokens via residual vector quantization using 8 quantizers with codebook size 1024 at 75Hz. Models like AudioGen predict these tokens autoregressively."}, {"front": "What are the three architecture patterns for Audio LLMs?", "back": "Cascade uses ASR to text LLM to TTS, most common. Native uses a single model handling audio tokens like GPT-4o. Hybrid uses text LLM with audio adapter like Qwen-Audio."}, {"front": "What is the latency budget for real-time voice pipelines?", "back": "Target is under 500ms total. VAD takes about 50ms, ASR 100-200ms, LLM TTFT 100-300ms, TTS 50-100ms. Key optimization is streaming: start TTS on the first LLM token."}, {"front": "How is the Mel spectrogram computed and why is it used?", "back": "STFT is applied to audio, then power spectrogram, then Mel filterbank with perceptually motivated triangular filters, then log scale. The Mel scale matches human pitch perception."}]'></div>


