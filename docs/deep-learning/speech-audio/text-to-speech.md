---
title: "Text-to-Speech"
tags:
  - speech-audio
  - "difficulty: intermediate"
  - "company: google"
  - "company: elevenlabs"
last_reviewed: 2026-07
---

# Text-to-Speech

## TL;DR

Text-to-Speech (TTS) generates natural-sounding waveform from text. Modern TTS follows two patterns: **two-stage** (acoustic model → vocoder) and **end-to-end** (text → waveform in one model). **Tacotron 2** (2017) popularized the two-stage approach: a seq2seq model with attention produces Mel spectrograms, then WaveNet vocodes them. **VITS** (2021) achieves end-to-end generation via variational inference and adversarial training with HiFi-GAN. **Neural vocoders** (WaveGlow, HiFi-GAN, LPCNet) overcome the audio quality limitations of traditional concatenative and parametric synthesis. The frontier is **zero-shot voice cloning** — synthesizing speech in a new voice from 3-10 seconds of reference audio.

## Intuition

TTS is an actor reading a script: the text gives the lines, but the actor decides the timing, emphasis, and emotion. Early TTS was a robot — it sounded like a computer reading a phone book. Neural TTS learned natural prosody (rhythm, pitch contour, pauses) from human recordings. The challenge is **alignment** (mapping each text unit to the right duration in audio) and **prosody** (making it sound human, not monotone).

```mermaid
flowchart LR
    T[Text] --> TE[Text Encoder]
    TE --> ALIGN[Duration/Alignment\nPredictor]
    ALIGN --> AC[Acoustic Model\nMel-spectrogram Gen]
    AC --> VOCODER[Vocoder\nWaveform Synthesizer]
    VOCODER --> W[Waveform]
    SPK[Speaker Embedding] --> AC
    SPK --> VOCODER

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Deep Dives

### Tacotron 2: Two-Stage TTS

Tacotron 2 separates the problem: first generate a Mel spectrogram from text, then synthesize the waveform:

**Stage 1 — Spectrogram Prediction:**
A seq2seq model with location-sensitive attention predicts Mel frames from text:

$$P(\text{Mel} \mid \text{text}) = \prod_{t=1}^{T} P(m_t \mid m_{<t}, \text{text})$$

Read this as: predict each Mel frame $m_t$ conditioned on all previous Mel frames and the text. The attention mechanism learns a soft alignment between text positions and audio timesteps.

**Stage 2 — WaveNet Vocoder:**
A dilated convolutional autoregressive model predicts raw audio samples:

$$P(x \mid \text{Mel}) = \prod_{n=1}^{N} P(x_n \mid x_{<n}, \text{Mel})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Tacotron 2 speaks in two passes. First, it reads the text and draws a picture of the sound
    — the Mel spectrogram (a heat-map showing which frequencies are loud at each moment). This
    is like a musician reading sheet music and writing out all the notes. Then a second model
    called WaveNet takes that picture and turns it into actual sound waves — one tiny sample
    at a time, 24,000 per second. Each sample depends on all previous samples (the waveform
    so far) and the Mel "picture." It's slow because of that one-at-a-time generation, but
    incredibly realistic. HiFi-GAN replaced WaveNet for speed.

Each audio sample is predicted conditioned on all previous samples and the Mel spectrogram. Dilated convolutions provide a large receptive field without excessive parameters.

| Symbol | Meaning |
|--------|---------|
| $m_t$ | Mel spectrogram frame at time $t$ |
| $x_n$ | raw audio sample $n$ (16-bit PCM) |
| Mel | full Mel spectrogram (80 × T) |

**Limitations:** Slow inference (WaveNet generates one sample at a time), exposure bias from teacher forcing, and the two-stage training pipeline is cumbersome.

### VITS: End-to-End Variational TTS

VITS eliminates the two-stage pipeline by training a single end-to-end model. It uses three components:

1. **Variational Autoencoder:** A posterior encoder learns a latent $z$ from the Mel spectrogram. The prior (text encoder + normalizing flow) learns to generate $z$ from text.
2. **Duration Predictor:** Predicts how long each input phoneme lasts — this replaces the attention mechanism with monotonic alignment.
3. **HiFi-GAN Decoder:** Converts latent $z$ to raw waveform via transposed convolutions and multi-resolution discriminator training.

The VAE objective combines reconstruction loss and KL divergence:

$$\mathcal{L}_{\text{VAE}} = \underbrace{-\mathbb{E}_{q(z|x_{\text{mel}})}[\log p(x_{\text{mel}} \mid z)]}_{\text{reconstruction}} + \underbrace{\beta \cdot D_{\text{KL}}(q(z \mid x_{\text{mel}}) \parallel p(z \mid \text{text}))}_{\text{KL regularization}}$$

In plain terms: encode the Mel to a latent distribution, try to reconstruct the Mel from the latent (reconstruction loss), and penalize latents that diverge from what the text encoder predicts (KL loss). The $\beta$ term balances reconstruction quality vs. latent space structure.

| Symbol | Meaning |
|--------|---------|
| $q(z \mid x_{\text{mel}})$ | posterior encoder distribution |
| $p(z \mid \text{text})$ | prior from text encoder + flow |
| $\beta$ | KL weight (typically 0.1–1.0) |

The adversarial loss comes from HiFi-GAN's discriminator:

$$\mathcal{L}_{\text{adv}} = \mathbb{E}[\log D(x_{\text{real}})] + \mathbb{E}[\log(1 - D(\hat{x}))]$$

???+ eli5 "🧸 Explain Like I'm 5"
    VITS trains with two types of pressure at once. The VAE loss says: "compress the audio into
    a small code, and make sure you can get the audio back" (reconstruction), AND "make that
    code look like what the text would predict" (KL term). This forces the text side and the
    audio side to meet in the middle, so at generation time, you only need the text to sample
    the latent code. The adversarial loss adds a third critic: a discriminator that listens to
    real and generated audio and says "fake!" — training the generator to produce waveforms
    realistic enough to fool it. Together these losses give VITS natural-sounding, fast,
    single-model TTS.

The generator tries to fool the discriminator, producing more realistic waveforms.

### Neural Vocoders

**WaveNet** (2016) pioneered autoregressive waveform generation with dilated convolutions:

$$P(x \mid c) = \prod_{n=1}^{N} P(x_n \mid x_{<n}, c)$$

???+ eli5 "🧸 Explain Like I'm 5"
    A vocoder turns a Mel spectrogram — a blurry picture of the sound's frequency content —
    into actual audio waveform samples. WaveNet does this one tiny sample at a time: given
    the Mel picture (c) and everything generated so far (x_{<n}), it predicts what the next
    audio sample should be. At 24,000 samples per second, that's very slow. HiFi-GAN replaces
    this with transposed convolutions that generate the whole waveform in one shot — thousands
    of times faster, with quality that matches or beats WaveNet.

Conditioned on a Mel spectrogram $c$, each sample $x_n$ is a categorical distribution over 256 quantized values (mu-law companded).

**HiFi-GAN** improves on WaveNet with:
- Transposed convolutions for efficient upsampling (not autoregressive)
- Multi-scale and multi-period discriminators
- Mel-spectrogram loss in addition to adversarial loss
- 100-1000x faster inference than WaveNet while matching or exceeding quality

### Duration Modeling and Alignment

Monotonic alignment is critical for TTS. The **Duration Predictor** estimates how many frames each input token occupies. Training uses MAS (Monotonic Alignment Search) to find the optimal monotonic alignment minimizing reconstruction error:

$$d_i = \text{DurationPredictor}(h_i^{\text{text}})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Different phonemes take different amounts of time to say: "A" might last 5 frames while
    "ssss" lasts 15. The duration predictor takes the text encoder's hidden state for each
    token and predicts d_i — how many audio frames that token should span. During generation,
    you repeat each token's hidden state d_i times, then pass the expanded sequence to the
    decoder. This replaces soft attention alignment with an explicit, deterministic duration
    plan: faster, more monotonic, and no attention collapse failures.

where $d_i$ is the number of frames for text token $i$. During inference, expand each token's hidden state to $d_i$ frames, then upsample.

## Code Implementation

### VITS (using Coqui TTS)

```python
from TTS.api import TTS

# Load VITS model
tts = TTS("tts_models/en/ljspeech/vits")

# Basic synthesis
tts.tts_to_file(text="Hello, world! This is a TTS system.", file_path="output.wav")

# Multi-speaker VITS
tts = TTS("tts_models/en/vctk/vits")
tts.tts_to_file(
    text="This is a different speaker's voice.",
    file_path="output_p225.wav",
    speaker="p225"  # VCTK speaker ID
)
```

### Tacotron 2 + HiFi-GAN

```python
from TTS.api import TTS

# Tacotron 2 with HiFi-GAN vocoder
tts = TTS("tts_models/en/ljspeech/tacotron2-DDC")
tts.tts_to_file(text="Tacotron 2 generates Mel spectrograms from text.", file_path="output_tacotron.wav")
```

### Zero-Shot Voice Cloning (XTTS)

```python
from TTS.api import TTS

# XTTS v2 — zero-shot voice cloning
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")

# Clone voice from reference audio
tts.tts_to_file(
    text="This is synthesized speech in the voice of the reference speaker.",
    file_path="output_cloned.wav",
    speaker_wav="reference_speaker.wav",
    language="en",
)

# Multi-lingual
tts.tts_to_file(
    text="Bonjour, comment allez-vous aujourd'hui?",
    file_path="output_french.wav",
    speaker_wav="reference_speaker.wav",
    language="fr",
)
```

### From Scratch: Simple HiFi-GAN Generator

```python
import torch
import torch.nn as nn

class HiFiGANGenerator(nn.Module):
    """Simplified HiFi-GAN generator for illustration."""
    def __init__(self, in_channels=80, upsample_rates=(8, 8, 4), hidden_dim=512):
        super().__init__()
        self.initial = nn.Conv1d(in_channels, hidden_dim, kernel_size=7, padding=3)

        upsamples = []
        for rate in upsample_rates:
            upsamples.append(nn.Sequential(
                nn.ConvTranspose1d(hidden_dim, hidden_dim // 2, kernel_size=rate * 2, stride=rate, padding=rate // 2),
                nn.LeakyReLU(0.1),
            ))
            hidden_dim //= 2
        self.upsample_stack = nn.ModuleList(upsamples)
        self.final = nn.Conv1d(hidden_dim, 1, kernel_size=7, padding=3)

    def forward(self, mel):
        # mel: [B, 80, T]
        x = self.initial(mel)
        for layer in self.upsample_stack:
            x = layer(x)
        x = torch.tanh(self.final(x))
        return x.squeeze(1)  # [B, T_out] — waveform

# Usage
gen = HiFiGANGenerator()
mel = torch.randn(1, 80, 100)  # 100 Mel frames
waveform = gen(mel)
print(f"Output waveform length: {waveform.shape[1]}")  # 100 * 8 * 8 * 4 = 25600 samples
```

## Interview Angle

- **"Compare Tacotron 2, FastSpeech, and VITS."** — Tacotron 2: two-stage, attention-based alignment, autoregressive decoder (slow). FastSpeech: non-autoregressive, duration predictor replaces attention, much faster. VITS: end-to-end with VAE + adversarial training, strongest quality, reasonable speed.
- **"What makes a good neural vocoder?"** — Speed (autoregressive vs. feedforward), quality (adversarial training helps), parameter efficiency. HiFi-GAN is the current sweet spot — feedforward, multi-discriminator training, excellent quality. WaveNet is gold standard quality but 100x slower.
- **"How does voice cloning work?"** — A speaker encoder extracts an embedding from reference audio (usually a d-vector or x-vector). This embedding conditions the TTS decoder, biasing the generated prosody toward the target speaker. Zero-shot works because the model learns a speaker-agnostic latent space for content, with speaker identity injected as a conditioning vector.
- **"How do you control prosody (emphasis, pitch, speaking rate)?"** — Global Style Tokens (GST), variance adapters (FastSpeech 2 explicitly predicts pitch and energy contours), or latent variable models. For production, most systems predict prosody automatically from text rather than exposing controls.
- **"What are the failure modes of neural TTS?"** — Mispronunciations of rare words/names, prosody collapse (monotone for long sentences), breathing artifacts, hammering (repeated sounds), and poor handling of out-of-distribution text lengths.
- **"How does TTS handle punctuation and formatting?"** — Text normalization is critical: "Dr. Smith lives on St. James St." must expand "Doctor" and "Street" correctly while keeping "St." as "Saint". Most TTS pipelines include a rule-based or learned text normalizer.
- **"What's the trade-off between autoregressive and non-autoregressive TTS?"** — Autoregressive (Tacotron 2): better quality, slower inference, no length control. Non-autoregressive (FastSpeech 2): faster, controllable, slightly lower quality. VITS is autoregressive in latent space but non-autoregressive in waveform generation — the best of both worlds.

## Common Mistakes

- **Not normalizing text before TTS.** Numbers, dates, abbreviations, and special characters must be expanded to spoken form. "He weighed 5 lbs" → "He weighed five pounds".
- **Training TTS without a good vocoder.** The vocoder quality often limits the overall quality more than the acoustic model. A bad vocoder makes even perfect Mel spectrograms sound robotic.
- **Mixing up speaker embeddings.** Using a mismatched speaker embedding (e.g., male embedding with female training data) produces unnatural voice quality. Always verify speaker conditioning is working.
- **Ignoring silence and breathing.** Raw TTS output has no breathing or natural pauses. Adding breath insertion and silence modeling significantly improves naturalness.
- **Overlooking prosody for long-form content.** TTS trained on single sentences (like LJSpeech) fails on paragraphs — it produces running speech without paragraph breaks or topic shifts. Fine-tune on audiobook data for long-form.

## Connections

- **→ [Audio Fundamentals](../speech-audio/audio-fundamentals.md):** TTS generates Mel spectrograms as an intermediate representation; vocoders reconstruct waveforms.
- **→ [Speech Recognition](../speech-audio/speech-recognition.md):** TTS is the inverse problem of ASR. Many architectures (encoder-decoder, attention) are shared between the two.
- **→ [Voice Agents](../speech-audio/voice-agents.md):** TTS is the final stage in any voice agent pipeline, responsible for natural-sounding responses.
- **→ [Audio Language Models](../speech-audio/audio-language-models.md):** Audio LMs blur TTS and ASR — they generate audio tokens directly, eliminating the vocoder.
- **→ [Speaker Recognition](../speech-audio/speaker-recognition.md):** Voice cloning relies on the same speaker embeddings used in speaker verification.
- **→ [Multimodal Speech & Audio](../../genai/multimodal/speech-audio.md):** The overview covers VITS architecture and voice cloning approaches.

## References

- [Shen et al., Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions (Tacotron 2, 2018)](https://arxiv.org/abs/1712.05884) — Original Tacotron 2 paper
- [Kim et al., Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech (VITS, 2021)](https://arxiv.org/abs/2106.06103) — VITS paper
- [Kong et al., HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis (2020)](https://arxiv.org/abs/2010.05646) — HiFi-GAN vocoder
- [Oord et al., WaveNet: A Generative Model for Raw Audio (2016)](https://arxiv.org/abs/1609.03499) — Original WaveNet paper

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What is the two-stage approach in TTS and why was it dominant?",
    "options": [
      "First generate text, then record audio — the simplest baseline",
      "First train a language model, then fine-tune on audio — transfer learning from NLP",
      "First generate a Mel spectrogram from text (acoustic model), then synthesize waveform from Mel (vocoder) — separating the problems made each easier to solve",
      "First extract phonemes, then apply rule-based synthesis — avoids neural networks entirely"
    ],
    "correct": 2,
    "explanation": "Tacotron 2 popularized the two-stage approach: an acoustic model (seq2seq with attention) generates Mel spectrograms from text, and a vocoder (WaveNet) converts Mel to waveform. Separating the problems allowed each component to be optimized independently and enabled different vocoders to be swapped."
  },
  {
    "question": "How does VITS achieve end-to-end TTS without a separate vocoder?",
    "options": [
      "It uses a single linear layer to convert Mel spectrograms directly to waveform samples",
      "It trains a variational autoencoder with a HiFi-GAN decoder that generates waveforms directly from a latent representation conditioned on text",
      "It discards the waveform entirely and generates text instead of audio",
      "It uses a convolutional neural network to directly map text to waveform without any intermediate representation"
    ],
    "correct": 1,
    "explanation": "VITS combines a variational autoencoder (with posterior from Mel and prior from text) with a HiFi-GAN decoder. The posterior encoder learns a latent from Mel, the prior (text encoder + normalizing flow) learns to match it, and HiFi-GAN generates the waveform from the latent — all trained end-to-end."
  },
  {
    "question": "What is the key advantage of HiFi-GAN over WaveNet as a vocoder?",
    "options": [
      "HiFi-GAN has higher audio quality in all cases",
      "HiFi-GAN is feed-forward (not autoregressive), making it 100-1000x faster at inference while matching or exceeding WaveNet quality",
      "HiFi-GAN does not require a Mel spectrogram input",
      "HiFi-GAN can be trained without paired data"
    ],
    "correct": 1,
    "explanation": "WaveNet generates one sample at a time autoregressively — quality is excellent but speed is ~1 second of audio per second of compute on GPU. HiFi-GAN uses transposed convolutions with adversarial training, generating the full waveform in one forward pass while maintaining comparable or better quality."
  },
  {
    "question": "How does zero-shot voice cloning work in modern TTS?",
    "options": [
      "The model fine-tunes on 3-10 seconds of target audio for each new voice",
      "A speaker encoder extracts a fixed-dimension embedding from reference audio, which conditions the TTS decoder — no fine-tuning needed",
      "It uses a separate GAN that imagines the target voice&#39;s timbre from text descriptions",
      "The model accesses a database of pre-stored voice profiles and selects the closest match"
    ],
    "correct": 1,
    "explanation": "Zero-shot voice cloning uses a speaker encoder (trained jointly with the TTS model or separately) to extract a speaker embedding from a few seconds of reference audio. This embedding is injected into the TTS decoder as a conditioning vector, biasing prosody, timbre, and speaking style toward the reference speaker without any fine-tuning."
  },
  {
    "question": "What is the difference between autoregressive and non-autoregressive TTS?",
    "options": [
      "Autoregressive TTS generates one audio frame at a time (slower, higher quality); non-autoregressive generates all frames in parallel (faster, controllable length)",
      "Autoregressive TTS runs on CPU; non-autoregressive requires GPU",
      "Autoregressive TTS cannot handle punctuation; non-autoregressive can",
      "Autoregressive TTS is only for single speakers; non-autoregressive supports multiple speakers"
    ],
    "correct": 0,
    "explanation": "Autoregressive TTS (Tacotron 2, VITS) generates frames sequentially, conditioning each frame on previous ones — better quality but slower, and prone to exposure bias and length instability. Non-autoregressive (FastSpeech 2) uses a duration predictor to expand text in parallel — much faster, stable, and controllable, but slightly lower quality."
  }
]'></div>

