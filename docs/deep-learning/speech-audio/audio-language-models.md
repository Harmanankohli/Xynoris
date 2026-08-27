---
title: "Audio Language Models"
tags:
  - speech-audio
  - "difficulty: advanced"
  - "company: meta"
  - "company: openai"
last_reviewed: 2026-07
---

# Audio Language Models

## TL;DR

Audio Language Models (Audio LMs) bring the autoregressive generation paradigm — the same approach behind GPT and LLaMA — to audio. The enabler is **neural audio codecs** (EnCodec, SNAC, DAC) that compress raw waveforms into discrete token sequences at ~75Hz, creating a "vocabulary of sound." Models like **AudioGen**, **MusicGen**, **VALL-E**, and **AudioLM** predict these tokens autoregressively, enabling text-to-audio, text-to-music, voice cloning, and audio continuation. The frontier is **unified multimodal generation** — one model that generates speech, music, sound effects, and text interleaved, with GPT-4o and Gemini 2.0 pioneering native speech understanding and generation at scale.

## Intuition

Think of neural audio codecs as ZIP compression for audio — but instead of producing bits, they produce discrete tokens that look like text tokens. An audio LM is a language model that speaks in these tokens. Just as GPT predicts the next word, AudioGen predicts the next audio token. The difference: audio has multiple parallel token streams (from Residual Vector Quantization), so you need to handle interleaved prediction across streams.

```mermaid
flowchart LR
    W[Raw Waveform\n16-48kHz] --> ENC[Encoder\n1D Convolutions]
    ENC --> LATENT[Latent\n75Hz]
    LATENT --> RVQ[Residual Vector\nQuantization]
    RVQ --> TOKENS["Discrete Tokens\nQ1, Q2, ..., Q8\nCodebook: 1024 each"]
    TOKENS --> AR_MODEL[Autoregressive\nTransformer]
    AR_MODEL --> PRED_TOKENS[Predicted Tokens]
    PRED_TOKENS --> DEC[Decoder]
    DEC --> W_OUT[Generated Waveform]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Deep Dives

### Residual Vector Quantization (RVQ)

RVQ is the core innovation that makes Audio LMs possible. It quantizes a latent vector into hierarchical discrete codes:

$$\mathbf{z} \approx \sum_{k=1}^{K} \mathbf{e}_{c_k}^{(k)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're trying to describe a color. First, you say "it's bluish-green." That's close
    but not exact. So you add a correction: "actually, a bit more teal." Then another correction:
    "with a tiny hint of grey." Each correction shrinks the gap. RVQ does the same with audio:
    the first quantizer picks the closest code for the full signal; the next quantizer encodes
    only the error left over; each subsequent quantizer refines the remainder. Stack K of these
    and you get an increasingly accurate reconstruction. The compressed form is just the list of
    which codebook entries you picked — like giving someone a recipe of corrections.

Operationally, this says: instead of one quantization step, use $K$ layers. The first quantizer captures the coarse structure, and each subsequent quantizer encodes the residual error from the previous layers.

| Symbol | Meaning |
|--------|---------|
| $\mathbf{z}$ | continuous latent vector |
| $K$ | number of quantizers (typically 8) |
| $\mathbf{e}_{c_k}^{(k)}$ | codebook entry $c_k$ in quantizer $k$ |
| $c_k$ | index into codebook $k$ |

**Mini-example:** Latent vector [0.42, -0.15, 0.88]. Q1 picks the closest entry in codebook 1, say [0.40, -0.10, 0.85]. Residual = [0.02, -0.05, 0.03]. Q2 quantizes this residual, say to [0.01, -0.04, 0.02]. Final representation: indices [c₁, c₂] from codebooks 1 and 2.

### EnCodec

Meta's EnCodec compresses audio at variable bitrates (1.5-24 kbps) depending on how many quantizers are used:

$$\mathcal{L}_{\text{EnCodec}} = \underbrace{\|\hat{x} - x\|_1}_{\text{reconstruction}} + \underbrace{\|\text{sg}[z] - e\|_2^2}_{\text{codebook commitment}} + \underbrace{\|z - \text{sg}[e]\|_2^2}_{\text{encoder commitment}} + \underbrace{\mathcal{L}_{\text{disc}}}_{\text{adversarial}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    EnCodec trains an encoder-decoder pair to compress and reconstruct audio. Its loss has four
    goals: (1) Reconstruction: the rebuilt audio should sound like the original (ℓ1 waveform
    distance). (2) Codebook commitment: the dictionary entries should move toward what the
    encoder produces (stop-gradient on encoder so only the codebook updates). (3) Encoder
    commitment: the encoder output should stay close to dictionary entries (stop-gradient on
    the codebook so only the encoder updates). The two commitment terms are like two people
    walking toward each other — they alternate who stands still and who moves. (4) Adversarial:
    a discriminator listens and says "real or fake" — forces perceptual quality beyond just
    waveform closeness.

What this means in practice: the reconstruction loss ($L_1$) ensures the decoded waveform sounds like the original. The codebook commitment loss pulls codebook entries toward the encoder output (stop-gradient on the encoder). The encoder commitment loss pulls the encoder toward the codebook. The adversarial loss from a discriminator improves perceptual quality.

| Symbol | Meaning |
|--------|---------|
| $\hat{x}$ | reconstructed waveform |
| $\text{sg}[\cdot]$ | stop-gradient operator |
| $z$ | encoder output (pre-quantization) |
| $e$ | matched codebook entry |
| $\mathcal{L}_{\text{disc}}$ | discriminator (GAN) loss |

**EnCodec parameters:**
- 24kHz input, 75Hz frame rate (320x compression in time)
- 4 convolutional encoder blocks, each downsampling 2x
- 8 quantizers × 1024 codebook size
- Bitrates: 1.5 kbps (1 quantizer) to 24 kbps (8 quantizers)
- A 60-second audio clip → 4,500 frames × 8 tokens = 36,000 discrete tokens

### SNAC (Sound Neural Audio Codec)

SNAC improves on EnCodec by using **hierarchical quantization with different frame rates** per quantizer layer:

| Quantizer | Frame Rate | Purpose |
|-----------|-----------|---------|
| Q1 | 75 Hz | Coarse structure (content) |
| Q2 | 150 Hz | Mid-level detail (timbre) |
| Q3-Q5 | 300 Hz | Fine detail (transients, noise) |

Higher quantizers operate at higher frame rates, capturing fine temporal detail without wasting capacity on coarse structure. This gives better quality at the same bitrate compared to uniform RVQ.

### Autoregressive Audio Generation

Given discrete audio tokens, training an Audio LM follows the same recipe as text LMs:

$$\mathcal{L} = -\sum_{t=1}^{T} \sum_{k=1}^{K} \log P(c_t^{(k)} \mid c_{<t}, c_t^{(<k)}, \text{condition})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Once audio is converted to a sequence of discrete codes (like words in a sentence), you
    train a language model on those codes the same way you'd train GPT on text. The loss says:
    at every timestep t and every quantizer layer k, how surprised was the model by the true
    code? If the model predicted a distribution and the right code had high probability, it
    takes a small loss. Conditioned on previous timesteps (c_{<t}) and lower-resolution codes
    at the same step (c_t^{(<k)}), the model learns to generate coherent, high-quality audio
    one token at a time — just like generating text word by word.

In plain terms: predict each quantizer code $c_t^{(k)}$ for each timestep $t$, conditioned on previous timesteps ($c_{<t}$), codes from lower quantizers at the same timestep ($c_t^{(<k)}$), and the conditioning signal (text prompt, audio prompt).

**Generation strategies:**
- **Flat prediction:** Flatten all quantizer streams into one sequence (Q1_t1, Q2_t1, ..., Q1_t2, Q2_t2, ...). Simple but long sequences.
- **Hierarchical prediction:** Predict Q1 autoregressively, then predict Q2 conditioned on Q1 (and Q1, Q2 → Q3), etc. Shorter effective sequence length.
- **Delayed modeling:** Predict Q1 at timestep t, Q2 at timestep t+1, etc. (skewed alignment). Introduces minimal latency.

### MusicGen

MusicGen generates music from text descriptions. Architecture highlights:

1. **EnCodec encoder + RVQ** compresses music at 24kHz, 75Hz frame rate, 4 quantizers
2. **Transformer decoder** with 1B parameters generates audio tokens
3. **Text conditioning** via cross-attention to a frozen T5 text encoder
4. **Delayed interleaving** for multi-stream token generation

### VALL-E and Voice Cloning

VALL-E is a "neural codec language model" for voice cloning. Given a 3-second audio prompt of a target speaker, it generates speech in that voice from text:

```mermaid
flowchart TD
    A[Reference Audio\n3 seconds] --> AC[EnCodec Encoder]
    AC --> AT[Audio Tokens\nReference]
    AT --> AR[Autoregressive\nModel]
    AR --> C[Coarse Tokens\nPrompt-conditioned]
    C --> NAR[Non-Autoregressive\nModel]
    NAR --> F[Fine Tokens]
    AT --> NAR
    T[Text] --> AR

linkStyle default stroke:#888,stroke-width:1.5px;
```

VALL-E uses two models: an autoregressive model that generates coarse tokens (Q1) conditioned on text and the reference audio, and a non-autoregressive model that generates fine tokens (Q2-Q8) conditioned on the coarse tokens and reference. The non-autoregressive generation of fine tokens is a key efficiency gain.

### AudioLDM and Latent Diffusion for Audio

Not all audio generation is autoregressive. **AudioLDM** applies latent diffusion to Mel spectrograms:

$$\mathbf{z}_0 \approx \text{Audio}[\text{VAE encoder}(\text{Mel})], \quad \mathbf{z}_t = \sqrt{\bar{\alpha}_t} \mathbf{z}_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$\mathcal{L} = \mathbb{E}_{t, \epsilon} \left[ \|\epsilon_\theta(\mathbf{z}_t, t, \text{text}) - \epsilon\|_2^2 \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    AudioLDM generates audio the same way Stable Diffusion generates images — just applied to
    Mel spectrograms instead. First, a VAE compresses the Mel spectrogram into a compact latent
    z₀. Training: add increasingly more noise to z₀ across timesteps T (the forward process
    makes z_T pure noise). Then train a network ε_θ to predict what noise was added at each
    step, conditioned on a text prompt. The loss just says: how close is the predicted noise
    to the actual noise? At generation time, start from pure noise, run the denoiser T times
    while conditioning on your text, decode the latent back to a Mel, and vocode it to audio.

Read this as: encode Mel spectrograms into a latent space, then train a diffusion model to denoise latents conditioned on text. The final latent is decoded to Mel, then vocoded to audio. This is the same architecture as latent diffusion for images (Stable Diffusion).

### Audio LLMs and GPT-4o Integration

The convergence of audio and text LMs follows three integration patterns. GPT-4o represents the most integrated pattern — a single Transformer that processes interleaved text and audio tokens with shared attention:

$$\text{Tokens} = [\text{text}_1, \text{audio}_1, \text{audio}_2, \text{text}_2, ...], \quad h = \text{Transformer}(\text{Tokens})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of having a separate speech-to-text system feeding into an LLM which then feeds into
    a text-to-speech system (three separate models), GPT-4o uses one Transformer that reads a
    mixed sequence of text tokens and audio tokens interleaved. When you speak, your voice becomes
    audio tokens appended to the sequence. The model attends over everything at once — prior text,
    prior audio, current audio — and produces output tokens that can be either text or audio.
    No handoff between models means lower latency, richer understanding (tone and emotion from
    audio, not just transcribed words), and joint optimization of the whole pipeline end-to-end.

No separate modality-specific encoder — the model learns cross-modal representations from the token sequence directly. This enables:
- Understand speech tone and emotion (not just content)
- Generate speech with appropriate prosody
- Handle interleaved text and audio input/output
- Real-time turn-taking without cascade latency

## Code Implementation

### EnCodec

```python
from encodec import EncodecModel
import torchaudio
import torch

# Load pre-trained EnCodec model
model = EncodecModel.encodec_model_24khz()
model.set_target_bandwidth(6.0)  # kbps (1.5, 3.0, 6.0, 12.0, 24.0)

waveform, sr = torchaudio.load("speech.wav")
if sr != 24000:
    waveform = torchaudio.functional.resample(waveform, sr, 24000)

# Encode to discrete tokens
with torch.no_grad():
    encoded = model.encode(waveform.unsqueeze(0))
    # encoded: tuple of (codes, scales)
    codes = encoded[0][0]  # shape: [1, n_quantizers, n_frames]
    # 6 kbps = 2 quantizers used
    print(f"Codes shape: {codes.shape}")  # [1, 2, ~565 frames for 30s audio]
    print(f"First 5 coarse codes: {codes[0, 0, :5].tolist()}")

# Decode back to audio
decoded = model.decode(encoded)  # [1, 1, T]
decoded_waveform = decoded.squeeze(0)

# Save reconstructed audio
torchaudio.save("reconstructed.wav", decoded_waveform, 24000)
```

### Audio Generation with MusicGen

```python
from transformers import AutoProcessor, MusicgenForConditionalGeneration
import torchaudio

processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")

# Generate from text description
inputs = processor(
    text=["80s pop track with bassy drums and synth pads"],
    padding=True,
    return_tensors="pt",
)

audio_values = model.generate(**inputs, max_new_tokens=256)
# audio_values: [1, 1, T] at 32kHz

torchaudio.save("generated_music.wav", audio_values[0], 32000)

# Generate with melody conditioning
melody, sr = torchaudio.load("melody_reference.wav")
inputs = processor(
    text=["jazz piano improvisation"],
    audio=melody,
    sampling_rate=sr,
    padding=True,
    return_tensors="pt",
)
audio_values = model.generate(**inputs, max_new_tokens=512)
```

### AudioLDM (Latent Diffusion)

```python
from diffusers import AudioLDMPipeline
import torch

pipe = AudioLDMPipeline.from_pretrained("cvssp/audioldm-s-full", torch_dtype=torch.float16)
pipe = pipe.to("cuda")

prompt = "Rain falling on a rooftop with distant thunder"
audio = pipe(
    prompt,
    num_inference_steps=50,
    audio_length_in_s=10.0,
).audios[0]  # [T] numpy array

import soundfile as sf
sf.write("rain_thunder.wav", audio, samplerate=16000)
```

### Audio LM Inference (Conceptual)

```python
class AudioLanguageModel:
    """Conceptual Audio LM — simplified for illustration."""
    def __init__(self, codec, transformer):
        self.codec = codec  # EnCodec model
        self.transformer = transformer  # GPT-style model

    @torch.no_grad()
    def generate(self, prompt_audio, text_condition, max_frames=500):
        # Encode prompt to tokens
        prompt_codes = self.codec.encode(prompt_audio)[0][0]  # [1, K, T]

        # Flatten or interleave for the transformer
        prompt_flat = self._interleave(prompt_codes)  # [1, T*K]

        # Autoregressive generation
        generated = prompt_flat
        for _ in range(max_frames - prompt_flat.shape[1]):
            logits = self.transformer(generated)
            next_token = torch.multinomial(torch.softmax(logits[:, -1, :], dim=-1), 1)
            generated = torch.cat([generated, next_token], dim=1)

        # De-interleave and decode
        output_codes = self._deinterleave(generated)
        output_audio = self.codec.decode(output_codes)
        return output_audio

    def _interleave(self, codes):
        # Flatten [B, K, T] → [B, T*K]
        B, K, T = codes.shape
        return codes.permute(0, 2, 1).reshape(B, T * K)

    def _deinterleave(self, tokens):
        # Reshape [B, T*K] → [B, K, T]
        B, TK = tokens.shape
        K = 8  # number of quantizers
        T = TK // K
        return tokens.reshape(B, T, K).permute(0, 2, 1)
```

## Interview Angle

- **"How do neural audio codecs enable Audio LMs?"** — They convert continuous waveforms into discrete tokens at a manageable rate (75Hz). Without them, you'd need to model 16,000 samples/second directly — 213x more tokens than text. RVQ gives a codebook-based vocabulary that fits the autoregressive paradigm.
- **"Compare EnCodec and SNAC."** — EnCodec uses uniform RVQ: all quantizers at the same frame rate (75Hz). SNAC uses hierarchical frame rates: coarse quantizer at 75Hz, finer ones at 150-300Hz. SNAC captures more detail for the same bitrate but requires more complex generation strategies.
- **"What's the trade-off between autoregressive and diffusion-based audio generation?"** — Autoregressive (MusicGen, VALL-E): flexible conditioning, good for long-form generation, but slower and prone to repetition. Diffusion (AudioLDM): high quality per sample, parallel generation, but requires iterative denoising (slower per step) and lacks temporal coherence for very long audio.
- **"How do Audio LMs handle multiple audio streams (speech + music + effects)?"** — Multi-stream embedding or separate codec for each source. Most current models handle one audio type. Multi-source generation is open research.
- **"Why is VALL-E's non-autoregressive fine token generation important?"** — Fine tokens (Q2-Q8) outnumber coarse tokens (Q1) by 7x. Generating them autoregressively would be 8x slower. The NAR approach generates all fine tokens in parallel, conditioned on coarse tokens, making inference practical.
- **"How do GPT-4o and Gemini handle audio natively?"** — They tokenize audio with a neural codec and interleave audio tokens with text tokens in the same Transformer. No modality-specific encoder or decoder — shared attention across text and audio. This enables understanding tone, emotion, and non-speech sounds.
- **"What are the evaluation metrics for Audio LMs?"** — FD (Fréchet Distance), KL divergence, CLAP score (text-audio alignment), MOS (human listening tests), and word error rate for speech intelligibility. None is universally accepted — human evaluation remains the gold standard.

## Common Mistakes

- **Confusing frame rate with sample rate.** EnCodec's 75Hz frame rate means 75 tokens per second, not 75 audio samples. Each token represents ~320 raw audio samples. The generation model operates on this compressed token stream.
- **Treating all quantizers equally.** The first quantizer carries the most information (coarse structure). Losing Q1 means unintelligible audio. Losing Q8 adds minor quality loss. Prioritize coarse tokens in generation and error handling.
- **Using too many or too few codebook entries.** 1024 entries per quantizer is the standard — too few causes quantization noise, too many makes the softmax over the output vocabulary expensive.
- **Assuming Audio LMs generalize to all audio types.** A model trained on speech fails at music. A model trained on music fails at sound effects. The audio distribution matters as much as text distribution in NLP.
- **Ignoring the computational cost.** Audio tokens at 75Hz × 8 quantizers = 600 tokens/second. A 30-second generation requires 18,000 tokens — comparable to generating an entire article. Long-form audio generation is expensive.

## Connections

- **→ [Audio Fundamentals](../speech-audio/audio-fundamentals.md):** Codecs replace spectrograms as the audio representation, but the underlying signal processing concepts are the same.
- **→ [Speech Recognition](../speech-audio/speech-recognition.md):** Audio LMs can perform ASR as one of many tasks in a unified model.
- **→ [Text-to-Speech](../speech-audio/text-to-speech.md):** VALL-E and similar models replace the acoustic-model + vocoder approach with direct codec language modeling.
- **→ [Voice Agents](../speech-audio/voice-agents.md):** Native speech-to-speech models (GPT-4o, Gemini) are Audio LMs deployed in voice agent pipelines.
- **→ [Speaker Recognition](../speech-audio/speaker-recognition.md):** Audio LMs implicitly learn speaker representations and can perform voice cloning.
- **→ [Multimodal Speech & Audio](../../genai/multimodal/speech-audio.md):** The overview covers EnCodec architecture and Audio LLM integration patterns.
- **→ [Vision-Language Models](../../genai/multimodal/vision-language-models.md):** Audio LMs follow the same adapter + LLM pattern, just with audio tokens instead of image patches.
- **→ [Diffusion Models](../../genai/multimodal/diffusion-models.md):** AudioLDM applies latent diffusion to Mel spectrograms — the same architecture as Stable Diffusion.

## References

- [Défossez et al., High Fidelity Neural Audio Compression (EnCodec, 2022)](https://arxiv.org/abs/2210.13438) — Meta's neural audio codec
- [Wang et al., Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers (VALL-E, 2023)](https://arxiv.org/abs/2301.02111) — VALL-E paper
- [Copet et al., Simple and Controllable Music Generation (MusicGen, 2023)](https://arxiv.org/abs/2306.05284) — MusicGen by Meta
- [Liu et al., AudioLDM: Text-to-Audio Generation with Latent Diffusion Models (2023)](https://arxiv.org/abs/2301.12503) — AudioLDM paper
- [Kumar et al., SNAC: High Fidelity Neural Audio Compression (2024)](https://arxiv.org/abs/2411.05815) — Improved neural codec

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What is Residual Vector Quantization (RVQ) and why is it important for Audio LMs?",
    "options": [
      "RVQ converts audio into a continuous vector space that can be sampled with diffusion models",
      "RVQ hierarchically quantizes a latent vector into multiple discrete codebook indices per timestep, creating a compact token representation that enables autoregressive modeling",
      "RVQ compresses the waveform using DCT coefficients, similar to JPEG for audio",
      "RVQ is a post-processing filter that removes quantization noise from audio"
    ],
    "correct": 1,
    "explanation": "RVQ applies K layers of vector quantization: the first captures coarse structure, each subsequent layer encodes the residual. This creates K discrete tokens per frame (e.g., 8 × 1024 codebook entries), giving rich representations that can be modeled autoregressively — enabling LLM-style audio generation."
  },
  {
    "question": "At what frame rate does EnCodec operate, and why does this matter for Audio LMs?",
    "options": [
      "16kHz, matching the standard speech sample rate — directly modeling raw samples",
      "75Hz, compressing ~320 raw audio samples into one token frame — making the sequence length manageable for Transformers",
      "24kHz, matching the audio output rate — generating one token per audio sample",
      "Variable, depending on the bitrate selected (1.5 to 24 kbps)"
    ],
    "correct": 1,
    "explanation": "EnCodec encodes at 75 frames per second. At 8 quantizers, that&#39;s 600 tokens/second — still high but manageable. Without compression, modeling 16,000 raw samples/second autoregressively would be 213x more tokens than text, making Transformer-based generation impractical."
  },
  {
    "question": "How does VALL-E achieve voice cloning with only 3 seconds of reference audio?",
    "options": [
      "It fine-tunes the entire model on the 3-second clip using few-shot learning",
      "It extracts a fixed speaker embedding from the reference audio and injects it into the autoregressive model, conditioning generation on both text and speaker characteristics",
      "It uses a database of pre-trained speaker profiles and selects the closest match to the 3-second clip",
      "It generates a synthetic speaker embedding by interpolating between known speakers"
    ],
    "correct": 1,
    "explanation": "VALL-E encodes the reference audio into EnCodec tokens and feeds them as a prompt to the autoregressive model. The model learns to continue the audio in the same voice, conditioned on text. A separate non-autoregressive model fills in fine detail tokens."
  },
  {
    "question": "What is the key architectural advantage of GPT-4o&#39;s native audio processing over cascade ASR+LLM+TTS?",
    "options": [
      "It uses a smaller model that runs faster on edge devices",
      "Shared attention over interleaved text and audio tokens preserves emotion, tone, and non-speech sounds — no information lost to intermediate text transcription",
      "It generates audio tokens directly at 16kHz without a codec, preserving full fidelity",
      "It requires no training — it uses zero-shot audio understanding from the text-only pretraining"
    ],
    "correct": 1,
    "explanation": "Native models process audio and text tokens in a shared Transformer with no modality-specific bottleneck. The model hears tone, emotion, background sounds, and speaking rate — information that ASR discards when converting to text. This enables natural conversation with appropriate prosody and emotional expression."
  },
  {
    "question": "What challenge does the \"delayed modeling\" strategy address in multi-stream audio generation?",
    "options": [
      "It reduces the memory footprint of the model by delaying certain computations",
      "It handles multiple RVQ quantizer streams by offsetting fine tokens by one timestep, avoiding the complexity of hierarchical or flat prediction",
      "It delays the start of audio generation until the full text prompt is processed",
      "It slows down generation deliberately to improve audio quality"
    ],
    "correct": 1,
    "explanation": "Delayed modeling (or &#39;shifted&#39; prediction) generates coarse token Q1 at timestep t, Q2 at t+1, etc. This effectively interleaves streams with a simple offset, avoiding expensive hierarchical prediction or flattened sequences. MusicGen uses this strategy for its 4-quantizer codec."
  }
]'></div>

