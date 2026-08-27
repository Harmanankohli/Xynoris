---
title: "Speech Recognition"
tags:
  - speech-audio
  - "difficulty: intermediate"
  - "company: openai"
  - "company: google"
last_reviewed: 2026-07
---

# Speech Recognition

## TL;DR

Automatic Speech Recognition (ASR) transcribes audio to text. Three dominant architectures exist: **CTC** (simple, monotonic alignment, needs external LM), **encoder-decoder attention** (Whisper: accurate but non-streaming), and **RNN-Transducer** (streaming + accurate, used in production). **Whisper** set the standard with 680K hours of weak supervision and multi-task training. The field is converging on end-to-end models with 2-5% WER on clean English speech. Streaming ASR for real-time applications requires specialized architectures — RNN-T and monotonic attention variants dominate.

## Intuition

ASR is a court stenographer: listen to the audio, write down the words. The hard part is **alignment** — you don't know which part of the audio corresponds to which word, or even how many words there are. CTC handles this by producing labels at every timestep and collapsing repeats plus blanks. Attention models learn the alignment implicitly. Transducers combine the streaming capability of CTC with the accuracy of attention.

```mermaid
flowchart LR
    A[Audio] --> FE[Feature\nExtractor]
    FE --> ENC[Encoder]
    ENC --> ALIGN[Alignment\nMechanism]
    ALIGN --> DEC[Decoder]
    DEC --> T[Text]
    subgraph CTC
        ENC -->|per-timestep| CTC_L[CTC Loss]
    end
    subgraph Attention
        ENC -->|cross-attention| ATT_DEC[Transformer Decoder]
    end
    subgraph Transducer
        ENC --> JOINT[Joint Network]
        PRED[Prediction Network] --> JOINT
        JOINT --> TRANS_OUT[Output]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Deep Dives

### Connectionist Temporal Classification (CTC)

CTC solves the alignment problem by allowing the model to output a label at every input timestep, including a **blank token** (-) for silence or between-phoneme transitions:

$$P(y \mid x) = \sum_{\pi \in \mathcal{B}^{-1}(y)} \prod_{t=1}^{T} P(\pi_t \mid x)$$

Read this as: sum over all possible alignment paths $\pi$ that collapse to the target sequence $y$, where each path's probability is the product of timestep-wise label probabilities. The CTC loss is the negative log of this sum.

| Symbol | Meaning |
|--------|---------|
| $x$ | input audio (or features) |
| $y$ | target text sequence |
| $\pi$ | an alignment path of length $T$ (same as input) |
| $\mathcal{B}$ | collapsing function: remove blanks, merge consecutive repeats |
| $T$ | number of input timesteps |

**Mini-example:** Audio of "cat" has 5 frames. CTC path $\pi = [k, a, t, -, t]$ collapses via $\mathcal{B}$ to "kat". Another path $\pi = [-, k, a, t, t]$ also gives "kat". CTC sums over both and learns which paths are likely.

???+ eli5 "🧸 Explain Like I'm 5"
    CTC is like a child copying letters from a blackboard. The child looks at the board (audio), then writes one letter per heartbeat on their paper, but they're allowed to write nothing (a blank) or repeat letters. The rule for grading: cross out all blanks, then merge any same-letter runs into one. So "c—caaa—t—tt" becomes "cat". The child doesn't know exactly which heartbeat matches which letter, but CTC says: "try every possible mapping, and we'll sum up how likely each one is."

### CTC Training Loss


This equation gives the formal version of the idea in CTC Training Loss.

$$\mathcal{L}_{\text{CTC}} = -\log \sum_{\pi \in \mathcal{B}^{-1}(y)} \prod_{t=1}^{T} P(\pi_t \mid x)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Suppose you say "cat" and the audio has 10 frames. How many ways can the letters c-a-t
    be spread across 10 frames with optional blanks between them? Many: c-c-a-a-t-t, c-a-t-
    t-t-t, etc. Each frame independently predicts a label, and CTC sums the probability of
    all the valid alignments that collapse to "cat" when you remove blanks and repeats. The
    probability of each alignment is the product of per-frame predictions. The loss is the
    negative log of that sum — training pushes the network to assign high probability to at
    least one valid alignment. The clever part: you never need to specify which alignment is
    "correct." CTC lets the network figure out the best timing automatically.

In plain terms, for each possible alignment, multiply the probabilities at each timestep, then sum all alignments, then take the negative log. This is computed efficiently via dynamic programming (forward-backward algorithm) — enumerating all paths is exponential.

| Symbol | Meaning |
|--------|---------|
| $\mathcal{L}_{\text{CTC}}$ | CTC loss value |
| $\mathcal{B}^{-1}(y)$ | set of all possible alignments for target $y$ |
| $\pi_t$ | label at timestep $t$ |

### Encoder-Decoder Attention (Whisper)

Whisper uses a Transformer encoder-decoder trained with autoregressive decoding and special tokens:

$$\mathcal{L}_{\text{Whisper}} = -\sum_{t=1}^{T} \log P(y_t \mid y_{<t}, x_{\text{audio}})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Whisper uses teacher-forced sequence-to-sequence training — the same loss as a language
    model, but conditioned on audio. At each step t, the model receives all previous correct
    tokens y_{<t} AND the encoded audio, and must predict the next token y_t. The loss is
    the average negative log-probability of predicting each correct token. Unlike CTC, there
    are no blank tokens and no alignment ambiguity — Whisper is trained with ground-truth
    word-level timestamps, so it knows exactly when each word was spoken. The special tokens
    (<|en|>, <|transcribe|>, etc.) are just extra tokens prepended to the sequence, letting
    one model handle dozens of tasks and languages within the same training loss.

Operationally, predict each token given all previous tokens and the full audio context. Special tokens (`<|en|>`, `<|transcribe|>`, `<|0.00|>`) condition the model on task, language, and timestamps — one model handles transcription, translation, language ID, and timestamp prediction.

| Symbol | Meaning |
|--------|---------|
| $y_t$ | token at position $t$ (text or special token) |
| $y_{<t}$ | all tokens before $t$ |
| $x_{\text{audio}}$ | log-Mel spectrogram input |

**Key design choices:**
- 30-second input chunks: longer audio is processed by sliding the window with overlap
- 80-band log-Mel spectrogram input (same as fundamental audio features)
- Multi-task training via special token conditioning — no separate task-specific heads
- Scale: 680K hours → 5 model sizes (tiny: 39M to large: 1.55B parameters)

### RNN-Transducer (RNN-T)

RNN-T adds a **prediction network** (a small LSTM that predicts the next label from previous non-blank labels) and a **joint network** that combines encoder and prediction outputs:

$$P(y \mid x) = \text{softmax}(\text{joint}(h_t^{\text{enc}}, h_{u}^{\text{pred}}))$$

???+ eli5 "🧸 Explain Like I'm 5"
    RNN-T runs two networks in parallel: an encoder that reads audio frames (h_t^enc — "what
    I'm hearing right now") and a prediction network that reads previously emitted tokens
    (h_u^pred — "what I've said so far"). A joint network merges them and predicts the next
    action: emit a real token (advance both the audio and transcript position) or emit a blank
    (advance only the audio, "still processing this frame"). Unlike CTC, the prediction network
    gives RNN-T a language model component — it conditions future predictions on what's already
    been recognized, making it much better at getting rare words right because their context
    constrains the prediction. RNN-T is the dominant model for on-device streaming ASR.

What this means in practice: at each timestep, the encoder output $h_t^{\text{enc}}$ (what was heard) is combined with the prediction network output $h_u^{\text{pred}}$ (what was said so far). The joint network decides: output a label or a blank and move to the next timestep? Output nothing or stay on the same timestep?

**Mini-example:** At frame 5 of audio "hello", the encoder says "this sounds like 'l'". The prediction network has emitted "hel" so far. The joint network combines both signals: high probability for 'l' again (it's a double-l sound), or blank to move on.

## Code Implementation

### CTC with Wav2Vec 2.0

```python
import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")

# Load and resample audio
waveform, sr = torchaudio.load("audio.wav")
if sr != 16000:
    waveform = torchaudio.functional.resample(waveform, sr, 16000)

# Process
inputs = processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt")
with torch.no_grad():
    logits = model(inputs.input_values).logits  # [batch, time, vocab]

# Decode with CTC
predicted_ids = torch.argmax(logits, dim=-1)
transcription = processor.batch_decode(predicted_ids)[0]

# With language model (via kenlm)
transcription_with_lm = processor.batch_decode(
    predicted_ids,
    output_offsets=True,
).text[0]
print(transcription)
```

### Whisper

```python
import whisper

model = whisper.load_model("medium")  # or "large-v3"

# Basic transcription
result = model.transcribe("audio.mp3", language="en")
print(result["text"])

# With word-level timestamps
result = model.transcribe("audio.mp3", word_timestamps=True)
for segment in result["segments"]:
    for word in segment["words"]:
        print(f"{word['word']:10s} {word['start']:.2f}s - {word['end']:.2f}s")

# Multi-language transcription
result = model.transcribe("german_audio.mp3", language="de")
print(f"German: {result['text']}")

# Translation to English
result = model.transcribe("french_audio.mp3", task="translate")
print(f"English translation: {result['text']}")

# Chunked processing for long audio (>30s)
result = model.transcribe("long_podcast.mp3", chunk_length=30, stride_length=5)
```

### Streaming ASR with RNN-T (PyTorch)

```python
import torch
import torch.nn as nn

class RNNTLoss(nn.Module):
    """Simplified RNN-T loss for illustration."""
    def forward(self, logits, targets, input_lengths, target_lengths):
        return torch.nn.functional.rnn_t_loss(
            logits, targets, input_lengths, target_lengths,
            blank=0, reduction="mean"
        )

class StreamingRNNT(nn.Module):
    def __init__(self, input_dim=80, vocab_size=50, hidden_dim=512):
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True, bidirectional=False)
        self.predictor = nn.LSTM(vocab_size, hidden_dim, batch_first=True)
        self.joint = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, audio_features, prev_tokens):
        enc_out, _ = self.encoder(audio_features)           # [B, T, H]
        pred_out, _ = self.predictor(prev_tokens)            # [B, U, H]
        enc_out = enc_out.unsqueeze(2).expand(-1, -1, pred_out.size(1), -1)
        pred_out = pred_out.unsqueeze(1).expand(-1, enc_out.size(1), -1, -1)
        joint = torch.tanh(enc_out + pred_out)
        logits = self.joint(joint)
        return logits  # [B, T, U, vocab]

# Usage: processed frame-by-frame in streaming mode
# For each input timestep, the model either emits a label or emits blank
```

## Interview Angle

- **"Compare CTC, attention, and transducer ASR."** — CTC: simple, fast training, needs external LM, assumes monotonic alignment. Attention: best accuracy, non-streaming, quadratic attention cost. Transducer: streaming + accurate, used in production (Google Assistant), more complex training.
- **"Why does Whisper work so well?"** — Scale (680K hours, not curated), weak supervision (internet audio with noisy transcripts — the noise averages out at scale), multi-task training (transcription, translation, timestamps share representations), deliberate architecture (encoder-decoder with no streaming requirement).
- **"How does streaming ASR work?"** — CTC naturally supports streaming (per-timestep outputs). RNN-T is better because it handles output conditioning. Whisper streaming requires chunked processing with overlap. Monotonic attention variants like MoChA offer streaming + attention quality.
- **"What is WER and why does it matter?"** — Word Error Rate = (substitutions + insertions + deletions) / reference words. A WER of 5% means 95% of words are correct. But WER treats all errors equally — swapping "there" for "their" is a different severity than "turn left" vs. "turn right".
- **"How do you handle out-of-vocabulary words?"** — Subword tokenization (BPE, SentencePiece) handles most OOV. For named entities, an external entity linker or pronunciation lexicon helps. Whisper uses byte-level BPE with ~50K tokens.
- **"What's the trade-off between model size and inference speed?"** — Whisper large-v3 (1.55B) achieves ~2% WER on LibriSpeech clean but runs at ~0.5x real-time on GPU. Tiny (39M) runs at 10x real-time but gets ~8% WER. The choice depends on your latency budget and hardware.
- **"How do you adapt ASR to a new domain (medical, legal, noisy environments)?"** — Fine-tuning on domain data (even 10-100 hours helps), adding domain-specific language model, data augmentation (noise, reverberation, speed perturbation), and accent-specific fine-tuning.

## Common Mistakes

- **Using offline models for streaming tasks.** Whisper processes 30-second chunks and has bidirectional attention. For streaming, you need unidirectional or chunked attention.
- **Ignoring punctuation and formatting.** ASR output is lowercase with no punctuation by default. For downstream NLP, you need a punctuation restoration model or prompt engineering for Whisper.
- **Not handling speaker diarization.** ASR tells you the words, not who said them. For meetings, you need a separate speaker diarization system.
- **Assuming WER translates directly to user satisfaction.** A 3% WER on clean audio can jump to 30% on noisy microphone input. Test on your actual distribution.
- **Forgetting to normalize audio.** Loudness normalization, sample rate matching, and channel conversion are not optional. Mismatched preprocessing silently doubles your error rate.

## Connections

- **→ [Audio Fundamentals](../speech-audio/audio-fundamentals.md):** ASR starts with log-Mel spectrograms — the standard input for every model here.
- **→ [Text-to-Speech](../speech-audio/text-to-speech.md):** TTS is the inverse problem. Sequence-to-sequence architectures face similar alignment challenges.
- **→ [Voice Agents](../speech-audio/voice-agents.md):** Streaming ASR is the first stage in any real-time voice pipeline.
- **→ [Audio Language Models](../speech-audio/audio-language-models.md):** Audio LMs blur the line — they do ASR, TTS, and generation in a single framework.
- **→ [Multimodal Speech & Audio](../../genai/multimodal/speech-audio.md):** The overview page covers Whisper's architecture and the CTC loss formula.

## References

- [Graves et al., Connectionist Temporal Classification (2006)](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — Original CTC paper
- [Radford et al., Robust Speech Recognition via Large-Scale Weak Supervision (Whisper, 2023)](https://cdn.openai.com/papers/whisper.pdf) — Whisper paper
- [Wav2Vec 2.0: A Framework for Self-Supervised Learning of Speech Representations (Baevski et al., 2020)](https://arxiv.org/abs/2006.11477) — Self-supervised ASR
- [SpeechBrain: A PyTorch Speech Toolkit](https://speechbrain.github.io/) — Open-source ASR toolkit

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What is the key difference between CTC and attention-based ASR alignment?",
    "options": [
      "CTC uses convolutional layers while attention uses recurrent layers",
      "CTC enforces monotonic alignment with blank tokens; attention learns soft non-monotonic alignment via cross-attention",
      "CTC requires a language model while attention does not",
      "CTC processes raw waveforms while attention processes spectrograms"
    ],
    "correct": 1,
    "explanation": "CTC assumes monotonic alignment — each output token corresponds to a forward-moving position, with blank tokens for gaps. Attention-based models learn soft alignment via cross-attention, allowing the decoder to attend to any part of the input for each output token, enabling better accuracy at the cost of streaming capability."
  },
  {
    "question": "Why can Whisper handle multiple tasks (transcription, translation, language detection, timestamps) with one model?",
    "options": [
      "It has separate output heads for each task that are trained independently",
      "It uses special tokens like <|transcribe|> and <|en|> to condition the decoder on the task, sharing representations across tasks",
      "It first detects the language, then selects a task-specific submodel",
      "It uses a mixture-of-experts architecture where each expert handles a different task"
    ],
    "correct": 1,
    "explanation": "Whisper prepends special tokens to the decoder input — <|startoftranscript|>, <|en|>, <|transcribe|> — which condition the autoregressive decoder on the desired task and language. The same encoder-decoder weights handle all tasks, enabling cross-task representation sharing."
  },
  {
    "question": "In CTC, what does the blank token represent?",
    "options": [
      "A pause in speech that should appear in the final transcript",
      "A token that allows the model to output nothing at a given timestep, enabling alignment between input length and shorter output length",
      "An end-of-sequence marker",
      "A separator between speaker turns"
    ],
    "correct": 1,
    "explanation": "The blank token is CTC&#39;s mechanism for handling the mismatch between input length (many frames) and output length (fewer text tokens). It lets the model output &#39;nothing&#39; at frames that don&#39;t correspond to a phoneme/character, then the merging step collapses repeats and removes blanks."
  },
  {
    "question": "What is a key limitation of using Whisper for real-time streaming ASR?",
    "options": [
      "It requires a GPU and cannot run on CPU",
      "It processes audio in 30-second chunks with bidirectional attention, making it unsuitable for real-time streaming without special chunked processing",
      "It has a built-in 5-second processing delay that cannot be reduced",
      "It can only process audio files, not microphone streams"
    ],
    "correct": 1,
    "explanation": "Whisper&#39;s encoder uses bidirectional attention over the full 30-second context window, so it can&#39;t output anything until the chunk is complete. Streaming requires unidirectional or chunked attention (like RNN-T) or overlap-based chunking strategies (like Voice Activity Detection + sliding window)."
  },
  {
    "question": "How does an RNN-Transducer differ architecturally from CTC?",
    "options": [
      "RNN-T uses only an encoder while CTC uses encoder-decoder",
      "RNN-T adds a prediction network (for emitted tokens so far) and a joint network that combines encoder and prediction outputs, enabling better language modeling within the ASR model",
      "RNN-T is strictly offline while CTC supports streaming",
      "RNN-T does not use blank tokens"
    ],
    "correct": 1,
    "explanation": "RNN-T extends CTC with a prediction network (conditions on previously emitted non-blank labels like a language model) and a joint network that fuses encoder (audio) and prediction (text) representations. This gives stronger context modeling without sacrificing streaming capability, making it the standard for production streaming ASR."
  }
]'></div>

