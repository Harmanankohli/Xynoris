---
title: "Sequence-to-Sequence Models"
tags:
  - nlp
  - classical-nlp
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Sequence-to-Sequence Models

Encoder-decoder architecture, teacher forcing, attention mechanisms, and beam search for sequence transduction tasks.

## TL;DR

**Sequence-to-sequence (seq2seq)** models take a sequence of inputs (e.g., a sentence in French) and produce a sequence of outputs (e.g., the English translation). The architecture has two parts: an **encoder** that reads the input and compresses it into a compact summary, and a **decoder** that generates the output word by word using that summary. Three critical tricks made this practical: **attention** — instead of squeezing all input information into one compact summary, let the decoder refer back to any part of the input at each output step; **teacher forcing** — during training, feed the decoder the correct previous word rather than its own (potentially wrong) previous guess, which makes training much faster; **beam search** — instead of committing to the single most likely next word at each step, keep several candidate outputs in parallel and pick the best complete sequence. Transformers now dominate sequence-to-sequence tasks, but the encoder-decoder pattern they use is the same idea.

## Intuition

Think of an RNN-based seq2seq model as a translator who first reads an entire sentence in French (encoder), writes a summary note in their head (context vector), then dictates the English translation from that note (decoder). The problem is that a single note can't hold all the details — especially for long sentences. Attention fixes this by letting the translator re-read the original French sentence at each English word they dictate, focusing on the relevant part. Teacher forcing is like having a coach correct each word immediately — "No, say 'I am' not 'I is'" — instead of waiting for the whole sentence. Beam search is like keeping several possible translations in mind, then picking the best complete one rather than committing to the first word greedily.

```mermaid
graph LR
    A["Input: x₁, x₂, ..., xₙ"] --> B["Encoder<br/>RNN / Transformer"]
    B --> C["Context / Encoder outputs"]
    C --> D["Decoder<br/>RNN / Transformer"]
    D --> E["Output: y₁, y₂, ..., yₘ"]
    C -.-> F["Attention mechanism<br/>(decoder peeks at encoder outputs)"]
    D --> G["Beam search<br/>maintains k hypotheses"]
    G --> E

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Encoder-Decoder Architecture

The encoder reads the input sequence and produces a sequence of hidden states. The decoder generates the output one token at a time, conditioned on the previous output token and the encoder's representation.

### RNN-Based Encoder

Each step updates the hidden state based on the current input and previous hidden state:

$$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to read one word at a time, updating a running summary. **x_t** is the current input word's embedding (a list of numbers representing the word). **h_{t-1}** is the previous summary. **W_{hh}** and **W_{xh}** are learned weight matrices that decide how much to keep from the old summary versus what the new word contributes. The **tanh** squishes the result between -1 and 1, keeping numbers from exploding. After reading all words, **h_T** (the last hidden state) is the final summary — but long sentences tend to push early words out of this summary.

### Attention Mechanism

Instead of compressing the entire input into one vector, attention lets the decoder access all encoder hidden states. At each decoding step, the decoder computes a context vector as a weighted sum of encoder states:

$$c_t = \sum_{i=1}^{n} \alpha_{t,i} h_i$$

This line isolates the intermediate quantity that the next equation solves or substitutes.



$$\alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_{k=1}^{n} \exp(e_{t,k})}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that the decoder gets to look back at the original sentence at each step, focusing on the most relevant words. **h_i** are the encoder's hidden states — one per input word. **e_{t,i}** is an attention score saying how relevant input word **i** is for generating output word **t**. The softmax turns these scores into **α_{t,i}**, a probability distribution over input positions. If α_{t,i} = 0.8 for position 3, the decoder is paying 80% of its attention to the third input word. The context vector **c_t** is the weighted mixture: mostly word 3, with traces of the others.

where $e_{t,i} = \text{score}(s_{t-1}, h_i)$ is a compatibility function. The additive (Bahdanau) attention computes:

$$e_{t,i} = v_a^\top \tanh(W_a s_{t-1} + U_a h_i)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Attention Mechanism, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


### Teacher Forcing

During training, the decoder receives the ground-truth token as the next input instead of its own prediction. This stabilizes training and accelerates convergence:

$$\mathcal{L} = -\sum_{t=1}^{T} \log P(y_t | y_{<t}, \mathbf{x})$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Teacher Forcing, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


During inference, the model uses its own predictions (autoregressive decoding). Scheduled sampling gradually mixes teacher forcing with model predictions to bridge this gap.

### Beam Search

Greedy decoding picks the highest-probability token at each step, which can lead to locally optimal but globally poor sequences. Beam search maintains $k$ (beam width) hypotheses at each step:

$$S_t = \{(y_1^{(i)}, \dots, y_t^{(i)}) : i = 1, \dots, k\}$$


At each step, expand all $k$ hypotheses by considering the top $k$ next tokens, then keep the $k$ highest-scoring sequences overall. Score normalization by length prevents bias toward short sequences:

$$\text{score}(\mathbf{y}) = \frac{1}{T^\alpha} \sum_{t=1}^{T} \log P(y_t | y_{<t}, \mathbf{x})$$


where $\alpha$ is the length penalty (typically 0.6–1.0).

## Key Equations

### Cross-Entropy Loss for Seq2Seq

The model is trained to maximize the log-likelihood of the target sequence given the source:

$$\mathcal{L} = -\frac{1}{N} \sum_{j=1}^{N} \sum_{t=1}^{T_j} \log P(y_t^{(j)} | y_{<t}^{(j)}, \mathbf{x}^{(j)})$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to average the negative log-probability of each correct output token across all examples and all positions. For each example **j**, the model predicts a probability for each possible next token at each time step **t**. The loss penalizes the model based on how much probability it assigned to the actual correct token — if it was confident (near 1.0), the log is near 0 and the loss is small; if it was confident in the wrong token (probability near 0 for the correct one), the loss is huge. Summing over all time steps and averaging over all examples gives the total training objective.

## Code Implementation

### RNN Seq2Seq with Attention (PyTorch)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.embedding(x)
        outputs, hidden = self.rnn(embedded)
        # outputs: (batch, seq_len, hidden_dim)
        # hidden: (1, batch, hidden_dim)
        return outputs, hidden


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W_a = nn.Linear(hidden_dim, hidden_dim)
        self.U_a = nn.Linear(hidden_dim, hidden_dim)
        self.v_a = nn.Linear(hidden_dim, 1)

    def forward(self, decoder_hidden, encoder_outputs):
        # decoder_hidden: (batch, hidden_dim)
        # encoder_outputs: (batch, seq_len, hidden_dim)
        seq_len = encoder_outputs.size(1)
        decoder_hidden = decoder_hidden.unsqueeze(1).repeat(1, seq_len, 1)
        energy = torch.tanh(self.W_a(decoder_hidden) + self.U_a(encoder_outputs))
        attention = self.v_a(energy).squeeze(-1)
        return F.softmax(attention, dim=1)


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.GRU(embed_dim + hidden_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.attention = BahdanauAttention(hidden_dim)

    def forward(self, x, decoder_hidden, encoder_outputs):
        # x: (batch, 1) — current token
        embedded = self.embedding(x)
        context_weights = self.attention(decoder_hidden[-1], encoder_outputs)
        context = torch.bmm(context_weights.unsqueeze(1), encoder_outputs)
        rnn_input = torch.cat([embedded, context], dim=2)
        output, hidden = self.rnn(rnn_input, decoder_hidden)
        prediction = self.fc(output.squeeze(1))
        return prediction, hidden


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size, trg_len = trg.shape
        trg_vocab_size = self.decoder.fc.out_features
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)

        encoder_outputs, hidden = self.encoder(src)
        decoder_input = trg[:, 0].unsqueeze(1)

        for t in range(1, trg_len):
            output, hidden = self.decoder(decoder_input, hidden, encoder_outputs)
            outputs[:, t] = output
            use_teacher_forcing = torch.rand(1).item() < teacher_forcing_ratio
            top1 = output.argmax(1)
            decoder_input = trg[:, t].unsqueeze(1) if use_teacher_forcing else top1.unsqueeze(1)

        return outputs
```

### Beam Search Decoding

```python
import torch

def beam_search_decode(model, src, max_len, beam_width=3, alpha=0.7):
    model.eval()
    with torch.no_grad():
        encoder_outputs, hidden = model.encoder(src)
        # Initialize beam: (sequence, log_prob, hidden)
        beam = [(torch.tensor([], dtype=torch.long), 0.0, hidden)]

        for _ in range(max_len):
            candidates = []
            for seq, score, dec_hidden in beam:
                if len(seq) > 0 and seq[-1].item() == 2:  # EOS token
                    candidates.append((seq, score, dec_hidden))
                    continue
                decoder_input = seq[-1:].unsqueeze(0) if len(seq) > 0 else \
                    torch.tensor([[0]], dtype=torch.long)  # SOS token
                output, new_hidden = model.decoder(decoder_input, dec_hidden, encoder_outputs)
                log_probs = torch.log_softmax(output, dim=1)
                topk_probs, topk_idx = log_probs.topk(beam_width)
                for i in range(beam_width):
                    new_seq = torch.cat([seq, topk_idx[0][i].unsqueeze(0)])
                    new_score = score + topk_probs[0][i].item()
                    candidates.append((new_seq, new_score, new_hidden))

            # Keep top k candidates by score normalized by length
            beam = sorted(candidates, key=lambda x: x[1] / (len(x[0]) ** alpha),
                          reverse=True)[:beam_width]

            if all(len(seq) > 0 and seq[-1].item() == 2 for seq, _, _ in beam):
                break

        return beam[0][0].tolist()
```

## Interview Angle

- "Explain the encoder-decoder architecture and why attention was necessary." — The encoder compresses the input into a fixed-length context vector, which becomes a bottleneck for long sequences. Attention provides direct access to all encoder states, removing the bottleneck.
- "What is teacher forcing and why is it used? What are its downsides?" — Teacher forcing feeds ground-truth tokens during training to stabilize and accelerate convergence. The downside is exposure bias: the model never sees its own errors during training, causing error accumulation at inference time.
- "Compare greedy decoding, beam search, and sampling for sequence generation." — Greedy is fast but locally optimal. Beam search trades speed for quality by maintaining k hypotheses. Sampling introduces stochasticity for creative tasks.
- "How would you handle out-of-vocabulary words in seq2seq?" — Use subword tokenization (BPE, WordPiece) instead of word-level vocabularies. Copy mechanisms can also copy rare words from the source.
- "What is scheduled sampling and why does it help?" — Scheduled sampling gradually reduces teacher forcing probability during training, exposing the model to its own errors. This bridges the gap between training and inference.
- "How does the Transformer's seq2seq architecture differ from RNN-based?" — The Transformer uses self-attention instead of recurrence, enabling parallel computation and better long-range dependencies. The encoder-decoder attention in the decoder replaces cross-attention in RNN seq2seq.
- "What is the effect of beam width on translation quality and speed?" — Wider beams produce better translations but are slower. Beyond width 5-10, returns diminish significantly. Length normalization is essential to prevent bias toward short sequences.

## Common Mistakes & Misconceptions

- **Mistake:** Using too small a beam width. A beam width of 1 (greedy) often produces the most generic continuation. Width 3-5 is a good starting point.
- **Mistake:** Forgetting length normalization in beam search. Without it, the decoder favors shorter sequences because they accumulate fewer log-probability scores (which are negative).
- **Mistake:** Assuming teacher forcing is optimal at ratio 1.0 throughout training. The model never learns to recover from its own errors. Scheduled sampling or professor forcing can help.
- **Mistake:** Treating the final encoder hidden state as sufficient context. For long sequences, information about early tokens is lost. Attention is not optional — it's essential.
- **Mistake:** Using word-level vocabularies without OOV handling. Subword tokenization (BPE) is the default for production seq2seq systems.

## Connections

- **[Machine Translation](machine-translation.md)**: Seq2seq with attention was originally developed for machine translation and remains the core architecture for neural MT.
- **[Transformers](../../deep-learning/architectures/transformers.md)**: The Transformer replaced RNN-based seq2seq, using self-attention and cross-attention instead of recurrence.
- **[Attention Mechanisms](../../deep-learning/architectures/attention-mechanisms.md)**: Attention is the key innovation that made seq2seq practical for long sequences.
- **[Text Summarization](summarization.md)**: Seq2seq with attention is the standard approach for abstractive summarization.
- **[T5 Encoder-Decoder](../language-models/t5-encoder-decoder.md)**: T5 frames every NLP task as a text-to-text problem using the encoder-decoder paradigm.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why was attention necessary for seq2seq models?", "options": ["Attention was not necessary", "The fixed-length context vector in basic seq2seq becomes a bottleneck for long sequences; attention provides direct access to all encoder hidden states", "Attention only helps with short sequences", "Attention reduces the number of parameters"], "correct": 1, "explanation": "A single context vector must compress the entire input sequence, and long sequences lose information about early tokens. Attention lets the decoder access all encoder states directly."}, {"question": "What is exposure bias in teacher forcing?", "options": ["The model is exposed to too much data", "During training, the model receives ground-truth tokens and never sees its own errors, but during inference it feeds its own predictions, causing error accumulation", "The bias toward shorter sequences in beam search", "The bias from using a small vocabulary"], "correct": 1, "explanation": "Teacher forcing trains with ground-truth inputs at each step, so the model learns conditioned on correct context. At inference, errors compound because the model must condition on potentially wrong previous predictions."}, {"question": "How does beam search improve over greedy decoding?", "options": ["Beam search is always faster", "Beam search maintains k hypotheses at each step, reducing the chance of committing early to a locally optimal but globally poor path", "Beam search eliminates the need for a decoder", "Beam search uses more data"], "correct": 1, "explanation": "Greedy decoding picks the single best next token at each step, which can lead to poor long sequences. Beam search keeps multiple partial hypotheses, selecting the globally best complete sequence."}, {"question": "What is the effect of increasing beam width?", "options": ["Beam width has no effect on quality", "Wider beams generally improve translation quality but with diminishing returns beyond width 5-10, at increasing computational cost", "Wider beams always decrease quality", "Beam width only affects training"], "correct": 1, "explanation": "Quality improves rapidly from width 1 to 5, then plateaus. Each additional hypothesis multiplies computation linearly."}, {"question": "What is scheduled sampling in seq2seq training?", "options": ["Sampling training data at scheduled intervals", "Gradually reducing teacher forcing probability during training so the model learns to recover from its own errors", "A sampling technique for beam search", "Sampling words from the training vocabulary"], "correct": 1, "explanation": "Scheduled sampling starts with full teacher forcing and gradually mixes in model-generated tokens, bridging the gap between training and inference conditions."}]'></div>

<div class="flashcard-deck" data-deck-id="sequence-to-sequence" data-cards='[
  {"front": "What problem does attention solve in seq2seq?", "back": "The fixed-length context vector bottleneck. Attention lets the decoder access all encoder hidden states, not just the final one."},
  {"front": "What is teacher forcing?", "back": "Feeding ground-truth tokens as input to the decoder during training instead of the model\'s own predictions. Accelerates convergence but causes exposure bias."},
  {"front": "What is exposure bias?", "back": "The gap between training (ground-truth inputs) and inference (model-generated inputs). Models never learn to recover from their own errors."},
  {"front": "How does beam search work?", "back": "Maintains k partial hypotheses. At each step, expands all k by the top k next tokens, selects the k highest-scoring sequences, optionally with length normalization."},
  {"front": "Why do we need length normalization in beam search?", "back": "Without it, shorter sequences are favored because they accumulate fewer negative log-probability scores."},
  {"front": "What is Bahdanau (additive) attention?", "back": "An attention mechanism that computes scores using a feed-forward network: e_{t,i} = v_a^T tanh(W_a s_{t-1} + U_a h_i)."}
]'></div>

