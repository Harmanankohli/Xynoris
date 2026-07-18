---
title: "Machine Translation"
tags:
  - nlp
  - classical-nlp
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Machine Translation

Statistical and neural machine translation approaches, transformer-based NMT, BLEU evaluation, and multilingual translation systems.

## TL;DR

Machine translation (MT) automatically translates text between languages, evolving through three eras: rule-based (hand-crafted grammar and lexicon rules), statistical (SMT — phrase tables learned from parallel corpora with noisy-channel models), and neural (NMT — end-to-end deep learning). NMT, particularly transformer-based models, now dominates. The Transformer's self-attention mechanism captures long-range dependencies across languages, making it the standard architecture. BLEU (Bilingual Evaluation Understudy) measures n-gram precision against reference translations. Current state-of-the-art systems use large multilingual models (NLLB, M2M-100) that translate between hundreds of languages without English as a pivot.

## Intuition

Think of statistical MT as a translator who learns by memorizing a massive bilingual phrase book. When translating "I have a cat" to French, they look up each phrase — "I have" → "j'ai", "a cat" → "un chat" — then reorder them according to language-specific rules. Neural MT is like a translator who reads the entire sentence, understands its meaning, and expresses that meaning in the target language. They don't memorize phrases — they've internalized how language works. BLEU is like a language teacher comparing the student's translation to an official answer, counting how many words and phrases match.

```mermaid
graph LR
    A["Source text"] --> B{MT Paradigm}
    B --> C["Statistical MT<br/>Phrase tables + LM"]
    B --> D["Neural MT<br/>Transformer"]
    C --> E["Decode via<br/>noisy-channel model"]
    D --> F["End-to-end<br/>autoregressive decoding"]
    E --> G["Target text"]
    F --> G
    G --> H["BLEU evaluation<br/>n-gram precision"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Statistical Machine Translation (SMT)

SMT uses the noisy-channel model. Given a source sentence $f$ and target sentence $e$:

$$ e^* = \arg\max_e P(e | f) = \arg\max_e P(f | e) P(e) $$

???+ eli5 "🧸 Explain Like I'm 5"
    The noisy-channel model flips the question: instead of asking "given French f, what's the best
    English e?", it asks "which English e is most likely to have produced this French f?" You multiply
    two things: the translation model P(f|e) (how likely would e get translated to f?) and the
    language model P(e) (how natural does e sound in English?). A fluent English sentence that matches
    the French well wins. This decomposition lets you train the translation model on parallel text and
    the language model on English text separately.

- $P(f|e)$: translation model — probability that source $f$ is the translation of target $e$, learned from parallel corpora.
- $P(e)$: language model — probability that $e$ is a fluent sentence in the target language.

Phrase-based SMT decomposes $P(f|e)$ into phrase-level translation probabilities:

$$ P(f | e) = \prod_{i} \phi(\bar{f}_i | \bar{e}_i) d(\text{position}_i) $$


where $\phi(\bar{f}_i | \bar{e}_i)$ is the phrase translation probability for phrase pair $(\bar{f}_i, \bar{e}_i)$ and $d(\cdot)$ is a distortion model for reordering.

### Neural Machine Translation (NMT)

NMT uses an encoder-decoder architecture to directly model $P(e | f)$:

$$ P(e | f) = \prod_{t=1}^{T} P(e_t | e_{<t}, f) $$


The Transformer NMT model uses multi-head self-attention in both encoder and decoder:

$$ \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V $$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that every word in the sentence looks at every other word to figure out what's important and what modifies what. **Q** (queries) is what each word is looking for. **K** (keys) is what each word offers. **V** (values) is the actual information each word carries. The dot product **QK^T** measures how relevant each word is to every other word — the more relevant, the higher the score. The **√d_k** scaling prevents these scores from getting huge (which would make softmax gradients disappear). The result is a weighted mixture where each word's new representation is a blend of all words, weighted by relevance. In translation, this lets "it" in English attend to the correct French masculine/feminine noun.

### Label Smoothing

NMT training uses label smoothing to prevent overconfidence:

$$ q_{\text{smooth}}(y_t) = (1 - \epsilon) \cdot \text{one-hot}(y_t) + \frac{\epsilon}{V} $$


where $V$ is the vocabulary size and $\epsilon$ is typically 0.1.

### Multilingual NMT

One model can translate between many language pairs. **M2M-100** (Facebook) translates directly between 100 languages without English as a pivot. **NLLB** (No Language Left Behind) extends to 200 languages.

## Key Equations

### BLEU Score

BLEU computes n-gram precision with a brevity penalty to prevent very short translations:

$$ \text{BLEU} = \text{BP} \cdot \exp\left(\frac{1}{N} \sum_{n=1}^{N} \log p_n\right) $$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to check how many words and phrases in the system translation appear in the human reference, then penalize translations that are too short. **p_n** is the precision for n-grams of order **n** — the fraction of n-grams in the system output that appear in any reference. BLEU averages log precisions for n=1 to 4 (unigrams through 4-grams) so that all n-gram orders contribute equally. **BP** (brevity penalty) is a multiplicative factor that reduces the score when the system translation is shorter than the reference — otherwise the system could just output one high-probability word and get high precision but be useless.

where $p_n$ is modified n-gram precision:

$$ p_n = \frac{\sum_{C \in \text{candidates}} \sum_{\text{ngram} \in C} \text{Count}_{\text{clip}}(\text{ngram})}{\sum_{C \in \text{candidates}} \sum_{\text{ngram} \in C} \text{Count}(\text{ngram})} $$


and BP (brevity penalty) is:

$$ \text{BP} = \begin{cases} 1 & \text{if } c > r \\ \exp(1 - r/c) & \text{if } c \leq r \end{cases} $$


where $c$ is the candidate length and $r$ is the reference length.

### Transformer Feed-Forward Network

Each transformer block has a position-wise FFN:

$$ \text{FFN}(x) = \max(0, xW_1 + b_1) W_2 + b_2 $$

???+ eli5 "🧸 Explain Like I'm 5"
    After attention mixes information across positions, this two-layer network processes each position
    independently. First it expands the representation (xW_1 + b_1 goes to ~4× the hidden size),
    applies ReLU to zero-out negative activations, then compresses back down (W_2 + b_2). The same
    weights W_1, W_2 apply at every position — so it's like running the same little neural network
    independently on each word's new representation. This adds non-linear transformation capacity
    that pure attention (which is linear after softmax) cannot provide.

This applies the same transformation to every position independently, adding non-linear expressiveness.

## Code Implementation

### NMT with Transformer (HuggingFace)

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

model_name = "Helsinki-NLP/opus-mt-en-fr"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

source = "The cat sat on the mat."
inputs = tokenizer(source, return_tensors="pt")
translated = model.generate(**inputs)
target = tokenizer.decode(translated[0], skip_special_tokens=True)
# "Le chat s'est assis sur le tapis."
```

### Training a Transformer NMT Model (PyTorch Lightning-Style)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerNMT(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=512, nhead=8,
                 num_layers=6, dropout=0.1):
        super().__init__()
        self.src_embed = nn.Embedding(src_vocab, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model)
        self.pos_enc = PositionalEncoding(d_model)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.fc_out = nn.Linear(d_model, tgt_vocab)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        src_emb = self.pos_enc(self.src_embed(src)) * math.sqrt(src.size(-1))
        tgt_emb = self.pos_enc(self.tgt_embed(tgt)) * math.sqrt(tgt.size(-1))
        output = self.transformer(src_emb, tgt_emb, tgt_mask=tgt_mask)
        return self.fc_out(output)

    def generate_mask(self, size):
        mask = torch.triu(torch.ones(size, size), diagonal=1).bool()
        return mask


# Training loop (simplified)
model = TransformerNMT(src_vocab=32000, tgt_vocab=32000)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)

# src, tgt are batched token IDs
# src: (batch, src_len), tgt: (batch, tgt_len)
for epoch in range(10):
    for src, tgt in dataloader:
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        tgt_mask = model.generate_mask(tgt_input.size(1))
        logits = model(src, tgt_input, tgt_mask=tgt_mask)

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            tgt_output.reshape(-1)
        )
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
```

### BLEU Score Calculation

```python
from sacrebleu import corpus_bleu

hypotheses = ["Le chat s'est assis sur le tapis."]
references = [["The cat sat on the mat."]]

bleu = corpus_bleu(hypotheses, references)
print(f"BLEU: {bleu.score:.2f}")
```

## Interview Angle

- "Compare SMT and NMT. Why did NMT win?" — NMT is end-to-end with no separate components (no phrase table, no reordering model, no language model to combine). It produces more fluent output, uses context more effectively, and requires less feature engineering.
- "How does the Transformer architecture handle translation better than RNN seq2seq?" — Self-attention captures long-range dependencies between distant words (like subject-verb agreement across many intervening words), parallel computation speeds training, and cross-attention directly connects decoder to encoder positions.
- "What is the role of positional encoding in the Transformer?" — Self-attention is permutation-invariant. Positional encodings inject order information so the model knows word positions.
- "How does BLEU work and what are its weaknesses?" — BLEU measures n-gram precision with a brevity penalty. Weaknesses: no synonym handling, poor correlation with human judgment for high-quality translations, favors shorter outputs.
- "How do you handle rare words and out-of-vocabulary tokens in NMT?" — Subword tokenization (BPE, SentencePiece) breaks rare words into frequent subword units. Byte-level tokenization (ByT5) handles any string.
- "What is the advantage of multilingual NMT over many bilingual models?" — Knowledge sharing across languages (positive transfer for related languages), reduced deployment cost (one model instead of O(n²) pairs), zero-shot translation between unseen language pairs.
- "How would you evaluate translation quality in a low-resource language pair?" — Use BLEU with caution (requires reference translations). For low-resource pairs, chrF (character n-gram F-score) or COMET (neural learned metric) may correlate better with human judgment.

## Common Mistakes & Misconceptions

- **Mistake:** Treating BLEU as a perfect quality metric. BLEU measures n-gram overlap, not semantic equivalence. Two translations can convey identical meaning but score very differently on BLEU.
- **Mistake:** Using word-level tokenization. Subword tokenization (BPE) is essential for handling the morphologically rich languages and rare words. Never use word-level vocabularies in NMT.
- **Mistake:** Ignoring target-side language model integration. Even with NMT, shallow fusion with a target-side LM can improve fluency, especially for low-resource settings.
- **Mistake:** Assuming English is always the best pivot for multilingual translation. Direct translation without English as a pivot reduces error propagation and preserves language-specific nuances.
- **Mistake:** Training NMT with too small a batch size. NMT benefits from large batch sizes (32K+ tokens) for stable training. Gradient accumulation is standard.

## Connections

- **[Sequence-to-Sequence Models](sequence-to-sequence.md)**: NMT is the canonical application of the encoder-decoder architecture. Understanding seq2seq is a prerequisite for understanding NMT.
- **[Transformers](../../deep-learning/architectures/transformers.md)**: The Transformer architecture was introduced for machine translation and remains the standard for modern NMT.
- **[Attention Mechanisms](../../deep-learning/architectures/attention-mechanisms.md)**: Attention is the core mechanism that enables alignment between source and target languages in NMT.
- **[Subword Methods](../text-preprocessing/subword-methods.md)**: BPE and SentencePiece enable handling of rare words and morphologically rich languages in NMT.
- **[Evaluation Metrics](../evaluation/bleu-rouge.md)**: BLEU was developed for machine translation and adapted for summarization (ROUGE) and other generation tasks.
- **[Multilingual NLP](multilingual-nlp.md)**: Multilingual NMT extends translation beyond bilingual pairs to hundreds of languages with models like M2M-100 and NLLB.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the main advantage of NMT over SMT?", "options": ["NMT is easier to implement by hand", "NMT is end-to-end: a single neural network models translation directly without separate component models for translation, language modeling, and reordering", "NMT always produces perfect translations", "SMT does not use parallel data"], "correct": 1, "explanation": "SMT requires separate components (phrase table, reordering model, language model) with manual feature engineering. NMT learns everything jointly from data, producing more fluent output with fewer components."}, {"question": "What does BLEU measure and how does the brevity penalty work?", "options": ["BLEU measures semantic similarity using word vectors", "BLEU measures n-gram precision. The brevity penalty reduces the score when the candidate translation is shorter than the reference, preventing the system from achieving high precision by outputting a single high-probability word", "BLEU measures recall", "BLEU measures character-level accuracy with no penalty"], "correct": 1, "explanation": "BLEU computes modified n-gram precision for n=1 to 4, averaged geometrically. The brevity penalty penalizes candidates shorter than the reference because shorter sequences trivially achieve high precision."}, {"question": "Why is subword tokenization important for NMT?", "options": ["It is not important; word-level is always better", "Subword tokenization (BPE) handles rare words and morphologically rich languages by breaking unknown words into frequent subword units, avoiding OOV issues", "Subword tokenization is only for multilingual models", "Subword tokenization makes models slower"], "correct": 1, "explanation": "Word-level vocabularies cannot handle the infinite variety of words in natural language. BPE segments rare words into subword pieces (e.g., &#39;unbelievable&#39; → &#39;un&#39;, &#39;believ&#39;, &#39;able&#39;), keeping vocabulary manageable while covering any input."}, {"question": "What is the role of positional encoding in the Transformer?", "options": ["Positional encoding adds word order information to the self-attention mechanism, which is otherwise permutation-invariant", "Positional encoding compresses the input", "Positional encoding replaces the need for attention", "Positional encoding is only used in the decoder"], "correct": 1, "explanation": "Self-attention computes representations based on content alone — it has no built-in notion of word order. Positional encodings (sinusoidal or learned) add position information so the model can use word order."}, {"question": "What is the advantage of direct multilingual translation (e.g., M2M-100) over pivot-based translation through English?", "options": ["There is no advantage", "Direct translation avoids error propagation through English as a pivot, preserves language-specific nuances, and enables zero-shot translation between language pairs without English training data", "Direct translation requires fewer languages", "Pivot translation is always better"], "correct": 1, "explanation": "Translating English → Chinese → Japanese loses information at each step. Models like M2M-100 translate directly between 100 language pairs, improving translation quality for non-English language pairs."}]'></div>

<div class="flashcard-deck" data-deck-id="machine-translation" data-cards='[
  {"front": "What are the three eras of machine translation?", "back": "Rule-based (hand-crafted rules), Statistical MT (phrase tables + language model), Neural MT (end-to-end deep learning)."},
  {"front": "How does the noisy-channel model work in SMT?", "back": "e* = argmax P(f|e) P(e): translation model times language model. The translation model P(f|e) is learned from parallel data; the language model P(e) ensures fluency."},
  {"front": "What does BLEU measure?", "back": "N-gram precision (n=1 to 4) with a brevity penalty to penalize overly short translations."},
  {"front": "Why is subword tokenization essential in NMT?", "back": "Handles OOV words and morphologically rich languages by segmenting rare words into frequent subword units (e.g., BPE, SentencePiece)."},
  {"front": "What is the purpose of positional encoding in the Transformer?", "back": "Self-attention is permutation-invariant; positional encodings inject word order information."},
  {"front": "What is M2M-100?", "back": "A multilingual NMT model by Meta that translates directly between 100 languages without using English as a pivot."}
]'></div>

