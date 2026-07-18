---
title: "Pre-training Objectives"
tags:
  - genai
  - pretraining
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Pre-training Objectives

## TL;DR

Pre-training objectives define *what* a model learns from raw text before any task-specific fine-tuning. **Causal Language Modeling (CLM)** — predicting the next token given all previous tokens — dominates modern decoder-only LLMs (GPT, LLaMA, Claude). **Masked Language Modeling (MLM)** — predicting hidden tokens from bidirectional context — powers encoder models (BERT, RoBERTa). Variants like **Prefix LM**, **T5 span corruption**, **UL2**, and **Fill-in-the-Middle (FIM)** address specific limitations. The choice of pre-training objective shapes everything downstream: what tasks the model handles well, how it generates text, and what fine-tuning strategies are viable.

## Intuition

Imagine learning a language two different ways:

- **Causal LM** is like reading a book with your hand covering everything below the current line. You learn to predict what comes next based only on what you've already read. This is natural for generation — you *always* have left context when writing.

- **Masked LM** is like a fill-in-the-blank exercise. You see the full sentence with random words hidden, and you guess them using both left and right context. This is natural for understanding — you use the full sentence to represent each word.

The trade-off: CLM is great at generation but each token only "sees" the past. MLM is great at understanding but can't generate autoregressively. Modern practice overwhelmingly favors CLM because scaling + instruction tuning closed the understanding gap, and generation is what users actually want.

## How It Works

### Causal Language Modeling (CLM)

The model predicts token $x_t$ given all previous tokens $x_{<t}$. A causal (left-to-right) attention mask ensures each position only attends to itself and earlier positions.

```mermaid
graph LR
    A["x₁"] --> B["x₂"]
    B --> C["x₃"]
    C --> D["x₄"]
    D --> E["ŷ₅"]
    style A fill:#e0f0ff
    style B fill:#e0f0ff
    style C fill:#e0f0ff
    style D fill:#e0f0ff
    style E fill:#ffe0e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Used by:** GPT-2/3/4, LLaMA 1/2/3, Mistral, Claude, Gemini, PaLM

**Advantages:**
- Natural for text generation (inference is just autoregressive sampling)
- Scales well — all modern frontier models use CLM
- Simple training loop, well-understood optimization

**Disadvantages:**
- Unidirectional: each token only conditions on left context
- Less sample-efficient for understanding tasks than bidirectional models at small scale

### Masked Language Modeling (MLM)

Introduced by BERT. Randomly mask ~15% of tokens and train the model to predict them using bidirectional context. The mask strategy: 80% `[MASK]`, 10% random token, 10% unchanged (to reduce train/test mismatch).

**Used by:** BERT, RoBERTa, DeBERTa, ModernBERT

**Advantages:**
- Bidirectional context: each token representation encodes information from both directions
- Strong on classification, NER, and sentence-pair tasks

**Disadvantages:**
- Cannot generate text autoregressively
- Masked tokens are independent (simplifying assumption — predicts each masked token separately, ignoring dependencies between them)
- Only 15% of tokens provide training signal per example (vs. ~100% for CLM)

### Prefix LM

A hybrid: the first portion of the sequence uses bidirectional attention (like an encoder), and the remaining tokens use causal attention (like a decoder). The model can "see" the full prefix when generating.

**Used by:** U-PaLM, some T5 variants, GLM

```mermaid
graph LR
    subgraph "Prefix (bidirectional)"
        A["x₁"] <--> B["x₂"]
        B <--> C["x₃"]
    end
    subgraph "Suffix (causal)"
        C --> D["x₄"]
        D --> E["ŷ₅"]
    end
    style A fill:#d0ffd0
    style B fill:#d0ffd0
    style C fill:#d0ffd0
    style D fill:#e0f0ff
    style E fill:#ffe0e0

linkStyle default stroke:#888,stroke-width:1.5px;
```

### T5 Span Corruption

T5's pre-training objective: mask random contiguous spans (not individual tokens) and train the model to output the masked spans separated by sentinel tokens. This is a form of denoising autoencoding.

**Example:**
```text
Input:  "The <X> brown fox <Y> over the lazy dog"
Output: "<X> quick <Y> jumped <Z>"
```

**Key design:** The model must generate the corrupted spans as a sequence, so it learns both understanding (from bidirectional context) and generation (from producing the targets).

### UL2 (Mixture of Denoisers)

UL2 unifies multiple pre-training objectives by mixing three denoiser types:

| Denoiser | Corruption | Context | Resembles |
|----------|-----------|---------|-----------|
| R-denoiser | Short spans (2-5 tokens) | Bidirectional | T5 / MLM |
| S-denoiser | Sequential (prefix → suffix) | Causal prefix | Prefix LM / CLM |
| X-denoiser | Extreme spans (large portions) | Bidirectional | Hard denoising |

A mode-switching token (`[R]`, `[S]`, `[X]`) tells the model which objective is active. UL2 argues that no single objective is optimal — mixing them gives the best of all worlds.

### Fill-in-the-Middle (FIM)

Designed for code models. Transform each training example by splitting it into three parts: prefix, middle, suffix. Train the model to generate the middle given prefix + suffix.

**FIM variants:**
- **PSM**: Prefix + Suffix → Middle (the model sees prefix, then suffix, then generates middle)
- **SPM**: Suffix + Prefix → Middle (suffix first, then prefix, then generate)

```text
Original: def hello():\n    print("world")\n    return True
FIM (PSM): <PRE> def hello():\n <SUF>\n    return True <MID> print("world")
```

**Used by:** StarCoder, Code Llama, DeepSeek-Coder, Codex

**Why it matters for code:** Code completion in an IDE often requires filling in the *middle* of a function (between existing code above and below). FIM trains this directly.

### Next Sentence Prediction (NSP) — Why Dropped

BERT's original pre-training combined MLM with NSP (predict if sentence B follows sentence A). Subsequent work showed NSP hurts performance:

- **RoBERTa** (2019): Dropped NSP, used only MLM with longer sequences and more data. Consistently outperformed BERT.
- **Reason:** NSP is too easy — the model learns topic-level cues rather than fine-grained linguistic relationships. The "negative" examples (random sentences from different documents) are trivially distinguishable.

### Comparison Table

| Objective | Direction | Generation | Understanding | Used By |
|-----------|-----------|-----------|---------------|---------|
| Causal LM | Left-to-right | Excellent | Good (at scale) | GPT, LLaMA, Claude |
| Masked LM | Bidirectional | Poor | Excellent | BERT, RoBERTa |
| Prefix LM | Bidirectional prefix + causal | Good | Good | U-PaLM, GLM |
| T5 Span Corruption | Bidirectional input, sequential output | Good | Good | T5, Flan-T5 |
| UL2 (MoD) | Mixed | Good | Good | UL2, PaLM 2 |
| Fill-in-the-Middle | Prefix + suffix → middle | Excellent (code) | Good | StarCoder, Code Llama |

## Key Equations

**Causal LM objective** — maximize the log-likelihood of each token given its left context:

$$\mathcal{L}_{\text{CLM}} = -\sum_{t=1}^{T} \log P(x_t \mid x_1, \ldots, x_{t-1}; \theta)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The simplest way to teach language: cover the next word and guess it, millions of times. Slide through "The cat sat on the ___" and you'd confidently guess "mat" — low surprise. Hit "The physicist proposed a ___" and you're less certain — higher surprise. The CLM loss averages that surprise across every position in every document. Training = minimizing total surprise. As a by-product, the model gets very good at generating text that flows naturally, because it's practiced next-word prediction at massive scale. Same forward pass computes both the loss and trains the model to generate.

**Masked LM objective** — maximize the log-likelihood of masked tokens given bidirectional context:

$$\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \log P(x_i \mid x_{\setminus \mathcal{M}}; \theta)$$

<!-- eli5-skip: explained in prose above -->

where $\mathcal{M}$ is the set of masked positions and $x_{\setminus \mathcal{M}}$ denotes all unmasked tokens.

???+ eli5 "🧸 Explain Like I'm 5"
    MLM teaches understanding by hiding random words and guessing them from context on both sides. Fill-in-the-blank: "The quick ___ fox ___ over the lazy dog" — you use the words before and after each blank to fill it. Unlike CLM (which only sees past words), MLM lets the model look both left and right when guessing. The loss penalizes getting masked words wrong; training minimizes that penalty. The trade-off: bidirectional context makes MLM excellent at understanding and encoding meaning, but because it doesn't generate word-by-word, it can't be used for text generation the way CLM models can.

**T5 span corruption objective** — for $k$ masked spans with sentinel tokens $s_1, \ldots, s_k$:

$$\mathcal{L}_{\text{span}} = -\sum_{j=1}^{k} \sum_{t=1}^{|y_j|} \log P(y_{j,t} \mid y_{j,<t}, x_{\text{visible}}, s_1, \ldots, s_j; \theta)$$

<!-- eli5-skip: explained in prose above -->

where $y_j$ is the $j$-th corrupted span and $x_{\text{visible}}$ is the uncorrupted input.

???+ eli5 "🧸 Explain Like I'm 5"
    Span corruption blacks out whole phrases (not just single words) and asks the model to write each missing phrase back out as generated text. "The ___ brown fox ___ over the lazy dog" with placeholders <X> and <Y> — the model must output "quick" for <X> and "jumped" for <Y>, generating each token one at a time like a mini-story. Unlike MLM (which guesses one word at a time in isolation), here the model must generate a full span sequentially. This builds both comprehension (figure out what was removed) and generation (produce it word by word), making T5-style models useful for both understanding and generation tasks.

## Code Implementation

### Causal LM Training Step

```python
import torch
import torch.nn.functional as F

def causal_lm_loss(model, input_ids):
    """Standard next-token prediction loss."""
    # input_ids: (batch, seq_len)
    logits = model(input_ids).logits  # (batch, seq_len, vocab)

    # Shift: predict token t from positions 0..t-1
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )
    return loss
```

### FIM Transformation (PSM)

```python
import random

def fim_transform(text: str, fim_rate: float = 0.5) -> dict | None:
    """Apply Fill-in-the-Middle transformation (PSM format)."""
    if random.random() > fim_rate or len(text) < 10:
        return None

    tokens = list(text)  # simplified: character-level
    n = len(tokens)

    # Pick two split points
    i = random.randint(1, n - 2)
    j = random.randint(i + 1, n - 1)

    prefix = "".join(tokens[:i])
    middle = "".join(tokens[i:j])
    suffix = "".join(tokens[j:])

    # PSM format
    input_text = f"<PRE>{prefix}<SUF>{suffix}<MID>"
    target_text = middle
    return {"input": input_text, "target": target_text}

# Example
text = "def add(a, b):\n    return a + b"
result = fim_transform(text)
# Input:  <PRE>def add(a, b):<SUF>    return a + b<MID>
# Target: \n
```

### MLM Masking (BERT-style)

```python
import torch
import random

def mask_tokens(input_ids, vocab_size, mask_token_id, mask_prob=0.15):
    """Apply BERT-style masking: 80% [MASK], 10% random, 10% unchanged."""
    labels = input_ids.clone()
    probability_matrix = torch.full(input_ids.shape, mask_prob)
    masked_indices = torch.bernoulli(probability_matrix).bool()

    # Only compute loss on masked tokens
    labels[~masked_indices] = -100  # ignore index for cross-entropy

    # 80% of masked → [MASK]
    indices_replaced = (torch.rand(input_ids.shape) < 0.8) & masked_indices
    input_ids[indices_replaced] = mask_token_id

    # 10% of masked → random token
    indices_random = (torch.rand(input_ids.shape) < 0.5) & masked_indices & ~indices_replaced
    random_tokens = torch.randint(vocab_size, input_ids.shape)
    input_ids[indices_random] = random_tokens[indices_random]

    # 10% of masked → unchanged (already set)
    return input_ids, labels
```

## Interview Angle

- **"Why do all frontier models use causal LM instead of MLM?"** — CLM scales better: every token is a training signal (vs. 15% for MLM), and autoregressive generation is the primary user-facing capability. At large scale, CLM models match or exceed bidirectional models on understanding tasks via prompting alone.
- **"What is Fill-in-the-Middle and why does it matter?"** — FIM trains models to complete the middle of a document given prefix and suffix. Critical for code completion where the cursor is in the middle of a function. Empirically, FIM training degrades standard CLM performance only marginally while enabling a new capability.
- **"Why was NSP dropped from BERT-style training?"** — NSP's negative examples (random sentence from different doc) are too easy and teach topic-level matching rather than linguistic relationships. RoBERTa showed removing NSP and using longer sequences improves downstream performance.
- **"What's the difference between T5's span corruption and MLM?"** — Span corruption masks contiguous spans (multiple tokens) and trains the model to *generate* them sequentially. MLM masks individual tokens and predicts each independently. Span corruption provides a generation signal that pure MLM lacks.

## Common Follow-Up Questions

- **Q: Can a causal LM do understanding tasks like classification?**
  A: Yes, at scale. GPT-3/4 handle classification via few-shot prompting. The unidirectional constraint matters less when the model has enough parameters and data. For smaller models, bidirectional encoders still win on benchmarks like GLUE.

- **Q: Why not train with all objectives simultaneously (like UL2)?**
  A: UL2 does exactly this, and PaLM 2 used it. The challenge is balancing the mixture — each objective has different gradient magnitudes and convergence rates. The mode-switching tokens add complexity. The marginal gain over pure CLM at very large scale is debated.

- **Q: How does FIM affect the model's standard CLM ability?**
  A: Experiments (from the FIM paper, OpenAI 2022) show that training with ~50% FIM rate degrades standard CLM perplexity only slightly (<1%), while gaining strong infilling capability. Too high a FIM rate (>90%) starts to hurt next-token prediction.

- **Q: What about diffusion-based language models?**
  A: Emerging research (MDLM, SEDD) explores masked diffusion for text — iteratively denoising all tokens in parallel. These are not yet competitive with autoregressive models at scale but offer potential speedups for inference.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Assuming MLM models can generate text. BERT-style models produce contextualized embeddings but have no autoregressive generation mechanism. You can't sample from BERT.
    - **Mistake:** Confusing T5's span corruption with MLM. T5 generates corrupted spans as a *sequence*, mixing understanding and generation. MLM predicts each masked token independently.
    - **Mistake:** Ignoring the FIM rate in code model training. A 50% FIM rate is standard — using 100% destroys next-token prediction ability, while 0% gives no infilling capability.
    - **Mistake:** Thinking prefix LM is "just CLM with extra attention." The prefix portion uses full bidirectional attention, which fundamentally changes the information flow — prefix tokens get contextualized by both directions.

## Connections

- **→ [Data Curation](data-curation.md)**: The objective determines what training data is valuable. CLM needs long coherent documents; FIM needs code with meaningful middle sections.
- **→ [Training Dynamics](training-dynamics.md)**: The loss landscape and convergence behavior depend heavily on the objective. CLM loss decreases smoothly; MLM loss is noisier due to the 15% sampling.
- **→ [Scaling Laws](training-dynamics.md)**: Scaling laws are primarily measured for CLM objectives. The relationship between parameters, data, and compute was established on causal LM loss.
- **→ [RLHF & Alignment](../guardrails-safety/alignment-techniques.md)**: Pre-training objective determines the starting point for alignment. CLM models are natural candidates for RLHF because they already generate text autoregressively.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does MLM provide only ~15% training signal per example compared to CLM&#39;s ~100%?", "options": ["MLM uses smaller batch sizes than CLM", "MLM masks only 15% of tokens and predicts each masked token independently, while CLM predicts every token as the next token", "MLM requires bidirectional context which halves the effective signal", "MLM uses a smaller vocabulary than CLM"], "correct": 1, "explanation": "In BERT-style MLM, only ~15% of tokens are masked, and loss is computed only on those masked positions. The remaining 85% of tokens provide context but no direct gradient signal. In CLM, every token (except the first) is a prediction target, so nearly 100% of tokens contribute to the loss. This makes CLM significantly more sample-efficient."}, {"question": "What is the key difference between T5 span corruption and standard MLM that makes span corruption better for generation?", "options": ["Span corruption uses a larger masking percentage than MLM", "Span corruption masks contiguous spans and trains the model to generate them as a sequence, providing a generation signal that pure MLM lacks", "Span corruption uses bidirectional attention while MLM uses causal attention", "Span corruption only applies to code data while MLM applies to all text"], "correct": 1, "explanation": "Standard MLM predicts each masked token independently — there is no autoregressive generation signal. T5 span corruption masks contiguous spans and requires the model to output the corrupted tokens sequentially, separated by sentinel tokens. This means the model must learn to generate text (producing the span tokens in order) in addition to understanding the surrounding context."}, {"question": "Why was Next Sentence Prediction (NSP) dropped from BERT-style pre-training after RoBERTa?", "options": ["NSP increased training time by 50% without measurable improvement", "NSP negative examples (random sentences from different documents) are too easy — the model learns topic-level cues rather than fine-grained linguistic relationships", "NSP requires sentence-level annotations that are expensive to obtain", "NSP is incompatible with mixed precision training"], "correct": 1, "explanation": "RoBERTa showed that NSP hurts performance because the negative examples — random sentences from different documents — are trivially distinguishable by topic alone. The model shortcuts to topic matching rather than learning deep linguistic relationships. Removing NSP and using longer sequences with more data consistently improved downstream benchmarks."}, {"question": "In Fill-in-the-Middle (FIM) training, what is the difference between PSM and SPM formats?", "options": ["PSM uses prefix-suffix-middle ordering while SPM uses suffix-prefix-middle; both train the same infilling capability but with different context orderings", "PSM is for Python code and SPM is for structured data", "PSM trains next-token prediction and SPM trains masked language modeling", "PSM requires full document context while SPM works with partial documents"], "correct": 0, "explanation": "PSM presents the prefix first, then the suffix, then asks the model to generate the middle. SPM presents the suffix first, then the prefix, then generates the middle. Both formats train infilling capability but the different orderings may affect how the model attends to context. Research shows both work well, with SPM sometimes giving the model better awareness of what comes after the insertion point."}, {"question": "Why does UL2 use mode-switching tokens ([R], [S], [X]) rather than simply mixing all denoiser types without markers?", "options": ["The mode-switching tokens are required by the tokenizer for technical reasons", "The tokens tell the model which objective is active so it can adjust its behavior, since R-denoiser, S-denoiser, and X-denoiser require fundamentally different prediction strategies", "The tokens reduce memory usage by activating only relevant model parameters", "The tokens are needed to separate training examples in the data pipeline"], "correct": 1, "explanation": "R-denoiser (short span masking) requires bidirectional infilling, S-denoiser (sequential) requires causal prefix-to-suffix generation, and X-denoiser (extreme spans) requires reconstructing large portions of text. Without mode tokens, the model cannot distinguish which objective is active for a given input, leading to conflicting gradient signals. The mode tokens let the model specialize its behavior per denoiser type."}]'></div>

<div class="flashcard-deck" data-deck-id="pretraining-objectives" data-cards='[
  {"front": "What is the difference between MLM and CLM training efficiency?", "back": "MLM masks ~15% of tokens and predicts only those (~15% signal). CLM predicts every token as next-token (~100% signal), making CLM significantly more sample-efficient."},
  {"front": "How does T5 span corruption differ from standard MLM?", "back": "Span corruption masks contiguous spans and trains the model to generate them as a sequence, providing an autoregressive generation signal that standard MLM (independent token prediction) lacks."},
  {"front": "Why was Next Sentence Prediction dropped after RoBERTa?", "back": "NSP negative examples (random sentences from different documents) are trivially distinguishable by topic alone. The model shortcuts to topic matching rather than learning linguistic relationships."},
  {"front": "What is the difference between PSM and SPM in FIM training?", "back": "PSM presents prefix then suffix then asks for middle. SPM presents suffix then prefix then generates middle. Both train infilling but with different context orderings."},
  {"front": "Why does UL2 use mode-switching tokens?", "back": "R-denoiser, S-denoiser, and X-denoiser require fundamentally different prediction strategies. Mode tokens let the model specialize its behavior per denoiser type."},
  {"front": "What is the prefixLM objective?", "back": "Uses bidirectional attention on the prefix (like encoder) and causal attention on the suffix (like decoder), combining understanding and generation in a single model."}
]'></div>

