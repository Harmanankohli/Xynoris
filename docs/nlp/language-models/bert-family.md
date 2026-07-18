---
title: "BERT Family"
tags:
  - nlp
  - language-models
  - bert
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# BERT Family

Bidirectional encoder models that revolutionized NLU by pre-training on masked language modeling, then fine-tuning on downstream tasks. BERT, RoBERTa, ELECTRA, and DeBERTa each refined this recipe in distinct ways.

## TL;DR

BERT introduced bidirectional pre-training via masked language modeling (MLM) and next-sentence prediction (NSP), producing contextual embeddings that transfer to nearly any NLU task. RoBERTa showed BERT was undertrained and removed NSP with bigger data. ELECTRA replaced MLM with a more sample-efficient replaced-token-detection objective. DeBERTa disentangled content and position representations with enhanced mask decoding, reaching superhuman performance on SuperGLUE.

## Intuition

Think of BERT as reading a sentence with random words covered by sticky notes. Your job is to guess each covered word using both the words before and after it. By practicing this millions of times on raw text, the model builds a deep understanding of language — syntax, semantics, facts — without any human labels.

The key insight is *bidirectionality*. Earlier models like GPT-1 could only look left (predicting the next word from previous words), so a word's representation only captured leftward context. BERT's masked language modeling lets every token attend to every other token, producing truly contextual embeddings where "bank" in "river bank" and "bank account" get different representations.

## How It Works

### Architecture

BERT uses only the **encoder** half of the Transformer. It stacks $L$ Transformer encoder blocks, each with multi-head self-attention (bidirectional, no causal mask) and a feed-forward network.

```mermaid
graph TD
    subgraph "BERT Architecture"
        A[Input Tokens + [CLS]] --> B[Token Embedding]
        A --> C[Segment Embedding]
        A --> D[Position Embedding]
        B --> E[Sum]
        C --> E
        D --> E
        E --> F["Transformer Encoder Block ×L"]
        F --> G[Contextualized Embeddings]
        G --> H["[CLS] → Classification Head"]
        G --> I["Each Token → Token-Level Head"]
    end

    subgraph "Encoder Block"
        J[Input] --> K[Bidirectional Multi-Head Self-Attention]
        K --> L["Add & Norm"]
        L --> M[Feed-Forward Network]
        M --> N["Add & Norm"]
        N --> O[Output]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**BERT-base**: $L=12$, $d_{\text{model}}=768$, $h=12$, 110M params
**BERT-large**: $L=24$, $d_{\text{model}}=1024$, $h=16$, 340M params

### Pre-Training Objectives

**1. Masked Language Modeling (MLM)**

Randomly mask 15% of input tokens. Of those masked tokens: 80% replaced with `[MASK]`, 10% with a random token, 10% kept unchanged. The model predicts the original token at each masked position:

$$P(x_i \mid \mathbf{x}_{\backslash i}) = \text{softmax}(\mathbf{h}_i W_{\text{vocab}} + b)$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

where $\mathbf{h}_i$ is the encoder output at position $i$ and $\mathbf{x}_{\backslash i}$ denotes all tokens except position $i$.

The 80/10/10 split prevents the model from learning that `[MASK]` is the only signal — it must build robust representations regardless of the input corruption.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to guess the covered words using everything around them. Picture a fill-in-the-blank worksheet where someone erased a few words from a passage. BERT gets the worksheet with those blanks and must guess each missing word. The probability **P(xᵢ | x₍∖ᵢ₎)** is BERT's confidence for one blank — given every other word it can see, how likely is this particular word. Its hidden state **hᵢ** is the model's mental picture of the sentence around that blank, and the softmax turns that picture into probabilities over all possible words. The loss **L_MLM** just says: whenever BERT guesses a blank wrong, nudge it to guess better next time. That single signal — hundreds of millions of blank-filling puzzles — is what teaches BERT how words relate to each other.

**2. Next Sentence Prediction (NSP)**

Given sentence pairs (A, B), predict whether B actually follows A. The `[CLS]` token's representation is used for this binary classification. 50% of pairs are positive (consecutive), 50% negative (random).

### Fine-Tuning

Add a task-specific head on top of the encoder outputs. For classification, use the `[CLS]` representation; for token-level tasks (NER, QA), use per-token representations. All parameters are fine-tuned end-to-end.

## What Changed From Predecessor

| Feature | BERT (2018) | RoBERTa (2019) | ELECTRA (2020) | DeBERTa (2020) |
|---|---|---|---|---|
| **Pre-train objective** | MLM + NSP | MLM only | Replaced token detection | MLM |
| **Context** | Bidirectional | Bidirectional | Bidirectional | Bidirectional |
| **Key innovation** | First bidirectional pre-train | Longer training, no NSP, dynamic masking | Generator-discriminator, sample efficient | Disentangled content + position, enhanced mask decoder |
| **Training data** | 16GB (BooksCorpus + Wikipedia) | 160GB (adds CC-News, OpenWebText, Stories) | Same as BERT | Same as RoBERTa |
| **NSP** | Yes | Removed (hurts performance) | N/A | Replaced with enhanced mask decoder |
| **Masking** | Static (once at data prep) | Dynamic (new masks each epoch) | Replaced tokens (not `[MASK]`) | Disentangled attention on masked positions |
| **Sample efficiency** | Moderate | Moderate | ~4x better than MLM | Comparable to RoBERTa |
| **GLUE score** | 80.5 | 88.5 | 89.1 | 90.6 (state-of-the-art at release) |

### RoBERTa: A Robustly Optimized BERT

RoBERTa showed BERT was severely undertrained. Changes: (1) remove NSP — it hurts downstream performance, (2) train longer with larger batches and more data, (3) dynamic masking (new mask pattern each epoch instead of one fixed pattern), (4) byte-pair encoding (BPE) with larger vocabulary (50K vs 30K).

### ELECTRA: More Efficient Pre-Training

Instead of predicting masked tokens, ELECTRA trains a small *generator* to fill in masked tokens, then trains a *discriminator* to classify whether each token is "real" or "replaced" by the generator. The discriminator sees **every** token (not just the 15% masked ones), making it ~4x more sample-efficient than MLM:

$$\mathcal{L}_{\text{disc}} = -\sum_{i=1}^{n} \left[ y_i \log D(\mathbf{x}, i) + (1-y_i) \log(1 - D(\mathbf{x}, i)) \right]$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

where $y_i = 1$ if token $i$ is original and $y_i = 0$ if replaced.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is to tell real words from fakes instead of filling in blanks. Imagine a teacher who gives you a paragraph with a few words swapped out by a sneaky assistant. Your job is to spot which words are the originals and which are the fakes. ELECTRA's discriminator **D(x, i)** does exactly that for every single word in the sentence — not just the 15% that were masked. The loss **L_disc** is a simple right-or-wrong scorecard: for each word, if it's original the model should say "real" (push **D** toward 1), and if it's replaced it should say "fake" (push **D** toward 0). Because every word is a training example, ELECTRA learns roughly four times faster than BERT's approach of only practicing on the masked slots.

### DeBERTa: Disentangled Attention

DeBERTa separates content and position into two vectors and computes attention using disentangled attention matrices:

$$A_{ij} = \underbrace{\mathbf{H}_i \mathbf{H}_j^T}_{\text{content-to-content}} + \underbrace{\mathbf{H}_i \mathbf{P}_{i|j}^T}_{\text{content-to-position}} + \underbrace{\mathbf{P}_{j|i} \mathbf{H}_j^T}_{\text{position-to-content}}$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->

where $\mathbf{P}_{i|j}$ is the relative position embedding from position $i$ to $j$. This prevents the model from conflating "where a word is" with "what a word means," which is critical for tasks where position carries semantic weight (e.g., negation scope).

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to keep a word's meaning separate from its position. Think of reading a sentence on a long scroll. Ordinary attention tangles "this word means X" together with "this word is at position 5." DeBERTa stores those two facts in separate pockets. **Hᵢ** is the word's meaning and **P_{i|j}** is the distance between word positions. The attention score **A_{ij}** then adds three mini-scores: meaning versus meaning (**Hᵢ Hⱼᵀ**), meaning versus position (**Hᵢ P_{i|j}ᵀ**), and position versus meaning (**P_{j|i} Hⱼᵀ**). Keeping meaning and location in separate channels lets DeBERTa understand that "not" at the start of a sentence flips everything after it — a piece of reasoning that gets muddled when the two are tangled.

## Key Equations

1. **MLM Loss:** $\mathcal{L}_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \log P(x_i \mid \mathbf{x}_{\backslash i})$
   - $\mathcal{M}$: set of masked positions (15% of tokens)

2. **NSP Loss:** $\mathcal{L}_{\text{NSP}} = -[y \log P(\text{IsNext}) + (1-y) \log P(\text{NotNext})]$
   - $y=1$ if B follows A, $y=0$ otherwise

3. **ELECTRA Discriminator Loss:** $\mathcal{L}_{\text{ELECTRA}} = -\sum_{i} \left[ y_i \log D(\mathbf{x}, i) + (1-y_i) \log(1 - D(\mathbf{x}, i)) \right]$
   - Applied to every position, not just masked ones

4. **DeBERTa Disentangled Attention Score:**
   This attention score separates content and position into three distinct interaction terms, preventing the model from conflating what a word means with where it appears.

$$A_{ij} = \mathbf{H}_i \mathbf{H}_j^T + \mathbf{H}_i \mathbf{P}_{i|j}^T + \mathbf{P}_{j|i} \mathbf{H}_j^T$$

<!-- eli5-skip: notation restatement; concept explained in prose above -->
   The content-to-content, content-to-position, and position-to-content terms let the model independently reason about word identity and word position, which matters for tasks like negation scope detection.

## Code Implementation

### Fine-Tuning BERT with HuggingFace

```python
from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Load pre-trained BERT
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# Tokenize input
inputs = tokenizer("This movie was fantastic!", return_tensors="pt",
                   padding=True, truncation=True)

# Forward pass
outputs = model(**inputs)
logits = outputs.logits  # (batch_size, num_labels)
prediction = torch.argmax(logits, dim=-1)
```

### MLM from Scratch

```python
import torch
import torch.nn as nn

class SimpleMLMHead(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.dense = nn.Linear(d_model, d_model)
        self.activation = nn.GELU()
        self.norm = nn.LayerNorm(d_model)
        self.decoder = nn.Linear(d_model, vocab_size)

    def forward(self, encoder_output, masked_positions):
        # Select only masked positions
        masked_hidden = encoder_output[:, masked_positions]  # (B, num_masked, d)
        x = self.norm(self.activation(self.dense(masked_hidden)))
        logits = self.decoder(x)  # (B, num_masked, vocab_size)
        return logits

def mlm_loss(logits, target_ids):
    """Cross-entropy loss for masked token prediction."""
    loss_fn = nn.CrossEntropyLoss()
    # logits: (B, num_masked, vocab_size), target_ids: (B, num_masked)
    return loss_fn(logits.view(-1, logits.size(-1)), target_ids.view(-1))
```

## Interview Angle

**Common question phrasings:**
- "How does BERT differ from GPT, and when would you choose one over the other?"
- "Why does BERT use masked language modeling instead of next-token prediction?"
- "What are the limitations of BERT's pre-training approach?"
- "Compare BERT, RoBERTa, and ELECTRA. When would you pick each?"

**What interviewers want to hear:**
- Bidirectionality is the core differentiator — BERT sees full context, GPT only sees leftward context
- MLM is a denoising objective; it trades generation capability for better understanding
- NSP was initially believed helpful but later shown to be unnecessary or harmful
- ELECTRA's sample efficiency comes from dense signal (every token is a training example)
- DeBERTa's disentangled attention matters most when position carries semantic meaning

## Common Follow-Up Questions

- **Q: Why not just use a bidirectional LM like a traditional language model?**
  A: A true bidirectional LM would factorize $P(\mathbf{x})$ with dependencies flowing both directions simultaneously, which is mathematically intractable. MLM sidesteps this by masking and predicting independently.

- **Q: Why does ELECTRA's generator need to be separate?**
  A: If the discriminator generated its own replacements, it would trivially detect them. The generator must be an independent model so the discriminator faces a genuinely hard detection task.

- **Q: When would you still use BERT over LLMs?**
  A: For classification, NER, and retrieval where you need dense representations and low-latency inference. Encoder models are far more parameter-efficient for understanding tasks than decoder-only LLMs.

- **Q: What is the `[CLS]` token used for?**
  A: It aggregates sequence-level information through self-attention. Its final hidden state is used as the aggregate representation for classification tasks. It's trained to be useful during fine-tuning, not during pre-training.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Thinking BERT can generate text. BERT is an encoder-only model — it produces representations, not sequences. It cannot autoregressively generate tokens.
    - **Mistake:** Confusing MLM with cloze tasks. MLM predicts masked tokens bidirectionally; cloze tasks typically have leftward-only context. BERT's bidirectionality is what makes it powerful.
    - **Mistake:** Assuming RoBERTa is just "BERT trained longer." The removal of NSP and dynamic masking change the training dynamics significantly — they're architectural decisions, not just hyperparameter tweaks.
    - **Mistake:** Thinking ELECTRA's generator is used at inference. Only the discriminator is used downstream. The generator is discarded after pre-training.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"bert-family","label":"BERT Family","url":"./"},"next":[{"id":"scaling-laws","label":"Scaling Laws","url":"scaling-laws.md"}],"prereqs":[{"id":"transformers","label":"Transformers","url":"../../deep-learning/architectures/transformers.md","desc":"Transformer encoder architecture"},{"id":"attention-mechanisms","label":"Attention Mechanisms","url":"../../deep-learning/architectures/attention-mechanisms.md","desc":"Multi-head self-attention"}],"related":[{"id":"gpt-family","label":"GPT Family","url":"gpt-family.md","desc":"Decoder-only counterpart"},{"id":"t5-encoder-decoder","label":"T5 &amp; Encoder-Decoder Models","url":"t5-encoder-decoder.md","desc":"Encoder-decoder approach"},{"id":"transfer-learning","label":"Transfer Learning","url":"../../deep-learning/training-practices/transfer-learning.md","desc":"Pre-train then fine-tune paradigm"}]}'></div>

## References

- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805) — Devlin et al., 2018
- [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692) — Liu et al., 2019
- [ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators](https://arxiv.org/abs/2003.10555) — Clark et al., 2020
- [DeBERTa: Decoding-enhanced BERT with Disentangled Attention](https://arxiv.org/abs/2006.03654) — He et al., 2020

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does BERT use masked language modeling (MLM) instead of next-token prediction like GPT?", "options": ["MLM is computationally cheaper than next-token prediction", "MLM allows every token to attend to both left and right context, producing truly bidirectional representations", "MLM produces better generation capabilities than autoregressive training", "MLM eliminates the need for positional encodings"], "correct": 1, "explanation": "MLM masks random tokens and predicts them using full bidirectional context (both left and right neighbors). This is the core differentiator from GPT, which uses causal masking and can only see leftward context. The tradeoff is that BERT cannot generate text autoregressively."}, {"question": "In BERT&#39;s MLM pre-training, what is the purpose of the 80/10/10 split for masked tokens?", "options": ["To reduce memory usage during training", "To prevent the model from learning that [MASK] is the only signal and build robust representations", "To ensure equal representation of all vocabulary tokens", "To speed up convergence by reducing the number of predictions"], "correct": 1, "explanation": "80% of masked tokens are replaced with [MASK], 10% with a random token, and 10% are kept unchanged. This forces the model to build representations that work regardless of input corruption, rather than relying solely on the presence of [MASK] tokens."}, {"question": "What key change did RoBERTa make to BERT&#39;s pre-training, and why?", "options": ["Added more layers to increase model capacity", "Removed NSP, used dynamic masking, trained longer with more data — showing BERT was undertrained", "Replaced MLM with span corruption for better sample efficiency", "Introduced relative position embeddings instead of absolute"], "correct": 1, "explanation": "RoBERTa demonstrated that BERT was severely undertrained. It removed the NSP objective (which was shown to hurt performance), switched to dynamic masking (new mask pattern each epoch), used larger batch sizes, and trained on 10x more data (160GB vs 16GB)."}, {"question": "Why is ELECTRA approximately 4x more sample-efficient than BERT&#39;s MLM?", "options": ["ELECTRA uses a larger vocabulary that covers more tokens per example", "ELECTRA&#39;s discriminator receives a training signal from every token, not just the 15% that are masked", "ELECTRA trains for 4x fewer epochs due to its generator-discriminator setup", "ELECTRA uses gradient accumulation to effectively multiply the batch size"], "correct": 1, "explanation": "In MLM, only 15% of tokens provide a training signal (the masked positions). ELECTRA&#39;s discriminator classifies every token as real or replaced, providing dense signal across 100% of tokens. This ~4x improvement in signal density translates to much better sample efficiency."}, {"question": "What problem does DeBERTa&#39;s disentangled attention solve that standard self-attention does not?", "options": ["It reduces the quadratic complexity of attention to linear", "It prevents the model from conflating where a word is with what a word means", "It enables autoregressive generation in encoder models", "It eliminates the need for layer normalization"], "correct": 1, "explanation": "DeBERTa separates content and position into two distinct vectors and computes attention using disentangled matrices (content-to-content, content-to-position, position-to-content). This prevents the model from mixing positional information with semantic meaning, which is critical for tasks where position carries semantic weight like negation scope."}]'></div>

<div class="flashcard-deck" data-deck-id="bert-family" data-cards='[
  {"front": "Why does BERT use masked language modeling instead of next-token prediction like GPT?", "back": "MLM allows every token to attend to both left and right context, producing truly bidirectional representations. This is the core differentiator from GPT, which uses causal masking for leftward-only context."},
  {"front": "What is the purpose of the 80/10/10 split for masked tokens in BERT?", "back": "80% replaced with [MASK], 10% with random token, 10% kept unchanged. This prevents the model from learning that only [MASK] signals a prediction and forces robust representations regardless of input corruption."},
  {"front": "What key change did RoBERTa make to BERT&#39;s pre-training?", "back": "Removed NSP (which hurt performance), used dynamic masking (new masks each epoch instead of static), trained longer with more data and larger batches. RoBERTa showed BERT was severely undertrained."},
  {"front": "How does ELECTRA achieve 4x better sample efficiency than BERT?", "back": "ELECTRA trains a discriminator to classify whether each token is real or replaced by a generator. The discriminator sees every token (not just 15% masked), making training much more sample-efficient."},
  {"front": "What is the DeBERTa disentangled attention mechanism?", "back": "DeBERTa separates content and position into two vectors. Attention score A_ij has three terms: content-to-content, content-to-position, and position-to-content, preventing conflation of word identity and position."},
  {"front": "What is the [CLS] token used for in BERT?", "back": "It aggregates sequence-level information through self-attention. The final hidden state of [CLS] is used as the aggregate representation for classification tasks. It is not specifically trained during pre-training."},
  {"front": "Why can BERT not generate text like GPT?", "back": "BERT is an encoder-only model - it produces representations bidirectionally but cannot autoregressively generate tokens. It uses masked language modeling, not causal next-token prediction."}
]'></div>
