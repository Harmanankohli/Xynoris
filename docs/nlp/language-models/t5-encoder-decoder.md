---
title: "T5 & Encoder-Decoder Models"
tags:
  - nlp
  - language-models
  - encoder-decoder
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# T5 & Encoder-Decoder Models

The "Text-to-Text Transfer Transformer" reframes every NLP task as a text-to-text problem, using the full encoder-decoder Transformer architecture to unify understanding and generation under a single objective.

## TL;DR

T5 converts all NLP tasks — classification, translation, summarization, question answering — into a text-to-text format. The encoder processes the input, the decoder generates the output, and both are trained with a span-corruption objective during pre-training. This unified framing simplifies multi-task learning and enables a single model to handle diverse tasks with the same architecture and loss function. T5 systematically compared design choices and found that most reasonable options work roughly equally well — what matters most is scale.

## Intuition

Think of T5 as a universal translator. You give it an input string that describes the task ("summarize: The quick brown fox...") and it produces the output as text. Classification? The output is the class label as text. Translation? The output is the translated sentence. QA? The output is the answer span.

The key insight is that by making everything text, you can train one model on all tasks simultaneously. The encoder builds a rich understanding of the input; the decoder generates the output token by token, attending to the encoder's representation. This is more flexible than BERT (which can't generate) and more structured than GPT (which has no explicit encoder for input understanding).

## How It Works

### Architecture: Full Encoder-Decoder

T5 uses the original Transformer architecture — both encoder and decoder — unlike BERT (encoder-only) and GPT (decoder-only):

```mermaid
graph TD
    subgraph "T5 Architecture"
        A[Input Text: "summarize: The article..."] --> B[Input Embedding]
        B --> C["Encoder Stack ×N"]
        C --> D[Encoder Output]

        E[Decoder Input: "<pad>"] --> F[Output Embedding]
        F --> G["Decoder Stack ×N"]
        D --> G

        G --> H[Linear Head → Softmax]
        H --> I["Output Text: 'The summary...'"]
    end

    subgraph "Encoder Block"
        J[Input] --> K[Relative Position Self-Attention]
        K --> L["Add & LayerNorm"]
        L --> M[Feed-Forward Network]
        M --> N["Add & LayerNorm"]
        N --> O[Output]
    end

    subgraph "Decoder Block"
        P[Input] --> Q[Causal Relative Position Self-Attention]
        Q --> R["Add & LayerNorm"]
        R --> S[Cross-Attention to Encoder]
        S --> T["Add & LayerNorm"]
        T --> U[Feed-Forward Network]
        U --> V["Add & LayerNorm"]
        V --> W[Output]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Key Design Choices

T5 conducted an extensive empirical study of design decisions. The findings:

| Design Choice | T5's Choice | Rationale |
|---|---|---|
| **Architecture** | Encoder-decoder | Best for text-to-text; decoder-only needs more parameters for same performance |
| **Pre-training objective** | Span corruption (15% corruption, spans of 3) | Outperforms token-level MLM and prefix LM |
| **Position encoding** | Relative position bias (not sinusoidal) | More generalizable to longer sequences |
| **Normalization** | Pre-norm (LayerNorm before sub-layer) | More stable training for large models |
| **Activation** | ReLU (original); GeGLU (later) | GeGLU improves slightly |
| **Vocabulary** | SentencePiece (32K tokens) | Good balance of compression and coverage |

### Span Corruption Pre-Training

T5 corrupts the input by replacing random spans with sentinel tokens, then trains the decoder to predict the corrupted spans:

**Original:** "Thank you for inviting me to your party last week"

**Corrupted input:** "Thank you <X> me to your party <Y> week"

**Target:** "<X> for inviting <Y> last <Z>"

The corruption rate is 15% of tokens, with an average span length of 3 tokens. The decoder must reconstruct the missing spans in order, learning to understand and generate text simultaneously.

Formally, the pre-training loss is:

$$\mathcal{L} = -\sum_{t=1}^{T} \log P(y_t \mid y_{<t}, \mathbf{h}_{\text{enc}}; \theta)$$


where $\mathbf{h}_{\text{enc}}$ is the encoder's output representation of the corrupted input.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to hide whole phrases and make the model reconstruct them in order. Picture a fill-in-the-blanks game where entire phrases are swapped for placeholder stickers like ⟨X⟩ and ⟨Y⟩. T5 reads "Thank you ⟨X⟩ me to your party ⟨Y⟩ week" and must produce "⟨X⟩ for inviting ⟨Y⟩ last ⟨Z⟩" — stitching the missing phrases back in sequence. The loss **L** is the usual "how wrong was each word I guessed?" scorecard, except the decoder writes the missing spans one after another rather than independently. This single task forces T5 to understand the corrupted input (the encoder's job) and to reconstruct it fluently (the decoder's job) at once.

### Relative Position Bias

Instead of absolute positional encodings, T5 uses **relative position bias** — a learned scalar added to attention logits based on the distance between query and key positions:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T + B}{\sqrt{d_k}}\right)V$$


where $B_{ij} = b_{\text{clip}(i-j, -k, k)}$ and $b$ is a learned vector of $2k+1$ bias values. This generalizes better to sequence lengths unseen during training and makes the model aware of relative rather than absolute position.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that the attention score between query position **i** and key position **j** gets a learned correction based only on their distance **(i−j)**, not their absolute positions. The full attention matrix **B** has one entry **B_{ij}** per pair of positions; that entry is looked up as **b[clip(i−j, −k, k)]** from a learned vector **b** of **2k+1** values — one per possible relative distance, clamped so very distant pairs all share the same extreme-distance bucket. T5 adds this **B_{ij}** directly onto the raw **QKᵀ** logit before the softmax, giving the model a nudge: nearby tokens (small **|i−j|**) typically get a positive bias (pay more attention to neighbors), distant tokens get a smaller or negative bias. Because the biases depend on relative distance **(i−j)** rather than absolute indices, a model trained on sequences up to length 512 can still produce sensible **B_{ij}** values for position pairs at distance 600 — it just clips to the learned extreme-distance bucket.

### Multi-Task Fine-Tuning

T5 can be fine-tuned on multiple tasks simultaneously by mixing training examples with task prefixes:

```text
Input:  "mnli premise: The cat sat on the mat hypothesis: The cat was comfortable"
Output: "entailment"

Input:  "translate English to German: That is good"
Output: "Das ist gut"

Input:  "summarize: Long article text..."
Output: "Short summary"
```

The text-to-text format means the same model, same loss function, and same decoder handle all tasks. This enables multi-task learning where training on one task can improve performance on others.

## What Changed From Predecessor

| Feature | BERT (2018) | GPT-2 (2019) | T5 (2019) |
|---|---|---|---|
| **Architecture** | Encoder-only | Decoder-only | Encoder-decoder |
| **Pre-training** | MLM + NSP | Causal LM | Span corruption |
| **Can generate text?** | No | Yes | Yes |
| **Bidirectional?** | Yes | No | Encoder: yes, Decoder: causal |
| **Task framing** | Task-specific heads | Prompt completion | Text-to-text |
| **Multi-task** | Separate fine-tuning per task | Prompting only | Unified text-to-text |

## Key Equations

1. **Span Corruption Loss:**
   This loss measures how well the decoder predicts each target token, conditioned on the encoder's representation of the corrupted input and all previously generated tokens.

$$\mathcal{L} = -\sum_{t=1}^{T} \log P(y_t \mid y_{<t}, \text{Enc}(\tilde{x}); \theta)$$

   Minimizing this objective teaches the model to reconstruct the missing spans in order, combining understanding and generation in a single training signal.
   - $\tilde{x}$: corrupted input with span replacements
   - $y$: target sequence containing the corrupted spans

2. **Relative Position Bias:**
   This attention variant adds a learned bias that depends on the distance between query and key positions, replacing absolute position encodings.

$$\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{QK^T + B(i-j)}{\sqrt{d_k}}\right)V$$

???+ eli5 "🧸 Explain Like I'm 5"
    The span corruption loss -Σlog P(yₜ|y<t, Enc(x̃)) trains T5 to fill in missing blanks.
    x̃ is the input with some spans erased and replaced by special sentinel tokens; y is the
    list of erased spans in order. The encoder reads the gapped sentence and builds a summary;
    the decoder then writes the missing words one at a time, and the loss penalizes each wrong
    guess. The relative position bias B(i−j) replaces fixed sinusoidal positions with a learned
    table indexed by the distance between positions i and j. Because it only depends on the gap
    (not the absolute coordinates), the model can handle longer sequences at inference than it
    saw during training — the gaps generalise but the absolute positions don't.

   The bias $B(i-j)$ lets the model reason about relative distances rather than absolute positions, which generalizes better to unseen sequence lengths.
   - $B(i-j)$: learned bias for relative distance $i-j$

3. **Cross-Attention in Decoder:**
   This attention mechanism lets each decoder position attend to the full encoder output, bridging the input understanding and output generation.

$$\text{CrossAttn}(Q_d, K_e, V_e) = \text{softmax}\left(\frac{Q_d K_e^T}{\sqrt{d_k}}\right)V_e$$

   The decoder queries attend to encoder keys and values, allowing the model to retrieve relevant input information at each generation step.
   - $Q_d$ from decoder, $K_e, V_e$ from encoder output

4. **Text-to-Text Conditional Probability:**
   This factorization expresses the probability of the entire output sequence as the product of per-token probabilities, each conditioned on the encoder output and previous tokens.

$$P(\text{output} \mid \text{input}) = \prod_{t=1}^{T} P(y_t \mid y_{<t}, \text{Enc}(\text{input}))$$

???+ eli5 "🧸 Explain Like I'm 5"
    Cross-attention lets the decoder ask questions about the encoder's memory. Q_d comes from
    the decoder's current state ("what am I trying to write next?"); K_e and V_e come from the
    encoder's full summary of the input ("everything I understood about the source sentence").
    The softmax(Q_d·K_e^T/√d_k) score picks which encoder positions to pay attention to, then
    V_e delivers the actual content. The text-to-text probability Π P(yₜ|y<t, Enc(input)) chains
    these steps: generate y₁, then use y₁ to generate y₂, and so on. Multiplying all those
    per-step probabilities gives the joint probability of the full output sequence — the model
    must get every token right for the product to be large.

   The autoregressive decomposition enables the model to generate one token at a time, with each step building on the previous output and the fixed input encoding.

## Code Implementation

### Using T5 with HuggingFace

```python
from transformers import T5ForConditionalGeneration, T5Tokenizer

tokenizer = T5Tokenizer.from_pretrained('t5-base')
model = T5ForConditionalGeneration.from_pretrained('t5-base')

# Summarization
input_text = "summarize: The transformer architecture has revolutionized NLP by enabling parallel processing of sequences through self-attention mechanisms."
inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
outputs = model.generate(**inputs, max_length=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

# Translation
input_text = "translate English to German: The weather is beautiful today."
inputs = tokenizer(input_text, return_tensors="pt")
outputs = model.generate(**inputs, max_length=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### Span Corruption Data Collator

```python
import torch
import random

def span_corruption(tokens, sentinel_start_id, mask_ratio=0.15, mean_span_length=3):
    """
    Corrupts input tokens by replacing random spans with sentinel tokens.
    Returns corrupted input and decoder target.
    """
    n = len(tokens)
    num_masked = max(1, int(n * mask_ratio))
    spans = []
    masked_count = 0

    while masked_count < num_masked:
        span_len = max(1, int(random.gauss(mean_span_length, 1)))
        start = random.randint(0, n - span_len)
        spans.append((start, start + span_len))
        masked_count += span_len

    # Merge overlapping spans
    spans.sort()
    merged = [spans[0]]
    for start, end in spans[1:]:
        if start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    # Build corrupted input and target
    corrupted = []
    target = []
    sentinel_id = sentinel_start_id
    prev_end = 0

    for start, end in merged:
        corrupted.extend(tokens[prev_end:start])
        corrupted.append(sentinel_id)
        target.append(sentinel_id)
        target.extend(tokens[start:end])
        sentinel_id += 1
        prev_end = end

    corrupted.extend(tokens[prev_end:])
    return corrupted, target
```

### Encoder-Decoder Forward Pass

```python
import torch
import torch.nn as nn

class SimpleEncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder, d_model, vocab_size):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # Encode input
        enc_output = self.encoder(src, mask=src_mask)

        # Decode with cross-attention to encoder
        dec_output = self.decoder(tgt, enc_output,
                                  src_mask=src_mask, tgt_mask=tgt_mask)

        # Project to vocabulary
        logits = self.output_proj(dec_output)
        return logits
```

## Interview Angle

**Common question phrasings:**
- "When would you choose an encoder-decoder model over a decoder-only model?"
- "Explain the text-to-text paradigm. What are its advantages and limitations?"
- "How does T5's pre-training differ from BERT's?"
- "What design choices did T5 find most important?"

**What interviewers want to hear:**
- Encoder-decoder models excel at tasks with clear input-output structure (translation, summarization, structured extraction)
- The text-to-text framing enables multi-task learning with a single loss function
- T5's systematic ablation showed architecture choice matters less than scale and data
- Span corruption is more efficient than token-level MLM because the decoder must generate multiple tokens per corrupted span

## Common Follow-Up Questions

- **Q: Why use an encoder-decoder instead of just a decoder?**
  A: The encoder builds a bidirectional representation of the input (like BERT), while the decoder generates output autoregressively. This separation allows the encoder to fully understand the input before generation begins, which is especially valuable when the output depends on global input understanding.

- **Q: What is the difference between T5 and BART?**
  A: Both use encoder-decoder architectures, but BART uses a denoising autoencoder objective (various corruptions like token deletion, permutation, infilling) while T5 uses span corruption specifically. BART's corruption is more diverse; T5's is simpler and more systematic. T5 also conducted a more extensive hyperparameter study.

- **Q: Why did T5 find that most design choices matter less than scale?**
  A: When you have enough data and compute, the model can compensate for suboptimal architectural choices. The marginal improvement from a better architecture is dwarfed by the improvement from more parameters, data, or training time. This is a key scaling insight.

- **Q: Can T5 do in-context learning like GPT-3?**
  A: T5 was designed for fine-tuning, not in-context learning. However, later encoder-decoder models (like Flan-T5) can do few-shot learning after instruction tuning. The encoder-decoder architecture makes in-context learning less natural than in decoder-only models because the examples must be in the input, not the output history.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Thinking T5 is just BERT with a decoder added. The pre-training objective (span corruption vs MLM), the text-to-text framing, and the relative position bias are all different. T5 is a fundamentally different approach to the same problem.
    - **Mistake:** Confusing span corruption with masked language modeling. In MLM, the model predicts masked tokens independently. In span corruption, the decoder must generate the spans sequentially, incorporating autoregressive dependencies.
    - **Mistake:** Assuming encoder-decoder models are always better for understanding tasks. For classification and retrieval, encoder-only models (BERT) are often more parameter-efficient. The encoder-decoder advantage is clearest for generation-heavy tasks.
    - **Mistake:** Thinking the text-to-text format is free. Converting classification to text generation adds inference overhead (generating the label token by token) and can be less sample-efficient than a classification head for simple tasks.

## Connections

- **Prerequisite:** [Transformers](../../deep-learning/architectures/transformers.md) — T5 uses the full encoder-decoder Transformer architecture
- **Prerequisite:** [Attention Mechanisms](../../deep-learning/architectures/attention-mechanisms.md) — Cross-attention between encoder and decoder is central
- **Related:** [BERT Family](bert-family.md) — Encoder-only approach; BERT cannot generate, T5 can
- **Related:** [GPT Family](gpt-family.md) — Decoder-only approach; compare encoder-decoder vs decoder-only trade-offs
- **Related:** [Transfer Learning](../../deep-learning/training-practices/transfer-learning.md) — T5 is a canonical example of pre-train then fine-tune on multiple tasks
- **Next:** [Scaling Laws](scaling-laws.md) — T5's ablations informed the scaling law understanding of what matters most

## References

- [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683) — Raffel et al., 2019
- [BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension](https://arxiv.org/abs/1910.13461) — Lewis et al., 2019
- [Scaling Instruction-Finetuned Language Models (Flan-T5/PaLM)](https://arxiv.org/abs/2210.11416) — Chung et al., 2022

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does T5 differ from BERT and GPT in terms of architecture?", "options": ["T5 uses the same encoder-only architecture as BERT", "T5 uses the full encoder-decoder Transformer, while BERT is encoder-only and GPT is decoder-only", "T5 uses a decoder-only architecture like GPT but with bidirectional attention", "T5 uses a mixture-of-experts architecture unlike BERT or GPT"], "correct": 1, "explanation": "T5 uses the original Transformer architecture with both encoder and decoder stacks. BERT uses only the encoder (bidirectional, good for understanding), GPT uses only the decoder (causal, good for generation). T5’s encoder-decoder design enables both understanding input and generating output, unified under the text-to-text framework."}, {"question": "What is T5’s span corruption pre-training objective?", "options": ["It masks individual tokens like BERT’s MLM", "It replaces random spans of tokens with sentinel tokens and trains the decoder to predict the corrupted spans sequentially", "It predicts the next span given all previous spans", "It corrupts the input by randomly permuting token order"], "correct": 1, "explanation": "Span corruption replaces random contiguous spans with special sentinel tokens (e.g., ⟨X⟩, ⟨Y⟩). The decoder must then generate the missing spans in order. This is different from MLM where tokens are predicted independently — span corruption requires autoregressive generation of multiple tokens per span, combining understanding and generation."}, {"question": "Why does T5 use relative position bias instead of absolute positional encodings?", "options": ["Relative position bias is computationally cheaper", "Relative position bias generalizes better to sequence lengths unseen during training and makes the model aware of relative rather than absolute position", "Absolute positional encodings cannot be used with encoder-decoder models", "Relative position bias eliminates the need for attention masks"], "correct": 1, "explanation": "Relative position bias adds a learned scalar to attention logits based on the distance between query and key positions, not their absolute positions. This means the model can handle sequences longer than those seen during training, since it learned about relative distances rather than fixed positions. It also better captures the intuition that nearby tokens are usually more relevant."}, {"question": "What was T5’s key finding about design choices from its systematic ablation study?", "options": ["Architecture choice is the most important factor for performance", "Most reasonable design choices work roughly equally well — what matters most is scale (parameters, data, compute)", "Pre-training objective is the only factor that significantly affects performance", "Vocabulary size is the dominant factor in model quality"], "correct": 1, "explanation": "T5’s extensive study compared architectures, objectives, vocabulary sizes, and other factors. The surprising finding was that most reasonable choices performed similarly — the difference between them was small compared to the difference from scaling up. This insight shifted focus from architectural innovation to scaling and data quality."}, {"question": "What is the difference between T5’s span corruption and BERT’s masked language modeling?", "options": ["They are identical objectives with different names", "In MLM, masked tokens are predicted independently; in span corruption, the decoder generates spans sequentially with autoregressive dependencies", "Span corruption masks fewer tokens than MLM", "BERT uses span corruption while T5 uses token-level masking"], "correct": 1, "explanation": "BERT’s MLM predicts each masked token independently given bidirectional context. T5’s span corruption requires the decoder to generate the missing spans one token at a time, in order, with each prediction conditioned on previously generated tokens. This autoregressive component means span corruption combines understanding (encoder) with generation (decoder)."}]'></div>

<div class="flashcard-deck" data-deck-id="t5-encoder-decoder" data-cards='[
  {"front": "How does T5 differ from BERT and GPT in architecture?", "back": "T5 uses the full encoder-decoder Transformer. BERT is encoder-only (bidirectional, good for understanding), GPT is decoder-only (causal, good for generation). The T5 design enables both understanding input and generating output."},
  {"front": "What is the T5 span corruption pre-training objective?", "back": "It replaces random spans of tokens with sentinel tokens and trains the decoder to predict the corrupted spans sequentially. Unlike MLM where tokens are predicted independently, span corruption requires autoregressive generation of multiple tokens per span."},
  {"front": "Why does T5 use relative position bias instead of absolute positional encodings?", "back": "Relative position bias generalizes better to sequence lengths unseen during training and makes the model aware of relative rather than absolute position. The bias is a learned scalar based on distance between positions."},
  {"front": "When would you choose an encoder-decoder model over a decoder-only model?", "back": "Encoder-decoder models excel at tasks with clear input-output structure (translation, summarization, structured extraction). The encoder builds bidirectional input understanding before the decoder generates."},
  {"front": "What is the text-to-text paradigm advantage in T5?", "back": "All NLP tasks are framed as text-to-text: classification outputs the label as text, translation outputs the translated sentence. This enables multi-task learning with a single loss function and architecture."},
  {"front": "Can T5 do in-context learning like GPT-3?", "back": "T5 was designed for fine-tuning, not in-context learning. Later versions like Flan-T5 can do few-shot after instruction tuning, but the encoder-decoder architecture makes in-context learning less natural than in decoder-only models."},
  {"front": "What did T5 find about design choices versus scale?", "back": "The T5 systematic ablation found that most reasonable design choices work roughly equally well. The marginal improvement from a better architecture is dwarfed by improvement from more parameters, data, or training time."}
]'></div>
