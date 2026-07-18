---
title: "Perplexity"
tags:
  - nlp
  - evaluation
  - perplexity
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Perplexity

## TL;DR

**Perplexity** is the standard metric for how well a language model predicts text. Think of it as "how surprised is the model by the actual next word?" A perplexity of 50 means the model was roughly as uncertain as if it were picking uniformly from 50 equally likely words. Lower is better: a model that's always confident and right has low perplexity; a model that's perpetually confused has high perplexity. A perfect model has perplexity 1 (always certain of the right word); a model guessing randomly among a vocabulary of 50,000 words would have perplexity 50,000. Perplexity is useful for comparing language models on the same benchmark, but it doesn't directly predict how useful a model is at generating helpful text.

## Intuition

Imagine you are reading a mystery novel and trying to guess each next word. A good reader (model) guesses correctly most of the time — they are rarely surprised. A bad reader is constantly surprised by every word. Perplexity quantifies this surprise averaged over an entire text.

Think of it like a multiple-choice test where the model gets to assign probabilities to each possible next word. If the correct answer keeps getting low probability, the model is "perplexed" — hence the name. A perplexity of 10 means the model is effectively choosing among 10 equally likely options at each step.

## How It Works

### Definition

Given a test set $W = w_1, w_2, \ldots, w_N$ and a language model that assigns probability $P(w_i \mid w_{<i})$ (the probability of the next token given all previous tokens) to each position, perplexity is defined as:

$$PP(W) = \exp\left(-\frac{1}{N}\sum_{i=1}^{N}\log P(w_i \mid w_{<i})\right)$$

This is the exponentiation of the average cross-entropy loss over the test set.

### Relationship to Cross-Entropy

Cross-entropy $H$ measures the average number of bits needed to encode the test data using the model:

$$H(W) = -\frac{1}{N}\sum_{i=1}^{N}\log_2 P(w_i \mid w_{<i})$$

???+ eli5 "🧸 Explain Like I'm 5"
    At each position the model guesses the next word. P(w_i | w_{<i}) is how much probability the
    model put on the word that actually came. A perfect model that always guesses right puts
    probability 1 on every word → log(1) = 0 → average loss = 0 → exp(0) = 1 perplexity. A
    confused model spreads probability across many words → small P → negative log is large →
    high perplexity. Cross-entropy H is the same thing but in bits (log base 2 instead of ln),
    so PP = 2^H. A perplexity of 100 means the model is roughly as confused as if it had to
    choose uniformly among 100 equally likely words at each step.

Perplexity is simply $\text{PP} = 2^{H}$ (when using log base 2) or equivalently $\exp(H)$ (when using natural log). They contain the same information — perplexity is just more interpretable.

### Per-Token vs. Sequence-Level

For a sequence of length $N$, you can compute:

- **Sequence-level perplexity**: exponentiated total log-probability (useful for short texts)
- **Token-level perplexity**: exponentiated average log-probability (standard; normalizes by length)

Token-level is standard because it makes scores comparable across sequences of different lengths.

### What the Values Mean

| Perplexity | Interpretation |
|------------|----------------|
| 1 | Perfect prediction (model assigns probability 1 to every token) |
| $V$ | Uniform distribution over vocabulary (random guessing) |
| > $V$ | Model is worse than random (likely overfit or data distribution mismatch) |

For English, typical transformer LMs achieve perplexity in the range 5–30 on standard benchmarks like WikiText-103, depending on model size.

### Why It Matters for Interviews

Perplexity is the default intrinsic evaluation metric for language models. It is fast to compute, does not require generation, and correlates (imperfectly) with downstream task performance. Interviewers expect you to know the formula, the intuition, and critically — the limitations.

## Key Equations

**Core definition:**

Perplexity exponentiates the average negative log-likelihood per token, converting it into an interpretable measure of model uncertainty.

$$PP(W) = \exp\left(-\frac{1}{N}\sum_{i=1}^{N}\log P(w_i \mid w_{<i})\right)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to measure average surprise per word, then express it as a "branching factor." For each position **i**, **P(wᵢ | w_{<i})** is the model's probability for the actual next word given everything before it **w_{<i}**. Taking **−log** flips that to a surprise score: a confident prediction near probability 1 scores near 0, while a shocked wrong prediction near probability 0 scores very high. Averaging those **−log P** values over all **N** words gives the cross-entropy, and wrapping in **exp(·)** converts to perplexity — **PP(W) = 10** means the model was, on average, as uncertain as choosing uniformly among 10 options at each step.

A perplexity of $k$ means the model is as uncertain as if it were choosing uniformly among $k$ equally likely options at each step — lower is better.

**Equivalently written with averaged NLL:**

This form makes the relationship to cross-entropy explicit: perplexity is just exponentiated average negative log-likelihood.

$$PP = \exp(\text{NLL} / N)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that perplexity is your training loss on an exponential scale. **NLL/N** is the average cross-entropy loss per token — the same number a training loop prints as "loss." Wrapping it in **exp(·)** converts from nats to a branching-factor count: loss 0 → **PP** = 1 (perfect model), loss 2.3 → **PP** ≈ 10 (confused among 10 options). Because the exponent is linear in NLL, each additional nat of loss multiplies perplexity by **e ≈ 2.7**.

Since NLL is the average per-token loss, this form clarifies that perplexity grows exponentially with the loss — each nat of cross-entropy multiplies perplexity by $e$.

**Relationship to bits-per-character (BPC) when using base-2 log:**

When using base-2 logarithms, perplexity relates directly to bits — the exponent of the average number of bits needed to encode each token.

$$PP = 2^{H}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to connect cross-entropy to perplexity with a single exponentiation. **H** is cross-entropy measured in bits (using log₂) — the average number of bits needed to encode each word under the model. Perplexity is then **2^H**: if the model needs 4 bits per word (**H = 4**), perplexity is **2^4 = 16** equally likely options. Whether you compute H in nats or bits, **exp(H_nats)** and **2^{H_bits}** always give the same perplexity number — just different units for the same information.

A cross-entropy of 4 bits corresponds to a perplexity of 16, meaning the model is confused among 16 equally likely tokens at each step.

**For a unigram model with empirical distribution $q$:**

This formulation computes perplexity for a model that predicts each token independently, ignoring any context — useful as a baseline.

$$PP = \exp\left(-\sum_{w} q(w) \log P(w)\right)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to measure how badly the model's word probabilities **P(w)** mismatch the actual word frequencies **q(w)**. The sum **−Σ q(w) log P(w)** is a weighted average surprise: each word **w** contributes proportionally to how often it actually appears (**q(w)**), and the surprise is **−log P(w)** — how low the model's probability is for it. Exponentiation turns that average into perplexity. If the model perfectly matches reality (**P = q** everywhere), this equals the corpus entropy; any mismatch pushes it higher.

A unigram model typically achieves much higher perplexity than a contextual model because it cannot use surrounding words to reduce uncertainty about the next token.

## Code Implementation

```python
import torch
import torch.nn.functional as F

def compute_perplexity(logits, targets, ignore_index=-100):
    """
    Compute perplexity from model logits and target token IDs.

    Args:
        logits: (batch, seq_len, vocab_size) raw model outputs
        targets: (batch, seq_len) ground truth token IDs
        ignore_index: token ID to exclude from loss (e.g., padding)

    Returns:
        Perplexity (scalar float)
    """
    # Shift for autoregressive: predict token i+1 from position i
    shift_logits = logits[:, :-1, :].contiguous()
    shift_targets = targets[:, 1:].contiguous()

    # Flatten
    shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    shift_targets = shift_targets.view(-1)

    # Cross-entropy (averaged over non-ignored tokens)
    loss = F.cross_entropy(
        shift_logits, shift_targets, ignore_index=ignore_index
    )

    # Perplexity = exp(average cross-entropy)
    return torch.exp(loss).item()


def compute_perplexity_manual(model, tokenizer, text, device="cpu"):
    """Compute perplexity of a string using a HuggingFace model."""
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
    return torch.exp(outputs.loss).item()
```

## Interview Angle

**Common question**: "A model achieves perplexity 15 on your test set. Is it good?"

- **Expected answer**: It depends on the task, domain, and baseline. 15 is reasonable for open-domain English but meaningless without context. Compare to a baseline (e.g., n-gram model) or prior work on the same benchmark.
- **Red flag answer**: "Yes, lower is always better" — this ignores distribution mismatch, tokenization differences, and the fact that perplexity doesn't directly measure generation quality.

**Other angles**:
- Perplexity can be misleading if models use different tokenizers (BPE vs. character-level) because token count $N$ changes.
- A model can have low perplexity but generate incoherent text (exposure bias).
- Perplexity is computed with teacher forcing — the model sees ground truth at each step, which doesn't reflect actual generation.

## Common Follow-Up Questions

1. **"Can perplexity be used to compare models with different vocabularies?"**

   Not directly. Different tokenizers produce different $N$ values, making perplexities incomparable. You need to convert to bits-per-character (BPC) for a fair comparison.

2. **"What does infinite perplexity mean?"**

   The model assigns probability 0 to some observed token. This means $\log P = -\infty$, so $\text{PP} = \infty$. Smoothing techniques or clipping are needed.

3. **"How does perplexity relate to downstream task performance?"**

   It correlates with quality on many tasks but is an imperfect proxy. A model can achieve low perplexity through memorization without genuine understanding. Always validate on task-specific metrics.

4. **"Why use exponentiation instead of just reporting average NLL?"**

   Perplexity has a direct interpretation: "the model is confused among this many equally likely tokens at each step." NLL in nats or bits is less intuitive.

## Common Mistakes

- **Forgetting to shift logits**: In autoregressive models, logit at position $i$ predicts token $i+1$. Not shifting gives inflated (worse) perplexity.
- **Including padding/ignore tokens**: Ensure `ignore_index` is set correctly, otherwise padding tokens inflate the loss.
- **Comparing across tokenizers**: BPE tokenized perplexity 20 ≠ character-level perplexity 20. Always note the tokenizer.
- **Confusing train vs. test perplexity**: Low train perplexity with high test perplexity signals overfitting.
- **Using perplexity as the sole metric**: It measures likelihood assignment, not generation fluency, coherence, or factual accuracy.

## Connections

- **Cross-entropy loss**: Perplexity is literally the exponential of cross-entropy. Any training run that minimizes cross-entropy is implicitly minimizing perplexity.
- **Bits-per-character (BPC)**: Used for character-level models; a normalized version of perplexity that avoids tokenizer dependency.
- **BLEU / ROUGE**: Unlike perplexity (intrinsic), these are extrinsic metrics that evaluate generated text. Perplexity does not require generation; BLEU/ROUGE do.
- **KL divergence**: A model's perplexity on data drawn from the true distribution is directly related to the KL divergence between the model and the true distribution.
- **Scaling laws**: As model size increases, test perplexity decreases predictably following power laws (Kaplan et al., 2020).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does a perplexity of 10 mean intuitively?", "options": ["The model makes 10 errors per sentence", "The model is effectively choosing among 10 equally likely options at each prediction step, measuring the model uncertainty", "The model has 10 parameters", "The model processes 10 tokens per second"], "correct": 1, "explanation": "Perplexity of 10 means the average surprise per token is equivalent to uniformly choosing among 10 options. Lower perplexity means the model is more confident in its predictions. A perfect model has perplexity 1 (no surprise), while a random model over V tokens has perplexity V."}, {"question": "What is the relationship between perplexity and cross-entropy?", "options": ["They are unrelated metrics", "Perplexity is the exponentiated average cross-entropy: PP = exp(H), where H is the average negative log-likelihood per token", "Perplexity is the inverse of cross-entropy", "Cross-entropy is always higher than perplexity"], "correct": 1, "explanation": "Cross-entropy H measures the average number of bits (nats) needed to encode test data using the model. Perplexity = exp(H) converts this to an interpretable scale: the effective number of equally likely choices per step. They contain identical information but perplexity is more intuitive."}, {"question": "Why can perplexity be misleading when comparing models with different tokenizers?", "options": ["Perplexity is always reliable for comparison", "Different tokenizers produce different sequence lengths N and vocabulary sizes, making the exponentiated average NLL incomparable; converting to bits-per-character (BPC) normalizes for tokenizer differences", "Tokenizers do not affect perplexity", "Only identical models can be compared with perplexity"], "correct": 1, "explanation": "A BPE tokenizer splitting text into fewer tokens than a character-level tokenizer changes N, the denominator in the average. The same text gets different perplexity values with different tokenizers. BPC (bits-per-character) normalizes by character count, enabling fair cross-tokenizer comparison."}, {"question": "A model achieves very low perplexity on the training set but high perplexity on the test set. What does this indicate?", "options": ["The model is well-calibrated", "The model is overfitting: it has memorized training data rather than learning generalizable language patterns, leading to poor generalization", "The test set is corrupted", "The model needs more training epochs"], "correct": 1, "explanation": "A large gap between train and test perplexity is a classic overfitting signal. The model has memorized training examples rather than learning generalizable language patterns. Solutions include regularization, dropout, more training data, or early stopping based on validation perplexity."}, {"question": "Can a model have low perplexity but generate incoherent text?", "options": ["No, low perplexity always guarantees coherent generation", "Yes, because perplexity is computed with teacher forcing (model sees ground truth at each step) which does not reflect actual autoregressive generation where errors compound", "Low perplexity models always generate perfectly", "Perplexity measures generation quality directly"], "correct": 1, "explanation": "Perplexity uses teacher forcing: at each step the model sees the correct previous token. During actual generation, the model sees its own (potentially wrong) predictions, leading to error compounding (exposure bias). A model can assign high probability to correct tokens during evaluation while generating incoherent text when sampling."}]'></div>

<div class="flashcard-deck" data-deck-id="perplexity" data-cards='[
  {"front": "What does a perplexity of 10 mean intuitively?", "back": "The model is effectively choosing among 10 equally likely options at each prediction step. Lower perplexity means the model is more confident. A perfect model has perplexity 1; a random model over V tokens has perplexity V."},
  {"front": "What is the relationship between perplexity and cross-entropy?", "back": "Perplexity is the exponentiated average cross-entropy: PP = exp(H), where H is the average negative log-likelihood per token. They contain identical information but perplexity is more interpretable as a branching factor."},
  {"front": "Why can perplexity be misleading when comparing models with different tokenizers?", "back": "Different tokenizers produce different sequence lengths N and vocabulary sizes, making the exponentiated average NLL incomparable. Convert to bits-per-character (BPC) to normalize for tokenizer differences."},
  {"front": "What does infinite perplexity mean?", "back": "The model assigns probability 0 to some observed token, meaning log P = -infinity. This requires smoothing techniques or probability clipping to avoid."},
  {"front": "How does perplexity relate to downstream task performance?", "back": "It correlates with quality on many tasks but is an imperfect proxy. A model can achieve low perplexity through memorization without genuine understanding. Always validate on task-specific metrics."},
  {"front": "What is the most common mistake when computing perplexity?", "back": "Forgetting to shift logits in autoregressive models - logit at position i predicts token i+1. Not shifting gives inflated (worse) perplexity. Also: including padding tokens without ignore_index."},
  {"front": "Can perplexity be used to compare models with different vocabularies?", "back": "Not directly. Different tokenizers produce different N values. Convert to bits-per-character (BPC) for a fair comparison, which normalizes the sequence length to characters instead of tokens."}
]'></div>

