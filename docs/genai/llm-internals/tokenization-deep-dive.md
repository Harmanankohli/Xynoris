---
title: "Tokenization Deep Dive"
tags:
  - genai
  - llm-internals
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Tokenization Deep Dive

## TL;DR

Tokenization converts raw text into integer token IDs that a model can process. **Byte Pair Encoding (BPE)** is the dominant algorithm — it iteratively merges the most frequent character pairs until reaching a target vocabulary size. Understanding tokenization matters for interviews because it directly affects cost (tokens = billing units), context window utilization, multilingual performance, and subtle failure modes like trailing whitespace or code formatting. Key alternatives: **WordPiece** (BERT), **SentencePiece** (language-agnostic, used by LLaMA/Gemma), and **Unigram** (probabilistic variant).

## Intuition

Think of tokenization as building a compression dictionary for text. A character-level tokenizer is like ZIP with no learned patterns — it sees every character individually. A word-level tokenizer is like a dictionary — great for common words, but fails on anything new ("ChatGPT" becomes an unknown). BPE is the sweet spot: it learns subword units that handle common patterns efficiently while gracefully decomposing rare words into known pieces. "Tokenization" might become `["Token", "ization"]` — common enough to keep together, but even an unseen word like "tokenizzation" decomposes into `["token", "izz", "ation"]`.

!!! tip "Key Insight"
    Tokens are not words. A single English word averages ~1.3 tokens. Technical terms, URLs, and non-English text can be 3-5x more expensive per word because they decompose into many subword tokens.

## How It Works

### BPE Step-by-Step

**Training:**

1. Start with a character-level vocabulary (all individual characters + special tokens like `<|endoftext|>`).
2. Count every adjacent pair of symbols in the training corpus.
3. Merge the most frequent pair into a new symbol (e.g., `('t', 'h')` → `'th'`).
4. Update the corpus with the merged symbol.
5. Repeat steps 2-4 until the vocabulary reaches the target size (e.g., 50,257 for GPT-2, 100,256 for GPT-4, 128,256 for LLaMA 3).

**Inference (encoding a new string):**

1. Split the input into characters.
2. Apply the learned merge rules in the order they were learned (earlier = higher priority).
3. Return the final token IDs.

**Example**: Given merges `('e', 's') → 'es'`, `('th', 'e') → 'the'`, `('es', 't') → 'est'`:

```text
"test" → ['t', 'e', 's', 't']
       → ['t', 'es', 't']          (merge 'e'+'s')
       → ['t', 'es', 't']          ('th' not found, skip)
       → ['t', 'est']              (merge 'es'+'t')
```

### WordPiece vs SentencePiece vs BPE

| Feature | BPE (GPT-2/4) | WordPiece (BERT) | SentencePiece (LLaMA/Gemma) |
|---------|---------------|------------------|---------------------------|
| Merge criterion | Frequency | Likelihood (maximizes LM probability) | Frequency or Unigram |
| Vocabulary | Pre-tokenized on whitespace + punctuation | Same | Directly on raw text (no pre-tokenization) |
| Subword prefix | None | `##` for continuations | `▁` (U+2581) for word boundaries |
| Language support | English-centric (pre-tokenization splits on spaces) | Same | Language-agnostic (no whitespace assumption) |
| Encoding | Apply merges in order | Greedy longest-match | Viterbi or BPE |

### Vocab Size Trade-offs

| Vocab Size | Pros | Cons |
|-----------|------|------|
| Small (~8K) | Compact embedding table, better generalization on rare subwords | More tokens per sequence (wastes context), slower inference (more decode steps) |
| Medium (~32-50K) | Balanced trade-off | — |
| Large (~100-200K) | Fewer tokens per sequence, faster inference, better multilingual | Larger embedding matrix, more memory, sparser token frequency estimates |

!!! info "Rule of Thumb"
    LLaMA 1 used 32K tokens; LLaMA 2 expanded to 32K but later models (LLaMA 3) jumped to 128K to better handle code and multilingual text. GPT-4 uses ~100K (cl100k_base via tiktoken).

### Tokenization Artifacts

Common pitfalls that trip up practitioners:

- **Leading whitespace**: `" answer"` and `"answer"` may tokenize differently. GPT-2 prefixes a special Ġ character for leading spaces.
- **Trailing whitespace**: Can cause generation issues — some models treat trailing spaces as a signal to start a new token.
- **Numbers**: `"1234"` might be one token or `["12", "34"]` depending on frequency in training data. This affects arithmetic reasoning.
- **Code**: Indentation (`"    "`) may tokenize as one token or multiple spaces. Python's significant whitespace makes this critical.
- **Multilingual**: Non-Latin scripts (Chinese, Arabic) may use 3-5x more tokens per word than English, effectively reducing context window and increasing cost.

## Key Equations

**BPE merge objective** — at each step, select the pair $(a, b)$ that maximizes:

$$(a^*, b^*) = \arg\max_{(a,b)} \text{count}(a, b)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    BPE builds a vocabulary by greedily merging the most common character pairs, one at a time. Start with every character as its own symbol. Count how often each adjacent pair appears across all your training text. Merge the most frequent pair into one new symbol ("t" + "h" → "th"). Re-count, find the next most frequent pair, merge that. Repeat thousands of times. After enough rounds, common patterns like "ing," "the," "tion" become single tokens. Rare or unusual sequences stay as individual characters. The result: a vocabulary that compresses frequent English patterns tightly while still able to spell out anything character-by-character as a fallback.

**Unigram model objective** (SentencePiece variant) — maximize the log-likelihood of the corpus under a unigram language model:

$$\mathcal{L} = \sum_{i=1}^{|D|} \log P(x_i) = \sum_{i=1}^{|D|} \log \left( \sum_{s \in S(x_i)} \prod_{j} P(s_j) \right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Unigram tokenization starts with a large vocabulary and prunes it. The key insight: any word can be split into subwords in many different ways. "unhappiness" could be ["un", "happy", "ness"], ["un", "happi", "ness"], ["unhap", "pi", "ness"], etc. Each splitting option has a probability (multiply the independent probabilities of each piece). The objective picks the vocabulary — and each piece's probability — that makes all these splits as probable as possible across the whole training corpus. During inference, use the most likely splitting. This naturally drops rare, redundant subwords and keeps the most useful ones.

**Token-to-cost mapping** (for API billing):

$$\text{Cost} = \frac{n_{\text{prompt tokens}} \times p_{\text{prompt}} + n_{\text{completion tokens}} \times p_{\text{completion}}}{1000}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    API pricing is a taxi meter: one rate for input (what you send in) and a higher rate for output (what the model generates). Multiply each count by its rate, add them up. A "token" is roughly a word-piece — about 1.3 tokens per English word. The same content in Chinese might be 2–3× more tokens because CJK characters often map to multiple byte-tokens in GPT-family tokenizers. This is a real cost difference: the same conversation is structurally more expensive in some languages. Output is priced 3–5× higher than input because generation is memory-bandwidth-bound and slower — every output token requires a full model pass.

## Code Implementation

### Using tiktoken (OpenAI)

```python
import tiktoken

# Load the encoding for GPT-4 / GPT-4o
enc = tiktoken.encoding_for_model("gpt-4o")

text = "Tokenization is the foundation of LLMs."
tokens = enc.encode(text)
print(f"Token IDs: {tokens}")
print(f"Token count: {len(tokens)}")
print(f"Tokens: {[enc.decode([t]) for t in tokens]}")
# ['Token', 'ization', ' is', ' the', ' foundation', ' of', ' LLM', 's', '.']

# Cost estimation
cost_per_1k = 0.005  # $0.005 per 1K input tokens for GPT-4o-mini
n_tokens = len(tokens)
estimated_cost = (n_tokens / 1000) * cost_per_1k
print(f"Estimated input cost: ${estimated_cost:.6f}")
```

### Using SentencePiece (LLaMA, Gemma)

```python
import sentencepiece as spm

# Load a pre-trained SentencePiece model
sp = spm.SentencePieceProcessor(model_file="sentencepiece.model")

text = "Tokenization is the foundation of LLMs."
tokens = sp.encode(text, out_type=str)
token_ids = sp.encode(text, out_type=int)

print(f"Tokens: {tokens}")
# ▁Token ization ▁is ▁the ▁foundation ▁of ▁LL M s .
# Note the ▁ prefix indicating word boundaries

print(f"Token IDs: {token_ids}")
print(f"Token count: {len(token_ids)}")

# Decoding
decoded = sp.decode(token_ids)
assert decoded == text
```

### From Scratch: Simple BPE

```python
from collections import Counter

def train_bpe(text: str, num_merges: int) -> list[tuple[str, str]]:
    """Train BPE on a text corpus, returning merge rules."""
    # Start with character-level tokens
    tokens = list(text)
    merges = []

    for _ in range(num_merges):
        # Count adjacent pairs
        pairs = Counter(zip(tokens[:-1], tokens[1:]))
        if not pairs:
            break

        # Merge the most frequent pair
        best_pair = max(pairs, key=pairs.get)
        merged = best_pair[0] + best_pair[1]
        merges.append(best_pair)

        # Apply the merge
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == best_pair:
                new_tokens.append(merged)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens

    return merges

def encode_bpe(text: str, merges: list[tuple[str, str]]) -> list[str]:
    """Encode text using learned BPE merges."""
    tokens = list(text)
    for a, b in merges:
        merged = a + b
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
                new_tokens.append(merged)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens
    return tokens
```

## Interview Angle

- **"Why do LLMs use subword tokenization instead of word-level?"** — Word-level creates huge vocabularies and can't handle out-of-vocabulary words. Character-level is too granular (sequences get long, harder to learn long-range dependencies). Subword is the balance: compact vocabulary, handles rare words by decomposition, and captures common morphemes.
- **"How does tokenization affect cost?"** — API pricing is per-token. Non-English text, code with indentation, and URLs consume more tokens per character. A 1000-word Chinese prompt may cost 3-5x more than an English one.
- **"What's the difference between BPE and WordPiece?"** — BPE merges the most frequent pair; WordPiece merges the pair that maximizes the likelihood of the training data under a unigram language model. In practice, the results are very similar. WordPiece uses `##` prefixes for continuations.
- **"Why did LLaMA 3 increase vocab size to 128K?"** — Better multilingual support and more efficient code tokenization. Larger vocab means fewer tokens per sequence, which reduces inference cost and effectively extends the context window.

## Common Follow-Up Questions

- **Q: What happens if you tokenize with the wrong tokenizer?**
  A: You get garbage. Tokenizers are not interchangeable — each model has a specific tokenizer trained on specific data. Using GPT-2's tokenizer with LLaMA's weights produces nonsensical embeddings.

- **Q: How does tokenization affect reasoning ability?**
  A: Numbers tokenized inconsistently ("1234" vs "12" + "34") make arithmetic harder. Models must learn that these subword patterns represent numeric values, adding an implicit learning burden.

- **Q: Can you change a model's tokenizer after training?**
  A: Not easily. The embedding matrix and output head are tied to the vocabulary. Changing the tokenizer requires retraining or at minimum fine-tuning those layers. Some projects do "tokenizer surgery" to merge or extend vocabularies.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Assuming tokens ≈ words. Always check with the actual tokenizer. "Hello, world!" is 4 tokens in GPT-4, not 2.
    - **Mistake:** Ignoring special tokens. BOS (`<s>`), EOS (`</s>`), PAD, and UNK tokens are part of the vocabulary and affect sequence length calculations.
    - **Mistake:** Using the wrong tokenizer for token counting. `len(text.split())` does not equal `len(tokenizer.encode(text))`. Always use the model's actual tokenizer.
    - **Mistake:** Not accounting for tokenization in prompt engineering. A prompt that's "close" to the context limit may blow up when the user's input contains technical terms, URLs, or non-English text.

## Connections

- **→ [Positional Encodings](positional-encodings.md)**: Token IDs feed into the embedding layer, which combines with positional encodings to form the initial hidden states.
- **→ [Context Windows](context-windows.md)**: Context length is measured in tokens, not words. Tokenization efficiency directly determines how much text fits in the window.
- **→ [Decoding Strategies](decoding-strategies.md)**: Decoding operates over token logits. The tokenizer defines the output vocabulary.
- **→ [KV-Cache](kv-cache.md)**: Each token generates a key-value pair. More tokens = more KV-cache memory.
- **→ [Byte-Level Models](byte-level-models.md)**: The case against tokenization — byte-level models that operate on raw bytes instead of BPE, challenging the assumption that tokenization is necessary.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why do modern LLMs use subword tokenization instead of word-level tokenization?", "options": ["Subword tokenization is faster to compute than word-level", "Word-level creates huge vocabularies and cannot handle out-of-vocabulary words, while character-level produces overly long sequences. Subword balances both concerns.", "Subword tokenization produces fewer tokens per sentence than word-level", "Word-level tokenization requires language-specific rules that don&#39;t generalize"], "correct": 1, "explanation": "Word-level tokenization creates massive vocabularies and fails on unseen words (OOV problem). Character-level has no OOV issue but produces very long sequences that are harder for attention to process. Subword tokenization (BPE) gracefully decomposes rare words into known pieces while keeping common patterns as single tokens."}, {"question": "How does BPE determine which character pair to merge during training?", "options": ["It merges the pair that maximizes the unigram language model likelihood", "It merges the most frequently occurring adjacent pair in the training corpus", "It merges pairs based on semantic similarity scores", "It randomly selects pairs and keeps merges that reduce perplexity"], "correct": 1, "explanation": "BPE training iteratively counts all adjacent symbol pairs and merges the most frequent one. This is purely frequency-based—common patterns like &#39;th&#39;, &#39;ing&#39;, &#39;tion&#39; get merged early, while rare character combinations remain split. WordPiece uses likelihood maximization instead, but BPE&#39;s simplicity makes it dominant."}, {"question": "Why did LLaMA 3 increase its vocabulary size from 32K to 128K tokens?", "options": ["To support more programming languages in the training data", "To better handle multilingual text and code, resulting in fewer tokens per sequence which reduces inference cost and effectively extends the context window", "To reduce the embedding table memory footprint", "To match GPT-4&#39;s vocabulary size exactly"], "correct": 1, "explanation": "A larger vocabulary means more subwords are available as single tokens, so common patterns (especially in non-English text and code) require fewer tokens. This reduces per-word cost, extends effective context length, and speeds up inference by requiring fewer decode steps."}, {"question": "What is the difference between BPE and WordPiece merge criteria?", "options": ["BPE merges based on frequency while WordPiece merges based on maximizing the likelihood of the training data under a unigram language model", "BPE merges characters while WordPiece merges whole words", "BPE uses greedy search while WordPiece uses dynamic programming", "There is no meaningful difference in practice"], "correct": 0, "explanation": "BPE simply counts adjacent pair frequencies and merges the most common. WordPiece evaluates which merge maximizes the probability of the training corpus under a unigram language model, choosing merges that best explain the data. In practice the results are very similar, but the criterion differs."}, {"question": "Why does non-English text (e.g., Chinese) cost more per word when using English-centric tokenizers?", "options": ["Non-English characters require special encoding that doubles their token count", "Non-Latin scripts decompose into many more subword tokens per word because the tokenizer was trained primarily on English, effectively reducing context window and increasing API cost", "Non-English text is padded with additional special tokens", "The model processes non-English tokens more slowly"], "correct": 1, "explanation": "English-centric tokenizers like GPT-2&#39;s were trained predominantly on English data, so common English words map to single tokens while non-Latin scripts decompose into many subwords. A 1000-word Chinese prompt may require 3-5x more tokens than English, increasing both cost and context usage proportionally."}]'></div>

<div class="flashcard-deck" data-deck-id="tokenization-deep-dive" data-cards='[
  {"front": "What is BPE and how does it work?", "back": "Byte Pair Encoding (BPE) iteratively merges the most frequent adjacent character pairs in a corpus until reaching a target vocabulary size. It starts with individual characters and learns merge rules that decompose rare words while keeping common patterns as single tokens."},
  {"front": "Why does non-English text cost more with English-centric tokenizers?", "back": "English-centric tokenizers were trained predominantly on English data, so common English words are single tokens while non-Latin scripts decompose into many subwords. A 1000-word Chinese prompt may need 3-5x more tokens than English."},
  {"front": "How does tokenization affect the KV-cache?", "back": "Each token produces a key-value pair in the cache. More tokens per sequence means a larger KV-cache, so efficient tokenization (larger vocab) reduces cache memory pressure during inference."},
  {"front": "What is the difference between BPE and WordPiece merge criteria?", "back": "BPE merges the most frequent adjacent pair. WordPiece merges the pair that maximizes training data likelihood under a unigram language model. Results are similar in practice."},
  {"front": "What are common tokenization artifacts to watch for?", "back": "Leading/trailing whitespace tokenization differences, inconsistent number tokenization affecting arithmetic, code indentation issues, and multilingual text requiring more tokens per word."},
  {"front": "Why did LLaMA 3 increase its vocabulary to 128K tokens?", "back": "A larger vocabulary reduces tokens per sequence for multilingual text and code, lowering inference cost and effectively extending the context window while speeding up decoding."},
  {"front": "Can you change a model&#39;s tokenizer after training?", "back": "Not easily. The embedding matrix and output head are tied to the vocabulary. Changing requires retraining or at minimum fine-tuning those layers, though some projects do tokenizer surgery to extend vocabularies."}
]'></div>

