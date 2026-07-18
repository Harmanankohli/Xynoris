---
title: "Tokenization"
tags:
  - nlp
  - text-preprocessing
  - tokenization
  - "difficulty: beginner"
last_reviewed: 2026-07
---
# Tokenization

The process of splitting raw text into discrete units (tokens) that a model can process. The choice of tokenization strategy directly determines vocabulary size, out-of-vocabulary handling, and how well a model captures morphology.

## Tokenization Types

```mermaid
flowchart LR
    Text["Raw Text"] --> Word["Word-level<br/>Large vocab"]
    Text --> Char["Character-level<br/>Long sequences"]
    Text --> Subword["Subword (BPE, WP)<br/>Best balance"]
    Subword --> GPT["GPT uses BPE"]
    Subword --> BERT["BERT uses WordPiece"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Tokenization converts raw text into a sequence of integer IDs. Word-level tokenization creates one token per word but suffers from large vocabularies and OOV words. Character-level tokenization eliminates OOV problems but produces very long sequences. Subword tokenization (BPE, WordPiece) strikes a balance: frequent words stay whole, rare words split into meaningful pieces, keeping vocabulary compact while handling any input.

## Intuition

Think of tokenization like choosing the resolution of a camera. Word-level is like taking one photo of each object — great if you recognize the object, useless if you don't. Character-level is like zooming in to individual pixels — you never miss anything, but the image is enormous and hard to interpret. Subword is like adaptive resolution: keep familiar objects whole, zoom in only on unfamiliar parts.

```mermaid
graph TD
    A["Raw text: 'unhappiness'"] --> B{Tokenization Strategy}
    B --> C["Word: ['unhappiness']"]
    B --> D["Character: ['u','n','h','a','p','p','i','n','e','s','s']"]
    B --> E["Subword: ['un','happiness']"]
    C --> F["OOV if not in vocab"]
    D --> G["Long sequence, hard to learn"]
    E --> H["Compact, handles morphology"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Word-Level Tokenization

The simplest approach: split on whitespace and punctuation, assign each unique word an ID.

**Process:**
1. Lowercase and strip punctuation (optional normalization)
2. Split on whitespace: `"The cat sat"` → `["the", "cat", "sat"]`
3. Build vocabulary from training corpus
4. Replace each word with its integer ID

**Problems:**
- **Vocabulary explosion**: English has 100K+ unique words. Including morphological variants, names, and domain terms, vocabularies can exceed 1M.
- **Out-of-vocabulary (OOV)**: Any word not seen during training maps to `<UNK>`, losing all information.
- **No morphology**: "run", "running", "runs" are completely separate tokens with no shared representation.

### Character-Level Tokenization

Treat each character as a token. Vocabulary is tiny (26 letters + punctuation ≈ 100 tokens).

**Advantages:**
- Zero OOV problem — any string can be represented
- Tiny vocabulary, minimal memory

**Disadvantages:**
- Sequences become 5–10× longer, increasing computational cost
- Individual characters carry little semantic meaning — the model must learn to compose words from scratch
- Harder to learn long-range dependencies

### Subword Tokenization

The dominant approach in modern NLP. Splits text into units between characters and words — frequent substrings stay intact, rare words decompose into smaller pieces.

**Key insight:** A small vocabulary (30K–50K) can represent virtually any text by composing subword units. The algorithm learns which splits are most efficient from the training corpus.

**Example with BPE:**
```text
"tokenization" → ["token", "ization"]
"tokenize"     → ["token", "ize"]
"tokens"       → ["token", "s"]
"unknownword"  → ["unk", "no", "wn", "wo", "rd"]  (degraded but not lost)
```

## Key Equations

### Vocabulary Coverage

Coverage measures the fraction of token occurrences that belong to vocabulary tokens, showing how well the vocabulary captures the corpus.

The fraction of text covered by the vocabulary of size $V$:

$$\text{coverage}(V) = \frac{\sum_{t \in \text{vocab}(V)} \text{count}(t)}{\sum_{t \in \text{all tokens}} \text{count}(t)}$$

<!-- eli5-skip: explained in prose above -->

Coverage follows a Zipfian distribution — a small vocabulary covers most text, but diminishing returns set in quickly.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that a bigger vocabulary lets you read more of the text, but each extra word helps less than the last. Picture learning a new language by memorizing the most common words first. You pick the top **V** words from a dictionary and count how much of a sentence you can understand with just those. The coverage fraction is the percentage of text those vocabulary words cover. A couple hundred words already cover a lot, yet every word you add helps less than the previous one — that's the Zipfian trick.


### Sequence Length Trade-off

The average token length depends on vocabulary size — larger vocabularies produce longer tokens and therefore shorter sequences.

For a vocabulary of size $V$, the average token length $\bar{l}$ satisfies:

$$\bar{l} \approx \frac{\text{total characters}}{\text{total tokens}}$$

<!-- eli5-skip: explained in prose above -->

Larger $V$ → shorter sequences (more word-level), smaller $V$ → longer sequences (more character-level). The optimal $V$ balances sequence length against vocabulary memory.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that tokens carrying more meaning make for shorter sequences. Think of a recipe in two styles — one writes full words ("tablespoon", "teaspoon") and another uses short codes ("tbsp", "tsp"). The short-code version needs fewer symbols to say the same thing, so each token covers more meaning. The average token length is just total characters divided by total tokens: a bigger vocabulary means tokens sit closer to whole words, so the same sentence takes fewer tokens to write, while a smaller vocabulary pushes you toward long, character-style sequences.


### Byte Pair Encoding Merge Score

BPE selects the most frequent adjacent token pair at each step, greedily growing the vocabulary from characters upward.

$$\text{merge}^* = \arg\max_{(a,b) \in \text{pairs}} \text{freq}(a, b)$$

<!-- eli5-skip: explained in prose above -->

The frequency-based criterion is simple but effective — the most common pairs tend to be linguistically meaningful subword units.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to start from letters and repeatedly glue together the pair you see most. Imagine building a puzzle from single-letter pieces ("a", "b", "c") that you're allowed to glue into bigger pieces. Each round you scan the whole puzzle and find the neighboring pair that appears together most often — that pair becomes one new combined piece. The merge formula just says: pick the pair whose frequency is highest of all pairs and glue them. You repeat until the vocabulary looks right, and because the most frequent pairs tend to be meaningful chunks like "un" or "ing", the model ends up with useful subword units.


## Code Implementation

### Word-Level Tokenization (from scratch)

```python
import re
from collections import Counter

class WordTokenizer:
    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word2id = {}
        self.id2word = {}

    def fit(self, texts):
        words = []
        for text in texts:
            words.extend(re.findall(r'\b\w+\b', text.lower()))
        counter = Counter(words)
        most_common = counter.most_common(self.vocab_size - 2)
        self.word2id = {"<PAD>": 0, "<UNK>": 1}
        for i, (word, _) in enumerate(most_common, start=2):
            self.word2id[word] = i
        self.id2word = {v: k for k, v in self.word2id.items()}

    def encode(self, text):
        return [self.word2id.get(w, 1) for w in re.findall(r'\b\w+\b', text.lower())]

    def decode(self, ids):
        return " ".join(self.id2word.get(i, "<UNK>") for i in ids)
```

### Character-Level Tokenization

```python
class CharTokenizer:
    def __init__(self):
        self.char2id = {"<PAD>": 0, "<UNK>": 1}
        self.id2char = {}

    def fit(self, texts):
        chars = set("".join(texts))
        for i, c in enumerate(sorted(chars), start=2):
            self.char2id[c] = i
        self.id2char = {v: k for k, v in self.char2id.items()}

    def encode(self, text):
        return [self.char2id.get(c, 1) for c in text]
```

### Subword Tokenization with HuggingFace

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

# Train a BPE tokenizer
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
trainer = trainers.BpeTrainer(vocab_size=30000, special_tokens=["<PAD>", "<UNK>"])
tokenizer.train(files=["corpus.txt"], trainer=trainer)

# Encode
output = tokenizer.encode("tokenization is fascinating")
print(output.tokens)   # ['token', 'ization', 'is', 'fascin', 'ating']
print(output.ids)      # [4521, 892, 31, 7734, 2019]
```

## Interview Angle

**What interviewers ask:**
- "Why not just use word-level tokenization?" — OOV problem, vocabulary size, no morphological sharing. Subword solves all three.
- "How does BPE differ from WordPiece?" — BPE merges the most frequent pair; WordPiece merges the pair that maximizes the likelihood of the corpus under a unigram language model.
- "Why do modern LLMs use byte-level tokenization?" — It can represent any input (including code, emojis, non-Latin scripts) without an `<UNK>` token, using only 256 base tokens.

**What they look for:**
- Understanding that tokenization is not a trivial preprocessing step — it fundamentally shapes what the model can learn
- Knowledge of the OOV trade-off and why subword methods dominate
- Awareness that tokenization choices affect downstream performance (e.g., morphologically rich languages suffer more with word-level)

## Common Follow-Up Questions

- **Q: Why does GPT use byte-level BPE?**
  A: It operates on raw UTF-8 bytes (256 base tokens), so it can encode any text without a predefined character set. This is critical for multilingual and code models.

- **Q: How do you handle tokenization for languages without spaces (Chinese, Japanese)?**
  A: SentencePiece treats the input as a raw byte stream and learns segmentation jointly with subword units, avoiding the need for language-specific word segmentation.

- **Q: What happens to special characters and numbers?**
  A: Depends on the pre-tokenizer. Most implementations split on whitespace and punctuation first, then apply subword splitting to each piece. Numbers often get split digit-by-digit.

- **Q: How does vocabulary size affect model performance?**
  A: Smaller vocab → longer sequences (more computation), better generalization to rare words. Larger vocab → shorter sequences, better coverage of frequent words. 30K–50K is the typical sweet spot.

## Common Mistakes & Misconceptions

- **Mistake:** Treating tokenization as a solved, unimportant step. In reality, poor tokenization can cripple a model — if domain-specific terms always split into meaningless fragments, the model can never learn their semantics.
- **Mistake:** Assuming tokenization is language-agnostic. Whitespace splitting works for English but fails for Chinese, Thai, or agglutinative languages like Turkish where a single word may carry the meaning of an English sentence.
- **Mistake:** Confusing token IDs with embeddings. Tokenization produces integer IDs; embeddings are learned dense vectors mapped from those IDs. Tokenization happens before the model even sees the data.
- **Mistake:** Ignoring the impact on sequence length. A model with a 512-token context window covers ~380 words with subword tokenization but only ~250 words with character-level — a significant difference for long documents.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"tokenization","label":"Tokenization","url":"./"},"next":[{"id":"subword-methods","label":"Subword Methods","url":"subword-methods.md"},{"id":"embeddings","label":"Embeddings","url":"embeddings.md"}],"related":[{"id":"bert-family","label":"BERT Family","url":"../language-models/bert-family.md","desc":"WordPiece vs BPE tokenization"},{"id":"nlp-index","label":"Text Preprocessing","url":"../index.md","desc":"First step in NLP pipeline"}]}'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the main disadvantage of word-level tokenization compared to subword tokenization?", "options": ["Word-level tokenization is slower to compute", "Word-level tokenization suffers from vocabulary explosion and out-of-vocabulary (OOV) words, with no morphological sharing between word forms", "Word-level tokenization cannot handle punctuation", "Word-level tokenization requires more training data than subword tokenization"], "correct": 1, "explanation": "English has 100K+ unique words, and including morphological variants can exceed 1M. Any word not in the training vocabulary maps to UNK, losing all information. Additionally, related forms like run/running/runs are completely separate tokens with no shared representation, unlike subword methods that decompose them into shared pieces."}, {"question": "Why does GPT use byte-level BPE instead of character-level BPE?", "options": ["Byte-level BPE produces shorter sequences than character-level BPE", "Byte-level BPE operates on raw UTF-8 bytes (256 base tokens), so it can encode any input including code, emojis, and non-Latin scripts without an UNK token", "Byte-level BPE is faster to train than character-level BPE", "Byte-level BPE produces more linguistically meaningful tokens"], "correct": 1, "explanation": "Byte-level BPE uses 256 base tokens (all possible byte values) instead of a character set. This means any input — including code, emojis, non-Latin scripts, and special characters — can be represented without ever producing an UNK token. This is critical for multilingual and code models."}, {"question": "What is the key difference between BPE and WordPiece merge criteria?", "options": ["BPE merges the most frequent pair; WordPiece merges the pair that maximizes corpus likelihood (mutual information)", "BPE and WordPiece use identical merge criteria but different preprocessing", "BPE operates on characters while WordPiece operates on words", "BPE is deterministic while WordPiece uses random sampling"], "correct": 1, "explanation": "BPE simply picks the adjacent pair with the highest frequency count. WordPiece picks the pair with the highest pointwise mutual information: freq(ab) / (freq(a) * freq(b)). This means WordPiece prefers merging tokens that co-occur more than expected by chance, often producing more linguistically meaningful subwords."}, {"question": "How does vocabulary size affect the trade-off between sequence length and model performance?", "options": ["Larger vocabulary always produces better performance regardless of sequence length", "Larger vocabulary produces shorter sequences (more word-level) but needs more embedding parameters; smaller vocabulary produces longer sequences but better generalization to rare words", "Vocabulary size has no effect on sequence length or performance", "Smaller vocabulary always produces better performance due to stronger regularization"], "correct": 1, "explanation": "There is a fundamental trade-off: larger V means more tokens stay whole (shorter sequences, less computation per sentence) but larger embedding tables and worse handling of rare words. Smaller V means more subword splits (longer sequences, more computation) but better generalization. 30K-50K is the typical sweet spot."}, {"question": "Why is tokenization not just a trivial preprocessing step?", "options": ["Tokenization only matters for research papers, not production systems", "Tokenization fundamentally shapes what the model can learn — if domain-specific terms always split into meaningless fragments, the model can never learn their semantics", "Tokenization is trivial and has no impact on model performance", "Tokenization only affects inference speed, not model quality"], "correct": 1, "explanation": "Tokenization determines the vocabulary, which directly affects what the model can represent. If domain-specific terms are always split into meaningless subword fragments, the model must learn their semantics from scratch each time. Poor tokenization can cripple a model&#39;s ability to handle domain-specific text, morphologically rich languages, or code."}]'></div>

<div class="flashcard-deck" data-deck-id="tokenization" data-cards='[
  {"front": "What are the three main levels of tokenization and their trade-offs?", "back": "Word-level: simple but suffers from OOV and large vocabularies. Character-level: zero OOV but produces very long sequences. Subword: balances both - frequent words stay whole, rare words split into meaningful pieces."},
  {"front": "How does BPE differ from WordPiece in merge criteria?", "back": "BPE merges the most frequent adjacent pair (frequency-based). WordPiece merges the pair that maximizes corpus likelihood under a unigram language model (mutual-information-based)."},
  {"front": "Why do modern LLMs use byte-level tokenization?", "back": "Byte-level BPE operates on raw UTF-8 bytes (256 base tokens), so it can encode any input including code, emojis, and non-Latin scripts without ever producing an UNK token."},
  {"front": "How does vocabulary size affect model performance?", "back": "Smaller vocabularies produce longer sequences (more computation) but better generalization to rare words. Larger vocabularies produce shorter sequences but require larger embedding tables. The sweet spot is 30K-50K tokens."},
  {"front": "What is the coverage metric for tokenization?", "back": "Coverage measures the fraction of token occurrences belonging to vocabulary tokens. It follows a Zipfian distribution - a small vocabulary covers most text but diminishing returns set in quickly."},
  {"front": "How do you handle tokenization for languages without spaces like Chinese?", "back": "SentencePiece treats the input as a raw byte stream and learns segmentation jointly with subword units, avoiding the need for language-specific word segmentation."}
]'></div>

