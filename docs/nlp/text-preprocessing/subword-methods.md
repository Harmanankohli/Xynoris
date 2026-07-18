---
title: "Subword Methods"
tags:
  - nlp
  - text-preprocessing
  - tokenization
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Subword Methods

Algorithms that split text into units between characters and words — frequent words stay whole, rare words decompose into meaningful pieces. This is the tokenization strategy behind virtually every modern language model.

## TL;DR

Subword tokenization solves the vocabulary-OOV trade-off by learning a compact vocabulary (30K–50K tokens) that can represent any text. Byte Pair Encoding (BPE) iteratively merges the most frequent character pairs. WordPiece merges pairs that maximize corpus likelihood. Unigram starts large and prunes. SentencePiece is a language-agnostic framework that operates on raw Unicode, making it work for any language without pre-tokenization. BPE powers GPT and LLaMA; WordPiece powers BERT; SentencePiece is used by T5, LLaMA, and multilingual models.

## Intuition

Think of subword tokenization like learning a compression algorithm. Common English words ("the", "is", "and") are so frequent they deserve their own tokens. But rare words like "defenestration" should be split into recognizable pieces ("de", "fen", "est", "ration") rather than becoming `<UNK>`. The algorithm learns which splits are most efficient by counting what appears often in the training text.

```mermaid
graph TD
    A["Input: 'unhappiness'"] --> B{Algorithm}
    B --> C["BPE: ['un', 'happiness']"]
    B --> D["WordPiece: ['un', '##happiness']"]
    B --> E["Unigram: ['un', 'happi', 'ness']"]
    C --> F["Learned from merge operations"]
    D --> G["Learned from likelihood maximization"]
    E --> H["Learned from vocabulary pruning"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Byte Pair Encoding (BPE)

Originally a data compression algorithm adapted for NLP by Sennrich et al. (2016).

**Training:**
1. Initialize vocabulary with all individual characters (plus a special end-of-word marker `</w>`)
2. Count all adjacent symbol pairs in the corpus
3. Merge the most frequent pair into a new symbol
4. Repeat step 2–3 for $V - |V_0|$ merges, where $V$ is the target vocabulary size and $|V_0|$ is the initial character vocabulary

**Example:**
```text
Corpus (with counts): "low" (5), "lower" (2), "newest" (6), "widest" (3)

Initial: l o w </w> → ['l', 'o', 'w', '</w>']
         n e w e s t </w> → ['n', 'e', 'w', 'e', 's', 't', '</w>']

Step 1: Most frequent pair: ('e', 's') → merge to 'es'
Step 2: Most frequent pair: ('es', 't') → merge to 'est'
Step 3: Most frequent pair: ('est', '</w>') → merge to 'est</w>'
Step 4: ('l', 'o') → 'lo'
Step 5: ('lo', 'w') → 'low'
...
```

**Encoding a new word:** Apply the learned merges in the same order:
```text
"lowest" → ['l', 'o', 'w', 'e', 's', 't', '</w>']
         → apply merge ('e','s') → ['l', 'o', 'w', 'es', 't', '</w>']
         → apply merge ('es','t') → ['l', 'o', 'w', 'est', '</w>']
         → apply merge ('est','</w>') → ['l', 'o', 'w', 'est</w>']
         → apply merge ('l','o') → ['lo', 'w', 'est</w>']
         → apply merge ('lo','w') → ['low', 'est</w>']
```

### WordPiece

Used in BERT, DistilBERT, and other Google models. Similar to BPE but uses a different merge criterion.

**Merge criterion:** Instead of frequency, WordPiece chooses the pair that maximizes the likelihood of the training data under a unigram language model:

$$\text{score}(a, b) = \frac{\text{freq}(ab)}{\text{freq}(a) \times \text{freq}(b)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    WordPiece scores a potential merge (a, b) by how much more often ab appears together than you'd
    expect if a and b were independent. If freq(a)=1000 and freq(b)=1000 and freq(ab)=999, then ab
    is almost always together → high score, merge them. If freq(ab)=5, they co-occur rarely despite
    both being common → low score. This is mutual information: pairs that appear together far more
    than by chance are good candidates to merge into a single token.

This is essentially mutual information — it prefers merging pairs that co-occur more than expected by chance. Compare with BPE, which would simply pick the pair with the highest $\text{freq}(ab)$.

**Encoding (greedy longest-match):**
```text
"unrelated" → try "unrelated" (not in vocab)
            → try "unrelat" (not in vocab)
            → try "unrela" (not in vocab)
            → "un" is in vocab → take it
            → try "related" (not in vocab)
            → try "relat" (not in vocab)
            → "rel" is in vocab → take it
            → ...
Result: ["un", "rel", "##at", "##ed"]
```

The `##` prefix marks continuation tokens — subwords that don't start a word.

### Unigram Language Model

Takes the opposite approach from BPE/WordPiece: start with a large vocabulary and prune it down.

**Training:**
1. Initialize with a large seed vocabulary (all substrings up to a certain length, or all substrings from the corpus)
2. Compute the probability of each subword using the unigram model:

$$P(x_i) = \frac{\text{count}(x_i)}{\sum_j \text{count}(x_j)}$$

3. For each subword, compute how much the total log-likelihood would decrease if it were removed
4. Remove the bottom 10–20% of subwords with the smallest impact
5. Repeat until the vocabulary reaches the target size

**Segmentation:** Given a word, find the segmentation that maximizes the total subword probability using the Viterbi algorithm:

$$\text{seg}^*(w) = \arg\max_{s \in \mathcal{S}(w)} \sum_{x_i \in s} \log P(x_i)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Unigram models each subword with a simple frequency-based probability P(x_i) = count(x_i)/total.
    To segment a word, you try all possible ways to split it and pick the split that maximizes the
    sum of log-probabilities of the pieces (Viterbi finds this efficiently). The pruning step removes
    subwords that hurt the total corpus log-likelihood the least — i.e., subwords that can be
    adequately covered by other pieces. Unlike BPE (which grows the vocabulary by merging), Unigram
    starts large and prunes down, which gives it a probabilistic framework for segmentation.

**Key advantage:** Unigram produces multiple possible segmentations with associated probabilities, enabling subword regularization (randomly sampling different segmentations during training to improve robustness).

### SentencePiece

A framework, not a specific algorithm. It implements both BPE and Unigram but with critical engineering decisions:

**Key properties:**
- **Language-agnostic**: Operates on raw Unicode input. No language-specific pre-tokenization (no whitespace splitting). The whitespace character `▁` (U+2581) is treated as a regular character, so tokenization and detokenization are lossless.
- **Reversible**: `decode(encode(text)) == text` exactly, including whitespace and special characters.
- **Works on raw text**: No need for a separate pre-tokenizer. This is essential for languages without whitespace (Chinese, Japanese) and for code.

```text
Input:  "Hello world"
Tokens: ["▁Hello", "▁world"]
Input:  "你好世界"
Tokens: ["▁你好", "世界"]
```

## Key Equations

### BPE Merge Frequency

BPE selects the adjacent token pair that appears most frequently in the corpus, merging them into a single token.

$$\text{merge}^* = \arg\max_{(a,b)} \text{count}(a \cdot b)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to find the two adjacent tokens **(a, b)** that appear next to each other most often in the corpus, then glue them into one new token **ab**. **count(a · b)** is simply a tally: scan the whole corpus and count every time you see token **a** immediately followed by token **b**. **argmax** picks the pair with the highest count. After merging, every occurrence of "a b" becomes "ab", and you scan again for the next best pair. Repeat until the vocabulary reaches the target size. It's greedy — always take the most frequent pair — and that greedy heuristic turns out to learn useful subwords.

where $\text{count}(a \cdot b)$ is the number of times tokens $a$ and $b$ appear adjacent in the tokenized corpus. This greedy merge process builds up the vocabulary from individual characters to common subwords.

### WordPiece Merge Score

WordPiece scores each token pair by how much they co-occur relative to their individual frequencies, preferring surprisingly common combinations.

$$\text{score}(a, b) = \frac{\text{freq}(ab)}{\text{freq}(a) \cdot \text{freq}(b)}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to prefer pairs that are more common together than you'd expect from their individual frequencies. **freq(ab)** counts how often tokens **a** and **b** appear adjacent. **freq(a) · freq(b)** is what that count would be if they were completely independent — purely by chance. Dividing gives a ratio: if **a** and **b** appear together 10× more than chance, the score is 10. BPE just takes the pair with the highest raw **count(a · b)**, so a very common but unsurprising pair like "e" + "s" can win. WordPiece's score filters out those boring common pairs and rewards only the combinations that are genuinely informative given how often each piece appears alone.

This is the pointwise mutual information (PMI) between the two tokens — it merges pairs that appear together more often than expected by chance, which tends to produce linguistically meaningful subwords. It prefers merging tokens that co-occur more than expected by chance, which tends to produce linguistically meaningful subwords.

### Unigram Likelihood

This objective sums the log-probability of each subword across all possible segmentations, weighting each segmentation by its probability.

$$\mathcal{L} = \sum_{s \in \mathcal{S}} \log P(s) = \sum_{s \in \mathcal{S}} \sum_{x_i \in s} \log P(x_i)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to train subword probabilities so that the most natural segmentations of each word score highest. **S** is the set of all possible ways to chop a word into pieces; each segmentation **s** is one such way. For a segmentation **s**, **log P(s) = Σ log P(xᵢ)** sums the log-probabilities of its individual pieces **xᵢ** — because the model assumes pieces are independent (unigram). Summing over all **s** means we consider every segmentation, weighted by its probability. Training maximizes **L** via EM: the E-step computes how likely each segmentation is; the M-step updates **P(xᵢ)** to fit. Pieces that appear in likely segmentations of many words earn high probability; useless pieces drop out and get pruned.

where $\mathcal{S}$ is the set of all possible segmentations weighted by their probability. The model uses the expectation-maximization algorithm to optimize subword probabilities — maximizing the likelihood of the data under the unigram model.

### Unigram Per-Segment Probability

Each subword's probability is proportional to its frequency in the corpus, normalized over all vocabulary items.

$$P(x_i) = \frac{\text{count}(x_i)}{\sum_{j=1}^{V} \text{count}(x_j)}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that each subword's probability is just its frequency share across all subword occurrences. **count(xᵢ)** tallies how many times piece **xᵢ** appears in the segmented corpus. The denominator **Σⱼ count(xⱼ)** sums counts for all **V** vocabulary pieces — total pieces used. Dividing gives **P(xᵢ)**: the fraction of all token slots occupied by piece **xᵢ**. Common pieces like "ing" get high **P**; rare pieces get low **P**. During pruning, pieces with the lowest **P** are removed from the vocabulary since removing them changes the total corpus likelihood the least — they are the least informative pieces.

This gives the unigram model a straightforward way to score and prune candidate subwords during vocabulary construction.

### Vocabulary Size vs. Compression

The compression ratio measures how many characters each token represents on average, reflecting how densely the tokenizer packs information.

$$\text{compression ratio} = \frac{\text{total characters}}{\text{total tokens}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to measure how many characters each token carries on average. **total characters** counts every character in the raw text; **total tokens** counts how many subword pieces the tokenizer splits that text into. If the ratio is 4.5, each token represents 4.5 characters on average. A small vocabulary forces many splits — character-level would give ratio 1.0 — while a huge vocabulary bundles long common words into single tokens, pushing the ratio up. The tradeoff: higher compression ratio means shorter sequences (faster attention) but a larger embedding matrix (more parameters). Typical BPE vocabularies target a ratio around 4–5 for English.

A larger vocabulary yields a higher compression ratio (more characters per token) but requires more parameters in the embedding layer.

## Code Implementation

### BPE from Scratch

```python
import re
from collections import Counter, defaultdict

def learn_bpe(corpus, num_merges):
    # Start with character-level tokens
    vocab = Counter()
    for word, freq in Counter(corpus).items():
        tokens = tuple(list(word) + ["</w>"])
        vocab[tokens] = freq

    merges = []
    for _ in range(num_merges):
        # Count all adjacent pairs
        pairs = defaultdict(int)
        for tokens, freq in vocab.items():
            for i in range(len(tokens) - 1):
                pairs[(tokens[i], tokens[i+1])] += freq

        if not pairs:
            break

        # Find most frequent pair
        best = max(pairs, key=pairs.get)
        merges.append(best)

        # Merge the best pair in all words
        new_vocab = {}
        for tokens, freq in vocab.items():
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == best:
                    new_tokens.append(tokens[i] + tokens[i+1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            new_vocab[tuple(new_tokens)] = freq
        vocab = new_vocab

    return merges

def apply_bpe(word, merges):
    tokens = list(word) + ["</w>"]
    for a, b in merges:
        i = 0
        while i < len(tokens) - 1:
            if tokens[i] == a and tokens[i+1] == b:
                tokens = tokens[:i] + [a + b] + tokens[i+2:]
            else:
                i += 1
    return tokens
```

### Using HuggingFace Tokenizers (BPE)

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

trainer = trainers.BpeTrainer(
    vocab_size=32000,
    min_frequency=2,
    special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
)
tokenizer.train(["corpus.txt"], trainer)
tokenizer.save("my_tokenizer.json")
```

### Using SentencePiece

```python
import sentencepiece as spm

# Train SentencePiece model (BPE or unigram)
spm.SentencePieceTrainer.train(
    input="corpus.txt",
    model_prefix="sp",
    vocab_size=32000,
    model_type="bpe",  # or "unigram"
    character_coverage=0.9995,
)

# Load and use
sp = spm.SentencePieceProcessor(model_file="sp.model")
tokens = sp.encode("Hello world", out_type=str)
# ['▁Hello', '▁world']
ids = sp.encode("Hello world", out_type=int)
# [8774, 278]
text = sp.decode(ids)  # "Hello world"
```

## Interview Angle

**What interviewers ask:**
- "What's the difference between BPE and WordPiece?" — BPE merges the most frequent pair; WordPiece merges the pair with the highest PMI (mutual information). BPE is simpler; WordPiece can produce more linguistically meaningful splits.
- "Why does GPT use BPE while BERT uses WordPiece?" — Historical choice. BPE is simpler and works well at scale. WordPiece's likelihood-based merging was preferred by Google. Both produce comparable results.
- "What is SentencePiece and why is it needed?" — It's a framework that treats text as raw bytes/characters without assuming whitespace separation, making it language-agnostic and reversible.

**What they look for:**
- Understanding that the merge criterion matters — it's not just "what's most frequent"
- Knowledge of the training/inference asymmetry (training is slow, encoding is fast lookup)
- Awareness of subword regularization and its benefits for robustness

## Common Follow-Up Questions

- **Q: How do you handle a completely new word during inference?**
  A: BPE and WordPiece decompose it into known subwords using learned merges or longest-match. If no subwords match (extremely rare), individual characters or bytes are used. Byte-level BPE (GPT-4, LLaMA) guarantees every possible string can be tokenized.

- **Q: What is subword regularization?**
  A: During training, randomly sample different valid segmentations of each word instead of always using the most likely one. This improves model robustness to segmentation variations. Implemented naturally in the Unigram model; requires explicit randomization in BPE.

- **Q: How does vocabulary size affect model performance?**
  A: Smaller vocab → more subword splits → longer sequences → more computation per sentence. But smaller embedding tables and better generalization. The typical sweet spot is 30K–50K for monolingual models, 100K+ for multilingual.

- **Q: Why does byte-level BPE use only 256 base tokens?**
  A: It operates on UTF-8 bytes, not characters. This means the base vocabulary is always exactly 256 (all possible byte values), and the model learns to compose characters, words, and even multi-byte Unicode from these bytes.

## Common Mistakes & Misconceptions

- **Mistake:** Thinking BPE and WordPiece are fundamentally different. They're both greedy merge-based algorithms — the only difference is the merge criterion (frequency vs. likelihood). The outputs are very similar in practice.
- **Mistake:** Confusing SentencePiece with a specific algorithm. SentencePiece is a tool/framework that implements both BPE and Unigram. It's not a third algorithm.
- **Mistake:** Assuming tokenization is deterministic. Unigram models support multiple valid segmentations. Even BPE can have edge cases with ties in merge frequency.
- **Mistake:** Ignoring the impact of pre-tokenization. GPT's tokenizer pre-splits on whitespace and punctuation before applying BPE. This means "hello!" and "hello" get different tokens, and the tokenizer can't learn cross-whitespace merges.
- **Mistake:** Applying the same tokenizer across languages without retraining. A tokenizer trained on English will produce terrible segmentation for Chinese or Arabic. Multilingual models use SentencePiece trained on mixed-language corpora.

## Connections

- **[Tokenization](tokenization.md)**: Subword methods are a specific category of tokenization strategy, sitting between word-level and character-level approaches.
- **[Embeddings](embeddings.md)**: Each subword token has its own embedding vector. The embedding table size is vocab_size × embed_dim.
- **[BERT Family](../language-models/bert-family.md)**: BERT uses WordPiece tokenization; understanding BERT requires understanding how WordPiece handles OOV via `##` continuation markers.
- **[GPT Family](../language-models/gpt-family.md)**: GPT-2/3/4 use byte-level BPE, which guarantees zero OOV at the cost of sometimes producing unintuitive splits.
- **[T5](../language-models/t5-encoder-decoder.md)**: T5 uses SentencePiece with a shared encoder-decoder vocabulary of 32K tokens.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does BPE decide which character pair to merge at each step?", "options": ["It merges the pair that maximizes corpus likelihood under a unigram model", "It merges the most frequent adjacent pair in the corpus", "It merges the pair with the highest pointwise mutual information", "It randomly selects from the top-10 most frequent pairs"], "correct": 1, "explanation": "BPE (Byte Pair Encoding) simply counts all adjacent symbol pairs in the corpus and merges the one with the highest frequency. This is simpler than WordPiece, which uses a likelihood-based criterion (mutual information). BPE&#39;s simplicity makes it fast and effective, which is why it powers GPT and LLaMA."}, {"question": "What is the key advantage of SentencePiece over language-specific tokenizers?", "options": ["SentencePiece produces shorter token sequences", "SentencePiece operates on raw Unicode without assuming whitespace separation, making it language-agnostic and reversible for any language", "SentencePiece uses a larger vocabulary than other methods", "SentencePiece is faster to train than BPE or WordPiece"], "correct": 1, "explanation": "SentencePiece treats whitespace as a regular character (represented as a special marker), so it doesn&#39;t rely on space-based word segmentation. This makes it work for languages without whitespace (Chinese, Japanese) and ensures lossless round-tripping: decode(encode(text)) == text exactly, including all whitespace."}, {"question": "How does the Unigram language model differ from BPE in its approach to vocabulary construction?", "options": ["Unigram and BPE use identical approaches but different merge criteria", "Unigram starts with a large vocabulary and prunes it down based on likelihood impact; BPE starts with characters and builds up through merges", "Unigram operates on whole words while BPE operates on characters", "Unigram is supervised while BPE is unsupervised"], "correct": 1, "explanation": "BPE and WordPiece are bottom-up: start with characters and iteratively merge. Unigram is top-down: start with a large seed vocabulary of all possible subwords, then iteratively remove the bottom 10-20% whose removal has the smallest impact on total log-likelihood. This produces multiple valid segmentations with associated probabilities."}, {"question": "What does the ## prefix mean in WordPiece tokenization?", "options": ["The token is a special reserved token", "The token is a continuation subword that does not start a new word — it continues from the previous token", "The token has been truncated to save space", "The token is part of the vocabulary but was not seen during training"], "correct": 1, "explanation": "In WordPiece, ## marks continuation tokens. For example, &#39;unrelated&#39; might tokenize as [un, ##rel, ##at, ##ed]. The first subword of each word has no prefix; subsequent subwords get ##. This encoding tells the model which tokens begin words vs. continue them, preserving word boundary information."}, {"question": "Why does byte-level BPE guarantee that any input string can be tokenized without UNK tokens?", "options": ["It uses a vocabulary of 100K+ tokens to cover all possible strings", "It operates on raw UTF-8 bytes (256 base tokens), so every possible byte value is in the vocabulary — any string is just a sequence of bytes", "It falls back to character-level tokenization for unknown strings", "It uses a separate neural network to handle out-of-vocabulary inputs"], "correct": 1, "explanation": "Byte-level BPE&#39;s base vocabulary is exactly 256 tokens — one for each possible byte value. Since any text is ultimately a sequence of bytes, every possible input can be represented. The model then learns to compose these bytes into larger subword units through merge operations, but the base coverage is always complete."}]'></div>

<div class="flashcard-deck" data-deck-id="subword-methods" data-cards='[
  {"front": "How does BPE build its vocabulary from a corpus?", "back": "BPE initializes with all individual characters, counts adjacent symbol pairs, merges the most frequent pair, and repeats. This greedy merge process builds up the vocabulary from characters to common subwords."},
  {"front": "What is the WordPiece merge criterion and how does it differ from BPE?", "back": "WordPiece score(a,b) = freq(ab) / (freq(a) * freq(b)), which is pointwise mutual information. It prefers pairs that co-occur more than expected by chance, unlike BPE which picks the most frequent pair."},
  {"front": "How does the Unigram language model approach vocabulary construction?", "back": "Unigram starts with a large vocabulary and prunes it down. It removes subwords with the smallest impact on total log-likelihood, repeating until the vocabulary reaches the target size."},
  {"front": "What is SentencePiece and why is it needed?", "back": "SentencePiece is a framework that operates on raw Unicode without assuming whitespace separation, making it language-agnostic and reversible. It implements both BPE and Unigram."},
  {"front": "What is subword regularization?", "back": "During training, randomly sample different valid segmentations of each word instead of always using the most likely one. This improves model robustness to segmentation variations."},
  {"front": "Why does byte-level BPE use only 256 base tokens?", "back": "It operates on UTF-8 bytes, not characters. The base vocabulary is always exactly 256 (all possible byte values), and the model learns to compose characters, words, and multi-byte Unicode from these bytes."},
  {"front": "What is the compression ratio in subword tokenization?", "back": "Compression ratio = total characters / total tokens. A larger vocabulary yields higher compression (more characters per token) but requires more embedding parameters. Typical BPE vocabularies target a ratio of 4-5 for English."}
]'></div>

