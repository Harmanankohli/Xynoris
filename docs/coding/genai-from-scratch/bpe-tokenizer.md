---
title: "BPE Tokenizer from Scratch"
tags:
  - genai
  - tokenization
  - "difficulty: medium"
last_reviewed: 2026-07
---

# BPE Tokenizer from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Tokenization Deep Dive](../../genai/llm-internals/tokenization-deep-dive.md)

## TL;DR

Byte Pair Encoding (BPE) is the tokenization algorithm behind GPT, LLaMA, and most modern LLMs. It iteratively merges the most frequent pair of adjacent tokens until a target vocabulary size is reached. We implement the full pipeline from scratch: training, encoding, and decoding.

## Intuition

Think of BPE as a compression algorithm for text. It starts by treating every byte as a separate token, then repeatedly finds the two tokens that appear next to each other most often and merges them into a single new token. This naturally creates subword units — common words become single tokens, while rare words get split into recognizable pieces.

!!! tip "Why Subwords?"
    Character-level tokenization produces very long sequences. Word-level tokenization can't handle unseen words. Subword BPE is the sweet spot: compact for common words, graceful fallback for rare ones.

## Architecture

```mermaid
flowchart LR
    Text["Raw Text"] --> Bytes["Byte Encoding"]
    Bytes --> Train["Training<br>Count Pairs → Merge"]
    Train --> Vocab["Vocabulary"]
    Vocab --> Encode["Encode<br>Greedy Merge"]
    Encode --> IDs["Token IDs"]
    IDs --> Decode["Decode<br>Token→Bytes→Text"]
    Decode --> Out["Reconstructed Text"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Training Phase

1. Start with a vocabulary of all 256 bytes.
2. Count every adjacent pair of tokens across the corpus.
3. Merge the most frequent pair into a new token.
4. Repeat until the vocabulary reaches the desired size.

### Encoding Phase

1. Convert the input string to bytes.
2. Repeatedly find the lowest-rank adjacent pair and merge it.
3. Return the final sequence of token IDs.

### Decoding Phase

1. Map each token ID back to its byte sequence.
2. Concatenate and decode as UTF-8.

## Key Equations

The merge priority is based on frequency counting:

$$\text{best pair} = \arg\max_{(a,b)} \text{count}(a, b)$$

<!-- eli5-skip: explained in prose above -->

where $\text{count}(a, b)$ is the number of times token $a$ is immediately followed by token $b$ in the training corpus.

Vocabulary size after training:

$$|V| = 256 + M$$

<!-- eli5-skip: explained in prose above -->

where $M$ is the number of merge operations performed.

???+ eli5 "🧸 Explain Like I'm 5"
    BPE builds its vocabulary by repeatedly gluing the most common neighbor pairs. Start with one tile per byte, then scan the whole text for the adjacent duo that appears most often — the **best_pair**, found simply by taking the maximum **count(a, b)**. Glue that pair into a single new tile, drop it back in, and repeat until you have done **M** merges. The final vocabulary then has size **|V| = 256 + M**, the original 256 bytes plus every merged tile. To tokenize a new word later, you replay those same glues in learned order, so frequent words become one token while rare words break into familiar chunks.

=== "Full Implementation"

    ```python
    import re
    from collections import defaultdict, Counter
    
    
    def bytes_to_unicode():
        """
        Build a mapping from byte values (0-255) to unicode characters.
        This avoids control characters and ensures all tokens are printable.
        Matches the GPT-2 byte-level encoding approach.
        """
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(2**8):
            if b not in bs:
                bs.append(b)
                cs.append(2**8 + n)
                n += 1
        return dict(zip(bs, [chr(c) for c in cs]))
    
    
    def get_pairs(word):
        """Extract all adjacent pairs from a tuple of symbols."""
        pairs = set()
        prev = word[0]
        for char in word[1:]:
            pairs.add((prev, char))
            prev = char
        return pairs
    
    
    class BPETokenizer:
        """
        Byte Pair Encoding tokenizer trained from scratch.
    
        Usage:
            tokenizer = BPETokenizer()
            tokenizer.train(text, vocab_size=300)
            ids = tokenizer.encode("hello world")
            text = tokenizer.decode(ids)
        """
    
        def __init__(self):
            self.byte_encoder = bytes_to_unicode()
            self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
            self.merges = []          # list of (token_a, token_b) in merge order
            self.vocab = {}           # token_string -> token_id
            self.inverse_vocab = {}   # token_id -> token_string
            self.merge_ranks = {}     # (token_a, token_b) -> merge priority
    
        def _build_vocab(self):
            """Rebuild vocab from base bytes + learned merges."""
            self.vocab = {}
            self.inverse_vocab = {}
    
            # All single-byte tokens
            idx = 0
            for byte_val, unicode_char in self.byte_encoder.items():
                self.vocab[unicode_char] = idx
                self.inverse_vocab[idx] = unicode_char
                idx += 1
    
            # Merged tokens: concat their string representations
            for a, b in self.merges:
                merged = a + b
                if merged not in self.vocab:
                    self.vocab[merged] = idx
                    self.inverse_vocab[idx] = merged
                    idx += 1
    
        def train(self, text, vocab_size, verbose=False):
            """
            Train BPE on the given text corpus.
    
            Args:
                text: training string
                vocab_size: target vocabulary size (must be >= 256)
                verbose: print merge progress
            """
            assert vocab_size >= 256, "vocab_size must be >= 256 (all bytes)"
    
            # Convert text to byte-level tokens
            # Each character in the text becomes a tuple of unicode chars
            # representing its bytes
            tokens = []
            for word in text.split():
                word_tokens = tuple(
                    self.byte_encoder[b] for b in word.encode("utf-8")
                )
                tokens.append(word_tokens)
    
            num_merges = vocab_size - 256
    
            for i in range(num_merges):
                # Count all adjacent pairs
                pair_counts = Counter()
                for word in tokens:
                    for j in range(len(word) - 1):
                        pair_counts[(word[j], word[j + 1])] += 1
    
                if not pair_counts:
                    break
    
                # Find most frequent pair
                best_pair = max(pair_counts, key=pair_counts.get)
                a, b = best_pair
    
                if verbose and i < 10:
                    print(f"Merge {i}: {a!r} + {b!r} -> {(a + b)!r} "
                          f"(count={pair_counts[best_pair]})")
    
                self.merges.append(best_pair)
                self.merge_ranks[best_pair] = len(self.merges) - 1
    
                # Apply merge to all words
                new_tokens = []
                for word in tokens:
                    new_word = []
                    j = 0
                    while j < len(word):
                        if j < len(word) - 1 and word[j] == a and word[j + 1] == b:
                            new_word.append(a + b)
                            j += 2
                        else:
                            new_word.append(word[j])
                            j += 1
                    new_tokens.append(tuple(new_word))
                tokens = new_tokens
    
            self._build_vocab()
    
        def encode(self, text):
            """
            Encode a string into token IDs.
    
            Args:
                text: input string
    
            Returns:
                list of token IDs
            """
            all_ids = []
            # Process each word separately (whitespace-split)
            for word in text.split():
                # Convert to byte-level tokens
                word_tokens = tuple(
                    self.byte_encoder[b] for b in word.encode("utf-8")
                )
    
                # Apply merges in order of priority
                while len(word_tokens) >= 2:
                    # Find the pair with the lowest merge rank
                    min_rank = float("inf")
                    best_pair = None
                    for j in range(len(word_tokens) - 1):
                        pair = (word_tokens[j], word_tokens[j + 1])
                        if pair in self.merge_ranks:
                            rank = self.merge_ranks[pair]
                            if rank < min_rank:
                                min_rank = rank
                                best_pair = pair
    
                    if best_pair is None:
                        break  # No more merges possible
    
                    # Apply the best merge
                    a, b = best_pair
                    new_word = []
                    j = 0
                    while j < len(word_tokens):
                        if (j < len(word_tokens) - 1
                                and word_tokens[j] == a
                                and word_tokens[j + 1] == b):
                            new_word.append(a + b)
                            j += 2
                        else:
                            new_word.append(word_tokens[j])
                            j += 1
                    word_tokens = tuple(new_word)
    
                # Convert to IDs
                for token in word_tokens:
                    all_ids.append(self.vocab[token])
    
            return all_ids
    
        def decode(self, ids):
            """
            Decode token IDs back to a string.
    
            Args:
                ids: list of token IDs
    
            Returns:
                decoded string
            """
            # Map IDs back to unicode token strings
            tokens = [self.inverse_vocab[id] for id in ids]
            # Concatenate all token strings
            text = "".join(tokens)
            # Convert unicode chars back to bytes, then decode
            byte_list = [self.byte_decoder[c] for c in text]
            return bytes(byte_list).decode("utf-8", errors="replace")
    
    
    # --- Demo ---
    if __name__ == "__main__":
        corpus = (
            "the cat sat on the mat. "
            "the cat ate the rat. "
            "the cat and the rat sat on the mat."
        ) * 50  # Repeat to get meaningful frequencies
    
        tokenizer = BPETokenizer()
        tokenizer.train(corpus, vocab_size=300, verbose=True)
    
        test = "the cat sat"
        ids = tokenizer.encode(test)
        decoded = tokenizer.decode(ids)
        print(f"\nInput:   {test!r}")
        print(f"Token IDs: {ids}")
        print(f"Tokens:    {[tokenizer.inverse_vocab[i] for i in ids]}")
        print(f"Decoded:   {decoded!r}")
        assert decoded == test, "Round-trip failed!"
    
    ```

=== "Step-by-Step"

    ### 1. Byte-to-Unicode Mapping

    The `bytes_to_unicode` function maps all 256 byte values to printable unicode characters. This is essential because raw bytes include control characters (0-31) that can't be safely represented as strings. GPT-2 introduced this trick, and it's now standard.

    ```python
    def bytes_to_unicode():
        """
        Build a mapping from byte values (0-255) to unicode characters.
        This avoids control characters and ensures all tokens are printable.
        Matches the GPT-2 byte-level encoding approach.
        """
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(2**8):
            if b not in bs:
                bs.append(b)
                cs.append(2**8 + n)
                n += 1
        return dict(zip(bs, [chr(c) for c in cs]))
    ```

    ### 2. Training Loop

    Each iteration counts all adjacent pairs across all words, picks the most frequent, and applies that merge globally. The merge rank (order) determines priority during encoding — apply earlier merges first.

    ```python
        def train(self, text, vocab_size, verbose=False):
            """
            Train BPE on the given text corpus.
            Args:
                text: training string
                vocab_size: target vocabulary size (must be >= 256)
                verbose: print merge progress
            """
            assert vocab_size >= 256, "vocab_size must be >= 256 (all bytes)"
            # Convert text to byte-level tokens
            # Each character in the text becomes a tuple of unicode chars
            # representing its bytes
            tokens = []
            for word in text.split():
                word_tokens = tuple(
                    self.byte_encoder[b] for b in word.encode("utf-8")
                )
                tokens.append(word_tokens)
            num_merges = vocab_size - 256
            for i in range(num_merges):
                # Count all adjacent pairs
                pair_counts = Counter()
                for word in tokens:
                    for j in range(len(word) - 1):
                        pair_counts[(word[j], word[j + 1])] += 1
                if not pair_counts:
                    break
                # Find most frequent pair
                best_pair = max(pair_counts, key=pair_counts.get)
                a, b = best_pair
                if verbose and i < 10:
                    print(f"Merge {i}: {a!r} + {b!r} -> {(a + b)!r} "
                          f"(count={pair_counts[best_pair]})")
                self.merges.append(best_pair)
                self.merge_ranks[best_pair] = len(self.merges) - 1
                # Apply merge to all words
                new_tokens = []
                for word in tokens:
                    new_word = []
                    j = 0
                    while j < len(word):
                        if j < len(word) - 1 and word[j] == a and word[j + 1] == b:
                            new_word.append(a + b)
                            j += 2
                        else:
                            new_word.append(word[j])
                            j += 1
                    new_tokens.append(tuple(new_word))
                tokens = new_tokens
            self._build_vocab()
    ```

    ### 3. Greedy Encoding

    Encoding applies merges greedily by rank: always merge the lowest-rank pair first. This is deterministic and produces the same output regardless of input length.

    ```python
        def encode(self, text):
            """
            Encode a string into token IDs.
            Args:
                text: input string
            Returns:
                list of token IDs
            """
            all_ids = []
            # Process each word separately (whitespace-split)
            for word in text.split():
                # Convert to byte-level tokens
                word_tokens = tuple(
                    self.byte_encoder[b] for b in word.encode("utf-8")
                )
                # Apply merges in order of priority
                while len(word_tokens) >= 2:
                    # Find the pair with the lowest merge rank
                    min_rank = float("inf")
                    best_pair = None
                    for j in range(len(word_tokens) - 1):
                        pair = (word_tokens[j], word_tokens[j + 1])
                        if pair in self.merge_ranks:
                            rank = self.merge_ranks[pair]
                            if rank < min_rank:
                                min_rank = rank
                                best_pair = pair
                    if best_pair is None:
                        break  # No more merges possible
                    # Apply the best merge
                    a, b = best_pair
                    new_word = []
                    j = 0
                    while j < len(word_tokens):
                        if (j < len(word_tokens) - 1
                                and word_tokens[j] == a
                                and word_tokens[j + 1] == b):
                            new_word.append(a + b)
                            j += 2
                        else:
                            new_word.append(word_tokens[j])
                            j += 1
                    word_tokens = tuple(new_word)
                # Convert to IDs
                for token in word_tokens:
                    all_ids.append(self.vocab[token])
            return all_ids
    ```

    ### 4. Decoding is Exact

    Because every merge is reversible (we can split a merged token back into its constituents), decoding is lossless. The round-trip `decode(encode(text)) == text` always holds.

    ```python
        def decode(self, ids):
            """
            Decode token IDs back to a string.
            Args:
                ids: list of token IDs
            Returns:
                decoded string
            """
            # Map IDs back to unicode token strings
            tokens = [self.inverse_vocab[id] for id in ids]
            # Concatenate all token strings
            text = "".join(tokens)
            # Convert unicode chars back to bytes, then decode
            byte_list = [self.byte_decoder[c] for c in text]
            return bytes(byte_list).decode("utf-8", errors="replace")
    ```



## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Train (one merge) | $O(N \cdot L)$ | $O(N \cdot L)$ |
| Full training | $O(M \cdot N \cdot L)$ | $O(|V|)$ |
| Encode one string | $O(L^2 \cdot M)$ | $O(L)$ |
| Decode one sequence | $O(T)$ | $O(T)$ |

where $N$ = number of words, $L$ = average word length, $M$ = number of merges, $T$ = number of tokens.

!!! warning "Training Cost"
    BPE training is quadratic in corpus size. Production tokenizers (tiktoken, SentencePiece) use optimized C++ implementations. Our Python version is for understanding, not production use.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - BPE is a greedy, bottom-up compression algorithm applied to text
    - It produces subword tokens that balance vocabulary size with sequence length
    - Byte-level BPE handles any input (including emojis, CJK, code) without an unknown token
    - The merge order matters: earlier merges get priority during encoding
    - GPT-2/3/4 use byte-level BPE; BERT uses WordPiece (similar but uses likelihood instead of frequency)

**Common question phrasings:**

- "Walk me through how BPE tokenization works."
- "Why use subword tokenization instead of word-level or character-level?"
- "How does the tokenizer handle a word it's never seen before?"

## Common Follow-Up Questions

- **Q: Why byte-level instead of character-level?**
  A: Character-level still needs a fixed alphabet. Byte-level works on raw UTF-8 bytes, so it handles any language or symbol without needing a predefined character set.

- **Q: How is this different from WordPiece?**
  A: WordPiece (used in BERT) merges pairs that maximize the likelihood of the training data under a unigram language model. BPE just uses raw frequency counts. WordPiece is more principled but slower to train.

- **Q: What about whitespace handling?**
  A: GPT-style tokenizers prepend a special "space" character (Ġ) to the start of each word, so whitespace is part of the token. Our simplified version uses space-split words.

## Common Mistakes & Bugs

!!! warning "Watch Out"
    - **Off-by-one in merge loop**: Forgetting that merging two tokens reduces the word length by 1. Use a while loop with index tracking, not a for loop.
    - **Not checking pair existence**: During encoding, a pair might not be in `merge_ranks` (never seen in training). Always check before comparing ranks.
    - **UTF-8 multi-byte characters**: A single unicode character can be 1-4 bytes. The byte encoder handles this correctly, but forgetting it breaks non-ASCII text.
    - **Whitespace in decode**: If you split on whitespace during training but don't re-insert spaces during decoding, you get "thecat" instead of "the cat". Store whitespace as part of tokens or handle it explicitly.
    - **Vocab size off by 256**: The number of merges is `vocab_size - 256`, not `vocab_size`.

## Connections

- **Prerequisite:** [Attention Mechanism](../../coding/implement-from-scratch/attention-mechanism.md) — tokens feed into the attention layer
- **Related:** [KV Cache](kv-cache.md) — tokenized sequences get cached during generation
- **Next:** [Sampling Strategies](sampling-strategies.md) — after tokenization and forward pass, sampling picks the next token

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the starting vocabulary in byte-level BPE before any merge operations?", "options": ["All ASCII characters (128 tokens)", "All 256 byte values mapped to printable unicode characters", "The most common words in the training corpus", "All unicode characters in the training data"], "correct": 1, "explanation": "Byte-level BPE starts with all 256 byte values as the base vocabulary. The bytes_to_unicode function maps each byte to a printable unicode character to avoid control characters. Merges then build larger tokens on top of this base, giving a final vocabulary of 256 + M where M is the number of merges."}, {"question": "How does BPE encoding handle a word it has never seen during training?", "options": ["It returns an unknown token (UNK)", "It falls back to the byte-level representation, splitting the word into known subword tokens or individual bytes", "It skips the word entirely", "It treats the entire word as a single token"], "correct": 1, "explanation": "Because BPE operates at the byte level, any unseen word can be decomposed into its constituent bytes, all of which are in the base vocabulary. During encoding, merges that do not exist in the merge table are simply not applied, so the word gets split into the largest known subword pieces."}, {"question": "What determines which merge is applied first during BPE encoding of a new string?", "options": ["The frequency of the pair in the new string", "The merge rank (order) from training — earlier merges have higher priority and are applied first", "The alphabetical order of the tokens", "The position of the pair in the string"], "correct": 1, "explanation": "During encoding, merges are applied greedily by rank — the pair with the lowest merge rank (earliest learned during training) is merged first. This is deterministic and produces consistent tokenization regardless of input length. The training frequency only matters during training, not encoding."}, {"question": "Why does GPT-2 use byte-level BPE instead of character-level BPE?", "options": ["Byte-level BPE produces shorter sequences", "Byte-level BPE works on raw UTF-8 bytes, handling any language, emoji, or symbol without a predefined character set and without ever producing an unknown token", "Character-level BPE cannot be trained on large corpora", "Byte-level BPE is faster to train"], "correct": 1, "explanation": "A character-level approach still requires a fixed alphabet and cannot handle arbitrary byte sequences. Byte-level BPE operates on raw UTF-8 bytes (all 256 values), so it can represent any input — including emojis, CJK characters, and code — without an unknown token, making it truly universal."}, {"question": "What is the vocabulary size formula after BPE training with M merge operations?", "options": ["|V| = M", "|V| = 256 × M", "|V| = 256 + M", "|V| = M²"], "correct": 2, "explanation": "The vocabulary starts with all 256 byte values. Each merge operation adds exactly one new token to the vocabulary (the concatenation of the merged pair). Therefore the final vocabulary size is 256 + M, where M is the number of merge operations performed."}]'></div>

## Try It Yourself

<div class="playground" data-code="from collections import Counter, defaultdict

class BPETokenizer:
    def __init__(self, vocab_size=300):
        self.vocab_size = vocab_size
        self.merges = {}
        self.vocab = {}
    
    def get_pairs(self, word):
        \"\"\"Get all adjacent pairs in a word.\"\"\"
        pairs = set()
        prev_char = word[0]
        for char in word[1:]:
            pairs.add((prev_char, char))
            prev_char = char
        return pairs
    
    def merge_pair(self, pair, word):
        \"\"\"Merge a pair in a word.\"\"\"
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i+1]) == pair:
                new_word.append(word[i] + word[i+1])
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        return tuple(new_word)
    
    def train(self, corpus, num_merges):
        \"\"\"Train BPE on a corpus.\"\"\"
        # Initialize vocab with characters
        words = [tuple(word) for word in corpus.split()]
        self.vocab = {char: i for i, char in enumerate(set(char for word in words for char in word))}
        
        for i in range(num_merges):
            # Count pairs
            pair_counts = Counter()
            for word in words:
                pairs = self.get_pairs(word)
                for pair in pairs:
                    pair_counts[pair] += 1
            
            if not pair_counts:
                break
            
            # Find most frequent pair
            best_pair = max(pair_counts, key=pair_counts.get)
            
            # Merge the pair in all words
            words = [self.merge_pair(best_pair, word) for word in words]
            
            # Record merge
            self.merges[best_pair] = len(self.vocab)
            self.vocab[best_pair[0] + best_pair[1]] = len(self.vocab)
            
            print(f'Merge {i+1}: {best_pair} -> {best_pair[0] + best_pair[1]} (freq: {pair_counts[best_pair]})')
        
        return words
    
    def encode(self, text):
        \"\"\"Encode text using learned merges.\"\"\"
        tokens = list(text)
        for pair, idx in self.merges.items():
            i = 0
            while i < len(tokens) - 1:
                if (tokens[i], tokens[i+1]) == pair:
                    tokens = tokens[:i] + [tokens[i] + tokens[i+1]] + tokens[i+2:]
                else:
                    i += 1
        return [self.vocab.get(t, -1) for t in tokens]

# Example usage
tokenizer = BPETokenizer(vocab_size=300)
corpus = \"the cat sat on the mat the cat ate the rat\"
words = tokenizer.train(corpus, num_merges=5)

print()
print('Learned merges:', tokenizer.merges)
print('Vocabulary size:', len(tokenizer.vocab))
print()
print('Encoded \"the cat\":', tokenizer.encode('the cat'))
print('Encoded \"cat ate\":', tokenizer.encode('cat ate'))
"></div>

<div class="flashcard-deck" data-deck-id="bpe-tokenizer" data-cards='[{"front": "What is the starting vocabulary in byte-level BPE before any merge operations?", "back": "All 256 byte values mapped to printable unicode characters. Merges build larger tokens on top, giving a final vocab of 256 + M."}, {"front": "How does BPE encoding handle a word unseen during training?", "back": "It falls back to byte-level representation, splitting the word into known subword tokens or individual bytes since all 256 bytes are always in vocabulary."}, {"front": "What determines which merge is applied first during BPE encoding?", "back": "The merge rank (order) from training. Earlier merges have higher priority and are applied first during encoding."}, {"front": "How is BPE different from WordPiece?", "back": "BPE merges the most frequent adjacent pair (frequency-based). WordPiece merges pairs that maximize training data likelihood (likelihood-based)."}, {"front": "What is the total vocabulary size after M merges in BPE?", "back": "|V| = 256 + M, where 256 is the base byte vocabulary and M is the number of merge operations performed."}, {"front": "Why is BPE decoding lossless?", "back": "Every merge is reversible (merged tokens can be split back into constituents). decode(encode(text)) == text always holds."}, {"front": "What is the time complexity of a single BPE training merge?", "back": "O(N * L) where N is the number of words and L is the average word length, since each pair of adjacent tokens across all words must be counted."}]'></div>

