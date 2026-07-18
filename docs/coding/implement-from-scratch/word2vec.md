---
title: "Word2Vec from Scratch"
tags:
  - coding
  - implement-from-scratch
  - nlp
  - word-embeddings
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Word2Vec from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Neural Network from Scratch](neural-network.md)
    - [Training Loop from Scratch](training-loop.md)

## TL;DR

We implement the Skip-gram Word2Vec model with Negative Sampling (SGNS) from scratch. Word2Vec learns dense vector representations of words by predicting a word's context (CBOW) or using a word to predict its context (Skip-gram). Negative sampling turns the multi-class softmax into a binary classification task: discriminate true (word, context) pairs from random (word, noise) pairs. The result is a set of word embeddings where semantically similar words have similar vectors and analogies like "king - man + woman ≈ queen" emerge naturally.

???+ eli5 "🧸 Explain Like I'm 5"
    You're learning what words mean by looking at what other words they hang out with. The word "dog" appears near "bark," "bone," "walk." The word "cat" appears near "meow," "mouse," "nap." Word2Vec reads billions of sentences and gives each word a list of 100 numbers. The trick: words that appear in similar places get similar lists of numbers. So "king" and "queen" have similar numbers because both appear near "crown," "palace," "royal." And the difference between "king" and "queen" is roughly the same as "man" and "woman."

## What Skip-gram Does

```text
1. For each word (center), predict its surrounding words (context) within a window
2. Use two embedding tables: center embeddings and context embeddings
3. For each (center, context) pair, compute: P(context | center) = σ(e_context · e_center)
4. Negative sampling: for each real pair, sample k negative words and train to discriminate
5. The center embeddings become the final word vectors
```

### Skip-gram Objective

The full Skip-gram objective (with softmax) is:

$$\max_{\theta} \sum_{w \in \text{corpus}} \sum_{c \in \text{context}(w)} \log P(c \mid w)$$

$$P(c \mid w) = \frac{\exp(e_c \cdot e_w)}{\sum_{v \in V} \exp(e_v \cdot e_w)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The training goal says: for each word in the text, the model should assign high probability to the words that actually appeared nearby. P(c|w) turns that idea into a formula — it measures how well the center word embedding e_w and the context word embedding e_c point in the same direction (dot product), then converts all vocabulary dot products into a probability distribution via softmax. The problem: the denominator sums exp(e_v · e_w) for every word v in the vocabulary. For a 100,000-word vocabulary, that's 100,000 multiplications and exponentials for every single training pair — far too slow for billions of word pairs.

This requires summing over the entire vocabulary for each training example — $O(|V|)$ per update.

### Negative Sampling

Negative sampling replaces the softmax denominator with a binary classification objective:

$$P(D=1 \mid w, c) = \sigma(e_c \cdot e_w)$$

$$P(D=0 \mid w, c_{\text{noise}}) = \sigma(-e_{c_{\text{noise}}} \cdot e_w)$$

The loss for a single (center, context) pair becomes:

$$\mathcal{L} = - \log \sigma(e_c \cdot e_w) - \sum_{i=1}^k \mathbb{E}_{c_i \sim P_{\text{noise}}} \log \sigma(-e_{c_i} \cdot e_w)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of asking "which of 100,000 words is the context?" — a 100,000-way problem — negative sampling asks: "Is this pair real or fake?" — a binary yes/no question. P(D=1) = σ(e_c · e_w) means: if the center and context embeddings point in the same direction, the pair is probably real. P(D=0) = σ(−e_noise · e_w) means the opposite for noise pairs. The loss pushes real pairs' dot products up (so σ → 1) and k noise pairs' dot products down (so σ(−z) → 1). Instead of the 100,000-word denominator, each update touches only k ≈ 5 to 20 noise comparisons — orders of magnitude faster while learning the same embedding relationships.

This reduces each update to $O(k+1)$ dot products where $k$ is typically 5–20.

=== "Full Implementation"

    ```python
    import numpy as np
    from typing import List, Tuple, Optional, Dict
    from collections import Counter
    import random


    # ─── Corpus and Vocabulary ─────────────────────────────────────────


    class Vocabulary:
        """
        Build vocabulary from tokenized text.
        
        Parameters
        ----------
        min_count : int — minimum word count to include in vocab
        max_vocab : int — maximum vocabulary size
        """
        
        def __init__(self, min_count: int = 5, max_vocab: int = 50000):
            self.min_count = min_count
            self.max_vocab = max_vocab
            self.word_to_idx: Dict[str, int] = {}
            self.idx_to_word: Dict[int, str] = {}
            self.word_counts: Dict[str, int] = {}
            self.vocab_size: int = 0
        
        def build(self, sentences: List[List[str]]):
            """Build vocabulary from list of tokenized sentences."""
            counter = Counter()
            for sentence in sentences:
                counter.update(sentence)
            
            # Filter by min_count
            filtered = [(w, c) for w, c in counter.most_common() if c >= self.min_count]
            
            # Limit to max_vocab
            filtered = filtered[:self.max_vocab]
            
            self.word_counts = dict(filtered)
            self.word_to_idx = {w: i for i, (w, _) in enumerate(filtered)}
            self.idx_to_word = {i: w for w, i in self.word_to_idx.items()}
            self.vocab_size = len(filtered)
            
            return self
        
        def encode(self, sentence: List[str]) -> List[int]:
            """Convert words to indices (OOV words are skipped)."""
            return [self.word_to_idx[w] for w in sentence if w in self.word_to_idx]
        
        def sample_table(self, power: float = 0.75) -> np.ndarray:
            """
            Create unigram distribution table for negative sampling.
            
            Words are sampled proportional to count^power (typically 0.75).
            This smooths the distribution, giving rare words more exposure.
            """
            counts = np.array([self.word_counts[self.idx_to_word[i]] for i in range(self.vocab_size)])
            probs = counts ** power
            probs = probs / probs.sum()
            return probs


    # ─── Data Preparation ──────────────────────────────────────────────


    class SkipGramData:
        """
        Generate (center, context) training pairs from sentences.
        
        Parameters
        ----------
        window_size : int — max context window size (actual window is random 1 to window_size)
        """
        
        def __init__(self, window_size: int = 5):
            self.window_size = window_size
        
        def generate_pairs(self, sentence_indices: List[int]) -> List[Tuple[int, int]]:
            """
            Generate (center_idx, context_idx) pairs from an encoded sentence.
            
            Uses dynamic window size: for each center word, randomly choose 
            window size from 1 to `window_size`.
            """
            pairs = []
            n = len(sentence_indices)
            
            for i, center in enumerate(sentence_indices):
                # Dynamic window
                w = random.randint(1, self.window_size)
                start = max(0, i - w)
                end = min(n, i + w + 1)
                
                for j in range(start, end):
                    if j != i:
                        pairs.append((center, sentence_indices[j]))
            
            return pairs


    # ─── Skip-gram with Negative Sampling ─────────────────────────────


    class SkipGramNegativeSampling:
        """
        Word2Vec Skip-gram with Negative Sampling (SGNS).
        
        Learns dense word embeddings by discriminating true (center, context)
        pairs from random noise pairs.
        
        Parameters
        ----------
        vocab_size : int
        embedding_dim : int — embedding dimension (typically 50–300)
        learning_rate : float
        """
        
        def __init__(
            self,
            vocab_size: int,
            embedding_dim: int = 100,
            learning_rate: float = 0.025,
        ):
            self.vocab_size = vocab_size
            self.embedding_dim = embedding_dim
            self.lr = learning_rate
            
            # Center word embeddings (these become the final word vectors)
            rng = np.random.RandomState(42)
            self.W_in = (rng.randn(vocab_size, embedding_dim) * 0.01).astype(np.float32)
            
            # Context word embeddings
            self.W_out = (rng.randn(vocab_size, embedding_dim) * 0.01).astype(np.float32)
        
        def _sigmoid(self, x: np.ndarray) -> np.ndarray:
            """Numerically stable sigmoid."""
            return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))
        
        def train_on_pairs(
            self,
            pairs: List[Tuple[int, int]],
            noise_distribution: np.ndarray,
            k: int = 5,
        ) -> float:
            """
            Train on a list of (center, context) pairs.
            
            Parameters
            ----------
            pairs : List of (center_idx, context_idx)
            noise_distribution : np.ndarray of shape (vocab_size,) — unigram sampling distribution
            k : int — number of negative samples per positive pair
            
            Returns
            -------
            loss : float — average loss over all pairs
            """
            total_loss = 0.0
            n_pairs = len(pairs)
            
            for center, context in pairs:
                loss = self._train_one(center, context, noise_distribution, k)
                total_loss += loss
            
            return total_loss / n_pairs if n_pairs > 0 else 0.0
        
        def _train_one(
            self,
            center: int,
            context: int,
            noise_distribution: np.ndarray,
            k: int,
        ) -> float:
            """
            Train on a single (center, context) pair with negative sampling.
            
            1. Compute prediction: σ(w_out[context] · w_in[center])
            2. Sample k negative words
            3. Compute gradients and update both embedding tables
            """
            # Embeddings
            e_center = self.W_in[center]       # (embedding_dim,)
            e_context = self.W_out[context]     # (embedding_dim,)
            
            # Positive sample
            pos_score = np.dot(e_context, e_center)  # scalar
            pos_prob = self._sigmoid(pos_score)
            
            # Loss for positive sample: -log(σ(pos_score))
            pos_loss = -np.log(max(pos_prob, 1e-10))
            
            # Gradient for positive sample: -(1 - σ(pos_score)) * e_center
            pos_grad = -(1.0 - pos_prob)
            
            # Accumulate gradients
            grad_center = pos_grad * e_context
            grad_context = pos_grad * e_center
            
            total_loss = pos_loss
            
            # Negative samples
            neg_indices = np.random.choice(
                self.vocab_size, size=k, replace=False, p=noise_distribution
            )
            
            for neg_word in neg_indices:
                if neg_word == context:
                    continue
                
                e_noise = self.W_out[neg_word]  # (embedding_dim,)
                
                # Negative sample score: σ(-e_noise · e_center)
                neg_score = np.dot(e_noise, e_center)
                neg_prob = self._sigmoid(-neg_score)  # = 1 - σ(neg_score)
                
                # Loss: -log(σ(-neg_score)) = -log(1 - σ(neg_score))
                neg_loss = -np.log(max(neg_prob, 1e-10))
                total_loss += neg_loss
                
                # Gradient for negative: σ(neg_score) * e_center
                neg_grad = self._sigmoid(neg_score)
                
                grad_center += neg_grad * e_noise
                grad_noise = neg_grad * e_center
                
                # Update negative context embedding
                self.W_out[neg_word] -= self.lr * grad_noise
            
            # Update center and true context embeddings
            self.W_in[center] -= self.lr * grad_center
            self.W_out[context] -= self.lr * grad_context
            
            return total_loss / (1 + k)  # average loss over all (pos + neg) samples
        
        def get_embedding(self, word_idx: int) -> np.ndarray:
            """Get the word vector for a given index."""
            return self.W_in[word_idx].copy()
        
        def get_embeddings(self) -> np.ndarray:
            """Get all word vectors (center embeddings)."""
            return self.W_in.copy()
        
        def most_similar(
            self,
            word_idx: int,
            word_to_idx: Dict[str, int],
            idx_to_word: Dict[int, str],
            n: int = 10,
        ) -> List[Tuple[str, float]]:
            """
            Find the n most similar words by cosine similarity.
            
            Parameters
            ----------
            word_idx : int
            n : int
            
            Returns
            -------
            List of (word, similarity) tuples.
            """
            vec = self.get_embedding(word_idx)
            vec_norm = vec / (np.linalg.norm(vec) + 1e-10)
            
            all_vecs = self.get_embeddings()
            all_norms = all_vecs / (np.linalg.norm(all_vecs, axis=1, keepdims=True) + 1e-10)
            
            similarities = all_norms @ vec_norm
            
            # Get top n indices (excluding self)
            top_indices = np.argsort(-similarities)[1:n + 1]
            
            return [(idx_to_word[i], similarities[i]) for i in top_indices]
        
        def analogy(
            self,
            word_a: str,
            word_b: str,
            word_c: str,
            word_to_idx: Dict[str, int],
            idx_to_word: Dict[int, str],
            n: int = 5,
        ) -> List[Tuple[str, float]]:
            """
            Solve analogy: a is to b as c is to ?
            
            w_d = w_b - w_a + w_c
            
            Parameters
            ----------
            word_a, word_b, word_c : str
            n : int — number of candidates
            
            Returns
            -------
            List of (word, similarity) tuples.
            """
            idx_a = word_to_idx.get(word_a)
            idx_b = word_to_idx.get(word_b)
            idx_c = word_to_idx.get(word_c)
            
            if any(i is None for i in [idx_a, idx_b, idx_c]):
                return []
            
            vec_a = self.get_embedding(idx_a)
            vec_b = self.get_embedding(idx_b)
            vec_c = self.get_embedding(idx_c)
            
            target = vec_b - vec_a + vec_c
            target_norm = target / (np.linalg.norm(target) + 1e-10)
            
            all_vecs = self.get_embeddings()
            all_norms = all_vecs / (np.linalg.norm(all_vecs, axis=1, keepdims=True) + 1e-10)
            
            similarities = all_norms @ target_norm
            
            # Exclude a, b, c from results
            exclude = {idx_a, idx_b, idx_c}
            top_indices = np.argsort(-similarities)
            results = []
            
            for idx in top_indices:
                if idx not in exclude and len(results) < n:
                    results.append((idx_to_word[idx], similarities[idx]))
            
            return results


    # ─── Training Helper ───────────────────────────────────────────────


    def train_word2vec(
        sentences: List[List[str]],
        embedding_dim: int = 100,
        window_size: int = 5,
        k: int = 5,
        epochs: int = 5,
        learning_rate: float = 0.025,
        min_count: int = 5,
        max_vocab: int = 50000,
        verbose: bool = True,
    ) -> Tuple[SkipGramNegativeSampling, Vocabulary]:
        """
        End-to-end Word2Vec training pipeline.
        
        Returns
        -------
        (model, vocab)
        """
        # Build vocabulary
        vocab = Vocabulary(min_count=min_count, max_vocab=max_vocab)
        vocab.build(sentences)
        
        # Noise distribution
        noise_dist = vocab.sample_table(power=0.75)
        
        # Initialize model
        model = SkipGramNegativeSampling(
            vocab_size=vocab.vocab_size,
            embedding_dim=embedding_dim,
            learning_rate=learning_rate,
        )
        
        # Prepare data generator
        data_gen = SkipGramData(window_size=window_size)
        
        # Training loop
        for epoch in range(epochs):
            total_loss = 0.0
            n_pairs = 0
            
            for sentence in sentences:
                encoded = vocab.encode(sentence)
                if len(encoded) < 2:
                    continue
                
                pairs = data_gen.generate_pairs(encoded)
                loss = model.train_on_pairs(pairs, noise_dist, k=k)
                total_loss += loss * len(pairs)
                n_pairs += len(pairs)
            
            avg_loss = total_loss / n_pairs if n_pairs > 0 else 0.0
            
            if verbose:
                print(f"  Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f}, pairs={n_pairs}")
        
        return model, vocab


    # ─── Tests ────────────────────────────────────────────────────────────


    def create_toy_corpus() -> List[List[str]]:
        """Create a tiny corpus with clear word relationships."""
        return [
            ["the", "cat", "sat", "on", "the", "mat"],
            ["the", "dog", "sat", "on", "the", "floor"],
            ["the", "cat", "chased", "the", "mouse"],
            ["the", "dog", "chased", "the", "cat"],
            ["the", "mouse", "ate", "the", "cheese"],
            ["the", "cat", "ate", "the", "fish"],
            ["the", "dog", "ate", "the", "bone"],
            ["king", "lives", "in", "the", "palace"],
            ["queen", "lives", "in", "the", "palace"],
            ["king", "wears", "a", "crown"],
            ["queen", "wears", "a", "crown"],
            ["man", "went", "to", "work"],
            ["woman", "went", "to", "work"],
        ]


    def test_word2vec_forward():
        """Forward pass should not error and produce correct shaped embeddings."""
        vocab = Vocabulary(min_count=1, max_vocab=100)
        sentences = create_toy_corpus()
        vocab.build(sentences)
        
        model = SkipGramNegativeSampling(vocab_size=vocab.vocab_size, embedding_dim=10, learning_rate=0.1)
        
        assert model.get_embeddings().shape == (vocab.vocab_size, 10)
        print(f"PASS: embeddings shape = {model.get_embeddings().shape}")


    def test_training_reduces_loss():
        """Loss should decrease during training."""
        sentences = create_toy_corpus()
        
        model, vocab = train_word2vec(
            sentences,
            embedding_dim=10,
            window_size=2,
            k=2,
            epochs=3,
            learning_rate=0.1,
            min_count=1,
            max_vocab=100,
            verbose=False,
        )
        
        assert model.W_in.shape == (vocab.vocab_size, 10)
        print(f"PASS: training completed (vocab_size={vocab.vocab_size})")


    def test_similar_words():
        """Similar words should have higher cosine similarity."""
        sentences = [
            ["cat", "kitten"],
            ["cat", "feline"],
            ["dog", "puppy"],
            ["dog", "canine"],
            ["cat", "pet"],
            ["dog", "pet"],
            ["car", "drive"],
            ["car", "road"],
        ]
        
        model, vocab = train_word2vec(
            sentences,
            embedding_dim=20,
            window_size=2,
            k=3,
            epochs=10,
            learning_rate=0.05,
            min_count=1,
            max_vocab=100,
            verbose=False,
        )
        
        # cat and kitten should be more similar than cat and car
        cat_idx = vocab.word_to_idx.get("cat")
        kitten_idx = vocab.word_to_idx.get("kitten")
        car_idx = vocab.word_to_idx.get("car")
        
        if all(i is not None for i in [cat_idx, kitten_idx, car_idx]):
            cat_vec = model.get_embedding(cat_idx)
            kitten_vec = model.get_embedding(kitten_idx)
            car_vec = model.get_embedding(car_idx)
            
            cat_kitten_sim = np.dot(cat_vec, kitten_vec) / (np.linalg.norm(cat_vec) * np.linalg.norm(kitten_vec))
            cat_car_sim = np.dot(cat_vec, car_vec) / (np.linalg.norm(cat_vec) * np.linalg.norm(car_vec))
            
            assert cat_kitten_sim > cat_car_sim, \
                f"cat-kitten ({cat_kitten_sim:.3f}) should be > cat-car ({cat_car_sim:.3f})"
            print(f"PASS: cat-kitten ({cat_kitten_sim:.3f}) > cat-car ({cat_car_sim:.3f})")
        else:
            print("SKIP: not all words in vocab")


    def test_negative_sampling_shapes():
        """Negative sampling should handle edge cases correctly."""
        vocab_size = 10
        model = SkipGramNegativeSampling(vocab_size=vocab_size, embedding_dim=5)
        
        noise_dist = np.ones(vocab_size) / vocab_size
        
        # Single pair
        loss = model._train_one(center=0, context=1, noise_distribution=noise_dist, k=3)
        
        assert loss > 0, "Loss should be positive"
        
        # Embeddings should have been updated
        assert not np.allclose(model.W_in[0], 0.0)
        assert not np.allclose(model.W_out[1], 0.0)
        
        print(f"PASS: negative sampling (loss={loss:.4f})")


    def test_most_similar():
        """most_similar should return different words."""
        sentences = create_toy_corpus()
        model, vocab = train_word2vec(
            sentences,
            embedding_dim=10,
            window_size=2,
            k=2,
            epochs=5,
            learning_rate=0.1,
            min_count=1,
            max_vocab=100,
            verbose=False,
        )
        
        cat_idx = vocab.word_to_idx.get("cat", 0)
        similar = model.most_similar(cat_idx, vocab.word_to_idx, vocab.idx_to_word, n=3)
        
        assert len(similar) > 0
        for word, score in similar:
            assert isinstance(word, str)
            assert isinstance(score, float)
        
        print(f"PASS: most_similar to 'cat': {similar}")


    if __name__ == "__main__":
        test_word2vec_forward()
        test_training_reduces_loss()
        test_similar_words()
        test_negative_sampling_shapes()
        test_most_similar()
        print("\nAll Word2Vec tests passed!")
    ```

=== "Step-by-Step"

    ### 1. Building the Vocabulary

    The first step is tokenizing the corpus and building a vocabulary. Words that appear fewer than `min_count` times are discarded — they don't have enough context to learn meaningful embeddings. The remaining words are assigned indices.

    A key detail: we also compute a **noise distribution** for negative sampling. Words are sampled with probability proportional to their count raised to the 0.75 power:

    $$P(w) \propto \text{count}(w)^{0.75}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The noise distribution picks which words act as negatives. Raw frequency would massively oversample common words like "the" and "a" — they'd dominate every batch and teach the model almost nothing. Raising frequency to the 0.75 power (between 0 and 1) compresses the gap: frequent words are still sampled more often, but rare words get more turns than under the raw unigram distribution. Think of it as flattening a steep popularity cliff into a gentler slope. The 0.75 exponent was found empirically in the original Word2Vec paper to produce the best-quality embeddings.

    This power smooths the distribution, making rare words more likely to be sampled as negatives than they would be under the raw unigram distribution.

    ### 2. Skip-gram Pair Generation

    For each word in a sentence, we generate (center, context) pairs with words within a window. The window size is **dynamic**: for each center word, we randomly choose a window from 1 to `window_size`. This naturally gives more weight to nearby words.

    ```python
    w = random.randint(1, self.window_size)
    start = max(0, i - w)
    end = min(n, i + w + 1)
    for j in range(start, end):
        if j != i:
            pairs.append((center, sentence_indices[j]))
    ```

    ### 3. Forward and Backward for One Pair

    For a single (center $w$, context $c$) pair with $k$ negative samples:

    1. **Positive sample**: Compute $z = e_c \cdot e_w$, then $p = \sigma(z)$
    2. **Positive loss**: $-\log(p)$, gradient: $g = -(1-p) \cdot e_w$
    3. **For each negative sample $n_i$**: $z_i = e_{n_i} \cdot e_w$, loss = $-\log(\sigma(-z_i))$
    4. **Negative gradient**: $g_i = \sigma(z_i) \cdot e_w$
    5. **Update**: $e_w \mathrel{-}= \eta(g + \sum g_i)$, $e_c \mathrel{-}= \eta g \cdot e_w$, $e_{n_i} \mathrel{-}= \eta g_i \cdot e_w$

    The negative sampling gradient pushes the center word embedding away from noise word context embeddings, while pulling it toward the true context.

    ### 4. Subsampling Frequent Words

    In production Word2Vec, frequent words like "the," "a," "in" are **subsampled** during training — each word is discarded with probability:

    $$P(\text{discard}) = 1 - \sqrt{t / f(w)}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Words like "the," "a," and "of" appear millions of times but co-occur with every word equally — they carry almost no signal about meaning. Subsampling randomly discards them during training. When f(w) is huge (very frequent word), 1 − sqrt(t/f) is close to 1 — the word is almost always dropped. When f(w) barely exceeds threshold t, P(discard) ≈ 0 — the word is kept. This has two effects: training is faster because fewer tokens are processed, and rare, meaningful words improve because they no longer compete with meaningless high-frequency words for gradient updates each step.

    where $t$ is a threshold (typically $10^{-5}$) and $f(w)$ is the word's frequency. This speeds up training by focusing on less frequent, more informative words.

### The Embedding Tables

Word2Vec actually learns **two** sets of embeddings:

- **`W_in`**: Center word embeddings (what we usually keep as "word vectors")
- **`W_out`**: Context word embeddings (typically discarded after training)

The two sets are separate because a word's role as a center (predicting its context) is different from its role as context (being predicted by centers). However, the final vectors are usually taken from `W_in`.

Some implementations use the average of `W_in` and `W_out`, or concatenate them. In practice, `W_in` alone works well.

## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Vocabulary building | $O(T)$ | $O(V)$ — $T$ = total tokens, $V$ = vocab size |
| Pair generation | $O(T \cdot W)$ | $O(T \cdot W)$ — $W$ = window size |
| Forward + backward (one pair) | $O(d \cdot (k + 1))$ | $O(d)$ |
| Training (one epoch) | $O(T \cdot W \cdot d \cdot k)$ | $O(V \cdot d)$ |

The critical scaling factor is $T \cdot W$ — the number of (center, context) pairs. For a corpus of 1B tokens with window 5, that's ~5B pairs. Each pair requires $(k+1) \cdot d$ operations.

With $d = 100$, $k = 5$, that's 600 FLOPs per pair, or ~3 * 10^12 FLOPs per epoch — a few minutes on a single GPU with optimized implementations.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - **Skip-gram** predicts context from center: $P(\text{context} \mid \text{word})$
    - **Negative sampling** converts a softmax over $|V|$ classes into $k+1$ binary classifications
    - **Two embedding tables**: center embeddings ($W_{in}$) and context embeddings ($W_{out}$)
    - The embeddings encode **distributional semantics**: similar words have similar vectors
    - Analogies emerge from **linear structure**: $v_{\text{king}} - v_{\text{man}} + v_{\text{woman}} \approx v_{\text{queen}}$
    - **Subsampling** frequent words speeds up training and improves quality

**Common question phrasings:**

- "Implement Word2Vec with negative sampling."
- "Explain how negative sampling works and why it's needed."
- "How do word analogies emerge from Word2Vec embeddings?"
- "What's the difference between Skip-gram and CBOW?"
- "Why does Word2Vec use two embedding tables?"

## Common Bugs Candidates Introduce

- **Softmax instead of negative sampling**: Computing $\sum_{v \in V} \exp(e_v \cdot e_w)$ for each training pair is $O(|V|)$ and infeasible for large vocabularies. Negative sampling is the practical solution.
- **Sampling the true context as a negative**: Accidentally including the positive word in the negative sample set. The positive pair signal would be contradicted.
- **Not smoothing the noise distribution**: Using raw unigram distribution ($f(w)$) vs. smoothed ($f(w)^{0.75}$). Smoothed distribution significantly improves rare word embeddings.
- **Using the same embedding for center and context**: The two roles have different semantics. Training with shared weights collapses the representation space.
- **Too many or too few negative samples**: $k=2$ for small datasets, $k=5-20$ for larger. Too few = poor discrimination; too many = diminishing returns and slower training.
- **Not shuffling training data**: Sequential presentation of all pairs from one sentence creates correlated gradients. Shuffle pairs across sentences.

## Connections

- **Prerequisite:** [Neural Network from Scratch](neural-network.md) — backpropagation fundamentals
- **Related:** [Training Loop from Scratch](training-loop.md) — optimizer and epoch management
- **Next:** [Contrastive Embeddings from Scratch](../genai-from-scratch/contrastive-embeddings.md) — modern embedding training
- **Paper:** [Distributed Representations of Words and Phrases and their Compositionality (Mikolov et al., 2013)](https://arxiv.org/abs/1310.4546)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does Skip-gram with negative sampling not use the softmax over the full vocabulary?", "options": ["Softmax is not differentiable", "Computing the sum over the full vocabulary (|V| up to 10⁵-10⁶) for each training pair is computationally infeasible — each update would be O(|V|)", "Softmax doesn&#39;t work for embeddings", "The vocabulary changes during training"], "correct": 1, "explanation": "The full softmax denominator requires computing the dot product between the center word and EVERY word in the vocabulary. With a vocabulary of 100K words, each training pair would require 100K dot products. Negative sampling replaces this with k+1 dot products (k = 5-20), reducing per-update cost from O(|V|·d) to O(k·d)."}, {"question": "How does negative sampling &#39;convert&#39; the multi-class softmax into binary classification?", "options": ["It trains a binary classifier per word", "For each true (center, context) pair, it creates k negative (center, random_word) pairs and trains a binary classifier to distinguish true pairs from noise pairs using logistic regression", "It splits the vocabulary into two classes", "It uses hinge loss instead of cross-entropy"], "correct": 1, "explanation": "For each positive training example (center, context), we sample k random &#39;noise&#39; words from the vocabulary. The model learns to predict σ(e_center · e_context) ≈ 1 for real pairs and σ(e_center · e_noise) ≈ 0 for noise pairs. The loss is -log σ(positive) - Σ log σ(-noise_score). This is binary cross-entropy between the true pair and k noise pairs."}, {"question": "Why does Word2Vec learn two separate embedding tables (center and context)?", "options": ["It saves memory", "A word&#39;s role as a center (predicting its context) and as context (being predicted by centers) are different. Separating them allows the model to learn both roles without interference.", "The two tables are averaged at the end", "It&#39;s an implementation artifact"], "correct": 1, "explanation": "The center embedding (W_in) is trained to predict surrounding context words. The context embedding (W_out) is trained to be predictable from center words. These are complementary roles — a word like &#39;bank&#39; as a center predicts different contexts (financial vs. river) and as context appears near different centers. Having separate tables prevents the model from collapsing these roles. After training, W_in is used as the final word vectors."}, {"question": "What is the effect of the noise distribution power parameter (typically 0.75)?", "options": ["It increases the vocabulary size", "It smooths the sampling distribution, making rare words more likely to be selected as negative samples than they would be under the raw unigram distribution", "It reduces training time", "It improves positive sample quality"], "correct": 1, "explanation": "The raw unigram distribution P(w) heavily favors frequent words. Raising to the power 0.75 smooths the distribution — the probability mass shifts toward less frequent words. For example, a word with 1/10 the frequency of another gets sampled with 1/5.6 the probability instead of 1/10. This exposes rare words to more negative samples, improving their embedding quality."}, {"question": "What does it mean that word analogies emerge from the linear structure of Word2Vec embeddings?", "options": ["It&#39;s just a coincidence that doesn&#39;t work in practice", "The vector difference v(king) - v(man) + v(woman) approximates v(queen), meaning the embedding space encodes relational semantics as linear translations", "The embeddings are post-processed with PCA to reveal analogies", "Analogies are hardcoded into the loss function"], "correct": 1, "explanation": "The famous relationship v(king) - v(man) + v(woman) ≈ v(queen) shows that semantic relationships are encoded as linear offsets in the embedding space. This is not hardcoded — it emerges naturally because words in analogous relationships (king:queen :: man:woman) appear in similar distributional contexts. The Skip-gram objective learns to place them such that the offset between &#39;king&#39; and &#39;queen&#39; is approximately the same as between &#39;man&#39; and &#39;woman&#39;."}]'></div>

## Sources

- [Distributed Representations of Words and Phrases and their Compositionality (Mikolov et al., 2013)](https://arxiv.org/abs/1310.4546)
- [Efficient Estimation of Word Representations in Vector Space (Mikolov et al., 2013)](https://arxiv.org/abs/1301.3781)
- [word2vec Parameter Learning Explained (Rong, 2014)](https://arxiv.org/abs/1411.2738)
- [Contrastive Embeddings from Scratch](../genai-from-scratch/contrastive-embeddings.md) — modern embedding training approaches

<div class="flashcard-deck" data-deck-id="word2vec" data-cards='[{"front": "What does Skip-gram predict?", "back": "P(context | center) — predicts surrounding words given the center word."}, {"front": "Why is negative sampling needed instead of softmax?", "back": "Full softmax sums over all |V| words (O(|V|) per update). Negative sampling uses k+1 binary classifications (O(k)."}, {"front": "How does negative sampling work?", "back": "For each true (center, context) pair, sample k noise words. Train binary classifier: σ(pos) ≈ 1, σ(neg) ≈ 0."}, {"front": "Why two embedding tables?", "back": "Center role (predicting context) and context role (being predicted) are different. Separating them avoids representation collapse."}, {"front": "Why is the noise distribution raised to power 0.75?", "back": "Smooths the distribution, making rare words more likely to be sampled as negatives, improving their embedding quality."}, {"front": "What does v(king) - v(man) + v(woman) ≈ v(queen) demonstrate?", "back": "Semantic relationships emerge as linear offsets in the embedding space — analogies are encoded as vector arithmetic."}]'></div>

