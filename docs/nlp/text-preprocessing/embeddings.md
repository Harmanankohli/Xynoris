---
title: "Embeddings"
tags:
  - nlp
  - text-preprocessing
  - embeddings
  - "difficulty: beginner"
last_reviewed: 2026-07
---
# Embeddings

Dense vector representations of words that capture semantic meaning. Unlike sparse one-hot vectors, embeddings place similar words close together in a continuous vector space, enabling models to generalize from word relationships.

## TL;DR

**Word embeddings** convert words into lists of numbers (vectors) so that similar words end up close to each other in that number space. "King" and "queen" are close together; "king" and "banana" are far apart. These vectors are learned automatically by training a model to predict which words appear near each other in large text corpora. Classic methods: **Word2Vec** — train a neural network to predict a word from its surrounding words (or vice versa); the internal representations learned become the embeddings. **GloVe** — instead of a neural network, count how often word pairs appear together across a huge text corpus, then find vectors that best explain those counts. Modern transformer models (BERT, GPT) learn contextual embeddings — the same word gets different vectors in different sentences based on its meaning in context, which is far more powerful than static word-level embeddings.

## Intuition

Imagine plotting words on a map. In a one-hot representation, every word is equally far from every other word — the map is useless. With embeddings, words that appear in similar contexts cluster together. "King" and "queen" are near each other; "king" minus "man" plus "woman" lands near "queen." The embedding space captures meaning as geometry.

```mermaid
graph LR
    A["One-hot: 50,000-dim sparse"] -->|"Learned projection"| B["Embedding: 300-dim dense"]
    B --> C["Semantic clusters"]
    B --> D["Analogies as vector arithmetic"]
    B --> E["Transfer to downstream tasks"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Word2Vec

Two architectures for learning embeddings from raw text:

**Skip-gram:** Given a center word, predict its context words.

For a center word $w_c$ at position $t$, the context window $[-m, m]$ contains words $w_{t-m}, \dots, w_{t+m}$. Skip-gram maximizes:

$$\mathcal{L} = \sum_{t=1}^{T} \sum_{\substack{-m \leq j \leq m \\ j \neq 0}} \log P(w_{t+j} | w_t)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Word2Vec, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

where the conditional probability uses softmax:

$$P(w_O | w_I) = \frac{\exp(v'_{w_O} \cdot v_{w_I})}{\sum_{w=1}^{V} \exp(v'_w \cdot v_{w_I})}$$

- $v_w$: embedding of word $w$ (input embedding)
- $v'_w$: context embedding of word $w$ (output embedding)
- $V$: vocabulary size

**CBOW (Continuous Bag of Words):** The reverse — predict the center word from the average of its context embeddings.

$$P(w_t | w_{t-m}, \dots, w_{t+m}) = \text{softmax}\left(\frac{1}{2m} \sum_{j \neq 0} v_{w_{t+j}} \cdot v'_{w_t}\right)$$

**Negative Sampling:** Computing the full softmax over $V$ is expensive. Negative sampling approximates it by sampling $k$ negative (non-context) words:

$$\mathcal{L} = \log \sigma(v'_{w_O} \cdot v_{w_I}) + \sum_{i=1}^{k} \mathbb{E}_{w_i \sim P_n(w)} \left[ \log \sigma(-v'_{w_i} \cdot v_{w_I}) \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    Skip-gram says: given a center word (v_{w_I}), predict which words appear nearby (v'_{w_O}). The
    loss L sums log-probabilities over all center-context pairs in the corpus. The softmax turns dot
    products between embeddings into probabilities — but the denominator sums over all V vocabulary
    words, which is expensive. Negative Sampling replaces the full softmax: instead of competing
    against all V words, just make the real context word more likely than k randomly sampled "noise"
    words. σ(positive) should be high, σ(-negative) should also be high (meaning the negative pair
    score is low). CBOW does the reverse: average context embeddings to predict the center word.

where $\sigma$ is the sigmoid function and $P_n(w) \propto f(w)^{3/4}$ (noise distribution raised to the 3/4 power, empirically effective).

### GloVe

Global Vectors for Word Representation. Instead of predicting context windows, GloVe explicitly factorizes the log co-occurrence matrix.

**Step 1:** Build co-occurrence matrix $X$ where $X_{ij}$ counts how often word $i$ appears in the context of word $j$.

**Step 2:** Optimize:

$$\mathcal{L} = \sum_{i,j=1}^{V} f(X_{ij}) \left( w_i^T \tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij} \right)^2$$

where $f(x)$ is a weighting function that dampens very frequent co-occurrences:

$$f(x) = \begin{cases} (x / x_{\max})^\alpha & \text{if } x < x_{\max} \\ 1 & \text{otherwise} \end{cases}$$

???+ eli5 "🧸 Explain Like I'm 5"
    GloVe says: the dot product of two word vectors w_i and w_j (plus biases) should predict the
    log of how often they co-occur (log X_{ij}). It's like a matrix factorization: find embeddings
    such that w_i · w_j ≈ log co-occurrence. The squared error (predicted - actual)² is the loss.
    The weighting f(X_{ij}) is crucial: very frequent pairs (like "the"-"a") would dominate the
    loss if unweighted, so f caps the weight at 1 for common pairs (X ≥ x_max) and gives less
    weight to rare pairs. This balances learning from informative medium-frequency co-occurrences.

Typically $\alpha = 0.75$ and $x_{\max} = 100$.

**Advantage over Word2Vec:** GloVe uses global statistics directly, which can be more efficient on large corpora since it doesn't need to iterate over context windows.

### FastText

Extends Word2Vec by representing each word as the sum of its character n-gram embeddings.

For the word "where" with $n=3$, the n-grams are: `<wh, whe, her, ere, re>` (plus the full word `<where>`).

The embedding of a word is:

$$v_w = \sum_{g \in \mathcal{G}(w)} z_g$$


where $\mathcal{G}(w)$ is the set of character n-grams of word $w$, and $z_g$ is the embedding of n-gram $g$.

**Key advantage:** FastText can produce embeddings for out-of-vocabulary words by summing their n-gram vectors. This makes it particularly effective for morphologically rich languages (Turkish, Finnish, German) where word forms are highly productive.

## Key Equations

### Skip-gram Loss (Negative Sampling)

This loss maximizes the probability of observed word-context pairs while minimizing the probability of randomly sampled negative pairs, avoiding the expensive full softmax.

$$\mathcal{L} = \sum_{(w,c) \in \mathcal{D}} \left[ \log \sigma(v'_c \cdot v_w) + \sum_{i=1}^{k} \mathbb{E}_{n_i \sim P_n} \log \sigma(-v'_{n_i} \cdot v_w) \right]$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to train vectors by rewarding nearby-word pairs and punishing random-word pairs. For each real **(w, c)** pair from the corpus, **v_w** is the target word's vector and **v'_c** is the context word's vector. Their dot product **v'_c · v_w** measures how aligned they are; **σ(·)** converts that to a probability and **log σ** is the reward for being large (close words should score high). For each of the **k** negative samples **nᵢ** drawn from the noise distribution, **−v'_{nᵢ} · v_w** flips the sign so random words are penalized for being close. Maximizing this loss pulls true co-occurring words together and pushes random words apart, carving semantic geometry into the vectors.

The first term pulls the word and its context together in embedding space, while the second term pushes them apart from unrelated words — the sum of these forces produces semantically meaningful vectors.
- $(w, c)$: positive (word, context) pairs from the corpus
- $n_i$: negative samples drawn from noise distribution $P_n(w) \propto f(w)^{3/4}$
- $k$: number of negative samples (typically 5–20)

### GloVe Objective

This objective fits word vectors to reproduce the log co-occurrence counts between every pair of words across the entire corpus.

$$J = \sum_{i,j=1}^{V} f(X_{ij})(w_i^T \tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij})^2$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to fit word vectors so their dot product predicts how often two words appear together. **X_{ij}** is the raw co-occurrence count between words **i** and **j** across the whole corpus. The model tries to make **wᵢᵀ w̃ⱼ + bᵢ + b̃ⱼ** equal **log X_{ij}**: two vectors with a large dot product should have appeared together a lot. The squared error **(·)²** penalizes the gap. **f(X_{ij})** is a weighting function that caps the influence of extremely common pairs like "the–of" — without it, those pairs would dominate training and drown out informative rare pairs. The biases **bᵢ** and **b̃ⱼ** absorb each word's baseline popularity so the dot products focus purely on their specific relationship.

The squared error pushes the dot product of word vectors toward the log co-occurrence count, weighted by $f(X_{ij})$ to downplay extremely frequent pairs.
- $X_{ij}$: co-occurrence count between words $i$ and $j$
- $f(x)$: weighting function that prevents frequent pairs from dominating
- The final embedding for word $i$ is typically $w_i + \tilde{w}_i$ (sum of both vectors)

### Cosine Similarity

Cosine similarity measures the angle between two embedding vectors, ignoring their magnitude and focusing purely on direction.

$$\text{sim}(w_i, w_j) = \frac{w_i \cdot w_j}{\|w_i\| \|w_j\|}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to measure the angle between two word vectors, ignoring how long each vector is. **wᵢ · wⱼ** is the dot product — large when the vectors point in the same direction. Dividing by **‖wᵢ‖ · ‖wⱼ‖** removes the effect of each vector's length (a word seen 10,000 times shouldn't automatically score higher than one seen 100 times). The result is purely about direction: **sim = 1** means identical direction (very similar words), **sim = 0** means perpendicular (unrelated), **sim = −1** means opposite direction (antonyms can land here). This is why you can rank nearest neighbors by cosine similarity without worrying about vector norms.

This is the standard metric for measuring semantic similarity between embeddings — vectors pointing in similar directions have a cosine near 1, while orthogonal vectors have a cosine of 0. Values range from $-1$ (opposite) to $1$ (identical direction).

### Analogy as Vector Arithmetic

This equation shows that embedding spaces encode relationships as directional offsets that transfer across word pairs.

$$w_{\text{king}} - w_{\text{man}} + w_{\text{woman}} \approx w_{\text{queen}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that relationships become arrows in embedding space that you can add and subtract. **w_king − w_man** computes the vector that points from "man" to "king" — this arrow captures the "royalty" direction that remains after removing the "male" component. Adding **w_woman** shifts from "female" along the same royalty arrow, landing near **w_queen**. This works because the embedding space learned to encode gender as a consistent direction and royalty as another consistent direction, independently. It's not magic — it's geometry: subtract what you don't want, add what you do.

The vector from "man" to "woman" captures the gender direction, and adding it to "king" lands near "queen" — proving that embeddings encode relational structure geometrically.

## Code Implementation

### Training Word2Vec with Gensim

```python
from gensim.models import Word2Vec

# Corpus: list of lists of tokens
sentences = [["the", "cat", "sat"], ["the", "dog", "ran"], ...]

# Skip-gram (sg=1) or CBOW (sg=0)
model = Word2Vec(sentences, vector_size=300, window=5, min_count=5,
                 sg=1, negative=10, epochs=10)

# Get embedding for a word
vector = model.wv["cat"]  # shape: (300,)

# Find similar words
similar = model.wv.most_similar("king", topn=10)

# Analogy: king - man + woman = ?
result = model.wv.most_similar(positive=["king", "woman"], negative=["man"])
print(result[0])  # ("queen", 0.92)
```

### Loading Pre-trained GloVe

```python
import numpy as np

def load_glove(path):
    embeddings = {}
    with open(path) as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.array(values[1:], dtype=np.float32)
            embeddings[word] = vector
    return embeddings

glove = load_glove("glove.6B.300d.txt")

# Similarity
from numpy.linalg import norm
def cosine_sim(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))

cosine_sim(glove["king"], glove["queen"])  # ~0.75
cosine_sim(glove["king"], glove["potato"]) # ~0.15
```

### FastText with Gensim

```python
from gensim.models import FastText

model = FastText(sentences, vector_size=300, window=5, min_n=3, max_n=6)

# OOV words get meaningful vectors via n-gram composition
model.wv["unfinisht"]  # still a reasonable vector, close to "unfinished"
```

### Embedding Lookup from Scratch

```python
import numpy as np

class Embedding:
    def __init__(self, vocab_size, embed_dim):
        self.weight = np.random.randn(vocab_size, embed_dim) * 0.01

    def forward(self, token_ids):
        # token_ids: (batch_size, seq_len) → (batch_size, seq_len, embed_dim)
        return self.weight[token_ids]
```

## Interview Angle

**What interviewers ask:**
- "What's the difference between Word2Vec and GloVe?" — Word2Vec is prediction-based (local context windows), GloVe is count-based (global co-occurrence matrix factorization). Both produce comparable quality embeddings.
- "Why do embeddings have analogies like king - man + woman = queen?" — The training objective forces words with similar contexts to have similar vectors. The gender relationship manifests as a consistent direction in the vector space.
- "When would you use pre-trained embeddings vs. training your own?" — Pre-trained when your domain is general and data is limited. Train your own when you have domain-specific text (medical, legal) where word meanings differ from general usage.

**What they look for:**
- Understanding that embeddings capture distributional semantics (words in similar contexts have similar meanings)
- Knowledge of the computational trade-offs (negative sampling vs. full softmax)
- Ability to explain why FastText handles OOV words and Word2Vec cannot

## Common Follow-Up Questions

- **Q: Why not use one-hot encoding?**
  A: One-hot vectors are orthogonal — cosine similarity between any two distinct words is 0. They encode no semantic relationships and require $V$ dimensions (50K+). Embeddings compress this to 300 dimensions while preserving meaning.

- **Q: How do you evaluate embedding quality?**
  A: Intrinsic: analogy benchmarks (Google dataset), similarity correlation (WordSim-353). Extrinsic: plug into downstream task (NER, sentiment) and measure improvement over random initialization.

- **Q: Why use $f(w)^{3/4}$ as the noise distribution?**
  A: Empirically found to outperform uniform or frequency-proportional sampling. It slightly upsamples rare words and downsamples frequent words compared to the corpus distribution, improving the quality of rare word embeddings.

- **Q: Are static embeddings still relevant?**
  A: For resource-constrained settings, static embeddings are fast and effective. For most modern NLP, contextual embeddings (ELMo, BERT) have superseded them because the same word can have different meanings in different contexts ("bank" as river bank vs. financial bank).

## Common Mistakes & Misconceptions

- **Mistake:** Assuming embeddings are interpretable. Individual dimensions don't correspond to human-understandable concepts. Meaning is encoded in the direction and relative positions of vectors, not in single dimensions.
- **Mistake:** Using pre-trained embeddings without domain adaptation. GloVe trained on Wikipedia won't capture medical terminology correctly. Fine-tuning or domain-specific training is necessary.
- **Mistake:** Confusing word embeddings with sentence embeddings. Averaging word embeddings loses word order and often performs poorly. Sentence-BERT or other methods are needed for sentence-level representations.
- **Mistake:** Thinking Word2Vec and GloVe are interchangeable with no trade-offs. Word2Vec is more memory-efficient for large vocabularies (stochastic updates), while GloVe can be parallelized more easily since it works on a pre-computed matrix.

## Connections

- **[Tokenization](tokenization.md)**: Tokenization defines the vocabulary that embeddings must cover. The embedding table size equals vocabulary size × embedding dimension.
- **[Subword Methods](subword-methods.md)**: Modern subword tokenizers (BPE, WordPiece) produce subword units, not whole words. Subword embeddings are learned end-to-end during model training.
- **[Attention Mechanisms](../../deep-learning/architectures/attention-mechanisms.md)**: Contextualized embeddings (BERT, GPT) use attention to produce different vectors for the same word in different contexts, addressing the polysemy limitation of static embeddings.
- **[Transfer Learning](../../deep-learning/training-practices/transfer-learning.md)**: Pre-trained embeddings are an early form of transfer learning — knowledge from a large unlabeled corpus transfers to downstream tasks.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why do word embeddings enable analogies like king - man + woman = queen?", "options": ["The embeddings are explicitly programmed with gender relationships", "The training objective forces words with similar contexts to have similar vectors; relational patterns like gender manifest as consistent directions in the vector space", "The embeddings use a special loss function designed for analogies", "This only works because the vocabulary was hand-curated with relationship labels"], "correct": 1, "explanation": "Embeddings capture distributional semantics — words appearing in similar contexts get similar vectors. The training objective implicitly encodes relationships as geometric directions. The vector from man to woman captures a gender direction that transfers to king to queen because these word pairs share similar contextual patterns."}, {"question": "What problem does negative sampling solve in Word2Vec training?", "options": ["It prevents the model from overfitting to rare words", "Computing the full softmax over the entire vocabulary is expensive; negative sampling approximates it by only computing scores for k sampled non-context words", "It enables the model to handle out-of-vocabulary words", "It reduces the embedding dimension while maintaining quality"], "correct": 1, "explanation": "The full softmax requires computing dot products with every vocabulary word for each training example, which is O(V). Negative sampling replaces this with k negative samples (typically 5-20), reducing computation to O(k). The noise distribution is f(w)^3/4, which slightly upsamples rare words compared to the corpus distribution."}, {"question": "How does FastText handle out-of-vocabulary words that Word2Vec cannot?", "options": ["FastText uses a larger vocabulary that covers more words", "FastText represents each word as the sum of its character n-gram embeddings, so OOV words get meaningful vectors from their constituent n-grams", "FastText falls back to random embeddings for unknown words", "FastText uses a separate neural network to generate embeddings for new words"], "correct": 1, "explanation": "FastText decomposes each word into character n-grams (e.g., &#39;where&#39; -> wh, whe, her, ere, re) and represents the word as the sum of its n-gram vectors. For an OOV word, the model can still produce a meaningful vector from its known n-grams. This is particularly effective for morphologically rich languages."}, {"question": "What is the fundamental difference between Word2Vec and GloVe?", "options": ["Word2Vec uses neural networks while GloVe uses matrix factorization — they are fundamentally different approaches", "Word2Vec is prediction-based (local context windows) while GloVe is count-based (global co-occurrence matrix factorization), but both produce comparable quality embeddings", "Word2Vec is supervised while GloVe is unsupervised", "GloVe always produces better embeddings than Word2Vec"], "correct": 1, "explanation": "Word2Vec uses local context windows and predicts context (Skip-gram) or target (CBOW) words — a prediction-based approach. GloVe explicitly factorizes the global log co-occurrence matrix — a count-based approach. Despite the methodological difference, both produce embeddings of comparable quality for downstream tasks."}, {"question": "Why can&#39;t you simply average word embeddings to get a good sentence embedding?", "options": ["Averaging is computationally too expensive for long sentences", "Averaging word embeddings loses word order information, which is critical for meaning — the sentences &#39;dog bites man&#39; and &#39;man bites dog&#39; would get identical representations", "Averaging produces vectors that are too high-dimensional", "Averaging only works for English, not other languages"], "correct": 1, "explanation": "Averaging treats the sentence as a bag of words, discarding all positional and syntactic information. &#39;Dog bites man&#39; and &#39;man bites dog&#39; have very different meanings but would produce identical averaged embeddings. Methods like Sentence-BERT or transformer-based encoders are needed for meaningful sentence-level representations."}]'></div>

<div class="flashcard-deck" data-deck-id="embeddings" data-cards='[
  {"front": "What is the key difference between Word2Vec and GloVe?", "back": "Word2Vec is prediction-based (local context windows, Skip-gram or CBOW). GloVe is count-based (global co-occurrence matrix factorization). Both produce comparable quality embeddings."},
  {"front": "How does negative sampling work in Word2Vec?", "back": "Instead of full softmax over the vocabulary, negative sampling computes scores for k sampled non-context words. The loss pulls word-context pairs together and pushes random pairs apart."},
  {"front": "Why do embeddings enable analogies like king - man + woman = queen?", "back": "The training objective forces words with similar contexts to have similar vectors. Relational patterns like gender manifest as consistent directions in the vector space, enabling vector arithmetic."},
  {"front": "How does FastText handle out-of-vocabulary words?", "back": "FastText represents each word as the sum of its character n-gram embeddings. OOV words get meaningful vectors from their constituent n-grams, making it effective for morphologically rich languages."},
  {"front": "What is the GloVe objective function?", "back": "GloVe minimizes sum(i,j) f(X_ij)(w_i^T * w_j + b_i + b_j - log X_ij)^2, where X_ij is co-occurrence count and f(x) downweights very frequent pairs."},
  {"front": "Why are static embeddings less relevant for modern NLP?", "back": "Static embeddings assign the same vector to a word regardless of context. Contextual embeddings (BERT, ELMo) produce different vectors for the same word in different contexts, addressing polysemy."},
  {"front": "How do you evaluate embedding quality?", "back": "Intrinsic: analogy benchmarks (Google dataset), similarity correlation (WordSim-353). Extrinsic: plug into downstream tasks (NER, sentiment) and measure improvement over random initialization."}
]'></div>

