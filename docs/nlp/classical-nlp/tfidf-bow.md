---
title: "TF-IDF & Bag of Words"
tags:
  - nlp
  - classical-nlp
  - feature-extraction
  - "difficulty: beginner"
last_reviewed: 2026-07
---
# TF-IDF & Bag of Words

Classical methods for converting text into numerical feature vectors. Bag of Words counts word occurrences; TF-IDF weights those counts by how informative each word is. These remain strong baselines and are widely used when interpretability and speed matter more than deep semantic understanding.

## TL;DR

Bag of Words (BoW) represents each document as a vector of word counts, ignoring order entirely. TF-IDF improves on BoW by downweighting common words (like "the", "is") and upweighting distinctive words that appear in fewer documents. Both produce sparse, high-dimensional vectors. Despite their simplicity, TF-IDF with logistic regression or SVMs is a competitive baseline for text classification, often surprisingly hard to beat with deep learning on small datasets.

## Intuition

Imagine you're a librarian trying to categorize books without reading them. Bag of Words is like counting how many times each word appears on a page — a book with many occurrences of "orbit", "gravity", and "telescope" is probably about astronomy. TF-IDF refines this: if "the" appears in every book, it's useless for distinguishing genres, so we discount it. But if "eclipse" appears in only a few books, those books are probably special — we weight "eclipse" higher.

```mermaid
graph TD
    A["Raw text"] --> B["Tokenize & lowercase"]
    B --> C{Method}
    C --> D["BoW: count each word"]
    C --> E["TF-IDF: weight by informativeness"]
    D --> F["Sparse count vector"]
    E --> G["Sparse weighted vector"]
    F --> H["Classifier (LR, SVM, NB)"]
    G --> H

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Bag of Words

**Step 1 — Build vocabulary:** Collect all unique words from the training corpus.

**Step 2 — Vectorize:** For each document, create a vector of length $|V|$ where entry $i$ is the count of word $i$ in the document.

**Example:**
```text
Doc 1: "the cat sat on the mat"
Doc 2: "the dog sat on the log"

Vocabulary: [cat, dog, log, mat, on, sat, the]

Doc 1 vector: [1, 0, 0, 1, 1, 1, 2]
Doc 2 vector: [0, 1, 1, 0, 1, 1, 2]
```

**Variants:**
- **Binary BoW**: 1 if word appears, 0 otherwise (ignores frequency)
- **N-gram BoW**: Counts word pairs (bigrams) or triples (trigrams) to capture some word order: "not good" becomes a single feature distinct from "good"

### TF-IDF

**Term Frequency (TF):** How often a term appears in a document, normalized to prevent bias toward longer documents:

$$\text{tf}(t, d) = \frac{f_{t,d}}{\sum_{t' \in d} f_{t',d}}$$

where $f_{t,d}$ is the raw count of term $t$ in document $d$.

**Inverse Document Frequency (IDF):** How informative a term is across the corpus. Terms appearing in many documents get low IDF:

$$\text{idf}(t, D) = \log \frac{|D|}{|\{d \in D : t \in d\}|}$$

where $|D|$ is the total number of documents and the denominator counts documents containing term $t$.

**TF-IDF score:**

$$\text{tfidf}(t, d, D) = \text{tf}(t, d) \times \text{idf}(t, D)$$

???+ eli5 "🧸 Explain Like I'm 5"
    TF normalizes raw word count by document length — the word "cat" appearing 5 times in a
    10-word document (TF=0.5) is more diagnostic than appearing 5 times in a 1000-word document
    (TF=0.005). IDF asks "how unusual is this word across all documents?" — log(|D|/count) is
    large when the word is rare (denominator small), and zero when the word is in every document
    (log 1 = 0). Multiplying TF × IDF rewards words that are frequent in THIS document but rare
    everywhere else — exactly the words that make this document distinctive.

**Intuition for IDF:** If a word appears in every document ($|\{d : t \in d\}| = |D|$), then $\text{idf} = \log(1) = 0$, completely eliminating it. If a word appears in only 1 document, $\text{idf} = \log(|D|)$, maximizing its weight.

### Practical Considerations

**Sublinear TF:** Often use $1 + \log(f_{t,d})$ instead of raw frequency. This dampens the effect of very frequent words within a document — going from 1 to 2 occurrences matters more than going from 100 to 101.

**Smoothing IDF:** Add 1 to the denominator to avoid division by zero for terms not in the training corpus:

$$\text{idf}(t, D) = \log \frac{1 + |D|}{1 + |\{d \in D : t \in d\}|} + 1$$


**Max features:** Limit vocabulary to the top $K$ terms by document frequency to control dimensionality. Typical values: 10K–100K.

## Key Equations

### Bag of Words

This vector represents a document as the count of each vocabulary term, completely ignoring word order.

$$\mathbf{x}_d = [f_{t_1, d}, f_{t_2, d}, \dots, f_{t_{|V|}, d}]$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to represent a document as a long list of word counts, one slot per vocabulary term. The document vector **x_d** has **|V|** slots — one per vocabulary word. Entry **f_{t_i, d}** in position **i** is simply how many times term **t_i** appears in document **d**: if "cat" appears 3 times, its slot holds 3; if "rocket" never appears, its slot holds 0. The result is a very sparse vector: mostly zeros, with non-zero counts only for words that actually showed up.

Each position in the vector corresponds to a vocabulary term, and the value is how many times that term appears in the document — longer documents naturally have larger counts.
- $\mathbf{x}_d \in \mathbb{R}^{|V|}$: document vector
- $f_{t_i, d}$: count of term $t_i$ in document $d$

### TF-IDF

This formula weights each term by how often it appears in the document (TF) and how rare it is across the corpus (IDF), producing informative features.

$$\text{tfidf}(t, d) = \left(1 + \log f_{t,d}\right) \times \log \frac{|D|}{|\{d \in D : t \in d\}|}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that a useful word is one that appears often in this document but rarely across all documents. The term-frequency part **(1 + log f_{t,d})** rewards words that appear many times in document **d** — with a log to dampen diminishing returns from very high counts. The inverse-document-frequency part **log(|D| / |{d : t ∈ d}|)** penalizes common words: if term **t** appears in every one of the **|D|** documents, the ratio is 1 and **log(1) = 0** wipes out the score entirely. The product is high only when a word is frequent in **d** and rare across **D**.

Using sublinear TF and standard IDF. The score is 0 if the term doesn't appear in the document — common words like "the" get near-zero scores while distinctive terms get high weights.

### Cosine Similarity (for retrieval)

Cosine similarity measures the angle between two document vectors, ignoring magnitude and focusing purely on directional agreement.

$$\text{sim}(d_1, d_2) = \frac{\mathbf{x}_{d_1} \cdot \mathbf{x}_{d_2}}{\|\mathbf{x}_{d_1}\| \|\mathbf{x}_{d_2}\|}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to measure topic similarity by direction, ignoring document length. The dot product **x_{d1} · x_{d2}** is large when both documents emphasize the same words heavily. Dividing by the product of norms **‖x_{d1}‖ · ‖x_{d2}‖** removes the length effect: a short document and a long document on the same topic end up with cosine near 1, even though their raw word counts differ greatly. The result ranges from 0 (no overlapping terms) to 1 (identical word distributions).

TF-IDF vectors are typically compared with cosine similarity rather than Euclidean distance, because cosine is invariant to document length — two documents on the same topic get a high score even if one is much longer.

### L2 Normalization

This operation scales each document vector to unit length, making all documents comparable regardless of their original magnitude.

$$\hat{\mathbf{x}}_d = \frac{\mathbf{x}_d}{\|\mathbf{x}_d\|_2}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to scale every document vector to unit length so comparisons don't depend on document size. **‖x_d‖₂** is the Euclidean length of the TF-IDF vector. Dividing each entry by that length gives **x̂_d** — a unit vector pointing in the same direction but with total magnitude 1. After normalization, comparing two documents with a plain dot product gives the same answer as cosine similarity, with no extra division needed at query time.

After TF-IDF weighting, L2 normalization ensures each document vector has unit length, making cosine similarity equivalent to dot product and simplifying downstream computations.

## Code Implementation

### Scikit-Learn: BoW and TF-IDF

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Bag of Words
bow = CountVectorizer(max_features=10000, ngram_range=(1, 2))
X_bow = bow.fit_transform(documents)  # sparse matrix (n_docs, vocab_size)

# TF-IDF
tfidf = TfidfVectorizer(
    max_features=50000,
    sublinear_tf=True,       # use 1 + log(tf)
    ngram_range=(1, 2),      # unigrams and bigrams
    min_df=5,                # ignore terms in fewer than 5 docs
    max_df=0.95,             # ignore terms in more than 95% of docs
    norm='l2',
)
X_tfidf = tfidf.fit_transform(documents)

# Use with a classifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(sublinear_tf=True, max_features=50000)),
    ('clf', LogisticRegression(max_iter=1000)),
])
pipeline.fit(train_texts, train_labels)
accuracy = pipeline.score(test_texts, test_labels)
```

### TF-IDF from Scratch

```python
import numpy as np
from collections import Counter

class TfidfVectorizer:
    def __init__(self, max_features=10000):
        self.max_features = max_features
        self.vocab = {}
        self.idf = None

    def fit(self, documents):
        # Build vocabulary from document frequencies
        df = Counter()
        for doc in documents:
            tokens = doc.lower().split()
            unique_tokens = set(tokens)
            for token in unique_tokens:
                df[token] += 1

        # Keep top max_features by document frequency
        most_common = df.most_common(self.max_features)
        self.vocab = {word: i for i, (word, _) in enumerate(most_common)}

        # Compute IDF
        n_docs = len(documents)
        self.idf = np.zeros(len(self.vocab))
        for word, idx in self.vocab.items():
            self.idf[idx] = np.log(n_docs / (1 + df[word])) + 1

        return self

    def transform(self, documents):
        matrix = np.zeros((len(documents), len(self.vocab)))
        for i, doc in enumerate(documents):
            tokens = doc.lower().split()
            counts = Counter(tokens)
            for token, count in counts.items():
                if token in self.vocab:
                    idx = self.vocab[token]
                    tf = 1 + np.log(count) if count > 0 else 0
                    matrix[i, idx] = tf * self.idf[idx]

        # L2 normalize
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        matrix /= norms
        return matrix

    def fit_transform(self, documents):
        return self.fit(documents).transform(documents)
```

### Document Retrieval with TF-IDF

```python
from sklearn.metrics.pairwise import cosine_similarity

# Build TF-IDF matrix
tfidf = TfidfVectorizer(sublinear_tf=True)
X = tfidf.fit_transform(documents)

# Query
query_vec = tfidf.transform(["machine learning algorithms"])
similarities = cosine_similarity(query_vec, X).flatten()
top_k = similarities.argsort()[-5:][::-1]  # top 5 documents
```

## Interview Angle

**What interviewers ask:**
- "What's the difference between BoW and TF-IDF?" — BoW uses raw counts; TF-IDF weights counts by how informative each word is (via IDF). TF-IDF is almost always better because it discounts ubiquitous words.
- "When would you use TF-IDF over word embeddings?" — When you need interpretability (each feature is a word), when data is limited (embeddings need lots of data to train), or when you need a strong baseline quickly. TF-IDF + logistic regression is hard to beat on small classification tasks.
- "What are the limitations of TF-IDF?" — No semantic understanding (synonyms are separate features), no word order (bag of words assumption), high dimensionality and sparsity.

**What they look for:**
- Understanding of why IDF discounts common words (information theory intuition)
- Knowledge of practical settings (sublinear TF, min_df, max_df)
- Awareness that TF-IDF is still state-of-the-art for some tasks (especially with limited data)

## Common Follow-Up Questions

- **Q: Why use cosine similarity instead of Euclidean distance?**
  A: Euclidean distance is affected by document length — a longer document has larger counts and thus larger distance. Cosine similarity measures the angle between vectors, which is length-invariant.

- **Q: How does TF-IDF handle out-of-vocabulary words?**
  A: It doesn't — any word not in the training vocabulary is simply ignored. This is a significant limitation compared to character-level or subword approaches.

- **Q: Can TF-IDF be used for search engines?**
  A: Yes, it's the foundation of classical information retrieval. The query is treated as a short document, and cosine similarity between query TF-IDF vector and document TF-IDF vectors ranks results. BM25 is a more refined variant still used in production (Elasticsearch, Lucene).

- **Q: What's BM25 and how does it relate to TF-IDF?**
  A: BM25 (Best Matching 25) is a probabilistic refinement of TF-IDF. It adds document length normalization and saturates term frequency (diminishing returns for very high counts). It's the default ranking function in most search engines.

## Common Mistakes & Misconceptions

- **Mistake:** Using raw counts without normalization. Longer documents naturally have higher word counts, biasing similarity calculations. Always normalize (sublinear TF + L2 norm).
- **Mistake:** Ignoring min_df and max_df. Terms appearing in only 1 document are usually noise; terms appearing in 99% of documents are uninformative. Setting these thresholds is critical for good performance.
- **Mistake:** Thinking TF-IDF understands semantics. "The car is fast" and "The automobile is quick" have zero overlap in a unigram BoW/TF-IDF representation. N-grams and character n-grams partially help but don't solve this.
- **Mistake:** Assuming you always need deep learning. On small datasets (< 10K examples), TF-IDF + logistic regression often outperforms fine-tuned transformers because it doesn't need to learn language from scratch.
- **Mistake:** Forgetting to fit on training data only. The TF-IDF vectorizer must be fit on training data and only transform test data. Fitting on all data causes data leakage.

## Connections

- **[Tokenization](../text-preprocessing/tokenization.md)**: TF-IDF operates on tokens. The choice of tokenizer (word, character, subword) directly affects the feature space.
- **[Text Classification](text-classification.md)**: TF-IDF features are the standard input for classical classifiers (Naive Bayes, SVM, Logistic Regression) in text classification.
- **[Embeddings](../text-preprocessing/embeddings.md)**: Embeddings solve the sparsity and semantic blindness problems of TF-IDF by mapping words to dense vectors where synonyms are close.
- **[Naive Bayes](../../ml-fundamentals/supervised-learning/naive-bayes.md)**: Naive Bayes with TF-IDF features is a classic and effective text classification pipeline.
- **[Clustering](../../ml-fundamentals/unsupervised-learning/clustering.md)**: TF-IDF vectors are commonly used as input to K-Means or hierarchical clustering for document clustering.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the IDF component of TF-IDF measure and why does it discount common words?", "options": ["IDF measures how often a term appears in a single document", "IDF measures how informative a term is across the corpus; terms appearing in every document get IDF near 0 because they cannot distinguish between documents", "IDF always gives higher weight to more frequent terms", "IDF is only used for long documents"], "correct": 1, "explanation": "IDF = log(|D| / |{d in D : t in d}|). If a term appears in every document, the denominator equals |D| and IDF = log(1) = 0, eliminating it. This discounts ubiquitous words like the and is while upweighting distinctive terms like eclipse that appear in few documents and are highly informative for distinguishing documents."}, {"question": "Why is cosine similarity preferred over Euclidean distance for comparing TF-IDF document vectors?", "options": ["Cosine similarity is faster to compute", "Cosine similarity measures the angle between vectors which is invariant to document length, while Euclidean distance is affected by longer documents having larger count magnitudes", "Euclidean distance cannot handle sparse vectors", "Cosine similarity works better with dense vectors"], "correct": 1, "explanation": "A longer document naturally has higher word counts, creating a vector with larger magnitudes. Euclidean distance would show this as distant from a shorter document even if they discuss the same topic. Cosine similarity normalizes by vector length, measuring directional similarity regardless of document size."}, {"question": "What is sublinear TF and why is it recommended?", "options": ["Sublinear TF uses logarithmic term frequencies to dampen the effect of very frequent words within a document, making the difference between 1 and 2 occurrences more significant than between 100 and 101", "Sublinear TF removes all terms that appear more than 100 times", "Sublinear TF is a type of dimensionality reduction", "Sublinear TF converts all term frequencies to binary values"], "correct": 1, "explanation": "Sublinear TF uses 1 + log(f) instead of raw frequency f. This means going from 1 to 2 occurrences matters much more than going from 100 to 101. This prevents very frequent terms within a single document from dominating the TF-IDF representation."}, {"question": "What is BM25 and how does it relate to TF-IDF?", "options": ["BM25 is a completely different approach unrelated to TF-IDF", "BM25 is a probabilistic refinement of TF-IDF that adds document length normalization and saturates term frequency (diminishing returns for high counts), serving as the default ranking function in most search engines", "BM25 is simpler than TF-IDF", "BM25 only works for short documents"], "correct": 1, "explanation": "BM25 (Best Matching 25) extends TF-IDF with two key improvements: document length normalization (preventing long documents from having an unfair advantage) and term frequency saturation (diminishing returns for very high term counts). It is the default ranking function in Elasticsearch, Lucene, and most production search engines."}, {"question": "What common mistake occurs when applying TF-IDF to train and test data?", "options": ["Using too many features causes overfitting", "Fitting the TF-IDF vectorizer on all data (train + test) causes data leakage because the IDF values are computed using test document frequencies", "TF-IDF cannot handle test data", "The mistake is using bigrams instead of unigrams"], "correct": 1, "explanation": "The TF-IDF vectorizer must be fit on training data only, then transform test data separately. Fitting on all data leaks information from the test set into the IDF values, giving unrealistically good evaluation results that do not generalize to truly unseen data."}]'></div>

<div class="flashcard-deck" data-deck-id="tfidf-bow" data-cards='[
  {"front": "What does IDF measure and why does it discount common words?", "back": "IDF = log(|D| / |{d: t in d}|). If a word appears in every document, IDF = log(1) = 0, eliminating it. This discounts ubiquitous words while upweighting distinctive terms that appear in few documents."},
  {"front": "Why is cosine similarity preferred over Euclidean distance for TF-IDF vectors?", "back": "Cosine similarity measures the angle between vectors, which is invariant to document length. Euclidean distance is affected by longer documents having larger count magnitudes."},
  {"front": "What is sublinear TF and why is it recommended?", "back": "Sublinear TF uses 1 + log(f_{t,d}) instead of raw frequency. It dampens the effect of very frequent words within a document - going from 1 to 2 occurrences matters more than going from 100 to 101."},
  {"front": "When would you use TF-IDF over word embeddings?", "back": "When you need interpretability (each feature is a word), when data is limited (embeddings need lots of data), or when you need a strong baseline quickly. TF-IDF + logistic regression is hard to beat on small datasets."},
  {"front": "What is BM25 and how does it relate to TF-IDF?", "back": "BM25 is a probabilistic refinement of TF-IDF that adds document length normalization and saturates term frequency. It is the default ranking function in most search engines (Elasticsearch, Lucene)."},
  {"front": "What are the main limitations of TF-IDF?", "back": "No semantic understanding (synonyms are separate features), no word order (bag of words assumption), and high dimensionality and sparsity. The car is fast and The automobile is quick have zero overlap."},
  {"front": "Why must the TF-IDF vectorizer be fit on training data only?", "back": "Fitting the vectorizer on all data (train + test) causes data leakage. The vectorizer must be fit on training data only and only transform test data, just like any other learned transformation."}
]'></div>

