---
title: "Naive Bayes from Scratch"
tags:
  - coding
  - implement-from-scratch
  - supervised-learning
  - naive-bayes
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Naive Bayes from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Basic probability and Bayes' theorem](../../ml-fundamentals/probabilistic-foundations.md)
    - [Logistic Regression](logistic-regression.md)

## TL;DR


We implement Gaussian and Multinomial Naive Bayes classifiers from scratch. Naive Bayes applies Bayes' theorem with the "naive" assumption that features are conditionally independent given the class. Despite this strong assumption, it works surprisingly well for text classification, spam filtering, and other high-dimensional sparse problems. Training is a single pass over the data — just counting and parameter estimation — making it one of the fastest classifiers available. ???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're a detective trying to guess if a message is "spam" or "not spam." You look at each word: "free" appears a lot in spam, "meeting" appears in non-spam. Naive Bayes pretends each word is independent — "free" and "money" together don't tell you anything more than each word separately.

## Bayes' Theorem and the Naive Assumption

Bayes' theorem gives us the posterior probability of class $C_k$ given features $x_1, \ldots, x_n$:

$$P(C_k \mid x_1, \ldots, x_n) = \frac{P(C_k) \cdot P(x_1, \ldots, x_n \mid C_k)}{P(x_1, \ldots, x_n)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Bayes' Theorem and the Naive Assumption, the formula updates a probability from the quantities around it. It shows which cases count, how much each case contributes, and what probability remains after the evidence is included.


The **naive** assumption: features are conditionally independent given the class:

$$P(x_1, \ldots, x_n \mid C_k) = \prod_{i=1}^n P(x_i \mid C_k)$$


This reduces the joint conditional probability to a product of marginal conditional probabilities. For classification:

$$y = \arg\max_k P(C_k) \prod_i P(x_i \mid C_k)$$


We typically work in log-space to avoid underflow:

$$y = \arg\max_k \left[ \log P(C_k) + \sum_i \log P(x_i \mid C_k) \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    The argmax rule picks the class whose prior-times-likelihood product is biggest. The problem: multiplying hundreds of small probabilities causes floating-point underflow — the product collapses to zero before the argmax can decide anything. Log-space fixes this because log of a product is a sum, so log P(C_k) + Σ log P(x_i|C_k) stays numerically stable no matter how many features there are. The argmax answer is unchanged because log is monotone: the largest product and the largest sum point to the same winner. This also shows why the naive independence assumption is a computational win — instead of estimating the full joint P(x_1,...,x_n|C_k) which has exponentially many parameters, you estimate one P(x_i|C_k) per feature per class, a linear number of parameters you can estimate from counts alone.

### Gaussian vs Multinomial

| Variant | Feature Distribution | $P(x_i \mid C_k)$ | Use Case |
|---------|---------------------|--------------------|----------|
| Gaussian | Continuous, normal | $\frac{1}{\sqrt{2\pi\sigma_{ik}^2}} \exp\left(-\frac{(x - \mu_{ik})^2}{2\sigma_{ik}^2}\right)$ | Real-valued features |
| Multinomial | Discrete counts | $\frac{N_{ik} + \alpha}{N_k + \alpha \cdot n}$ | Word counts in text |

Where $\alpha$ is Laplace smoothing (additive smoothing) to handle unseen features.

=== "Full Implementation"

    ```python
    import numpy as np
    from typing import Tuple, Optional, List, Dict


    # ─── Gaussian Naive Bayes ──────────────────────────────────────────


    class GaussianNB:
        """
        Gaussian Naive Bayes classifier.
        
        Assumes each feature follows a normal distribution per class.
        
        Parameters
        ----------
        var_smoothing : float
            Add this to all variances for numerical stability.
        """
        
        def __init__(self, var_smoothing: float = 1e-9):
            self.var_smoothing = var_smoothing
            self.classes: Optional[np.ndarray] = None
            self.class_priors: Optional[np.ndarray] = None
            self.theta: Optional[np.ndarray] = None  # means per class, shape (n_classes, n_features)
            self.sigma: Optional[np.ndarray] = None  # variances per class, shape (n_classes, n_features)
        
        def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNB":
            """
            Estimate Gaussian parameters for each class.
            
            Parameters
            ----------
            X : np.ndarray of shape (n_samples, n_features)
            y : np.ndarray of shape (n_samples,)
            
            Returns
            -------
            self
            """
            self.classes = np.unique(y)
            n_classes = len(self.classes)
            n_features = X.shape[1]
            
            self.theta = np.zeros((n_classes, n_features))
            self.sigma = np.zeros((n_classes, n_features))
            self.class_priors = np.zeros(n_classes)
            
            for i, c in enumerate(self.classes):
                X_c = X[y == c]
                self.class_priors[i] = len(X_c) / len(X)
                self.theta[i] = X_c.mean(axis=0)
                self.sigma[i] = X_c.var(axis=0) + self.var_smoothing
            
            return self
        
        def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
            """
            Compute log-likelihood log(P(C_k, X)) for each class.
            
            log P(C_k) * prod P(x_i | C_k) = log P(C_k) + sum log P(x_i | C_k)
            where P(x_i | C_k) ~ N(mu_ik, sigma_ik)
            """
            n_classes = len(self.classes)
            n_samples = X.shape[0]
            
            jll = np.zeros((n_samples, n_classes))
            
            for i in range(n_classes):
                # Prior: log P(C_k)
                jll[:, i] = np.log(self.class_priors[i] + 1e-12)
                
                # Gaussian log-likelihood for each feature
                # -0.5 * log(2*pi*sigma^2) - (x - mu)^2 / (2*sigma^2)
                diff = X - self.theta[i]  # (n_samples, n_features)
                
                # Log of Gaussian PDF
                log_likelihood = -0.5 * np.log(2 * np.pi * self.sigma[i]) \
                                 - 0.5 * (diff ** 2) / self.sigma[i]
                
                # Sum over features (naive independence assumption)
                jll[:, i] += log_likelihood.sum(axis=1)
            
            return jll
        
        def predict(self, X: np.ndarray) -> np.ndarray:
            """
            Predict class labels.
            
            Parameters
            ----------
            X : np.ndarray of shape (n_samples, n_features)
            
            Returns
            -------
            predictions : np.ndarray of shape (n_samples,)
            """
            jll = self._joint_log_likelihood(X)
            return self.classes[np.argmax(jll, axis=1)]
        
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            """
            Predict class probabilities.
            
            Parameters
            ----------
            X : np.ndarray
            
            Returns
            -------
            proba : np.ndarray of shape (n_samples, n_classes)
            """
            jll = self._joint_log_likelihood(X)
            # Softmax of log-likelihoods
            max_ll = np.max(jll, axis=1, keepdims=True)
            exp_ll = np.exp(jll - max_ll)
            proba = exp_ll / np.sum(exp_ll, axis=1, keepdims=True)
            return proba


    # ─── Multinomial Naive Bayes ───────────────────────────────────────


    class MultinomialNB:
        """
        Multinomial Naive Bayes classifier.
        
        Suitable for discrete features (e.g., word counts for text).
        Features are assumed to be counts (non-negative integers).
        
        Parameters
        ----------
        alpha : float
            Laplace smoothing (additive) parameter. Prevents zero probabilities
            for unseen feature-class combinations.
        fit_prior : bool
            If True, learn class priors from data. Otherwise, assume uniform.
        """
        
        def __init__(self, alpha: float = 1.0, fit_prior: bool = True):
            self.alpha = alpha
            self.fit_prior = fit_prior
            
            self.classes: Optional[np.ndarray] = None
            self.class_log_prior: Optional[np.ndarray] = None
            self.feature_log_prob: Optional[np.ndarray] = None  # log P(x_i | C_k), shape (n_classes, n_features)
        
        def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialNB":
            """
            Estimate multinomial parameters for each class.
            
            Parameters
            ----------
            X : np.ndarray of shape (n_samples, n_features)
                Feature counts (non-negative integers).
            y : np.ndarray of shape (n_samples,)
            
            Returns
            -------
            self
            """
            self.classes = np.unique(y)
            n_classes = len(self.classes)
            n_features = X.shape[1]
            
            # Class priors
            if self.fit_prior:
                class_counts = np.array([np.sum(y == c) for c in self.classes])
                self.class_log_prior = np.log(class_counts / len(y) + 1e-12)
            else:
                self.class_log_prior = np.log(np.ones(n_classes) / n_classes)
            
            # Feature probabilities with Laplace smoothing
            self.feature_log_prob = np.zeros((n_classes, n_features))
            
            for i, c in enumerate(self.classes):
                X_c = X[y == c]  # all samples in class c
                
                # Sum counts for each feature
                feature_counts = X_c.sum(axis=0)  # (n_features,)
                
                # Laplace smoothing: add alpha to all counts
                smoothed_counts = feature_counts + self.alpha
                
                # Normalize: P(x_i | C_k) = (N_ik + alpha) / (N_k + alpha * n_features)
                total_count = smoothed_counts.sum()
                self.feature_log_prob[i] = np.log(smoothed_counts / total_count)
            
            return self
        
        def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
            """
            Compute log P(C_k) + sum_i x_i * log P(x_i | C_k).
            
            For multinomial, the likelihood is:
            P(x | C_k) ∝ prod_i P(x_i | C_k)^{x_i}
            So log P(x | C_k) = sum_i x_i * log P(x_i | C_k)
            """
            # X @ feature_log_prob.T: (n_samples, n_features) @ (n_features, n_classes) = (n_samples, n_classes)
            # This computes sum(x_i * log P(x_i | C_k))
            feature_likelihood = X @ self.feature_log_prob.T  # (n_samples, n_classes)
            
            # Add class prior
            return feature_likelihood + self.class_log_prior[np.newaxis, :]
        
        def predict(self, X: np.ndarray) -> np.ndarray:
            """Predict class labels."""
            jll = self._joint_log_likelihood(X)
            return self.classes[np.argmax(jll, axis=1)]
        
        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            """Predict class probabilities."""
            jll = self._joint_log_likelihood(X)
            max_ll = np.max(jll, axis=1, keepdims=True)
            exp_ll = np.exp(jll - max_ll)
            return exp_ll / np.sum(exp_ll, axis=1, keepdims=True)


    # ─── Text Classification Helper ───────────────────────────────────


    class TextPreprocessor:
        """
        Simple bag-of-words text preprocessor for MultinomialNB.
        
        Converts text documents into count vectors.
        
        Parameters
        ----------
        max_features : int
            Maximum vocabulary size.
        min_df : float
            Minimum document frequency (fraction) to include a word.
        """
        
        def __init__(self, max_features: int = 5000, min_df: float = 0.01):
            self.max_features = max_features
            self.min_df = min_df
            self.vocab: Dict[str, int] = {}
            self._fitted = False
        
        def _tokenize(self, text: str) -> List[str]:
            """Simple whitespace + lowercase tokenization."""
            import re
            return re.findall(r'\b\w+\b', text.lower())
        
        def fit(self, documents: List[str]) -> "TextPreprocessor":
            """Build vocabulary from document collection."""
            word_counts: Dict[str, int] = {}
            doc_counts: Dict[str, int] = {}
            
            for doc in documents:
                tokens = set(self._tokenize(doc))
                for token in tokens:
                    doc_counts[token] = doc_counts.get(token, 0) + 1
            
            n_docs = len(documents)
            min_docs = max(1, int(n_docs * self.min_df))
            
            # Filter by min_df
            filtered = {w: c for w, c in doc_counts.items() if c >= min_docs}
            
            # Sort by frequency, take top max_features
            sorted_words = sorted(filtered.items(), key=lambda x: -x[1])
            
            self.vocab = {
                word: i for i, (word, _) in enumerate(sorted_words[:self.max_features])
            }
            
            self._fitted = True
            return self
        
        def transform(self, documents: List[str]) -> np.ndarray:
            """Convert documents to count vectors."""
            if not self._fitted:
                raise RuntimeError("Must fit before transform")
            
            n_docs = len(documents)
            n_features = len(self.vocab)
            X = np.zeros((n_docs, n_features), dtype=np.int32)
            
            for i, doc in enumerate(documents):
                tokens = self._tokenize(doc)
                for token in tokens:
                    if token in self.vocab:
                        X[i, self.vocab[token]] += 1
            
            return X


    # ─── Tests ────────────────────────────────────────────────────────────


    def test_gaussian_naive_bayes():
        """GaussianNB should handle basic continuous classification."""
        np.random.seed(42)
        
        # Two well-separated Gaussians
        X = np.vstack([
            np.random.randn(50, 2) + np.array([2, 2]),
            np.random.randn(50, 2) - np.array([2, 2]),
        ])
        y = np.array([0] * 50 + [1] * 50)
        
        gnb = GaussianNB()
        gnb.fit(X, y)
        
        preds = gnb.predict(X)
        acc = np.mean(preds == y)
        
        assert acc > 0.9, f"Expected > 0.9 accuracy, got {acc:.3f}"
        print(f"PASS: GaussianNB basic (accuracy={acc:.3f})")


    def test_gaussian_proba_sums_to_one():
        """Probabilities should sum to 1 per sample."""
        np.random.seed(42)
        X = np.random.randn(20, 3)
        y = np.array([0] * 10 + [1] * 10)
        
        gnb = GaussianNB()
        gnb.fit(X, y)
        
        proba = gnb.predict_proba(np.random.randn(5, 3))
        sums = proba.sum(axis=1)
        
        np.testing.assert_allclose(sums, np.ones(5), atol=1e-10)
        print("PASS: GaussianNB probabilities sum to 1")


    def test_multinomial_naive_bayes():
        """MultinomialNB should work on synthetic count data."""
        np.random.seed(42)
        
        # Topic 0: words 0-4 are common; Topic 1: words 5-9 are common
        n_samples = 100
        n_features = 10
        
        X = np.zeros((n_samples, n_features), dtype=np.int32)
        y = np.array([0] * 50 + [1] * 50)
        
        for i in range(50):
            # Document on topic 0: mostly first 5 words
            for w in range(5):
                X[i, w] = np.random.poisson(3)
            for w in range(5, 10):
                X[i, w] = np.random.poisson(0.5)
        
        for i in range(50, 100):
            # Document on topic 1: mostly last 5 words
            for w in range(5):
                X[i, w] = np.random.poisson(0.5)
            for w in range(5, 10):
                X[i, w] = np.random.poisson(3)
        
        mnb = MultinomialNB(alpha=1.0)
        mnb.fit(X, y)
        
        preds = mnb.predict(X)
        acc = np.mean(preds == y)
        
        assert acc > 0.9, f"Expected > 0.9 accuracy, got {acc:.3f}"
        print(f"PASS: MultinomialNB basic (accuracy={acc:.3f})")


    def test_laplace_smoothing():
        """Laplace smoothing should handle unseen features."""
        np.random.seed(42)
        
        # Train on documents that only use half the vocabulary
        X_train = np.array([
            [3, 1, 0, 0],
            [2, 2, 0, 0],
            [0, 0, 1, 3],
            [0, 0, 2, 2],
        ], dtype=np.int32)
        y_train = np.array([0, 0, 1, 1])
        
        mnb = MultinomialNB(alpha=0.1)
        mnb.fit(X_train, y_train)
        
        # Test documents with ALL words (including unseen combinations)
        X_test = np.array([
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [0, 1, 1, 0],  # mixed — both classes
        ], dtype=np.int32)
        
        preds = mnb.predict(X_test)
        
        # Without smoothing, unseen (class, word) pairs would have prob=0
        # With smoothing, they get a small probability
        assert not np.isnan(preds).any()
        assert preds[0] == 0, "First test should be class 0"
        assert preds[1] == 1, "Second test should be class 1"
        
        print(f"PASS: Laplace smoothing (predictions={preds})")


    def test_no_smoothing_nan():
        """Without smoothing, zero counts should produce -inf log prob."""
        X_train = np.array([[1, 0], [0, 1]], dtype=np.int32)
        y_train = np.array([0, 1])
        
        mnb = MultinomialNB(alpha=0.0)
        mnb.fit(X_train, y_train)
        
        # Feature 1 in class 0 has never been seen; class 1 has never seen feature 0
        feature_log = mnb.feature_log_prob
        
        # alpha=0 → log(0/1) = -inf
        assert np.any(np.isinf(feature_log)), "Without smoothing, some log probs should be -inf"
        
        # With smoothing
        mnb2 = MultinomialNB(alpha=1.0)
        mnb2.fit(X_train, y_train)
        
        assert not np.any(np.isinf(mnb2.feature_log_prob)), "With smoothing, no -inf"
        
        print("PASS: no smoothing produces -inf, smoothing fixes it")


    def test_text_classification_pipeline():
        """End-to-end text classification with MultinomialNB."""
        documents = [
            "offer free money click here",
            "free money free offer",
            "limited time free offer",
            "meeting tomorrow at noon",
            "project deadline extended",
            "team standup at ten",
        ]
        labels = np.array([1, 1, 1, 0, 0, 0])  # 1 = spam, 0 = ham
        
        preprocessor = TextPreprocessor(max_features=100, min_df=0.0)
        preprocessor.fit(documents)
        X = preprocessor.transform(documents)
        
        mnb = MultinomialNB(alpha=1.0)
        mnb.fit(X, labels)
        
        # Test
        test_docs = [
            "click for free money",
            "team meeting agenda",
        ]
        X_test = preprocessor.transform(test_docs)
        preds = mnb.predict(X_test)
        
        assert preds[0] == 1, "Spammy doc should be classified as spam"
        assert preds[1] == 0, "Meeting doc should be classified as ham"
        
        print(f"PASS: text classification pipeline (predictions={preds})")


    if __name__ == "__main__":
        test_gaussian_naive_bayes()
        test_gaussian_proba_sums_to_one()
        test_multinomial_naive_bayes()
        test_laplace_smoothing()
        test_no_smoothing_nan()
        test_text_classification_pipeline()
        print("\nAll Naive Bayes tests passed!")
    ```

=== "Step-by-Step"

    ### 1. The Naive Assumption

    The key assumption is **conditional independence**: given the class, the features are independent:

    $$P(x_1, x_2 \mid C_k) = P(x_1 \mid C_k) \cdot P(x_2 \mid C_k)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Conditional independence is the trick that makes Naive Bayes tractable. Without it, you'd need a separate probability for every possible combination of feature values — for d binary features, that's 2^d entries per class, impossible to estimate. With the naive assumption P(x_1, x_2|C) = P(x_1|C) · P(x_2|C), you only need d individual estimates per class. Yes, real features are correlated (spammy words cluster together), but classification only needs to rank classes correctly — it doesn't need perfectly calibrated probabilities — so biased estimates that preserve the ranking still pick the right winner.

    This is almost always false in real data (words in a document are not independent). But it reduces the parameter estimation problem from exponential ($2^d - 1$ parameters for binary features) to linear ($d$ parameters per class), making Naive Bayes extremely fast and data-efficient.

    ### 2. Gaussian: Estimating Parameters

    For continuous features, we assume each $P(x_i \mid C_k)$ is Gaussian with parameters estimated from data:

    - $\mu_{ik} = \frac{1}{N_k} \sum_{x \in C_k} x_i$ (sample mean)
    - $\sigma_{ik}^2 = \frac{1}{N_k} \sum_{x \in C_k} (x_i - \mu_{ik})^2$ (sample variance)

    The log-likelihood is computed using the Gaussian PDF formula:

    ```python
    log_likelihood = -0.5 * log(2 * pi * sigma) - 0.5 * (x - mu)^2 / sigma
    ```

    ### 3. Multinomial: Counting with Smoothing

    For discrete count data (like word counts), we estimate:

    $$P(x_i \mid C_k) = \frac{N_{ik} + \alpha}{N_k + \alpha \cdot n_{\text{features}}}$$


    Where:
    - $N_{ik}$ = count of feature $i$ in documents of class $k$
    - $N_k$ = total count of all features in class $k$
    - $\alpha$ = Laplace smoothing parameter (typically 1.0)

    **Laplace smoothing** is critical: without it, any feature that never appeared in a class during training would make $P(x_i \mid C_k) = 0$, zeroing out the entire product. With smoothing, unseen features get a small probability proportional to $\alpha / (N_k + \alpha \cdot n)$.

    ### 4. Log-Space Computation

    The product $\prod_i P(x_i \mid C_k)$ involves multiplying many small probabilities, causing **floating-point underflow**. We work in log-space:

    $$\log P(C_k \mid x) \propto \log P(C_k) + \sum_i \log P(x_i \mid C_k)$$


    For multinomial NB, the feature term is weighted by counts:

    $$\log P(C_k \mid x) \propto \log P(C_k) + \sum_i x_i \cdot \log P(x_i \mid C_k)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The multinomial formula (N_ik + α) / (N_k + α·n) is a smoothed word frequency: how often word i appeared in class k documents, with a small bonus α so zero never happens. In log-space, each word's log-probability is weighted by its count x_i — a word appearing 5 times contributes 5× more than a word appearing once. The whole thing becomes a dot product between the count vector and the log-probability matrix, which is fast and vectorizable. Without smoothing, any word absent from a class sets that class's log-probability to −∞, and that class can never win regardless of every other evidence — one missing word kills the whole prediction.

    This is a dot product between the count vector and the log-probability vector — easily vectorized.

## Complexity Analysis

| Phase | Gaussian | Multinomial |
|-------|----------|-------------|
| Training (fit) | $O(n \cdot d)$ | $O(n \cdot d)$ |
| Prediction (one sample) | $O(d \cdot c)$ | $O(d \cdot c)$ |
| Prediction (all samples) | $O(m \cdot d \cdot c)$ | $O(m \cdot d \cdot c)$ |
| Memory | $O(c \cdot d)$ | $O(c \cdot d)$ |

Where $n$ = train size, $m$ = test size, $d$ = features, $c$ = classes.

Training is a **single pass** over the data ($O(n \cdot d)$) — no gradient descent, no iterations. This makes Naive Bayes ideal for large-scale problems where training speed matters.

## Advantages and Limitations

### Advantages

- **Extremely fast**: Single-pass training, fast prediction
- **Works well with high dimensions**: Text classification with 100K+ features
- **Handles missing data naturally**: Unseen features are smoothed, not broken
- **Well-calibrated probabilities** (especially with smoothing)
- **Incremental learning**: Easy to update with new data (just add to counts)

### Limitations

- **Naive assumption rarely holds**: Correlated features give biased estimates
- **Zero probability problem**: Requires smoothing (Laplace or Lidstone)
- **Sensitive to feature distribution**: Gaussian assumes normal; multinomial assumes counts
- **Not good for regression**: Can only do classification

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - The **naive assumption** simplifies $P(x_1, \ldots, x_n \mid C)$ to $\prod P(x_i \mid C)$
    - **Bayes' theorem** + the naive assumption = Naive Bayes
    - **Laplace smoothing** prevents zero probabilities for unseen features
    - **Log-space computation** avoids floating-point underflow
    - **Gaussian vs Multinomial**: continuous vs discrete features
    - Why it works despite the flawed assumption: classification only needs correct ranking, not correct probabilities

**Common question phrasings:**

- "Implement Naive Bayes from scratch."
- "What is the naive assumption and why is it needed?"
- "How does Laplace smoothing work and why is it necessary?"
- "Compare Gaussian and Multinomial Naive Bayes."
- "Why does Naive Bayes work well for text classification despite its flawed assumption?"

## Common Bugs Candidates Introduce

- **No log-space computation**: Multiplying 1000 probabilities each around 0.01 underflows to zero. Always use log-sum instead of product.
- **Zero variance in Gaussian**: If a feature has constant values in a class, variance is zero, causing division by zero. Add `var_smoothing`.
- **Ignoring Laplace smoothing**: Zero probabilities for unseen (feature, class) pairs kill the entire product. Always smooth.
- **Wrong normalization in multinomial**: The denominator should be $N_k + \alpha \cdot n$, not just $N_k$. Forgetting $n$ in the denominator under-smooths.
- **Treating continuous features as multinomial**: Word counts are multinomial. Pixel intensities (0–255) are not — use Gaussian or bin them.
- **Using 0/1 features without counts**: Binary presence/absence should use BernoulliNB, not MultinomialNB (which expects counts).

## Connections

- **Prerequisite:** [Logistic Regression](logistic-regression.md) — another linear classifier
- **Related:** [Decision Trees](decision-tree.md) — alternative for interpretable classification
- **Next:** [Neural Network](neural-network.md) — non-linear models without the naive assumption
- **Practical:** [scikit-learn Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html) — production implementations

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the &#39;naive&#39; assumption in Naive Bayes?", "options": ["Features are normally distributed", "Features are conditionally independent given the class label", "All classes have equal prior probability", "Features are independent of each other (unconditional)"], "correct": 1, "explanation": "The naive assumption is conditional independence: P(x₁, x₂, ..., xₙ | C) = ∏ P(xᵢ | C). It does NOT assume features are independent in general — only that they are independent within each class. This allows factoring the joint conditional probability into a product of per-feature probabilities, dramatically reducing the number of parameters."}, {"question": "Why is log-space computation necessary in Naive Bayes?", "options": ["It makes the math simpler", "It prevents floating-point underflow when multiplying many small probabilities together", "It eliminates the need for Laplace smoothing", "It speeds up training"], "correct": 1, "explanation": "The likelihood P(C) · ∏ P(xᵢ|C) involves multiplying many small probabilities (often hundreds or thousands). Each term is < 1, so the product quickly underflows to 0 in floating-point. Working in log-space: log P(C) + ∑ log P(xᵢ|C) converts the product to a sum, avoiding underflow. The class with the highest log-probability is selected — same as the highest product."}, {"question": "What problem does Laplace smoothing solve?", "options": ["Overfitting to training data", "The zero probability problem: if a feature never occurred in a class during training, its estimated probability is 0, which zeros out the entire product for that class", "Slow training speed", "High-dimensional sparse data"], "correct": 1, "explanation": "Without smoothing, P(xᵢ|Cₖ) = N_ik / N_k. If feature i never appeared in class k during training, N_ik = 0, making P(xᵢ|Cₖ) = 0. Since the likelihood is a product, any zero term makes the entire product zero — even if all other features strongly indicate class k. Laplace smoothing adds a small count α to each feature: (N_ik + α) / (N_k + α · n_features)."}, {"question": "When should you use Gaussian vs Multinomial Naive Bayes?", "options": ["Gaussian: continuous real-valued features (e.g., height, temperature). Multinomial: discrete count features (e.g., word frequencies).", "Multinomial: continuous features. Gaussian: count features.", "Gaussian is always better than Multinomial", "They are interchangeable"], "correct": 0, "explanation": "GaussianNB assumes each feature follows a normal distribution within each class — appropriate for real-valued features like temperature, pixel intensities, or sensor readings. MultinomialNB assumes features represent counts — most commonly word frequencies or term counts in text classification. Using the wrong variant (e.g., Multinomial on continuous values or Gaussian on counts) produces poor probability estimates."}, {"question": "Why does Naive Bayes often work well for text classification despite its flawed independence assumption?", "options": ["It uses deep learning", "Classification only needs correct ranking of classes, not correct probability estimates. Even biased estimates often rank classes correctly.", "Text data actually satisfies the independence assumption", "It has millions of parameters"], "correct": 1, "explanation": "The accuracy of classification depends on the argmax, not the actual probability values. Even when probability estimates are biased (because real words are correlated, not independent), the relative ranking of classes is often preserved. Additionally, for sparse high-dimensional data like text, the independence assumption&#39;s errors partially cancel out across many features."}]'></div>

## Sources

- [The Mathematics of Naive Bayes](https://nlp.stanford.edu/IR-book/html/htmledition/naive-bayes-text-classification-1.html)
- [scikit-learn Naive Bayes Documentation](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [Elements of Statistical Learning (Hastie et al.)](https://hastie.su.domains/ElemStatLearn/)

<div class="flashcard-deck" data-deck-id="naive-bayes" data-cards='[{"front": "What is the naive assumption in Naive Bayes?", "back": "Features are conditionally independent given the class: P(x₁...xₙ|C) = ∏ P(xᵢ|C)."}, {"front": "Why compute in log-space?", "back": "Prevents floating-point underflow when multiplying hundreds of small probabilities."}, {"front": "What does Laplace smoothing solve?", "back": "The zero-probability problem: unseen (feature, class) pairs would make the entire product zero. Smoothing adds α to all counts."}, {"front": "When to use Gaussian vs Multinomial NB?", "back": "Gaussian: continuous real-valued features. Multinomial: discrete count features (word frequencies)."}, {"front": "Why does Naive Bayes work despite the flawed assumption?", "back": "Classification only needs correct ordering of classes, not correct probabilities. Errors partially cancel across many features."}, {"front": "What is the training complexity of Naive Bayes?", "back": "O(n·d): a single pass over the data. No gradient descent or iteration needed."}]'></div>

