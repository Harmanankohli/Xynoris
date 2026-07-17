---
title: Data Valuation & Selection
tags:
  - ml-fundamentals
  - data-centric-ai
  - data-selection
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Data Valuation & Selection

## TL;DR

Not all training data is created equal. Data valuation quantifies each example's contribution to model performance using methods like Data Shapley, influence functions, and practical proxies (loss-based, confidence-based). Data selection for training covers curriculum learning (easy→hard), deduplication (MinHash, embedding clustering), quality filtering (perplexity, classifier-based), and domain mixing. For LLM pre-training, frontier labs follow: dedup → quality filter → domain balance → decontaminate.

???+ eli5 "🧸 Explain Like I'm 5"
    Not every study flashcard is equally useful. Some teach you a rule you didn't know; some repeat what you already know perfectly; some have wrong answers that confuse you. Data valuation figures out which flashcards actually make you smarter and which waste your time. Data selection then picks the best deck before you even start studying — so you spend your limited study time on the cards that matter most.

---

## Intuition

Imagine you have 100 ingredients but only room for 50 in your recipe. Which 50 do you keep? Data valuation answers this question: which data points contribute most to the final dish (model performance)? Some ingredients are essential (high-value examples), some are neutral (redundant), and some are harmful (mislabeled or out-of-distribution).

---

## How It Works

### Data Valuation Methods

**Leave-one-out influence:** Retrain without each example and measure the impact on performance. Conceptually simple but O(n) training runs — impractical for large datasets.

**Data Shapley:** Game-theoretic approach that fairly attributes value to each example based on its marginal contribution across all possible subsets.

```python
def knn_shapley(X_train: np.ndarray, y_train: np.ndarray,
                X_test: np.ndarray, y_test: np.ndarray,
                k: int = 5) -> np.ndarray:
    """KNN-Shapley: efficient approximation of Data Shapley."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import accuracy_score

    n_train = len(X_train)
    shapley_values = np.zeros(n_train)

    for i in range(n_test):
        # Find k nearest training examples
        distances = np.linalg.norm(X_train - X_test[i], axis=1)
        nearest_indices = np.argsort(distances)[:k]

        # Assign Shapley values based on contribution
        for rank, idx in enumerate(nearest_indices):
            # Contribution decreases with distance rank
            contribution = (1.0 / (rank + 1)) * (
                y_train[idx] == y_test[i]
            )
            shapley_values[idx] += contribution / n_test

    return shapley_values
```

**Influence functions:** Gradient-based approximation of how removing a training example affects model predictions. Computes $\frac{\partial \theta}{\partial z_i}$ without retraining.

**Practical proxies:**
- **Loss-based**: Examples with high loss contribute more to learning (curriculum: start with low-loss, progress to high-loss)
- **Confidence-based**: Examples where the model is uncertain are most informative
- **Embedding diversity**: Examples that are far from existing examples in embedding space add coverage

### Data Selection for Training

**Curriculum learning:** Order training data from easy to hard for faster convergence.

```python
def curriculum_order(model, X_train, y_train) -> list[int]:
    """Order training examples by difficulty (loss)."""
    losses = []
    for i, (x, y) in enumerate(zip(X_train, y_train)):
        loss = model.compute_loss(x, y)
        losses.append((loss, i))

    # Sort by loss: easy (low loss) first
    losses.sort()
    return [idx for _, idx in losses]
```

**Deduplication:**

```python
from datasketch import MinHash, MinHashLSH

def deduplicate_documents(documents: list[str],
                          threshold: float = 0.8) -> list[int]:
    """Remove near-duplicate documents using MinHash LSH."""
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    unique_indices = []

    for i, doc in enumerate(documents):
        # Create MinHash for document
        m = MinHash(num_perm=128)
        for word in doc.split():
            m.update(word.encode("utf-8"))

        # Check if similar document exists
        result = lsh.query(m)
        if not result:
            lsh.insert(f"doc_{i}", m)
            unique_indices.append(i)

    return unique_indices
```

**Quality filtering:**

| Method | Approach | Used By |
|---|---|---|
| Perplexity-based | Remove high-perplexity (low quality) text | GPT-3, Llama |
| Classifier-based | Train quality classifier on high-quality examples | GPT-4, Chinchilla |
| Rule-based | Length, language, content filters | Common baseline |
| Heuristic | Symbol/word ratios, repetition detection | C4, The Pile |

**Domain mixing:**

```python
def temperature_sample_domains(domain_datasets: dict,
                               temperature: float = 0.7) -> list:
    """Sample from domains with temperature-controlled weighting."""
    # Higher temperature = more uniform sampling
    # Lower temperature = more proportional to size
    domain_sizes = {d: len(data) for d, data in domain_datasets.items()}
    total = sum(domain_sizes.values())

    # Compute weights with temperature
    weights = {}
    for domain, size in domain_sizes.items():
        weight = (size / total) ** (1 / temperature)
        weights[domain] = weight

    # Normalize
    total_weight = sum(weights.values())
    weights = {d: w / total_weight for d, w in weights.items()}

    return weights
```

### Application to LLM Pre-training

How frontier labs select training data:

1. **Deduplication**: Remove exact and near-duplicates (MinHash, embedding clustering)
2. **Quality filtering**: Perplexity-based and classifier-based filtering
3. **Domain balancing**: Proportional or temperature-sampled domain mixing
4. **Decontamination**: Remove benchmark test sets from training data

---

## Interview Angle

**Common question phrasings:**

- "You can only label 10K examples out of 1M unlabeled — how do you choose?"
- "How do frontier labs select pre-training data?"
- "Is more data always better?"
- "How would you deduplicate a 10B token training corpus?"
- "What's curriculum learning and when does it help?"

---

## Common Mistakes

- **More data ≠ better data**: Redundant, noisy, or mislabeled data hurts performance.
- **No deduplication**: Duplicate examples are wasted compute and can cause memorization.
- **Ignoring domain balance**: Over-representing one domain hurts performance on others.
- **Not decontaminating**: Training on benchmark test sets inflates evaluation metrics.

---

## Connections

- **[Data-Centric AI Overview](index.md)**: Parent section with methodology framework
- **[Data Quality Methodology](data-quality-methodology.md)**: Systematic quality improvement
- **[Error Taxonomy & Debugging](error-taxonomy-debugging.md)**: Finding what needs improvement
- **[Pre-training Data Curation](../../genai/pretraining/data-curation.md)**: LLM data selection practices
- **[Active Learning](../../ml-fundamentals/active-learning-weak-supervision.md)**: Selecting high-value samples

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is Data Shapley and why is it useful for data valuation?", "options": ["A data compression algorithm", "A game-theoretic method that fairly attributes each training example&#39;s contribution to model performance based on marginal contributions across subsets", "A way to store data efficiently", "A method for generating synthetic data"], "correct": 1, "explanation": "Data Shapley applies cooperative game theory to fairly distribute credit for model performance across training examples. Each example&#39;s value is its average marginal contribution across all possible subsets. This identifies which examples help, hurt, or are redundant."}, {"question": "Why do frontier labs use temperature-controlled domain mixing for pre-training?", "options": ["To reduce training time", "To balance domain representation — higher temperature samples more uniformly across domains, lower temperature is proportional to domain size", "To increase model size", "To improve inference speed"], "correct": 1, "explanation": "Temperature controls the sampling distribution across domains. Temperature=1.0 samples proportional to domain size (large domains dominate). Higher temperature flattens the distribution (more uniform). Lower temperature concentrates on larger domains. This allows balancing representation without losing diversity."}]'</div>

<div class="flashcard-deck" data-deck-id="data-valuation-selection" data-cards='[
  {"front": "What is Data Shapley and what does it measure?", "back": "Data Shapley is a game-theoretic method that fairly attributes each training example contribution to model performance based on marginal contributions across all possible subsets. It identifies which examples help, hurt, or are redundant."},
  {"front": "What are practical proxies for data valuation?", "back": "Loss-based valuation (examples with high loss contribute more), confidence-based valuation (examples where the model is uncertain are most informative), and embedding diversity (examples far from existing ones add coverage)."},
  {"front": "What is curriculum learning?", "back": "Curriculum learning orders training data from easy to hard for faster convergence. The model starts with low-loss examples and progresses to high-loss examples, mimicking how humans learn from simple concepts to complex ones."},
  {"front": "How do frontier labs select pre-training data?", "back": "The pipeline is deduplication (remove exact and near-duplicates), quality filtering (perplexity-based and classifier-based), domain balancing (proportional or temperature-sampled mixing), and decontamination (remove benchmark test sets)."},
  {"front": "Why must training data be deduplicated?", "back": "Duplicate examples waste compute and can cause memorization rather than generalization. Near-duplicates also bias the model toward overrepresented patterns. MinHash LSH and embedding clustering are common deduplication methods."},
  {"front": "What is temperature-controlled domain mixing?", "back": "Temperature controls how uniformly data is sampled across domains. Temperature of 1.0 samples proportional to domain size. Higher temperature flattens the distribution for more uniform sampling. Lower temperature concentrates on larger domains."},
  {"front": "What is the difference between leave-one-out influence and influence functions?", "back": "Leave-one-out influence retrains the model without each example, requiring O(n) training runs. Influence functions approximate the effect using gradients without retraining, making them practical for large datasets."}
]'></div>

