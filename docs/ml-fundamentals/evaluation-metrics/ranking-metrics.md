# Ranking Metrics

## TL;DR

Ranking metrics evaluate how well a model orders items by relevance — critical for search engines, recommendation systems, and ad placement. NDCG normalizes the gain from relevant items by their position, rewarding models that place the most relevant items first. MAP averages precision across all relevant documents, and MRR measures how quickly the first relevant result appears.

## Intuition

When you search on Google, you don't just care whether relevant results exist somewhere in the list — you care that the best result is at the top. A search engine that returns the perfect answer at position 100 is almost as useless as one that doesn't return it at all. Ranking metrics capture this positional sensitivity. **NDCG** asks: "How much useful information did the user see in the top-k results, weighted by position?" **MAP** asks: "On average, how precise were the results when you look at every position where a relevant document appears?" **MRR** asks: "How far down the list did the user have to scroll before finding the first good result?"

## How It Works

### Discounted Cumulative Gain (DCG)

DCG measures the total gain (relevance) accumulated in the top-k positions, with a logarithmic discount so that items further down contribute less. The intuition: position 1 is prime real estate, position 2 is slightly worse, and the value diminishes as you go deeper.

For a ranked list of $k$ items with relevance scores $r_i$:

$$\text{DCG@k} = \sum_{i=1}^{k} \frac{r_i}{\log_2(i + 1)}$$

The denominator $\log_2(i+1)$ is the "discount" — it grows slowly, so the first few positions matter much more than later ones.

### Normalized DCG (NDCG)

The problem with DCG: its absolute value depends on the number of relevant documents and their relevance scores, making it incomparable across queries. NDCG fixes this by dividing by the **ideal DCG (IDCG)** — the DCG achieved by the perfect ranking (all relevant items at the top, sorted by relevance).

$$\text{NDCG@k} = \frac{\text{DCG@k}}{\text{IDCG@k}}$$

NDCG ranges from 0 to 1. A perfect ranking scores 1.0. This normalization lets you average NDCG across queries with different numbers of relevant documents.

NDCG supports graded relevance (e.g., "highly relevant," "somewhat relevant," "not relevant") — not just binary. This makes it the standard for web search evaluation, where results have varying degrees of usefulness.

### Mean Average Precision (MAP)

MAP is built from two simpler concepts:

**Average Precision (AP)** for a single query: at each position $i$ where a relevant document appears, compute the precision at that position ($P@i$), then average those precision values.

$$\text{AP} = \frac{1}{|\text{relevant docs}|} \sum_{k=1}^{n} P(k) \cdot \text{rel}(k)$$

where $\text{rel}(k)$ is 1 if the document at position $k$ is relevant and 0 otherwise, and $P(k)$ is precision at rank $k$.

**MAP** is the mean of AP scores across all queries:

$$\text{MAP} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \text{AP}(q)$$

MAP uses binary relevance (relevant or not) and doesn't apply a position discount beyond what precision-at-k inherently provides. It's standard in information retrieval benchmarks like TREC.

### Mean Reciprocal Rank (MRR)

MRR cares about only one thing: the position of the **first** relevant result. For each query, take the reciprocal of the rank of the first relevant document. Then average across queries.

$$\text{MRR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{1}{\text{rank}_q}$$

where $\text{rank}_q$ is the position of the first relevant result for query $q$.

MRR is ideal when there's exactly one correct answer (e.g., question answering, navigational search) and you care about how fast the user finds it.

### When to Use What

- **NDCG@k**: web search, recommendation systems, any setting with graded relevance and positional importance. The most common ranking metric in industry.
- **MAP**: information retrieval with binary relevance. Standard in academic IR benchmarks (TREC).
- **MRR**: question answering, conversational search, or any task where one correct answer exists and position matters for user experience.
- **Precision@k / Recall@k**: simple baselines when you need a quick evaluation without positional weighting.

## Key Equations

**Discounted Cumulative Gain (DCG@k)**

$$\text{DCG@k} = \sum_{i=1}^{k} \frac{r_i}{\log_2(i + 1)}$$

where $r_i$ is the relevance score of the item at position $i$.

**Ideal DCG (IDCG@k)**

$$\text{IDCG@k} = \sum_{i=1}^{k} \frac{r_i^*}{\log_2(i + 1)}$$

where $r_i^*$ is the relevance score in the ideal (perfect) ranking.

**Normalized DCG (NDCG@k)**

$$\text{NDCG@k} = \frac{\text{DCG@k}}{\text{IDCG@k}}$$

**Average Precision (AP)**

$$\text{AP} = \frac{1}{R} \sum_{k=1}^{n} P(k) \cdot \text{rel}(k)$$

where $R$ is the total number of relevant documents, $P(k)$ is precision at rank $k$, and $\text{rel}(k) \in \{0, 1\}$.

**Mean Average Precision (MAP)**

$$\text{MAP} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \text{AP}(q)$$

**Mean Reciprocal Rank (MRR)**

$$\text{MRR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{1}{\text{rank}_q}$$

**Precision@k**

$$P@k = \frac{\text{number of relevant docs in top } k}{k}$$

## Code Implementation

### Scikit-Learn

```python
import numpy as np

# scikit-learn doesn't have built-in ranking metrics,
# but it provides label_ranking_average_precision_score
# and ndcg_score in sklearn.metrics

from sklearn.metrics import ndcg_score, label_ranking_average_precision_score

# NDCG: each row is a query, columns are documents
# relevance_true: ground truth relevance scores
# relevance_pred: predicted scores
relevance_true = np.array([[3, 2, 1, 0, 0]])
relevance_pred = np.array([[0.9, 0.95, 0.8, 0.3, 0.1]])

print(f"NDCG@5: {ndcg_score(relevance_true, relevance_pred, k=5):.4f}")
```

### From Scratch

```python
import numpy as np

def dcg(relevance_scores, k=None):
    """Compute DCG@k for a single ranked list."""
    if k is not None:
        relevance_scores = relevance_scores[:k]
    return np.sum(relevance_scores / np.log2(np.arange(2, len(relevance_scores) + 2)))

def ndcg(relevance_scores, k=None):
    """Compute NDCG@k for a single query."""
    k = k or len(relevance_scores)
    dcg_val = dcg(relevance_scores, k)
    # Ideal ranking: sort by relevance descending
    ideal = np.sort(relevance_scores)[::-1]
    idcg_val = dcg(ideal, k)
    return dcg_val / idcg_val if idcg_val > 0 else 0.0

def average_precision(y_true_relevance, k=None):
    """
    Compute Average Precision for a single query.
    y_true_relevance: array where 1 = relevant, 0 = not relevant,
    ordered by the model's predicted ranking.
    """
    y_true_relevance = np.asarray(y_true_relevance)
    if k is not None:
        y_true_relevance = y_true_relevance[:k]
    n_relevant = np.sum(y_true_relevance)
    if n_relevant == 0:
        return 0.0
    precisions = []
    for i in range(len(y_true_relevance)):
        if y_true_relevance[i] == 1:
            precisions.append(np.sum(y_true_relevance[:i + 1]) / (i + 1))
    return np.mean(precisions) if precisions else 0.0

def mean_reciprocal_rank(lists_of_relevance):
    """
    Compute MRR across multiple queries.
    Each element in lists_of_relevance is an array of binary relevance
    (1 = relevant, 0 = not) in the model's predicted order.
    """
    reciprocal_ranks = []
    for relevance in lists_of_relevance:
        relevance = np.asarray(relevance)
        first_relevant = np.where(relevance == 1)[0]
        if len(first_relevant) > 0:
            reciprocal_ranks.append(1.0 / (first_relevant[0] + 1))
        else:
            reciprocal_ranks.append(0.0)
    return np.mean(reciprocal_ranks)
```

## Interview Angle

Interviewers probe ranking metrics in these contexts:

1. **Search/recommendation systems.** "You're building a recommendation system for Netflix. What metric would you optimize?" The answer depends on whether you care about the top-1 result (MRR), the top-k results (NDCG@k), or overall ranking quality (MAP).

2. **Position sensitivity.** "Why does NDCG use a logarithmic discount instead of a linear one?" A linear discount would still overvalue deep positions; the log discount better matches real user behavior (most people only look at the first few results).

3. **Graded vs. binary relevance.** "When would you use NDCG instead of MAP?" NDCG handles graded relevance (5-star ratings, multi-level judgments); MAP requires binary relevance.

4. **Offline vs. online metrics.** "You improved NDCG offline but user engagement didn't change — why?" Offline metrics don't capture diversity, novelty, or user fatigue. This bridges to A/B testing.

**What interviewers look for**: Understanding that ranking is fundamentally different from classification — the relative order matters, not the absolute scores.

## Common Follow-Up Questions

- "Why use a logarithmic discount in DCG instead of a linear or exponential one?"
- "How do you handle queries with no relevant documents in MAP or MRR?"
- "What's the difference between NDCG@1, NDCG@5, and NDCG@10 — when do you choose each?"
- "How would you evaluate a recommendation system that returns a ranked list of 50 items?"
- "Can two models have the same NDCG@5 but different user experiences?"
- "How does listwise learning-to-rank (e.g., LambdaMART) optimize NDCG directly?"

## Common Mistakes & Misconceptions

- **Confusing NDCG with DCG.** DCG is not comparable across queries; always normalize to NDCG.
- **Using MAP with graded relevance.** MAP is defined for binary relevance. If you have graded relevance, use NDCG.
- **Forgetting that MRR only considers the first relevant result.** MRR ignores everything after position 1 of the first relevant result. If the second relevant result matters, MRR is the wrong metric.
- **Averaging NDCG incorrectly across queries.** NDCG@k is computed per query, then averaged. Don't concatenate all results and compute a single NDCG.
- **Ignoring the "at k" part.** NDCG@5 and NDCG@10 can tell very different stories. A model might nail the top 5 but fail at top 10.

## Connections

- [Classification Metrics](classification-metrics.md) — ranking metrics reduce to classification metrics (precision, recall) when k=1 and relevance is binary
- [Calibration](calibration.md) — a well-calibrated model produces better ranking scores, even if ranking metrics don't directly measure calibration
- [Regression Metrics](regression-metrics.md) — when the goal is predicting a relevance score rather than ordering items
