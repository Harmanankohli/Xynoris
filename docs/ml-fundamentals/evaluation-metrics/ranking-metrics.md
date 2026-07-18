---
title: Ranking Metrics
tags:
  - ml-fundamentals
  - evaluation-metrics
  - ranking
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Ranking Metrics

## TL;DR

Ranking metrics answer a different question than classification metrics: not "was this prediction right?" but "did we put the best stuff first?" NDCG normalizes gains by position, rewarding models that surface relevant items early. MAP averages precision across all relevant documents. MRR measures how quickly the first relevant result appears. These metrics matter most for search, recommendation, and ad placement systems.

## Intuition

When you search on Google, you don't just care whether relevant results exist somewhere in the list — you care that the best result is at the top. A search engine that returns the perfect answer at position 100 is almost as useless as one that doesn't return it at all. Ranking metrics capture this positional sensitivity. **NDCG** asks: "How much useful information did the user see in the top-k results, weighted by position?" **MAP** asks: "On average, how precise were the results when you look at every position where a relevant document appears?" **MRR** asks: "How far down the list did the user have to scroll before finding the first good result?"

## How It Works

### Discounted Cumulative Gain (DCG)

DCG measures the total gain (relevance) accumulated in the top-k positions, with a logarithmic discount so that items further down contribute less. The intuition: position 1 is prime real estate, position 2 is slightly worse, and the value diminishes as you go deeper.

For a ranked list of $k$ items with relevance scores $r_i$:

$$\text{DCG@k} = \sum_{i=1}^{k} \frac{r_i}{\log_2(i + 1)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The core idea is to reward showing the most useful items at the top. Think of a bookshelf where the best books sit at eye level and the weaker ones go on the bottom. **DCG** sums the relevance **rᵢ** of each item in a ranked list, but divides each by **log₂(i + 1)** — the position discount — so position 1 keeps its full score while position 10 is slashed heavily. The result is one score that rewards putting the most valuable items where people actually look.

### Normalized DCG (NDCG)

The problem with DCG: its absolute value depends on the number of relevant documents and their relevance scores, making it incomparable across queries. NDCG fixes this by dividing by the **ideal DCG (IDCG)** — the DCG achieved by the perfect ranking (all relevant items at the top, sorted by relevance).

$$\text{NDCG@k} = \frac{\text{DCG@k}}{\text{IDCG@k}}$$

<!-- eli5-skip: explained in prose above -->

NDCG ranges from 0 to 1. A perfect ranking scores 1.0. This normalization lets you average NDCG across queries with different numbers of relevant documents.

???+ eli5 "🧸 Explain Like I'm 5"
    The point of NDCG is to make ranking quality comparable across different searches. A search engine's **DCG@k** measures quality by summing each result's relevance **rᵢ** divided by a position discount **log₂(i + 1)**, so great results at the top count far more than great results buried at the bottom. But raw DCG depends on how many relevant docs exist, so two queries can't be compared directly. Divide by **IDCG@k** — the best possible DCG with every relevant item on top — and you get **NDCG@k**, a 0-to-1 score that acts like a percentage of perfection; 1.0 means you nailed the ideal ordering.

NDCG supports graded relevance (e.g., "highly relevant," "somewhat relevant," "not relevant") — not just binary. This makes it the standard for web search evaluation, where results have varying degrees of usefulness.

### Mean Average Precision (MAP)

MAP is built from two simpler concepts:

**Average Precision (AP)** for a single query: at each position $i$ where a relevant document appears, compute the precision at that position ($P@i$), then average those precision values.

$$\text{AP} = \frac{1}{|\text{relevant docs}|} \sum_{k=1}^{n} P(k) \cdot \text{rel}(k)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **rel(k)** fires only when position **k** holds a relevant document — so the sum only accumulates at those positions. At each such position, **P(k)** is the fraction of the top-k results that are relevant — it's high when relevant docs cluster near the top and low when they're scattered deep. Averaging these **P(k)** values over all **|relevant docs|** gives AP: a system that surfaces all relevant docs in the top positions scores near 1; one that buries them scores near 0.

where $\text{rel}(k)$ is 1 if the document at position $k$ is relevant and 0 otherwise, and $P(k)$ is precision at rank $k$.

**MAP** is the mean of AP scores across all queries:

$$\text{MAP} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \text{AP}(q)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **AP(q)** is the average precision for query **q**. **MAP** simply averages **AP(q)** over all **|Q|** queries in the test set, giving one number for system-level performance. A system that consistently finds relevant documents early across all queries earns high **MAP**; sporadic performance on individual queries pulls the average down.

MAP uses binary relevance (relevant or not) and doesn't apply a position discount beyond what precision-at-k inherently provides. It's standard in information retrieval benchmarks like TREC.

### Mean Reciprocal Rank (MRR)

MRR cares about only one thing: the position of the **first** relevant result. For each query, take the reciprocal of the rank of the first relevant document. Then average across queries.

$$\text{MRR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{1}{\text{rank}_q}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    For each query **q**, **rank_q** is the position of the first relevant result. Its reciprocal **1/rank_q** is 1.0 if found first, 0.5 if second, 0.2 if fifth. Summing and dividing by **|Q|** gives the average. MRR cares about exactly one thing: how quickly the first correct answer appears. If the first relevant result never appears in the ranking, that query contributes 0 to MRR.

where $\text{rank}_q$ is the position of the first relevant result for query $q$.

MRR is ideal when there's exactly one correct answer (e.g., question answering, navigational search) and you care about how fast the user finds it.

### When to Use What

- **NDCG@k**: web search, recommendation systems, any setting with graded relevance and positional importance. The most common ranking metric in industry.
- **MAP**: information retrieval with binary relevance. Standard in academic IR benchmarks (TREC).
- **MRR**: question answering, conversational search, or any task where one correct answer exists and position matters for user experience.
- **Precision@k / Recall@k**: simple baselines when you need a quick evaluation without positional weighting.

## Math & Code

=== "Math"

    **Discounted Cumulative Gain (DCG@k)**

    $$\text{DCG@k} = \sum_{i=1}^{k} \frac{r_i}{\log_2(i + 1)}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **rᵢ** is the relevance of the item at position **i** (e.g., 0 = irrelevant, 1 = somewhat, 2 = highly). Dividing by **log₂(i + 1)** applies a position discount: position 1 keeps full relevance, position 2 is divided by log₂(3) ≈ 1.58, position 10 by log₂(11) ≈ 3.46. Adding up all discounted relevances gives DCG@k — a single number where a highly relevant result at position 1 contributes far more than the same result at position 10.

    where $r_i$ is the relevance score of the item at position $i$.

    **Ideal DCG (IDCG@k)**

    $$\text{IDCG@k} = \sum_{i=1}^{k} \frac{r_i^*}{\log_2(i + 1)}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **IDCG@k** is DCG@k computed on the best possible ranking — all relevant items sorted from highest **rᵢ*** to lowest and placed at the top **k** positions. It serves as the denominator when computing NDCG: it's the ceiling your actual ranking can never exceed. Two queries with different numbers of relevant documents produce very different IDCG values, which is exactly why NDCG (which divides by IDCG) is comparable across queries.

    where $r_i^*$ is the relevance score in the ideal (perfect) ranking.

    **Normalized DCG (NDCG@k)**

    $$\text{NDCG@k} = \frac{\text{DCG@k}}{\text{IDCG@k}}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **DCG@k** measures quality of your actual ranking; **IDCG@k** is the quality of the perfect ranking. Their ratio **NDCG@k** is your score as a fraction of the best achievable — 1.0 means you achieved the ideal ordering, 0 means your top-k contains nothing relevant. Because both numerator and denominator use the same discount formula, the normalization cancels out query-level differences, making NDCG comparable across queries with wildly different numbers of relevant results.

    **Average Precision (AP)**

    $$\text{AP} = \frac{1}{R} \sum_{k=1}^{n} P(k) \cdot \text{rel}(k)$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **rel(k) ∈ {0, 1}** is 1 only at positions where a relevant document appears — so this sum only fires at relevant positions. At each such position **k**, **P(k)** is precision at that rank (how many of the top-k results are relevant). Averaging those precision snapshots over all **R** relevant documents rewards ranking systems that put all relevant documents near the top: finding them early gives high **P(k)** values at every trigger point.

    where $R$ is the total number of relevant documents, $P(k)$ is precision at rank $k$, and $\text{rel}(k) \in \{0, 1\}$.

    **Mean Average Precision (MAP)**

    $$\text{MAP} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \text{AP}(q)$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **AP(q)** is the average precision for a single query **q** (described above). **MAP** simply averages **AP** over all **|Q|** queries in the evaluation set. This collapses performance across a whole test suite into one number. A system that consistently surfaces relevant documents early across all queries will have high **MAP**; a system that does well on some queries but fails badly on others will be penalized.

    **Mean Reciprocal Rank (MRR)**

    $$\text{MRR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{1}{\text{rank}_q}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        For each query **q**, **rank_q** is the position of the first relevant result. Its reciprocal **1/rank_q** is the reward: position 1 → 1.0, position 2 → 0.5, position 5 → 0.2. Averaging over **|Q|** queries gives MRR. MRR ignores everything after the first relevant hit — it only cares how fast you find *something* useful. This makes it ideal for question answering or navigational search where one correct answer exists.

    **Precision@k**

    $$P@k = \frac{\text{number of relevant docs in top } k}{k}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **P@k** counts how many of the top-**k** returned items are relevant, then divides by **k**. If 3 of the top 5 results are relevant, P@5 = 0.6. Simple and intuitive — but it ignores position within the top-k (a relevant item at rank 1 and rank 5 contribute equally) and doesn't penalize systems that retrieve many relevant documents below rank **k**.

    These metrics form the standard toolkit for evaluating ranked results.

=== "Code"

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

## Where to go next

- Continue your journey with [Learning to Rank](../../ml-system-design/search-and-ranking/learning-to-rank.md)
- Explore [Search Relevance Evaluation](../../ml-system-design/search-and-ranking/search-relevance-evaluation.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does NDCG normalize DCG by dividing by the ideal DCG (IDCG)?", "options": ["To make the metric always equal 1.0", "To make it comparable across queries with different numbers of relevant documents", "To penalize models that return too many results", "To convert the metric to a percentage"], "correct": 1, "explanation": "Raw DCG values depend on the number of relevant documents and their relevance scores, making them incomparable across queries. Dividing by IDCG (the best possible DCG) normalizes the score to [0,1], allowing meaningful averaging across queries with varying numbers of relevant items."}, {"question": "In which scenario is MRR the most appropriate ranking metric?", "options": ["Web search with graded relevance judgments", "A recommendation system returning 50 items", "Question answering where exactly one correct answer exists", "A document retrieval system evaluated at TREC"], "correct": 2, "explanation": "MRR measures how quickly the first relevant result appears, making it ideal when there is exactly one correct answer (e.g., question answering, navigational search). It only considers the position of the first relevant result, ignoring everything else."}, {"question": "What is the key difference between NDCG and MAP in terms of relevance handling?", "options": ["NDCG uses binary relevance; MAP uses graded relevance", "NDCG uses graded relevance; MAP uses binary relevance", "Both use binary relevance but NDCG applies a stronger position discount", "Both use graded relevance but MAP normalizes differently"], "correct": 1, "explanation": "NDCG supports graded relevance (e.g., highly relevant, somewhat relevant, not relevant), making it suitable for web search where results have varying usefulness. MAP is defined for binary relevance (relevant or not), which is standard in academic IR benchmarks like TREC."}, {"question": "Why does DCG use a logarithmic discount rather than a linear one for position weighting?", "options": ["Logarithmic is faster to compute than linear", "A linear discount would still overvalue deep positions relative to real user behavior", "Logarithmic guarantees the metric stays in [0,1]", "Linear discounts cause division-by-zero errors at position 1"], "correct": 1, "explanation": "Most users only look at the first few results, so the value of positions drops off rapidly. A linear discount still gives too much weight to deep positions. The logarithmic discount better matches real user attention patterns, where the difference between position 1 and 2 matters far more than between position 99 and 100."}, {"question": "What is a common mistake when averaging NDCG scores across multiple queries?", "options": ["Using NDCG@10 instead of NDCG@5", "Concatenating all results into a single ranked list and computing one NDCG", "Normalizing by the number of relevant documents before averaging", "Computing NDCG separately per query and then taking the mean"], "correct": 1, "explanation": "NDCG@k must be computed per query first, then averaged. Concatenating all results across queries and computing a single NDCG is incorrect because it mixes results from different queries, each with different numbers of relevant documents and relevance distributions."}]'></div>

<div class="flashcard-deck" data-deck-id="ranking-metrics" data-cards='[{"front": "What distinguishes ranking metrics from classification metrics?", "back": "Ranking metrics ask not whether a prediction was correct but whether the best results appear first. They measure positional quality for search, recommendation, and ad placement systems."}, {"front": "Why does NDCG normalize DCG by dividing by ideal DCG?", "back": "Raw DCG depends on the number of relevant documents and their scores, making it incomparable across queries. Normalizing by IDCG produces a 0-to-1 score comparable across queries."}, {"front": "In what scenario is MRR the most appropriate ranking metric?", "back": "MRR is ideal when exactly one correct answer exists, such as question answering or navigational search. It measures how quickly the first relevant result appears."}, {"front": "What is the key difference between NDCG and MAP in handling relevance?", "back": "NDCG supports graded relevance like highly relevant or somewhat relevant, while MAP requires binary relevance. This makes NDCG the standard for web search evaluation."}, {"front": "Why does DCG use a logarithmic discount for position weighting?", "back": "The logarithmic discount better matches real user behavior where most people only look at the first few results. A linear discount would still overvalue deep positions."}, {"front": "What is a common mistake when using MRR?", "back": "Forgetting that MRR only considers the first relevant result. If the second relevant result matters or multiple answers are useful, MRR is the wrong metric to use."}]'></div>


