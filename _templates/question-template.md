---
title: "Question Text Short Form"
tags:
  - topic
  - "difficulty: medium"
  - "type: conceptual"
  - "companies: google, meta"
---

# [Full Question Text]

!!! info "Metadata"
    **Difficulty:** ⭐⭐⭐ | **Type:** Conceptual | **Time:** 10 min | **Asked at:** Google, Meta

## Hint

??? tip "Click for hint"
    You're overfitting to your training data — high variance, low bias. The fix isn't more data; it's regularization. Think about how L2 penalties reshape the loss landscape. What happens to the weights?

## Solution

### Approach

1. **Step 1:** Frame the constraint. You're building a real-time system with a 100ms latency budget. That rules out deep ensembles from the start.
2. **Step 2:** Match the model to the data regime. Cold-start users have no history — collaborative filtering won't work for them. Content-based filtering fills the gap.
3. **Step 3:** Weigh the trade-off. A two-tier approach (content-based for new users, collaborative for active ones) maximizes coverage without blowing the latency budget.

### Answer

A real-time recommender faces a fundamental reliability-latency trade-off. You can serve predictions fast with a simple model, or you can invest compute for better accuracy — but not both simultaneously for every user.

The solution is a tiered architecture. Route cold-start users through a lightweight content-based filter (embeddings lookup + cosine similarity, ~5ms). For active users with enough history, fall through to a collaborative filtering model (matrix factorization or a two-tower neural net, ~50ms). If latency permits, blend the two scores.

This keeps p99 latency under 100ms while capturing both content affinity and collaborative signals. You'll pay the cost of maintaining two serving paths, but for most systems, that's a worthwhile trade-off.

Key points to cover:

- **Latency drives architecture choices** — start with the constraint, not the model.
- **Cold start is a data problem, not a model problem** — you can't learn what you haven't seen. Content-based methods bridge the gap.
- **Hybrid beats pure** — no single approach dominates across user segments. The trade-off is operational complexity vs. coverage.

> **Template note — If this question uses a display equation (`$$`), add an ELI5 block after**
> **it following the same pattern as concept-template.md:**
>
> ```markdown
> ???+ eli5 "🧸 Explain Like I'm 5"
>     Brief kid-friendly explanation of the equation in 2–5 sentences, zero math notation.
> ```

### Code

```python
# Solution implementation
def build_recommender(user_id, item_pool, user_profile, latency_budget_ms=100):
    """
    Route by user history: cold-start users get content-based recommendations,
    active users get collaborative filtering. Returns top-k items sorted by score.
    Time: O(n) content-based, O(n log k) overall | Space: O(k)
    """
    history_size = len(user_profile.get("interactions", []))
    if history_size < 10:
        return content_based_recommend(user_id, item_pool)
    else:
        collab_scores = collaborative_filter(user_id, item_pool)
        if latency_budget_ms > 50:
            content_scores = content_based_recommend(user_id, item_pool)
            collab_scores = blend_scores(collab_scores, content_scores, alpha=0.7)
        return top_k(collab_scores, k=10)
```

## Scoring Rubric

| Level | Criteria |
|-------|----------|
| **Great** | States a clear position, surfaces the key trade-offs (reliability vs. latency, coverage vs. complexity), covers edge cases, and grounds recommendations in real-world constraints |
| **Good** | Correct explanation with analysis, but misses some trade-offs or real-world context; the reasoning is sound but the framing is flat |
| **Poor** | Rote recitation — lists approaches without comparing them, can't explain why one beats another |

## Follow-Up Questions

- "Your dataset grew 10x overnight. Does your architecture still hold up?"
- "What's the reliability-latency trade-off when you add a cache?"
- "Your model's accuracy looks great at 200ms — but the requirement is 100ms. How do you decide what to cut?"
