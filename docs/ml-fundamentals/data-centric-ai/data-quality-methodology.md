---
title: Data Quality Methodology
tags:
  - ml-fundamentals
  - data-centric-ai
  - data-quality
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Data Quality Methodology

## TL;DR

Data quality spans five dimensions: correctness, consistency, coverage, completeness, and timeliness. The systematic improvement workflow: measure current state (inter-annotator agreement, label error estimation), prioritize (Pareto analysis of error sources), improve (relabeling, augmentation, filtering), and validate (retrain + eval on slice-specific test sets). Label quality at scale requires consensus labeling, annotator calibration, golden sets, and programmatic labeling.

???+ eli5 "🧸 Explain Like I'm 5"
    Teaching a model with bad data is like teaching a child with a textbook full of typos — they'll learn the typos too. Data quality means making sure the "textbook" has the right answers (correctness), agrees with itself (consistency), covers all the chapters you need (coverage), is fully filled in (completeness), and isn't out of date (timeliness). Fixing the textbook often teaches the student more than buying a fancier desk.

---

## Intuition

Think of data quality like food quality in a restaurant. You can have the best chef (model) in the world, but if the ingredients (data) are rotten, inconsistent, or missing key items, the dish will be bad. The systematic approach: taste your ingredients first (measure), figure out which ones are spoiled (prioritize), replace or clean them (improve), then taste the dish again (validate).

---

## How It Works

### Quality Dimensions

| Dimension | Definition | Measurement |
|---|---|---|
| **Correctness** | Labels match ground truth | Expert review, golden set accuracy |
| **Consistency** | Same inputs → same labels | Inter-annotator agreement (Cohen's κ) |
| **Coverage** | Data represents production distribution | Distribution analysis, slice coverage |
| **Completeness** | No missing features or labels | Missing value analysis |
| **Timeliness** | Data reflects current conditions | Data age, drift detection |

### The Systematic Workflow

```mermaid
graph TD
    A[1. Measure Current State] --> B[2. Prioritize Issues]
    B --> C[3. Improve Data]
    C --> D[4. Validate Improvement]
    D -->|Gaps remain| A
    D -->|Quality sufficient| E[Deploy]

    A --> A1[Inter-annotator agreement]
    A --> A2[Label error estimation]
    A --> A3[Coverage gap analysis]

    B --> B1[Pareto analysis]
    B --> B2[Slice-level error rates]
    B --> B3[Impact × effort ranking]

    C --> C1[Relabel errors]
    C --> C2[Augment rare slices]
    C --> C3[Filter noise]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Step 1: Measure Current State

**Inter-annotator agreement:**

```python
import numpy as np
from itertools import combinations

def cohens_kappa(annotator1: list, annotator2: list) -> float:
    """Compute Cohen's κ between two annotators."""
    n = len(annotator1)
    assert n == len(annotator2)

    # Agreement count
    agree = sum(a == b for a, b in zip(annotator1, annotator2))
    po = agree / n  # Observed agreement

    # Expected agreement (by chance)
    labels = set(annotator1 + annotator2)
    pe = 0
    for label in labels:
        p1 = annotator1.count(label) / n
        p2 = annotator2.count(label) / n
        pe += p1 * p2

    # Cohen's κ
    if pe == 1:
        return 1.0
    return (po - pe) / (1 - pe)

# Interpretation:
# κ < 0.4: Poor agreement — guidelines need major revision
# κ 0.4-0.6: Moderate — some ambiguity in guidelines
# κ 0.6-0.8: Substantial — acceptable for most tasks
# κ > 0.8: Almost perfect — high-quality annotations
```

**Label error estimation:**
Use model confidence disagreement to find likely mislabeled examples.

```python
def find_likely_mislabeled(model, X_train, y_train,
                           threshold: float = 0.9) -> list[int]:
    """Find examples where model confidence contradicts the label."""
    probs = model.predict_proba(X_train)
    likely_mislabeled = []

    for i, (prob, label) in enumerate(zip(probs, y_train)):
        predicted_class = prob.argmax()
        confidence = prob.max()

        # Model is confident but disagrees with label
        if predicted_class != label and confidence > threshold:
            likely_mislabeled.append(i)

    return likely_mislabeled
```

### Step 2: Prioritize

**Pareto analysis:** Which data slices cause most model errors?

```python
def pareto_error_analysis(errors: list[dict]) -> list[dict]:
    """Rank error sources by frequency and impact."""
    from collections import Counter

    # Count errors by category
    categories = Counter(e["category"] for e in errors)

    # Sort by frequency
    ranked = categories.most_common()

    # Compute cumulative percentage
    total = sum(count for _, count in ranked)
    cumulative = 0
    result = []
    for category, count in ranked:
        cumulative += count
        result.append({
            "category": category,
            "count": count,
            "percentage": count / total * 100,
            "cumulative": cumulative / total * 100,
        })

    return result
```

### Step 3: Improve

**Targeted interventions based on root cause:**

| Root Cause | Intervention |
|---|---|
| Mislabeled data | Relabel with expert review |
| Insufficient data for slice | Collect or generate more examples |
| Ambiguous guidelines | Revise guidelines, retrain annotators |
| Distribution shift | Collect recent production data |
| Inherent ambiguity | Accept as hard case, add uncertainty labels |

### Step 4: Validate

After improvement, retrain and evaluate on:
- Overall test set (aggregate improvement)
- Slice-specific test sets (targeted improvement)
- Edge case test sets (no regression)

---

## Interview Angle

**Common question phrasings:**

- "You inherit a classification model with 85% accuracy — walk me through your first week"
- "How do you find and fix mislabeled data at scale?"
- "When would you invest in more data vs better labels vs a bigger model?"
- "Your inter-annotator agreement is 0.5 — what do you do?"

---

## Common Mistakes

- **Measuring only accuracy**: Aggregate accuracy hides slice-level failures. Always check per-slice performance.
- **Ignoring label quality**: 5% label noise can cause 10%+ accuracy degradation.
- **Random relabeling**: Don't relabel randomly — target the examples the model is most uncertain about or most affected by.
- **No validation after improvement**: Always retrain and re-evaluate after data changes.

---

## Connections

- **[Data-Centric AI Overview](index.md)**: Parent section with methodology framework
- **[Error Taxonomy & Debugging](error-taxonomy-debugging.md)**: Systematic error analysis
- **[Data Valuation & Selection](data-valuation-selection.md)**: Which data points to prioritize
- **[Active Learning](../../ml-fundamentals/active-learning-weak-supervision.md)**: Selecting high-value samples
- **[Evaluation Metrics](../evaluation-metrics/classification-metrics.md)**: Measuring model performance

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does a Cohen&#39;s κ of 0.45 indicate about your annotation quality?", "options": ["Excellent agreement", "Moderate agreement — the labeling guidelines have some ambiguity that should be addressed before training", "Perfect agreement", "The annotators are working too slowly"], "correct": 1, "explanation": "Cohen&#39;s κ of 0.45 indicates moderate agreement. This means the annotators disagree more than expected by chance, suggesting the labeling guidelines are ambiguous or the task is subjective. Before training on this data, revise the guidelines and retrain annotators to improve consistency."}, {"question": "When using model confidence to find mislabeled data, why do you set a high confidence threshold (e.g., 0.9)?", "options": ["To reduce computation time", "To ensure the model is very confident in its disagreement with the label, making it likely the label is wrong rather than the model being uncertain", "To find the easiest examples", "To match the training accuracy"], "correct": 1, "explanation": "A high confidence threshold means the model strongly disagrees with the label — it&#39;s very confident the true class is different from the assigned label. Low-confidence disagreements could just be the model being uncertain, not the label being wrong. High-confidence disagreements are strong signals of mislabeled data."}]'</div>

<div class="flashcard-deck" data-deck-id="data-quality-methodology" data-cards='[
  {"front": "What are the five dimensions of data quality?", "back": "Correctness (labels match ground truth), consistency (same inputs get same labels), coverage (data represents production distribution), completeness (no missing features or labels), and timeliness (data reflects current conditions)."},
  {"front": "What is the systematic data quality improvement workflow?", "back": "Measure current state (inter-annotator agreement, label error estimation), prioritize issues (Pareto analysis of error sources), improve data (relabeling, augmentation, filtering), and validate improvement (retrain and evaluate on slice-specific test sets)."},
  {"front": "What does a Cohen kappa value below 0.4 indicate?", "back": "A kappa below 0.4 indicates poor agreement, meaning the labeling guidelines need major revision before the data can be used for training. The annotators disagree too much for the model to learn consistent patterns."},
  {"front": "How do you find likely mislabeled examples at scale?", "back": "Use model confidence disagreement: find examples where the model is very confident in its prediction but that prediction disagrees with the assigned label. A high confidence threshold ensures the signal is likely a label error rather than model uncertainty."},
  {"front": "What is Pareto analysis in data quality improvement?", "back": "Pareto analysis ranks error sources by frequency to identify which data slices cause the most model errors. This prioritizes fixes by impact, ensuring resources go to the most significant problems first."},
  {"front": "What intervention addresses low inter-annotator agreement?", "back": "Revise the labeling guidelines to reduce ambiguity, retrain annotators on the updated guidelines, and use consensus labeling where multiple annotators label each example. A golden set of known-correct labels helps calibrate annotators."},
  {"front": "Why should you validate data improvements by retraining?", "back": "After improving data quality, retrain the model and evaluate on slice-specific test sets to confirm targeted improvement and check for regression on other slices. Overall accuracy alone can hide degradations on minority slices."}
]'></div>

