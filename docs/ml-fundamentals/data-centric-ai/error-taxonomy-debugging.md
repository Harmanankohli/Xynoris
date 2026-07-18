---
title: Error Taxonomy & Debugging
tags:
  - ml-fundamentals
  - data-centric-ai
  - debugging
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Error Taxonomy & Debugging

## TL;DR

Systematic model debugging through data analysis: categorize errors into a taxonomy, discover underperforming slices, identify root causes, and apply targeted interventions. The error taxonomy framework has three levels: category (e.g., "misses sarcasm"), subcategory with examples, and root cause hypothesis. Automated slice discovery (Domino, embedding clustering) finds systematic patterns. The key insight: targeted intervention on specific error categories beats blanket data collection.

???+ eli5 "🧸 Explain Like I'm 5"
    Debugging a model's errors is like a doctor diagnosing a symptom. "The model is wrong a lot" is like "the patient feels bad" — too vague to fix. You sort the errors into categories: "it confuses cats and foxes," "it fails on blurry photos," "it's bad at nighttime." Each category points to a specific cause — missing training examples, wrong label, poor lighting in training data. Fixing the root cause of one category is faster than randomly collecting more data and hoping it helps.

---

## Intuition

When a doctor sees a patient with symptoms, they don't prescribe every medication. They diagnose: what's the specific condition, what caused it, and what's the targeted treatment. Model debugging works the same way: categorize the errors, find the root cause, and apply the specific intervention that fixes it.

---

## How It Works

### The Error Taxonomy Framework

```mermaid
graph TD
    A[Model Errors] --> B[Error Categorization]
    B --> C[Slice Discovery]
    C --> D[Root Cause Analysis]
    D --> E[Targeted Intervention]

    B --> B1[Level 1: Category]
    B --> B2[Level 2: Subcategory]
    B --> B3[Level 3: Root Cause]

    D --> D1[Insufficient data]
    D --> D2[Mislabeled data]
    D --> D3[Distribution shift]
    D --> D4[Genuine hard case]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Step 1: Error Categorization

Build a taxonomy from a random sample of model errors:

```python
def build_error_taxonomy(errors: list[dict]) -> dict:
    """Build hierarchical error taxonomy from model errors."""
    taxonomy = {}

    for error in errors:
        category = error.get("category", "unknown")
        subcategory = error.get("subcategory", "unknown")

        if category not in taxonomy:
            taxonomy[category] = {"count": 0, "subcategories": {}}

        taxonomy[category]["count"] += 1

        if subcategory not in taxonomy[category]["subcategories"]:
            taxonomy[category]["subcategories"][subcategory] = {
                "count": 0, "examples": []
            }

        taxonomy[category]["subcategories"][subcategory]["count"] += 1
        taxonomy[category]["subcategories"][subcategory]["examples"].append(
            error["input"]
        )

    return taxonomy
```

**Example taxonomy for a sentiment classifier:**

| Level 1 | Level 2 | Root Cause Hypothesis |
|---|---|---|
| Misses sarcasm | "Great, another delay" | Insufficient sarcastic training examples |
| Fails on long inputs | Reviews > 500 words | Training data skewed toward short texts |
| Confuses similar classes | Neutral vs. slightly positive | Ambiguous class boundaries |

### Step 2: Slice Discovery

Automated methods to find underperforming data slices:

```python
def discover_slices(model, X_test, y_test,
                    embeddings: np.ndarray) -> list[dict]:
    """Find data slices where model underperforms."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import accuracy_score

    # Cluster test examples by embedding similarity
    kmeans = KMeans(n_clusters=10, random_state=42)
    clusters = kmeans.fit_predict(embeddings)

    # Evaluate model on each cluster (slice)
    slices = []
    for cluster_id in range(10):
        mask = clusters == cluster_id
        slice_accuracy = accuracy_score(y_test[mask],
                                       model.predict(X_test[mask]))
        slice_size = mask.sum()

        slices.append({
            "cluster_id": cluster_id,
            "accuracy": slice_accuracy,
            "size": slice_size,
            "indices": np.where(mask)[0].tolist(),
        })

    # Sort by accuracy (worst performing first)
    slices.sort(key=lambda x: x["accuracy"])
    return slices
```

### Step 3: Root Cause Analysis

For each error category, determine the root cause:

| Symptom | Likely Root Cause | Diagnostic Test |
|---|---|---|
| High error on rare class | Insufficient training data | Check class distribution |
| Errors on specific domain | Distribution shift | Compare train/test distributions |
| Errors on edge cases | Missing edge case coverage | Check for edge cases in training data |
| Consistent errors on pattern | Mislabeled training data | Review labels for that pattern |
| Random errors | Inherent ambiguity | Check inter-annotator agreement |

### Step 4: Targeted Intervention

| Root Cause | Intervention |
|---|---|
| Insufficient data | Collect or generate more examples for that slice |
| Mislabeled data | Relabel with expert review |
| Distribution shift | Collect recent production data |
| Ambiguous boundaries | Add hard negatives, refine class definitions |
| Genuine hard case | Accept limitation, add uncertainty estimates |

---

## Interview Angle

**Common question phrasings:**

- "You see a 2% accuracy drop after a model update — walk me through debugging"
- "How do you systematically find where your model fails?"
- "Describe your process for going from 92% to 95% accuracy on a classification task"
- "Your model works well overall but fails on a specific user segment — what do you do?"

---

## Common Mistakes

- **Looking at aggregate metrics only**: Overall accuracy hides slice-level failures. Always check per-slice performance.
- **Random data collection**: Don't collect more data randomly — target the specific slices that need improvement.
- **Ignoring root causes**: If the labels are wrong, more data with wrong labels won't help.
- **No error taxonomy**: Without categorization, you can't prioritize or track improvement.

---

## Connections

- **[Data-Centric AI Overview](index.md)**: Parent section with methodology framework
- **[Data Quality Methodology](data-quality-methodology.md)**: Systematic quality improvement
- **[Data Valuation & Selection](data-valuation-selection.md)**: Which data points to prioritize
- **[Classification Metrics](../evaluation-metrics/classification-metrics.md)**: Measuring model performance
- **[Model Explainability](../model-explainability.md)**: Understanding model decisions

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Your sentiment classifier has 92% overall accuracy but only 60% accuracy on sarcastic reviews. What is the most likely root cause?", "options": ["The model architecture is too simple", "Insufficient sarcastic training examples — the model hasn&#39;t seen enough sarcasm to learn the pattern", "The learning rate is too high", "The batch size is too small"], "correct": 1, "explanation": "When a model performs well overall but poorly on a specific slice, the most likely cause is insufficient training data for that slice. The model needs more sarcastic examples to learn the pattern. This is a data coverage gap, not a model architecture problem."}, {"question": "What is the purpose of automated slice discovery in model debugging?", "options": ["To reduce training time", "To automatically find data slices where the model underperforms, enabling targeted improvement rather than random data collection", "To increase model accuracy", "To reduce model size"], "correct": 1, "explanation": "Automated slice discovery uses clustering and evaluation to find specific data segments where the model fails. This enables targeted intervention — improving data quality or quantity for specific slices — rather than collecting more random data that may not address the actual gaps."}]'</div>

<div class="flashcard-deck" data-deck-id="error-taxonomy-debugging" data-cards='[
  {"front": "What are the three levels of the error taxonomy framework?", "back": "Level 1 is the error category (such as misses sarcasm), Level 2 is the subcategory with specific examples, and Level 3 is the root cause hypothesis (such as insufficient training data for that pattern)."},
  {"front": "What is the purpose of automated slice discovery?", "back": "Automated slice discovery uses clustering and evaluation to find specific data segments where the model underperforms. This enables targeted improvement rather than random data collection that may not address actual gaps."},
  {"front": "How do you diagnose a model that performs well overall but poorly on a specific slice?", "back": "The most likely root cause is insufficient training data for that slice. The model has not seen enough examples of that pattern to learn it. This is a data coverage gap, not a model architecture problem."},
  {"front": "What are the four root causes of model errors?", "back": "Insufficient data for a specific slice, mislabeled training data, distribution shift between training and production, and genuine hard cases where the task is inherently ambiguous."},
  {"front": "Why is looking at aggregate metrics alone a mistake?", "back": "Overall accuracy hides slice-level failures. A model can have 92 percent overall accuracy but only 60 percent on a critical slice. Per-slice evaluation is essential to catch these systematic failures."},
  {"front": "What intervention fixes a distribution shift problem?", "back": "Collect recent production data that reflects the current distribution and retrain the model. Distribution shift occurs when the training data does not match the conditions the model faces in production."},
  {"front": "How do you build an error taxonomy from model outputs?", "back": "Sample a random set of model errors, categorize each error into a hierarchical taxonomy with category and subcategory, record examples for each subcategory, and hypothesize root causes for each pattern."}
]'></div>

