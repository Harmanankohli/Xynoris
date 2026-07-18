---
title: Classification Metrics
tags:
  - ml-fundamentals
  - evaluation-metrics
  - classification
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Classification Metrics

## Metric Selection

```mermaid
flowchart LR
    Imbalanced["Imbalanced?"] --> Yes["Use PR-AUC"]
    Imbalanced --> No["Use AUC-ROC"]
    Yes --> F1["Also check F1"]
    No --> Threshold["Tune Threshold"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

Accuracy lies. On imbalanced datasets — fraud detection, rare disease diagnosis, churn prediction — a model that always predicts "no" can achieve 99% accuracy while being completely useless. Precision, recall, and F1 reveal the real trade-off between false positives and false negatives. AUC-ROC summarizes performance across all thresholds, making it the default for model comparison when the operating point isn't fixed.

## Intuition

Think of a spam filter. **Precision** answers: "Of all the emails I flagged as spam, how many were actually spam?" **Recall** answers: "Of all the actual spam emails, how many did I catch?" These two goals are in tension — you can flag every email as spam to get perfect recall but terrible precision, or only flag the most obvious ones for high precision but miss a lot. **F1** is the compromise. **AUC-ROC** asks a different question entirely: "How well does my model rank a random positive example above a random negative one?"

## How It Works

### The Confusion Matrix

Every classification metric derives from the confusion matrix, which cross-tabulates predictions against ground truth:

|  | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actual Positive** | TP (true positive) | FN (false negative) |
| **Actual Negative** | FP (false positive) | TN (true negative) |

```mermaid
pie title Confusion Matrix Distribution
    "True Positives" : 95
    "False Negatives" : 25
    "False Positives" : 10
    "True Negatives" : 70
```

### Precision and Recall

**Precision** is the fraction of predicted positives that are correct. It penalizes false positives — important when the cost of a false alarm is high (e.g., wrongly flagging a legitimate transaction as fraud).

**Recall** (sensitivity / true positive rate) is the fraction of actual positives that are caught. It penalizes false negatives — important when missing a positive is costly (e.g., failing to detect cancer).

???+ eli5 "🧸 Explain Like I'm 5"
    The plain point is that 'overall correctness' hides who gets missed. Suppose you sort exam papers into 'pass' and 'fail.' **Accuracy** tells you the overall fraction right — but if 95 papers are passes and only 5 fails, always saying 'pass' scores 95% while catching zero failures. **Precision** asks: 'Of the papers I flagged as fails, how many really failed?' **Recall** asks: 'Of all actual fails, how many did I catch?' Those two goals tug in opposite directions, and **F1** is their harmonic mean — it collapses toward zero whenever either is bad, forcing you to be decent at both.

### AUC-ROC

The ROC curve plots true positive rate (recall) vs. false positive rate at every possible classification threshold. AUC-ROC is the area under this curve. A random classifier scores 0.5; a perfect one scores 1.0. The key insight: AUC-ROC equals the probability that the model scores a randomly chosen positive example higher than a randomly chosen negative example.

### PR Curve

The Precision-Recall curve plots precision vs. recall across thresholds. On imbalanced datasets where negatives dominate, ROC curves can look deceptively good because the false positive rate denominator (FP + TN) is huge. PR curves don't have this problem — they focus only on the positive class.

### When to Use What

- **Accuracy**: balanced classes, equal cost of errors.
- **Precision**: false positives are expensive (spam filters, recommendation systems).
- **Recall**: false negatives are expensive (disease screening, fraud detection).
- **F1**: you need a single number balancing precision and recall.
- **AUC-ROC**: comparing models across all thresholds, balanced or mildly imbalanced data.
- **PR-AUC**: comparing models on heavily imbalanced data, or when the positive class is rare.

## Math & Code

=== "Math"

    **Accuracy**

    $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **TP + TN** counts every prediction the model got right (caught the disease, or correctly said healthy). Dividing by the total — **TP + TN + FP + FN** — gives the fraction of all predictions that were correct. Simple, but misleading: if 99% of patients are healthy, a model that always predicts "healthy" gets **TN/(TN+FP) = 0.99 accuracy** while catching zero actual cases (**TP = 0**). Accuracy is only trustworthy when classes are balanced.

    **Precision**

    $$\text{Precision} = \frac{TP}{TP + FP}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Of all the times the model sounded the alarm (**TP + FP** positive predictions), how many were real? **TP / (TP + FP)** — Precision — measures the alarm's credibility. A doctor who calls every headache "brain cancer" catches all real cases but has terrible Precision: most alarms are false positives (**FP** is huge relative to **TP**). High Precision means the model is selective — when it says "positive," it's usually right.

    **Recall (True Positive Rate)**

    $$\text{Recall} = \frac{TP}{TP + FN}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Of all the actual positives (**TP + FN** real cases), how many did the model catch? **TP / (TP + FN)** — Recall — measures the model's sensitivity to real positives. Missing a case counts as a false negative (**FN**). A doctor who diagnoses everyone as sick has perfect Recall (no **FN**s) but terrible Precision. Recall is critical when the cost of missing a positive is high (cancer screening, fraud detection).

    **F1 Score**

    $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2TP}{2TP + FP + FN}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **F1** is the harmonic mean of Precision and Recall. The equivalent form **2TP / (2TP + FP + FN)** shows all three error types directly: **TP** are the correct catches, **FP** are false alarms, and **FN** are misses. The harmonic mean collapses toward zero as soon as either Precision or Recall is poor — unlike the arithmetic mean, it can't be rescued by one metric being high while the other is terrible. You need to be decent at both to score well.

    **F-beta Score (generalized)**

    $$F_\beta = (1 + \beta^2) \cdot \frac{\text{Precision} \cdot \text{Recall}}{\beta^2 \cdot \text{Precision} + \text{Recall}}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **β** lets you tilt the trade-off. When **β > 1**, the denominator weights Precision by **β²**, making it harder for Precision to compensate — so the model must excel at Recall to score well (good for disease screening where missing a case is costly). When **β < 1**, Recall is discounted and Precision matters more (good for spam filtering where false alarms are annoying). At **β = 1** the weights are equal and you recover F1.

    where $\beta > 1$ favors recall and $\beta < 1$ favors precision.

    **False Positive Rate**

    $$\text{FPR} = \frac{FP}{FP + TN}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **FPR** asks: of all the actual negatives (**FP + TN** truly healthy people), how many did the model incorrectly flag as positive? **FP / (FP + TN)** is the false alarm rate. FPR is the x-axis of the ROC curve — as you lower the decision threshold (flagging more people), **FP** rises and so does FPR. A perfect model has FPR = 0 (no false alarms); a random model has FPR = TPR = threshold (the diagonal).

    **AUC-ROC**

    $$\text{AUC-ROC} = P(\hat{f}(x^+) > \hat{f}(x^-))$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **AUC-ROC** is the probability that the model ranks a random positive **x⁺** above a random negative **x⁻** — that **f̂(x⁺) > f̂(x⁻)**. A random classifier assigns scores with no knowledge of labels, so it gets this right 50% of the time (AUC = 0.5). A perfect model always ranks positives above negatives (AUC = 1.0). The area is computed by sliding a threshold from strict to lenient, recording the TPR and FPR at each step, and integrating the resulting curve.

    where $\hat{f}(x^+)$ is the model's predicted score for a random positive example and $\hat{f}(x^-)$ for a random negative. Computed via the trapezoidal rule over the ROC curve.

    **PR-AUC**

    $$\text{PR-AUC} = \int_0^1 \text{Precision}(r) \, dr$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **PR-AUC** integrates Precision over all Recall values **r** from 0 to 1. At high Recall (catching most positives) Precision tends to fall as false alarms creep in; PR-AUC summarizes this trade-off in one number. Unlike AUC-ROC, the PR curve focuses entirely on the positive class — so when positives are rare (1 in 1000), a model with mediocre true-positive detection can't hide behind a large TN denominator. PR-AUC is the honest metric for imbalanced datasets.

=== "Code"

    ### Scikit-Learn

    ```python
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score,
        confusion_matrix, roc_curve, precision_recall_curve
    )

    y_true = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 1, 0, 0, 1, 1, 0, 1, 0]
    y_prob = [0.9, 0.1, 0.8, 0.4, 0.3, 0.95, 0.6, 0.2, 0.85, 0.15]

    # Threshold-based metrics
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision: {precision_score(y_true, y_pred):.3f}")
    print(f"Recall:    {recall_score(y_true, y_pred):.3f}")
    print(f"F1:        {f1_score(y_true, y_pred):.3f}")

    # Probability-based metrics
    print(f"AUC-ROC:   {roc_auc_score(y_true, y_prob):.3f}")
    print(f"PR-AUC:    {average_precision_score(y_true, y_prob):.3f}")

    # Curves (for plotting)
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
    prec, rec, pr_thresholds = precision_recall_curve(y_true, y_prob)
    ```

    ### From Scratch

    ```python
    import numpy as np

    def confusion_matrix_metrics(y_true, y_pred):
        """Compute TP, FP, TN, FN from binary arrays."""
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        return tp, fp, tn, fn

    def precision(y_true, y_pred):
        tp, fp, _, _ = confusion_matrix_metrics(y_true, y_pred)
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0

    def recall(y_true, y_pred):
        tp, _, _, fn = confusion_matrix_metrics(y_true, y_pred)
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0

    def f1(y_true, y_pred):
        p, r = precision(y_true, y_pred), recall(y_true, y_pred)
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def auc_roc(y_true, y_score):
        """Compute AUC-ROC using the trapezoidal rule."""
        y_true = np.asarray(y_true)
        y_score = np.asarray(y_score)
        # Sort by descending score
        desc_idx = np.argsort(-y_score)
        y_true = y_true[desc_idx]

        tps = np.cumsum(y_true == 1)
        fps = np.cumsum(y_true == 0)
        total_pos = tps[-1]
        total_neg = fps[-1]

        tpr = tps / total_pos
        fpr = fps / total_neg

        # Prepend origin
        tpr = np.concatenate([[0], tpr])
        fpr = np.concatenate([[0], fpr])

        # Trapezoidal rule
        return np.trapz(tpr, fpr)
    ```

## Interview Angle

Interviewers typically probe three areas:

1. **When to use which metric.** Given a business scenario (e.g., medical diagnosis, ad click prediction, anomaly detection), justify your metric choice. The key is mapping the cost of false positives vs. false negatives to precision vs. recall.

2. **Imbalanced datasets.** Why accuracy fails when 99% of samples are negative. How PR-AUC is more informative than ROC-AUC when the positive class is rare.

3. **Threshold selection.** How the choice of threshold trades off precision for recall, and why metrics like AUC-ROC that aggregate over all thresholds are useful for model comparison but not for deployment decisions.

**What interviewers look for**: Can you move beyond "higher is better" and reason about what a metric actually measures and when it misleads?

## Common Follow-Up Questions

- "Why use F1 instead of the arithmetic mean of precision and recall?"
- "When would you prefer PR-AUC over ROC-AUC?"
- "Your model has 99% accuracy but the client is unhappy — what happened?"
- "How do you extend these metrics to multi-class classification? (macro, micro, weighted averaging)"
- "Can precision and recall both be high at the same time? Under what conditions?"
- "What's the relationship between AUC-ROC and the Wilcoxon-Mann-Whitney statistic?"

## Common Mistakes & Misconceptions

- **Reporting accuracy on imbalanced data.** A model that always predicts the majority class can have 99% accuracy and be useless.
- **Confusing AUC-ROC with accuracy.** AUC measures ranking quality, not classification correctness at a specific threshold.
- **Ignoring the threshold.** `predict()` in sklearn defaults to 0.5, which is rarely optimal. Always tune the threshold to your metric of interest.
- **Averaging precision/recall naively in multiclass.** Micro-averaging pools all TPs/FPs/FNs globally (biased toward the majority class); macro-averaging treats all classes equally.
- **Assuming higher AUC always means better model.** Two models can have the same AUC-ROC but very different PR curves when the dataset is imbalanced.

## Connections

- [Regression Metrics](regression-metrics.md) — for continuous-valued prediction tasks
- [Calibration](calibration.md) — a model can rank well (high AUC) but produce poorly calibrated probabilities
- [Ranking Metrics](ranking-metrics.md) — when the task is ordering items rather than binary classification

## Where to go next

- Continue your journey with [Regression Metrics](regression-metrics.md)
- Explore [Ranking Metrics](ranking-metrics.md)
- For a complete glossary of terms, see the [Glossary](../../resources/glossary.md)

## Walkthrough

???+ example "Step 1: Confusion matrix for 200 test samples"
    
    Binary classifier on 200 test samples: 120 actual positives, 80 actual negatives.
    
    Predictions:
    ```
                   Predicted Pos   Predicted Neg
    Actual Pos:        95 (TP)         25 (FN)
    Actual Neg:        10 (FP)         70 (TN)
    ```
    
    Total: 200. TP = 95, FN = 25, FP = 10, TN = 70.

??? example "Step 2: Compute basic metrics"
    
    Accuracy: $(95 + 70) / 200 = 0.825$ (82.5%)
    
    Precision: $95 / (95 + 10) = 0.905$ (90.5%) — when model says "positive", it's right 90.5% of the time.
    
    Recall (Sensitivity): $95 / (95 + 25) = 0.792$ (79.2%) — model finds 79.2% of actual positives.
    
    Specificity: $70 / (70 + 10) = 0.875$ (87.5%) — model correctly identifies 87.5% of negatives.
    
    F1 Score: $2 \times \frac{0.905 \times 0.792}{0.905 + 0.792} = 0.845$
    
    Note: accuracy is artificially high because model skews toward majority class (60% positive).

??? example "Step 3: ROC curve computation"
    
    Sort 200 predictions by confidence score, sweep threshold from 1.0 to 0.0:
    
    | Threshold | TP | FP | TPR | FPR |
    |-----------|----|----|-----|-----|
    | 0.9 | 30 | 1 | 0.250 | 0.012 |
    | 0.7 | 68 | 4 | 0.567 | 0.050 |
    | 0.5 | 95 | 10 | 0.792 | 0.125 |
    | 0.3 | 108 | 25 | 0.900 | 0.312 |
    | 0.1 | 117 | 55 | 0.975 | 0.688 |
    
    AUC-ROC = 0.89 — 89% chance that a random positive is ranked above a random negative.

??? example "Step 4: Precision-Recall curve"
    
    Same thresholds on imbalanced data:
    
    | Threshold | Precision | Recall |
    |-----------|-----------|--------|
    | 0.9 | 0.968 | 0.250 |
    | 0.7 | 0.944 | 0.567 |
    | 0.5 | 0.905 | 0.792 |
    | 0.3 | 0.812 | 0.900 |
    | 0.1 | 0.680 | 0.975 |
    
    Average Precision (AP): **0.87**. PR-AUC is more informative than ROC-AUC when positives are rare.
    
    F1 at threshold 0.5: 0.845. Optimal F1 at threshold 0.42: **0.861**.


## Walkthrough

???+ example "Step 1: Confusion matrix for 200 test samples"
    
    Binary classifier on 200 test samples: 120 actual positives, 80 actual negatives.
    
    Predictions:
    ```
                   Predicted Pos   Predicted Neg
    Actual Pos:        95 (TP)         25 (FN)
    Actual Neg:        10 (FP)         70 (TN)
    ```
    
    Total: 200. TP = 95, FN = 25, FP = 10, TN = 70.

??? example "Step 2: Compute basic metrics"
    
    Accuracy: $(95 + 70) / 200 = 0.825$ (82.5%)
    
    Precision: $95 / (95 + 10) = 0.905$ (90.5%) — when model says "positive", it's right 90.5% of the time.
    
    Recall (Sensitivity): $95 / (95 + 25) = 0.792$ (79.2%) — model finds 79.2% of actual positives.
    
    Specificity: $70 / (70 + 10) = 0.875$ (87.5%) — model correctly identifies 87.5% of negatives.
    
    F1 Score: $2 \times \frac{0.905 \times 0.792}{0.905 + 0.792} = 0.845$
    
    Note: accuracy is artificially high because model skews toward majority class (60% positive).

??? example "Step 3: ROC curve computation"
    
    Sort 200 predictions by confidence score, sweep threshold from 1.0 to 0.0:
    
    | Threshold | TP | FP | TPR | FPR |
    |-----------|----|----|-----|-----|
    | 0.9 | 30 | 1 | 0.250 | 0.012 |
    | 0.7 | 68 | 4 | 0.567 | 0.050 |
    | 0.5 | 95 | 10 | 0.792 | 0.125 |
    | 0.3 | 108 | 25 | 0.900 | 0.312 |
    | 0.1 | 117 | 55 | 0.975 | 0.688 |
    
    AUC-ROC = 0.89 — 89% chance that a random positive is ranked above a random negative.

??? example "Step 4: Precision-Recall curve"
    
    Same thresholds on imbalanced data:
    
    | Threshold | Precision | Recall |
    |-----------|-----------|--------|
    | 0.9 | 0.968 | 0.250 |
    | 0.7 | 0.944 | 0.567 |
    | 0.5 | 0.905 | 0.792 |
    | 0.3 | 0.812 | 0.900 |
    | 0.1 | 0.680 | 0.975 |
    
    Average Precision (AP): **0.87**. PR-AUC is more informative than ROC-AUC when positives are rare.
    
    F1 at threshold 0.5: 0.845. Optimal F1 at threshold 0.42: **0.861**.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is accuracy misleading on imbalanced datasets?", "options": ["Accuracy requires balanced classes by definition", "A model predicting the majority class for every input can achieve very high accuracy while completely failing to detect the minority class", "Accuracy is only valid for multiclass problems, not binary", "Accuracy overweights false negatives in its calculation"], "correct": 1, "explanation": "If 99% of samples are negative, a trivial all-negative model achieves 99% accuracy. This masks the model&#39;s complete inability to detect positives. For imbalanced data, use precision, recall, F1, or PR-AUC which focus on the minority class."}, {"question": "What does AUC-ROC measure, and what score indicates a random classifier?", "options": ["AUC-ROC measures accuracy at the optimal threshold; a random classifier scores 0", "AUC-ROC measures the probability that the model ranks a random positive higher than a random negative; a random classifier scores 0.5", "AUC-ROC measures precision at 100% recall; a random classifier scores 0.1", "AUC-ROC measures the area under the PR curve; a random classifier scores 0.25"], "correct": 1, "explanation": "AUC-ROC = P(f(x⁺) > f(x⁻)), the probability that a randomly chosen positive gets a higher score than a randomly chosen negative. A random model has no discriminative ability, so this probability is 0.5. A perfect model scores 1.0."}, {"question": "When should you prefer PR-AUC over ROC-AUC?", "options": ["PR-AUC is always preferred over ROC-AUC", "When the positive class is rare and the dataset is heavily imbalanced — ROC curves can look deceptively good because the FPR denominator (FP + TN) is huge", "PR-AUC should only be used for multiclass problems", "ROC-AUC is deprecated in favor of PR-AUC in all scenarios"], "correct": 1, "explanation": "On imbalanced data, even a poor model can have low FPR (because TN is huge), making the ROC curve look optimistic. PR-AUC focuses only on precision and recall of the positive class, giving a more honest picture when positives are rare."}, {"question": "Why is F1 the harmonic mean of precision and recall rather than the arithmetic mean?", "options": ["The harmonic mean is easier to compute than the arithmetic mean", "The harmonic mean heavily penalizes extreme imbalances — if either precision or recall is near zero, F1 collapses, making it a more conservative measure", "The arithmetic mean always equals 0.5 for any precision-recall pair", "The harmonic mean is used purely for historical convention with no mathematical advantage"], "correct": 1, "explanation": "The harmonic mean of two numbers is always ≤ their arithmetic mean, with equality only when they are equal. It drops sharply when one value is much smaller than the other, ensuring that a model must have both reasonable precision AND recall to get a good F1 score."}, {"question": "What is the F-beta score, and how does beta affect the metric?", "options": ["F-beta is the arithmetic mean of precision and recall weighted by beta", "F-beta generalizes F1: beta > 1 favors recall (penalizes missed positives more), beta < 1 favors precision (penalizes false alarms more), and beta = 1 recovers F1", "F-beta controls the threshold for converting probabilities to predictions", "F-beta is the same as F1 but normalized to [0, 1]"], "correct": 1, "explanation": "F_β = (1+β²) · (Precision · Recall) / (β² · Precision + Recall). When β > 1, recall is weighted more heavily (useful for disease screening). When β < 1, precision is weighted more (useful for spam filtering). β = 1 gives equal weight to both."}]'></div>

<div class="flashcard-deck" data-deck-id="classification-metrics" data-cards='[{"front": "What key problem does accuracy have on imbalanced datasets?", "back": "Accuracy can be misleading because a model predicting the majority class for every input can achieve very high accuracy while completely failing to detect the minority class, making it useless for fraud detection or rare disease diagnosis."}, {"front": "How do precision and recall differ in what they measure?", "back": "Precision measures what fraction of predicted positives are correct, penalizing false positives. Recall measures what fraction of actual positives were caught, penalizing false negatives. They trade off against each other."}, {"front": "What does AUC-ROC measure and what range does it take?", "back": "AUC-ROC measures the probability that the model ranks a random positive example higher than a random negative example. It ranges from 0.5 for a random classifier to 1.0 for a perfect classifier."}, {"front": "When should you prefer PR-AUC over ROC-AUC?", "back": "PR-AUC is preferred on heavily imbalanced datasets where negatives dominate. ROC curves can look deceptively good because the false positive rate denominator is huge, while PR curves focus only on the positive class."}, {"front": "What is the F1 score and why is the harmonic mean used?", "back": "F1 is the harmonic mean of precision and recall. The harmonic mean collapses toward zero when either metric is poor, unlike the arithmetic mean, ensuring the model must be decent at both to score well."}, {"front": "What is a common mistake when interpreting AUC-ROC?", "back": "Confusing AUC-ROC with accuracy. AUC measures ranking quality across all thresholds, not classification correctness at a specific threshold. Two models can have the same AUC but very different PR curves."}]'></div>


