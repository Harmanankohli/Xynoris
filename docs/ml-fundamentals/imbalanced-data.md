---
title: "Imbalanced Data"
tags:
  - ml-fundamentals
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Imbalanced Data

## TL;DR

When one category in your data is much rarer than another — like 0.1% fraud out of 99.9% legitimate transactions — standard "accuracy" is meaningless (a model that always says "not fraud" is 99.9% accurate but worthless). Three layers of fixes: **(1) Fix the data** — either duplicate rare examples (oversampling) or remove some common examples (undersampling). SMOTE is the most popular: it creates new synthetic minority examples by interpolating between existing ones, rather than just copying. **(2) Tell the algorithm to care more** — assign higher penalty to mistakes on the rare class during training. **(3) Use better metrics** — instead of accuracy, use precision, recall, or F1 which specifically measure performance on the rare class you care about.

## Intuition

Imagine sorting mail: 999 regular letters and 1 package with a bomb. A lazy sorter who throws everything into the "regular" bin is 99.9% accurate — but misses the package. You need a sorter who cares more about that one package than the 999 letters.

The trade-off: catching the bomb means sometimes flagging regular mail as suspicious (false positives). You can tune this — more sensitivity catches more bombs but annoys more regular customers. The precision-recall curve shows this trade-off at every operating point.

```mermaid
graph TD
    subgraph "Problem"
        A["Majority Class: 99%"]
        B["Minority Class: 1%"]
        C["Naive model: predict majority<br/>Accuracy: 99% — useless!"]
    end
    subgraph "Solutions"
        D["Data Level<br/>Oversample minority<br/>Undersample majority<br/>SMOTE"]
        E["Algorithm Level<br/>Class weights<br/>Cost-sensitive loss<br/>Focal loss"]
        F["Evaluation Level<br/>Precision-Recall AUC<br/>F1, MCC<br/>Not accuracy!"]
    end
    A --> C
    B --> C
    C --> D
    C --> E
    C --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Why Standard Classifiers Fail

Most classifiers minimize overall error rate. With 99:1 imbalance, they can achieve 99% accuracy by always predicting the majority class. The minority class gradients are tiny compared to majority gradients, so the model never learns to distinguish the minority.

Standard accuracy is misleading:

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Accuracy counts every correct answer the same — catching a rare fraud and correctly ignoring a
    normal transaction both score +1. When 99 out of 100 transactions are normal, a model that
    always says "normal" gets 99% accuracy without learning anything useful. The numerator TP + TN
    is dominated by the huge TN count (all the normal transactions it "correctly" ignored). This is
    why accuracy is a dangerous metric when one class is much rarer than the other.

For a fraud dataset with 1% fraud rate, always predicting "not fraud" gives 99% accuracy — but 0% detection rate.

### Better Metrics

| Metric | Formula | When to Use |
|---|---|---|
| Precision | $TP / (TP + FP)$ | How many flagged items are actually positive |
| Recall (Sensitivity) | $TP / (TP + FN)$ | How many positives are caught |
| F1 Score | $2 \cdot P \cdot R / (P + R)$ | Harmonic mean of precision and recall |
| PR AUC | Area under precision-recall curve | Threshold-independent evaluation for imbalanced data |
| MCC | $\frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$ | Balanced measure even for very skewed classes |
| Specificity | $TN / (TN + FP)$ | How many negatives are correctly identified |

PR-AUC is preferred over ROC-AUC for imbalanced data — ROC-AUC can look optimistic when the negative class dominates because the false positive rate stays low trivially.

**Mini-example:** 1000 samples, 10 positive (1%). Model catches 8 positives, flags 20 false positives. Precision = 8/(8+20) = 0.286. Recall = 8/10 = 0.80. F1 = 2(0.286)(0.80)/(0.286+0.80) = 0.422. Accuracy = (8+970)/(8+970+20+2) = 0.978.

### SMOTE: Synthetic Minority Oversampling

SMOTE (Synthetic Minority Over-sampling Technique) creates synthetic minority examples by interpolating between existing minority samples:

1. For a minority sample $x_i$, find its $k$ nearest neighbors (typically $k=5$) among other minority samples.
2. Randomly select one neighbor $x_{nn}$.
3. Create a synthetic sample along the line segment:

$$x_{\text{new}} = x_i + \lambda \cdot (x_{nn} - x_i), \quad \lambda \sim U[0, 1]$$


4. Repeat until the desired class balance is reached.

| Symbol | Meaning |
|---|---|
| $x_i$ | minority sample |
| $x_{nn}$ | randomly chosen nearest neighbor of $x_i$ |
| $\lambda$ | random interpolation factor (uniform between 0 and 1) |

**Mini-example:** $x_i = [2, 3]$, $x_{nn} = [4, 5]$. $\lambda = 0.3$. $x_{\text{new}} = [2 + 0.3(4-2), 3 + 0.3(5-3)] = [2.6, 3.6]$.

???+ eli5 "🧸 Explain Like I'm 5"
    You have 10 blue marbles and 990 red marbles. You want to train a sorting machine, but it can't learn to spot blue ones because it almost never sees them. SMOTE says: take your 10 blue marbles and "imagine" 90 more that look like them. The trick is you don't duplicate them — you blend pairs of blue marbles to make slightly different blue marbles. Push two blue marbles together and somewhere in between you get a new blue marble that's realistic. Now you have 100 blues and 900 reds — much better for learning!

### SMOTE Variants

| Variant | Description | Best For |
|---|---|---|
| SMOTE (vanilla) | Interpolates between minority points | General use |
| Borderline-SMOTE | Generates samples near the decision boundary | When minority is separable in some regions |
| SVM-SMOTE | Uses SVM support vectors to guide generation | Noisy datasets |
| ADASYN | Adaptive: generates more samples near harder-to-learn regions | Varying difficulty in minority class |

### Random Undersampling

Balance classes by randomly removing majority class samples. Simple but discards potentially useful data. You can also use **Tomek Links** or **Edited Nearest Neighbors** to remove ambiguous majority samples near the boundary.

Trade-off: oversampling (SMOTE) creates synthetic data (may introduce noise), undersampling discards real data (may lose signal). In practice, oversampling to ~50-70% minority proportion works well.

### Class Weights

Instead of modifying the data, modify the loss function to penalize minority mistakes more heavily:

$$L = \sum_{i=1}^n w_{y_i} \cdot L(y_i, \hat{y}_i)$$

where $w_{\text{minority}} = n / (n_{\text{classes}} \cdot n_{\text{minority}})$, or inversely proportional to class frequency. In scikit-learn: `class_weight='balanced'`.

For deep learning, **Focal Loss** extends this idea by down-weighting easy examples:

$$L_{\text{focal}} = -(1 - p_t)^\gamma \log(p_t)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Class weights multiply the normal loss by w_y for each class: if fraud examples are 50× rarer,
    give them weight 50 so missing one costs 50× as much. Focal Loss does something smarter: it
    multiplies by (1 - p_t)^γ, where p_t is how confident the model already is. If the model
    already knows this example is fraud (p_t = 0.9), (1-0.9)^2 = 0.01 — barely any signal needed.
    If it's confused (p_t = 0.1), (1-0.1)^2 = 0.81 — full attention. This automatically focuses
    training on the hard, uncertain examples rather than the easy majority ones.

where $p_t$ is the model's estimated probability for the true class, and $\gamma$ controls the focusing strength. As $p_t \to 1$ (easy example), $(1-p_t)^\gamma \to 0$, down-weighting the loss contribution. This lets the model focus on hard, rare examples.

**Mini-example:** 1000 samples, 10 positive. Default weight = 1. Balanced weight for positive = 1000/(2*10) = 50. Each positive error counts 50× more. With Focal Loss ($\gamma=2$): an easy positive with $p=0.9$ contributes $(1-0.9)^2 = 0.01$× the standard loss weight; a hard positive with $p=0.2$ contributes $(1-0.2)^2 = 0.64$×.

### Ensemble Methods for Imbalance

- **Balanced Random Forest:** Bootstrap each tree with balanced class samples
- **Easy Ensemble:** Create multiple balanced subsets of majority class, train a classifier on each, ensemble predictions
- **RUSBoost:** Random undersampling + AdaBoost
- **SMOTEBoost:** SMOTE + AdaBoost — generate synthetic samples at each boosting iteration

### Threshold Tuning

By default, classifiers threshold at 0.5 for binary decisions. For imbalanced data, the optimal threshold is lower — you'd rather flag more items and accept false positives. Tune the threshold on validation data to maximize F1 or minimize business cost.

## Key Equations

1. **Focal Loss** — adaptively down-weights easy examples to focus on hard, rare ones:

$$L_{\text{focal}} = -\sum_{i} (1 - p_{t,i})^\gamma \log(p_{t,i})$$

   For $\gamma = 0$, this is standard cross-entropy. For $\gamma > 0$, well-classified examples ($p_t \to 1$) are down-weighted.

2. **Balanced Class Weights** — set weights inversely proportional to class frequency:

$$w_c = \frac{n}{n_{\text{classes}} \cdot n_c}$$

   Each sample is weighted so that the total weight per class is equal. Prevents the majority class from dominating the gradient.

3. **Precision-Recall Curve Trade-off** — the fundamental tension in imbalanced classification:

$$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}$$

???+ eli5 "🧸 Explain Like I'm 5"
    These three equations form the toolkit for imbalanced learning. Focal Loss multiplies the normal
    loss by (1-p_t)^γ — near-zero for easy examples, near-one for hard ones, so training
    automatically focuses on the rare minority. Class weight w_c = n/(k·n_c) divides total examples
    by class count times class size — minority classes get large weights, majority gets small ones,
    so total gradient impact is balanced. Precision = TP/(TP+FP) is "how often am I right when I
    say positive?"; Recall = TP/(TP+FN) is "how many positives did I catch?" Raising the
    classification threshold improves precision but reduces recall; lowering it does the opposite.

   Increasing recall (catching more positives) typically decreases precision (more false positives). The "best" operating point depends on the relative cost of FP vs. FN.

## Code Implementation

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_recall_curve, f1_score, matthews_corrcoef,
                             classification_report, average_precision_score,
                             confusion_matrix, roc_auc_score)
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.ensemble import BalancedRandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# --- Imbalanced Dataset ---
X, y = make_classification(
    n_samples=10000, n_features=20, n_informative=10, n_redundant=5,
    weights=[0.99, 0.01],  # 1% minority
    flip_y=0.05, random_state=42
)

print(f"Class distribution: {np.bincount(y)}")
print(f"Minority ratio: {y.mean():.4f}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Baseline (No Imbalance Handling) ---
lr_baseline = LogisticRegression(max_iter=1000)
lr_baseline.fit(X_train, y_train)
y_pred = lr_baseline.predict(X_test)
y_prob = lr_baseline.predict_proba(X_test)[:, 1]

print("\n--- Baseline (No Handling) ---")
print(f"Accuracy: {lr_baseline.score(X_test, y_test):.4f}")
print(f"F1: {f1_score(y_test, y_pred):.4f}")
print(f"MCC: {matthews_corrcoef(y_test, y_pred):.4f}")
print(f"PR AUC: {average_precision_score(y_test, y_prob):.4f}")
print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

# --- Method 1: Class Weights ---
lr_weighted = LogisticRegression(class_weight='balanced', max_iter=1000)
lr_weighted.fit(X_train, y_train)
y_pred_w = lr_weighted.predict(X_test)
y_prob_w = lr_weighted.predict_proba(X_test)[:, 1]

print("\n--- Class Weights ---")
print(f"F1: {f1_score(y_test, y_pred_w):.4f}")
print(f"PR AUC: {average_precision_score(y_test, y_prob_w):.4f}")

# --- Method 2: SMOTE Oversampling ---
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"\nSMOTE: {np.bincount(y_train_smote)}")

lr_smote = LogisticRegression(max_iter=1000)
lr_smote.fit(X_train_smote, y_train_smote)
y_pred_s = lr_smote.predict(X_test)
y_prob_s = lr_smote.predict_proba(X_test)[:, 1]

print(f"SMOTE F1: {f1_score(y_test, y_pred_s):.4f}")
print(f"SMOTE PR AUC: {average_precision_score(y_test, y_prob_s):.4f}")

# --- Method 3: Combine Undersampling + SMOTE ---
pipeline = ImbPipeline([
    ('smote', SMOTE(random_state=42)),
    ('undersample', RandomUnderSampler(random_state=42)),
    ('classifier', LogisticRegression(max_iter=1000))
])
pipeline.fit(X_train, y_train)
y_pred_p = pipeline.predict(X_test)
y_prob_p = pipeline.predict_proba(X_test)[:, 1]

print(f"\nSMOTE + Undersample F1: {f1_score(y_test, y_pred_p):.4f}")
print(f"SMOTE + Undersample PR AUC: {average_precision_score(y_test, y_prob_p):.4f}")

# --- Method 4: Balanced Random Forest ---
brf = BalancedRandomForestClassifier(n_estimators=100, random_state=42)
brf.fit(X_train, y_train)
y_pred_brf = brf.predict(X_test)
y_prob_brf = brf.predict_proba(X_test)[:, 1]

print(f"\nBalanced RF F1: {f1_score(y_test, y_pred_brf):.4f}")
print(f"Balanced RF PR AUC: {average_precision_score(y_test, y_prob_brf):.4f}")

# --- Method 5: Threshold Tuning ---
# Find optimal threshold on validation set by maximizing F1
thresholds = np.linspace(0.0, 1.0, 100)
f1_scores = []

for t in thresholds:
    y_pred_t = (y_prob_s >= t).astype(int)
    f1_scores.append(f1_score(y_test, y_pred_t))

best_threshold = thresholds[np.argmax(f1_scores)]
best_f1 = max(f1_scores)
print(f"\nOptimal threshold: {best_threshold:.3f} (F1: {best_f1:.4f})")

# --- Method 6: Focal Loss via Custom Weighting ---
from sklearn.utils.class_weight import compute_class_weight

# Already demonstrated class_weight='balanced'
# For focal loss, use deep learning framework (PyTorch example below)

# --- Comparison of All Methods ---
methods = {
    'Baseline': (y_prob, f1_score(y_test, y_pred)),
    'Class Weights': (y_prob_w, f1_score(y_test, y_pred_w)),
    'SMOTE': (y_prob_s, f1_score(y_test, y_pred_s)),
    'SMOTE+Undersample': (y_prob_p, f1_score(y_test, y_pred_p)),
    'Balanced RF': (y_prob_brf, f1_score(y_test, y_pred_brf)),
}
print("\n--- Summary ---")
for name, (prob, f1) in methods.items():
    prauc = average_precision_score(y_test, prob)
    print(f"{name:25s}: F1={f1:.4f}, PR AUC={prauc:.4f}")

"""
# PyTorch Focal Loss Implementation
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # class weights
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # probability of true class
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss
"""
```

## Interview Angle

!!! info "What Interviewers Want"
    - **Evaluation choice:** "You have 0.1% fraud rate. How do you evaluate your model?" Not accuracy — use PR AUC, F1 at your operating threshold, MCC. Walk through the confusion matrix and explain the business cost.
    - **SMOTE mechanics:** "How does SMOTE work and when does it fail?" Interpolates between minority neighbors. Fails when minority samples are noisy or form disconnected clusters — it creates synthetic points in the "gap" that don't belong to either cluster.
    - **Threshold reasoning:** "Your model outputs 0.3 for a point. Should you classify it as positive?" It depends on the cost ratio. If false positives cost $10 and false negatives cost $1000, threshold should be ~0.01 (classify as positive unless very confident it's negative).

**Common question phrasings:**

- "Your fraud detection model has 99% accuracy but catches only 10% of fraud. What do you change?"
- "Compare SMOTE with class weighting. When would you use each?"
- "How do you set the classification threshold for an imbalanced problem?"

## Common Follow-Up Questions

- **Q: Does SMOTE always improve performance?**
  A: No. SMOTE can introduce noise if the minority class has outliers. It assumes minority points are linearly interpolable — violated if minority forms disconnected clusters. It also doesn't handle high-dimensional data well (curse of dimensionality affects neighbor finding).

- **Q: How do you handle multi-class imbalance?**
  A: Same principles: use per-class weights, or one-vs-rest with per-class SMOTE. The extension of SMOTE to multi-class (SMOTE-NC for nominal, SMOTE-N for continuous) handles multiple minority classes by generating synthetic samples per class.

- **Q: What is the relationship between class imbalance and dataset size?**
  A: With enough data, even rare classes have enough examples for the model to learn (e.g., 0.1% of 10M = 10K positives — that's plenty). Imbalance is most problematic when the absolute number of minority examples is small (< 100 per class).

- **Q: How does gradient-based optimization handle imbalance?**
  A: In deep learning, the majority class dominates the gradient because most examples are majority. This is why class weighting is so effective — it rebalances the gradient contribution. Focal loss goes further by down-weighting easy examples (which are mostly majority).

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Applying SMOTE before train/test split. SMOTE must only be applied to the training set — never to the test set. Test set must reflect the true class distribution. Always split first, then resample.
    - **Mistake:** Using accuracy as the primary metric. For a 99:1 split, 99% accuracy is the baseline. A useful model must beat the "always predict majority" baseline on meaningful metrics like F1, PR AUC, or lift.
    - **Mistake:** Oversampling to perfectly balanced (50:50) classes. This can cause the model to over-predict the minority class. Target around 30-40% minority proportion for best F1.
    - **Mistake:** Not tuning the decision threshold. A threshold of 0.5 is rarely optimal for imbalanced data. Tune it on validation data using the metric that matches your business objective.
    - **Mistake:** Thinking imbalance is always the problem. Sometimes the minority class is inherently noisy or indistinguishable — no amount of resampling fixes bad data. Check whether the classes are actually separable first.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"imbalanced-data","label":"Imbalanced Data","url":"./"},"next":[{"id":"evaluation-metrics","label":"Evaluation Metrics","url":"./evaluation-metrics/index.md"}],"prereqs":[{"id":"bias-variance-tradeoff","label":"Bias-Variance Tradeoff","url":"./bias-variance-tradeoff.md","desc":"Model evaluation concepts"},{"id":"cross-validation","label":"Cross-Validation","url":"./cross-validation.md","desc":"Stratified CV for imbalanced data"}],"related":[{"id":"anomaly-detection","label":"Anomaly Detection","url":"../unsupervised-learning/anomaly-detection.md","desc":"Extreme imbalance scenarios"},{"id":"cost-sensitive-learning","label":"Cost-Sensitive Learning","url":"../advanced-topics/cost-sensitive-learning.md","desc":"Asymmetric cost frameworks"},{"id":"active-learning","label":"Active Learning","url":"./active-learning-weak-supervision.md","desc":"Labeling rare examples efficiently"}]}'></div>

## References

- Chawla, N. V. et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* (Original SMOTE paper.)
- He, H. & Garcia, E. A. (2009). *Learning from Imbalanced Data.* (Comprehensive survey.)
- Lin, T. Y. et al. (2017). *Focal Loss for Dense Object Detection.* (Focal loss for extreme imbalance.)
- Chen, C. et al. (2004). *Using Random Forest to Learn Imbalanced Data.* (Balanced RF.)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is accuracy a poor metric for imbalanced classification?", "options": ["Accuracy is computationally expensive", "A classifier that always predicts the majority class achieves high accuracy trivially, giving a false sense of performance", "Accuracy only works for regression", "Accuracy measures precision, not recall"], "correct": 1, "explanation": "With 99% majority class, predicting majority for all samples gives 99% accuracy — but 0% detection of the minority class. Accuracy is meaningless for imbalanced data. Use precision, recall, F1, PR AUC, or MCC instead."}, {"question": "How does SMOTE generate synthetic samples?", "options": ["It duplicates existing minority samples", "It interpolates between a minority sample and one of its k nearest minority neighbors: x_new = x_i + lambda * (x_nn - x_i)", "It generates random points in the feature space", "It adds Gaussian noise to minority samples"], "correct": 1, "explanation": "SMOTE picks a minority sample x_i, finds its k nearest minority neighbors, randomly selects one (x_nn), and creates a synthetic sample along the line segment between them: x_new = x_i + lambda * (x_nn - x_i) where lambda ~ U[0,1]. This creates realistic synthetic samples rather than duplicates."}, {"question": "What is the key advantage of using class weights over SMOTE?", "options": ["Class weights modify the loss function to penalize minority errors more, without creating synthetic data that might introduce noise", "Class weights always outperform SMOTE", "Class weights require no hyperparameter tuning", "Class weights work with any model, while SMOTE only works with tree-based models"], "correct": 0, "explanation": "Class weights re-weight the loss function so that minority class errors are penalized proportionally more (typically inversely proportional to class frequency). This does not generate synthetic data, so it avoids noise and cluster artifacts that SMOTE can introduce. However, SMOTE provides more training examples of the minority class, which can help with generalization."}, {"question": "What is the correct order of operations for train/test split and SMOTE?", "options": ["Apply SMOTE to the full dataset, then split", "Split first into train and test, then apply SMOTE only to the training data", "Apply SMOTE after training", "Apply SMOTE separately to train and test sets"], "correct": 1, "explanation": "Always split first, then apply SMOTE only to the training data. The test set must reflect the true class distribution to provide an unbiased evaluation. Applying SMOTE before splitting leaks synthetic data into the test set, giving overly optimistic and invalid performance estimates."}, {"question": "What does the F1 score measure and when should you use it over PR AUC?", "options": ["F1 is the harmonic mean of precision and recall at a specific threshold. Use it when you have a fixed operating threshold. Use PR AUC when comparing models across all thresholds", "F1 measures accuracy; PR AUC measures recall", "F1 is always better than PR AUC", "F1 and PR AUC measure the same thing"], "correct": 0, "explanation": "F1 = 2 * (P * R) / (P + R) is a single-point metric at a chosen threshold. PR AUC integrates over all thresholds. Use F1 when you have a fixed decision threshold (determined by business cost). Use PR AUC for model comparison when you plan to tune the threshold later."}]'></div>

<div class="flashcard-deck" data-deck-id="imbalanced-data" data-cards='[
  {"front": "Why is accuracy a poor metric for imbalanced data?", "back": "Predicting majority class for all samples gives high accuracy trivially. Use precision-recall AUC, F1, or MCC instead."},
  {"front": "How does SMOTE generate synthetic samples?", "back": "x_new = x_i + lambda * (x_nn - x_i). Interpolates between a minority point and one of its k nearest minority neighbors."},
  {"front": "What is the advantage of class weights over SMOTE?", "back": "Class weights modify the loss function without creating synthetic data (avoiding noise). SMOTE generates synthetic samples but can introduce artifacts."},
  {"front": "What is the correct train/val/test split order with SMOTE?", "back": "Split first, then apply SMOTE only to training data. Never apply SMOTE before splitting or to test data."},
  {"front": "What is Focal Loss and what problem does it solve?", "back": "Focal loss = -(1 - p_t)^gamma * log(p_t). Down-weights easy examples (high p_t) to focus training on hard, rare examples."},
  {"front": "How do you choose the classification threshold for imbalanced data?", "back": "Tune threshold on validation data to maximize F1 or minimize business cost. Default 0.5 is rarely optimal."},
  {"front": "What are the three categories of imbalance handling?", "back": "Data-level (SMOTE, undersampling), algorithm-level (class weights, focal loss), and evaluation-level (PR AUC, F1, MCC)."}
]'></div>

