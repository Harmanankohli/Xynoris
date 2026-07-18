---
title: ML Fundamentals
tags:
  - ml-fundamentals
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# ML Fundamentals

## Section Map

```mermaid
flowchart LR
    ROOT["ML Fundamentals"]

    subgraph SG0["Supervised Learning"]
        N0_0["Linear & Logistic Regression"]
        N0_1["Decision Trees & Ensembles"]
        N0_2["SVMs & Naive Bayes"]
    end

    subgraph SG1["Unsupervised Learning"]
        N1_0["Clustering"]
        N1_1["Dimensionality Reduction"]
        N1_2["Anomaly Detection"]
    end

    subgraph SG2["Evaluation Metrics"]
        N2_0["Classification"]
        N2_1["Regression"]
        N2_2["Ranking"]
        N2_3["Calibration"]
    end

    subgraph SG3["Feature Engineering"]
        N3_0["Selection"]
        N3_1["Transformation"]
        N3_2["Missing Data"]
        N3_3["Encoding"]
    end

    subgraph SG4["Core Concepts"]
        N4_0["Bias-Variance"]
        N4_1["Regularization"]
        N4_2["Cross-Validation"]
        N4_3["Hyperparameter Tuning"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

The core building blocks of machine learning — the algorithms, concepts, and evaluation techniques that underpin every ML system. This section covers supervised learning, unsupervised learning, evaluation metrics, feature engineering, and the foundational concepts (bias-variance, regularization, cross-validation) that interviewers expect you to know cold.

## Why This Section Matters

Every ML interview — whether at a startup or FAANG — starts here. System design questions assume you know these concepts. Coding rounds test whether you can implement them. Behavioral rounds ask you to reason about trade-offs between them. Skipping this section is building on sand.

!!! tip "Interview Reality"
    At top companies, ML fundamentals questions aren't warm-ups — they're filters. A weak answer on "explain bias-variance tradeoff" or "when would you use precision vs. recall" can end a loop early.

## Recently Added

- [Causal Inference Fundamentals](causal-inference/causal-inference-fundamentals.md) — DAGs, confounders, do-calculus, and uplift modeling
- [ML Comparisons](comparisons/index.md) — Boosting vs. deep learning, batch vs. online learning, SQL vs. NoSQL
- [ML Fairness & Bias](fairness-and-bias.md) — Fairness definitions, bias sources, mitigation strategies
- [Active Learning & Weak Supervision](active-learning-weak-supervision.md) — Label efficiency strategies
- [Privacy-Preserving ML](privacy-preserving-ml.md) — Differential privacy, federated learning, secure computation
- [Uncertainty Quantification](uncertainty-quantification.md) — Epistemic vs. aleatoric uncertainty, Bayesian methods, calibration

## Self-Assessment

Can you answer these confidently? If yes, you may only need targeted review:

1. **When would you choose precision over recall, and vice versa?**
   → [Classification Metrics](evaluation-metrics/classification-metrics.md)

2. **What's the difference between L1 and L2 regularization? When would you use each?**
   → [Regularization](regularization.md)

3. **How does gradient boosting differ from random forests?**
   → [Gradient Boosting](supervised-learning/gradient-boosting.md)

4. **How do you handle features with missing values without throwing away data?**
   → [Handling Missing Data](feature-engineering/handling-missing-data.md)

5. **What's the difference between K-Means and DBSCAN? When would you pick one over the other?**
   → [Clustering](unsupervised-learning/clustering.md)

```mermaid
flowchart LR
    ROOT["ML Fundamentals"]

    subgraph SG0["Supervised Learning"]
        N0_0["Regression"]
        N0_1["Classification"]
        N0_2["Ensemble Methods"]
    end

    subgraph SG1["Unsupervised Learning"]
        N1_0["Clustering"]
        N1_1["Dimensionality Reduction"]
    end

    subgraph SG2["Evaluation Metrics"]
        N2_0["Classification"]
        N2_1["Regression"]
        N2_2["Ranking"]
    end

    subgraph SG3["Feature Engineering"]
        N3_0["Selection"]
        N3_1["Transformation"]
    end

    subgraph SG4["Core Concepts"]
        N4_0["Bias-Variance"]
        N4_1["Regularization"]
        N4_2["Cross-Validation"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Subsections

### [:material-school: Supervised Learning](supervised-learning/linear-regression.md)

The workhorses of ML. These are the models that power most production systems — from logistic regression for CTR prediction to gradient boosting for fraud detection to SVMs for text classification.

**Key takeaway:** Understand the loss function, optimization method, and bias-variance profile of each model. Interviewers will ask "why this model and not that one?"

**Pages:**

- [Linear Regression](supervised-learning/linear-regression.md) — OLS, gradient descent, closed-form solution
- [Logistic Regression](supervised-learning/logistic-regression.md) — Sigmoid, cross-entropy, decision boundaries
- [Decision Trees & Random Forests](supervised-learning/decision-trees-random-forests.md) — Splitting criteria, ensemble methods, feature importance
- [Support Vector Machines](supervised-learning/svms.md) — Margin maximization, kernels, the kernel trick
- [Gradient Boosting](supervised-learning/gradient-boosting.md) — XGBoost, LightGBM, CatBoost, the industry workhorse
- [Naive Bayes](supervised-learning/naive-bayes.md) — Generative models, conditional independence, text classification

---

### [:material-chart-scatter-plot: Unsupervised Learning](unsupervised-learning/clustering.md)

Finding structure in unlabeled data. Clustering for segmentation, dimensionality reduction for visualization and feature extraction, anomaly detection for fraud and monitoring.

**Key takeaway:** PCA is eigendecomposition of the covariance matrix. K-Means minimizes within-cluster variance. These connections to linear algebra and optimization come up in interviews.

**Pages:**

- [Clustering](unsupervised-learning/clustering.md) — K-Means, DBSCAN, Hierarchical, evaluation metrics
- [Dimensionality Reduction](unsupervised-learning/dimensionality-reduction.md) — PCA, t-SNE, UMAP, when to use each
- [Anomaly Detection](unsupervised-learning/anomaly-detection.md) — Isolation Forest, LOF, autoencoders for anomaly detection

---

### [:material-chart-bar: Evaluation Metrics](evaluation-metrics/classification-metrics.md)

Choosing the right metric is half the battle. A model optimized for the wrong metric will look great in offline evaluation and fail in production. These pages cover when to use which metric and why.

**Key takeaway:** For imbalanced classification, AUC-ROC can be misleading — use PR-AUC instead. For ranking, NDCG matters more than accuracy. For regression, know when MSE vs. MAE is appropriate.

**Pages:**

- [Classification Metrics](evaluation-metrics/classification-metrics.md) — Precision, recall, F1, AUC-ROC, PR-AUC
- [Regression Metrics](evaluation-metrics/regression-metrics.md) — MSE, MAE, R², MAPE, Huber loss
- [Ranking Metrics](evaluation-metrics/ranking-metrics.md) — NDCG, MAP, MRR, interleaving
- [Calibration](evaluation-metrics/calibration.md) — Reliability diagrams, Brier score, Platt scaling

---

### [:material-wrench: Feature Engineering](feature-engineering/feature-selection.md)

"Garbage in, garbage out" — feature quality often matters more than model choice. These pages cover how to select, transform, and handle features in production ML systems.

**Key takeaway:** Feature engineering is where domain knowledge meets ML. The best features often come from understanding the problem, not from the fanciest algorithm.

**Pages:**

- [Feature Selection](feature-engineering/feature-selection.md) — Filter, wrapper, embedded methods, importance scores
- [Feature Transformation](feature-engineering/feature-transformation.md) — Scaling, log transforms, polynomial features
- [Handling Missing Data](feature-engineering/handling-missing-data.md) — Imputation strategies, missingness as a feature
- [Encoding Categorical Variables](feature-engineering/encoding-categorical.md) — One-hot, target encoding, embeddings

---

### [:material-cog: Core Concepts](bias-variance-tradeoff.md)

The foundational ideas that connect everything else. Bias-variance tradeoff explains why models underfit or overfit. Regularization controls complexity. Cross-validation estimates generalization. Hyperparameter tuning finds the best configuration.

**Key takeaway:** Every model choice is a bias-variance tradeoff. More complex models reduce bias but increase variance. Regularization adds bias to reduce variance. Understanding this triangle is the key to ML intuition.

**Pages:**

- [Bias-Variance Tradeoff](bias-variance-tradeoff.md) — Decomposing error, underfitting vs. overfitting
- [Regularization](regularization.md) — L1, L2, elastic net, dropout as regularization
- [Cross-Validation](cross-validation.md) — K-fold, stratified, time-series splits, nested CV
- [Hyperparameter Tuning](hyperparameter-tuning.md) — Grid search, random search, Bayesian optimization
- [Probabilistic Foundations](probabilistic-foundations.md) — Bayes' theorem, MLE, MAP, probability distributions

## Recommended Reading Order

1. **Core Concepts** — bias-variance, regularization, cross-validation (foundational to everything)
2. **Supervised Learning** — start with linear/logistic regression, then trees, then boosting
3. **Evaluation Metrics** — understand how to measure before optimizing
4. **Feature Engineering** — practical skills that complement any model
5. **Unsupervised Learning** — clustering, dimensionality reduction, anomaly detection

## Connections to Other Sections

<div class="topic-nav" data-graph='{"current":{"id":"ml-fundamentals","label":"ML Fundamentals","url":"./"},"related":[{"id":"gradient-boosting","label":"Gradient Boosting","url":"../coding/implement-from-scratch/decision-tree.md","desc":"Implement from Scratch"},{"id":"pca","label":"Dimensionality Reduction (PCA)","url":"../math-foundations/linear-algebra/eigendecomposition.md","desc":"Eigendecomposition, SVD"},{"id":"classification-metrics","label":"Classification Metrics","url":"../math-foundations/information-theory/entropy-kl-divergence.md","desc":"Entropy &amp; KL Divergence"},{"id":"regularization","label":"Regularization","url":"../math-foundations/calculus/multivariable-calculus.md","desc":"Lagrange Multipliers, MLE/MAP"},{"id":"probabilistic-foundations","label":"Probabilistic Foundations","url":"../math-foundations/probability-statistics/probability-fundamentals.md","desc":"Probability Fundamentals"},{"id":"feature-engineering","label":"Feature Engineering","url":"../ml-system-design/framework/feature-engineering-at-scale.md","desc":"Feature Engineering at Scale"},{"id":"ab-testing","label":"A/B Testing Metrics","url":"../math-foundations/probability-statistics/hypothesis-testing.md","desc":"Hypothesis Testing"}]}'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are ML fundamentals questions considered filters at top companies?", "options": ["They are the hardest questions to answer", "They test whether candidates can implement algorithms from scratch", "Weak answers on core concepts like bias-variance tradeoff or precision vs recall can end an interview loop early", "They determine salary level"], "correct": 2, "explanation": "At top companies, ML fundamentals questions are not warm-ups — they are filters. A weak answer on foundational concepts like \"explain bias-variance tradeoff\" or \"when would you use precision vs. recall\" signals insufficient ML maturity and can end an interview loop early. These concepts are so fundamental that struggling with them raises concerns about the candidate\\&#39;s ability to handle more complex topics."}, {"question": "What is the key mathematical insight behind PCA (Principal Component Analysis)?", "options": ["PCA minimizes reconstruction error", "PCA is eigendecomposition of the covariance matrix", "PCA uses gradient descent to find components", "PCA maximizes variance in all directions"], "correct": 1, "explanation": "PCA is eigendecomposition of the covariance matrix. The eigenvectors become the principal components (directions of maximum variance), and the eigenvalues indicate how much variance each component captures. This mathematical connection between linear algebra and dimensionality reduction is a common interview topic."}, {"question": "For imbalanced classification problems, why can AUC-ROC be misleading?", "options": ["It cannot handle multiple classes", "It weights false positives and false negatives equally, which can be problematic when one class dominates - use PR-AUC instead", "It requires probability calibration", "It is too sensitive to outliers"], "correct": 1, "explanation": "For imbalanced classification, AUC-ROC can be misleading because it treats false positives and false negatives symmetrically. When the negative class vastly outnumbers the positive class, a high AUC-ROC can be achieved even with poor precision on the minority class. PR-AUC (Precision-Recall AUC) is more appropriate for imbalanced datasets because it focuses on the positive class performance."}, {"question": "What is the fundamental insight of the bias-variance tradeoff?", "options": ["Complex models always perform better", "Every model choice trades off bias and variance - more complex models reduce bias but increase variance, while regularization adds bias to reduce variance", "Bias and variance are unrelated to model complexity", "Only neural networks have this tradeoff"], "correct": 1, "explanation": "Every model choice is a bias-variance tradeoff. More complex models reduce bias (they can fit more complex patterns) but increase variance (they are more sensitive to training data variations). Regularization adds bias (constrains the model) to reduce variance (makes it more stable). Understanding this triangle is the key to ML intuition and explains underfitting, overfitting, and the effect of regularization."}]'></div>
