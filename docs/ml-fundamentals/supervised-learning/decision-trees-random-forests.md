---
title: Decision Trees & Random Forests
tags:
  - ml-fundamentals
  - supervised-learning
  - decision-trees
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Decision Trees & Random Forests

## Tree Family

```mermaid
flowchart LR
    Tree["Decision Tree"] --> RF["Random Forest<br/>Bagging"]
    Tree --> GB["Gradient Boosting<br/>Boosting"]
    RF --> LowVar["Low Variance"]
    GB --> HighAcc["High Accuracy"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

A single decision tree is interpretable but noisy — it overfits to whatever data it saw first. Random Forests fix this by averaging hundreds of trees, each trained on a random subset of data and features, exploiting the wisdom-of-crowds principle. Together they form one of the most practical model families in ML: they handle mixed data types, require minimal preprocessing, and deliver strong out-of-the-box performance.

## Intuition

A decision tree is like a game of 20 Questions: at each step, you ask the most informative yes/no question to narrow down the answer. "Is income > $50K?" splits the data into two groups, and you repeat until each group is pure enough.

A Random Forest is like asking 100 different people to play 20 Questions independently — each person sees only a random subset of clues and a random subset of possible questions. Their collective vote is far more reliable than any single player.

## How It Works

### Decision Trees

**Building the Tree:**

At each node, the algorithm searches for the feature $j$ and threshold $t$ that produce the purest split:

$$\text{Find } (j, t) \text{ that minimizes } \frac{m_{\text{left}}}{m} G_{\text{left}} + \frac{m_{\text{right}}}{m} G_{\text{right}}$$

<!-- eli5-skip: explained in prose above -->

**Impurity Measures (for classification):**

- **Gini Impurity:** $G = 1 - \sum_{k=1}^{K} p_k^2$
- **Entropy (Information Gain):** $H = -\sum_{k=1}^{K} p_k \log_2(p_k)$

where $p_k$ is the proportion of class $k$ in the node.

For regression, the impurity measure is typically MSE: $\frac{1}{m}\sum(y_i - \bar{y})^2$.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is sorting data into ever-purer piles. Picture a stack of index cards, each a row; the tree builder is a librarian who keeps splitting it in two — 'income above 50K goes left, below goes right.' At each split it picks the feature **j** and threshold **t** that make the two resulting piles as 'pure' as possible. Purity is measured two ways: **Gini** asks how mixed the pile is (a one-class pile scores zero), and **Entropy** does the same job in information theory's language. The tree keeps splitting until every card reaches a leaf, and each leaf votes on the answer.

**Stopping Criteria:**
- Maximum depth reached
- Minimum samples per node
- No impurity improvement
- All samples in a node belong to one class

```mermaid
graph TD
    A[Root Node<br/>All Data] -->|Income > 50K?| B["Node: Age > 30?"]
    A -->|No| C["Node: Education?"]
    B -->|Yes| D["Leaf: Approve"]
    B -->|No| E["Leaf: Deny"]
    C -->|College| F["Leaf: Approve"]
    C -->|High School| G["Leaf: Deny"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Random Forests

Random Forests build on decision trees with two key sources of randomness:

1. **Bagging (Bootstrap Aggregating):** Each tree is trained on a random sample with replacement from the training set (same size).
2. **Random Feature Subsets:** At each split, only a random subset of $k$ features is considered (typically $k = \sqrt{n}$ for classification, $k = n/3$ for regression).

**Prediction:**
- Classification: majority vote across all trees
- Regression: average of all tree predictions

$$\hat{y}_{\text{forest}} = \frac{1}{T} \sum_{t=1}^{T} \hat{y}_t$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The goal is to average many weak trees into one dependable answer. Imagine 100 librarians each building their own tree, but each sees only a random shuffled copy of the cards and a random subset of features to split on, so one fixates on age while another fixates on income. When you ask for a prediction, every librarian votes and you take the majority. That averaging over **T** trees is why **ŷ_forest** is steadier than any single tree — individual mistakes cancel out. The 'bagging' part means each librarian draws from the same pile with replacement, so some cards repeat and some are left out; those unseen 'out-of-bag' cards give you a free validation check.

**Out-of-Bag (OOB) Error:**

Each tree is trained on ~63.2% of the data. The remaining ~36.8% (out-of-bag samples) serve as a built-in validation set for that tree. The OOB score aggregates these predictions and provides a free estimate of generalization error.

```mermaid
graph LR
    A[Training Data] --> B[Bootstrap Sample 1]
    A --> C[Bootstrap Sample 2]
    A --> D[Bootstrap Sample T]
    B --> E[Tree 1]
    C --> F[Tree 2]
    D --> G[Tree T]
    E --> H[Majority Vote / Average]
    F --> H
    G --> H
    H --> I[Final Prediction]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Key Hyperparameters

| Parameter | Decision Tree | Random Forest | Effect |
|-----------|--------------|---------------|--------|
| `max_depth` | Controls tree depth | Controls each tree's depth | Deeper = more complex, risk of overfitting |
| `min_samples_split` | Min samples to split a node | Same per tree | Higher = more conservative |
| `max_features` | N/A | Features per split | Lower = more decorrelation |
| `n_estimators` | N/A | Number of trees | More = better, diminishing returns |

## Math & Code

=== "Math"

    | Equation | Name | Variables |
    |----------|------|-----------|
    | $G = 1 - \sum_{k=1}^K p_k^2$ | Gini Impurity | $p_k$: fraction of class $k$ |
    | $H = -\sum_{k=1}^K p_k \log_2 p_k$ | Entropy | $p_k$: fraction of class $k$ |
    | $\text{IG} = H_{\text{parent}} - \frac{m_{\text{left}}}{m}H_{\text{left}} - \frac{m_{\text{right}}}{m}H_{\text{right}}$ | Information Gain | $m$: sample count |
    | $\hat{y} = \frac{1}{T}\sum_{t=1}^T h_t(\mathbf{x})$ | Forest Prediction | $T$: number of trees, $h_t$: tree $t$ |

=== "Code"

    ### Scikit-Learn

    ```python
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.datasets import make_classification
    import numpy as np
    import matplotlib.pyplot as plt

    # Generate data
    X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                               n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Decision Tree
    dt = DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42)
    dt.fit(X_train, y_train)
    print(f"Decision Tree Accuracy: {dt.score(X_test, y_test):.4f}")

    # Feature importance
    print(f"Feature importances: {dt.feature_importances_}")

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=10,
                                max_features='sqrt', oob_score=True, random_state=42)
    rf.fit(X_train, y_train)
    print(f"Random Forest Accuracy: {rf.score(X_test, y_test):.4f}")
    print(f"OOB Score: {rf.oob_score_:.4f}")

    # Feature importance comparison
    print(f"RF Feature importances: {rf.feature_importances_}")

    # Visualize a single tree
    plt.figure(figsize=(20, 10))
    plot_tree(dt, max_depth=3, feature_names=[f"X{i}" for i in range(10)],
              class_names=["0", "1"], filled=True, rounded=True)
    plt.tight_layout()
    plt.savefig("decision_tree.png", dpi=100)
    ```

    ### From Scratch

    ```python
    import numpy as np
    from collections import Counter

    class DecisionTreeScratch:
        def __init__(self, max_depth=10, min_samples_split=2, max_features=None):
            self.max_depth = max_depth
            self.min_samples_split = min_samples_split
            self.max_features = max_features

        def _gini(self, y):
            counts = np.bincount(y.astype(int))
            probs = counts / len(y)
            return 1 - np.sum(probs ** 2)

        def _best_split(self, X, y):
            m, n = X.shape
            best_gini = float('inf')
            best_idx, best_thresh = None, None

            features = np.random.choice(n, self.max_features or n, replace=False)

            for feat in features:
                thresholds = np.unique(X[:, feat])
                for thresh in thresholds:
                    left_mask = X[:, feat] <= thresh
                    right_mask = ~left_mask
                    if left_mask.sum() == 0 or right_mask.sum() == 0:
                        continue
                    gini = (left_mask.sum() * self._gini(y[left_mask]) +
                            right_mask.sum() * self._gini(y[right_mask])) / m
                    if gini < best_gini:
                        best_gini = gini
                        best_idx = feat
                        best_thresh = thresh
            return best_idx, best_thresh

        def _build_tree(self, X, y, depth=0):
            if (depth >= self.max_depth or len(y) < self.min_samples_split
                    or len(np.unique(y)) == 1):
                return {"leaf": True, "value": Counter(y).most_common(1)[0][0]}

            idx, thresh = self._best_split(X, y)
            if idx is None:
                return {"leaf": True, "value": Counter(y).most_common(1)[0][0]}

            left_mask = X[:, idx] <= thresh
            return {
                "leaf": False, "feature": idx, "threshold": thresh,
                "left": self._build_tree(X[left_mask], y[left_mask], depth + 1),
                "right": self._build_tree(X[~left_mask], y[~left_mask], depth + 1),
            }

        def fit(self, X, y):
            self.tree = self._build_tree(X, y)

        def _predict_one(self, x, node):
            if node["leaf"]:
                return node["value"]
            if x[node["feature"]] <= node["threshold"]:
                return self._predict_one(x, node["left"])
            return self._predict_one(x, node["right"])

        def predict(self, X):
            return np.array([self._predict_one(x, self.tree) for x in X])

    class RandomForestScratch:
        def __init__(self, n_trees=100, max_depth=10, max_features=None):
            self.n_trees = n_trees
            self.max_depth = max_depth
            self.max_features = max_features

        def fit(self, X, y):
            self.trees = []
            m = len(y)
            for _ in range(self.n_trees):
                indices = np.random.choice(m, m, replace=True)  # bootstrap
                tree = DecisionTreeScratch(self.max_depth, max_features=self.max_features)
                tree.fit(X[indices], y[indices])
                self.trees.append(tree)

        def predict(self, X):
            preds = np.array([tree.predict(X) for tree in self.trees])
            return np.array([Counter(row).most_common(1)[0][0] for row in preds.T])
    ```

## Interview Angle

**What interviewers ask:**
1. "Why do random forests reduce variance compared to a single decision tree?"
2. "What is the out-of-bag error and why is it useful?"
3. "How do you handle overfitting in decision trees?"
4. "When would you prefer a single decision tree over a random forest?"

**What they look for:**
- Understanding that bagging + feature randomization decorrelates trees, reducing ensemble variance.
- Knowledge that OOB error is an unbiased estimate of test error (no need for separate validation set).
- Awareness that pruned trees can outperform unpruned ones on test data.
- Recognition that interpretability may favor a single tree in regulated domains.

## Common Follow-Up Questions

1. **"How does `max_features` affect the model?"**
   Lower values increase randomness and decorrelation between trees, reducing overfitting but potentially underfitting. The square root rule works well empirically for classification.

2. **"What's the difference between Gini and Entropy?"**
   Both are impurity measures. Gini is computationally faster (no log). They typically produce similar results. Entropy tends to produce slightly more balanced trees.

3. **"How do you interpret feature importance in a random forest?"**
   Mean Decrease in Impurity (MDI): sum of impurity reductions from splits on each feature, averaged across all trees. Permutation importance is more reliable — measures accuracy drop when a feature is randomly shuffled.

4. **"Can random forests extrapolate?"**
   No. Trees can only predict values within the range seen during training. For regression with trends, consider gradient boosting or linear models.

## Common Mistakes & Misconceptions

- **"Random forests don't overfit."** — They can, especially with very deep trees and few estimators. More trees generally help but don't guarantee generalization.
- **"More trees always improve performance."** — Performance plateaus. Beyond a point, you only add computational cost, not accuracy.
- **"Decision trees handle missing values natively."** — Basic sklearn implementations don't. XGBoost and LightGBM do with default split directions.
- **"Feature importance in trees is always reliable."** — MDI importance is biased toward high-cardinality features. Use permutation importance for fair comparison.

## Connections

- **[Gradient Boosting](./gradient-boosting.md)** — Also uses decision trees, but builds them sequentially (each corrects the previous) instead of independently.
- **[Linear Regression](./linear-regression.md)** — Decision trees partition the feature space non-linearly, unlike linear models.
- **[Logistic Regression](./logistic-regression.md)** — Both are classifiers; trees handle non-linear boundaries naturally, logistic regression requires feature engineering.
- **[Support Vector Machines](./svms.md)** — SVMs with RBF kernel also handle non-linear boundaries but in a continuous way vs. the axis-aligned splits of trees.

## Where to go next

- Continue your journey with [Gradient Boosting](./gradient-boosting.md)
- Explore [Ensemble Methods & Random Forests](../comparisons/boosting-vs-deep-learning.md)

## Walkthrough

???+ example "Step 1: Dataset for a single split"
    
    Loan approval dataset: **m = 500** applicants, class distribution 280 approved (0) vs 220 denied (1).
    Features: income ($x_1$), credit score ($x_2$), debt-to-income ratio ($x_3$).
    
    At the root node we have all 500 samples: 280 class 0, 220 class 1.
    
    Root Gini impurity: $G_{\text{root}} = 1 - (\frac{280}{500})^2 - (\frac{220}{500})^2 = 0.4928$

??? example "Step 2: Evaluate candidate splits"
    
    Try split on income $> 50K$:
    - Left (income $\leq 50K$): 300 samples (120 approved, 180 denied) → $G_L = 1 - (\frac{120}{300})^2 - (\frac{180}{300})^2 = 0.4800$
    - Right (income $> 50K$): 200 samples (160 approved, 40 denied) → $G_R = 1 - (\frac{160}{200})^2 - (\frac{40}{200})^2 = 0.3200$
    
    Weighted Gini: $G_{\text{split}} = \frac{300}{500} \cdot 0.4800 + \frac{200}{500} \cdot 0.3200 = 0.4160$
    
    Information Gain: $\Delta G = 0.4928 - 0.4160 = 0.0768$

??? example "Step 3: Compare multiple splits"
    
    | Split Feature | Threshold | Left Gini | Right Gini | Weighted Gini | Gain |
    |---------------|-----------|-----------|------------|---------------|------|
    | Income | 50K | 0.4800 | 0.3200 | **0.4160** | **0.0768** |
    | Credit Score | 700 | 0.4600 | 0.3700 | 0.4240 | 0.0688 |
    | Credit Score | 650 | 0.4300 | 0.4100 | 0.4220 | 0.0708 |
    | DTI Ratio | 0.4 | 0.4700 | 0.3800 | 0.4340 | 0.0588 |
    
    Best split: **Income $> 50K$** with gain 0.0768.

??? example "Step 4: Grow the tree recursively"
    
    Left child (income $\leq 50K$, 300 samples with Gini 0.4800):
    - Next best split: credit score $> 650$ → gain 0.0352
    - Left-left (credit $\leq 650$): 180 samples → Gini 0.3457 → leaf predict class 1
    - Left-right (credit $> 650$): 120 samples → Gini 0.2986 → leaf predict class 0
    
    Right child (income $> 50K$, 200 samples with Gini 0.3200):
    - DTI ratio $> 0.35$ → gain 0.0214
    
    Final tree depth: 3, leaves: 6.

??? example "Step 5: Build a Random Forest (100 trees)"
    
    For each of **T = 100** trees:
    - Bootstrap sample: draw **500** samples with replacement ($\approx 63.2\%$ unique)
    - At each split, consider $k = \lfloor \sqrt{3} \rfloor = 1$ random feature
    
    Out-of-bag (OOB) samples per tree: $\approx 500 \times 0.368 \approx 184$ samples.
    
    OOB accuracy estimate: **86.7%**
    
    Ensemble prediction: majority vote across 100 trees.
    Test accuracy: **88.3%** (vs single tree at **79.5%**)


## Walkthrough

???+ example "Step 1: Dataset for a single split"
    
    Loan approval dataset: **m = 500** applicants, class distribution 280 approved (0) vs 220 denied (1).
    Features: income ($x_1$), credit score ($x_2$), debt-to-income ratio ($x_3$).
    
    At the root node we have all 500 samples: 280 class 0, 220 class 1.
    
    Root Gini impurity: $G_{\text{root}} = 1 - (\frac{280}{500})^2 - (\frac{220}{500})^2 = 0.4928$

??? example "Step 2: Evaluate candidate splits"
    
    Try split on income $> 50K$:
    - Left (income $\leq 50K$): 300 samples (120 approved, 180 denied) → $G_L = 1 - (\frac{120}{300})^2 - (\frac{180}{300})^2 = 0.4800$
    - Right (income $> 50K$): 200 samples (160 approved, 40 denied) → $G_R = 1 - (\frac{160}{200})^2 - (\frac{40}{200})^2 = 0.3200$
    
    Weighted Gini: $G_{\text{split}} = \frac{300}{500} \cdot 0.4800 + \frac{200}{500} \cdot 0.3200 = 0.4160$
    
    Information Gain: $\Delta G = 0.4928 - 0.4160 = 0.0768$

??? example "Step 3: Compare multiple splits"
    
    | Split Feature | Threshold | Left Gini | Right Gini | Weighted Gini | Gain |
    |---------------|-----------|-----------|------------|---------------|------|
    | Income | 50K | 0.4800 | 0.3200 | **0.4160** | **0.0768** |
    | Credit Score | 700 | 0.4600 | 0.3700 | 0.4240 | 0.0688 |
    | Credit Score | 650 | 0.4300 | 0.4100 | 0.4220 | 0.0708 |
    | DTI Ratio | 0.4 | 0.4700 | 0.3800 | 0.4340 | 0.0588 |
    
    Best split: **Income $> 50K$** with gain 0.0768.

??? example "Step 4: Grow the tree recursively"
    
    Left child (income $\leq 50K$, 300 samples with Gini 0.4800):
    - Next best split: credit score $> 650$ → gain 0.0352
    - Left-left (credit $\leq 650$): 180 samples → Gini 0.3457 → leaf predict class 1
    - Left-right (credit $> 650$): 120 samples → Gini 0.2986 → leaf predict class 0
    
    Right child (income $> 50K$, 200 samples with Gini 0.3200):
    - DTI ratio $> 0.35$ → gain 0.0214
    
    Final tree depth: 3, leaves: 6.

??? example "Step 5: Build a Random Forest (100 trees)"
    
    For each of **T = 100** trees:
    - Bootstrap sample: draw **500** samples with replacement ($\approx 63.2\%$ unique)
    - At each split, consider $k = \lfloor \sqrt{3} \rfloor = 1$ random feature
    
    Out-of-bag (OOB) samples per tree: $\approx 500 \times 0.368 \approx 184$ samples.
    
    OOB accuracy estimate: **86.7%**
    
    Ensemble prediction: majority vote across 100 trees.
    Test accuracy: **88.3%** (vs single tree at **79.5%**)


## Knowledge Check

<div class="quiz" data-questions='[{"question": "How do random forests reduce variance compared to a single decision tree?", "options": ["By pruning individual trees to reduce their depth", "By training each tree on a bootstrap sample with random feature subsets, then averaging predictions, which decorrelates the trees", "By using a different impurity measure such as entropy instead of Gini", "By limiting the maximum number of leaves per tree"], "correct": 1, "explanation": "Random forests use two sources of randomness: bagging (bootstrap samples) and random feature subsets at each split. This decorrelates the trees so their errors don&#39;t align. Averaging many decorrelated predictions significantly reduces variance compared to a single tree."}, {"question": "What is out-of-bag (OOB) error and why is it useful?", "options": ["The error on the training set after the model has converged", "The error estimated using the ~36.8% of samples not included in each tree&#39;s bootstrap sample, providing a free validation estimate without needing a separate hold-out set", "The difference between training and test accuracy", "The error rate of the ensemble after removing the worst-performing trees"], "correct": 1, "explanation": "Each bootstrap sample includes ~63.2% of the data, leaving ~36.8% out-of-bag. Each tree can be evaluated on its OOB samples, and aggregating these predictions gives an unbiased estimate of generalization error — essentially a free cross-validation."}, {"question": "What is the difference between Gini impurity and entropy as splitting criteria?", "options": ["Gini always produces better accuracy than entropy", "They are mathematically equivalent and always produce identical trees", "Gini is computationally faster (no logarithm) and typically produces very similar results; entropy tends to produce slightly more balanced trees", "Entropy can only be used for binary classification while Gini works for multiclass"], "correct": 2, "explanation": "Both measure node impurity and produce very similar trees in practice. Gini avoids the logarithm computation, making it slightly faster. Entropy tends to favor more balanced splits. In scikit-learn, the default is Gini due to its computational efficiency."}, {"question": "Why can&#39;t random forests extrapolate to values outside the training range for regression?", "options": ["The ensemble averaging operation limits predictions to the training range", "Each tree predicts the mean of training samples in a leaf node, which is always within the range of training labels; trees can only partition the feature space into regions seen during training", "Random forests use a sigmoid output that bounds predictions", "Extrapolation is prevented by the bootstrap sampling procedure"], "correct": 1, "explanation": "Decision trees predict by averaging (regression) or voting (classification) within leaf nodes formed from training data. Since leaf values are derived from training labels, predictions cannot exceed the training label range. For time series with trends, gradient boosting or linear models are better choices."}, {"question": "How does the max_features hyperparameter affect a random forest?", "options": ["It limits the total number of features in the dataset", "It controls how many features are randomly considered at each split, with lower values increasing decorrelation between trees at the cost of potentially higher bias", "It determines how many trees use each feature in total", "It sets the minimum number of features required for a valid split"], "correct": 1, "explanation": "At each split, only max_features are randomly selected as candidates. Lower values force trees to use different features, increasing decorrelation and reducing overfitting. The default sqrt(n) for classification balances decorrelation with maintaining enough feature options per split."}]'></div>

<div class="flashcard-deck" data-deck-id="decision-trees-random-forests" data-cards='[
  {"front": "What are the two sources of randomness in a random forest?", "back": "Bagging: each tree is trained on a bootstrap sample drawn with replacement. Random feature subsets: at each split, only a random subset of features is considered."},
  {"front": "What is the difference between Gini impurity and entropy as splitting criteria?", "back": "Gini is computationally faster (no logarithm) and typically produces very similar results. Entropy tends to produce slightly more balanced trees."},
  {"front": "What is out-of-bag (OOB) error and why is it useful?", "back": "Each bootstrap sample includes about 63.2% of the data, leaving 36.8% out-of-bag. OOB error aggregates predictions on these held-out samples, providing a free validation estimate."},
  {"front": "How does a random forest make predictions for classification and regression?", "back": "For classification, it uses majority vote across all trees. For regression, it takes the average of all tree predictions."},
  {"front": "Can random forests extrapolate beyond the training range?", "back": "No. Trees can only predict values within the range seen during training. For extrapolation, consider linear models or gradient boosting."},
  {"front": "What is the difference between MDI and permutation feature importance?", "back": "MDI (Mean Decrease in Impurity) is biased toward high-cardinality features. Permutation importance measures accuracy drop when a feature is shuffled and is more reliable."},
  {"front": "Do random forests require feature scaling?", "back": "No. Tree-based models are invariant to monotonic transformations of features, so scaling is not required."}
]'></div>

