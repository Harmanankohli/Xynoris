---
title: Implement a Decision Tree from Scratch
tags:
  - coding
  - implement-from-scratch
  - decision-tree
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Implement a Decision Tree from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Bias-Variance Tradeoff](../../ml-fundamentals/bias-variance-tradeoff.md)

Decision trees recursively split data into purer subsets. They are the building block of random forests and gradient-boosted trees, which dominate tabular ML. Implementing one from scratch tests your ability to write recursive algorithms and think about information theory.

???+ eli5 "🧸 Explain Like I'm 5"
    A decision tree is like a game of 20 questions. "Is the animal bigger than a cat?" — yes → next question. "Does it have stripes?" — yes → tiger. Each question splits a group of examples into two smaller, cleaner groups. The algorithm picks the question that separates the examples most cleanly at every step, then keeps asking until each group has only one type of answer.

## The Math

**Impurity measures** (for classification):

Gini impurity: `G = 1 - Σ pᵢ²`  (ranges 0 to 1-1/K)

Entropy: `H = -Σ pᵢ log₂(pᵢ)`  (ranges 0 to log₂(K))

where `pᵢ` is the fraction of samples belonging to class `i`.

**Information gain** from a split:
```text
Gain = I(parent) - (n_left/n)·I(left) - (n_right/n)·I(right)
```

The best split maximizes gain (equivalently, minimizes weighted child impurity).

=== "Full Implementation"

    ```python
    import numpy as np
    
    class DecisionTreeClassifier:
        """
        A decision tree for classification using information gain (entropy).
    
        Supports multi-class, handles continuous features via threshold splits.
        """
    
        def __init__(self, max_depth=10, min_samples_split=2):
            self.max_depth = max_depth
            self.min_samples_split = min_samples_split
            self.tree = None
    
        def _entropy(self, y):
            """Compute entropy of label array y."""
            # Count occurrences of each class
            _, counts = np.unique(y, return_counts=True)
            probs = counts / len(y)
            # Filter out zero probabilities to avoid log(0)
            probs = probs[probs > 0]
            return -np.sum(probs * np.log2(probs))
    
        def _best_split(self, X, y):
            """
            Find the (feature, threshold) that maximizes information gain.
    
            Returns (best_feature_idx, best_threshold, best_gain).
            Returns None if no split improves impurity.
            """
            m, n = X.shape
            parent_entropy = self._entropy(y)
            best_gain = 0
            best_feature = None
            best_threshold = None
    
            for feature_idx in range(n):
                # Try unique values as candidate thresholds
                thresholds = np.unique(X[:, feature_idx])
    
                for threshold in thresholds:
                    # Split on feature <= threshold vs > threshold
                    left_mask = X[:, feature_idx] <= threshold
                    right_mask = ~left_mask
    
                    # Skip trivial splits (one side empty)
                    if left_mask.sum() == 0 or right_mask.sum() == 0:
                        continue
    
                    # Weighted child entropy
                    n_left = left_mask.sum()
                    n_right = right_mask.sum()
                    child_entropy = (
                        (n_left / m) * self._entropy(y[left_mask]) +
                        (n_right / m) * self._entropy(y[right_mask])
                    )
    
                    gain = parent_entropy - child_entropy
                    if gain > best_gain:
                        best_gain = gain
                        best_feature = feature_idx
                        best_threshold = threshold
    
            return best_feature, best_threshold, best_gain
    
        def _build_tree(self, X, y, depth=0):
            """
            Recursively build the tree. Returns a dict:
              {'leaf': True, 'class': majority_class}
            or
              {'leaf': False, 'feature': idx, 'threshold': val,
               'left': subtree, 'right': subtree}
            """
            # --- Stopping conditions ---
            # Pure node (all same class)
            if len(np.unique(y)) == 1:
                return {'leaf': True, 'class': y[0]}
    
            # Max depth or too few samples
            if depth >= self.max_depth or len(y) < self.min_samples_split:
                # Return majority class
                classes, counts = np.unique(y, return_counts=True)
                return {'leaf': True, 'class': classes[np.argmax(counts)]}
    
            # --- Find best split ---
            feature, threshold, gain = self._best_split(X, y)
    
            # No useful split found
            if feature is None:
                classes, counts = np.unique(y, return_counts=True)
                return {'leaf': True, 'class': classes[np.argmax(counts)]}
    
            # --- Split and recurse ---
            left_mask = X[:, feature] <= threshold
            right_mask = ~left_mask
    
            left_subtree = self._build_tree(X[left_mask], y[left_mask], depth + 1)
            right_subtree = self._build_tree(X[right_mask], y[right_mask], depth + 1)
    
            return {
                'leaf': False,
                'feature': feature,
                'threshold': threshold,
                'left': left_subtree,
                'right': right_subtree
            }
    
        def fit(self, X, y):
            """Build the decision tree."""
            self.tree = self._build_tree(np.array(X), np.array(y))
    
        def _predict_one(self, x, node):
            """Traverse the tree for a single sample."""
            if node['leaf']:
                return node['class']
            if x[node['feature']] <= node['threshold']:
                return self._predict_one(x, node['left'])
            return self._predict_one(x, node['right'])
    
        def predict(self, X):
            """Return predictions for all samples."""
            return np.array([self._predict_one(x, self.tree) for x in X])
    
    ```

=== "Step-by-Step"

    ### 1. Entropy Calculation

    `_entropy` computes `H = -Σ pᵢ log₂(pᵢ)`. A pure node (one class) has entropy 0. A perfectly balanced binary split has entropy 1. We use `np.unique` to get class counts, then compute probabilities.

    ```python
        def _entropy(self, y):
            """Compute entropy of label array y."""
            # Count occurrences of each class
            _, counts = np.unique(y, return_counts=True)
            probs = counts / len(y)
            # Filter out zero probabilities to avoid log(0)
            probs = probs[probs > 0]
            return -np.sum(probs * np.log2(probs))
    ```

    ### 2. Finding the Best Split

    `_best_split` iterates over every feature and every unique value as a candidate threshold. For each candidate, it splits the data and computes weighted child entropy. The split with the highest information gain wins. This brute-force search is O(m²·n) per node -- expensive but correct.

    ```python
        def _best_split(self, X, y):
            """
            Find the (feature, threshold) that maximizes information gain.
            Returns (best_feature_idx, best_threshold, best_gain).
            Returns None if no split improves impurity.
            """
            m, n = X.shape
            parent_entropy = self._entropy(y)
            best_gain = 0
            best_feature = None
            best_threshold = None
            for feature_idx in range(n):
                # Try unique values as candidate thresholds
                thresholds = np.unique(X[:, feature_idx])
                for threshold in thresholds:
                    # Split on feature <= threshold vs > threshold
                    left_mask = X[:, feature_idx] <= threshold
                    right_mask = ~left_mask
                    # Skip trivial splits (one side empty)
                    if left_mask.sum() == 0 or right_mask.sum() == 0:
                        continue
                    # Weighted child entropy
                    n_left = left_mask.sum()
                    n_right = right_mask.sum()
                    child_entropy = (
                        (n_left / m) * self._entropy(y[left_mask]) +
                        (n_right / m) * self._entropy(y[right_mask])
                    )
                    gain = parent_entropy - child_entropy
                    if gain > best_gain:
                        best_gain = gain
                        best_feature = feature_idx
                        best_threshold = threshold
            return best_feature, best_threshold, best_gain
    ```

    ### 3. Recursive Tree Building

    `_build_tree` is the core. It checks stopping conditions (pure node, max depth, min samples), finds the best split, partitions the data, and recurses on each partition. The recursion naturally builds a binary tree. Each node stores either a class label (leaf) or a split rule (internal node).

    ```python
        def _build_tree(self, X, y, depth=0):
            """
            Recursively build the tree. Returns a dict:
              {'leaf': True, 'class': majority_class}
            or
              {'leaf': False, 'feature': idx, 'threshold': val,
               'left': subtree, 'right': subtree}
            """
    ```

    ### 4. Prediction

    `_predict_one` walks a single sample down the tree: at each internal node, it checks the feature against the threshold and goes left or right. At a leaf, it returns the class.

    ```python
        def _predict_one(self, x, node):
            """Traverse the tree for a single sample."""
            if node['leaf']:
                return node['class']
            if x[node['feature']] <= node['threshold']:
                return self._predict_one(x, node['left'])
            return self._predict_one(x, node['right'])
    ```

    ### 5. The Dictionary-Based Tree

    Using nested dicts instead of a Node class keeps the implementation minimal. Each dict is either `{'leaf': True, 'class': c}` or `{'leaf': False, 'feature': f, 'threshold': t, 'left': ..., 'right': ...}`.

    ```python
        def _build_tree(self, X, y, depth=0):
            """
            Recursively build the tree. Returns a dict:
              {'leaf': True, 'class': majority_class}
            or
              {'leaf': False, 'feature': idx, 'threshold': val,
               'left': subtree, 'right': subtree}
            """
    ```
## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Entropy | O(m) | O(K) for K classes |
| Best split (one node) | O(m·n·m) worst case | O(m) for masks |
| Full tree build | O(n·m²·log m) average | O(nodes) for tree |
| Single prediction | O(depth) = O(log m) avg | O(1) |
| Full prediction | O(m·depth) | O(m) for output |

The bottleneck is `_best_split` iterating over all unique thresholds. Real implementations (CART, C4.5) use sorting tricks to reduce this to O(m·n·log m) per node.

## What the Interviewer Is Testing

1. **Recursion fluency**: Can you write clean recursive code with proper base cases?
2. **Information theory intuition**: Can you explain entropy, Gini, and when to use each?
3. **Greedy algorithm design**: Decision trees are greedy -- each split is locally optimal. Can you discuss the implications?
4. **Stopping criteria**: Why max_depth and min_samples_split? Candidates who don't regularize build memorizing trees.
5. **Handling edge cases**: Empty splits, pure nodes, single-sample nodes.

## Common Bugs Candidates Introduce

- **Infinite recursion**: Forgetting stopping conditions. If max_depth is None and min_samples_split is 1, the recursion never ends on impure data.
- **Not checking for empty splits**: If all values of a feature are identical, every threshold gives a trivial split. The `gain == 0` check handles this.
- **Using information gain ratio instead of gain**: The ratio normalizes by the split's intrinsic entropy, which penalizes high-cardinality features. Mixing up the two is a subtle bug.
- **O(m³) threshold search**: Re-computing entropy from scratch for every threshold. Sorting the feature and using cumulative counts reduces this to O(m log m).
- **Not handling multi-class**: Binary splits still work for multi-class, but the entropy calculation must handle K > 2. Forgetting this breaks on non-binary targets.
- **Off-by-one in threshold comparison**: Using `<` instead of `<=` for the left split can cause identical samples to go to different branches.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does a perfectly balanced binary node have as its entropy value?", "options": ["0", "1", "0.5", "log₂(2)"], "correct": 1, "explanation": "A perfectly balanced binary split has equal probabilities (p₁ = p₂ = 0.5). Plugging into entropy: H = -(0.5·log₂(0.5) + 0.5·log₂(0.5)) = 1. A pure node has entropy 0."}, {"question": "Why does the implementation use <= threshold for the left split instead of < threshold?", "options": ["It is faster to compute", "It ensures identical samples go to the same branch", "It produces higher information gain", "It is required by the entropy formula"], "correct": 1, "explanation": "Using <= ensures that all samples with the same feature value end up in the same branch. Using < could split identical samples across branches, which is inconsistent and can cause bugs in prediction."}, {"question": "What is the time complexity of _best_split for one node in the worst case?", "options": ["O(m·n)", "O(m·n·log m)", "O(m²·n)", "O(n·m²·log m)"], "correct": 2, "explanation": "For each of n features, the code iterates over all unique thresholds (up to m values). For each threshold, computing entropy on the split subsets costs O(m). This gives O(m·n·m) = O(m²·n) per node."}, {"question": "What happens when _best_split finds no split that improves impurity?", "options": ["It raises an error", "It returns (None, None, 0) and the node becomes a leaf", "It splits on the first feature", "It increases max_depth"], "correct": 1, "explanation": "The method initializes best_gain to 0 and only updates when gain > 0. If no split improves impurity, feature and threshold remain None. The caller _build_tree checks for feature is None and returns a leaf with the majority class."}, {"question": "Why are decision trees considered a greedy algorithm?", "options": ["They use gradient descent to minimize loss", "Each split is chosen to be locally optimal without considering future splits", "They always find the globally optimal tree", "They process data in random order"], "correct": 1, "explanation": "Decision trees select the best split at each node based only on the current impurity reduction, without considering how future splits will be affected. This greedy approach does not guarantee a globally optimal tree, but it is computationally tractable."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np
from collections import Counter

class DecisionTree:
    def __init__(self, max_depth=3):
        self.max_depth = max_depth
    
    def entropy(self, y):
        counts = np.bincount(y)
        probs = counts[counts > 0] / len(y)
        return -np.sum(probs * np.log2(probs))
    
    def best_split(self, X, y):
        n_samples, n_features = X.shape
        best_gain = -1
        best_feature, best_threshold = None, None
        
        current_entropy = self.entropy(y)
        
        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue
                
                left_entropy = self.entropy(y[left_mask])
                right_entropy = self.entropy(y[right_mask])
                
                gain = current_entropy - (
                    np.sum(left_mask) / n_samples * left_entropy +
                    np.sum(right_mask) / n_samples * right_entropy
                )
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_gain
    
    def build_tree(self, X, y, depth=0):
        if depth >= self.max_depth or len(np.unique(y)) == 1:
            return {'leaf': True, 'value': Counter(y).most_common(1)[0][0]}
        
        feature, threshold, gain = self.best_split(X, y)
        
        if feature is None or gain <= 0:
            return {'leaf': True, 'value': Counter(y).most_common(1)[0][0]}
        
        left_mask = X[:, feature] <= threshold
        return {
            'leaf': False,
            'feature': feature,
            'threshold': threshold,
            'left': self.build_tree(X[left_mask], y[left_mask], depth + 1),
            'right': self.build_tree(X[~left_mask], y[~left_mask], depth + 1)
        }
    
    def fit(self, X, y):
        self.tree = self.build_tree(X, y)
    
    def predict_one(self, x, node):
        if node['leaf']:
            return node['value']
        if x[node['feature']] <= node['threshold']:
            return self.predict_one(x, node['left'])
        return self.predict_one(x, node['right'])
    
    def predict(self, X):
        return np.array([self.predict_one(x, self.tree) for x in X])

# Generate spiral dataset
np.random.seed(42)
n_points = 50
X = np.vstack([
    np.random.randn(n_points, 2) + [0, 0],
    np.random.randn(n_points, 2) + [3, 3]
])
y = np.array([0]*n_points + [1]*n_points)

# Train
tree = DecisionTree(max_depth=5)
tree.fit(X, y)

# Predict
predictions = tree.predict(X)
accuracy = np.mean(predictions == y)

print(f'Decision Tree (max_depth=5)')
print(f'Training accuracy: {accuracy:.2%}')
print(f'Number of training samples: {len(X)}')
print(f'Unique classes: {np.unique(y)}')
"></div>

<div class="flashcard-deck" data-deck-id="decision-tree" data-cards='[{"front": "What is the entropy of a perfectly balanced binary split?", "back": "H = -(0.5 * log2(0.5) + 0.5 * log2(0.5)) = 1. A pure node has entropy 0."}, {"front": "Why does the implementation use <= threshold for the left split instead of <?", "back": "To ensure identical samples with the same feature value end up in the same branch, preventing consistency bugs during prediction."}, {"front": "What is the worst-case time complexity of _best_split for one node?", "back": "O(m^2 * n): for each of n features, iterate over up to m unique thresholds, and computing entropy costs O(m) per threshold."}, {"front": "What happens when _best_split finds no split that improves impurity?", "back": "It returns (None, None, 0) and the caller creates a leaf node with the majority class label."}, {"front": "Why are decision trees considered a greedy algorithm?", "back": "Each split is chosen to be locally optimal without considering future splits. This does not guarantee a globally optimal tree."}, {"front": "What stopping conditions are checked before recursing in _build_tree?", "back": "Pure node (all same class), max depth reached, or too few samples (min_samples_split)."}, {"front": "What is the difference between information gain and gain ratio?", "back": "Gain ratio normalizes by the splits intrinsic entropy, penalizing high-cardinality features. Standard information gain does not normalize."}]'></div>
