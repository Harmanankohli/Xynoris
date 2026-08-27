---
title: Logistic Regression
tags:
  - ml-fundamentals
  - supervised-learning
  - logistic-regression
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Logistic Regression

## TL;DR

Logistic Regression answers yes/no questions: "Will this customer churn?", "Is this email spam?", "Does this image contain a cat?" Despite the name, it is a **classification** algorithm, not regression. It works by computing a weighted score from the input features, then squashing that score into a probability between 0 and 1. If the probability is above 0.5, you predict "yes"; below 0.5, you predict "no." The weights are adjusted during training to make the probabilities match the true answers as closely as possible.

## Intuition

Imagine you're deciding whether to approve a loan based on income and credit score. You could use linear regression, but it might predict a "probability" of 1.3 or -0.2 — meaningless. Logistic regression wraps the linear output in a sigmoid curve that squashes any real number into the 0-to-1 range.

Think of it as fitting an S-shaped curve through your data instead of a straight line. Points far above the threshold get probabilities near 1; points far below get near 0.

## How It Works

### The Model

For input $\mathbf{x}$, logistic regression computes:

$$z = \mathbf{w}^T \mathbf{x} + b$$


???+ eli5 "🧸 Explain Like I'm 5"
    **z** is the raw linear score — the same weighted vote as linear regression. A large positive **z** means the model strongly suspects class 1; a large negative **z** means class 0. On its own **z** can be any real number, so it passes through the sigmoid next to become a valid probability **p̂**.

The sigmoid function squashes the linear score into the 0-to-1 probability range.

$$\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The sigmoid **σ(z) = 1/(1+e^{−z})** is the 'squisher.' Feed it any raw score **z** and it returns **p̂**, a number strictly between 0 and 1 that you can interpret as a probability. At **z = 0** the output is exactly 0.5; large positive **z** pushes **p̂** toward 1; large negative **z** pushes it toward 0. The smooth S-shape means the gradient never vanishes to exactly zero, which is what makes training with gradient descent stable.

The predicted class is $\hat{y} = 1$ if $\hat{p} \geq 0.5$, else $\hat{y} = 0$.

### The Sigmoid Function

The sigmoid $\sigma(z)$ maps $(-\infty, +\infty)$ to $(0, 1)$:

$$\sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \sigma(z)(1 - \sigma(z))$$


???+ eli5 "🧸 Explain Like I'm 5"
    The derivative **σ'(z) = σ(z)(1 − σ(z))** is a bonus gift: it's expressed entirely in terms of **σ(z)** itself, which you already computed during the forward pass. Near the extremes (**z** very large or very small), **σ(z)** is near 0 or 1, so **σ'(z)** is near zero — the gradient saturates and learning slows. That's the sigmoid's main weakness, and why deep networks prefer ReLU.

This derivative property makes gradient computation efficient.

### Loss Function: Binary Cross-Entropy

Unlike MSE (which is non-convex for logistic regression), the log-loss is convex and guarantees a global minimum:

$$J(\mathbf{w}) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(\hat{p}^{(i)}) + (1 - y^{(i)}) \log(1 - \hat{p}^{(i)}) \right]$$


???+ eli5 "🧸 Explain Like I'm 5"
    For each example the loss picks the branch that matters: when **y^(i) = 1** it checks **log(p̂^(i))** — how confident we were in the right answer; when **y^(i) = 0** it checks **log(1 − p̂^(i))** — how confident we were the answer wasn't 1. The negative sign flips it so that a confident correct prediction (**p̂** near 1 for **y = 1**) gives a loss near 0, while a confident wrong prediction gives a huge loss. Averaging over all **m** examples gives **J(w)**, and minimizing **J(w)** trains the model.

Minimizing this convex loss ensures convergence to the optimal weights.

### Gradient Descent Update

The update rule adjusts each weight by the gradient of the loss:

$$w_j := w_j - \alpha \frac{1}{m} \sum_{i=1}^{m} \left( \hat{p}^{(i)} - y^{(i)} \right) x_j^{(i)}$$


???+ eli5 "🧸 Explain Like I'm 5"
    Each step subtracts the average prediction error **p̂^(i) − y^(i)** weighted by the feature **xⱼ^(i)**, scaled by the learning rate **α** and averaged over **m** examples. When the model is overconfident in the wrong direction, the error is large and the weight shifts sharply; when nearly right, the nudge is tiny. Remarkably, the sigmoid 'disappears' from the gradient — it has the same clean form as linear regression's update.

The gradient has the same form as linear regression — the difference is in how $\hat{p}$ is computed.

### Decision Boundary

The decision boundary is the set of points where $\mathbf{w}^T \mathbf{x} + b = 0$, which is a hyperplane in feature space. Logistic regression is inherently a linear classifier.

### Multi-Class Extensions

- **One-vs-Rest (OvR):** Train $K$ binary classifiers, each distinguishing one class from all others.
- **Softmax (Multinomial Logistic Regression):** Generalizes the sigmoid to $K$ classes:

$$P(y = k \mid \mathbf{x}) = \frac{e^{\mathbf{w}_k^T \mathbf{x}}}{\sum_{j=1}^{K} e^{\mathbf{w}_j^T \mathbf{x}}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    Softmax extends the two-class sigmoid to **K** classes. For each class **k** it computes a raw score **w_k^T x** and exponentiates it to make it positive. Dividing by the sum over all **K** exponentiated scores ensures every class gets a probability and all **K** probabilities add up to exactly 1. The class with the largest raw score always gets the highest probability — exponentiating just amplifies the gaps.

```mermaid
graph LR
    A[Input Features x] --> B["Linear: z = w·x + b"]
    B --> C["Sigmoid: σz"]
    C --> D{p ≥ 0.5?}
    D -->|Yes| E[Class 1]
    D -->|No| F[Class 0]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Math & Code

=== "Math"

    | Equation | Name | Variables |
    |----------|------|-----------|
    | $\sigma(z) = \frac{1}{1 + e^{-z}}$ | Sigmoid | $z$: linear score |
    | $\hat{p} = \sigma(\mathbf{w}^T\mathbf{x} + b)$ | Probability Output | $\mathbf{w}$: weights, $b$: bias |
    | $J = -\frac{1}{m}\sum[y\log\hat{p} + (1-y)\log(1-\hat{p})]$ | Binary Cross-Entropy | $m$: samples |
    | $\text{odds} = \frac{p}{1-p}$ | Odds | $p$: probability |
    | $\log\left(\frac{p}{1-p}\right) = \mathbf{w}^T\mathbf{x} + b$ | Log-Odds (Logit) | Logit is the link function |

=== "Code"

    ### Scikit-Learn

    ```python
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
    from sklearn.datasets import make_classification
    import numpy as np

    # Generate binary classification data
    X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                               n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Binary Logistic Regression
    model = LogisticRegression(C=1.0, penalty='l2', solver='lbfgs', max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print(f"Coefficients: {model.coef_}")
    print(f"Intercept: {model.intercept_}")

    # Multi-class (Softmax)
    X_multi, y_multi = make_classification(n_samples=1000, n_features=10,
                                            n_informative=5, n_classes=3, n_clusters_per_class=1)
    multi_model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000)
    multi_model.fit(X_multi, y_multi)
    print(f"Multi-class accuracy: {multi_model.score(X_multi, y_multi):.4f}")
    ```

    ### From Scratch

    ```python
    import numpy as np

    class LogisticRegressionScratch:
        def __init__(self, lr=0.01, n_iters=1000, reg=None, alpha=0.01):
            self.lr = lr
            self.n_iters = n_iters
            self.reg = reg
            self.alpha = alpha

        def _sigmoid(self, z):
            return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

        def fit(self, X, y):
            m, n = X.shape
            self.w = np.zeros(n)
            self.b = 0

            for _ in range(self.n_iters):
                z = X @ self.w + self.b
                p = self._sigmoid(z)
                error = p - y

                dw = (1 / m) * (X.T @ error)
                db = (1 / m) * np.sum(error)

                if self.reg == 'l2':
                    dw += (self.alpha / m) * self.w
                elif self.reg == 'l1':
                    dw += (self.alpha / m) * np.sign(self.w)

                self.w -= self.lr * dw
                self.b -= self.lr * db

        def predict_proba(self, X):
            return self._sigmoid(X @ self.w + self.b)

        def predict(self, X, threshold=0.5):
            return (self.predict_proba(X) >= threshold).astype(int)

        def score(self, X, y):
            return np.mean(self.predict(X) == y)

    # Usage
    model = LogisticRegressionScratch(lr=0.1, n_iters=2000)
    model.fit(X_train, y_train)
    print(f"Accuracy: {model.score(X_test, y_test):.4f}")
    ```

## Interview Angle

**What interviewers ask:**
1. "Why use cross-entropy instead of MSE for logistic regression?"
2. "What does the output of logistic regression represent?"
3. "How do you interpret the coefficients?"
4. "What's the difference between logistic regression and a neural network with no hidden layer?"

**What they look for:**
- Understanding that MSE creates a non-convex loss surface for logistic regression.
- Ability to explain log-odds: a one-unit increase in $x_j$ changes the log-odds by $w_j$.
- Recognition that logistic regression IS a single-layer neural network with sigmoid activation.
- Knowledge of calibration — logistic regression produces well-calibrated probabilities by design.

## Common Follow-Up Questions

1. **"How do you handle imbalanced classes?"**
   Use class weights (`class_weight='balanced'`), oversampling (SMOTE), undersampling, or adjust the decision threshold. Evaluate with precision, recall, F1, or PR-AUC instead of accuracy.

2. **"When should you NOT use logistic regression?"**
   When the decision boundary is highly non-linear, features have complex interactions, or the data has unstructured inputs (images, text without feature engineering).

3. **"What's the role of the regularization parameter C?"**
   $C = 1/\lambda$. Small $C$ = strong regularization (simpler model). Large $C$ = weak regularization (fits training data more closely).

4. **"How do you get feature importance?"**
   The magnitude of $|w_j|$ indicates importance (after feature scaling). Use `model.coef_` and examine the sign for direction of effect.

## Common Mistakes & Misconceptions

- **"Logistic regression is for regression tasks."** — No, it's a classifier. The name comes from the logistic (sigmoid) function used.
- **"The output is a probability."** — It's a calibrated estimate, but not always well-calibrated in practice. Use calibration curves (Platt scaling, isotonic regression) to verify.
- **"Logistic regression assumes normality of features."** — It does not. It assumes a linear relationship between features and the log-odds.
- **"You need to set a threshold of 0.5."** — The optimal threshold depends on the cost of false positives vs. false negatives. Use ROC or PR curves to choose.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"logistic-regression","label":"Logistic Regression","url":"./"},"next":[{"id":"svm","label":"Support Vector Machines","url":"./svms.md"},{"id":"naive-bayes","label":"Naive Bayes","url":"./naive-bayes.md"}],"related":[{"id":"linear-regression","label":"Linear Regression","url":"./linear-regression.md","desc":"Classification counterpart of linear model"},{"id":"decision-trees","label":"Decision Trees","url":"./decision-trees-random-forests.md","desc":"Non-linear boundaries"},{"id":"classification-metrics","label":"Classification Metrics","url":"../evaluation-metrics/classification-metrics.md","desc":"Evaluation Metrics"}]}'></div>

## Walkthrough

???+ example "Step 1: Binary classification dataset"
    
    Spam detection on **m = 2,000** emails, **n = 5** features (word frequencies for 'offer', 'free', 'winner', 'meeting', 'urgent').
    Labels: $y \in \{0, 1\}$ (0 = not spam, 1 = spam).
    
    200 spam examples, 1,800 non-spam (imbalanced 10:90).
    Initialize $\mathbf{w} = \mathbf{0}$, $b = 0$, $\alpha = 0.1$.

??? example "Step 2: Compute linear scores and sigmoid"
    
    For the first email — word counts: [0.8, 0.3, 0.0, 0.1, 0.0], label: spam (1):
    
    $$z = \mathbf{w}^T\mathbf{x} + b = 0 \quad\Rightarrow\quad \hat{p} = \sigma(0) = 0.5$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    After initialization, every prediction is $\hat{p} = 0.5$ — maximally uncertain.
    Cross-entropy loss: $J = -\frac{1}{2000}\sum\left[y\log\hat{p} + (1-y)\log(1-\hat{p})\right]$
    For $\hat{p}=0.5$ everywhere: $J = 0.693$ (baseline).

??? example "Step 3: Gradient computation"
    
    Gradient for weight $w_j$: $\frac{\partial J}{\partial w_j} = \frac{1}{2000} \sum_{i=1}^{2000} (\hat{p}^{(i)} - y^{(i)}) \cdot x_j^{(i)}$
    
    First-email contribution to gradient: $(0.5 - 1) \cdot [0.8, 0.3, 0.0, 0.1, 0.0] = [-0.40, -0.15, 0.00, -0.05, 0.00]$
    
    Full-batch gradients: $\nabla_w J = [-0.31, -0.18, -0.22, -0.09, -0.14]$, $\nabla_b J = -0.10$

??? example "Step 4: Gradient descent update"
    
    $$\mathbf{w} := \mathbf{w} - \alpha \cdot \nabla_w J = \mathbf{0} - 0.1 \cdot [-0.31, -0.18, -0.22, -0.09, -0.14]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    After update:
    ```text
    w = [0.031, 0.018, 0.022, 0.009, 0.014]
    b = 0.010
    Loss: 0.693 → 0.652
    ```

??? example "Step 5: Monitor convergence"
    
    After **500 epochs** ($\alpha = 0.1$):
    
    | Epoch | Loss | Accuracy | Precision | Recall | AUC-ROC |
    |-------|------|----------|-----------|--------|--------|
    | 0     | 0.693 | 50.0% | — | — | 0.500 |
    | 50    | 0.241 | 89.7% | 72.3% | 81.0% | 0.923 |
    | 200   | 0.152 | 93.5% | 78.9% | 87.5% | 0.971 |
    | 500   | 0.118 | 95.2% | 82.1% | 91.0% | 0.986 |
    
    Final weights: [0.42, 0.31, 0.53, 0.18, 0.37], $b = -2.14$.
    The log-odds threshold $\mathbf{w}^T\mathbf{x} + b = 0$ defines the decision boundary.


## Walkthrough

???+ example "Step 1: Binary classification dataset"
    
    Spam detection on **m = 2,000** emails, **n = 5** features (word frequencies for 'offer', 'free', 'winner', 'meeting', 'urgent').
    Labels: $y \in \{0, 1\}$ (0 = not spam, 1 = spam).
    
    200 spam examples, 1,800 non-spam (imbalanced 10:90).
    Initialize $\mathbf{w} = \mathbf{0}$, $b = 0$, $\alpha = 0.1$.

??? example "Step 2: Compute linear scores and sigmoid"
    
    For the first email — word counts: [0.8, 0.3, 0.0, 0.1, 0.0], label: spam (1):
    
    $$z = \mathbf{w}^T\mathbf{x} + b = 0 \quad\Rightarrow\quad \hat{p} = \sigma(0) = 0.5$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    After initialization, every prediction is $\hat{p} = 0.5$ — maximally uncertain.
    Cross-entropy loss: $J = -\frac{1}{2000}\sum\left[y\log\hat{p} + (1-y)\log(1-\hat{p})\right]$
    For $\hat{p}=0.5$ everywhere: $J = 0.693$ (baseline).

??? example "Step 3: Gradient computation"
    
    Gradient for weight $w_j$: $\frac{\partial J}{\partial w_j} = \frac{1}{2000} \sum_{i=1}^{2000} (\hat{p}^{(i)} - y^{(i)}) \cdot x_j^{(i)}$
    
    First-email contribution to gradient: $(0.5 - 1) \cdot [0.8, 0.3, 0.0, 0.1, 0.0] = [-0.40, -0.15, 0.00, -0.05, 0.00]$
    
    Full-batch gradients: $\nabla_w J = [-0.31, -0.18, -0.22, -0.09, -0.14]$, $\nabla_b J = -0.10$

??? example "Step 4: Gradient descent update"
    
    $$\mathbf{w} := \mathbf{w} - \alpha \cdot \nabla_w J = \mathbf{0} - 0.1 \cdot [-0.31, -0.18, -0.22, -0.09, -0.14]$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    After update:
    ```text
    w = [0.031, 0.018, 0.022, 0.009, 0.014]
    b = 0.010
    Loss: 0.693 → 0.652
    ```

??? example "Step 5: Monitor convergence"
    
    After **500 epochs** ($\alpha = 0.1$):
    
    | Epoch | Loss | Accuracy | Precision | Recall | AUC-ROC |
    |-------|------|----------|-----------|--------|--------|
    | 0     | 0.693 | 50.0% | — | — | 0.500 |
    | 50    | 0.241 | 89.7% | 72.3% | 81.0% | 0.923 |
    | 200   | 0.152 | 93.5% | 78.9% | 87.5% | 0.971 |
    | 500   | 0.118 | 95.2% | 82.1% | 91.0% | 0.986 |
    
    Final weights: [0.42, 0.31, 0.53, 0.18, 0.37], $b = -2.14$.
    The log-odds threshold $\mathbf{w}^T\mathbf{x} + b = 0$ defines the decision boundary.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is cross-entropy (log-loss) used instead of mean squared error for logistic regression?", "options": ["Cross-entropy is computationally cheaper to compute", "MSE creates a non-convex loss surface for logistic regression, while cross-entropy is convex and guarantees convergence to a global minimum", "MSE cannot handle binary targets", "Cross-entropy always produces higher accuracy than MSE"], "correct": 1, "explanation": "When combined with the sigmoid function, MSE produces a non-convex loss surface with many local minima, making optimization difficult. Cross-entropy (binary log-loss) is convex for logistic regression, guaranteeing that gradient descent finds the global minimum."}, {"question": "What does a coefficient w_j = 2.3 in logistic regression represent?", "options": ["A one-unit increase in x_j increases the probability of the positive class by 2.3", "A one-unit increase in x_j increases the log-odds by 2.3, or equivalently multiplies the odds by e^2.3 ≈ 10.0", "A one-unit increase in x_j increases the predicted probability by 0.23", "The feature x_j contributes 2.3 to the raw linear score without any probabilistic interpretation"], "correct": 1, "explanation": "In logistic regression, the log-odds (logit) is modeled as a linear function: log(p/(1-p)) = w^Tx + b. So a one-unit increase in x_j changes the log-odds by w_j. Exponentiating gives the odds ratio: e^{2.3} ≈ 10.0, meaning the odds of the positive class are multiplied by 10."}, {"question": "What is the relationship between logistic regression and a single-layer neural network?", "options": ["They are completely different models with different loss functions", "Logistic regression IS a single-layer neural network with a sigmoid activation function and binary cross-entropy loss", "A neural network can learn non-linear boundaries while logistic regression cannot — this is their only difference", "Logistic regression uses gradient descent while neural networks use backpropagation"], "correct": 1, "explanation": "Logistic regression computes z = w^Tx + b, then applies σ(z). This is exactly a single neuron with sigmoid activation trained with binary cross-entropy loss. They are mathematically identical; the only difference is naming convention."}, {"question": "In logistic regression, what does the regularization parameter C control?", "options": ["C is the number of training iterations; higher C means more iterations", "C = 1/λ, so small C means strong regularization (simpler model) and large C means weak regularization", "C controls the decision threshold for classification", "C is the number of classes in multi-class settings"], "correct": 1, "explanation": "In scikit-learn, C is the inverse of regularization strength: C = 1/λ. Small C applies a strong penalty (simpler model, more bias, less variance). Large C applies a weak penalty, allowing the model to fit training data more closely."}, {"question": "Why might a model with 99% accuracy on an imbalanced dataset (95% negative) be useless?", "options": ["Accuracy is not a valid metric for binary classification", "The model could predict the majority class for every input and achieve 99% accuracy without learning anything meaningful about the positive class", "High accuracy always indicates overfitting on imbalanced data", "The dataset is too small to be statistically significant"], "correct": 1, "explanation": "If 95% of samples are negative, a model that always predicts negative achieves 99% accuracy (4% false positive rate on 95% + 0% true positive on 5% ≈ 96%). Wait — actually a trivial all-negative model gets 95% accuracy. Either way, accuracy masks the model&#39;s failure to detect the minority class. Use precision, recall, F1, or PR-AUC instead."}]'></div>

<div class="flashcard-deck" data-deck-id="logistic-regression" data-cards='[
  {"front": "Why is logistic regression called a classification algorithm despite its name?", "back": "It models class probabilities using the sigmoid function applied to a linear combination of features, trained by maximizing log-likelihood. It is used for binary or multi-class classification, not regression."},
  {"front": "What does the sigmoid function do and what is its range?", "back": "The sigmoid function maps any real number to the range (0, 1), squashing the linear score into a valid probability. It is defined as sigma(z) = 1 / (1 + e^{-z})."},
  {"front": "Why is cross-entropy (log-loss) used instead of MSE for logistic regression?", "back": "MSE creates a non-convex loss surface when combined with the sigmoid function, while cross-entropy is convex and guarantees gradient descent will find the global minimum."},
  {"front": "How do you interpret a coefficient w_j in logistic regression?", "back": "A one-unit increase in x_j changes the log-odds by w_j, which means the odds are multiplied by e^{w_j}. This is known as the log-odds or logit interpretation."},
  {"front": "What is the relationship between logistic regression and a single-layer neural network?", "back": "Logistic regression IS a single-layer neural network with a sigmoid activation function and binary cross-entropy loss. It has no hidden layers."},
  {"front": "How does logistic regression extend to multi-class classification?", "back": "Via One-vs-Rest which trains K binary classifiers, or via Softmax (multinomial logistic regression) which generalizes the sigmoid to K classes."},
  {"front": "When should you avoid using logistic regression?", "back": "When the decision boundary is highly non-linear, features have complex interactions, or the data has unstructured inputs such as images or raw text."}
]'></div>

