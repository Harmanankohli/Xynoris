---
title: Naive Bayes
tags:
  - ml-fundamentals
  - supervised-learning
  - naive-bayes
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Naive Bayes

## TL;DR

Naive Bayes is a fast, simple classifier that works well for text (spam detection, sentiment analysis). It works by asking: "Given that a message contains these words, what is the most likely category?" It answers this by combining two pieces of information: (1) how common is each category in the training data, and (2) how common is each word within each category? The "naive" part is the simplifying assumption that each word contributes independently — the classifier ignores that "machine" and "learning" tend to appear together. Despite this oversimplification, it often works well and trains extremely fast even on tiny datasets.

## Intuition

Imagine you're a doctor diagnosing whether a patient has the flu. You know: P(flu) = 5% of patients have the flu. You observe symptoms: fever, cough, and fatigue. Naive Bayes treats each symptom independently:

- "Given flu, how likely is fever?" (high, say 90%)
- "Given flu, how likely is cough?" (high, say 80%)
- "Given flu, how likely is fatigue?" (moderate, say 70%)

It multiplies these together and compares against the same calculation for "not flu." The class with the higher combined likelihood wins. The "naive" part is ignoring that symptoms like fever and fatigue are actually correlated — but the classifier works anyway because it only needs to get the ranking right, not the exact probabilities.

## How It Works

### Bayes' Theorem

The foundation is Bayes' theorem:

$$P(C_k \mid \mathbf{x}) = \frac{P(\mathbf{x} \mid C_k) \cdot P(C_k)}{P(\mathbf{x})}$$


???+ eli5 "🧸 Explain Like I'm 5"
    **P(C_k | x)** is the answer you want: 'How likely is class **C_k** given the observations **x**?' Bayes' theorem rewrites it as: how likely is this observation **x** if **C_k** were true — the likelihood **P(x | C_k)** — multiplied by how common **C_k** is — the prior **P(C_k)**. Dividing by **P(x)** just rescales so all class probabilities sum to 1. Since **P(x)** is the same for every class, you can skip it when you only need to compare classes.

where:
- $P(C_k \mid \mathbf{x})$: posterior probability of class $C_k$ given features $\mathbf{x}$
- $P(\mathbf{x} \mid C_k)$: likelihood of observing $\mathbf{x}$ given class $C_k$
- $P(C_k)$: prior probability of class $C_k$
- $P(\mathbf{x})$: evidence (normalizing constant, same for all classes)

### The Naive Independence Assumption

Computing $P(\mathbf{x} \mid C_k)$ exactly requires estimating the joint distribution over all features — exponentially expensive. The naive assumption factorizes this into a product of per-feature probabilities:

$$P(\mathbf{x} \mid C_k) = \prod_{j=1}^{n} P(x_j \mid C_k)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The joint likelihood **P(x | C_k)** would need every possible combination of all **n** features — exponentially expensive. The 'naive' trick assumes each feature **xⱼ** is independent of the others given the class **C_k**, so the joint collapses into a product **∏ P(xⱼ | C_k)**: one per-feature probability multiplied together. This turns an exponential problem into a linear one — **n** numbers instead of **2^n**.

Each feature's probability is estimated independently, reducing the problem from exponential to linear in the number of features.

### Classification Rule

Since $P(\mathbf{x})$ is constant across classes, the decision simplifies to:

$$\hat{y} = \arg\max_{C_k} P(C_k) \prod_{j=1}^{n} P(x_j \mid C_k)$$


???+ eli5 "🧸 Explain Like I'm 5"
    Since **P(x)** is the same for all classes, you just need to find the class **C_k** that makes the numerator biggest. That means taking the prior **P(C_k)** (how common this class is overall) and multiplying by the product of per-feature likelihoods **∏ P(xⱼ | C_k)** (how well the observed features fit that class). The argmax picks the winner. That's the entire Naive Bayes classifier, in one product.

In practice, we work in log-space to avoid numerical underflow:

$$\hat{y} = \arg\max_{C_k} \left[\log P(C_k) + \sum_{j=1}^{n} \log P(x_j \mid C_k)\right]$$


???+ eli5 "🧸 Explain Like I'm 5"
    Multiplying many small probabilities can produce numbers too tiny for a computer to store (underflow). Taking **log** converts the product into a sum — **log ∏ P(xⱼ|C_k) = Σ log P(xⱼ|C_k)** — which is numerically stable. Adding the log-prior **log P(C_k)** gives the full log-score. Because log is monotonically increasing, the argmax of the sum equals the argmax of the original product — the decision is identical.

The log transform avoids underflow without changing the decision boundary.

### Variants

**Gaussian Naive Bayes** (continuous features):
Assumes each feature follows a normal distribution within each class:

$$P(x_j \mid C_k) = \frac{1}{\sqrt{2\pi\sigma_{jk}^2}} \exp\left(-\frac{(x_j - \mu_{jk})^2}{2\sigma_{jk}^2}\right)$$


???+ eli5 "🧸 Explain Like I'm 5"
    For continuous features, each feature **xⱼ** in class **C_k** is modeled as a bell curve centered at **μⱼₖ** with width **σⱼₖ²**, both estimated from the training examples of that class. The farther **xⱼ** sits from the class mean **μⱼₖ**, the smaller **P(xⱼ | C_k)** — it contributes less support for that class. A value right on the mean gives maximum likelihood.

Parameters $\mu_{jk}$ and $\sigma_{jk}^2$ are estimated from the training data.

**Multinomial Naive Bayes** (count data, text):
Models feature counts (e.g., word frequencies in a document):

$$P(\mathbf{x} \mid C_k) = \frac{(\sum x_j)!}{\prod x_j!} \prod_{j=1}^{n} P(x_j \mid C_k)^{x_j}$$


???+ eli5 "🧸 Explain Like I'm 5"
    **xⱼ** is the count of word **j** in the document. **P(xⱼ|C_k)^xⱼ** is the probability of word **j** appearing exactly **xⱼ** times given class **C_k** — raised to the power of how many times it actually appears. The multinomial coefficient **(Σxⱼ)! / ∏xⱼ!** accounts for all the different orderings of those word counts in the document (it's a constant for a given document, so it doesn't affect which class wins). In practice this factor is often dropped because argmax doesn't need it.

With Laplace smoothing to handle unseen features:

$$P(x_j \mid C_k) = \frac{\text{count}(x_j, C_k) + \alpha}{\text{count}(C_k) + \alpha \cdot n}$$


???+ eli5 "🧸 Explain Like I'm 5"
    Without smoothing, any feature **xⱼ** never seen with class **C_k** in training gets count = 0 — and a zero in the product kills the whole probability. Laplace smoothing adds a pseudo-count **α** to every feature-class pair, so the numerator becomes **count(xⱼ, C_k) + α** and the denominator grows by **α·n** (where **n** is the number of features) to keep everything normalized. Small **α** barely shifts well-estimated probabilities; it mainly rescues the zeros.

**Bernoulli Naive Bayes** (binary features):
Models whether a feature is present or absent:

$$P(x_j \mid C_k) = P(j \in C_k)^{x_j} (1 - P(j \in C_k))^{1 - x_j}$$


???+ eli5 "🧸 Explain Like I'm 5"
    For binary features, **xⱼ** is either 1 (present) or 0 (absent). When **xⱼ = 1**, the term equals **P(j ∈ C_k)** — the probability that feature **j** appears in class **C_k**. When **xⱼ = 0**, it equals **1 − P(j ∈ C_k)** — the probability that feature **j** is absent. Unlike Multinomial NB, Bernoulli NB explicitly penalizes absence, so a word that's common in class **C_k** but missing from the document counts against that class.

```mermaid
graph LR
    A["Input: x₁, x₂, ..., xₙ"] --> B[P x₁|Cₖ]
    A --> C[P x₂|Cₖ]
    A --> D[P xₙ|Cₖ]
    E[Prior P Cₖ] --> F[Multiply All]
    B --> F
    C --> F
    D --> F
    F --> G[argmax over classes]
    G --> H[Predicted Class]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Math & Code

=== "Math"

    | Equation | Name | Variables |
    |----------|------|-----------|
    | $P(C_k \mid \mathbf{x}) = \frac{P(\mathbf{x} \mid C_k)P(C_k)}{P(\mathbf{x})}$ | Bayes' Theorem | $C_k$: class, $\mathbf{x}$: features |
    | $P(\mathbf{x} \mid C_k) = \prod_j P(x_j \mid C_k)$ | Independence Assumption | $x_j$: individual feature |
    | $\hat{y} = \arg\max_{C_k} \log P(C_k) + \sum_j \log P(x_j \mid C_k)$ | Log-Likelihood Decision | Avoids underflow |
    | $P(x_j \mid C_k) = \frac{\text{count}(x_j, C_k) + \alpha}{\text{count}(C_k) + \alpha n}$ | Laplace Smoothing | $\alpha$: smoothing parameter, $n$: vocab size |

=== "Code"

    ### Scikit-Learn

    ```python
    from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.datasets import make_classification
    import numpy as np

    # --- Gaussian NB (continuous features) ---
    X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                               n_classes=2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    gnb = GaussianNB()
    gnb.fit(X_train, y_train)
    print(f"Gaussian NB Accuracy: {gnb.score(X_test, y_test):.4f}")
    print(f"Class priors: {gnb.class_prior_}")
    print(f"Means per class:\n{gnb.theta_}")

    # --- Multinomial NB (text classification) ---
    texts = [
        "buy cheap viagra now", "limited time offer click here",
        "meeting tomorrow at 3pm", "project deadline next week",
        "free money click here", "earn cash fast",
        "team lunch on friday", "quarterly review attached",
    ]
    labels = [1, 1, 0, 0, 1, 1, 0, 0]  # 1=spam, 0=not spam

    vectorizer = CountVectorizer()
    X_text = vectorizer.fit_transform(texts)

    mnb = MultinomialNB(alpha=1.0)  # Laplace smoothing
    mnb.fit(X_text, labels)
    test_emails = ["free cash offer", "meeting with team"]
    test_vec = vectorizer.transform(test_emails)
    print(f"Predictions: {mnb.predict(test_vec)}")
    print(f"Probabilities:\n{mnb.predict_proba(test_vec)}")

    # --- Bernoulli NB (binary features) ---
    bnb = BernoulliNB(alpha=1.0)
    bnb.fit(X_text.sign(), labels)  # binary presence
    print(f"Bernoulli NB predictions: {bnb.predict(test_vec.sign())}")
    ```

    ### From Scratch

    ```python
    import numpy as np

    class GaussianNBScratch:
        def fit(self, X, y):
            self.classes = np.unique(y)
            self.priors = {}
            self.mean = {}
            self.var = {}

            for c in self.classes:
                X_c = X[y == c]
                self.priors[c] = len(X_c) / len(X)
                self.mean[c] = X_c.mean(axis=0)
                self.var[c] = X_c.var(axis=0) + 1e-9  # smoothing

        def _log_likelihood(self, x, c):
            return -0.5 * np.sum(np.log(2 * np.pi * self.var[c]) +
                                 (x - self.mean[c]) ** 2 / self.var[c])

        def predict(self, X):
            predictions = []
            for x in X:
                log_posteriors = {}
                for c in self.classes:
                    log_posteriors[c] = np.log(self.priors[c]) + self._log_likelihood(x, c)
                predictions.append(max(log_posteriors, key=log_posteriors.get))
            return np.array(predictions)

        def predict_proba(self, X):
            probas = []
            for x in X:
                log_posts = {}
                for c in self.classes:
                    log_posts[c] = np.log(self.priors[c]) + self._log_likelihood(x, c)
                # Convert to probabilities via softmax
                max_log = max(log_posts.values())
                exp_posts = {c: np.exp(lp - max_log) for c, lp in log_posts.items()}
                total = sum(exp_posts.values())
                probas.append([exp_posts[c] / total for c in self.classes])
            return np.array(probas)

    class MultinomialNBScratch:
        def __init__(self, alpha=1.0):
            self.alpha = alpha

        def fit(self, X, y):
            self.classes = np.unique(y)
            self.class_count = {}
            self.feature_count = {}
            self.priors = {}

            for c in self.classes:
                X_c = X[y == c]
                self.class_count[c] = X_c.sum(axis=0)
                self.feature_count[c] = self.class_count[c].sum()
                self.priors[c] = len(X_c) / len(X)

            self.vocab_size = X.shape[1]

        def _log_likelihood(self, x, c):
            numerator = self.class_count[c] + self.alpha
            denominator = self.feature_count[c] + self.alpha * self.vocab_size
            return np.sum(x * np.log(numerator / denominator))

        def predict(self, X):
            predictions = []
            for x in X:
                log_posts = {}
                for c in self.classes:
                    log_posts[c] = np.log(self.priors[c]) + self._log_likelihood(x, c)
                predictions.append(max(log_posts, key=log_posts.get))
            return np.array(predictions)

    # Usage
    gnb_scratch = GaussianNBScratch()
    gnb_scratch.fit(X_train, y_train)
    print(f"Gaussian NB (scratch) Accuracy: {np.mean(gnb_scratch.predict(X_test) == y_test):.4f}")
    ```

## Interview Angle

**What interviewers ask:**
1. "Why does Naive Bayes work well despite the independence assumption being violated?"
2. "What is Laplace smoothing and why do we need it?"
3. "When would you choose Naive Bayes over logistic regression?"
4. "Are the probability estimates from Naive Bayes reliable?"

**What they look for:**
- Understanding that classification only requires the correct ranking, not accurate probabilities. Even with biased probabilities, the argmax can be correct.
- Knowledge that Laplace smoothing ($\alpha > 0$) prevents zero probabilities for unseen feature-class combinations.
- Recognition that Naive Bayes excels with small training sets and high-dimensional sparse data (text).
- Awareness that Naive Bayes probabilities are poorly calibrated — often pushed toward 0 or 1.

## Common Follow-Up Questions

1. **"Why is Naive Bayes good for text classification?"**
   High dimensionality (thousands of word features) with sparse data. The independence assumption acts as a strong regularizer. Training is $O(n \cdot m)$ — very fast. Works well even with small datasets.

2. **"What happens when a feature has zero probability?"**
   If any $P(x_j \mid C_k) = 0$, the entire product becomes zero regardless of other features. Laplace smoothing ($\alpha = 1$) adds a small count to every feature-class combination, preventing this.

3. **"How do you handle continuous features?"**
   Gaussian NB assumes normal distribution per class. If features are not normally distributed, consider discretizing them (binning) or using kernel density estimation.

4. **"Is Naive Bayes a generative or discriminative model?"**
   Generative. It models $P(\mathbf{x} \mid C_k)$ and $P(C_k)$, then derives $P(C_k \mid \mathbf{x})$ via Bayes' theorem. Logistic regression is discriminative — it directly models $P(C_k \mid \mathbf{x})$.

## Common Mistakes & Misconceptions

- **"Naive Bayes is always inferior to more complex models."** — For text classification with small data, it often matches or beats logistic regression and SVMs. The simplicity is a feature, not a bug.
- **"The independence assumption must hold for Naive Bayes to work."** — Violations hurt probability estimates but often don't hurt classification accuracy. Dependencies that are similar across classes cancel out in the argmax.
- **"You can use Naive Bayes probabilities directly."** — They're often poorly calibrated. If you need reliable probabilities, use Platt scaling or isotonic regression, or switch to a model like logistic regression.
- **"Multinomial NB and Bernoulli NB are the same."** — Multinomial NB uses word counts; Bernoulli NB uses binary presence/absence. Bernoulli NB penalizes absence of a feature, which can hurt with long documents.

## Connections

- **[Logistic Regression](./logistic-regression.md)** — Both are linear classifiers. Naive Bayes is generative (models $P(\mathbf{x}|C)$); logistic regression is discriminative (models $P(C|\mathbf{x})$). With infinite data, logistic regression typically wins; with limited data, Naive Bayes can be competitive.
- **[Support Vector Machines](./svms.md)** — SVMs find a geometric decision boundary; Naive Bayes computes posterior probabilities. SVMs need support vectors; NB uses all training data's statistics.
- **[Decision Trees](./decision-trees-random-forests.md)** — Trees handle feature interactions naturally; Naive Bayes ignores them by design. Trees are non-parametric; NB is parametric.
- **[Linear Regression](./linear-regression.md)** — Gaussian NB with shared variance across classes is equivalent to linear discriminant analysis, which is related to linear regression.

## Where to go next

- Continue your journey with [Logistic Regression](./logistic-regression.md)
- Explore [Probabilistic Foundations](../probabilistic-foundations.md)

## Walkthrough

???+ example "Step 1: Text classification with bag-of-words"
    
    Email spam classification with **m = 500** emails, vocabulary size **V = 10,000** words.
    
    Two classes: spam ($C_1$) and not-spam ($C_0$). 150 spam, 350 not-spam.
    
    Priors:

    $$P(C_1) = \frac{150}{500} = 0.30, \quad P(C_0) = \frac{350}{500} = 0.70$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Representation: each email is a count vector $\mathbf{x}$ of length 10,000 — one entry per word in the vocabulary.
    e.g. email containing 'offer'(idx=42, count=2), 'free'(idx=108, count=1), 'meeting'(idx=2501, count=1).

??? example "Step 2: Compute class-conditional probabilities"
    
    For Multinomial Naive Bayes with Laplace smoothing ($\alpha = 1$):
    
    $$P(x_j \mid C_k) = \frac{N_{kj} + \alpha}{N_k + \alpha \cdot V}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Word 'offer' appears in 120 spam emails (total 450 spam word occurrences) and 30 not-spam emails (total 2,400 not-spam occurrences):
    
    $$P(\text{'offer'} \mid \text{spam}) = \frac{120 + 1}{450 + 10,000} = 0.0117$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$P(\text{'offer'} \mid \text{not-spam}) = \frac{30 + 1}{2,400 + 10,000} = 0.0022$$

    
    'offer' is **5.3× more likely** in spam.

??? example "Step 3: Classify a new email"
    
    New email contains: 'offer'(×1), 'free'(×2), 'winner'(×1), 'meeting'(×0).
    
    Compute log-probabilities for spam:

    $$
    \log P(C_1 \mid \mathbf{x}) \propto \log P(C_1) + \sum_j x_j \log P(x_j \mid C_1)
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Spam score:

    $$\log(0.30) + 1\cdot\log(0.0117) + 2\cdot\log(0.0094) + 1\cdot\log(0.0063) + 0 + \dots$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$= -1.204 + (-4.449) + 2\cdot(-4.667) + (-5.067) = -20.054$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Not-spam score:

    $$\log(0.70) + 1\cdot\log(0.0022) + 2\cdot\log(0.0018) + 1\cdot\log(0.0005) = -24.832$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Spam score is higher ($-20.05 > -24.83$) → predict **spam**.

??? example "Step 4: Additive smoothing effect"
    
    Without Laplace smoothing ($\alpha = 0$):
    If 'winner' never appeared in not-spam training, $P(\text{'winner'} \mid \text{not-spam}) = 0$ → entire product becomes 0.
    
    With $\alpha = 1$:

    $$P(\text{'winner'} \mid \text{spam}) = \frac{45 + 1}{450 + 10,000} = 0.0044$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$P(\text{'winner'} \mid \text{not-spam}) = \frac{0 + 1}{2,400 + 10,000} = 0.00008$$

    
    The smoothing ensures no zero probabilities while barely affecting well-estimated frequencies.

??? example "Step 5: Cross-validation results"
    
    5-fold cross-validation on 500 emails:
    
    | Fold | Accuracy | Precision | Recall | F1 |
    |------|----------|-----------|--------|-----|
    | 1    | 93.0% | 85.7% | 90.0% | 0.878 |
    | 2    | 91.0% | 82.6% | 86.7% | 0.846 |
    | 3    | 94.0% | 88.0% | 93.3% | 0.906 |
    | 4    | 92.0% | 84.0% | 90.0% | 0.869 |
    | 5    | 90.0% | 80.8% | 83.3% | 0.820 |
    
    Mean: 92.0% accuracy, F1 = 0.864.
    Logistic regression on same data: 93.5% — comparable performance with simpler model.


## Walkthrough

???+ example "Step 1: Text classification with bag-of-words"
    
    Email spam classification with **m = 500** emails, vocabulary size **V = 10,000** words.
    
    Two classes: spam ($C_1$) and not-spam ($C_0$). 150 spam, 350 not-spam.
    
    Priors:

    $$P(C_1) = \frac{150}{500} = 0.30, \quad P(C_0) = \frac{350}{500} = 0.70$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Representation: each email is a count vector $\mathbf{x}$ of length 10,000 — one entry per word in the vocabulary.
    e.g. email containing 'offer'(idx=42, count=2), 'free'(idx=108, count=1), 'meeting'(idx=2501, count=1).

??? example "Step 2: Compute class-conditional probabilities"
    
    For Multinomial Naive Bayes with Laplace smoothing ($\alpha = 1$):
    
    $$P(x_j \mid C_k) = \frac{N_{kj} + \alpha}{N_k + \alpha \cdot V}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Word 'offer' appears in 120 spam emails (total 450 spam word occurrences) and 30 not-spam emails (total 2,400 not-spam occurrences):
    
    $$P(\text{'offer'} \mid \text{spam}) = \frac{120 + 1}{450 + 10,000} = 0.0117$$

    This line isolates the intermediate quantity that the next equation solves or substitutes.



    $$P(\text{'offer'} \mid \text{not-spam}) = \frac{30 + 1}{2,400 + 10,000} = 0.0022$$

    
    'offer' is **5.3× more likely** in spam.

??? example "Step 3: Classify a new email"
    
    New email contains: 'offer'(×1), 'free'(×2), 'winner'(×1), 'meeting'(×0).
    
    Compute log-probabilities for spam:

    $$
    \log P(C_1 \mid \mathbf{x}) \propto \log P(C_1) + \sum_j x_j \log P(x_j \mid C_1)
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Spam score:

    $$\log(0.30) + 1\cdot\log(0.0117) + 2\cdot\log(0.0094) + 1\cdot\log(0.0063) + 0 + \dots$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$= -1.204 + (-4.449) + 2\cdot(-4.667) + (-5.067) = -20.054$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Not-spam score:

    $$\log(0.70) + 1\cdot\log(0.0022) + 2\cdot\log(0.0018) + 1\cdot\log(0.0005) = -24.832$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    Spam score is higher ($-20.05 > -24.83$) → predict **spam**.

??? example "Step 4: Additive smoothing effect"
    
    Without Laplace smoothing ($\alpha = 0$):
    If 'winner' never appeared in not-spam training, $P(\text{'winner'} \mid \text{not-spam}) = 0$ → entire product becomes 0.
    
    With $\alpha = 1$:

    $$P(\text{'winner'} \mid \text{spam}) = \frac{45 + 1}{450 + 10,000} = 0.0044$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


    $$P(\text{'winner'} \mid \text{not-spam}) = \frac{0 + 1}{2,400 + 10,000} = 0.00008$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        For Walkthrough, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

    
    The smoothing ensures no zero probabilities while barely affecting well-estimated frequencies.

??? example "Step 5: Cross-validation results"
    
    5-fold cross-validation on 500 emails:
    
    | Fold | Accuracy | Precision | Recall | F1 |
    |------|----------|-----------|--------|-----|
    | 1    | 93.0% | 85.7% | 90.0% | 0.878 |
    | 2    | 91.0% | 82.6% | 86.7% | 0.846 |
    | 3    | 94.0% | 88.0% | 93.3% | 0.906 |
    | 4    | 92.0% | 84.0% | 90.0% | 0.869 |
    | 5    | 90.0% | 80.8% | 83.3% | 0.820 |
    
    Mean: 92.0% accuracy, F1 = 0.864.
    Logistic regression on same data: 93.5% — comparable performance with simpler model.


## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does Naive Bayes work well for text classification despite the independence assumption being clearly violated?", "options": ["Text features are actually independent, so the assumption holds", "Classification only requires correct ranking of probabilities, not accurate values — dependencies that are similar across classes cancel out in the argmax", "The independence assumption is automatically relaxed when using Laplace smoothing", "Naive Bayes uses a neural network internally to learn feature dependencies"], "correct": 1, "explanation": "For classification, we only need the argmax to select the correct class, not accurate probability estimates. When feature dependencies are similar across classes (e.g., words &#39;San&#39; and &#39;Francisco&#39; co-occur regardless of class), they cancel out in the comparison. The independence assumption acts as a strong regularizer, which helps with small datasets."}, {"question": "What problem does Laplace smoothing solve in Multinomial Naive Bayes, and how does it work?", "options": ["It prevents overfitting by reducing model complexity — it removes rare features", "It prevents zero probabilities for unseen feature-class combinations by adding a small count alpha to every feature", "It normalizes the feature counts to sum to 1 for each class", "It converts count features to TF-IDF weights for better performance"], "correct": 1, "explanation": "If a feature never appears with a class in training data, its probability is zero, which zeros out the entire product regardless of other features. Laplace smoothing (alpha=1) adds a small pseudo-count to every feature-class combination, ensuring no probability is exactly zero while barely affecting well-estimated probabilities."}, {"question": "What is the key difference between Multinomial Naive Bayes and Bernoulli Naive Bayes?", "options": ["Multinomial handles continuous features; Bernoulli handles categorical features", "Multinomial uses word counts/frequencies; Bernoulli uses binary presence/absence of features", "Multinomial requires Gaussian-distributed features; Bernoulli does not", "Multinomial is a generative model; Bernoulli is a discriminative model"], "correct": 1, "explanation": "Multinomial NB models feature counts (e.g., how many times each word appears in a document), making it suitable for text with frequency information. Bernoulli NB models binary presence/absence (whether each word appears at all), which penalizes absence of features and can hurt performance on long documents."}, {"question": "Is Naive Bayes a generative or discriminative model, and what does that mean in practice?", "options": ["Discriminative — it directly models P(C|x) like logistic regression", "Generative — it models P(x|C) and P(C), then derives P(C|x) via Bayes&#39; theorem", "It is both generative and discriminative depending on the variant used", "Neither — it is a non-parametric model like decision trees"], "correct": 1, "explanation": "Naive Bayes is generative because it models the likelihood P(x|C) and prior P(C), then uses Bayes&#39; theorem to compute the posterior P(C|x). Logistic regression is discriminative — it directly models P(C|x). With infinite data, discriminative models typically win, but generative models like Naive Bayes can be competitive with limited data."}, {"question": "Why are Naive Bayes probability estimates often poorly calibrated?", "options": ["The model is too simple to learn accurate probabilities", "The independence assumption causes the product of probabilities to be pushed toward 0 or 1, exaggerating confidence", "Laplace smoothing corrupts the probability estimates", "Naive Bayes only outputs binary predictions, not probabilities"], "correct": 1, "explanation": "When features are multiplied together under the independence assumption, even small individual probabilities compound to push posteriors toward extreme values (near 0 or 1). This makes Naive Bayes overconfident in its predictions. If you need reliable probabilities, use Platt scaling or isotonic regression to recalibrate."}]'></div>

<div class="flashcard-deck" data-deck-id="naive-bayes" data-cards='[
  {"front": "What is the naive independence assumption in Naive Bayes?", "back": "All features are conditionally independent given the class label. This factorizes the joint likelihood into a product of per-feature probabilities P(x_j | C_k)."},
  {"front": "Why does Naive Bayes work well despite the independence assumption being violated?", "back": "Classification only requires correct ranking of probabilities, not accurate values. Dependencies that are similar across classes cancel out in the argmax comparison."},
  {"front": "What problem does Laplace smoothing solve in Naive Bayes?", "back": "It prevents zero probabilities for unseen feature-class combinations by adding a small pseudo-count alpha to every feature-class pair."},
  {"front": "What is the difference between Multinomial NB and Bernoulli NB?", "back": "Multinomial NB uses word counts (frequency of occurrence), while Bernoulli NB uses binary presence or absence. Bernoulli explicitly penalizes absence of features."},
  {"front": "How does Gaussian NB handle continuous features?", "back": "It assumes each feature follows a normal distribution within each class, estimating the mean and variance from the training data."},
  {"front": "Is Naive Bayes a generative or discriminative model?", "back": "It is generative. It models P(x | C_k) and P(C_k), then derives P(C_k | x) via Bayes theorem. Logistic regression is discriminative as it models P(C_k | x) directly."},
  {"front": "Are Naive Bayes probability estimates reliable?", "back": "No, they are often poorly calibrated and pushed toward 0 or 1. Use Platt scaling or isotonic regression if calibrated probabilities are needed."}
]'></div>

