---
title: Probabilistic Foundations
tags:
  - ml-fundamentals
  - probability
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Probabilistic Foundations

## TL;DR

Most of what ML algorithms do can be understood as reasoning under uncertainty. Three ideas appear everywhere: **Bayes' theorem** — a formula for updating your belief about something once you've seen evidence (if a medical test comes back positive, how likely is it that you actually have the disease?). **MLE (Maximum Likelihood Estimation)** — finding the model parameters that make the training data as probable as possible (what setting of knobs would have most naturally produced the data I'm seeing?). **MAP (Maximum a Posteriori)** — same as MLE, but also incorporating prior beliefs to prevent overfitting (like MLE but with a gentle nudge toward simpler answers). Understanding these three ideas reveals why common loss functions like cross-entropy exist and what they're actually optimizing for.

## Intuition

Imagine you're a doctor. A patient comes in with a cough. Before running any tests, you have a **prior belief** about what they might have (common cold is more likely than lung cancer). A chest X-ray comes back abnormal — this is **evidence**. Bayes' theorem tells you exactly how to update your belief: the probability of lung cancer increases, but since the prior was low, it's still probably not cancer. This is the core of probabilistic reasoning: start with prior beliefs, observe evidence, update to get posterior beliefs.

MLE says: "What disease would make this X-ray most likely?" It ignores priors and just fits the data. MAP says: "What disease is most likely given both this X-ray and how common each disease is?" It balances data fit with prior knowledge.

## How It Works

### Bayes' Theorem

The cornerstone of probabilistic inference:

$$P(A|B) = \frac{P(B|A) \cdot P(A)}{P(B)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **P(A|B)** is the probability of **A** given you know **B** happened. **P(B|A)** is the reverse: how likely is **B** if **A** were true? **P(A)** is how likely **A** is in general (the prior). Bayes' rule multiplies those two and divides by **P(B)** — the overall chance of **B** happening — so the result is properly normalized. It lets you "flip" conditional probabilities: knowing P(symptom|disease), you can find P(disease|symptom).

In ML context, we typically write this as:

$$P(\theta | D) = \frac{P(D | \theta) \cdot P(\theta)}{P(D)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The core idea is that you start with a hunch and let new evidence sharpen it. The hunch is the **prior P(θ)** — what you believed before any data, like "flu is more likely than malaria." The evidence is the **likelihood P(D|θ)** — how plausible this test result would be *if* your hunch were true. Bayes' theorem **P(θ|D) = P(D|θ)·P(θ)/P(D)** blends those two into the **posterior**, your updated belief after seeing the test. Because the denominator **P(D)** only rescales everything to add up to one, the posterior always lands between your hunch and the data, never contradicting either.

Where:
- $P(\theta | D)$ = **posterior**: probability of parameters $\theta$ given observed data $D$
- $P(D | \theta)$ = **likelihood**: probability of observing data $D$ given parameters $\theta$
- $P(\theta)$ = **prior**: our belief about parameters before seeing data
- $P(D)$ = **evidence** (marginal likelihood): normalizing constant, $P(D) = \int P(D|\theta)P(\theta)d\theta$

**Key insight**: The posterior is proportional to likelihood times prior:

$$P(\theta | D) \propto P(D | \theta) \cdot P(\theta)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    You don't need the exact denominator to pick the best explanation. The numerator **P(D|θ)·P(θ)** already ranks every candidate: how well the data fits (**P(D|θ)**) times how believable it was to begin with (**P(θ)**). Since **P(D)** is the same fixed number for every candidate, it just rescales all scores equally. So whichever **θ** maximizes the product also maximizes the true **posterior** — proportionality is all you need, which is why we can optimize on a log scale and skip the messy normalizer.

This is why we often don't compute $P(D)$ — it's a constant with respect to $\theta$.

### Maximum Likelihood Estimation (MLE)

MLE finds the parameter values that maximize the likelihood of the observed data:

$$\hat{\theta}_{\text{MLE}} = \arg\max_\theta P(D | \theta) = \arg\max_\theta \prod_{i=1}^{n} P(x_i | \theta)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **θ̂_MLE** is the value of **θ** that makes the observed data **D** most probable. Because each observation **xᵢ** is assumed independent, the joint probability is a product **∏ P(xᵢ|θ)** — multiply together how likely each data point is under that parameter value.

In practice, we maximize the **log-likelihood** (products become sums, easier to optimize):

$$\hat{\theta}_{\text{MLE}} = \arg\max_\theta \sum_{i=1}^{n} \log P(x_i | \theta)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    MLE is the "trust the evidence, ignore the hunch" way of guessing. Taking log turns the product **∏ P(xᵢ|θ)** into a sum **Σ log P(xᵢ|θ)** — same winner, but sums are far easier to optimize with calculus. The log is monotone, so the **θ** that maximizes the log-likelihood also maximizes the raw likelihood. It asks which parameter **θ** makes the observed clues **x₁ … xₙ** look most probable, scoring each suspect by the product of per-clue likelihoods **P(xᵢ|θ)**. We take logs and turn that product into a sum **Σ log P(xᵢ|θ)** purely for convenience — sums are far easier to maximize than products. The suspect with the highest total score wins. Because no prior is allowed, the data alone decides, which is great with lots of data but risky when evidence is thin.

**Examples of MLE:**
- **Gaussian**: $\hat{\mu} = \bar{x}$, $\hat{\sigma}^2 = \frac{1}{n}\sum(x_i - \bar{x})^2$ (the biased variance estimator)
- **Bernoulli**: $\hat{p} = \frac{\text{count of successes}}{n}$
- **Linear regression with Gaussian noise**: MLE for $w$ is equivalent to minimizing MSE

**Properties:**
- Consistent (converges to true parameters as $n \to \infty$)
- Asymptotically efficient (achieves the Cramér-Rao lower bound)
- Can overfit with small samples (no regularization)

### Maximum A Posteriori (MAP) Estimation

MAP incorporates a prior distribution over parameters:

$$\hat{\theta}_{\text{MAP}} = \arg\max_\theta P(\theta | D) = \arg\max_\theta P(D | \theta) \cdot P(\theta)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **θ̂_MAP** maximizes the posterior **P(θ|D)**, which by Bayes' rule equals **P(D|θ)·P(θ)** (up to a constant). Compared to MLE which only uses **P(D|θ)**, MAP also multiplies by the prior **P(θ)**, so implausible **θ** values are penalized even if they fit the data well.

Equivalently:

$$\hat{\theta}_{\text{MAP}} = \arg\max_\theta \left[\sum_{i=1}^{n} \log P(x_i | \theta) + \log P(\theta)\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    MAP is MLE with a dollop of common sense added. In log space, **Σ log P(xᵢ|θ)** is the data fit term and **log P(θ)** is the prior term. Maximizing their sum means the winner must fit the data well *and* be a priori plausible. With a Gaussian prior on **θ**, **log P(θ)** becomes **−λ‖θ‖²** — Ridge regression. With a Laplace prior, it becomes **−λ‖θ‖₁** — Lasso. Like MLE it rewards how well the clues fit, but it also weights each suspect **θ** by how plausible it was beforehand through **log P(θ)**. A suspect with an alibi gets a head start, while a total stranger is penalized before the evidence even speaks. Since fit and prior compete, MAP resists the wild, over-confident explanations MLE might chase. Feed it enough clues and the prior fades away, so MAP smoothly converges to MLE.

**The regularization connection:**
- With a Gaussian prior $P(\theta) \propto \exp(-\frac{\lambda}{2}\|\theta\|^2)$, MAP = Ridge regression (L2 regularization)
- With a Laplace prior $P(\theta) \propto \exp(-\lambda\|\theta\|_1)$, MAP = Lasso regression (L1 regularization)

**MAP vs. MLE:**
- MLE is MAP with a uniform prior (no prior knowledge).
- MAP is regularized MLE — the prior acts as a regularizer.
- With lots of data, MAP converges to MLE (data overwhelms the prior).

### Naive Bayes Classifier

A direct application of Bayes' theorem to classification. For class $c$ and features $x_1, \ldots, x_d$:

$$P(c | x) \propto P(c) \prod_{j=1}^{d} P(x_j | c)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to score each category by multiplying up the evidence for it. **P(c)** is the prior class probability. **P(xⱼ|c)** is how likely feature **j** is given class **c** — independently for each **j**. The product **∏ P(xⱼ|c)** multiplies together the likelihoods of all **d** features. Multiplied by **P(c)** and you get a score proportional to **P(c|x)** — pick the class with the highest score. A spam filter reads each word **xⱼ** and asks how often spam **c** contains that word — that odd is **P(xⱼ|c)**. It multiplies all those word-odds together and tacks on how common spam is overall, **P(c)**. Whichever class gives the biggest product wins the prediction. The independence shortcut is rough, yet the math stays simple, fast, and accurate enough to sort email remarkably well.

The "naive" assumption: features are conditionally independent given the class. Despite this being almost always wrong, Naive Bayes works surprisingly well in practice (text classification, spam filtering) because:
- It only needs the correct ranking of probabilities, not exact values.
- With many features, errors from the independence assumption tend to cancel out.
- It has very few parameters, so it rarely overfits.

### Generative vs. Discriminative Models

- **Generative models** model $P(x, y)$ or $P(x|y)$ and use Bayes' rule to get $P(y|x)$. Examples: Naive Bayes, Gaussian Mixture Models, Hidden Markov Models.
- **Discriminative models** directly model $P(y|x)$. Examples: logistic regression, neural networks, SVMs.

Generative models can generate new data samples and handle missing data naturally. Discriminative models typically achieve better classification accuracy because they focus on the decision boundary.

## Key Equations

**Bayes' Theorem**:

$$P(\theta | D) = \frac{P(D | \theta) P(\theta)}{P(D)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **P(θ|D)** is what you want — how probable are parameters **θ** after seeing data **D**. It equals **P(D|θ)** (how well **θ** explains the data) times **P(θ)** (how plausible **θ** was before) divided by **P(D)** (a normalizing constant ensuring probabilities sum to 1). The posterior **P(θ|D)** is always between your prior and what the data supports.

Where:
- $\theta$ = parameters (or hypotheses)
- $D$ = observed data
- $P(D) = \int P(D|\theta)P(\theta)d\theta$ (evidence)

**MLE for Gaussian parameters**:

$$\hat{\mu}_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^{n} x_i, \quad \hat{\sigma}^2_{\text{MLE}} = \frac{1}{n}\sum_{i=1}^{n}(x_i - \hat{\mu})^2$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Estimating a coin's fairness is just averaging. From **n** flips, MLE counts total heads **Σxᵢ** and divides by **n** to get the mean **μ̂**, then measures spread by averaging each flip's squared gap from that mean, **(xᵢ − μ̂)²**, to get **σ̂²**. Dividing by **n** rather than **n−1** makes the variance estimate slightly too small on small samples — a known quirk of trusting the data exactly, not a real mistake. With more flips the gap shrinks and the estimate becomes trustworthy.

Note: MLE gives the biased variance estimator (divides by $n$, not $n-1$).

**MAP with Gaussian prior (Ridge)**:

$$\hat{w}_{\text{MAP}} = \arg\min_w \|Xw - y\|_2^2 + \lambda \|w\|_2^2$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The intuition is fitting a line while gently insisting it stay simple. The term **‖Xw − y‖²** measures how badly the line misses the data, and **λ‖w‖²** penalizes large, wild slopes. The knob **λ** sets the tug-of-war: crank it up and every weight is pulled toward zero (a strong prior that slopes stay small); turn it down and the data gets its way. This is exactly Ridge regression — a MAP estimate under a Gaussian prior on the weights — which is why Ridge stays well-behaved even on correlated features.

This is equivalent to MLE with prior $w \sim \mathcal{N}(0, \frac{1}{\lambda}I)$.

**Naive Bayes decision rule**:

$$\hat{y} = \arg\max_c P(c) \prod_{j=1}^{d} P(x_j | c)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    For each candidate class **c**, compute **P(c) · ∏ P(xⱼ|c)**: the prior **P(c)** says how common the class is, and each **P(xⱼ|c)** says how likely feature **j** is if that class is correct. The product ranks all classes by a combined score. **ŷ = argmax_c** picks the class with the highest score — the one that best matches both the prior and all the observed features simultaneously.

Where:
- $P(c)$ = prior probability of class $c$
- $P(x_j | c)$ = likelihood of feature $j$ given class $c$

## Code Implementation

### Scikit-learn

```python
import numpy as np
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Naive Bayes (generative)
gnb = GaussianNB()
gnb.fit(X_train, y_train)
print(f"Naive Bayes accuracy: {gnb.score(X_test, y_test):.4f}")
print(f"Class priors: {gnb.class_prior_}")
print(f"Class means:\n{gnb.theta_}")

# Logistic Regression (discriminative) — compare
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
print(f"Logistic Regression accuracy: {lr.score(X_test, y_test):.4f}")

# MAP estimation via regularization
from sklearn.linear_model import BayesianRidge
br = BayesianRidge()
br.fit(X_train, y_train)
print(f"Bayesian Ridge alpha (precision of prior): {br.alpha_:.4f}")
print(f"Bayesian Ridge lambda (precision of noise): {br.lambda_:.4f}")
```

### From Scratch

```python
import numpy as np

class GaussianNaiveBayes:
    """Naive Bayes with Gaussian likelihoods — from scratch."""

    def fit(self, X, y):
        self.classes = np.unique(y)
        self.n_classes = len(self.classes)
        n_features = X.shape[1]

        # Compute prior, mean, and variance for each class
        self.priors = np.zeros(self.n_classes)
        self.means = np.zeros((self.n_classes, n_features))
        self.variances = np.zeros((self.n_classes, n_features))

        for i, c in enumerate(self.classes):
            X_c = X[y == c]
            self.priors[i] = len(X_c) / len(X)
            self.means[i] = X_c.mean(axis=0)
            self.variances[i] = X_c.var(axis=0) + 1e-9  # smoothing

    def _log_likelihood(self, x, mean, var):
        """Log of Gaussian PDF."""
        return -0.5 * np.sum(np.log(2 * np.pi * var) + (x - mean)**2 / var)

    def predict(self, X):
        predictions = []
        for x in X:
            log_posteriors = []
            for i, c in enumerate(self.classes):
                log_prior = np.log(self.priors[i])
                log_lik = self._log_likelihood(x, self.means[i], self.variances[i])
                log_posteriors.append(log_prior + log_lik)
            predictions.append(self.classes[np.argmax(log_posteriors)])
        return np.array(predictions)


def mle_gaussian(X):
    """MLE for Gaussian parameters."""
    mu = X.mean(axis=0)
    sigma_sq = ((X - mu)**2).mean(axis=0)  # biased (MLE), not n-1
    return mu, sigma_sq


def map_linear_regression(X, y, alpha=1.0):
    """MAP estimation for linear regression with Gaussian prior (Ridge).

    Prior: w ~ N(0, (1/alpha) * I)
    Likelihood: y | X, w ~ N(Xw, (1/beta) * I)

    Posterior mode: w = (alpha*I + beta*X^T*X)^-1 * beta*X^T*y
    """
    n, d = X.shape
    # Assuming beta=1 for simplicity (known noise variance)
    w_map = np.linalg.solve(alpha * np.eye(d) + X.T @ X, X.T @ y)
    return w_map

# Compare MLE vs MAP
from sklearn.linear_model import LinearRegression, Ridge

X_reg = np.random.randn(50, 20)
y_reg = X_reg @ np.random.randn(20) + np.random.randn(50) * 0.5

# MLE (no regularization)
w_mle = np.linalg.lstsq(X_reg, y_reg, rcond=None)[0]

# MAP with Gaussian prior
w_map = map_linear_regression(X_reg, y_reg, alpha=1.0)

print(f"MLE weight norm: {np.linalg.norm(w_mle):.4f}")
print(f"MAP weight norm: {np.linalg.norm(w_map):.4f}")

# Verify with sklearn
ridge = Ridge(alpha=1.0).fit(X_reg, y_reg)
print(f"sklearn Ridge weight norm: {np.linalg.norm(ridge.coef_):.4f}")
print(f"MAP ≈ Ridge: {np.allclose(w_map, ridge.coef_)}")
```

## Interview Angle

**What interviewers ask:**
- "Explain Bayes' theorem and give a real-world application."
- "What's the difference between MLE and MAP? How does MAP relate to regularization?"
- "Why does Naive Bayes work well despite the independence assumption?"
- "When would you use a generative model vs. a discriminative model?"

**What they look for:**
- Ability to state Bayes' theorem and explain each component in plain English.
- Understanding that MLE = MAP with uniform prior, and that specific priors correspond to specific regularizers.
- Knowledge that Naive Bayes is a strong baseline for text classification, and understanding of why (simplicity, few parameters, works with small data).
- Awareness of the bias-variance implications: MLE can overfit (high variance), MAP trades bias for lower variance.

## Common Follow-Up Questions

1. **Why does MLE give the biased variance estimator?**

   MLE maximizes the likelihood, which for the Gaussian leads to dividing by $n$ instead of $n-1$. The $n-1$ correction (Bessel's correction) comes from requiring an unbiased estimator, which is a different criterion.
2. **What happens to MAP as data grows?**

   The likelihood term dominates, and MAP converges to MLE. The prior becomes irrelevant with enough data.
3. **Is logistic regression MLE or MAP?**

   Standard logistic regression is MLE (maximizes the conditional log-likelihood). With L2 penalty, it's MAP with a Gaussian prior on weights.
4. **Can you do full Bayesian inference instead of MAP?**

   Yes. Full Bayesian inference computes the entire posterior distribution, not just its mode. This gives uncertainty estimates but is computationally harder (MCMC, variational inference).

## Common Mistakes & Misconceptions

- **"MLE and MAP are the same thing."** — They coincide only with a uniform prior. With informative priors, MAP pulls estimates toward the prior mean.
- **"The prior doesn't matter with enough data."** — True asymptotically, but in practice (small to medium datasets), the prior can significantly affect results. This is why regularization (MAP) is so important.
- **"Naive Bayes assumes features are independent."** — It assumes conditional independence given the class, which is a weaker and different assumption. Features can be marginally dependent.
- **"Bayesian methods are always better."** — Full Bayesian inference is more principled but computationally expensive. For large datasets, MLE with regularization (approximate MAP) is often sufficient.
- **"Posterior = Likelihood × Prior" is exact.** — It's proportional. The evidence $P(D)$ is a normalizing constant that ensures the posterior integrates to 1.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"probabilistic-foundations","label":"Probabilistic Foundations","url":"./"},"next":[{"id":"bayesian-inference","label":"Bayesian Inference","url":"../math-foundations/probability-statistics/bayesian-inference.md"},{"id":"estimation-theory","label":"Estimation Theory","url":"../math-foundations/probability-statistics/estimation-theory.md"}],"related":[{"id":"regularization","label":"Regularization","url":"regularization.md","desc":"L1/L2 as MAP with Laplace/Gaussian priors"},{"id":"bias-variance","label":"Bias-Variance Tradeoff","url":"bias-variance-tradeoff.md","desc":"MLE vs MAP bias-variance"},{"id":"cross-validation","label":"Cross-Validation","url":"cross-validation.md","desc":"Select prior strength"},{"id":"probability-fundamentals","label":"Probability Fundamentals","url":"../math-foundations/probability-statistics/probability-fundamentals.md","desc":"Bayes theorem and conditional probability"}]}'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the difference between MLE and MAP estimation?", "options": ["MLE maximizes the likelihood P(D|θ), while MAP maximizes the posterior P(θ|D) = P(D|θ)·P(θ); MLE is equivalent to MAP with a uniform prior", "MLE works only for Gaussian distributions while MAP works for any distribution", "MLE requires labeled data while MAP works with unlabeled data", "MLE and MAP are identical methods with different names"], "correct": 0, "explanation": "MLE finds parameters that maximize P(D|θ). MAP finds parameters that maximize P(θ|D) ∝ P(D|θ)·P(θ), incorporating a prior. When the prior is uniform (uninformative), MAP reduces to MLE. With informative priors, MAP pulls estimates toward the prior mean."}, {"question": "How does MAP estimation relate to regularization in linear regression?", "options": ["MAP has no connection to regularization — they are unrelated concepts", "MAP with a Gaussian prior w ~ N(0, (1/λ)I) is equivalent to Ridge regression (L2); MAP with a Laplace prior is equivalent to Lasso (L1)", "MAP always produces the same results as MLE regardless of the prior", "Regularization is a heuristic that approximates MAP only in theory but not in practice"], "correct": 1, "explanation": "The MAP objective is log-likelihood + log-prior. With a Gaussian prior, log P(θ) ∝ -λ||w||², which is exactly the L2 Ridge penalty. With a Laplace prior, log P(θ) ∝ -λ||w||₁, which is the L1 Lasso penalty. This shows regularization is principled Bayesian inference."}, {"question": "Why does Naive Bayes work well for text classification despite the conditional independence assumption being violated?", "options": ["The independence assumption is actually true for text data", "Naive Bayes only needs to rank probabilities correctly, not estimate them precisely; with many features, errors from the independence assumption tend to cancel out, and the model has very few parameters so it rarely overfits", "Naive Bayes uses deep learning internally to handle dependencies", "The independence assumption is only violated for numeric features, not text features"], "correct": 1, "explanation": "Naive Bayes decomposes P(x|c) into a product of per-feature likelihoods. While features aren&#39;t truly independent, the model only needs correct ordering for classification. With many features, positive and negative dependency errors roughly cancel. Its simplicity (few parameters) also prevents overfitting on small datasets."}, {"question": "What is the key difference between generative and discriminative models?", "options": ["Generative models are always more accurate than discriminative models", "Generative models model P(x,y) or P(x|y) and can generate new samples; discriminative models directly model P(y|x) and typically achieve better classification accuracy", "Discriminative models can handle missing data while generative models cannot", "Generative models require less training data than discriminative models"], "correct": 1, "explanation": "Generative models (Naive Bayes, GMMs) model the joint distribution, enabling data generation and missing data handling. Discriminative models (logistic regression, SVMs, neural networks) model the decision boundary directly, often achieving better classification since they don&#39;t waste capacity modeling P(x)."}, {"question": "Why does MLE produce the biased variance estimator (dividing by n instead of n-1)?", "options": ["MLE is a flawed estimation method that always introduces bias", "MLE maximizes the likelihood function, which for the Gaussian leads to dividing by n; the n-1 correction (Bessel&#39;s correction) comes from requiring an unbiased estimator, a different optimization criterion", "The n-1 divisor is a regularization term added to MLE", "MLE uses n-1 for the mean but n for the variance by convention"], "correct": 1, "explanation": "MLE finds θ that maximizes P(D|θ). For the Gaussian, this gives σ²_MLE = (1/n)Σ(xᵢ - x̄)², which is biased because it uses the sample mean (estimated from data) rather than the true mean. The unbiased estimator divides by n-1 (Bessel&#39;s correction), but that comes from a different criterion (unbiasedness), not from maximum likelihood."}]'></div>

<div class="flashcard-deck" data-deck-id="probabilistic-foundations" data-cards='[{"front": "What is the difference between MLE and MAP estimation?", "back": "MLE maximizes the likelihood of observed data without using any prior knowledge. MAP incorporates a prior and maximizes the posterior, equivalent to MLE with regularization."}, {"front": "How does MAP estimation relate to regularization in linear regression?", "back": "MAP with a Gaussian prior on weights equals Ridge regression. MAP with a Laplace prior equals Lasso. The log-prior becomes the regularization penalty term."}, {"front": "Why does Naive Bayes work despite violating the independence assumption?", "back": "It only needs to rank probabilities correctly, not estimate them precisely. With many features, errors from the independence assumption tend to cancel out and the model rarely overfits."}, {"front": "What is the key difference between generative and discriminative models?", "back": "Generative models model the joint distribution and can generate new data samples. Discriminative models directly model the decision boundary and typically achieve better classification accuracy."}, {"front": "What happens to MAP estimation as data grows?", "back": "As data grows, the likelihood term dominates and MAP converges to MLE. The prior becomes irrelevant with enough data because evidence overwhelms the prior belief."}, {"front": "What is the relationship between MLE and MSE for linear regression?", "back": "For linear regression with Gaussian noise, MLE for the weights is equivalent to minimizing mean squared error. The Gaussian likelihood assumption leads directly to the squared error loss."}]'></div>


