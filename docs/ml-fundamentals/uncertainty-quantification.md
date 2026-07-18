---
title: "Uncertainty Quantification"
tags:
  - ml-fundamentals
  - uncertainty
  - conformal-prediction
  - "difficulty: advanced"
  - "company: google"
  - "company: meta"
  - "company: openai"
last_reviewed: 2026-07
---

# Uncertainty Quantification

## TL;DR

When an ML model says "I'm 90% confident this is cancer," that number is usually not trustworthy — models are often overconfident. **Uncertainty quantification** is about making confidence scores actually meaningful. Two sources of uncertainty: (1) **Data uncertainty** — some problems are genuinely ambiguous (a blurry image could be either disease or not), and no model can fix that. (2) **Model uncertainty** — the model doesn't have enough information or training data to be sure, but more data might help. **Conformal prediction** is the most practical tool: instead of outputting a single prediction, it outputs a set of likely answers guaranteed (with high probability) to contain the correct answer. For high-stakes applications like medical diagnosis, autonomous driving, or financial risk — knowing when the model is uncertain is just as important as knowing what it predicts.

## Intuition

You ask a medical diagnosis model: "does this X-ray show pneumonia?" It outputs 87% confidence. What does that number mean? If you've calibrated it properly, it means when the model says 87%, roughly 87 out of 100 such cases are correct. But that's not what most deployed models deliver.

Uncertainty comes in two flavors. **Aleatoric uncertainty** is the noise inherent in the data — same symptoms, different outcomes. You cannot reduce it with more data. **Epistemic uncertainty** is what you don't know because you haven't seen enough data — a rare disease presentation, an out-of-distribution scan. More data fixes epistemic uncertainty.

!!! tip "Analogy"
    Aleatoric uncertainty is the randomness of a coin flip. Epistemic uncertainty is not knowing whether the coin is fair. The first is irreducible; the second shrinks as you flip more.

## How It Works

### Aleatoric vs. Epistemic Uncertainty

**Aleatoric uncertainty** (from the Latin *alea* — dice game) captures irreducible randomness. Medical diagnosis: two patients with identical vitals and labs may respond differently to the same drug. No amount of data eliminates this variance. Heteroscedastic models learn to predict variance as a function of input: $\hat{\sigma}^2(x)$.

**Epistemic uncertainty** (from Greek *episteme* — knowledge) captures model ignorance. A model trained on 40-year-old adults has high epistemic uncertainty when asked about a 7-year-old. Data covers this gap. Bayesian neural nets capture epistemic uncertainty through a distribution over weights $p(\theta \mid \mathcal{D})$.

You need both. A self-driving car's perception model faces aleatoric uncertainty from fog (sensor noise) and epistemic uncertainty from a novel road sign it never trained on. The two demand different mitigations.

### Why Softmax Confidence Is Not Calibrated

A softmax layer converts logits to probabilities. But the maximum softmax probability is consistently overconfident — neural networks are poorly calibrated out of the box. A model with 92% accuracy might have only 70% expected calibration error, meaning when it says 90% confident, the true accuracy is closer to 70%.

The fix is **temperature scaling**: divide logits by a learned temperature $T > 0$ before softmax. This preserves the ranking (AUC stays the same) while adjusting confidence magnitudes. Platt scaling and isotonic regression are alternatives. These are covered in the [calibration guide](evaluation-metrics/calibration.md) — the short version: never trust raw softmax probabilities.

### Classical Toolbox (One Paragraph Each)

**Ensembles.** Train $M$ models with different random seeds or bootstrapped data. Prediction is the average; uncertainty is the variance across ensemble members. Disagreement among members signals epistemic uncertainty. Simple, works, costs $M \times$ compute.

**MC Dropout.** Dropout at inference is equivalent to approximate Bayesian inference under certain conditions. Run $T$ forward passes with dropout enabled, compute mean and variance. It is cheaper than ensembles (one model, many passes) but the uncertainty estimates are less reliable and calibration is worse.

**Quantile Regression.** Instead of predicting $\mathbb{E}[y \mid x]$, predict specified quantiles directly — e.g., the 5th and 95th percentiles. Use a pinball loss: $\sum \max(\tau(y - \hat{y}_\tau), (\tau-1)(y - \hat{y}_\tau))$. The interval $[\hat{y}_{0.05}, \hat{y}_{0.95}]$ gives a 90% prediction interval. No distributional assumptions required.

### Conformal Prediction (Centerpiece)

Conformal prediction is the UQ method that delivers on the promise: finite-sample coverage guarantees under only exchangeability (not i.i.d.). No Bayesian inference, no asymptotic arguments. Here is the split-conformal (also called inductive conformal) recipe — the practical variant.

#### Split-Conformal Recipe

1. Split the labeled data into a **training set** and a **calibration set**.
2. Train any model $\hat{f}$ on the training set.
3. Define a **nonconformity score** $s(x, y)$ that measures how strange a prediction is. For regression, the absolute residual works: $s(x, y) = |y - \hat{f}(x)|$.
4. Compute scores $s_i = s(x_i, y_i)$ on the calibration set of size $n$.
5. For a desired coverage level $1 - \alpha$ (e.g., 90%), compute the quantile:

$$\hat{q} = Q_{1-\alpha}\left(\{s_1, \ldots, s_n\} \cup \{\infty\}\right)$$

<!-- eli5-skip: explained in prose above -->

The $\infty$ ensures the finite-sample correction. Read this as: sort the scores, take the $\lceil (n+1)(1-\alpha) \rceil$-th smallest value. For 90% coverage with 1000 calibration points, $\hat{q}$ is roughly the 901st smallest residual.

Construct the prediction set for a new input $x_{\text{new}}$:

$$C(x_{\text{new}}) = \{y : s(x_{\text{new}}, y) \leq \hat{q}\}$$

<!-- eli5-skip: explained in prose above -->

For regression, this expands to $[\hat{f}(x_{\text{new}}) - \hat{q}, \; \hat{f}(x_{\text{new}}) + \hat{q}]$. For classification, it is the set of classes whose softmax score exceeds $1 - \hat{q}$ (using the score $s(x, y) = 1 - \hat{\pi}_y(x)$ where $\hat{\pi}_y$ is the predicted probability for class $y$).

???+ eli5 "🧸 Explain Like I'm 5"
    Conformal prediction is like making a smart guess where you give yourself a safety margin.
    Imagine guessing how many candies are in someone's hand. Instead of saying "exactly 12," you
    build a net that catches the answer most of the time: "somewhere between 10 and 14." You set
    the net width by looking at how wrong your guesses were on candies you already checked. If
    your guess was off by at most 3 for 90 out of 100 previous candies, you set the safety margin
    to 3. Now 90 out of 100 times, the true candy count lands in your net. That's the coverage
    guarantee — it works on new candies you haven't seen yet, with no fancy math tricks.

#### Coverage Guarantee

The marginal coverage guarantee is the headline:

$$P(Y_{\text{new}} \in C(X_{\text{new}})) \geq 1 - \alpha$$

<!-- eli5-skip: explained in prose above -->

Read this as: the probability that the true label falls inside the prediction set is at least $1 - \alpha$. This holds for any finite $n$, any model, any distribution — as long as the data are exchangeable.

| Symbol | Meaning |
|---|---|
| $Y_{\text{new}}$ | true label for the new point |
| $C(X_{\text{new}})$ | prediction set from conformal procedure |
| $1 - \alpha$ | target coverage (e.g., 0.90) |
| $n$ | number of calibration points |

The guarantee is marginal (averaged over all data), not conditional on a specific $x$. Conditional coverage is harder and an active research area.

**Worked numeric example:** You train a model to predict house prices. On $n = 500$ calibration houses, you compute absolute residuals. Sorted residuals: [0.02, 0.05, 0.10, ..., 4.2, 5.1, 8.3]. For 90% coverage ($\alpha = 0.10$), the index is $\lceil (501)(0.90) \rceil = 451$. The 451st residual is 3.7. For a new house predicted at \$450K, the 90% prediction interval is \$450K ± \$3.7K = [\$446.3K, \$453.7K]. You are guaranteed that at least 90% of such intervals contain the true price.

## Visual Explanation

```mermaid
graph LR
    subgraph "Data Splitting"
        A[All Labeled Data] --> B[Training Set]
        A --> C[Calibration Set]
    end
    B --> D[Train Model f̂]
    D --> E[Predict on Calibration]
    C --> E
    E --> F[Compute Scores s_i]
    F --> G[Quantile: q̂ = Q(scores, 1-α)]
    G --> H[New Point x_new]
    H --> I[Prediction Set C(x_new)]
    I --> J{Contains y_new?}
    J -->|Yes ✓| K[Covered]
    J -->|No ✗| L[Not Covered]
    style K fill:#9f9,stroke:#393
    style L fill:#f99,stroke:#933

linkStyle default stroke:#888,stroke-width:1.5px;
```

```mermaid
graph TD
    subgraph "Uncertainty Types"
        U[Uncertainty] --> A[Aleatoric - Irreducible Noise]
        U --> B[Epistemic - Model Ignorance]
        A --> A1["More data doesn't help"]
        B --> B1["More data DOES help"]
        A1 --> E1["Heuristic: heteroscedastic variance"]
        B1 --> E2["Heuristic: ensemble disagreement"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **Temperature scaling** adjusts logits $z_i$ by a learned temperature $T$ to improve calibration:

$$\hat{p}_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

<!-- eli5-skip: explained in prose above -->

   The softmax with temperature preserves the ranking — the largest logit stays largest. $T > 1$ softens probabilities, $T < 1$ sharpens them. Platt scaling and isotonic regression are parametric and non-parametric alternatives.

   <!-- eli5-skip: notation restatement of softmax with a temperature parameter -->

2. **Conformal prediction quantile** defines the threshold for the prediction set:

$$\hat{q} = Q_{1-\alpha}\left(\{s_1, \ldots, s_n\} \cup \{\infty\}\right)$$

<!-- eli5-skip: explained in prose above -->

   This is the $\lceil (n+1)(1-\alpha) \rceil$-th order statistic of the augmented score set. The $\infty$ term ensures the guarantee holds in finite samples. Without it, coverage could drop slightly below $1-\alpha$ for small $n$.

   ???+ eli5 "🧸 Explain Like I'm 5"
       Imagine you have a jar of 100 marbles with numbers on them (your scores). To find your
       safety margin, you line them up from smallest to biggest and pick the 91st marble (for 90%
       coverage). But here's the trick — you add one imaginary marble with the biggest possible
       number (infinity) at the end. This pushes your pick up by one spot, making the margin
       slightly wider. That little extra width is what guarantees your net will catch the target
       at least 90 out of 100 times, even when you only have a moderate number of marbles.

3. **Marginal coverage guarantee** states that prediction sets contain the true label with probability at least $1-\alpha$:

$$P(Y_{\text{new}} \in C(X_{\text{new}})) \geq 1 - \alpha$$

<!-- eli5-skip: explained in prose above -->

   The randomness is over both the calibration data and the new point. This is a distribution-free, finite-sample guarantee — no asymptotic approximation, no Gaussian assumption. The only catch: exchangeability (which holds for i.i.d. and for random permutations).

   ???+ eli5 "🧸 Explain Like I'm 5"
       The coverage guarantee is a promise about the whole game, not about a single turn. Imagine
       playing a carnival game where you toss a ring at a peg. The ring has a certain width (your
       prediction set). The guarantee says: if you played 100 rounds with fresh calibration pegs
       each time, at least 90 of your rings would catch the peg. It does NOT say the next ring
       has a 90% chance of catching — that's the marginal vs. conditional distinction. For safety
       applications, you often need the stronger conditional guarantee for each specific input,
       which is harder to achieve.

4. **Classification score function** uses softmax probabilities to define nonconformity:

$$s(x, y) = 1 - \hat{\pi}_y(x)$$

<!-- eli5-skip: explained in prose above -->

   The score is small when the model assigns high probability to the true class. The prediction set includes all classes $y$ for which $s(x_{\text{new}}, y) \leq \hat{q}$, which is equivalent to $\hat{\pi}_y(x_{\text{new}}) \geq 1 - \hat{q}$.

   <!-- eli5-skip: notation restatement of the classification score function; complement of the previous ELI5 covers the quantile usage -->

5. **Pinball loss** for quantile regression trains a model to predict the $\tau$-th quantile directly:

$$\rho_\tau(r) = \max(\tau r, (\tau-1) r)$$

<!-- eli5-skip: explained in prose above -->

   The loss is asymmetric: underestimating the $\tau$-th quantile costs $\tau$, overestimating costs $1-\tau$. For the median ($\tau=0.5$), this reduces to MAE.

   ???+ eli5 "🧸 Explain Like I'm 5"
       Pinball loss is like betting on a horse, but you get to set the odds. If you're betting
       on a 10-to-1 longshot (tau=0.10), you're punished more when the horse finishes ahead of
       your bet than when it finishes behind — because you were being conservative. For the
       median (tau=0.50), it's fair: under and over are penalized equally, just like asking
       "what's the middle guess?" The loss line is a V shape with the point at the quantile
       you're estimating, so the model learns to balance under- and over-prediction at that
       exact split.

## Code Implementation

### Split Conformal Prediction for Regression

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


def split_conformal_regression(
    X_train, y_train, X_calib, y_calib, X_test, alpha=0.1
):
    """Split conformal prediction for regression.

    Args:
        X_train, y_train: training data
        X_calib, y_calib: calibration data (held out from training)
        X_test: test points
        alpha: miscoverage level (default 0.1 = 90% coverage)

    Returns:
        y_pred: point predictions
        lower, upper: conformal prediction interval bounds
        q_hat: conformal quantile threshold
    """
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Nonconformity scores on calibration set
    y_calib_pred = model.predict(X_calib)
    scores = np.abs(y_calib - y_calib_pred)

    # Conformal quantile
    n = len(scores)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_hat = np.quantile(scores, q_level, method="higher")

    y_pred = model.predict(X_test)
    lower = y_pred - q_hat
    upper = y_pred + q_hat

    return y_pred, lower, upper, q_hat


def check_coverage(y_true, lower, upper):
    """Compute empirical coverage."""
    covered = np.sum((y_true >= lower) & (y_true <= upper))
    return covered / len(y_true)


# --- Demo on synthetic data ---
np.random.seed(42)
n = 1000
X = np.random.randn(n, 5)
y = X[:, 0] + 0.5 * np.sin(X[:, 1] * 3) + 0.2 * np.random.randn(n)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42
)
X_calib, X_test, y_calib, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

y_pred, lower, upper, q_hat = split_conformal_regression(
    X_train, y_train, X_calib, y_calib, X_test, alpha=0.1
)

coverage = check_coverage(y_test, lower, upper)
print(f"Target coverage: 90%")
print(f"Empirical coverage: {coverage:.1%}")
print(f"Conformal quantile (q_hat): {q_hat:.4f}")
print(f"Average interval width: {(upper - lower).mean():.4f}")
```

### Split Conformal Prediction for Classification

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def split_conformal_classification(
    X_train, y_train, X_calib, y_calib, X_test, alpha=0.1
):
    """Split conformal prediction for classification.

    Uses score s(x, y) = 1 - p(y|x) (softmax probability for class y).
    Prediction set = {y : 1 - p(y|x) <= q_hat}.
    """
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Nonconformity scores on calibration set
    proba_calib = model.predict_proba(X_calib)
    scores = 1 - proba_calib[np.arange(len(y_calib)), y_calib]

    # Conformal quantile
    n = len(scores)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_hat = np.quantile(scores, q_level, method="higher")

    # Prediction sets for test set
    proba_test = model.predict_proba(X_test)
    prediction_sets = []
    for probs in proba_test:
        in_set = np.where(1 - probs <= q_hat)[0]
        prediction_sets.append(set(in_set))

    return prediction_sets, q_hat, model.classes_


# --- Demo ---
np.random.seed(42)
n = 800
X = np.random.randn(n, 4)
y = (X[:, 0] + X[:, 1] > 0).astype(int)
y[:200] = 2  # third class for part of data

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42
)
X_calib, X_test, y_calib, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

pred_sets, q_hat, classes = split_conformal_classification(
    X_train, y_train, X_calib, y_calib, X_test, alpha=0.1
)

covered = sum(y_test[i] in pred_sets[i] for i in range(len(y_test)))
print(f"Coverage: {covered / len(y_test):.1%}")
print(f"Avg set size: {np.mean([len(s) for s in pred_sets]):.2f}")
```

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - **Conformal prediction** is the star — it gives finite-sample coverage guarantees with no distributional assumptions. Know the split-conformal recipe cold.
    - **Softmax confidence is not probability.** If they don't ask this, bring it up. It shows you understand a fundamental flaw in how most models are deployed.
    - **Aleatoric vs epistemic**: always frame which is which and how you mitigate each. Ensembles for epistemic, heteroscedastic loss for aleatoric.

**Common question phrasings:**

- "Give me a 95% guarantee, not a score — how would you build it?"
- "Your model outputs 0.9 confidence but is wrong 30% of the time. Diagnose and fix it."
- "Ensemble members disagree — what kind of uncertainty is that? How do you quantify it?"
- "Design a medical diagnosis system that can abstain when uncertain."
- "Compare conformal prediction to Bayesian neural nets for uncertainty."
- "Your fraud model is deployed; explain how you'd detect and handle out-of-distribution inputs."
- "What does the coverage guarantee in conformal prediction actually guarantee?"
- "Calibration vs sharpness — which matters more for a self-driving car's perception module?"

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Equating softmax confidence with probability**: Neural nets are overconfident. Always calibrate before interpreting scores as probabilities.
    - **Ignoring coverage-efficiency trade-off**: Conformal sets with 99% coverage may be trivially large. Pick your $1-\alpha$ based on the cost of wrong predictions vs. the cost of ambiguity.
    - **Assuming conformal guarantees are conditional**: $P(Y \in C(X)) \geq 1-\alpha$ is marginal, not conditional on $X$. For a specific $x$, coverage may be much lower. Research on conditional conformal prediction is active.
    - **Using variances that don't distinguish uncertainty types**: A model with high MC Dropout variance could have high aleatoric OR high epistemic uncertainty. Without decomposition, you can't decide whether to collect more data or accept irreducible noise.
    - **Forgetting that conformal prediction requires exchangeability**: Time series, drifted data, and domain shifts violate this. Adaptive conformal methods exist but the basic split-conformal assumes exchangeable data.
    - **Treating calibration as a one-time fix**: Production data drifts. Re-calibrate periodically and monitor expected calibration error over time.

## Connections

- **[Calibration](evaluation-metrics/calibration.md)**: Temperature scaling and Platt scaling are the prerequisites for turning softmax scores into meaningful probabilities.
- **[Probabilistic Foundations](probabilistic-foundations.md)**: Bayesian methods give principled uncertainty but require inference. Conformal prediction is a frequentist alternative with finite-sample guarantees.
- **[Active Learning](active-learning-weak-supervision.md)**: Uncertainty sampling uses model confidence — but only works if that confidence is calibrated.
- **[Human-in-the-Loop](../genai/agentic-systems/human-in-the-loop.md)**: Routing low-confidence predictions to humans is the canonical UQ application.
- **[Model Explainability](model-explainability.md)**: Uncertainty and explainability together tell you when and why the model is unsure.
- **[Anomaly Detection](unsupervised-learning/anomaly-detection.md)**: Out-of-distribution detection is closely related — it identifies inputs with high epistemic uncertainty.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "A model outputs 87% softmax confidence for a prediction. What does this number actually mean if the model is uncalibrated?", "options": ["The model is correct 87% of the time", "The model ranks this class highest and the raw logit magnitude was large, but the 87% has no guaranteed frequency interpretation", "There is an 87% chance the prediction is correct", "87% of similar predictions in the training set were correct"], "correct": 1, "explanation": "Neural network softmax outputs are consistently overconfident. Without calibration (temperature scaling, Platt scaling), the softmax value reflects relative logit magnitudes, not calibrated probabilities. A model averaging 70% accuracy could output 87% confidence on most predictions."}, {"question": "What is the key assumption required for split conformal prediction\u2019s coverage guarantee to hold?", "options": ["The data must be Gaussian", "The model must be a neural network", "The calibration and test data must be exchangeable", "The calibration set must be larger than 10,000 samples"], "correct": 2, "explanation": "Conformal prediction requires only exchangeability (roughly: the joint distribution of calibration and test data is invariant under permutation). This is weaker than i.i.d. and holds for random train/test splits. No distributional assumptions, no model constraints, no asymptotic arguments."}, {"question": "Your ensemble of 5 neural networks disagrees strongly on a test input. What kind of uncertainty does this indicate?", "options": ["Aleatoric uncertainty \u2014 the data is inherently noisy", "Epistemic uncertainty \u2014 the models disagree because the input is unlike their training distribution", "Irreducible error", "Label noise"], "correct": 1, "explanation": "Ensemble disagreement signals epistemic uncertainty. All models were trained on the same data distribution; if the input is out-of-distribution, each model extrapolates differently, causing high variance across ensemble members. Aleatoric uncertainty would cause disagreement within a single model\u2019s predictive distribution, not across models."}, {"question": "In split conformal prediction, what effect does increasing the calibration set size have on the prediction interval width?", "options": ["It widens the interval", "It narrows the interval toward the population quantile", "It has no effect on interval width", "It makes the interval width unpredictable"], "correct": 1, "explanation": "With more calibration data, the quantile estimate converges to the true population quantile, typically narrowing the interval. Small calibration sets produce conservative (wider) intervals due to the finite-sample correction term. The guarantee holds for any n, but efficiency (interval width) improves with more calibration data."}, {"question": "A conformal prediction set for a 3-class classifier has classes {1, 2} for a given input. What does this mean?", "options": ["The model is equally confident about classes 1 and 2", "Classes 1 and 2\u2019s nonconformity scores fall below the conformal quantile threshold q\u0302; class 3\u2019s does not", "The model predicts class 1 and class 2 with equal probability", "The input is ambiguous and the system should abstain"], "correct": 1, "explanation": "The prediction set includes all classes whose nonconformity scores s(x, y) = 1 - \u03c0\u0302_y(x) are \u2264 q\u0302. Classes 1 and 2 passed the threshold; class 3 did not. The set size indicates ambiguity \u2014 a singleton set means high confidence, a multi-class set means uncertainty, and an empty set (possible with low n) means no class is plausible enough."}]'>
</div>

<div class="flashcard-deck" data-deck-id="uncertainty-quantification" data-cards='[{"front": "What does softmax confidence actually mean in an uncalibrated model?", "back": "The softmax value reflects relative logit magnitudes, not calibrated probabilities. A model averaging 70 percent accuracy could output 87 percent confidence on most predictions without calibration."}, {"front": "What assumption does split conformal prediction require for its coverage guarantee?", "back": "The calibration and test data must be exchangeable, which is weaker than independent and identically distributed. No distributional or model assumptions are needed."}, {"front": "What kind of uncertainty does ensemble disagreement indicate?", "back": "Ensemble disagreement signals epistemic uncertainty or model ignorance. When models trained on the same distribution disagree strongly, the input is likely out of distribution."}, {"front": "What is the difference between aleatoric and epistemic uncertainty?", "back": "Aleatoric uncertainty is irreducible noise inherent in the data that cannot be reduced with more data. Epistemic uncertainty is model ignorance that shrinks as more data is collected."}, {"front": "What is the coverage guarantee in conformal prediction?", "back": "The prediction set contains the true label with probability at least one minus alpha. This is a marginal guarantee averaged over all data, not conditional on a specific input."}, {"front": "Why might a model have high AUC but poor calibration?", "back": "AUC measures ranking quality while calibration measures probability magnitude accuracy. A random forest can rank positives above negatives well but produce all probabilities in a narrow band."}]'></div>


