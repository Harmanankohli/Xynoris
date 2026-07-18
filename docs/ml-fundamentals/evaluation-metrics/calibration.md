---
title: Calibration
tags:
  - ml-fundamentals
  - evaluation-metrics
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Calibration

## TL;DR

A model is well-calibrated if its predicted probabilities match observed frequencies — when it says "70% chance of rain," it should rain about 70% of the time in those cases. Reliability diagrams visualize calibration by binning predictions and comparing predicted vs. observed frequencies. The Brier score measures mean squared error of probabilistic predictions, combining calibration and refinement into a single number.

## Intuition

Imagine two weather forecasters. Forecaster A says "70% chance of rain" on 100 days, and it rains on 70 of them. Forecaster B says "70% chance of rain" on 100 days, but it only rains on 40. Both might have the same accuracy if you threshold at 0.5, but Forecaster A is well-calibrated and Forecaster B is overconfident. Calibration matters whenever decisions depend on the magnitude of the probability, not just the ranking — loan approvals, medical risk scores, ad bidding, or anywhere you need to trust that "80% likely" actually means 80%.

A model can have great discrimination (high AUC-ROC) but poor calibration. A random forest might correctly rank positives above negatives but produce predicted probabilities clustered in [0.45, 0.55] instead of spanning [0, 1]. Conversely, a model can be well-calibrated but have poor discrimination. These are independent properties.

## How It Works

### Calibration vs. Discrimination

**Discrimination** (measured by AUC-ROC, precision, recall): Can the model distinguish positives from negatives? This is about the ranking of scores.

**Calibration**: Do the predicted probabilities match reality? This is about the magnitude of scores.

A model needs both to be useful for decision-making. AUC alone tells you the model ranks well; calibration tells you that you can trust the actual numbers.

### Reliability Diagrams

A reliability diagram (calibration plot) is a visual diagnostic:

1. **Bin predictions.** Group predicted probabilities into $M$ equal-width bins (e.g., [0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]).
2. **Compute observed frequency.** For each bin, compute the fraction of positive outcomes among the samples in that bin.
3. **Plot.** X-axis = mean predicted probability per bin, Y-axis = observed frequency.

A perfectly calibrated model produces points on the diagonal ($y = x$). Points above the diagonal indicate under-confidence (the model says 0.3 but positives occur at rate 0.5). Points below indicate over-confidence (the model says 0.9 but positives occur at rate 0.7).

**Adaptive binning** (quantile-based) ensures each bin has roughly the same number of samples, reducing noise in sparse regions of the probability distribution.

```mermaid
pie title Calibration Bucket Distribution
    "0-10% confidence" : 120
    "10-20% confidence" : 85
    "20-30% confidence" : 95
    "30-40% confidence" : 110
    "40-50% confidence" : 130
    "50-60% confidence" : 125
    "60-70% confidence" : 105
    "70-80% confidence" : 90
    "80-90% confidence" : 80
    "90-100% confidence" : 60
```

### Expected Calibration Error (ECE)

ECE condenses the reliability diagram into a single number by computing the weighted average gap between predicted probabilities and observed frequencies across bins:

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \cdot |\text{acc}(B_m) - \text{conf}(B_m)|$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Group all predictions into **M** confidence buckets. In each bucket **Bₘ**, check: did predictions average **conf(Bₘ)** = 70% actually come true **acc(Bₘ)** = 70% of the time? The gap **|acc(Bₘ) − conf(Bₘ)|** measures miscalibration in that bucket. ECE weights each gap by **|Bₘ|/n** — the fraction of samples in that bucket — so a gap in a heavily-used confidence range hurts more than a gap in a rarely-used one. Perfect calibration means ECE = 0.

where $B_m$ is the set of samples in bin $m$, $\text{acc}(B_m)$ is the observed accuracy in that bin, and $\text{conf}(B_m)$ is the mean predicted probability. Lower is better; 0 is perfect calibration.

ECE has weaknesses: it depends on the binning strategy (number of bins, equal-width vs. quantile), and it can underestimate calibration error with few bins. **Maximum Calibration Error (MCE)** takes the worst-case bin:

$$\text{MCE} = \max_{m} |\text{acc}(B_m) - \text{conf}(B_m)|$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Where ECE averages the **|acc(Bₘ) − conf(Bₘ)|** gaps across bins, MCE reports only the single worst one. If one confidence bucket is severely miscalibrated (e.g., the model claims 95% confidence but is right only 50% of the time in that range), MCE catches it — even if ECE looks fine because that bucket is small.

### Brier Score

The Brier score is the mean squared error between predicted probabilities and actual outcomes:

$$\text{BS} = \frac{1}{n} \sum_{i=1}^{n} (\hat{p}_i - y_i)^2$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    For each prediction, **p̂ᵢ** is what the model said (e.g., 0.9) and **yᵢ** is what actually happened (0 or 1). The penalty **(p̂ᵢ − yᵢ)²** squares the gap — if you said 0.9 but the event didn't happen, you pay (0.9)² = 0.81. If you hedged at 0.5 on everything, you always pay (0.5)² = 0.25. Averaging over **n** predictions gives BS: lower is better, 0 is perfect, and 0.25 is the uninformative baseline of always predicting the base rate.

where $\hat{p}_i$ is the predicted probability and $y_i \in \{0, 1\}$ is the actual outcome. Lower is better. It decomposes into two components:

$$\text{BS} = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The decomposition explains *why* a model has its Brier Score. **Reliability** is the calibration gap: how far predicted probabilities drift from observed rates — zero for a perfect calibrator. **Resolution** is how much the model's predicted probabilities differ from the overall base rate — subtracted because more spread is good (it means the model discriminates). **Uncertainty** is the irreducible noise in the outcome itself, **ȳ(1 − ȳ)**, set by the task and unavoidable. A good model minimizes Reliability and maximizes Resolution while accepting Uncertainty.

- **Reliability** (calibration term): measures how close predicted probabilities are to observed frequencies. Zero for a perfectly calibrated model.
- **Resolution** (refinement term): measures how far observed frequencies are from the base rate. Higher is better — it means the model's bins have different positive rates.
- **Uncertainty**: inherent randomness in the outcome (not controllable by the model).

A good model minimizes reliability and maximizes resolution.

### Calibration Methods

When a model is poorly calibrated, you can apply post-hoc calibration:

- **Platt scaling**: fit a logistic regression on the model's logits to recalibrate. Works well for SVMs and neural networks.
- **Isotonic regression**: fit a non-decreasing function to the scores. More flexible than Platt scaling but needs more data.
- **Temperature scaling**: divide logits by a learned temperature $T$ before softmax. A single-parameter method for neural networks that preserves ranking.

### When to Use What

- **Reliability diagram**: always start here. Visual diagnosis is more informative than a single number.
- **Brier score**: when you need a single scalar that combines calibration and discrimination for probabilistic predictions.
- **ECE**: when you want a calibration-specific metric that doesn't conflate with discrimination.
- **Platt scaling / temperature scaling**: when you need calibrated probabilities from a neural network or SVM.
- **Isotonic regression**: when Platt scaling is too restrictive (non-parametric alternative).

## Math & Code

=== "Math"

    **Brier Score**

    $$\text{BS} = \frac{1}{n} \sum_{i=1}^{n} (\hat{p}_i - y_i)^2$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        For each prediction **p̂ᵢ ∈ [0, 1]**, the model's confidence, and the actual outcome **yᵢ ∈ {0, 1}**, the squared gap **(p̂ᵢ − yᵢ)²** is the penalty. If you said 0.9 confidence but the event didn't happen (**yᵢ = 0**), you're penalized (0.9)² = 0.81 — a steep price for overconfidence. If you said 0.5, the penalty is only 0.25. The Brier Score averages these penalties over all **n** examples: lower is better, 0 is perfect, and predicting 0.5 always gives a score of 0.25 (the random-guess baseline).

    where $\hat{p}_i \in [0, 1]$ is the predicted probability and $y_i \in \{0, 1\}$ is the actual outcome.

    **Brier Score Decomposition**

    $$\text{BS} = \underbrace{\frac{1}{n}\sum_{m=1}^{M} |B_m|(\text{acc}(B_m) - \text{conf}(B_m))^2}_{\text{Reliability (calibration)}} - \underbrace{\frac{1}{n}\sum_{m=1}^{M} |B_m|(\text{acc}(B_m) - \bar{y})^2}_{\text{Resolution (refinement)}} + \underbrace{\bar{y}(1 - \bar{y})}_{\text{Uncertainty}}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        The Brier Score decomposes into three named pieces. **Reliability** — **(acc(Bₘ) − conf(Bₘ))²** per bin — measures calibration: how far the actual accuracy **acc(Bₘ)** in each confidence bucket **Bₘ** departs from the predicted confidence **conf(Bₘ)**. High reliability → high Brier Score, which is bad. **Resolution** — **(acc(Bₘ) − ȳ)²** per bin — measures how much the model's predictions vary from the base rate **ȳ**: a model that always predicts **ȳ** has zero resolution. Resolution is *subtracted* because more variability is good — it means the model discriminates. **Uncertainty** — **ȳ(1 − ȳ)** — is irreducible, set by the task's base rate. You can't do better than this term alone.

    where $\bar{y}$ is the overall base rate of positive outcomes.

    **Expected Calibration Error (ECE)**

    ECE measures the average gap between confidence and accuracy across bins:

    $$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \cdot |\text{acc}(B_m) - \text{conf}(B_m)|$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Group predictions into **M** confidence buckets (bins). In each bin **Bₘ**, compare the average confidence **conf(Bₘ)** against the actual fraction of positives **acc(Bₘ)**. ECE weights each bin's gap by how many samples fall in it — **|Bₘ|/n** — so a huge gap in a sparsely populated bin barely affects the score, while a modest gap in a common confidence range matters a lot. A perfectly calibrated model has **acc(Bₘ) = conf(Bₘ)** in every bin, giving ECE = 0.

    **Maximum Calibration Error (MCE)**

    MCE captures the worst-case calibration error across bins:

    $$\text{MCE} = \max_{m \in \{1, \ldots, M\}} |\text{acc}(B_m) - \text{conf}(B_m)|$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        MCE looks at all **M** bins and reports only the single worst **|acc(Bₘ) − conf(Bₘ)|** gap. While ECE averages calibration error across all bins (weighted by size), MCE asks: "What's the worst confidence region where we're badly wrong?" It matters most in safety-critical settings — if you tell a doctor the model is 95% confident and it's actually right only 60% of the time in that range, that single bin can cause serious harm even if ECE looks fine overall.

    **Temperature Scaling**

    Temperature scaling divides logits by a learned parameter before softmax:

    $$\hat{p}_i = \sigma\left(\frac{z_i}{T}\right)$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        The raw logit **zᵢ** is the model's unscaled confidence — before sigmoid. Temperature scaling simply divides it by **T** before applying **σ**: dividing by **T > 1** shrinks the logit, making **p̂ᵢ** softer and closer to 0.5 (less confident). Dividing by **T < 1** amplifies it, making predictions more extreme. Only **T** is learned on a held-out calibration set — the ranking of predictions stays exactly the same, so AUC-ROC doesn't change, only the probability magnitudes.

    where $z_i$ is the logit output, $T > 0$ is the learned temperature, and $\sigma$ is the sigmoid function. $T > 1$ softens predictions (reduces overconfidence); $T < 1$ sharpens them.

    **Platt Scaling**

    $$\hat{p}_i = \sigma(a \cdot z_i + b)$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        Platt scaling is a mini logistic regression fitted on top of the logit **zᵢ**. The learned weight **a** rescales the logit (like temperature) and the bias **b** shifts it (adjusting the base rate). Both **a** and **b** are learned from a held-out calibration set. This gives Platt scaling more flexibility than temperature scaling (two parameters instead of one), which helps when the model is both miscalibrated and biased toward one class.

    where $z_i$ is the logit and $a, b$ are parameters learned on a held-out calibration set via logistic regression.

=== "Code"

    ### Scikit-Learn

    ```python
    import numpy as np
    from sklearn.calibration import calibration_curve, CalibratedClassifierCV
    from sklearn.metrics import brier_score_loss
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.datasets import make_classification

    # Generate data
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Train a model (notoriously poorly calibrated)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_prob = rf.predict_proba(X_test)[:, 1]

    # Reliability diagram data
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_test, y_prob, n_bins=10, strategy='uniform'
    )

    # Brier score
    print(f"Brier Score: {brier_score_loss(y_test, y_prob):.4f}")

    # Expected Calibration Error (manual)
    def expected_calibration_error(y_true, y_prob, n_bins=10):
        bins = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
            if np.sum(mask) > 0:
                acc = np.mean(y_true[mask])
                conf = np.mean(y_prob[mask])
                ece += np.sum(mask) / len(y_true) * np.abs(acc - conf)
        return ece

    print(f"ECE: {expected_calibration_error(y_test, y_prob):.4f}")

    # Post-hoc calibration with Platt scaling
    calibrated = CalibratedClassifierCV(rf, method='sigmoid', cv=5)
    calibrated.fit(X_train, y_train)
    y_prob_cal = calibrated.predict_proba(X_test)[:, 1]
    print(f"Brier Score (calibrated): {brier_score_loss(y_test, y_prob_cal):.4f}")
    ```

    ### From Scratch

    ```python
    import numpy as np

    def brier_score(y_true, y_prob):
        """Compute Brier score (mean squared error of probabilities)."""
        y_true = np.asarray(y_true, dtype=float)
        y_prob = np.asarray(y_prob, dtype=float)
        return np.mean((y_prob - y_true) ** 2)

    def reliability_diagram_data(y_true, y_prob, n_bins=10):
        """
        Compute bin statistics for a reliability diagram.
        Returns: mean predicted probability, observed frequency, and bin counts.
        """
        y_true = np.asarray(y_true, dtype=float)
        y_prob = np.asarray(y_prob, dtype=float)
        bins = np.linspace(0, 1, n_bins + 1)
        bin_means = []
        bin_accs = []
        bin_counts = []
        for i in range(n_bins):
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
            if np.sum(mask) > 0:
                bin_means.append(np.mean(y_prob[mask]))
                bin_accs.append(np.mean(y_true[mask]))
                bin_counts.append(np.sum(mask))
        return np.array(bin_means), np.array(bin_accs), np.array(bin_counts)

    def expected_calibration_error(y_true, y_prob, n_bins=10):
        """Compute ECE from binned calibration data."""
        bin_means, bin_accs, bin_counts = reliability_diagram_data(y_true, y_prob, n_bins)
        total = np.sum(bin_counts)
        return np.sum(bin_counts / total * np.abs(bin_accs - bin_means))

    def temperature_scale(y_logits, temperature):
        """Apply temperature scaling to logits."""
        return 1.0 / (1.0 + np.exp(-y_logits / temperature))

    def learn_temperature(y_logits, y_true, lr=0.01, epochs=1000):
        """Learn optimal temperature via gradient descent on NLL."""
        T = 1.0
        for _ in range(epochs):
            p = temperature_scale(y_logits, T)
            # Gradient of NLL w.r.t. T
            grad = np.mean((p - y_true) * y_logits / (T ** 2))
            T -= lr * grad
            T = max(T, 0.01)  # Prevent degenerate values
        return T
    ```

## Interview Angle

Calibration questions test whether you understand that probabilities are not just rankings:

1. **Why calibration matters.** "Your model has 0.95 AUC but the business team says the risk scores are useless — why?" The model ranks well but its probabilities are meaningless. If a "90% risk" actually means 60%, every threshold-based decision downstream is wrong.

2. **Calibration vs. discrimination.** "Can a model be perfectly calibrated but have random discrimination?" Yes — if it always predicts the base rate, it's calibrated but has no discriminative power (AUC = 0.5). Can a model have perfect discrimination but poor calibration? Also yes.

3. **Practical calibration.** "How would you calibrate a neural network classifier?" Temperature scaling on a validation set. It's simple, doesn't change the ranking, and is the standard in modern deep learning.

4. **Brier score decomposition.** "What makes up the Brier score?" Reliability (calibration quality), resolution (discrimination quality), and uncertainty (inherent task difficulty). This is a favorite decomposition question.

**What interviewers look for**: Understanding that a probability is not just a ranking score, and that decisions based on predicted probabilities require calibration.

## Common Follow-Up Questions

- "What's the difference between calibration and confidence?"
- "Why does temperature scaling preserve the model's ranking?"
- "How many bins should you use for a reliability diagram?"
- "Is the Brier score a proper scoring rule? What does that mean?"
- "How do you calibrate a model in a multi-class setting?"
- "Why are tree-based models typically poorly calibrated while logistic regression is well-calibrated?"

## Common Mistakes & Misconceptions

- **Assuming a high-AUC model is well-calibrated.** AUC measures ranking; calibration measures probability accuracy. These are independent properties. A random forest can have excellent AUC but produce probabilities in a narrow band like [0.4, 0.6].
- **Using accuracy to evaluate calibration.** Accuracy depends on the threshold, not the probability magnitudes. A model can have high accuracy but poor calibration.
- **Calibrating on the training set.** Calibration parameters (temperature, Platt scaling coefficients) must be learned on a held-out calibration set, not the training set. Overfitting on the training set produces overconfident calibration.
- **Confusing overconfidence with high confidence.** Overconfidence means the model assigns probabilities that are too extreme (0.99 when the true rate is 0.8). This is the most common calibration failure in deep neural networks.
- **Ignoring calibration in production.** Models often degrade in calibration over time as data drifts. Monitoring calibration in production (not just accuracy) catches this.

## Connections

- [Classification Metrics](classification-metrics.md) — calibration is a property of probabilistic classifiers; classification metrics (precision, recall) depend on the threshold, not the probability magnitudes
- [Regression Metrics](regression-metrics.md) — the Brier score is essentially MSE applied to probabilistic predictions
- [Ranking Metrics](ranking-metrics.md) — a well-calibrated model generally produces better ranking scores, but ranking metrics don't directly measure calibration
- [Uncertainty Quantification](../uncertainty-quantification.md) — calibration and uncertainty quantification overlap: calibration measures how well probabilities match frequencies, while UQ also captures model confidence and out-of-distribution detection

## Where to go next

- Continue your journey with [Classification Metrics](classification-metrics.md)
- Explore [Regression Metrics](regression-metrics.md)
- See [Model Explainability & Debugging](../model-explainability.md)

## Walkthrough

???+ example "Step 1: Model predictions and binning"
    
    Random forest classifier on **500 test samples**. Collect predicted probabilities $\hat{p}$ and actual outcomes $y \in \{0, 1\}$.
    
    Divide [0, 1] into **10 bins** of width 0.1:
    
    | Bin | Range | Samples | Mean Predicted | Actual Fraction Positive |
    |-----|-------|---------|---------------|------------------------|
    | 1 | 0.0–0.1 | 48 | 0.04 | 0.06 |
    | 2 | 0.1–0.2 | 52 | 0.15 | 0.12 |
    | 3 | 0.2–0.3 | 55 | 0.25 | 0.20 |
    | 4 | 0.3–0.4 | 50 | 0.35 | 0.38 |
    | 5 | 0.4–0.5 | 47 | 0.45 | 0.51 |
    | 6 | 0.5–0.6 | 53 | 0.55 | 0.60 |
    | 7 | 0.6–0.7 | 49 | 0.64 | 0.71 |
    | 8 | 0.7–0.8 | 51 | 0.74 | 0.82 |
    | 9 | 0.8–0.9 | 48 | 0.86 | 0.79 |
    | 10 | 0.9–1.0 | 47 | 0.94 | 0.91 |

??? example "Step 2: Reliability diagram analysis"
    
    Plot each bin's mean predicted probability (x-axis) vs actual fraction positive (y-axis).
    
    Observations:
    - Bins 0.4–0.7: Under-confident (predictions too low: 0.45 vs 0.51, 0.55 vs 0.60, 0.64 vs 0.71)
    - Bin 0.7–0.8: Over-confident (0.74 vs 0.82 — model says 74% but actual is 82%)
    - Bin 0.8–0.9: Over-confident (0.86 vs 0.79 — model says 86% but actual is 79%)
    
    Overall: model is **over-confident at high probabilities** — a common RF failure mode.

??? example "Step 3: Expected Calibration Error (ECE)"
    
    ECE = $\sum_{b=1}^{10} \frac{n_b}{500} |\text{acc}_b - \text{conf}_b|$
    
    Bin 1: $\frac{48}{500} \times |0.06 - 0.04| = 0.096 \times 0.02 = 0.00192$
    Bin 8: $\frac{51}{500} \times |0.82 - 0.74| = 0.102 \times 0.08 = 0.00816$
    Bin 9: $\frac{48}{500} \times |0.79 - 0.86| = 0.096 \times 0.07 = 0.00672$
    
    ECE = 0.0019 + 0.0029 + 0.0030 + 0.0030 + 0.0057 + 0.0053 + 0.0068 + 0.0082 + 0.0067 + 0.0038 = **0.047** (4.7% calibration error).

??? example "Step 4: Temperature scaling"
    
    Learn temperature $T$ on validation set (200 samples) to minimize NLL.
    
    Before scaling: NLL = 0.42, ECE = 0.047
    
    Optimal $T = 1.35$ (learned via gradient descent, 500 iterations, $\text{lr} = 0.01$).
    
    After scaling:
    - Bin 8: mean pred = 0.76, actual = 0.82 (reduced from 0.74)
    - Bin 9: mean pred = 0.83, actual = 0.79 (reduced from 0.86)
    - ECE after: **0.022** (53% reduction)
    - NLL after: **0.33** (21% reduction)
    - AUC unchanged (temperature scaling preserves ranking).


## Walkthrough

???+ example "Step 1: Model predictions and binning"
    
    Random forest classifier on **500 test samples**. Collect predicted probabilities $\hat{p}$ and actual outcomes $y \in \{0, 1\}$.
    
    Divide [0, 1] into **10 bins** of width 0.1:
    
    | Bin | Range | Samples | Mean Predicted | Actual Fraction Positive |
    |-----|-------|---------|---------------|------------------------|
    | 1 | 0.0–0.1 | 48 | 0.04 | 0.06 |
    | 2 | 0.1–0.2 | 52 | 0.15 | 0.12 |
    | 3 | 0.2–0.3 | 55 | 0.25 | 0.20 |
    | 4 | 0.3–0.4 | 50 | 0.35 | 0.38 |
    | 5 | 0.4–0.5 | 47 | 0.45 | 0.51 |
    | 6 | 0.5–0.6 | 53 | 0.55 | 0.60 |
    | 7 | 0.6–0.7 | 49 | 0.64 | 0.71 |
    | 8 | 0.7–0.8 | 51 | 0.74 | 0.82 |
    | 9 | 0.8–0.9 | 48 | 0.86 | 0.79 |
    | 10 | 0.9–1.0 | 47 | 0.94 | 0.91 |

??? example "Step 2: Reliability diagram analysis"
    
    Plot each bin's mean predicted probability (x-axis) vs actual fraction positive (y-axis).
    
    Observations:
    - Bins 0.4–0.7: Under-confident (predictions too low: 0.45 vs 0.51, 0.55 vs 0.60, 0.64 vs 0.71)
    - Bin 0.7–0.8: Over-confident (0.74 vs 0.82 — model says 74% but actual is 82%)
    - Bin 0.8–0.9: Over-confident (0.86 vs 0.79 — model says 86% but actual is 79%)
    
    Overall: model is **over-confident at high probabilities** — a common RF failure mode.

??? example "Step 3: Expected Calibration Error (ECE)"
    
    ECE = $\sum_{b=1}^{10} \frac{n_b}{500} |\text{acc}_b - \text{conf}_b|$
    
    Bin 1: $\frac{48}{500} \times |0.06 - 0.04| = 0.096 \times 0.02 = 0.00192$
    Bin 8: $\frac{51}{500} \times |0.82 - 0.74| = 0.102 \times 0.08 = 0.00816$
    Bin 9: $\frac{48}{500} \times |0.79 - 0.86| = 0.096 \times 0.07 = 0.00672$
    
    ECE = 0.0019 + 0.0029 + 0.0030 + 0.0030 + 0.0057 + 0.0053 + 0.0068 + 0.0082 + 0.0067 + 0.0038 = **0.047** (4.7% calibration error).

??? example "Step 4: Temperature scaling"
    
    Learn temperature $T$ on validation set (200 samples) to minimize NLL.
    
    Before scaling: NLL = 0.42, ECE = 0.047
    
    Optimal $T = 1.35$ (learned via gradient descent, 500 iterations, $\text{lr} = 0.01$).
    
    After scaling:
    - Bin 8: mean pred = 0.76, actual = 0.82 (reduced from 0.74)
    - Bin 9: mean pred = 0.83, actual = 0.79 (reduced from 0.86)
    - ECE after: **0.022** (53% reduction)
    - NLL after: **0.33** (21% reduction)
    - AUC unchanged (temperature scaling preserves ranking).


## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does it mean for a model to be well-calibrated?", "options": ["The model has high accuracy on the test set", "The model&#39;s predicted probabilities match observed frequencies (e.g., 70% predictions are correct ~70% of the time)", "The model ranks positives above negatives", "The model has low Brier score"], "correct": 1, "explanation": "Calibration means the predicted probabilities reflect true likelihoods. A well-calibrated model saying \"70% chance\" should be right about 70% of the time for those predictions. This is independent of discrimination — a model can rank well (high AUC) but have meaningless probability magnitudes."}, {"question": "Can a model have perfect discrimination (AUC = 1.0) but poor calibration?", "options": ["No, perfect AUC implies perfect calibration", "Yes — a model can perfectly rank positives above negatives while producing poorly calibrated probability magnitudes", "Only if the model overfits the training data", "Only for neural networks, not for logistic regression"], "correct": 1, "explanation": "AUC measures ranking (can the model separate positives from negatives?) while calibration measures probability accuracy (do the numbers match reality?). A model can perfectly rank all positives above negatives (AUC = 1.0) but assign probabilities of 0.51 and 0.52 instead of meaningful magnitudes. These are independent properties."}, {"question": "What is temperature scaling and why does it preserve the model&#39;s ranking?", "options": ["It multiplies all probabilities by a constant T; ranking is preserved because all scores shift equally", "It divides logits by a learned temperature T before softmax; ranking is preserved because dividing by T is a monotonic transformation", "It clips probabilities to [0, 1]; ranking is preserved because extreme values are removed", "It adds a constant to all logits; ranking is preserved because relative order doesn&#39;t change"], "correct": 1, "explanation": "Temperature scaling applies σ(z_i/T) where z_i are logits and T is learned on a validation set. Since dividing by T > 0 is a monotonic transformation, the ordering of logits (and thus predictions) is preserved. T > 1 softens overconfident predictions; T < 1 sharpens underconfident ones."}, {"question": "What are the three components of the Brier score decomposition?", "options": ["Precision, recall, and F1", "Reliability (calibration), resolution (refinement), and uncertainty", "Bias, variance, and noise", "Accuracy, AUC, and log-loss"], "correct": 1, "explanation": "BS = Reliability - Resolution + Uncertainty. Reliability measures calibration quality (zero for perfect calibration), resolution measures discrimination quality (higher is better — bins have different positive rates), and uncertainty is the inherent task difficulty (base rate × (1 - base rate)). A good model minimizes reliability and maximizes resolution."}, {"question": "Why must calibration parameters (temperature, Platt scaling) be learned on a held-out set, not the training set?", "options": ["Training sets are too small for calibration", "The training set doesn&#39;t have enough class diversity", "Learning calibration on training data leads to overconfident calibration because the model is already overfitted to that data", "Held-out sets have different distributions than training sets"], "correct": 2, "explanation": "A model trained on the training set is already optimized to fit that data, so its predictions on training data are artificially confident. Learning calibration parameters on the same data would reinforce this overconfidence. A held-out calibration set provides an unbiased estimate of the model&#39;s true calibration behavior."}]'></div>

<div class="flashcard-deck" data-deck-id="calibration" data-cards='[{"front": "What does it mean for a model to be well-calibrated?", "back": "A well-calibrated model predicted probabilities match observed frequencies. When it says 70 percent chance, the event should occur about 70 percent of the time."}, {"front": "Can a model have perfect discrimination but poor calibration?", "back": "Yes. AUC measures ranking ability while calibration measures probability accuracy. A model can perfectly rank positives above negatives but produce meaningless probability magnitudes."}, {"front": "What is temperature scaling and why does it preserve ranking?", "back": "Temperature scaling divides logits by a learned temperature before softmax. It preserves ranking because dividing by a constant is a monotonic transformation that does not change relative order."}, {"front": "What does the Brier score measure and how does it decompose?", "back": "The Brier score measures mean squared error of predicted probabilities. It decomposes into Reliability for calibration, Resolution for discrimination, and Uncertainty for irreducible noise."}, {"front": "What is Expected Calibration Error and what is its limitation?", "back": "ECE measures the weighted average gap between predicted probabilities and observed frequencies across bins. Its limitation is dependence on binning strategy and possible underestimation with few bins."}, {"front": "Why are tree-based models typically poorly calibrated?", "back": "Tree-based models like random forests produce probabilities clustered in a narrow range rather than spanning the full zero-to-one interval. They rank well but have poor probability magnitude accuracy."}]'></div>


