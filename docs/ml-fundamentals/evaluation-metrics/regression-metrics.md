---
title: Regression Metrics
tags:
  - ml-fundamentals
  - evaluation-metrics
  - regression
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Regression Metrics

## TL;DR

The three most common ways to measure how wrong a number-prediction model is: **MAE (Mean Absolute Error)** — just average how far off your predictions are, treating a $10 error as exactly 10x worse than a $1 error. **MSE (Mean Squared Error)** — square the errors before averaging, so a $100 miss counts 100x more than a $10 miss (not 10x). This makes MSE extremely sensitive to a single huge mistake. Choose MAE when you want an "average miss size" in interpretable units; choose MSE when you want training to really penalize rare catastrophic errors. **R²** answers: "How much better is my model than a totally naïve model that just always predicts the average value?" An R² of 0.85 means your model explains 85% of the variability that the naïve baseline misses. R² below 0 means your model is literally worse than just predicting the average every time.

## Intuition

Imagine you're predicting house prices. If your model is off by \$10k on one house and \$200k on another, **MSE** will heavily penalize that \$200k miss because it squares the errors — that single outlier dominates the loss. **MAE** treats both misses proportionally — \$10k is one-tenth of \$200k in MAE, but one-four-hundredth in MSE. **R²** answers the question: "How much better is my model than just guessing the average house price every time?" An R² of 0.85 means your model captures 85% of the price variability that the mean would miss.

## How It Works

### Mean Squared Error (MSE)

MSE averages the squared differences between predictions and actuals. Squaring ensures all errors are positive, penalizes large errors disproportionately, and makes the loss function differentiable everywhere — which is why it's the most common training loss for regression. The downside: a single outlier can dominate the metric.

### Root Mean Squared Error (RMSE)

RMSE is just the square root of MSE. It's in the same units as the target variable, making it more interpretable. If you're predicting prices in dollars, RMSE is in dollars while MSE is in dollars-squared.

### Mean Absolute Error (MAE)

MAE averages the absolute differences. It treats every error linearly — being off by 10 is exactly twice as bad as being off by 5. This makes MAE robust to outliers: a few extreme misses don't dominate the metric. However, MAE is not differentiable at zero, which complicates gradient-based optimization.

???+ eli5 "🧸 Explain Like I'm 5"
    The goal is to choose a metric that matches how much big errors should hurt. Guess how many jelly beans are in a jar and miss by 2, 5, and 50. **MSE** squares each miss — 4, 25, 2500 — so that one wildly wrong guess of 50 utterly dominates the average, which is why training losses love it. **RMSE** just takes the square root at the end so the number returns to jelly-bean units. **MAE** instead keeps every miss proportional: 2, 5, and 50 are treated linearly, so one bad guess hurts but can't hijack the whole score. Use MSE when a single big miss is unacceptable; use MAE for a fairer picture with outliers around.

### R-squared (Coefficient of Determination)

R² compares your model's predictions against a naive baseline that always predicts the target mean. R² = 1 means perfect predictions; R² = 0 means your model is no better than the mean; R² < 0 means the mean would actually be more accurate. R² is unitless, making it useful for comparing models across different datasets or targets.

### MAPE (Mean Absolute Percentage Error)

MAPE expresses error as a percentage of the actual value. This makes it scale-independent — useful when comparing errors across targets with different magnitudes (e.g., predicting revenue for both small and large companies). The critical flaw: MAPE explodes when any actual value is zero or near zero.

???+ eli5 "🧸 Explain Like I'm 5"
    The aim is to judge errors in context, not in isolation. Two salespeople forecast revenue; a 1k miss on a 100 deal and a 1k miss on a 1M deal are totally different stakes. **R²** answers 'how much of the variation does my model explain versus just guessing the average every time?' A score of 0.85 means you capture 85% of the variability the plain average would miss, and below zero you're worse than that lazy guesser. **MAPE** turns errors into percentages so a 5% miss looks the same at any scale, but it blows up when the true value is zero. **Huber** loss is the hybrid: it squares small errors like MSE for smooth gradients, then switches to a flat linear penalty for big errors like MAE so outliers stop wrecking training.

### When to Use What

- **MSE**: you care about large errors and want a differentiable loss. Default for training neural networks and linear regression.
- **RMSE**: same as MSE but when you need interpretable units.
- **MAE**: your data has outliers and you want a robust evaluation. Also called L1 loss.
- **R²**: you want to explain model quality to non-technical stakeholders ("our model explains 92% of the variance").
- **MAPE**: you need a scale-independent percentage error, and your target values are strictly positive and bounded away from zero.
- **Huber loss**: a hybrid — quadratic for small errors (like MSE), linear for large errors (like MAE). Use when you want differentiability plus outlier robustness.

## Math & Code

=== "Math"

    **Mean Squared Error (MSE)**

    $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        For each example, **(yᵢ − ŷᵢ)** is the raw prediction error. Squaring it does two things: negatives can't cancel positives, and large errors are punished disproportionately — a miss of 10 contributes 100 while a miss of 1 contributes only 1. MSE averages those squared penalties over all **n** examples. The squaring is also why MSE is differentiable everywhere, making it the default training loss for gradient-based optimization.

    **Root Mean Squared Error (RMSE)**

    $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        RMSE is MSE with a square root applied at the end, bringing the error back to the same units as **yᵢ** and **ŷᵢ**. If you're predicting house prices in dollars, MSE is in dollars-squared (hard to interpret), but RMSE is in dollars. Everything else is identical to MSE — same sensitivity to large **(yᵢ − ŷᵢ)** errors, same gradient behavior during training.

    **Mean Absolute Error (MAE)**

    $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **|yᵢ − ŷᵢ|** takes the absolute value of each error instead of squaring it, so a miss of 10 is exactly twice as bad as a miss of 5 — no superlinear punishment. Averaging these over **n** examples gives MAE. The tradeoff: MAE is more robust to outliers (one extreme miss won't dominate), but it's not differentiable at zero, which complicates gradient-based training. This is why MAE is preferred for evaluation and reporting but MSE is preferred as a training loss.

    **R-squared (Coefficient of Determination)**

    $$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2} = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **SS_res = Σ(yᵢ − ŷᵢ)²** is the variance your model failed to explain — its residual errors. **SS_tot = Σ(yᵢ − ȳ)²** is the total variance in the data, which is the error a model that always predicts the mean **ȳ** would make. **R²= 1 − SS_res / SS_tot** compares your model against that lazy baseline: at 1.0 your model is perfect; at 0 you're no better than the mean; below 0 the mean actually beats your model.

    where $\bar{y} = \frac{1}{n}\sum_{i=1}^{n} y_i$ is the mean of the true values.

    **Mean Absolute Percentage Error (MAPE)**

    $$\text{MAPE} = \frac{100\%}{n} \sum_{i=1}^{n} \left| \frac{y_i - \hat{y}_i}{y_i} \right|$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        MAPE divides each error **(yᵢ − ŷᵢ)** by the true value **yᵢ** before taking the absolute value, turning it into a percentage error. A \$10k miss on a \$100k prediction (10%) and a \$10k miss on a \$1M prediction (1%) are treated very differently — which is the whole point. MAPE's fatal flaw: when any **yᵢ = 0**, you're dividing by zero and the metric explodes. Use SMAPE or MSLE instead when targets can be zero or near-zero.

    **Huber Loss**

    $$L_\delta(a) = \begin{cases} \frac{1}{2}a^2 & \text{if } |a| \leq \delta \\ \delta \cdot (|a| - \frac{1}{2}\delta) & \text{otherwise} \end{cases}$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        **a = yᵢ − ŷᵢ** is the raw error for one prediction. For small errors (**|a| ≤ δ**) the loss is **½a²** — smooth and quadratic like MSE, giving clean gradients. For large errors (**|a| > δ**) it switches to a linear penalty **δ(|a| − ½δ)**, so one massive outlier contributes only proportionally rather than quadratically. The threshold **δ** is the knob: high **δ** behaves mostly like MSE, low **δ** behaves mostly like MAE.

    where $a = y_i - \hat{y}_i$ and $\delta$ is the threshold at which the loss transitions from quadratic to linear.

    **Mean Squared Logarithmic Error (MSLE)**

    $$\text{MSLE} = \frac{1}{n} \sum_{i=1}^{n} (\log(1 + y_i) - \log(1 + \hat{y}_i))^2$$

    <!-- eli5-skip: explained in prose above -->

    ???+ eli5 "🧸 Explain Like I'm 5"
        MSLE applies MSE to the log-transformed values. The **+1** inside **log(1 + yᵢ)** prevents log-of-zero when **yᵢ = 0**. Because log compresses large values and stretches small ones, predicting 900 instead of 1000 and predicting 9 instead of 10 produce similar MSLE penalties — both are 10% errors. This makes MSLE the right choice when your targets span orders of magnitude (e.g., revenue from $10 to $10M) and relative accuracy matters more than absolute accuracy.

    Useful when you care about relative rather than absolute errors and targets span several orders of magnitude.

=== "Code"

    ### Scikit-Learn

    ```python
    from sklearn.metrics import (
        mean_squared_error, mean_absolute_error, r2_score,
        mean_absolute_percentage_error
    )

    y_true = [3.0, -0.5, 2.0, 7.0, 4.5, 8.0, -1.0, 0.5]
    y_pred = [2.5, 0.0, 2.1, 7.8, 4.2, 7.5, -0.8, 0.3]

    print(f"MSE:   {mean_squared_error(y_true, y_pred):.4f}")
    print(f"RMSE:  {mean_squared_error(y_true, y_pred, squared=False):.4f}")
    print(f"MAE:   {mean_absolute_error(y_true, y_pred):.4f}")
    print(f"R²:    {r2_score(y_true, y_pred):.4f}")
    print(f"MAPE:  {mean_absolute_percentage_error(y_true, y_pred):.4f}")
    ```

    ### From Scratch

    ```python
    import numpy as np

    def mse(y_true, y_pred):
        y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
        return np.mean((y_true - y_pred) ** 2)

    def rmse(y_true, y_pred):
        return np.sqrt(mse(y_true, y_pred))

    def mae(y_true, y_pred):
        y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
        return np.mean(np.abs(y_true - y_pred))

    def r_squared(y_true, y_pred):
        y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    def mape(y_true, y_pred):
        y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
        nonzero = y_true != 0
        return np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100

    def huber_loss(y_true, y_pred, delta=1.0):
        y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
        a = y_true - y_pred
        return np.mean(np.where(
            np.abs(a) <= delta,
            0.5 * a ** 2,
            delta * (np.abs(a) - 0.5 * delta)
        ))
    ```

## Interview Angle

Interviewers focus on:

1. **MSE vs. MAE trade-offs.** Why MSE is more common as a training loss (differentiable, convex) but MAE is more robust to outliers. When you'd choose one over the other in practice.

2. **R² interpretation.** What R² < 0 means (model is worse than predicting the mean), why R² can be negative, and why it's not always bounded between 0 and 1 (unlike in simple linear regression).

3. **Outlier sensitivity.** How a single extreme outlier can wreck MSE/RMSE while barely affecting MAE. This is a classic "gotcha" that reveals whether you understand the math, not just the API.

4. **Choosing metrics for the business.** Given a scenario (e.g., forecasting sales, predicting delivery times), which metric aligns with the business objective and why.

**What interviewers look for**: Ability to reason about the mathematical properties of metrics and connect them to real-world consequences (loss functions, outlier handling, interpretability).

## Common Follow-Up Questions

- "Why would R² be negative, and what does that tell you?"
- "When would you use RMSE over MAE, and vice versa?"
- "What's the relationship between MSE and Gaussian noise assumptions?"
- "How do you handle targets that span several orders of magnitude for MAPE?"
- "Why is Huber loss preferred over MSE in some robust regression settings?"
- "Can you have a high R² but poor predictions? How?"

## Common Mistakes & Misconceptions

- **Reporting R² on test data without context.** R² can be negative on test data. A negative R² means your model is worse than always predicting the mean — a useful diagnostic, not a sign of a bug.
- **Using MAPE when targets can be zero.** MAPE divides by the actual value, which explodes when it's zero or near-zero. Use SMAPE or a log-based metric instead.
- **Confusing MSE and RMSE when reporting.** MSE is in squared units; RMSE is in the original units. Always clarify which you're reporting.
- **Assuming R² generalizes to nonlinear models.** In linear regression, R² has a clean interpretation. For nonlinear models, the "fraction of variance explained" interpretation breaks down, though R² is still computed the same way.
- **Ignoring the bias-variance decomposition of MSE.** MSE decomposes into $\text{Bias}^2 + \text{Variance}$. Interviewers sometimes ask you to prove this.

## Connections

- [Classification Metrics](classification-metrics.md) — when your target is discrete rather than continuous
- [Calibration](calibration.md) — assessing whether predicted probabilities are well-calibrated, a different kind of evaluation
- [Ranking Metrics](ranking-metrics.md) — when the task is ordering, not regressing to a value

## Where to go next

- Continue your journey with [Classification Metrics](classification-metrics.md)
- Explore [Calibration & Probability](calibration.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does a negative R-squared value on test data indicate?", "options": ["The model has overfit the training data", "There is a bug in the R-squared calculation", "The model performs worse than a baseline that always predicts the mean", "The target variable needs to be log-transformed"], "correct": 2, "explanation": "R-squared compares the model to a naive baseline that always predicts the target mean. R-squared < 0 means the model&#39;s residual sum of squares exceeds the total sum of squares, meaning the mean would be a more accurate predictor. This is a useful diagnostic, not a bug."}, {"question": "Why is MSE more commonly used as a training loss than MAE despite MAE being more robust to outliers?", "options": ["MSE always produces lower loss values", "MSE is differentiable everywhere and convex, making gradient-based optimization straightforward", "MAE cannot handle negative errors", "MSE is more interpretable since it uses squared units"], "correct": 1, "explanation": "MSE is differentiable everywhere (including at zero error) and is convex, which makes gradient descent optimization well-behaved. MAE is not differentiable at zero (the absolute value function has a kink), which complicates gradient-based training. This mathematical property is why MSE is the default training loss."}, {"question": "Under what condition does MAPE produce undefined or infinite values?", "options": ["When predictions are negative", "When the target variable has outliers", "When any actual value is zero or near-zero", "When the model has high bias"], "correct": 2, "explanation": "MAPE divides by the actual value (|y_true - y_pred| / |y_true|), so when y_true is zero or near-zero, the metric explodes to infinity. This is MAPE&#39;s critical flaw — use SMAPE or a log-based metric when targets can be zero."}, {"question": "What does Huber loss combine, and why is it useful?", "options": ["It combines R-squared and MAE for better interpretability", "It uses MSE for small errors (differentiable, convex) and MAE for large errors (outlier-robust)", "It combines MSE and MAPE to handle both absolute and percentage errors", "It uses L1 regularization with L2 loss for feature selection during training"], "correct": 1, "explanation": "Huber loss is quadratic (like MSE) for small errors below a threshold delta, giving it smooth gradients for optimization. For large errors above delta, it becomes linear (like MAE), preventing outliers from dominating the loss. This gives you differentiability plus outlier robustness."}, {"question": "If two features have wildly different scales (e.g., income in thousands and age in years), which regression metric is most affected?", "options": ["MAE, because it uses absolute differences", "R-squared, because it normalizes by total variance", "MSE, because large-scale features will dominate the squared errors", "All metrics are equally affected since they all use raw differences"], "correct": 2, "explanation": "MSE squares the errors, so features with larger scales produce disproportionately large squared errors that dominate the loss. A $10k error on income (squared = 100M) dwarfs a 5-year error on age (squared = 25). This is why feature scaling matters for MSE-based training."}]'></div>

<div class="flashcard-deck" data-deck-id="regression-metrics" data-cards='[{"front": "What is the key difference between MSE and MAE in handling errors?", "back": "MSE squares errors, punishing large mistakes quadratically so outliers dominate the metric. MAE treats errors linearly, making it robust to outliers but not differentiable at zero."}, {"front": "What does a negative R-squared value on test data indicate?", "back": "A negative R-squared means the model performs worse than a baseline that always predicts the mean. The model residual sum of squares exceeds the total sum of squares."}, {"front": "Why is MSE preferred as a training loss over MAE?", "back": "MSE is differentiable everywhere and convex, making gradient-based optimization straightforward. MAE is not differentiable at zero, which complicates gradient-based training."}, {"front": "When does MAPE produce undefined values?", "back": "MAPE divides by the actual value, so when any true value is zero or near-zero, the metric explodes to infinity. Use SMAPE or a log-based metric instead for such cases."}, {"front": "What does Huber loss combine and why is it useful?", "back": "Huber loss combines MSE for small errors with MAE for large errors. The delta parameter controls the threshold, giving smooth gradients with outlier robustness."}, {"front": "What does an R-squared value of 0.85 mean?", "back": "It means the model captures 85 percent of the variance in the target variable that a mean-predicting baseline would miss. Higher is better, but values below zero are possible when the model is worse than the mean."}]'></div>


