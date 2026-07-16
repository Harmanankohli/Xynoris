---
title: ML Fundamentals Walkthrough Mock
tags:
  - interview-prep
  - mock-interviews
  - ml-fundamentals
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# ML Fundamentals Walkthrough Mock

## TL;DR

45-minute ML fundamentals walkthrough simulation with two complete sessions: Session A (Classification & Evaluation, 3 questions with progressive follow-ups) and Session B (Regression & Production, 4 questions with progressive follow-ups). Each question probes depth and judgment through follow-ups that distinguish L4 vs L5 vs L6 answers. Format: Meta, Google, Netflix style.

???+ eli5 "🧸 Explain Like I'm 5"
    This walkthrough mock is like peeling an onion with an interviewer: they start with a simple question, you answer, then they ask "but what if...?" to go deeper. Each follow-up is a layer. The goal is to show you understand the full onion — not just the outer layer. Reading through these sessions teaches you which layers interviewers typically peel to, so no follow-up catches you off guard.

---

## Format Description

The ML fundamentals walkthrough tests depth and judgment through progressive follow-ups. Unlike rapid-fire rounds, each question starts broad and goes deep — the interviewer uses follow-ups to probe how well you understand nuances, trade-offs, and practical implications.

**What interviewers evaluate:**
- Can you go from high-level to detailed when prompted?
- Do you understand trade-offs and limitations?
- Can you make practical engineering decisions?
- Do you have production intuition?

**Answer structure:**
- Start with the high-level approach
- When asked follow-up, go deeper
- Always mention trade-offs
- Connect to production reality

---

## Session A: Classification & Evaluation

### Q1: You're building a fraud detection model. Walk me through your approach.

**Expected time:** 5 minutes initial, 10 minutes with follow-ups

**Initial answer:**

The key challenges: extreme class imbalance (99.9% legitimate), asymmetric costs (missing fraud is worse than false alarms), and concept drift (fraud patterns evolve).

**Approach:**
1. **Data**: Collect transaction history, user behavior, device info, network features. Label carefully — false labels are expensive.
2. **Features**: Transaction amount/frequency, velocity (transactions per hour), deviation from user profile, merchant risk score, network features (shared devices/IPs).
3. **Model**: Gradient boosted trees (XGBoost) — handles tabular data well, interpretable for fraud analysts, fast inference.
4. **Evaluation**: Precision at high recall (e.g., 95% recall, maximize precision). AUPRC not AUROC (misleading with imbalance).
5. **Deployment**: Score in real-time (<100ms). Human review for high-risk cases. Monitor false positive rate.

**Follow-up 1: How do you handle class imbalance?**

- **Resampling**: SMOTE for synthetic minority examples, undersample majority
- **Class weights**: Higher weight for fraud class in loss function
- **Evaluation**: Use precision/recall/F1, not accuracy. AUPRC instead of AUROC.
- **Threshold tuning**: Optimize threshold for business cost, not 0.5

**Follow-up 2: Why not accuracy?**

Accuracy is misleading with imbalance. A model that always predicts "legitimate" has 99.9% accuracy but catches zero fraud. We need metrics that reward catching fraud (recall) while managing false alarms (precision).

**Follow-up 3: How do you select the threshold?**

Cost-sensitive optimization: assign dollar costs to false positives (investigation cost) and false negatives (fraud loss). Sweep thresholds, compute total cost at each, choose minimum. In production: adjust based on investigation capacity.

**Follow-up 4: How do you monitor for concept drift?**

Track feature distributions (PSI, KS test), model performance over time, and fraud pattern evolution. Retrain triggers: performance drop below threshold, scheduled (weekly/monthly), or drift detection alerts. Maintain a holdout from recent data for validation.

**Interviewer signal:** Can you design a complete system, not just pick a model?

### Q2: Explain overfitting. How do you detect it? How do you prevent it?

**Expected time:** 3 minutes initial, 8 minutes with follow-ups

**Initial answer:**

Overfitting: model learns noise instead of signal. High training accuracy, low test accuracy. Detection: train/test performance gap, learning curves (training loss decreases while validation loss increases). Prevention: regularization, early stopping, more data, simpler model.

**Follow-up 1: Explain the bias-variance trade-off.**

Bias = error from oversimplification (underfitting). Variance = error from overcomplexity (overfitting). Simple models: high bias, low variance. Complex models: low bias, high variance. Total error = bias² + variance + irreducible noise. The sweet spot minimizes total error.

**Follow-up 2: Compare regularization techniques.**

| Technique | Mechanism | Effect |
|---|---|---|
| L1 (Lasso) | Add \|w\| penalty | Sparsity (feature selection) |
| L2 (Ridge) | Add w² penalty | Small weights, no sparsity |
| Dropout | Random neuron deactivation | Ensemble effect |
| Early stopping | Stop before convergence | Limits effective complexity |
| Data augmentation | Transform training data | More effective training data |

**Follow-up 3: When is overfitting acceptable?**

When: training data perfectly represents production (rare), the task is simple enough that memorization ≈ generalization, or you're doing kaggle competitions. In production: almost never acceptable — the goal is generalization.

**Follow-up 4: What's double descent?**

As model complexity increases: test error first decreases (underfitting), then increases (overfitting classical regime), then decreases again (overfitting modern regime). In the modern regime, very overparameterized models can generalize well — contradicting classical bias-variance theory. Interpolation threshold is the peak.

### Q3: Compare random forests and gradient boosted trees.

**Expected time:** 3 minutes initial, 8 minutes with follow-ups

**Initial answer:**

Random forest: bagging (parallel trees on bootstrap samples + random features). Reduces variance. Gradient boosting: sequential trees, each corrects previous errors. Reduces bias.

**When each wins:**
- Random forest: less tuning needed, robust to hyperparameters, good default
- Gradient boosting: higher accuracy with tuning, faster inference (shallower trees), more sensitive to hyperparameters

**Follow-up 1: How do you tune XGBoost?**

Key hyperparameters: learning rate (lower = more robust), max depth (3-8), subsample (0.8-1.0), colsample_bytree (0.8-1.0), n_estimators (with early stopping). Use Bayesian optimization or random search, not grid search.

**Follow-up 2: Feature importance methods?**

- **Impurity-based**: How much each feature reduces impurity across trees (fast but biased toward high-cardinality features)
- **Permutation**: Shuffle feature, measure accuracy drop (unbiased but slower)
- **SHAP**: Game-theoretic attribution (most informative but expensive)

**Follow-up 3: Production considerations?**

- Random forest: larger model size (many full trees), slower inference
- XGBoost: smaller model (shallow trees), faster inference, native missing value handling
- Both: interpretable via feature importance, handle mixed feature types, minimal preprocessing

---

## Session B: Regression & Production

### Q1: Design a pricing model for a marketplace.

**Expected time:** 5 minutes initial, 10 minutes with follow-ups

**Initial answer:**

**Objective:** Predict optimal price that maximizes revenue (price × conversion probability).

**Features:**
- Product: category, brand, condition, age
- Market: supply/demand, competitor prices, seasonality
- User: price sensitivity, purchase history, browsing behavior
- Context: time of day, device, location

**Model:** Two-stage: (1) conversion probability model, (2) price optimization. Or direct: predict revenue-maximizing price.

**Evaluation:** Revenue lift in A/B test, price accuracy (MAE), conversion rate.

**Follow-up 1: How do you handle missing data?**

- Tree-based models handle natively (XGBoost)
- For neural networks: imputation (mean, median, model-based)
- Add missing indicator columns if missingness is informative
- Check mechanism: MCAR (random), MAR (related to other features), MNAR (related to missing value itself)

**Follow-up 2: How do you A/B test the pricing model?**

Random split by user or session. Control: current pricing. Treatment: model pricing. Run for full business cycle (1-2 weeks minimum). Metrics: revenue per user, conversion rate, average order value. Watch for: novelty effects, interference (users see both prices), and fairness concerns.

**Follow-up 3: How do you handle fairness?**

Check for price discrimination across demographics. Ensure pricing doesn't exploit vulnerable groups. Use fairness constraints in optimization. Regular audits by policy team.

### Q2: Your model's performance degraded in production. Walk me through debugging.

**Expected time:** 3 minutes initial, 8 minutes with follow-ups

**Initial answer:**

1. **Verify the metric**: Is the degradation real? Check evaluation pipeline for bugs.
2. **Isolate the cause**: Model change? Data change? Traffic change?
3. **Check data drift**: Compare recent input distribution to training data.
4. **Check model**: Was there a recent update? Rollback if so.
5. **Check infrastructure**: Latency, timeouts, errors.

**Follow-up 1: How do you detect data drift?**

Statistical tests on feature distributions: KS test (continuous), chi-squared (categorical), PSI (population stability index). Monitor input/output distributions continuously. Alert when drift exceeds threshold.

**Follow-up 2: What's your rollback strategy?**

Instant rollback to previous model version. Shadow mode: run new model alongside old, compare before switching. Canary deployment: route 1% traffic to new model, monitor, gradually increase.

**Follow-up 3: How do you set up monitoring?**

- Input monitoring: feature distributions, missing rates, outlier detection
- Output monitoring: prediction distributions, confidence scores
- Performance monitoring: eval on recent data, user feedback
- Infrastructure: latency, error rates, throughput

### Q3: Explain the bias-variance trade-off with a concrete example.

**Expected time:** 3 minutes initial, 8 minutes with follow-ups

**Initial answer:**

Predicting house prices. Linear regression (high bias): assumes linear relationship, misses non-linear patterns. Decision tree (high variance): memorizes training data, poor on new data. The trade-off: simple models underfit, complex models overfit.

**Follow-up 1: Mathematical formulation.**

E[(y - f̂(x))²] = Bias²(f̂(x)) + Var(f̂(x)) + σ²

- Bias² = (E[f̂(x)] - f(x))² — systematic error
- Var = E[(f̂(x) - E[f̂(x)])²] — sensitivity to training data
- σ² — irreducible noise

**Follow-up 2: What's double descent?**

Modern overparameterized models (deep networks) show double descent: test error decreases, increases (classical overfitting), then decreases again. The interpolation threshold (model just barely fits training data) is the worst point. Beyond it, more parameters help.

**Follow-up 3: Implications for model selection?**

Classical: choose model complexity at the sweet spot. Modern: with enough data and proper regularization, more complex models can generalize well. The key is having enough data relative to model complexity.

### Q4: When would you use logistic regression over deep learning?

**Expected time:** 2 minutes initial, 6 minutes with follow-ups

**Initial answer:**

Logistic regression when: data is small (<10K), interpretability required (regulatory), features are well-engineered, baseline needed fast, or problem is linearly separable.

**Follow-up 1: What about interpretability?**

Logistic regression: coefficients directly show feature importance and direction. Neural networks: black box (need SHAP, LIME, attention visualization). In regulated industries (finance, healthcare), interpretability may be legally required.

**Follow-up 2: What about data requirements?**

Logistic regression: works with small data, stable with few features. Neural networks: need large data to learn features. Rule of thumb: 10× parameters for stable training. With 100 features, logistic regression needs ~1K examples; neural networks need 10K+.

**Follow-up 3: When would you ensemble them?**

Stacking: use logistic regression as meta-learner combining neural network predictions. Or use logistic regression as a baseline and only deploy the neural network if it significantly improves. In production: simpler model as fallback when neural network is uncertain.

---

## Scoring Rubric (What Distinguishes L4 vs L5 vs L6)

| Level | Characteristics |
|---|---|
| **L4** | Correct answers, understands trade-offs, can explain concepts |
| **L5** | Deep understanding, production intuition, can design complete systems |
| **L6** | Research awareness, novel solutions, can evaluate and improve existing approaches |

## Connections

- **[Classification Metrics](../../ml-fundamentals/evaluation-metrics/classification-metrics.md)**: Metric details
- **[Bias-Variance Tradeoff](../../ml-fundamentals/bias-variance-tradeoff.md)**: Core concept
- **[Gradient Boosting](../../ml-fundamentals/supervised-learning/gradient-boosting.md)**: XGBoost details
- **[Model Monitoring](../../ml-system-design/model-serving/model-monitoring.md)**: Production monitoring

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary goal of practicing with timed mock interview walkthroughs?", "options": ["To memorize answers", "To practice pacing, transitions, depth calibration, and time management - the execution skills that separate knowing concepts from delivering them effectively in 30-45 minutes", "To learn new concepts", "To write more code"], "correct": 1, "explanation": "Mock walkthroughs teach interview execution - how to pace yourself, transition smoothly between topics, calibrate depth based on time remaining, and manage the clock. You might know bias-variance tradeoff conceptually, but can you explain it clearly in 90 seconds when you have 25 minutes left? Can you recognize when the interviewer wants more depth vs. when they want you to move on? These execution skills only come from timed practice with realistic scripts."}, {"question": "Why do mock interviews include exact timing markers and suggested response lengths?", "options": ["To make the document longer", "To help you calibrate depth and pacing - knowing a 2-minute explanation vs. a 5-minute deep dive teaches you how to adjust based on time constraints during real interviews", "Timing does not matter in interviews", "To confuse candidates"], "correct": 1, "explanation": "Timing markers (e.g., [0-3 min], Response: ~2 minutes) teach depth calibration. In real interviews, you must adjust your response depth based on time remaining. If you have 5 minutes left and two topics to cover, you give 2-minute responses. If you have 10 minutes for one topic, you can go deeper. Mock interviews with timing train this skill - you learn what a 2-minute explanation feels like vs. a 5-minute deep dive. This prevents over-explaining early and running out of time later."}]'></div>

<div class="flashcard-deck" data-deck-id="ml-fundamentals-walkthrough" data-cards='[
  {"front": "How would you approach building a fraud detection model?", "back": "Key challenges: extreme class imbalance, asymmetric costs, concept drift. Use gradient boosted trees, precision at high recall, and monitor for drift."},
  {"front": "Explain the bias-variance trade-off mathematically.", "back": "E[(y - f(x))^2] = Bias^2 + Variance + sigma^2. Bias is systematic error, variance is sensitivity to training data, sigma^2 is irreducible noise."},
  {"front": "Compare random forests and gradient boosted trees.", "back": "RF reduces variance via bagging, less tuning needed. GBM reduces bias via boosting, higher accuracy with tuning, faster inference with shallower trees."},
  {"front": "How do you detect and debug model performance degradation in production?", "back": "Verify the metric, isolate cause (model/data/traffic change), check data drift with KS test/PSI, check for recent model updates, check infrastructure."},
  {"front": "When would you use logistic regression over deep learning?", "back": "When data is small (<10K), interpretability required, features are well-engineered, baseline needed fast, or problem is linearly separable."},
  {"front": "What is double descent in modern ML?", "back": "Test error decreases, increases at the interpolation threshold, then decreases again for overparameterized models. Challenges classical bias-variance theory."},
  {"front": "How do you handle missing data in ML pipelines?", "back": "Tree-based models handle natively. For NNs: imputation with indicators. Check mechanism (MCAR/MAR/MNAR). Don't always use mean imputation blindly."}
]'></div>
