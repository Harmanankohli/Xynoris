---
title: Hyperparameter Tuning
tags:
  - ml-fundamentals
  - hyperparameter-tuning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Hyperparameter Tuning

## TL;DR

Hyperparameters are settings that control the learning process but are not learned from data (e.g., learning rate, regularization strength, tree depth). Grid search exhaustively tries all combinations, random search samples randomly (more efficient), and Bayesian optimization uses past results to intelligently select the next configuration to try.

## Intuition

Think of hyperparameter tuning like tuning a guitar. **Grid search** is like trying every possible tuning peg position in a fixed grid — thorough but wasteful, since most of the grid is irrelevant. **Random search** is like randomly adjusting pegs and checking the sound — surprisingly effective because some pegs matter much more than others. **Bayesian optimization** is like a skilled tuner who listens to each adjustment and uses that information to decide what to try next — the smartest approach but more complex to set up.

## How It Works

### Why Not Just Use Defaults?

Default hyperparameters are chosen for "typical" problems. Your problem is not typical. The right hyperparameters can mean the difference between a model that's mediocre and one that's state-of-the-art. Learning rate alone can determine whether neural network training converges or diverges.

### Grid Search

Exhaustively evaluates all combinations from a predefined grid.

```text
param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],
    'gamma': [0.001, 0.01, 0.1, 1]
}
# Evaluates 5 × 4 = 20 combinations
```

**Pros**: Guaranteed to find the best combination within the grid. Reproducible. Simple to implement.

**Cons**: Exponential in the number of hyperparameters (curse of dimensionality). Wastes effort on dimensions that don't matter much. Resolution is fixed — might miss the optimum between grid points.

### Random Search

Samples hyperparameter combinations randomly from specified distributions.

**Key insight** (Bergstra & Bengio, 2012): Random search is more efficient than grid search because in most ML problems, some hyperparameters matter much more than others. Grid search wastes evaluations varying unimportant hyperparameters at each value of the important one, while random search explores the important dimension more thoroughly.

**Pros**: Finds good solutions in fewer evaluations. Easy to parallelize. Can sample from continuous distributions.

**Cons**: No guarantee of finding the optimum. Doesn't learn from past results.

### Bayesian Optimization

Uses a surrogate model (typically a Gaussian Process) to model the objective function, and an acquisition function to decide which configuration to try next.

**Algorithm**:
1. Evaluate a few random configurations to initialize.
2. Fit a surrogate model to the observed (config, score) pairs.
3. Use the acquisition function (e.g., Expected Improvement) to select the next configuration.
4. Evaluate that configuration (run CV).
5. Update the surrogate model. Repeat from step 2.

**Surrogate model**: Maps hyperparameter configurations to predicted scores with uncertainty estimates. Common choices: Gaussian Processes (GP), Tree-structured Parzen Estimators (TPE), Random Forests.

**Acquisition function**: Balances exploitation (try near the current best) vs. exploration (try uncertain regions). Common choices:
- **Expected Improvement (EI)**: $EI(x) = E[\max(f(x) - f^+, 0)]$ where $f^+$ is the current best.
- **Upper Confidence Bound (UCB)**: $UCB(x) = \mu(x) + \kappa \sigma(x)$.

**Pros**: Sample-efficient — finds good configurations in fewer evaluations. Learns from past results.

**Cons**: Sequential (hard to parallelize without modifications). Overhead of fitting the surrogate. Can get stuck in local optima.

### Successive Halving and Hyperband

For large search spaces, early stopping-based methods allocate resources efficiently:

**Successive Halving**: Start with many configurations using a small budget (e.g., few epochs). Keep the top half, double the budget, repeat. This focuses computation on the most promising configurations.

**Hyperband**: Runs multiple successive halving rounds with different ratios of configurations vs. budget, finding the optimal tradeoff.

### Practical Workflow

1. **Start with random search** over a wide range (50–100 trials for a first pass).
2. **Zoom in** on the promising region with a finer random search or Bayesian optimization.
3. **Use cross-validation** to evaluate each configuration (5-fold is standard).
4. **Log everything** — track all trials, not just the best one. Learning curves over hyperparameter values reveal sensitivity.

## Key Equations

**Expected Improvement**:

$$EI(x) = \begin{cases} (\mu(x) - f^+) \Phi(z) + \sigma(x) \phi(z) & \text{if } \sigma(x) > 0 \\ 0 & \text{if } \sigma(x) = 0 \end{cases}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Expected Improvement is about balancing 'exploit what looks best' with 'explore what's uncertain.' **μ(x)** is your guess of how good a recipe will taste, **σ(x)** is how unsure you are, and **f⁺** is the best taste so far. The score **EI(x)** rewards both: confidence when you expect to beat the record by **μ(x) − f⁺**, and curiosity when you're genuinely unsure, captured by **σ(x)**. The normal-curve terms **Φ(z)** and **φ(z)** blend those two motives into one number, so the search keeps trying promising-but-uncertain recipes instead of greedily locking in early.

Where:
- $z = \frac{\mu(x) - f^+}{\sigma(x)}$
- $\mu(x)$ = predicted mean from the surrogate model
- $\sigma(x)$ = predicted standard deviation (uncertainty)
- $f^+$ = current best observed value
- $\Phi$ = standard normal CDF, $\phi$ = standard normal PDF

**Grid search complexity**: $O(|H_1| \times |H_2| \times \cdots \times |H_d|)$ where $|H_i|$ is the number of values for hyperparameter $i$.

**Random search complexity**: $O(n)$ where $n$ is the number of trials, independent of the number of hyperparameters.

## Code Implementation

### Scikit-learn

```python
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.datasets import make_classification
from scipy.stats import randint, uniform, loguniform

X, y = make_classification(n_samples=1000, n_features=20, random_state=42)

# --- Grid Search ---
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10]
}
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=0
)
grid_search.fit(X, y)
print(f"Grid Search best: {grid_search.best_score_:.4f} | params: {grid_search.best_params_}")

# --- Random Search ---
param_distributions = {
    'n_estimators': randint(50, 500),
    'max_depth': randint(2, 20),
    'min_samples_split': randint(2, 20),
    'learning_rate': loguniform(0.001, 0.3)
}
random_search = RandomizedSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_distributions, n_iter=50, cv=5, scoring='accuracy',
    n_jobs=-1, random_state=42
)
random_search.fit(X, y)
print(f"Random Search best: {random_search.best_score_:.4f} | params: {random_search.best_params_}")
```

### From Scratch (Random Search + Bayesian with TPE)

```python
import numpy as np

def random_search(X, y, model_class, param_distributions, n_iter=50, k_folds=5, scoring='accuracy'):
    """Random search with k-fold CV."""
    best_score = -np.inf
    best_params = None
    all_results = []

    for i in range(n_iter):
        # Sample random parameters
        params = {}
        for name, dist in param_distributions.items():
            if isinstance(dist, list):
                params[name] = np.random.choice(dist)
            elif dist == 'loguniform':
                params[name] = np.exp(np.random.uniform(np.log(0.001), np.log(1.0)))
            elif dist == 'int_uniform':
                params[name] = np.random.randint(1, 100)
            else:
                params[name] = np.random.uniform(*dist)

        # Evaluate with k-fold CV
        scores = []
        fold_size = len(X) // k_folds
        indices = np.random.permutation(len(X))

        for fold in range(k_folds):
            test_idx = indices[fold * fold_size:(fold + 1) * fold_size]
            train_idx = np.concatenate([indices[:fold * fold_size],
                                         indices[(fold + 1) * fold_size:]])
            model = model_class(**params)
            model.fit(X[train_idx], y[train_idx])
            scores.append(np.mean(model.predict(X[test_idx]) == y[test_idx]))

        mean_score = np.mean(scores)
        all_results.append({'params': params, 'score': mean_score, 'std': np.std(scores)})

        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    return best_params, best_score, all_results


class SimpleTPE:
    """Simplified Tree-structured Parzen Estimator for Bayesian optimization."""

    def __init__(self, param_distributions, n_initial=10, gamma=0.25):
        self.param_distributions = param_distributions
        self.n_initial = n_initial
        self.gamma = gamma  # fraction of observations classified as "good"
        self.observations = []

    def suggest(self):
        if len(self.observations) < self.n_initial:
            # Random exploration phase
            return self._random_sample()

        # Split observations into good and bad
        scores = [o['score'] for o in self.observations]
        threshold = np.percentile(scores, (1 - self.gamma) * 100)
        good = [o['params'] for o in self.observations if o['score'] >= threshold]
        bad = [o['params'] for o in self.observations if o['score'] < threshold]

        # Sample from "good" distribution (simplified: use mean + noise)
        params = {}
        for name in self.param_distributions:
            good_vals = [g[name] for g in good if isinstance(g[name], (int, float))]
            if good_vals:
                mean_val = np.mean(good_vals)
                std_val = max(np.std(good_vals), 0.1)
                params[name] = np.clip(np.random.normal(mean_val, std_val),
                                        *self.param_distributions.get(name, [0, 1]))
            else:
                params[name] = self._random_sample().get(name, 0)
        return params

    def observe(self, params, score):
        self.observations.append({'params': params, 'score': score})

    def _random_sample(self):
        params = {}
        for name, bounds in self.param_distributions.items():
            params[name] = np.random.uniform(*bounds)
        return params


def bayesian_search(X, y, model_class, param_distributions, n_iter=30, k_folds=5):
    """Bayesian optimization using simplified TPE."""
    tpe = SimpleTPE(param_distributions)
    best_score = -np.inf
    best_params = None

    for i in range(n_iter):
        params = tpe.suggest()

        # Evaluate
        scores = []
        fold_size = len(X) // k_folds
        indices = np.random.permutation(len(X))
        for fold in range(k_folds):
            test_idx = indices[fold * fold_size:(fold + 1) * fold_size]
            train_idx = np.concatenate([indices[:fold * fold_size],
                                         indices[(fold + 1) * fold_size:]])
            model = model_class(**params)
            model.fit(X[train_idx], y[train_idx])
            scores.append(np.mean(model.predict(X[test_idx]) == y[test_idx]))

        mean_score = np.mean(scores)
        tpe.observe(params, mean_score)

        if mean_score > best_score:
            best_score = mean_score
            best_params = params
        print(f"Trial {i+1}: score={mean_score:.4f}, best={best_score:.4f}")

    return best_params, best_score
```

## Interview Angle

**What interviewers ask:**
- "Why is random search better than grid search?"
- "Explain Bayesian optimization. What's the surrogate model? What's the acquisition function?"
- "How do you tune hyperparameters for a deep learning model efficiently?"
- "What's the difference between hyperparameters and parameters?"

**What they look for:**
- You understand the Bergstra & Bengio insight about random search exploring important dimensions more effectively.
- You can explain the explore-exploit tradeoff in Bayesian optimization.
- You know practical tools: Optuna, Hyperopt, Ray Tune, Weights & Biases sweeps.
- You understand that hyperparameter tuning must be done inside cross-validation (nested CV) to get unbiased estimates.

## Common Follow-Up Questions

1. **How many trials for random search?**

   Typically 50–100 for a first pass. More if the search space is large and each trial is cheap.
2. **How do you handle conditional hyperparameters?**

   Some hyperparameters only apply when others have specific values (e.g., `max_depth` only for tree-based models). Bayesian optimization handles this naturally; grid/random search needs custom logic.
3. **What about multi-fidelity optimization?**

   Methods like Hyperband and ASHA allocate small budgets to many configurations and only give more resources to the most promising ones. Very effective for deep learning.
4. **Can you tune and evaluate on the same data?**

   No — this overfits to the validation set. Use a separate test set or nested CV for the final estimate.

## Common Mistakes & Misconceptions

- **"Grid search is always thorough."** — Grid search can miss optima between grid points and wastes evaluations on unimportant dimensions.
- **"More trials = better."** — Beyond a point, you're overfitting to the validation set. The validation set has finite size, so scores have noise.
- **"Tuning is a one-time thing."** — Hyperparameters interact. Tuning one at a time (one-factor-at-a-time) misses interactions. Always search jointly.
- **"Default hyperparameters are fine."** — For competition-winning or production-grade models, tuning is essential. Defaults are chosen for robustness, not optimality.
- **"Random search is unsophisticated."** — Random search is a strong baseline and often sufficient. Don't reach for Bayesian optimization when random search with 100 trials works.

## Connections

- **[Bias-Variance Tradeoff](bias-variance-tradeoff.md)**: Hyperparameters like model complexity and regularization control the bias-variance tradeoff.
- **[Cross-Validation](cross-validation.md)**: Every hyperparameter evaluation uses CV to get a reliable score estimate.
- **[Regularization](regularization.md)**: $\lambda$ and $\alpha$ are hyperparameters that need tuning via the methods described here.

## Where to go next

- Continue your journey with [Cross-Validation Techniques](cross-validation.md)
- Explore [Optimization Algorithms](../deep-learning/optimization/sgd-variants.md)
- Learn about [Automated Machine Learning](../ml-system-design/mlops/experiment-tracking.md)
- For a complete glossary of terms, see the [Glossary](../resources/glossary.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "According to Bergstra and Bengio (2012), why is random search more efficient than grid search for hyperparameter tuning?", "options": ["Random search uses fewer total trials by default", "Grid search cannot handle continuous hyperparameters", "Some hyperparameters matter much more than others, and random search explores the important dimensions more thoroughly", "Random search always finds the global optimum while grid search gets stuck in local optima"], "correct": 2, "explanation": "Grid search wastes evaluations by varying unimportant hyperparameters at every value of the important one. Since random search samples independently, it explores the important dimension with more distinct values in the same number of trials, making it more efficient when only a subset of hyperparameters significantly affects performance."}, {"question": "What are the two main components of Bayesian optimization, and what role does each play?", "options": ["A loss function and a gradient — the loss evaluates configurations and the gradient points to better ones", "A surrogate model and an acquisition function — the surrogate models the objective and the acquisition function decides what to try next", "A training set and a validation set — the training set fits the model and the validation set scores configurations", "A grid of candidates and a scoring metric — the grid defines the search space and the metric ranks candidates"], "correct": 1, "explanation": "The surrogate model (e.g., Gaussian Process) maps hyperparameter configurations to predicted scores with uncertainty estimates. The acquisition function (e.g., Expected Improvement) uses these predictions to balance exploration (try uncertain regions) vs. exploitation (try near the current best) when selecting the next configuration to evaluate."}, {"question": "What is the main advantage of Hyperband over standard random search for deep learning hyperparameter tuning?", "options": ["It uses gradient information to navigate the search space", "It eliminates the need for cross-validation", "It allocates resources efficiently by starting many configurations with small budgets and only giving more resources to the most promising ones", "It guarantees finding the global optimum in fewer trials"], "correct": 2, "explanation": "Hyperband uses early stopping-based resource allocation: it starts with many configurations using small budgets (e.g., few epochs), eliminates the worst performers, doubles the budget for survivors, and repeats. This focuses computation on promising configurations rather than wasting resources on clearly poor ones."}, {"question": "Why is it incorrect to tune hyperparameters and evaluate the final model performance on the same validation set?", "options": ["The validation set is too small to be reliable", "It overfits to the validation set, making the performance estimate optimistically biased", "Hyperparameters should only be tuned on the training set", "The validation set should be used only for feature selection"], "correct": 1, "explanation": "Repeatedly evaluating configurations on the same validation set means you are effectively fitting your hyperparameter choices to that set. The performance estimate becomes optimistically biased. Use a separate held-out test set or nested cross-validation for an unbiased final estimate."}, {"question": "What is the difference between hyperparameters and model parameters?", "options": ["Hyperparameters are learned from data; parameters are set before training", "Hyperparameters control the learning process and are set before training; parameters are learned from data during training", "There is no difference — the terms are interchangeable", "Hyperparameters are only used in deep learning; parameters are used in traditional ML"], "correct": 1, "explanation": "Model parameters (weights, coefficients) are learned from data during training via optimization. Hyperparameters (learning rate, regularization strength, tree depth) are set before training and control how the learning process works. They cannot be learned from data using the same optimization procedure — they require separate tuning."}]'></div>

<div class="flashcard-deck" data-deck-id="hyperparameter-tuning" data-cards='[
  {"front": "Why is random search more efficient than grid search for hyperparameter tuning?", "back": "Some hyperparameters matter much more than others. Random search explores the important dimensions more thoroughly by sampling independently from distributions."},
  {"front": "What are the two main components of Bayesian optimization?", "back": "A surrogate model (maps hyperparameter configurations to predicted scores with uncertainty) and an acquisition function (balances exploration vs. exploitation to select the next configuration)."},
  {"front": "What is the main advantage of Hyperband over standard random search?", "back": "It uses early stopping: many configurations start with a small budget, and only the most promising ones receive more resources, saving computation on poor configurations."},
  {"front": "Why must hyperparameter tuning use cross-validation or a separate validation set?", "back": "Tuning and evaluating on the same data overfits to the validation set. Always use a separate test set or nested CV for the final performance estimate."},
  {"front": "What is the difference between hyperparameters and model parameters?", "back": "Hyperparameters control the learning process (learning rate, tree depth, regularization strength) and are set before training. Model parameters (weights, biases) are learned from data."},
  {"front": "How do you handle conditional hyperparameters in a search space?", "back": "Some hyperparameters only apply when others have specific values. Bayesian optimization handles this naturally, while grid and random search need custom logic."},
  {"front": "What is a practical workflow for hyperparameter tuning?", "back": "Start with random search over a wide range (50 to 100 trials), zoom in on promising regions with finer search or Bayesian optimization, use cross-validation for evaluation, and log all trials."}
]'></div>

