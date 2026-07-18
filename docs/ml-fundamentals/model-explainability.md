---
title: "Model Explainability"
tags:
  - ml-fundamentals
  - explainability
  - interpretability
  - shap
  - lime
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Model Explainability

Model explainability answers the question "why did the model make this prediction?" — critical for debugging, regulatory compliance, and building trust. SHAP, LIME, and feature importance provide complementary lenses into model behavior, each with distinct assumptions and failure modes.

## TL;DR

When a model makes a prediction, you often need to know *why* — to trust it, to debug it, or to satisfy legal requirements. Two types of explanations: **global** (how does the model behave overall? which features matter most?) and **local** (why did it make this specific prediction for this specific person?). Key tools: **Permutation importance** — shuffle one feature at a time and see how much the model's accuracy drops; the features that hurt most when shuffled are most important. **SHAP** — a principled method that fairly divides the credit for each prediction among all the input features; the most reliable approach. **LIME** — instead of explaining the whole model, builds a simpler approximation just in the region around your prediction. Critical warning: these tools explain what the model used to make its decision, not what actually causes the outcome in reality — if the model learned a spurious correlation, the explanation will faithfully report that spurious correlation.

## Intuition

You're a doctor and a model predicts "high risk of heart disease" for a patient. You need to know why — not just to trust the model, but to decide what action to take.

**Permutation importance** says: "Age matters because shuffling age values destroys the model's accuracy." This tells you the model relies on age, but not how.

**SHAP** says: "This patient's prediction is 0.8 (high risk). Age contributes +0.3, cholesterol +0.2, smoking +0.15, exercise -0.05." This decomposes the prediction into per-feature contributions.

**Counterfactual** says: "If this patient's cholesterol were 180 instead of 240, the prediction would drop to 0.5." This tells you what to change.

Each method answers a different question. The choice depends on your audience and goal.

## How It Works

### Global vs Local Explanations

**Global explanations** describe the model's overall behavior:
- Which features does the model rely on most?
- How does a feature affect predictions on average?
- What patterns has the model learned?

**Local explanations** describe a single prediction:
- Why did the model predict 0.9 for this specific patient?
- Which features pushed this prediction up or down?
- What's the minimum change to flip the prediction?

```mermaid
graph LR
    A[Model] --> B[Global Explanations]
    A --> C[Local Explanations]
    B --> B1[Feature Importance]
    B --> B2[Partial Dependence]
    B --> B3["SHAP Summary Plots"]
    C --> C1["SHAP Force/Waterfall"]
    C --> C2["LIME Local Approximation"]
    C --> C3[Counterfactual Explanations]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Permutation Importance

For each feature:
1. Measure baseline model performance
2. Randomly shuffle that feature's values (breaking its relationship with the target)
3. Re-measure performance
4. The drop in performance = the feature's importance

$$\text{PI}(j) = \text{Score}(X) - \text{Score}(X_{\pi_j})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **Score(X)** is the model's accuracy on the original data. **Score(X_πⱼ)** is its accuracy after randomly shuffling column **j**, breaking **j**'s connection to the target. **PI(j)** is the drop — a large drop means the model was genuinely relying on feature **j**; a near-zero drop means **j** was redundant or useless.

where $X_{\pi_j}$ is the dataset with feature $j$ permuted.

**The correlated-features trap**: If two features are highly correlated (e.g., height in cm and height in inches), permuting either one alone doesn't destroy much information — the other correlated feature still provides it. This underestimates the importance of both features. SHAP handles this better because it considers all subsets.

### SHAP (SHapley Additive exPlanations)

SHAP uses Shapley values from cooperative game theory to fairly distribute the "payout" (prediction) among "players" (features).

**Shapley value** for feature $j$:

$$\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!(|F|-|S|-1)!}{|F|!} \left[v(S \cup \{j\}) - v(S)\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **v(S ∪ {j}) − v(S)** is how much feature **j** adds when it joins coalition **S**. The weight **|S|!(|F|−|S|−1)!/|F|!** accounts for the fraction of all orderings in which **S** appears before **j**. Summing over all coalitions **S ⊆ F\{j}** gives **ϕⱼ**: feature **j**'s average marginal contribution across every possible arrival order.

where:
- $F$: set of all features
- $S$: subset of features not including $j$
- $v(S)$: model prediction using only features in $S$ (others marginalized)
- The weight $\frac{|S|!(|F|-|S|-1)!}{|F|!}$ averages over all possible orderings

**Properties** (unique to Shapley values):
- **Efficiency**: $\sum_j \phi_j = f(x) - \mathbb{E}[f(X)]$ (contributions sum to the prediction minus the baseline)
- **Symmetry**: If two features contribute equally, they get equal attribution
- **Null player**: A feature that doesn't affect the prediction gets zero attribution
- **Linearity**: SHAP values compose linearly for combined models

**TreeSHAP** (Lundberg et al., 2020): Computes exact Shapley values for tree-based models (XGBoost, LightGBM, Random Forest) in $O(TLD^2)$ time where $T$ = number of trees, $L$ = number of leaves, $D$ = max depth. This makes SHAP practical for production use.

### LIME (Local Interpretable Model-agnostic Explanations)

LIME explains a single prediction by fitting a simple model locally:

1. Perturb the input (e.g., remove words from text, occlude image patches)
2. Get the model's predictions for perturbed inputs
3. Weight perturbations by proximity to the original input
4. Fit a linear model to the weighted perturbations
5. The linear model's coefficients are the explanation

$$\xi(x) = \argmin_{g \in G} \; L(f, g, \pi_x) + \Omega(g)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **g** is a simple interpretable model (e.g., a linear model). **L(f, g, πₓ)** measures how well **g** approximates the black-box **f** near point **x**, where proximity kernel **πₓ** weights nearby perturbations more heavily. **Ω(g)** penalizes complexity (fewer features = simpler explanation). **ξ(x)** finds the **g** that best balances local fidelity and simplicity.

where $\pi_x$ is a proximity kernel centered at $x$, and $\Omega(g)$ penalizes model complexity.

**Strengths**: Model-agnostic, works on any model type, intuitive explanations.
**Weaknesses**: Explanations can be unstable (different perturbations give different results), perturbation distribution matters a lot, doesn't guarantee fidelity to the model's actual reasoning.

### Partial Dependence and ICE Plots

**Partial Dependence Plot (PDP)**: Shows the marginal effect of a feature on predictions, averaging over all other features:

$$\hat{f}_S(x_S) = \frac{1}{n}\sum_{i=1}^{n} f(x_S, x_{C}^{(i)})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Fix feature **x_S** at a value of interest. For each training row **i**, keep all other features **x_C^(i)** at their observed values and query the model **f(x_S, x_C^(i))**. Averaging over all **n** rows gives **f̂_S(x_S)** — the expected prediction at that value of **x_S**, with all correlations to other features averaged out. Sweeping **x_S** across its range produces the partial dependence curve.

**Individual Conditional Expectation (ICE)**: Shows the effect for each individual observation, not just the average. ICE plots reveal heterogeneity — the effect of a feature may differ across subgroups.

```mermaid
graph TD
    A[Feature Value] --> B["PDP: Average Effect"]
    A --> C["ICE: Per-Instance Effects"]
    B --> D["Shows overall trend"]
    C --> E["Shows interaction effects"]
    C --> F["ICE lines crossing = interactions exist"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Counterfactual Explanations

"What is the smallest change to the input that flips the prediction?"

$$x^* = \argmin_{x'} d(x, x') \quad \text{s.t.} \quad f(x') \neq f(x)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **x** is the current input (e.g., a loan applicant who was rejected). **x'** is a modified version. **d(x, x')** measures how different **x'** is from **x** (e.g., how many features changed, or by how much). The constraint **f(x') ≠ f(x)** requires that the new input gets a different prediction (e.g., approved). **x*** is the closest point that flips the decision — the minimal change the applicant needs to make.

**Methods**:
- **DiCE** (Diverse Counterfactual Explanations): Generates multiple counterfactuals with diversity constraints
- **Growing spheres**: Iteratively expand a search radius until a counterfactual is found
- **Gradient-based**: Optimize the counterfactual directly for differentiable models

Counterfactuals are actionable: they tell the user exactly what to change. But they assume features are mutable (you can't change someone's age) and may suggest unrealistic changes.

### Explaining to Regulators vs Debugging

| Audience | Method | Goal |
|----------|--------|------|
| **Regulators** | SHAP summary, PDP, feature importance | Demonstrate the model doesn't discriminate; which features drive decisions |
| **Stakeholders** | Counterfactuals, SHAP waterfall | "What can I do to change the outcome?" |
| **Engineers** | SHAP interaction, ICE, error analysis | Debug the model, find failure modes |
| **Auditors** | Global feature importance, subgroup analysis | Verify compliance with policy |

### Pitfalls: Explaining the Model ≠ Explaining Reality

The model's explanation tells you what the model uses, not what's actually causal in the real world.

- A model might predict hospital readmission based on "patient was assigned a specific doctor" because that doctor handles complex cases. The SHAP explanation says "doctor assignment matters," but the real cause is case complexity.
- A model uses "zip code" to predict loan default. SHAP says zip code contributes +0.2. But zip code is a proxy for race — the model has learned a discriminatory pattern. The explanation is faithful to the model but misleading about reality.

**Always ask**: Is the model using a causal mechanism or a spurious correlation? SHAP can't tell you this.

## Key Equations

### Shapley Value

The Shapley value fairly distributes the prediction among all features:

$$\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!(|F|-|S|-1)!}{|F|!} \left[v(S \cup \{j\}) - v(S)\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The core idea is to split a group's success fairly among its members. Picture a team project whose grade is **v(S)** for any subset **S** of students who work together. When feature **j** joins an existing team **S**, it lifts the grade from **v(S)** to **v(S ∪ {j})** — that bump is **j**'s marginal contribution. The Shapley value **ϕⱼ** averages that bump over every possible team order, weighting each equally **|S|!(|F|−|S|−1)!/|F|!**. Because every ordering gets a voice, no member can claim the accounting is unfair.

This sums over all feature subsets $S$, weighting each by its marginal contribution.

### SHAP Additivity

SHAP values sum to the prediction minus the expected value:

$$f(x) = \mathbb{E}[f(X)] + \sum_{j=1}^{d} \phi_j(x)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that a prediction is a baseline plus a stack of adjustments. A weather forecast starts from the average temperature **E[f(X)]**, then each factor — humidity **ϕ₁**, wind **ϕ₂**, pressure **ϕ₃** — nudges it up or down. SHAP additivity guarantees the final prediction **f(x)** is exactly that baseline plus every factor's nudge. Nothing is hidden and nothing is counted twice, so you can attribute each shift to the feature that caused it.

The prediction decomposes into a baseline plus per-feature attributions.

### Permutation Importance

Shuffling a feature's values reveals its importance:

$$\text{PI}(j) = \mathbb{E}\left[\text{Score}(X) - \text{Score}(X_{\pi_j})\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The goal is to see which feature the model actually relies on. Permutation importance shuffles one column **j**, scrambling its link to the outcome, and watches how far the model's score **Score(X)** drops. A big drop means the model was leaning on that feature; a tiny drop means it barely mattered. The expected drop **E[Score(X) − Score(X_πⱼ)]** averages over many shuffles so a single lucky run can't fool you.

Permuting feature $j$ breaks its relationship with the target; the score drop measures importance.

### Partial Dependence

The partial dependence function marginalizes over all other features:

$$\hat{f}_S(x_S) = \frac{1}{n}\sum_{i=1}^{n} f(x_S, x_C^{(i)})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The aim is to isolate how one feature alone pushes the prediction. You want to know how age affects loan approval, so partial dependence freezes age at a value **x_S** and plugs that into every row while keeping all other columns **x_C** from the original data. Averaging the predictions **f_S(x_S)** across those rows reveals age's marginal effect, smoothed over all the variation in income, debt, and the rest. It answers 'holding everything else typical, what does this one feature do?'

Averaging over all other features $x_C$ isolates the marginal effect of feature set $S$.

### LIME Objective

LIME finds the simplest model that approximates $f$ near the prediction point:

$$\xi(x) = \argmin_{g \in G} \sum_{z \in Z} \pi_x(z)(f(z) - g(z'))^2 + \Omega(g)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The idea is to approximate a black box locally with something you can read. LIME pokes the model at many nearby points **z**, collecting predictions **f(z)**. It then fits a tiny, human-readable model **g** that matches those predictions, weighting each point by how close it sits to the original, **πₓ(z)**. A penalty **Ω(g)** keeps the explanation simple, so the result **ξ(x)** is the easiest cheat-sheet that still faithfully mirrors the big model's behavior around that one prediction.

The explanation $g$ is the simplest interpretable model that approximates $f$ locally around $x$.

## Code Implementation

### SHAP on a Gradient-Boosted Model

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

# Generate synthetic data
X, y = make_classification(
    n_samples=1000, n_features=10, n_informative=5,
    n_redundant=2, random_state=42
)
feature_names = [f"feature_{i}" for i in range(X.shape[1])]
X_df = pd.DataFrame(X, columns=feature_names)

X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.2)

# Train model
model = GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
model.fit(X_train, y_train)
print(f"Test accuracy: {model.score(X_test, y_test):.3f}")

# SHAP explanations
import shap

# TreeSHAP: exact Shapley values for tree models
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Global: SHAP summary plot (feature importance)
# shap.summary_plot(shap_values, X_test)  # uncomment for plot

# Compute mean absolute SHAP values as feature importance
mean_shap = np.abs(shap_values).mean(axis=0)
importance_ranking = np.argsort(-mean_shap)
print("\nFeature importance (mean |SHAP|):")
for rank, idx in enumerate(importance_ranking):
    print(f"  {rank+1}. {feature_names[idx]}: {mean_shap[idx]:.4f}")

# Local: explain a single prediction
sample_idx = 0
sample = X_test.iloc[[sample_idx]]
sample_shap = explainer.shap_values(sample)

print(f"\nLocal explanation for sample {sample_idx}:")
print(f"  Base value (expected): {explainer.expected_value:.4f}")
print(f"  Model prediction: {model.predict_proba(sample)[0, 1]:.4f}")
for feat, val, sv in zip(feature_names, sample.values[0], sample_shap[0]):
    if abs(sv) > 0.01:
        print(f"  {feat}={val:.2f} → SHAP={sv:+.4f}")
```

## Interview Angle

**What interviewers ask:**

- "How would you explain this model's predictions to a stakeholder?" — Use SHAP waterfall plots for individual predictions (showing which features pushed the prediction up or down) and SHAP summary plots for overall model behavior (ranking features by importance). For non-technical stakeholders, counterfactual explanations are often most actionable: "If your income were $5K higher, the loan would be approved."
- "SHAP vs LIME — what's the difference?" — SHAP has theoretical guarantees (Shapley axioms: efficiency, symmetry, null player, linearity) and produces consistent, unique attributions. LIME is model-agnostic and flexible but can produce unstable explanations depending on the perturbation strategy. SHAP is more principled; LIME is more flexible.
- "What is the correlated-features problem in permutation importance?" — When features are correlated, permuting one doesn't destroy its information because the correlated feature still provides it. This underestimates the importance of both features. SHAP handles this better because it considers all subsets, accounting for redundancy between features.
- "How do you handle the computational cost of SHAP?" — For tree models, use TreeSHAP ($O(TLD^2)$). For deep learning, use KernelSHAP (approximation) or DeepSHAP (gradient-based). For large datasets, compute SHAP on a sample. For production, precompute SHAP values and cache them.
- "What are the limitations of SHAP?" — SHAP explains the model, not reality (spurious correlations). SHAP values can be misleading for features with strong interactions (main effect SHAP doesn't capture interaction SHAP). Computationally expensive for non-tree models. Assumes feature independence in some approximation methods.
- "How would you debug a model that's making errors on a subgroup?" — Compute SHAP values for the subgroup separately and compare to the global distribution. Use ICE plots to check if feature effects differ for the subgroup. Examine misclassified examples with local explanations to identify systematic patterns.

**What they look for:**

- Understanding of the difference between global and local explanations
- Knowledge of SHAP's theoretical properties and practical computation
- Awareness of the correlated-features problem and how SHAP handles it
- Critical thinking about the limitations (explaining model ≠ explaining reality)

## Common Mistakes & Misconceptions

- **Confusing model explanation with causal explanation**: SHAP tells you what the model uses, not what causes the outcome in reality. A model using zip code for loan decisions doesn't mean zip code causes default — it's a proxy for correlated socioeconomic factors.
- **Ignoring correlated features in permutation importance**: Permutation importance underestimates the importance of correlated features. Use SHAP for correlated feature sets.
- **Over-interpreting SHAP values for interacting features**: SHAP values for individual features don't capture interaction effects. Use SHAP interaction values for pairwise effects.
- **Using LIME without checking stability**: LIME explanations can vary significantly across runs due to random perturbation sampling. Always check stability by running LIME multiple times.
- **Not choosing the right method for the audience**: Engineers want SHAP interaction values. Stakeholders want counterfactuals. Regulators want global feature importance. The same model needs different explanations for different audiences.

### Explainability Method Comparison

| Method | Scope | Model-agnostic? | Theoretical guarantee | Speed |
|--------|-------|-----------------|----------------------|-------|
| **Permutation Importance** | Global | Yes | No (correlated features) | Fast |
| **SHAP (TreeSHAP)** | Local + Global | Trees only | Yes (Shapley axioms) | Fast |
| **SHAP (KernelSHAP)** | Local + Global | Yes | Yes (approximation) | Slow |
| **LIME** | Local | Yes | No | Medium |
| **PDP/ICE** | Global | Yes | No | Medium |
| **Counterfactual** | Local | Yes | No | Medium-Fast |

### SHAP Interaction Values

Standard SHAP values capture the main effect of each feature. SHAP interaction values decompose further into pairwise interactions:

$$\phi_{ij} = \sum_{S \subseteq F \setminus \{i,j\}} \frac{|S|!(|F|-|S|-2)!}{2 \cdot (|F|-1)!} \left[v(S \cup \{i,j\}) - v(S \cup \{i\}) - v(S \cup \{j\}) + v(S)\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that two features can team up in ways neither does alone. Two spices are mild on their own but explosive together — that synergy is an interaction. The interaction value **ϕᵢⱼ** measures how much the prediction changes when **i** and **j** join a team **S**, beyond what each adds separately, **v(S∪{i}) − v(S)** plus **v(S∪{j}) − v(S)**. A positive **ϕᵢⱼ** means the pair amplifies each other; a negative one means they overlap and partly cancel. This captures effects that single-feature SHAP completely misses.

This captures synergistic features (e.g., "latitude" and "longitude" together predict house price better than either alone) and redundant features (e.g., "height in cm" and "height in inches").

**When to use**: When you suspect feature interactions are important, or when main-effect SHAP values seem inconsistent (two features both have high SHAP but you suspect they're redundant).

- **[Mechanistic Interpretability](../genai/llm-internals/mechanistic-interpretability.md)**: Mech interp explains the model's internal computation; SHAP/LIME explain the input-output relationship. They're complementary — mech interp is deeper but harder.
- **[Bias-Variance Tradeoff](bias-variance-tradeoff.md)**: Explainability methods can reveal whether a model is overfitting (relying on spurious features) or underfitting (ignoring important features).
- **[Feature Engineering](feature-engineering/feature-selection.md)**: SHAP importance can guide feature engineering — invest engineering effort in features the model actually uses.
- **[Regularization](regularization.md)**: Regularized models are often more interpretable because they use fewer features. SHAP can verify that regularization is working as intended.
- **[Privacy-Preserving ML](privacy-preserving-ml.md)**: Explainability can inadvertently reveal private information about training data. Balancing explainability with privacy is an active research area.

## Knowledge Check

??? question "What are the four properties unique to Shapley values and why do they matter?"
    Efficiency (contributions sum to the prediction minus baseline), symmetry (equal contributors get equal attribution), null player (irrelevant features get zero attribution), and linearity (SHAP values compose for combined models). These properties guarantee that SHAP provides a fair, consistent attribution of each feature's contribution — no other attribution method satisfies all four.

??? question "What is the correlated-features problem in permutation importance?"
    When features are correlated, permuting one feature doesn't destroy its information because the correlated feature still provides it. This makes permutation importance underestimate the importance of both features. For example, if height_cm and height_inch are perfectly correlated, permuting either one alone has zero effect because the other still provides the information. SHAP handles this better by considering all possible subsets of features.

??? question "When would you choose LIME over SHAP?"
    When the model is not a tree model and you need a quick, model-agnostic explanation without installing specialized libraries. LIME is also useful when you want a sparse, human-readable explanation (LIME's linear model naturally produces sparse coefficients). However, SHAP is preferred when you need theoretical guarantees and consistent explanations.

??? question "What is the key limitation of counterfactual explanations?"
    Counterfactuals assume features are mutable (you can change them) and that changes are actionable. They may suggest unrealistic changes (e.g., "change your age") or ignore constraints between features (e.g., "increase income" might not be independently achievable). Additionally, the distance metric used to find "minimal" changes may not align with what's meaningful to the user.

??? question "Why is 'explaining the model ≠ explaining reality' an important caveat?"
    The model may use spurious correlations rather than causal mechanisms. SHAP faithfully reports what the model uses, but if the model learned that zip code predicts loan default (because zip code correlates with race), SHAP's explanation ("zip code contributed +0.2 to default risk") is technically correct about the model but misleading about reality. Always combine model explanations with domain knowledge and causal reasoning.

## Where to go next

- Continue your journey with [Fairness & Bias in ML](fairness-and-bias.md)
- Explore [Causal Inference](causal-inference/causal-inference-fundamentals.md)
- Dive into [Mechanistic Interpretability](../genai/llm-internals/mechanistic-interpretability.md)

<div class="flashcard-deck" data-deck-id="model-explainability" data-cards='[{"front": "What are the four properties unique to Shapley values?", "back": "Efficiency where contributions sum to prediction minus baseline, symmetry where equal contributors get equal attribution, null player where irrelevant features get zero, and linearity where values compose for combined models."}, {"front": "What is the correlated-features problem in permutation importance?", "back": "When features are correlated, permuting one does not destroy its information because the correlated feature still provides it. This underestimates the importance of both features."}, {"front": "When would you choose LIME over SHAP?", "back": "When the model is not a tree model and you need a quick model-agnostic explanation. LIME is also useful for sparse human-readable explanations, but SHAP is preferred for theoretical guarantees."}, {"front": "What is the key limitation of counterfactual explanations?", "back": "Counterfactuals assume features are mutable and that changes are actionable. They may suggest unrealistic changes or ignore constraints between features, like suggesting an age change."}, {"front": "Why is explaining the model different from explaining reality?", "back": "The model may use spurious correlations rather than causal mechanisms. SHAP faithfully reports what the model uses, but if the model learned a proxy for a protected attribute, the explanation can be misleading."}, {"front": "How does SHAP handle correlated features better than permutation importance?", "back": "SHAP considers all possible subsets of features, accounting for redundancy between them. This gives fairer attribution when features are correlated compared to permutation importance."}]'></div>

