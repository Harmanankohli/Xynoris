---
title: Scikit-Learn Patterns
tags:
  - coding
  - python
  - scikit-learn
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Scikit-Learn Patterns

Cheat-sheet for ML interviews: the estimator API, pipelines, model selection, evaluation, and common workflows.

???+ eli5 "🧸 Explain Like I'm 5"
    Scikit-learn is a toy box of ready-made ML algorithms. Every toy works the same way: `fit(data)` teaches it, `predict(new_data)` uses it. You don't have to write the math — you just pick the right toy and plug in your data. The best part is a Pipeline that chains multiple toys together (clean data → scale → train model) so you can retrain the whole chain on new data with one command.

## Data Transformation Pipeline

```mermaid
graph LR
    Raw["Raw Data"] --> Split["Train/Test Split"]
    Split --> Preproc["Preprocessing"]
    Preproc --> Pipe["Pipeline"]
    Pipe --> Model["Model Training"]
    Model --> Eval["Evaluation"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## The Estimator API — Everything Follows One Pattern

```python
from sklearn.linear_model import LogisticRegression

# 1. Instantiate
model = LogisticRegression(C=1.0, max_iter=1000)

# 2. Fit
model.fit(X_train, y_train)

# 3. Predict
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)   # class probabilities

# Every estimator follows this: __init__ → fit → predict
```

**Interview gotcha:** Set hyperparameters in `__init__`, not in `fit`. After fitting, they become attributes (e.g., `model.coef_`, `model.classes_`). Learned attributes end with `_`.

## Train/Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# stratify=y — preserves class distribution in both splits
# Use for classification; omit for regression
```

## Data Preprocessing

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer

# Scaling
scaler = StandardScaler()                    # zero mean, unit variance
X_scaled = scaler.fit_transform(X_train)     # fit + transform in one call
X_test_scaled = scaler.transform(X_test)     # only transform (no fit!)

# NEVER fit on test data — causes data leakage

# Imputation
imputer = SimpleImputer(strategy='median')   # or 'mean', 'most_frequent', 'constant'
X_filled = imputer.fit_transform(X_train)

# Encoding categorical features
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_cat = ohe.fit_transform(X_train[['color']])

# Label encoding (for targets)
le = LabelEncoder()
y_encoded = le.fit_transform(y_train)        # ['cat','dog','cat'] → [0, 1, 0]
```

**Interview gotcha:** `StandardScaler.fit_transform` on training, `scaler.transform` on test. If you `fit_transform` on test data, you leak test statistics into training and get unrealistically good metrics.

## Pipelines — Prevent Data Leakage

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Simple pipeline
pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(max_iter=1000))
])

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

# Column-specific transforms
numeric_features = ['age', 'income']
categorical_features = ['color', 'size']

preprocessor = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), numeric_features),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), categorical_features)
])

full_pipe = Pipeline([
    ('preprocess', preprocessor),
    ('model', LogisticRegression(max_iter=1000))
])
```

**Interview pattern:** Always use pipelines for production models. They apply the same preprocessing during training and inference. A pipeline is itself an estimator — it has `fit`, `predict`, `transform`.

## Model Selection and Evaluation

```python
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold

# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X, y, cv=cv, scoring='accuracy')
print(f"Accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

# Grid search with CV
param_grid = {
    'model__C': [0.01, 0.1, 1, 10],        # double underscore → step__param
    'model__penalty': ['l1', 'l2']
}
search = GridSearchCV(pipe, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
search.fit(X_train, y_train)
print(search.best_params_)
print(search.best_score_)
best_model = search.best_estimator_

# Randomized search (faster for large grids)
from sklearn.model_selection import RandomizedSearchCV
search = RandomizedSearchCV(pipe, param_grid, n_iter=10, cv=5, random_state=42)
```

**Interview gotcha:** In `param_grid`, use double underscores to reach nested parameters: `'model__C'` sets the `C` parameter of the `model` step in the pipeline.

## Common Models — When to Use What

```python
# Classification
from sklearn.linear_model import LogisticRegression      # baseline, interpretable
from sklearn.ensemble import RandomForestClassifier        # robust, handles mixed types
from sklearn.ensemble import GradientBoostingClassifier    # often best performance
from sklearn.svm import SVC                                # small datasets, high-dim
from sklearn.neighbors import KNeighborsClassifier         # simple baseline

# Regression
from sklearn.linear_model import Ridge, Lasso, ElasticNet # regularized linear
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

# Clustering
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
```

| Model | Strengths | Weaknesses |
|---|---|---|
| Logistic Regression | Interpretable, fast, probabilistic | Assumes linear boundary |
| Random Forest | Handles nonlinearity, no scaling needed, robust | Can overfit, large model |
| Gradient Boosting | Often SOTA for tabular data | Slow to train, sensitive to hyperparams |
| SVM | Effective in high dimensions | Slow on large datasets, no probabilities by default |
| KNN | Simple, no training | Slow at inference, needs scaling, curse of dimensionality |

## Evaluation Metrics

```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)

# Classification
accuracy_score(y_test, y_pred)
precision_score(y_test, y_pred, average='macro')     # or 'micro', 'weighted'
recall_score(y_test, y_pred, average='macro')
f1_score(y_test, y_pred, average='macro')
classification_report(y_test, y_pred)                 # full table
confusion_matrix(y_test, y_pred)

# Probability-based
roc_auc_score(y_test, y_proba[:, 1])                  # binary
roc_auc_score(y_test, y_proba, multi_class='ovr')     # multiclass

# Regression
mean_squared_error(y_test, y_pred)                     # MSE
mean_squared_error(y_test, y_pred, squared=False)      # RMSE
mean_absolute_error(y_test, y_pred)                    # MAE
r2_score(y_test, y_pred)                               # R²
```

**Interview gotcha:** `average='macro'` treats all classes equally (good for imbalanced). `average='weighted'` weights by class frequency. `average='micro'` is equivalent to accuracy for multiclass.

## Feature Selection

```python
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif

# Univariate selection
selector = SelectKBest(f_classif, k=10)
X_selected = selector.fit_transform(X_train, y_train)

# Feature importance from tree models
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
importances = model.feature_importances_
top_k = importances.argsort()[-10:][::-1]

# L1 regularization for feature selection (Lasso)
from sklearn.linear_model import Lasso
lasso = Lasso(alpha=0.01)
lasso.fit(X_train, y_train)
selected = lasso.coef_ != 0                      # non-zero coefficients
```

## Handling Imbalanced Data

```python
from sklearn.utils.class_weight import compute_class_weight

# Class weights — penalize mistakes on minority class more
model = LogisticRegression(class_weight='balanced')
# 'balanced' auto-computes: n_samples / (n_classes * np.bincount(y))

# Random Forest with class weights
model = RandomForestClassifier(class_weight='balanced_subsample')

# Resampling (via imbalanced-learn, not sklearn itself)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

pipe = ImbPipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('model', LogisticRegression())
])
```

**Interview gotcha:** Apply SMOTE only to training data, never to test data. Using it inside a pipeline ensures this automatically.

## Common Workflow: Full ML Pipeline

```python
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier

# 1. Load and split
df = pd.read_csv('data.csv')
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Define preprocessing
num_cols = X.select_dtypes(include='number').columns.tolist()
cat_cols = X.select_dtypes(include='object').columns.tolist()

preprocessor = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), num_cols),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), cat_cols)
])

# 3. Build and evaluate pipeline
pipe = Pipeline([
    ('preprocess', preprocessor),
    ('model', GradientBoostingClassifier(random_state=42))
])

scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring='f1_macro')
print(f"CV F1: {scores.mean():.3f} ± {scores.std():.3f}")

# 4. Fit on full training set and evaluate on test
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
print(classification_report(y_test, y_pred))

# 5. Save model
import joblib
joblib.dump(pipe, 'model.joblib')
loaded_pipe = joblib.load('model.joblib')
```

## Gotchas Summary

| Gotcha | Details |
|---|---|
| Fit vs transform | `fit_transform` on train, `transform` only on test |
| Pipeline parameter syntax | `stepname__paramname` (double underscore) |
| `predict_proba` vs `predict` | `predict_proba` for probabilities, `predict` for class labels |
| `cross_val_score` clones | Each fold gets a fresh model — no state leaks between folds |
| `random_state` | Set it for reproducibility in interviews and experiments |
| Sparse vs dense | `OneHotEncoder` returns sparse by default — use `sparse_output=False` for dense |
| `n_jobs=-1` | Uses all CPU cores for parallel CV/grid search |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the correct order of operations in the scikit-learn estimator API?", "options": ["predict → fit → score", "fit → predict → score", "__init__ → fit → predict", "__init__ → predict → fit"], "correct": 2, "explanation": "Every scikit-learn estimator follows the pattern: instantiate with hyperparameters (__init__), fit on training data (fit), then make predictions (predict). Hyperparameters are set in __init__, not passed to fit."}, {"question": "Why should you never call fit_transform() on test data?", "options": ["It will raise a ValueError", "It causes data leakage — test statistics are used to transform test features, giving unrealistically good metrics", "It overwrites the training data", "It is not supported for test data"], "correct": 1, "explanation": "fit_transform() on test data computes statistics (mean, variance) from the test set and uses them for transformation. This leaks test information into the pipeline, producing overly optimistic evaluation metrics."}, {"question": "How do you reference a parameter of a step inside a Pipeline for GridSearchCV?", "options": ["Use dot notation: pipe.model.C", "Use double underscores: &#39;model__C&#39;", "Use single underscore: &#39;model_C&#39;", "Pass it directly as &#39;C&#39;"], "correct": 1, "explanation": "Double underscore syntax (stepname__paramname) is used to reach nested parameters in a pipeline. For example, &#39;model__C&#39; sets the C parameter of the &#39;model&#39; step in the pipeline."}, {"question": "What does average=&#39;macro&#39; mean in f1_score()?", "options": ["It weights F1 by class frequency", "It computes F1 for each class and takes the unweighted mean — treating all classes equally", "It computes a single F1 from globally pooled TP/FP/FN", "It is equivalent to accuracy"], "correct": 1, "explanation": "macro averaging computes the metric independently for each class and takes the unweighted average. This treats all classes equally regardless of their frequency, making it appropriate for imbalanced datasets."}, {"question": "Why use SMOTE inside a pipeline rather than applying it before train_test_split?", "options": ["SMOTE requires a pipeline to function", "Applying SMOTE before splitting causes synthetic samples in the test set, leading to data leakage", "Pipelines make SMOTE run faster", "SMOTE only works with Pipeline objects from imbalanced-learn"], "correct": 1, "explanation": "SMOTE generates synthetic minority samples. If applied before splitting, synthetic samples derived from test data end up in training, causing leakage. Using SMOTE inside a pipeline ensures it is only applied during fit (training), not during predict (test)."}]'></div>

<div class="flashcard-deck" data-deck-id="scikit-learn-patterns" data-cards='[{"front": "What is the correct order of operations in the scikit-learn estimator API?", "back": "Instantiate with hyperparameters (__init__), fit on training data (fit), then make predictions (predict)."}, {"front": "Why should you never call fit_transform() on test data?", "back": "It causes data leakage: test statistics are used to transform test features, producing unrealistically good evaluation metrics."}, {"front": "How do you reference a pipeline step parameter in GridSearchCV?", "back": "Use double underscore syntax: stepname__paramname, for example model__C to set the C parameter."}, {"front": "What does average=macro mean in f1_score()?", "back": "It computes F1 for each class independently and takes the unweighted mean, treating all classes equally regardless of frequency."}, {"front": "Why should SMOTE be used inside a pipeline?", "back": "It ensures SMOTE is only applied during fit (training), not during predict (test), preventing synthetic samples from leaking into evaluation."}, {"front": "What is the purpose of cross_val_score?", "back": "It evaluates a model using k-fold cross-validation. Each fold gets a fresh clone of the model, preventing data leakage between folds."}]'></div>
