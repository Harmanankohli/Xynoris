# Math Foundations Section — Implementation Plan

> **Section:** `docs/math-foundations/`
> **Position in nav:** Between "Study Plans" and "ML Fundamentals" (math is prerequisite to all ML content)
> **Estimated pages:** 16
> **Dependencies:** Phase 0 complete (repo, nav skeleton, templates from Phase 1)

---

## Why This Section Exists

The existing plan covers math *within* ML topics (loss functions, optimization, equations per concept page), but has no standalone math section. ML interviews at research-heavy companies (DeepMind, Meta FAIR, Google Research) and many L5+ roles routinely ask:

- "Derive the gradient of softmax"
- "Why is KL divergence asymmetric?"
- "What are the eigenvalues of a covariance matrix and why do we care?"
- "Prove that L2 regularization is equivalent to a Gaussian prior"
- "Walk me through the math behind PCA"

Without a dedicated section, candidates have no single place to build or review these foundations.

---

## Folder Structure

```
docs/math-foundations/
├── index.md                          # Section overview + "which math do I actually need?" guide
├── linear-algebra/
│   ├── vectors-matrices.md           # Vector spaces, matrix operations, rank, inverse
│   ├── eigendecomposition.md         # Eigenvalues, eigenvectors, spectral theorem
│   ├── svd.md                        # Singular Value Decomposition, low-rank approximation
│   └── matrix-calculus.md            # Jacobians, Hessians, matrix derivatives
├── calculus/
│   ├── derivatives-gradients.md      # Partial derivatives, gradient, chain rule
│   ├── multivariable-calculus.md     # Gradient fields, Taylor expansion, Lagrange multipliers
│   └── computational-graphs.md       # Automatic differentiation, forward vs reverse mode
├── probability-statistics/
│   ├── probability-fundamentals.md   # Axioms, conditional probability, Bayes theorem (deeper than 2.5)
│   ├── distributions.md             # Gaussian, Bernoulli, Categorical, Poisson, Exponential family
│   ├── estimation-theory.md          # MLE, MAP, bias-variance of estimators, Fisher information
│   ├── hypothesis-testing.md         # p-values, confidence intervals, A/B test math, power analysis
│   └── bayesian-inference.md         # Prior/posterior, conjugate priors, MCMC intuition
└── information-theory/
    ├── entropy-kl-divergence.md      # Shannon entropy, cross-entropy, KL divergence, mutual information
    └── information-theoretic-ml.md   # Connections to loss functions, VAE objective, InfoNCE, rate-distortion
```

**Total: 16 pages** (1 index + 4 linear algebra + 3 calculus + 5 probability/statistics + 2 information theory + 1 index page)

---

## Navigation Update

Add to `mkdocs.yml` `nav:` section, **after** "Study Plans" and **before** "ML Fundamentals":

```yaml
  - Math Foundations:
    - math-foundations/index.md
    - Linear Algebra:
      - math-foundations/linear-algebra/vectors-matrices.md
      - math-foundations/linear-algebra/eigendecomposition.md
      - math-foundations/linear-algebra/svd.md
      - math-foundations/linear-algebra/matrix-calculus.md
    - Calculus:
      - math-foundations/calculus/derivatives-gradients.md
      - math-foundations/calculus/multivariable-calculus.md
      - math-foundations/calculus/computational-graphs.md
    - Probability & Statistics:
      - math-foundations/probability-statistics/probability-fundamentals.md
      - math-foundations/probability-statistics/distributions.md
      - math-foundations/probability-statistics/estimation-theory.md
      - math-foundations/probability-statistics/hypothesis-testing.md
      - math-foundations/probability-statistics/bayesian-inference.md
    - Information Theory:
      - math-foundations/information-theory/entropy-kl-divergence.md
      - math-foundations/information-theory/information-theoretic-ml.md
```

---

## Landing Page Update

Add a new card to `docs/index.md` in the grid (insert as the **first** card, before "ML Fundamentals"):

```markdown
-   :material-math-integral-box:{ .lg .middle } **Math Foundations**

    ---

    Linear algebra, calculus, probability, statistics, and information theory — the math behind every ML algorithm.

    [:octicons-arrow-right-24: Math Foundations](math-foundations/index.md)
```

Update the "By the Numbers" count from "8 topic areas" to "9 topic areas".

---

## Sub-Phase Definitions

### M.0 — Section Index & Placeholder Files

**Task:** Create the `docs/math-foundations/` directory structure with all placeholder files and wire up the `mkdocs.yml` nav entry. Update `docs/index.md` to include the new card.

**Input:** This plan, current `mkdocs.yml`.

**Output:**
- All 16 `.md` placeholder files (each with `# Title` and a one-line description)
- Updated `nav:` in `mkdocs.yml` with the full Math Foundations tree (positioned after Study Plans, before ML Fundamentals)
- Updated `docs/index.md` with the Math Foundations card and updated topic count

**Acceptance Criteria:**
- `mkdocs serve` shows Math Foundations in the sidebar between Study Plans and ML Fundamentals
- Every nav link resolves (no broken entries)
- Landing page shows the new card
- Topic count reads "9 topic areas"

**Dependencies:** Phase 0 (0.1, 0.3) complete.

---

### M.1 — Linear Algebra (4 pages)

**Task:** Fill in all pages under `docs/math-foundations/linear-algebra/` using the concept template.

**Input:** Concept template (`docs/_templates/concept-template.md`), contributing guide (`docs/contributing.md`).

**Output:** Complete pages for:

1. **Vectors & Matrices** (`vectors-matrices.md`)
   - Vector spaces, linear independence, span, basis
   - Matrix operations: multiplication, transpose, inverse, rank
   - Norms: L1, L2, Frobenius, and their ML significance
   - Positive definite/semi-definite matrices (covariance matrices)
   - Interview angle: "Why does the covariance matrix have to be positive semi-definite?"

2. **Eigendecomposition** (`eigendecomposition.md`)
   - Eigenvalues and eigenvectors — geometric intuition
   - Spectral theorem for symmetric matrices
   - Diagonalization and its applications
   - Connection to PCA (variance along eigenvectors)
   - Connection to PageRank (dominant eigenvector)
   - Interview angle: "Explain PCA using eigendecomposition" / "What do eigenvalues of the Hessian tell you?"

3. **Singular Value Decomposition** (`svd.md`)
   - SVD factorization: $A = U \Sigma V^T$
   - Geometric interpretation (rotation, scaling, rotation)
   - Low-rank approximation and the Eckart-Young theorem
   - Applications: dimensionality reduction, recommender systems (matrix factorization), image compression
   - Relationship between SVD and eigendecomposition
   - Interview angle: "How would you use SVD for a recommendation system?"

4. **Matrix Calculus** (`matrix-calculus.md`)
   - Gradient of scalar w.r.t. vector: $\nabla_x f(x)$
   - Jacobian matrices
   - Hessian matrices and second-order information
   - Common matrix derivative identities (gradient of $x^T A x$, gradient of $\|Ax - b\|^2$)
   - Connection to neural network backpropagation
   - Interview angle: "Derive the closed-form solution for linear regression using matrix calculus"

**Content requirements per page:**
- Intuition section with geometric or real-world analogy
- Full mathematical formulation with step-by-step derivations
- Python implementation using NumPy (demonstrating the concept, not just calling `np.linalg.eig`)
- At least 3 interview questions with detailed answers
- "Why ML Engineers Care" section connecting to specific ML applications
- Cross-links to relevant ML concept pages (e.g., PCA, regularization, backpropagation)

**Acceptance Criteria:**
- All LaTeX math renders correctly via MathJax
- All code blocks are syntactically valid Python and produce correct output
- Cross-links resolve to existing pages
- Each page has a Mermaid diagram or visual illustration where applicable

**Dependencies:** Phase 1 (templates) complete.

---

### M.2 — Calculus (3 pages)

**Task:** Fill in all pages under `docs/math-foundations/calculus/` using the concept template.

**Input:** Concept template, contributing guide.

**Output:** Complete pages for:

1. **Derivatives & Gradients** (`derivatives-gradients.md`)
   - Partial derivatives and the gradient vector
   - Chain rule — single and multivariate (critical for backprop)
   - Directional derivatives and their geometric meaning
   - Gradient as direction of steepest ascent — why we negate for optimization
   - Worked example: computing gradients of common loss functions (MSE, cross-entropy)
   - Interview angle: "Walk me through the chain rule in the context of a 3-layer neural network"

2. **Multivariable Calculus** (`multivariable-calculus.md`)
   - Gradient fields and level sets
   - Taylor series expansion (first and second order) — connection to optimization
   - Lagrange multipliers and constrained optimization
   - Convexity: definition, convex functions, why it matters for optimization
   - Connection to L2 regularization as constrained optimization
   - Interview angle: "Prove that L2 regularization is equivalent to constrained optimization with a norm ball"

3. **Computational Graphs** (`computational-graphs.md`)
   - What is a computational graph — nodes and edges
   - Forward mode vs. reverse mode automatic differentiation
   - Why reverse mode is preferred for neural networks (output dimension << input dimension)
   - Step-by-step backprop example on a simple computational graph
   - Connection to PyTorch autograd / TensorFlow GradientTape
   - Mermaid diagram: computational graph for a small network showing forward and backward passes
   - Interview angle: "Explain how autograd works" / "What's the complexity of backpropagation?"

**Content requirements per page:**
- Intuition-first explanation before introducing notation
- Step-by-step derivations (don't skip steps — the reader is building intuition)
- Numerical worked examples with concrete numbers
- Python code demonstrating the concept (e.g., gradient computation with and without autograd)
- At least 3 interview questions with answers
- Cross-links to backpropagation, optimization, and regularization pages

**Acceptance Criteria:**
- All LaTeX math renders correctly
- Computational graph page has at least one Mermaid diagram
- Code blocks are valid Python
- Cross-links resolve

**Dependencies:** Phase 1 (templates) complete. Ideally done after or alongside M.1 (linear algebra) since matrix calculus is referenced.

---

### M.3 — Probability & Statistics (5 pages)

**Task:** Fill in all pages under `docs/math-foundations/probability-statistics/` using the concept template.

**Input:** Concept template, contributing guide.

**Output:** Complete pages for:

1. **Probability Fundamentals** (`probability-fundamentals.md`)
   - Axioms of probability, sample spaces, events
   - Conditional probability and independence
   - Bayes' theorem — derivation, intuition, and worked examples
   - Law of total probability, marginalization
   - Joint, marginal, and conditional distributions
   - Note: The existing `probabilistic-foundations.md` in ML Fundamentals covers Bayes at a surface level for ML context. This page goes deeper into the mathematical foundations and proof-oriented treatment.
   - Interview angle: "Derive Bayes' theorem from first principles" / classic Bayesian reasoning puzzles

2. **Distributions** (`distributions.md`)
   - Discrete: Bernoulli, Binomial, Categorical, Multinomial, Poisson, Geometric
   - Continuous: Gaussian (univariate and multivariate), Uniform, Exponential, Beta, Gamma
   - Exponential family — canonical form, sufficient statistics, why it matters
   - Moments: mean, variance, skewness, kurtosis
   - Central Limit Theorem — statement, intuition, and why it matters for ML
   - Conjugate priors table
   - Interview angle: "Why do we assume Gaussian noise in linear regression?" / "What distribution does softmax output represent?"

3. **Estimation Theory** (`estimation-theory.md`)
   - Maximum Likelihood Estimation — derivation for Gaussian, Bernoulli, Poisson
   - Maximum A Posteriori — how prior changes the estimate
   - Connection: MLE with L2 regularization = MAP with Gaussian prior (prove it)
   - Bias-variance of estimators (not the same as model bias-variance, clarify the distinction)
   - Fisher information and Cramér-Rao bound (interview-level intuition, not proof)
   - Interview angle: "Derive the MLE for a Gaussian" / "Show that ridge regression is MAP with a Gaussian prior"

4. **Hypothesis Testing** (`hypothesis-testing.md`)
   - Null and alternative hypotheses
   - p-values: definition, interpretation, and common misinterpretations
   - Confidence intervals: construction and meaning
   - Type I and Type II errors, statistical power
   - A/B testing math: sample size calculation, sequential testing, multiple comparisons (Bonferroni)
   - Permutation tests and bootstrap
   - Interview angle: "How would you determine the sample size for an A/B test?" / "Your A/B test shows p=0.03 — what does that actually mean?"

5. **Bayesian Inference** (`bayesian-inference.md`)
   - Prior, likelihood, posterior — the full Bayesian framework
   - Conjugate priors: Beta-Binomial, Normal-Normal, Dirichlet-Multinomial
   - MAP vs. full Bayesian inference
   - Markov Chain Monte Carlo — Metropolis-Hastings, Gibbs sampling (intuition-level, not implementation)
   - Variational inference — high-level idea of approximating intractable posteriors
   - Connection to VAEs (variational inference → ELBO → VAE objective)
   - Interview angle: "When would you use Bayesian methods over frequentist?" / "Explain variational inference at a high level"

**Content requirements per page:**
- Intuition with real-world analogies (e.g., medical test for Bayes' theorem)
- Complete mathematical derivations for key results
- Python implementations: MLE estimation, Bayesian updating visualization, A/B test sample size calculator
- At least 3 interview questions with answers per page
- Visual aids: distribution plots (describe as code that generates matplotlib plots), Bayesian updating diagrams
- Cross-links to: probabilistic-foundations (ML Fundamentals), loss-functions, regularization, A/B testing (Model Serving), VAEs (Architectures)

**Acceptance Criteria:**
- All LaTeX renders correctly, including multi-line derivations
- Distribution formulas are correct (verify against standard references)
- Python code blocks are valid and produce correct numerical results
- Cross-links resolve to existing pages

**Dependencies:** Phase 1 (templates) complete.

---

### M.4 — Information Theory (2 pages)

**Task:** Fill in all pages under `docs/math-foundations/information-theory/` using the concept template.

**Input:** Concept template, contributing guide.

**Output:** Complete pages for:

1. **Entropy & KL Divergence** (`entropy-kl-divergence.md`)
   - Shannon entropy: definition, intuition ("surprise"), units (bits vs. nats)
   - Joint entropy, conditional entropy, chain rule for entropy
   - Cross-entropy: definition, why it's a loss function
   - KL divergence: definition, asymmetry (prove $D_{KL}(P \| Q) \neq D_{KL}(Q \| P)$), non-negativity (Gibbs' inequality)
   - Forward vs. reverse KL — mode-seeking vs. mode-covering behavior with visual explanation
   - Mutual information: definition, connection to KL divergence
   - Jensen-Shannon divergence: symmetric alternative
   - Interview angle: "Why do we use cross-entropy loss instead of MSE for classification?" / "Explain why KL divergence is asymmetric and when that matters"

2. **Information-Theoretic ML** (`information-theoretic-ml.md`)
   - Cross-entropy loss = KL divergence + constant (derive it)
   - ELBO and the VAE objective: $\log p(x) \geq \mathbb{E}_{q}[\log p(x|z)] - D_{KL}(q(z|x) \| p(z))$
   - InfoNCE loss (contrastive learning) and its information-theoretic interpretation
   - Information bottleneck principle
   - Minimum description length and model selection
   - Rate-distortion theory intuition — connection to compression and representation learning
   - Interview angle: "Derive the ELBO" / "What is the InfoNCE loss optimizing for?"

**Content requirements per page:**
- Start with Shannon's original coin-flip example for entropy intuition
- Full derivations for KL non-negativity, ELBO decomposition
- Python code: computing entropy/KL for discrete distributions, visualizing forward vs reverse KL
- At least 3 interview questions with answers per page
- Mermaid diagrams for information-theoretic relationships (entropy, cross-entropy, KL, mutual info Venn diagram)
- Cross-links to: loss-functions, autoencoders-vaes, evaluation metrics, RLHF/DPO (KL penalty)

**Acceptance Criteria:**
- All derivations are mathematically correct
- Forward vs. reverse KL explanation includes a clear visual or worked example showing the difference
- ELBO derivation is step-by-step with no skipped steps
- Cross-links resolve

**Dependencies:** Phase 1 (templates) complete. Ideally after M.3 (probability) since entropy builds on probability distributions.

---

### M.5 — Section Index Page

**Task:** Write a polished `docs/math-foundations/index.md` that serves as the section landing page.

**Input:** All completed sub-pages from M.1–M.4.

**Output:** `docs/math-foundations/index.md` containing:
- Section introduction: "How much math do you actually need?" — honest assessment by role type (MLE vs. Research Scientist vs. Applied Scientist)
- Prerequisite self-assessment: 5–8 quick check questions (if you can answer these, you can skip this section)
- Visual roadmap: Mermaid diagram showing how the 4 subsections connect to each other and to the rest of the site
- Subsection summaries with key takeaway for each and links
- "Math for interviews vs. math for the job" — practical guidance on depth expected
- Recommended reading order: Linear Algebra → Calculus → Probability → Information Theory

**Acceptance Criteria:**
- Self-assessment questions link to the relevant pages for each topic
- Mermaid roadmap renders correctly
- All internal links resolve
- Page is helpful for both "I need to learn this" and "I need to review this" personas

**Dependencies:** M.1–M.4 content complete.

---

## Cross-Linking Requirements

When the math foundations content is complete, the following existing pages should be updated with backlinks to the new section:

| Existing Page | Link To |
|---|---|
| `ml-fundamentals/probabilistic-foundations.md` | `math-foundations/probability-statistics/probability-fundamentals.md` (for deeper treatment) |
| `deep-learning/neural-network-basics/backpropagation.md` | `math-foundations/calculus/computational-graphs.md` and `math-foundations/calculus/derivatives-gradients.md` |
| `deep-learning/neural-network-basics/loss-functions.md` | `math-foundations/information-theory/entropy-kl-divergence.md` |
| `deep-learning/architectures/autoencoders-vaes.md` | `math-foundations/information-theory/information-theoretic-ml.md` (ELBO) |
| `ml-fundamentals/unsupervised-learning/dimensionality-reduction.md` | `math-foundations/linear-algebra/eigendecomposition.md` and `svd.md` |
| `ml-fundamentals/regularization.md` | `math-foundations/calculus/multivariable-calculus.md` (Lagrange multipliers) and `math-foundations/probability-statistics/estimation-theory.md` (MAP connection) |
| `ml-system-design/model-serving/ab-testing.md` | `math-foundations/probability-statistics/hypothesis-testing.md` |
| `nlp/fine-tuning/rlhf-dpo.md` | `math-foundations/information-theory/entropy-kl-divergence.md` (KL penalty) |
| `deep-learning/optimization/sgd-variants.md` | `math-foundations/calculus/derivatives-gradients.md` |
| `study-plans/*.md` | Include math foundations in all study plans as prerequisite/week-1 content |

This cross-linking is a separate task and should be done **after** both the math section and the target pages have content.

---

## Dependency Graph

```
M.0 (Placeholders + Nav) ────── depends on Phase 0 (0.1, 0.3)
  │
  ├── M.1 (Linear Algebra) ──── depends on M.0 + Phase 1 (templates)
  ├── M.2 (Calculus) ─────────── depends on M.0 + Phase 1 (templates)
  ├── M.3 (Probability) ──────── depends on M.0 + Phase 1 (templates)
  └── M.4 (Information Theory) ─ depends on M.0 + Phase 1 (templates)
      │
      └── M.5 (Index Page) ───── depends on M.1–M.4

M.1–M.4 are parallelizable (can be assigned to separate agents simultaneously).
M.5 must come last (needs all content to write the overview).
Cross-linking is a follow-up task after target pages also have content.
```

---

## Estimated Scope

| Sub-Phase | Pages | Parallelizable |
|---|---|---|
| M.0 — Placeholders & Nav | 16 placeholder files + config changes | No (must be first) |
| M.1 — Linear Algebra | 4 | Yes |
| M.2 — Calculus | 3 | Yes |
| M.3 — Probability & Statistics | 5 | Yes |
| M.4 — Information Theory | 2 | Yes |
| M.5 — Section Index | 1 | No (must be last) |
| **Total** | **16 pages** | |

---

## Agent Handoff Checklist

When assigning a sub-phase to a coding agent, provide:

1. This document (for section context)
2. The main `plan.md` (for overall project context)
3. The specific sub-phase number and description from this document
4. The concept template file (`docs/_templates/concept-template.md`)
5. The contributing guide (`docs/contributing.md`)
6. The `mkdocs.yml` config file
7. Clear instruction: "Output should be a PR with only the files specified in the sub-phase"
8. Reminder: All math must use `$...$` for inline and `$$...$$` for block LaTeX (MathJax is configured)
9. Reminder: Mermaid diagrams use ` ```mermaid ` fenced code blocks
