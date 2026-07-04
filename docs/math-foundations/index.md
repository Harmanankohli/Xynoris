---
title: Math Foundations
tags:
  - math-foundations
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Math Foundations

## TL;DR

This section covers the mathematical prerequisites for ML: linear algebra, calculus, probability & statistics, and information theory. Whether you're learning these topics for the first time or brushing up for interviews, this section gives you the intuition, formalism, and interview-ready understanding you need.

## How Much Math Do You Actually Need?

The honest answer depends on the role you're targeting:

| Role | Math Level Needed | Focus Areas |
|------|-------------------|-------------|
| **MLE / Applied ML** | Solid working knowledge | Gradients, loss functions, basic probability, evaluation metrics |
| **Senior MLE (L5+)** | Strong foundations | Matrix calculus, optimization theory, statistical testing, information theory |
| **Research Scientist** | Deep mathematical fluency | Proofs, derivations, measure-theoretic probability, advanced linear algebra |
| **ML at a startup** | Practical intuition | When things break, knowing *why* — not necessarily proving *why it works* |

!!! tip "The 80/20 Rule"
    For most ML interviews, 80% of the math questions come from 20% of the material: gradients and chain rule, eigendecomposition and PCA, Bayes' theorem and MLE/MAP, and cross-entropy loss. Start with those.

## Self-Assessment: Can You Skip This Section?

Try these quick checks. If you can answer 6+ confidently, you may only need targeted review:

1. **What is the geometric interpretation of an eigenvector?**
   → [Eigendecomposition](linear-algebra/eigendecomposition.md)

2. **Why do we use cross-entropy instead of MSE for classification?**
   → [Entropy & KL Divergence](information-theory/entropy-kl-divergence.md)

3. **Derive the gradient of $f(x) = \|Ax - b\|^2$ with respect to $x$.**
   → [Matrix Calculus](linear-algebra/matrix-calculus.md)

4. **What's the difference between MLE and MAP? How does MAP relate to regularization?**
   → [Estimation Theory](probability-statistics/estimation-theory.md)

5. **Why is reverse-mode autodiff preferred over forward-mode for neural networks?**
   → [Computational Graphs](calculus/computational-graphs.md)

6. **What does a p-value of 0.03 actually mean? What doesn't it mean?**
   → [Hypothesis Testing](probability-statistics/hypothesis-testing.md)

7. **Why is KL divergence asymmetric, and when does that matter?**
   → [Entropy & KL Divergence](information-theory/entropy-kl-divergence.md)

8. **Derive the ELBO for variational inference.**
   → [Information-Theoretic ML](information-theory/information-theoretic-ml.md)

## Roadmap

```mermaid
graph TD
    LA[Linear Algebra] --> C[Calculus]
    LA --> PS["Probability & Statistics"]
    C --> PS
    PS --> IT[Information Theory]
    LA -->|PCA, SVD| ML[ML Fundamentals]
    C -->|Backprop, Optimization| DL[Deep Learning]
    PS -->|Bayesian methods, A/B testing| MLSD[ML System Design]
    IT -->|Loss functions, VAEs| DL
    IT -->|KL penalty| NLP[NLP / RLHF]

    style LA fill:#e8d5f5,stroke:#7b1fa2
    style C fill:#d5e8f5,stroke:#1565c0
    style PS fill:#d5f5e3,stroke:#2e7d32
    style IT fill:#fff3d5,stroke:#f57f17
```

## Subsections

### [:material-vector-line: Linear Algebra](linear-algebra/vectors-matrices.md)

The language of data. Vectors, matrices, eigenvalues, SVD, and matrix calculus. Every neural network forward pass is a sequence of matrix multiplications. Every PCA projection is an eigendecomposition.

**Key takeaway:** If you understand eigendecomposition and SVD, you understand dimensionality reduction, PCA, and the geometry of high-dimensional data.

**Pages:**

- [Vectors & Matrices](linear-algebra/vectors-matrices.md) — Vector spaces, norms, positive definite matrices
- [Eigendecomposition](linear-algebra/eigendecomposition.md) — Eigenvalues, spectral theorem, PCA connection
- [Singular Value Decomposition](linear-algebra/svd.md) — SVD, low-rank approximation, recommender systems
- [Matrix Calculus](linear-algebra/matrix-calculus.md) — Jacobians, Hessians, backpropagation math

---

### [:material-chart-tangent: Calculus](calculus/derivatives-gradients.md)

The engine of optimization. Gradients tell us which direction to move. The chain rule lets us propagate errors backward through deep networks. Convexity tells us whether we can find global optima.

**Key takeaway:** The chain rule is the mathematical foundation of backpropagation. If you understand computational graphs, you understand how PyTorch and TensorFlow compute gradients.

**Pages:**

- [Derivatives & Gradients](calculus/derivatives-gradients.md) — Partial derivatives, chain rule, directional derivatives
- [Multivariable Calculus](calculus/multivariable-calculus.md) — Taylor expansion, Lagrange multipliers, convexity
- [Computational Graphs](calculus/computational-graphs.md) — Autodiff, forward/reverse mode, autograd internals

---

### [:material-dice-multiple: Probability & Statistics](probability-statistics/probability-fundamentals.md)

The mathematics of uncertainty. Probability gives us the language to reason about noisy data. Statistics gives us tools to make decisions under uncertainty. Bayesian inference gives us a framework for updating beliefs.

**Key takeaway:** MLE with L2 regularization is identical to MAP estimation with a Gaussian prior. This single insight connects optimization, probability, and regularization.

**Pages:**

- [Probability Fundamentals](probability-statistics/probability-fundamentals.md) — Axioms, Bayes' theorem, conditional probability
- [Distributions](probability-statistics/distributions.md) — Gaussian, Bernoulli, exponential family, CLT
- [Estimation Theory](probability-statistics/estimation-theory.md) — MLE, MAP, bias-variance, Fisher information
- [Hypothesis Testing](probability-statistics/hypothesis-testing.md) — p-values, confidence intervals, A/B testing
- [Bayesian Inference](probability-statistics/bayesian-inference.md) — Conjugate priors, MCMC, variational inference

---

### [:material-information: Information Theory](information-theory/entropy-kl-divergence.md)

The mathematics of information. Entropy measures uncertainty. KL divergence measures how one distribution differs from another. Cross-entropy is the most common loss function in deep learning — and now you'll know *why*.

**Key takeaway:** Cross-entropy loss is KL divergence between the true distribution and your model's predictions, plus a constant. Minimizing cross-entropy = minimizing KL divergence.

**Pages:**

- [Entropy & KL Divergence](information-theory/entropy-kl-divergence.md) — Shannon entropy, KL divergence, mutual information
- [Information-Theoretic ML](information-theory/information-theoretic-ml.md) — ELBO, InfoNCE, information bottleneck

## Math for Interviews vs. Math for the Job

| | Interviews | On the Job |
|---|---|---|
| **Depth** | Derivations, proofs, "walk me through" | Intuition + knowing which tool to use |
| **Format** | Whiteboard, 15-30 min per question | Docs, papers, Stack Overflow, colleagues |
| **Focus** | Can you derive it from scratch? | Can you apply it correctly and debug when it breaks? |
| **Common** | "Derive the gradient of softmax" | "Why is my loss NaN?" → log-sum-exp trick |

!!! info "Interview Tip"
    Interviewers don't just want the *answer* — they want to see your *reasoning process*. Practice explaining your thinking out loud, not just writing equations. Start with intuition, then formalize.

## Recommended Reading Order

1. **Linear Algebra** — foundation for everything else
2. **Calculus** — needed for optimization and backprop
3. **Probability & Statistics** — needed for loss functions, evaluation, and Bayesian methods
4. **Information Theory** — connects probability to loss functions and modern ML

Within each subsection, pages are ordered from foundational to advanced. Skip ahead if you're comfortable with the prerequisites.

## Connections to Other Sections

| Math Topic | Connects To |
|------------|-------------|
| Eigendecomposition & SVD | [Dimensionality Reduction](../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md) |
| Matrix Calculus | [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md) |
| Gradients & Chain Rule | [SGD Variants](../deep-learning/optimization/sgd-variants.md) |
| Lagrange Multipliers | [Regularization](../ml-fundamentals/regularization.md) |
| MLE & MAP | [Probabilistic Foundations](../ml-fundamentals/probabilistic-foundations.md) |
| Hypothesis Testing | [A/B Testing](../ml-system-design/model-serving/ab-testing.md) |
| KL Divergence | [Loss Functions](../deep-learning/neural-network-basics/loss-functions.md), [RLHF/DPO](../nlp/fine-tuning/rlhf-dpo.md) |
| ELBO & Variational Inference | [Autoencoders & VAEs](../deep-learning/architectures/autoencoders-vaes.md) |
| Information Theory | [Evaluation Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md) |
