---
title: Probability Fundamentals
tags:
  - math-foundations
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Probability Fundamentals

## TL;DR

**Probability** is just a consistent system for expressing how likely something is, using numbers between 0 (impossible) and 1 (certain). Three simple rules underpin everything: probabilities cannot be negative, something always happens (all possibilities together sum to 1), and non-overlapping events can have their probabilities added. From these three rules you can derive **Bayes' theorem** — the formula that lets you update your beliefs when new evidence arrives. Virtually every ML algorithm, from spam filters to medical diagnosis, is applying Bayes' theorem in some form.

## Foundational Intuition & Formal Theory

=== "Intuition"

    !!! tip "Think of Probability as a Consistent Betting System"
        Imagine you're placing bets on uncertain events. The axioms of probability are simply the rules that prevent a clever adversary from constructing a "Dutch book" — a series of bets that guarantees you lose money no matter what happens. Any assignment of probabilities that violates these rules is *incoherent*: you're leaving money on the table. This perspective (de Finetti's coherence theorem) shows that probability isn't just a mathematical formalism — it's the *only* consistent way to reason about uncertainty.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Probability is just a rulebook that stops you from making contradictory bets.
        The first rule bans negative chances: you can never be "−10% sure" something happens.
        The second says something always happens — the chance of *any* outcome is 100%.
        The third is the useful one: if events cannot overlap (you can't roll a 3 *and* a 5 on one die),
        the total chance that any of them occurs is simply the sum of their separate chances.
        The formula **P(∪Aᵢ) = Σ P(Aᵢ)** captures that: the chance of any one of several
        non-overlapping events equals the sum of their chances. When events *do* overlap, the simple sum
        double-counts the shared part, so the inclusion-exclusion rule **P(A ∪ B) = P(A) + P(B) −
        P(A ∩ B)** subtracts it back out once. These three rules generate every probability formula used in ML.

    ???+ eli5 "🧸 Explain Like I'm 5"
        **P(A|B) = P(A∩B) / P(B)** says: "zoom into the world where B has already happened."
        Imagine the full probability space as a big square. **A** and **B** are two overlapping regions
        inside it. **P(A∩B)** is the shared overlap — the outcomes where both **A** and **B** occur.
        **P(B)** is the total area of **B**. Conditional probability **P(A|B)** rescales: it throws
        away everything outside **B**, then asks what fraction of the remaining **B**-region is also
        inside **A**. Dividing by **P(B)** is the rescaling step that makes the conditional probability
        still sum to 1. If **B** and **A** are independent — knowing **B** tells you nothing about
        **A** — then **P(A∩B) = P(A)·P(B)**, the overlap is exactly proportional, and
        **P(A|B) = P(A)**: conditioning changes nothing.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Bayes' theorem is just two ways of writing the same overlap, set equal to each other.
        **P(A|B) = P(A∩B)/P(B)** and **P(B|A) = P(A∩B)/P(A)** both express the overlap **P(A∩B)**
        — just renormalized by different denominators. Solve both for **P(A∩B)** and equate them:
        **P(A|B)·P(B) = P(B|A)·P(A)**. Divide through by **P(B)** and you have Bayes' theorem:
        **P(A|B) = P(B|A)·P(A)/P(B)**. In ML terms: you know **P(D|θ)** (the likelihood —
        how probable the data is for a given parameter value) and **P(θ)** (the prior — your starting
        belief). Bayes gives you **P(θ|D)** (the posterior — your updated belief after seeing the data)
        by flipping the conditioning. The denominator **P(D)** is just the total probability of the
        observed data, summed over all possible **θ** — a normalizing constant that makes the posterior
        integrate to 1.

    ???+ eli5 "🧸 Explain Like I'm 5"
        **P(A) = Σᵢ P(A|Bᵢ)·P(Bᵢ)** says: figure out the overall chance of **A** by imagining all
        the different routes it can happen through. The **Bᵢ** are the possible "scenarios" — they
        cover every possibility (they partition the world) and don't overlap. For each scenario **Bᵢ**,
        ask "if I'm in scenario **Bᵢ**, how likely is **A**?" that's **P(A|Bᵢ)**. Then weight each
        answer by **P(Bᵢ)** — how likely that scenario is — and sum. In the continuous version
        **p(x) = ∫ p(x,y) dy**, the same idea applies: summing over every possible value of the
        hidden variable **y** — integrating it out — leaves just the probability of **x** alone. This
        "summing out" is called **marginalization**, and the integral appears as the denominator **P(D)**
        in Bayes' theorem. The reason Bayesian inference is hard is that this integral is usually
        intractable in high dimensions — which is why we need MCMC and variational inference.

=== "Formal"

    ### Axioms and Sample Spaces

    A **sample space** $\Omega$ is the set of all possible outcomes of a random experiment (e.g., for a die roll, $\Omega = \{1, 2, 3, 4, 5, 6\}$). An **event** $A$ is any subset of those outcomes — for example, "rolling an even number" is $A = \{2, 4, 6\}$. A **probability measure** $P$ is a function that assigns a number between 0 and 1 to each event, telling you how likely that event is. It must satisfy three rules (Kolmogorov's axioms):

    1. **Non-negativity**: $P(A) \geq 0$ — no event can have negative probability
    2. **Normalization**: $P(\Omega) = 1$ — the probability of *something* happening is 100%
    3. **Countable additivity**: For disjoint events $A_1, A_2, \ldots$ (i.e., $A_i \cap A_j = \emptyset$ for $i \neq j$, meaning the events cannot overlap):

    $$P\left(\bigcup_{i=1}^{\infty} A_i\right) = \sum_{i=1}^{\infty} P(A_i)$$

    *where $A_i$ are mutually disjoint events (no two share an outcome), $\bigcup$ denotes set union, $\sum$ sums their individual probabilities, and $P$ is the probability measure.*

    ???+ eli5 "🧸 Explain Like I'm 5"
        A piggy bank with separate labeled coin slots for quarters, dimes, and nickels:
        each slot is sealed, so coins can never be shared between slots. The total amount
        of money is simply the sum of what is in each slot — no need to worry about
        double-counting because the slots don't overlap. The formula says the same thing
        for events: if no two events share any outcomes (they are disjoint), then the
        chance that any one of them happens is just the sum of their individual chances.
        This rule is what lets you build up complex probability calculations by breaking
        an event into smaller non-overlapping pieces and adding their probabilities.

    Axiom 3 is the workhorse: the probability of a union of non-overlapping events is just the sum of their individual probabilities. Suppose events $A_1$, $A_2$, $A_3$ are disjoint with $P(A_1) = 0.2$, $P(A_2) = 0.3$, $P(A_3) = 0.1$. Then $P(A_1 \cup A_2 \cup A_3) = 0.2 + 0.3 + 0.1 = 0.6$.

    From these axioms, key properties follow immediately:

    - $P(\emptyset) = 0$
    - $P(A^c) = 1 - P(A)$ (complement rule)
    - $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ (inclusion-exclusion)
    - If $A \subseteq B$ then $P(A) \leq P(B)$ (monotonicity)

    ### Conditional Probability and Independence

    The **conditional probability** of $A$ given $B$ quantifies how observing $B$ changes your belief about $A$:

    $$P(A \mid B) = \frac{P(A \cap B)}{P(B)}, \quad P(B) > 0$$

    *where $P(A \mid B)$ is the probability of event $A$ given that $B$ has occurred, $P(A \cap B)$ is the probability that both $A$ and $B$ occur, and $P(B) > 0$ is the probability of the conditioning event (must be non-zero).*

    Read this as: the probability of $A$ given known $B$ is the overlap between $A$ and $B$, renormalized by the probability of $B$. Two events are **independent** if knowing one tells you nothing about the other:

    $$P(A \cap B) = P(A) \cdot P(B)$$

    *where $P(A \cap B)$ is the probability that both $A$ and $B$ happen at the same time. If they are independent, this equals the product of their individual probabilities.*

    ???+ eli5 "🧸 Explain Like I'm 5"
        Imagine checking tomorrow's weather forecast while peeking out the window:
        conditional probability is like the forecast changing based on what you already
        see. If you see dark clouds, the chance of rain is now much higher than it was
        before you looked. The first formula captures this — the chance of rain AND
        clouds together, divided by the chance of clouds at all, gives you the chance of
        rain *given* you see clouds. Independence is the opposite situation: looking out
        the window tells you nothing new. If the chance of a specific bird flying past
        (event A) has nothing to do with the weather (event B), then the chance of both
        happening is just their individual chances multiplied. Two events are independent
        when the world simply does not connect them — learning one never changes the
        other.

    If $P(A) = 0.3$ and $P(B) = 0.4$, independence means $P(A \cap B) = 0.12$. Equivalently, $A$ and $B$ are independent if $P(A \mid B) = P(A)$ — learning $B$ doesn't change the probability of $A$. **Conditional independence** is the same idea but restricted to a scenario: $A$ and $B$ are conditionally independent given $C$ if, once you know $C$, learning $A$ adds nothing about $B$ and vice versa. Written as $P(A \cap B \mid C) = P(A \mid C) \cdot P(B \mid C)$.

    !!! warning "Independence Does Not Imply Conditional Independence (and Vice Versa)"
        Marginal independence can be destroyed by conditioning, and conditional independence does not imply marginal independence. For example, if $X, Y$ are independent fair coin flips and $Z = X \oplus Y$ (XOR), then $X \perp\!\!\!\perp Y$ but $X \not\!\!{\perp\!\!\!\perp} Y \mid Z$.

    ### Bayes' Theorem

    **Derivation from first principles.** Starting from the definition of conditional probability:

    $$P(A \mid B) = \frac{P(A \cap B)}{P(B)} \quad \text{and} \quad P(B \mid A) = \frac{P(A \cap B)}{P(A)}$$

    *where $P(A \mid B)$ is the probability of $A$ given $B$, $P(B \mid A)$ is the reverse conditional, and $P(A \cap B)$ is their shared overlap — the same quantity expressed two ways.*

    Equating the two expressions for $P(A \cap B)$:

    $$P(A \mid B) \cdot P(B) = P(B \mid A) \cdot P(A)$$

    Solving for $P(A \mid B)$ gives Bayes' theorem — the formula that lets you reverse conditional probabilities:

    $$\boxed{P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}}$$

    *where $P(A \mid B)$ is the **posterior** (updated belief about $A$ after observing $B$), $P(B \mid A)$ is the **likelihood** (how probable $B$ is if $A$ is true), $P(A)$ is the **prior** (belief about $A$ before observing $B$), and $P(B)$ is the **evidence** (total probability of observing $B$, used to normalize).*

    ???+ eli5 "🧸 Explain Like I'm 5"
        Think of Bayes' theorem as a treasure-map trick. There are two ways to reach
        the same buried chest: start from village A and walk toward the chest, or start
        from village B and walk toward the same chest. Both paths cover the identical
        shared ground, so their overlap is the same object described twice. Cross-
        multiplying sets those two descriptions equal: P(A|B) × P(B) = P(B|A) × P(A).
        Dividing by P(B) isolates P(A|B) — now you can compute the chance of A given
        B using only the reverse conditional and the individual probabilities. This is
        how a doctor reads a test result: they know the test's accuracy for sick people
        (forward direction), and Bayes flips it into the chance the patient is sick
        given the positive test (reverse direction). The denominator P(B) normalizes
        everything so the answer stays a proper probability between 0 and 1.

    In the Bayesian context, we relabel:
    - **Prior** $P(\theta)$: belief about $\theta$ before observing data
    - **Likelihood** $P(D \mid \theta)$: probability of data given parameter
    - **Posterior** $P(\theta \mid D)$: updated belief after observing data
    - **Evidence** $P(D)$: marginal likelihood (normalizing constant)

    $$P(\theta \mid D) = \frac{P(D \mid \theta) \, P(\theta)}{P(D)}$$

    *where $\theta$ is the model parameter (or hypothesis), $D$ is the observed data, $P(\theta)$ is the **prior** distribution over parameters, $P(D \mid \theta)$ is the **likelihood** of the data under parameter $\theta$, $P(D)$ is the **marginal likelihood** (evidence), and $P(\theta \mid D)$ is the **posterior** distribution.*

    ???+ eli5 "🧸 Explain Like I'm 5"
        A doctor has a hunch about which illness you might have before running any tests
        — that hunch, based on common rates in the population, is the prior P(θ). Then
        the lab test comes back. The likelihood P(D|θ) tells them how often that test
        result appears for each possible illness. Multiply the hunch by the likelihood
        and you get a rough score for each illness. Divide by P(D) — the total chance of
        getting that test result across all illnesses — and the scores are rescaled to
        add up to 100%. That final percentage is the posterior P(θ|D): the updated
        belief after seeing the data. Each new test result can feed back in as the new
        prior, letting beliefs sharpen with every piece of evidence.

    The posterior is proportional to likelihood times prior. The denominator normalizes — it's the probability of the data averaged over all possible parameter values.

    ### Law of Total Probability and Marginalization

    If $\{B_1, B_2, \ldots, B_n\}$ is a set of scenarios that cover every possibility and don't overlap (for example, $B_1$ = "mobile user", $B_2$ = "desktop user"), then the total probability of $A$ is a weighted average over all those scenarios:

    $$P(A) = \sum_{i=1}^{n} P(A \mid B_i) \, P(B_i)$$

    For a concrete example: 60% of users are on mobile ($B_1$) with click rate 5%, 40% on desktop ($B_2$) with click rate 10%. The overall click rate is $0.6 \times 0.05 + 0.4 \times 0.10 = 0.07$.

    For continuous variables, marginalization integrates out nuisance variables:

    $$p(x) = \int p(x, y) \, dy = \int p(x \mid y) \, p(y) \, dy$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Picture a school with several classrooms, and you want the fraction of all
        students who passed an exam. Each classroom has its own pass rate and its own
        share of total students. Multiply each classroom's pass rate by its student
        share, then add everything up — that weighted average is the school-wide pass
        rate. The law of total probability does exactly this: it averages the chance of
        A across every scenario Bᵢ, weighted by how likely each scenario is. For
        continuous variables the same idea applies, but instead of a handful of
        classrooms you integrate over infinitely many tiny slices of y. The result is
        the probability of x with y completely "averaged out" — just x's own behavior
        left over. This operation, called marginalization, is also the denominator in
        Bayes' theorem, which is why it is often the hardest part to compute.

    This is the denominator in Bayes' theorem and is often the hardest quantity to compute.

    ### Joint, Marginal, and Conditional Distributions

    The **joint distribution** $P(X, Y)$ fully describes the relationship between two random variables. From it, everything else derives:

    **Marginal** (recover single-variable behavior by summing out the other variable):

    $$P(X = x) = \sum_{y} P(X = x, Y = y)$$

    **Conditional** (how one variable constrains the other — renormalize the joint):

    $$P(X = x \mid Y = y) = \frac{P(X = x, Y = y)}{P(Y = y)}$$

    **Chain rule** (break a joint probability into a chain of conditional probabilities — no independence assumptions needed):

    $$P(X_1, X_2, \ldots, X_n) = P(X_1) \prod_{i=2}^{n} P(X_i \mid X_1, \ldots, X_{i-1})$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        A restaurant menu lets you pick a starter, then a main, then a dessert. The
        joint distribution is a giant list of every possible meal combination and how
        often each gets ordered. The marginal distribution of starters alone is what you
        get by adding up all the rows for each starter, collapsing the mains and
        desserts away. The conditional distribution of mains, given the starter you
        chose, is just the joint table for your starter's row rescaled to sum to one.
        The chain rule says the chance of a specific full meal equals the chance of
        picking that starter, times the chance of picking that main given the starter,
        times the chance of picking that dessert given both earlier choices. No
        independence is assumed — you are just breaking one big joint probability into
        a sequence of smaller conditional choices. Language models use exactly this
        factorization: they predict the next word given every previous word, one step
        at a time.

    In words: the probability of all variables together equals the probability of the first, times the probability of the second given the first, times the probability of the third given the first two, and so on. For three variables: $P(X, Y, Z) = P(X) \cdot P(Y \mid X) \cdot P(Z \mid X, Y)$. This factorization is the foundation of probabilistic graphical models and language models — the probability of the next word given all previous words.

## Visual Explanation

```mermaid
graph TD
    subgraph "Kolmogorov Axioms"
        A1["Non-negativity: P(A) ≥ 0"]
        A2["Normalization: P(Ω) = 1"]
        A3["Countable Additivity"]
    end

    subgraph "Core Theorems"
        B1["Conditional Probability<br/>P(A|B) = P(A∩B) / P(B)"]
        B2["Bayes' Theorem<br/>P(θ|D) = P(D|θ)P(θ) / P(D)"]
        B3["Total Probability<br/>P(A) = Σ P(A|Bi)P(Bi)"]
        B4["Chain Rule<br/>P(X,Y) = P(X|Y)P(Y)"]
    end

    subgraph "Distributions"
        C1["Joint P(X,Y)"]
        C2["Marginal P(X) = Σ_y P(X,y)"]
        C3["Conditional P(X|Y)"]
    end

    A1 --> B1
    A2 --> B1
    A3 --> B3
    B1 --> B2
    B3 --> B2
    B1 --> B4
    C1 -->|"sum/integrate out Y"| C2
    C1 -->|"fix Y=y"| C3
    B1 --> C3

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **Kolmogorov axioms**: $P(A) \geq 0$, $P(\Omega) = 1$, $P(\bigcup_i A_i) = \sum_i P(A_i)$ for disjoint $A_i$
2. **Complement**: $P(A^c) = 1 - P(A)$
3. **Inclusion-exclusion**: $P(A \cup B) = P(A) + P(B) - P(A \cap B)$
4. **Conditional probability**: $P(A \mid B) = \frac{P(A \cap B)}{P(B)}$, where $P(B) > 0$
5. **Independence**: $P(A \cap B) = P(A) \cdot P(B) \iff A \perp\!\!\!\perp B$
6. **Bayes' theorem**: $P(\theta \mid D) = \frac{P(D \mid \theta) \, P(\theta)}{P(D)}$
7. **Law of total probability**: $P(A) = \sum_i P(A \mid B_i) \, P(B_i)$ for partition $\{B_i\}$
8. **Chain rule**: $P(X_1, \ldots, X_n) = \prod_{i=1}^n P(X_i \mid X_1, \ldots, X_{i-1})$
9. **Marginalization**: $p(x) = \int p(x, y) \, dy$ (continuous) or $P(x) = \sum_y P(x, y)$ (discrete)

## Code Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from typing import Dict, List, Tuple

def bayes_theorem_discrete(
    prior: Dict[str, float],
    likelihood: Dict[str, Dict[str, float]],
    evidence_event: str,
) -> Dict[str, float]:
    """Compute posterior P(hypothesis | evidence) using Bayes' theorem.

    Args:
        prior: P(H) for each hypothesis
        likelihood: P(E | H) for each evidence-hypothesis pair
        evidence_event: the observed evidence key

    Returns:
        Posterior distribution P(H | E) for each hypothesis
    """
    # Compute evidence P(E) via law of total probability
    evidence = sum(
        likelihood[h][evidence_event] * prior[h]
        for h in prior
    )

    # Apply Bayes' theorem
    posterior = {}
    for h in prior:
        posterior[h] = (likelihood[h][evidence_event] * prior[h]) / evidence

    return posterior

def medical_diagnosis_example():
    """Worked example: disease screening with Bayes' theorem."""
    # Disease prevalence: 1% prior
    prior = {"disease": 0.01, "healthy": 0.99}

    # Test sensitivity and specificity
    likelihood = {
        "disease": {"positive": 0.95, "negative": 0.05},   # sensitivity
        "healthy": {"positive": 0.05, "negative": 0.95},   # specificity
    }

    posterior = bayes_theorem_discrete(prior, likelihood, "positive")
    print("P(Disease | Positive Test) =", f"{posterior['disease']:.4f}")
    # ≈ 0.1610 — surprisingly low despite 95% sensitivity!
    return posterior

def visualize_bayesian_updating(
    successes: int = 7,
    failures: int = 3,
    prior_alpha: float = 1,
    prior_beta: float = 1,
) -> None:
    """Visualize sequential Bayesian updating for a coin flip.

    Uses Beta-Binomial conjugate model.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    x = np.linspace(0, 1, 1000)

    observations = []
    for i in range(successes):
        observations.append(1)
    for i in range(failures):
        observations.append(0)

    # Show 4 snapshots: prior, after 3 obs, after 7 obs, after all
    snapshots = [0, 3, 7, len(observations)]
    titles = ["Prior: Beta(1,1)", "After 3 flips", "After 7 flips",
              f"After {len(observations)} flips"]

    for idx, (ax, n_obs, title) in enumerate(zip(axes.flat, snapshots, titles)):
        alpha = prior_alpha + sum(observations[:n_obs])
        beta_param = prior_beta + n_obs - sum(observations[:n_obs])

        posterior = stats.beta(alpha, beta_param)
        ax.plot(x, posterior.pdf(x), 'b-', lw=2)
        ax.fill_between(x, posterior.pdf(x), alpha=0.3)
        ax.set_title(f"{title}: Beta({alpha},{beta_param})")
        ax.set_xlabel("θ (coin bias)")
        ax.set_ylabel("Density")
        ax.axvline(x=0.7, color='r', linestyle='--', alpha=0.5, label='true θ=0.7')
        ax.legend()

    plt.tight_layout()
    plt.savefig("bayesian_updating.png", dpi=150)
    plt.show()

def joint_marginal_conditional_demo():
    """Demonstrate joint → marginal → conditional extraction."""
    # Joint distribution P(X, Y) for two discrete variables
    # X ∈ {0, 1, 2}, Y ∈ {0, 1}
    joint = np.array([
        [0.10, 0.05],  # P(X=0, Y=0), P(X=0, Y=1)
        [0.20, 0.15],  # P(X=1, Y=0), P(X=1, Y=1)
        [0.15, 0.35],  # P(X=2, Y=0), P(X=2, Y=1)
    ])

    assert np.isclose(joint.sum(), 1.0), "Joint must sum to 1"

    # Marginal: P(X) = Σ_y P(X, y)
    marginal_x = joint.sum(axis=1)
    # Marginal: P(Y) = Σ_x P(X, y)
    marginal_y = joint.sum(axis=0)

    # Conditional: P(X | Y=1) = P(X, Y=1) / P(Y=1)
    conditional_x_given_y1 = joint[:, 1] / marginal_y[1]

    print("Joint P(X,Y):\n", joint)
    print("Marginal P(X):", marginal_x)
    print("Marginal P(Y):", marginal_y)
    print("P(X | Y=1):", conditional_x_given_y1)
    print("Sum check P(X|Y=1):", conditional_x_given_y1.sum())

    return joint, marginal_x, marginal_y, conditional_x_given_y1

if __name__ == "__main__":
    medical_diagnosis_example()
    visualize_bayesian_updating()
    joint_marginal_conditional_demo()
```

## Interview Angle

!!! info "What Interviewers Look For"
    - **Derive Bayes' theorem from the definition of conditional probability** — this is a gate question. You should be able to do it in 30 seconds.
    - **Intuitive explanation of posterior updating**: "How does observing data change our beliefs?" Walk through a concrete example (medical test, spam filter).
    - **Law of total probability**: When and why do you need it? Explain marginalization as "averaging out" the conditioning variable.
    - **Independence vs conditional independence**: Give a real-world example where marginal independence breaks upon conditioning (e.g., Simpson's paradox).
    - **Joint distributions**: How do you go from joint → marginal → conditional? What information is lost at each step?

## Common Follow-Up Questions

!!! question "Q1: If two events A and B are independent, are they conditionally independent given C?"
    Not necessarily. Example: let $X, Y$ be independent fair coin flips, and $Z = X \text{ AND } Y$. Then $P(X=1, Y=1) = 0.25 = P(X=1)P(Y=1)$, so $X \perp\!\!\!\perp Y$. But conditioning on $Z=1$ forces $X=1$ and $Y=1$, so $P(X=1 \mid Z=1) = 1 \neq P(X=1 \mid Y=1, Z=1)$. The converse also fails.

!!! question "Q2: Why is P(D) = ∫ P(D|θ)P(θ)dθ so hard to compute in practice?"
    The integral is over the full parameter space, which is often high-dimensional. For complex models, there's no closed form, and naive Monte Carlo is exponentially expensive in the dimension. This motivates MCMC (Markov Chain Monte Carlo), variational inference, and Laplace approximations — all covered in the Bayesian inference page.

!!! question "Q3: What's the difference between P(A|B) and P(B|A)? Why do people confuse them?"
    $P(A|B)$ is the probability of $A$ given that $B$ is known to be true; $P(B|A)$ is the reverse. People confuse them because they don't commute — $P(A|B) \neq P(B|A)$ in general. The **prosecutor's fallacy** is a famous example: confusing $P(\text{evidence} \mid \text{innocent})$ with $P(\text{innocent} \mid \text{evidence})$.

!!! question "Q4: When does the chain rule simplify to a product of independent terms?"
    When $X_1, \ldots, X_n$ are mutually independent, $P(X_1, \ldots, X_n) = \prod_i P(X_i)$. In graphical models, conditional independence assumptions (encoded in the graph structure) determine which terms simplify.

## Common Mistakes & Misconceptions

!!! warning "Common Pitfalls"
    - **Confusing $P(A|B)$ with $P(B|A)$**: This is the transposed conditional fallacy. Bayes' theorem exists precisely because these differ.
    - **Assuming independence from intuition**: Two uncorrelated variables are not necessarily independent (uncorrelation $\not\Rightarrow$ independence for non-Gaussian distributions).
    - **Ignoring base rates**: The medical diagnosis example shows that a 95% accurate test can still give a low posterior probability of disease when the prior is 1%.
    - **Treating $p$-values as $P(H_0 \mid \text{data})$**: A $p$-value is $P(\text{data} \mid H_0)$, not $P(H_0 \mid \text{data})$. This is the frequentist/Bayesian distinction.
    - **Confusing marginal and conditional independence**: In Bayesian networks, $X \perp\!\!\!\perp Y \mid Z$ does not imply $X \perp\!\!\!\perp Y$ (and vice versa).

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"probability-fundamentals","label":"Probability Fundamentals","url":"./"},"next":[{"id":"distributions","label":"Distributions","url":"distributions.md"},{"id":"bayesian-inference","label":"Bayesian Inference","url":"bayesian-inference.md"},{"id":"probability-puzzles","label":"Probability Puzzles","url":"probability-puzzles.md"}],"related":[{"id":"probabilistic-foundations","label":"Probabilistic Foundations","url":"../../ml-fundamentals/probabilistic-foundations.md","desc":"Rigorous treatment from ML perspective"},{"id":"estimation-theory","label":"Estimation Theory","url":"estimation-theory.md","desc":"MLE and MAP estimation"},{"id":"hypothesis-testing","label":"Hypothesis Testing","url":"hypothesis-testing.md","desc":"p-values and confidence intervals"}]}'></div>

## References

1. Kolmogorov, A.N. (1933). *Foundations of the Theory of Probability*. Chelsea Publishing.
2. Jaynes, E.T. (2003). *Probability Theory: The Logic of Science*. Cambridge University Press.
3. Bishop, C.M. (2006). *Pattern Recognition and Machine Learning*, Chapter 1–2. Springer.
4. Blitzstein, J.K. & Hwang, J. (2014). *Introduction to Probability*. CRC Press.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Derive Bayes&#39; theorem from the definition of conditional probability. Which equation is correct?", "options": ["P(A|B) = P(A) × P(B)", "P(A|B) = P(A∩B) / P(B) = P(B|A)P(A) / P(B)", "P(A|B) = P(B|A) × P(B) / P(A)", "P(A|B) = P(A) + P(B) - P(A∩B)"], "correct": 1, "explanation": "Starting from P(A|B) = P(A∩B)/P(B) and P(B|A) = P(A∩B)/P(A), equating the two expressions for P(A∩B) gives P(A|B) = P(B|A)P(A)/P(B). In Bayesian terms: posterior = likelihood × prior / evidence. This is a gate interview question you should derive in 30 seconds."}, {"question": "If X and Y are independent random variables, and Z = X AND Y, are X and Y conditionally independent given Z?", "options": ["Yes, independence always implies conditional independence", "No — conditioning on Z can destroy marginal independence", "It depends on the distribution of X and Y", "Only if X and Y are Gaussian"], "correct": 1, "explanation": "Marginal independence does not imply conditional independence (and vice versa). If X, Y are independent coin flips and Z = X AND Y, then conditioning on Z=1 forces both X=1 and Y=1, making them perfectly dependent. This is why independence ≠ conditional independence in graphical models."}, {"question": "What is the law of total probability used for in Bayes&#39; theorem?", "options": ["It computes the prior distribution", "It computes the evidence (marginal likelihood) P(D) by averaging over all parameter values", "It normalizes the posterior to sum to 1", "It determines the likelihood function"], "correct": 1, "explanation": "The evidence P(D) = ∫ P(D|θ)P(θ)dθ is computed via the law of total probability, marginalizing over all possible parameter values. This integral is the denominator in Bayes&#39; theorem and is typically the hardest quantity to compute, motivating MCMC and variational inference."}, {"question": "What is the chain rule for joint probabilities, and why is it foundational for probabilistic graphical models?", "options": ["P(X,Y) = P(X) + P(Y)", "P(X₁,...,Xₙ) = P(X₁) ∏ᵢ₌₂ⁿ P(Xᵢ | X₁,...,Xᵢ₋₁)", "P(X₁,...,Xₙ) = ∏ᵢ P(Xᵢ)", "P(X,Y) = P(X|Y)P(Y|X)"], "correct": 1, "explanation": "The chain rule decomposes any high-dimensional joint distribution into a product of conditional probabilities. No independence assumptions are needed — it&#39;s always valid. In probabilistic graphical models, conditional independence assumptions (encoded in graph structure) determine which conditioning sets can be simplified."}]'></div>

<div class="flashcard-deck" data-deck-id="probability-fundamentals" data-cards='[
  {"front": "Derive Bayes theorem from the definition of conditional probability.", "back": "P(A|B) = P(A and B) / P(B) and P(B|A) = P(A and B) / P(A). Equating gives P(A|B) = P(B|A) P(A) / P(B): posterior = likelihood * prior / evidence."},
  {"front": "If X and Y are independent, are they conditionally independent given Z = X AND Y?", "back": "No. Marginal independence does not imply conditional independence. Conditioning on Z=1 forces both X=1 and Y=1, making them perfectly dependent."},
  {"front": "What is the law of total probability used for in Bayes theorem?", "back": "It computes the evidence P(D) = integral of P(D|theta) P(theta) dtheta by marginalizing over all parameter values, which is the denominator in Bayes theorem."},
  {"front": "What is the chain rule for joint probabilities and why does it matter for graphical models?", "back": "P(X_1,...,X_n) = P(X_1) * product_{i=2}^n P(X_i | X_1,...,X_{i-1}). It decomposes any high-dimensional joint distribution into conditional probabilities."},
  {"front": "What is the difference between frequentist and Bayesian interpretations of probability?", "back": "Frequentist probability is the long-run frequency of events. Bayesian probability represents a degree of belief that can be updated with data via Bayes theorem."},
  {"front": "What is conditional independence and how is it denoted?", "back": "X and Y are conditionally independent given Z if P(X,Y|Z) = P(X|Z) * P(Y|Z). Denoted as X _|_ Y | Z. This is the core assumption in graphical models."}
]'></div>
