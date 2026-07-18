---
title: "Multivariable Calculus"
tags:
  - math-foundations
  - calculus
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Multivariable Calculus

## TL;DR

Single-variable calculus studies functions like "how does revenue change as price changes?" Multivariable calculus does the same for functions with many inputs — like "how does the loss change as we adjust all million weights simultaneously?" The key concepts: **gradient** tells you the direction of steepest increase in a multi-dimensional landscape. **Taylor expansion** lets you approximate any complex function near a point with a simple polynomial — the foundation of why gradient descent works. **Convexity** is a property that means there is only one valley in the landscape (guaranteed to find the best answer); most neural network problems are NOT convex, meaning there are many local valleys and getting stuck is possible.

## Foundational Intuition & Formal Theory

=== "Intuition"

    !!! tip "The Topographic Map Analogy"
        A loss surface is like a mountain range. The **gradient field** assigns an arrow (slope direction) to every point on the map. **Level sets** are contour lines connecting points of equal elevation. When you Taylor-expand around your current position, you are fitting a simple bowl (quadratic) to the local terrain. **Convexity** means the entire mountain range is shaped like one big bowl — no matter where you start, you will roll to the bottom. **Lagrange multipliers** are like saying: "I must stay on this road while finding the lowest point" — the constraint forces you to search along a subset of the terrain.

    ???+ eli5 "🧸 Explain Like I'm 5"
        A level set is a contour line on a map: every spot on it sits at the same height **c**, and
        **ℒ_c** is the collection of all coordinates **x** whose height **f(x)** equals that number.
        The gradient **∇f(x)** is the compass arrow at **x** pointing straight uphill — and the key
        fact is that this arrow is always at a right angle to the contour, like the shortest step off
        a sidewalk into the grass. So when you walk *against* the gradient (gradient descent), you
        cut across the contour lines head-on instead of strolling along the hillside; you head
        straight for the valley and waste no steps.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The first-order Taylor expansion says: at your current location, pretend the landscape is a
        tilted flat ramp that exactly matches the slope under your feet. Your current height is the
        starting value; the slope (gradient) tells you which direction is uphill and how steep; and
        multiplying the slope by the step you take gives you the predicted height change. This
        approximation is only accurate for tiny steps — the further you move, the more the real
        curved terrain departs from the flat ramp. Gradient descent exploits this ramp: step in the
        downhill direction by a small amount, then re-measure the slope at the new location and
        repeat. Each iteration you are working with a fresh flat-ramp approximation at the new point.

    ???+ eli5 "🧸 Explain Like I'm 5"
        **f(x) ≈ f(x₀) + ∇f(x₀)ᵀΔx + ½ΔxᵀH(x₀)Δx** (where **Δx = x − x₀**) swaps the flat
        ramp for a curved bowl by adding a quadratic correction term. The Hessian **H** is an
        **n×n** table of mixed second derivatives: each entry **Hᵢⱼ = ∂²f/∂xᵢ∂xⱼ** records how the
        slope in direction **i** steepens as you move in direction **j**. If **Hᵢᵢ** is large, the
        ground curves sharply in that dimension; near zero means nearly flat. The term **½ΔxᵀHΔx**
        bends the ramp upward in directions of positive curvature. Newton's method reads the bowl
        exactly and jumps straight to the bottom in one step: **x ← x − H⁻¹∇f(x)**. But computing
        and inverting **H** costs **O(n²)** memory and **O(n³)** time — completely infeasible when
        **n** is millions of parameters.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Lagrange multipliers answer "find the lowest point on the map, but you must stay on a
        specific path." **f(x)** is the elevation and **g(x) = 0** is the path. At the lowest
        allowed point, the steepest downhill arrow **∇f** must point straight *into* the path,
        never along it — because if it pointed along the path you could walk further and drop
        lower. That "into the path" condition is **∇f = λ∇g**: **∇f** is just a rescaled copy of
        **∇g**, the arrow perpendicular to the path. The scalar **λ** (lambda) is the exchange
        rate — how much elevation shifts per unit of path tightness. The Lagrangian **ℒ = f + λg**
        folds both the goal and the path rule into one formula; solving **∇ℒ = 0** then finds the
        constrained lowest point automatically.

    ???+ eli5 "🧸 Explain Like I'm 5"
        KKT conditions extend Lagrange multipliers to paths with a "do not cross" fence —
        inequality constraints **g(x) ≤ 0**. There are now two cases: you are pressed against the
        fence (**g = 0**, the constraint is active) and it pushes back with force **μ > 0**, or
        you stand safely away (**g < 0**) and feel no push (**μ = 0**). The extra rule
        **μ · g(x) = 0** — complementary slackness — captures this neatly: if the fence pushes
        (**μ > 0**) you must be touching it (**g = 0**); if you're not touching it (**g < 0**) it
        can't be pushing (**μ = 0**). It's like a wall that only exerts force when you lean on it.

    ???+ eli5 "🧸 Explain Like I'm 5"
        **min_w L(w) + (λ/2)‖w‖₂²** adds a squared-size tax to the usual loss. The **L(w)** term
        cares about fitting the data; the **(λ/2)‖w‖₂²** term cares about keeping the weights small
        — **‖w‖₂² = Σ wᵢ²** is the sum of all squared weights. The knob **λ** controls the tradeoff:
        at **λ = 0** there is no tax and weights can grow freely; increase **λ** and even modest
        weights get penalised, pulling them toward zero. The gradient of the penalty term is simply
        **λw**, so the gradient update gets a shrinkage term: **w ← w − η(∇L(w) + λw)** — Ridge
        regression in disguise. Because the tax is proportional to **wᵢ²**, a weight of 10 pays 100×
        the tax of a weight of 1, pushing the optimizer to spread the fit across many small weights
        rather than let any single large weight dominate.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The penalty form **min_w L(w) + (λ/2)‖w‖₂²** and the constrained form **min_w L(w) s.t.
        ‖w‖₂² ≤ t** are two sides of the same coin. The penalty form imposes a cost per unit of
        **‖w‖₂²** with rate **λ**; the constrained form sets a hard cap **t** on total weight size.
        They give the same optimal **w** because every budget **t** has a matching tax rate **λ** via
        the KKT multiplier **μ** — the correspondence is **μ = λ/2**, where **μ** is the shadow price
        of tightening the budget by one unit. Geometrically: the loss contours are ellipses and the
        constraint is a sphere **‖w‖₂² = t**; the optimum is where a loss contour just kisses the
        sphere. Shrinking **t** (or raising **λ**) forces that touch point closer to the origin,
        shrinking all weights proportionally.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Convexity means the function is a single simple bowl — no hidden dips inside dips. The
        equation says it plainly: take any two points, draw the straight line between them, and
        that line never dips below the bowl. A non-convex function is a mountain range with many
        hollows, where the line between two peaks plunges into a valley in between. Why care? If
        your loss is convex (MSE, logistic regression), gradient descent is *guaranteed* to reach
        the lowest point no matter where you start. If it's non-convex (deep networks), you might
        settle in a shallow local hollow that isn't the true global bottom.

=== "Formal"

    ### Gradient Fields and Level Sets

    For a function $f$ that takes $n$ inputs and returns one number, the gradient field assigns the gradient vector $\nabla f(\mathbf{x})$ to every point $\mathbf{x}$. The **level set** at level $c$ is the set of all points where $f$ equals exactly $c$ — like the contour lines on a topographic map:

    $$
    \mathcal{L}_c = \{\mathbf{x} \mid f(\mathbf{x}) = c\}
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Picture a recipe where "tastiness" depends on how much sugar and salt you use. A
        level set is the full list of every (sugar, salt) combination that produces exactly
        the same tastiness score — say, a score of 7 out of 10. Some combos have more sugar
        and less salt; others do the reverse; all of them taste equally "7." The curly-brace
        notation just means "collect every ingredient combination that hits this exact score."
        In machine learning the "ingredients" are the model's weights and the score is the
        loss — a level set at loss = 0.3 is every set of weights that produces that exact
        error, forming a curved line (or surface) through all the possible weight settings.

    A key result: $\nabla f(\mathbf{x})$ is always **perpendicular** to the level set at $\mathbf{x}$ — it points straight uphill, not along the contour. This means gradient descent (moving opposite to the gradient) heads directly toward the valley without sliding along the contours.

    ### Taylor Series Expansion

    **First-order Taylor expansion** around $\mathbf{x}_0$ — the best linear approximation to $f$ near $\mathbf{x}_0$:

    $$
    f(\mathbf{x}) \approx f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)^\top (\mathbf{x} - \mathbf{x}_0)
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Glance at your car's speedometer: it reads 60 km/h. You can now predict where you
        will be in the next five seconds without knowing anything else — just multiply speed
        by time. That is the first-order Taylor formula in a car: your current position is
        the starting value, your current speed is the slope (gradient), and your step is the
        short time interval. The prediction is great for tiny steps but drifts off for long
        ones because the car might speed up or slow down. In the same way, gradient descent
        takes tiny steps using only the local slope, then checks the speedometer again at the
        new location — never trusting the reading for too long.

    This is a tangent hyperplane — a linear approximation. Gradient descent uses this: stepping to $\mathbf{x}_0 - \eta \nabla f(\mathbf{x}_0)$ minimizes the linear approximation.

    **Second-order Taylor expansion** around $\mathbf{x}_0$ — adds curvature via the Hessian for a better fit:

    $$
    f(\mathbf{x}) \approx f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)^\top (\mathbf{x} - \mathbf{x}_0) + \frac{1}{2}(\mathbf{x} - \mathbf{x}_0)^\top H(\mathbf{x}_0) (\mathbf{x} - \mathbf{x}_0)
    $$

    where $H(\mathbf{x}_0)$ is the **Hessian matrix**:

    $$
    H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}
    $$

    The Hessian captures the local curvature. Newton's method minimizes this quadratic approximation directly, giving the update:

    $$
    \mathbf{x} \leftarrow \mathbf{x} - H^{-1} \nabla f(\mathbf{x})
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Attach a spring to a wall, then stretch or compress it by some amount and let go.
        The spring doesn't just use today's speed to decide where to snap back — it uses both
        speed and how stiff the spring is (how sharply it curves). The second-order formula
        adds that stiffness term: the first two parts are the same speedometer reading as
        before, and the extra bit bends the prediction into a curve rather than a straight
        line. The table of stiffnesses (one for every pair of knobs you might turn) is the
        Hessian — it records "how much more slope do you gain per unit of movement in each
        direction?" Newton's method reads that stiffness table and jumps all the way to the
        spring's resting point in one step, instead of taking many tiny hops. The catch: for
        a million-knob machine, reading and inverting that table is impossibly expensive.

    Gradient descent and Newton represent the two extremes of a spectrum — first-order vs. second-order optimization, each with different trade-offs.

    ### Connection to Optimization

    | Method | Taylor Order Used | Update Rule |
    |--------|-------------------|-------------|
    | Gradient Descent | 1st | $\mathbf{x} - \eta \nabla f$ |
    | Newton's Method | 2nd | $\mathbf{x} - H^{-1} \nabla f$ |
    | Quasi-Newton (BFGS) | 2nd (approx) | $\mathbf{x} - B_k^{-1} \nabla f$ (BFGS updates $B_k \approx H$) |

    First-order methods are cheap per step ($O(n)$) but may need many steps. Second-order methods converge faster near the minimum but cost $O(n^2)$ per step for the Hessian and $O(n^3)$ for inversion — prohibitive for deep learning.

    ### Lagrange Multipliers and Constrained Optimization

    To minimize $f(\mathbf{x})$ while staying on the surface $g(\mathbf{x}) = 0$, the key condition at the optimum is that the gradient of $f$ and the gradient of $g$ must point in the same direction — parallel. If they weren't parallel, you could move along the constraint surface and still improve $f$:

    $$
    \nabla f(\mathbf{x}) = \lambda \nabla g(\mathbf{x}), \qquad g(\mathbf{x}) = 0
    $$

    The scalar $\lambda$ is the **Lagrange multiplier** — it tells you how the optimal value of $f$ changes if you loosen the constraint slightly. A large $|\lambda|$ means the constraint is very binding.

    **Lagrangian formulation** — combine objective and constraint into one function:

    $$
    \mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda \, g(\mathbf{x})
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        You're picking apples in an orchard, trying to find the sweetest one. But there is
        a rule: you can only reach apples within arm's length of a specific stone wall (that
        is the constraint). The first formula says that at the sweetest reachable apple, the
        direction toward even-sweeter apples must point straight into the wall — not along
        it. If the "get-sweeter" arrow pointed along the wall, you could slide sideways and
        find a sweeter apple while still touching the wall. The second formula (the Lagrangian)
        bundles the sweetness goal and the wall rule into one score: maximize sweetness, but
        subtract a penalty whenever you are off the wall. The mystery number out front (the
        multiplier) measures how much sweeter the best apple would be if you could stretch
        your arm just a little farther.

    Setting $\nabla_{\mathbf{x}} \mathcal{L} = 0$ gives the optimality condition; setting $\nabla_{\lambda} \mathcal{L} = 0$ gives $g(\mathbf{x}) = 0$ (the constraint). Solving these two equations together finds the constrained optimum.

    **Inequality constraints** ($g(\mathbf{x}) \leq 0$, meaning "stay within a region") lead to the **KKT conditions**:

    $$
    \nabla f + \mu \nabla g = 0, \qquad \mu \geq 0, \qquad g(\mathbf{x}) \leq 0, \qquad \mu \, g(\mathbf{x}) = 0
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Swipe a credit card on a shopping trip: you can spend freely while your balance is
        below the limit, and the card feels no friction at all (no push from the bank). But
        the instant you hit the limit, the card starts resisting every extra dollar. The four
        conditions in the formula say the same thing. The first says the goal-arrow and the
        limit-arrow must cancel out (you are balanced at the edge). The second says the
        limit can only push back, never pull you toward more spending. The third says you
        never go over the limit. The fourth — the neat trick — says the card can only resist
        when you are exactly at the limit: if you have headroom left, resistance is zero; if
        resistance is positive, you are exactly at the limit. Both can't be non-zero together.

    The last condition ($\mu g = 0$) is **complementary slackness** — a two-case rule: either the constraint is active (you're right on the boundary: $g = 0$) and the multiplier pushes back ($\mu > 0$), or the constraint is inactive (you're inside the region: $g < 0$) and it exerts no force ($\mu = 0$). You can't be both inside the region and have the constraint pushing on you.

    ### L2 Regularization as Constrained Optimization

    **Penalty form** (what we usually optimize):

    $$
    \min_{\mathbf{w}} \; L(\mathbf{w}) + \frac{\lambda}{2} \|\mathbf{w}\|_2^2
    $$

    **Equivalent constrained form:**

    $$
    \min_{\mathbf{w}} \; L(\mathbf{w}) \quad \text{subject to} \quad \|\mathbf{w}\|_2^2 \leq t
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        These two equations are two ways to say the same thing, like two different library
        rules that lead to the same borrowing behavior. The first rule is a fine: you can
        borrow as many books as you like, but you pay a fee for each extra one, so naturally
        you stop borrowing once the fee outweighs the benefit. The second rule is a hard cap:
        you may have at most a certain number of books checked out at once, full stop. It
        turns out that for every fine rate (first rule), there is exactly one book-limit
        (second rule) that makes you check out the same number of books — and vice versa.
        That is the equivalence: one free parameter (the fine rate or the budget) controls
        the same trade-off, just described from different angles.

    **Proof of equivalence.** For the constrained problem, form the Lagrangian:

    $$
    \mathcal{L}(\mathbf{w}, \mu) = L(\mathbf{w}) + \mu(\|\mathbf{w}\|_2^2 - t)
    $$

    KKT conditions give $\nabla L(\mathbf{w}) + 2\mu \mathbf{w} = 0$, meaning at the optimal point, the gradient of the loss is proportional to $\mathbf{w}$ itself:

    $$
    \nabla L(\mathbf{w}) = -2\mu \mathbf{w}
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Imagine balancing a household budget: total spending (the loss) plus a charge for
        going over your savings limit. The first formula writes both concerns as a single
        bill — how much you spent plus a fee times how far you exceed the savings cap. The
        second formula is the "balanced checkbook" condition: at the best spending plan,
        the pressure pushing you to spend more (to reduce loss) exactly equals the pressure
        pushing you to spend less (to avoid the fee). Neither force wins — they cancel out.
        The mystery number out front converts between "how much the fee squeezes" and "how
        far the weights are from zero," and comparing this to the direct fine form reveals
        they are identical — two descriptions of the same balance point.

    The multiplier $\mu \geq 0$ plays the role of regularization strength. Comparing this with the gradient of the penalized objective $\nabla L(\mathbf{w}) + \lambda \mathbf{w} = 0$ reveals the mapping: $\mu = \lambda/2$. For every penalty parameter $\lambda > 0$, there is a corresponding budget $t$ that gives the exact same solution.

    **Geometric picture**: The unconstrained minimum of $L$ lies somewhere in weight space. The constraint $\|\mathbf{w}\|^2 \leq t$ is a sphere of radius $\sqrt{t}$ centered at the origin. The constrained optimum is the point where a loss contour just touches the sphere. Shrink $t$ (or raise $\lambda$) and the touch point moves closer to the origin — stronger regularization, smaller weights.

    ### Convexity

    A function $f$ is **convex** if the straight line segment connecting any two points on its graph never dips below the graph. Formally, for any two points $\mathbf{x}$, $\mathbf{y}$ and any blend $\alpha \in [0,1]$:

    $$
    f(\alpha \mathbf{x} + (1-\alpha)\mathbf{y}) \leq \alpha f(\mathbf{x}) + (1-\alpha) f(\mathbf{y})
    $$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Stretch a rubber band between two pegs hammered into a curved surface. A convex
        surface is one where the rubber band never sinks into the material — the surface
        always stays at or below the taut band. If the surface ever bulges up through the
        rubber band, there is a hidden hump and the function is non-convex. The formula
        just writes this in numbers: pick any two points (left and right pegs), mix them
        together with blending weights adding to one (that blend is the left side), and
        check whether the surface at that mix is at most the same blend of the two peg
        heights (the right side). If this holds for every possible pair of pegs, the whole
        surface is a single clean hollow — one guaranteed lowest point that gradient descent
        will always find no matter where it starts.

    The left side is the function value at a point between $\mathbf{x}$ and $\mathbf{y}$; the right side is the value on the straight line between the two function values. "Convex" means the function always sits at or below that line — no hidden dips.

    **Why it matters:**

    - Every local minimum of a convex function is also the **global minimum** — gradient descent can't get stuck.
    - Strictly convex functions have exactly **one** global minimum.
    - Gradient descent on a convex function is guaranteed to converge to the optimum (with an appropriate step size).

    **Checking convexity:**

    1. **Hessian test**: $f$ is convex if and only if the Hessian matrix $H(\mathbf{x})$ is positive semidefinite (all eigenvalues $\geq 0$) at every point.
    2. **Composition rules**: Convex composed with a linear function stays convex. Sum of convex functions is convex.
    3. **Common examples**: MSE loss, logistic loss, and all regularization penalties are convex. Deep network losses are not.

    **Important ML examples:**

    | Function | Convex? |
    |----------|---------|
    | MSE: $\frac{1}{n}\|X\mathbf{w} - \mathbf{y}\|^2$ | Yes (quadratic in $\mathbf{w}$) |
    | Cross-entropy (logistic loss) | Yes |
    | Neural network loss | **No** (non-convex due to composition) |
    | L1/L2 regularization penalty | Yes |
    | Hinge loss | Yes |

## Visual Explanation

```mermaid
flowchart TD
    subgraph Convex["Convex Function"]
        C1["f(αx + (1-α)y) ≤ αf(x) + (1-α)f(y)"]
        C2["Every local min = global min"]
        C3["Gradient descent converges"]
        C1 --> C2 --> C3
    end

    subgraph NonConvex["Non-Convex Function"]
        N1["Multiple local minima"]
        N2["Saddle points exist"]
        N3["Initialization matters"]
        N1 --> N2 --> N3
    end

    subgraph Constrained["Constrained Optimization"]
        CO1["min f(x) s.t. g(x) = 0"]
        CO2["Lagrangian: L = f + λg"]
        CO3["KKT: ∇f = -λ∇g"]
        CO1 --> CO2 --> CO3
    end

    Convex -->|"ML: logistic regression,<br>linear SVM"| Easy["Tractably solvable"]
    NonConvex -->|"ML: deep networks"| Hard["Local search,<br>good init needed"]
    Constrained -->|"L2 reg, SVM margin"| Regularized["Equivalent to<br>penalty form"]

    style Convex fill:#e8f5e9,stroke:#43a047
    style NonConvex fill:#fce4ec,stroke:#e53935
    style Constrained fill:#e3f2fd,stroke:#1e88e5

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

1. **First-order Taylor**: $f(\mathbf{x}) \approx f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)^\top (\mathbf{x} - \mathbf{x}_0)$ — linear approximation.

2. **Second-order Taylor**: $f(\mathbf{x}) \approx f(\mathbf{x}_0) + \nabla f^\top \Delta\mathbf{x} + \frac{1}{2}\Delta\mathbf{x}^\top H \Delta\mathbf{x}$ — quadratic approximation, where $\Delta\mathbf{x} = \mathbf{x} - \mathbf{x}_0$.

3. **Hessian**: $H_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$ — symmetric matrix of second derivatives ($H_{ij} = H_{ji}$ by Clairaut's theorem).

4. **Newton update**: $\mathbf{x} \leftarrow \mathbf{x} - H^{-1}\nabla f$ — minimizes the local quadratic model.

5. **Lagrange condition**: $\nabla f = \lambda \nabla g$ with $g(\mathbf{x}) = 0$ — gradients parallel at constrained optimum.

6. **KKT conditions**: $\nabla f + \mu \nabla g = 0$, $\mu \geq 0$, $g \leq 0$, $\mu g = 0$ — necessary conditions for inequality-constrained optimality.

7. **Convexity (Hessian)**: $f$ is convex $\iff H(\mathbf{x}) \succeq 0 \; \forall \mathbf{x}$ — non-negative curvature everywhere.

8. **Convexity (definition)**: $f(\alpha\mathbf{x} + (1-\alpha)\mathbf{y}) \leq \alpha f(\mathbf{x}) + (1-\alpha)f(\mathbf{y})$ — chord above graph.

## Code Implementation

### Gradient and Hessian Computation

```python
import numpy as np
from numpy.linalg import norm

def gradient(f, x, eps=1e-5):
    """Numerical gradient via central differences."""
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_plus = x.copy(); x_plus[i] += eps
        x_minus = x.copy(); x_minus[i] -= eps
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * eps)
    return grad

def hessian(f, x, eps=1e-5):
    """Numerical Hessian via central differences."""
    n = len(x)
    H = np.zeros((n, n))
    f0 = f(x)
    for i in range(n):
        for j in range(n):
            x_pp = x.copy(); x_pp[i] += eps; x_pp[j] += eps
            x_pm = x.copy(); x_pm[i] += eps; x_pm[j] -= eps
            x_mp = x.copy(); x_mp[i] -= eps; x_mp[j] += eps
            x_mm = x.copy(); x_mm[i] -= eps; x_mm[j] -= eps
            H[i, j] = (f(x_pp) - f(x_pm) - f(x_mp) + f(x_mm)) / (4 * eps**2)
    return H
```

### Lagrange Multiplier Solver

```python
from scipy.optimize import minimize

def lagrange_solve(f, g, x0):
    """
    Solve min f(x) s.t. g(x) = 0 using scipy.
    Returns optimal x, optimal lambda estimate, and fun value.
    """
    constraints = {'type': 'eq', 'fun': lambda x: g(x)}
    result = minimize(f, x0, constraints=constraints, method='SLSQP')

    # Recover Lagrange multiplier: at optimum, ∇f = -λ∇g
    gf = gradient(f, result.x)
    gg = gradient(g, result.x)
    # λ ≈ -∇f·∇g / ||∇g||² (projection)
    lam = -np.dot(gf, gg) / (norm(gg)**2 + 1e-12)

    return result.x, lam, result.fun

# Example: min x² + y² s.t. x + y = 1
# Solution: x = y = 0.5, λ = -1
f = lambda x: x[0]**2 + x[1]**2
g = lambda x: x[0] + x[1] - 1
x_opt, lam_opt, val = lagrange_solve(f, g, np.array([0.0, 0.0]))
print(f"x* = {x_opt}, λ* = {lam_opt:.4f}, f(x*) = {val:.4f}")
```

### Convexity Checker

```python
def is_convex(f, domain_points):
    """Check convexity numerically: test midpoint inequality."""
    for _ in range(1000):
        i, j = np.random.choice(len(domain_points), 2, replace=False)
        x, y = domain_points[i], domain_points[j]
        alpha = np.random.uniform(0, 1)
        midpoint_val = f(alpha * x + (1 - alpha) * y)
        chord_val = alpha * f(x) + (1 - alpha) * f(y)
        if midpoint_val > chord_val + 1e-8:
            return False
    return True

def is_convex_hessian(f, test_points):
    """Check convexity: Hessian must be PSD everywhere."""
    for x in test_points:
        H = hessian(f, x)
        eigenvalues = np.linalg.eigvalsh(H)
        if np.any(eigenvalues < -1e-8):
            return False
    return True
```

### Second-Order Taylor Approximation

```python
def taylor_second_order(f, x0, x):
    """Evaluate 2nd-order Taylor approximation of f around x0 at point x."""
    f0 = f(x0)
    grad = gradient(f, x0)
    H = hessian(f, x0)
    dx = x - x0
    return f0 + grad @ dx + 0.5 * dx @ H @ dx
```

## Interview Angle

!!! info "What Interviewers Ask"
    - **"Prove L2 regularization is equivalent to constrained optimization with a norm ball."** — Set up the Lagrangian, apply KKT conditions, show $\mu$ maps to $\lambda/2$, explain the geometric picture (contour touching the ball).
    - **"Why is convexity important in machine learning?"** — Because every local minimum is global, gradient-based methods converge to the optimum, and you can certify solution quality. Most ML losses are convex in the last layer parameters but non-convex in deep network weights.
    - **"What does the Hessian tell you about a critical point?"** — Eigenvalue signs: all positive → local min, all negative → local max, mixed → saddle. Condition number $\kappa(H) = \lambda_{\max}/\lambda_{\min}$ determines convergence rate of gradient descent.
    - **"Explain Newton's method and why we don't use it for deep learning."** — Minimizes the local quadratic model. Needs Hessian ($O(n^2)$ storage) and solve ($O(n^3)$). For millions of parameters, infeasible. Quasi-Newton (L-BFGS) approximates.

## Common Follow-Up Questions

**Q: What is the difference between convex and strictly convex?**

A: A convex function satisfies $f(\alpha x + (1-\alpha)y) \leq \alpha f(x) + (1-\alpha)f(y)$. Strict convexity replaces $\leq$ with $<$ for $\alpha \in (0,1)$ and $x \neq y$. Strictly convex functions have at most one minimum; convex functions may have a flat region of minima (e.g., $f(x) = |x|$ near zero).

**Q: Why does the Lagrange multiplier have economic interpretation as a shadow price?**

A: The multiplier $\lambda$ tells you how much the optimal value of $f$ would improve if you relaxed the constraint by one unit: $\lambda = \frac{d f^*}{d t}$ where $t$ is the constraint bound. In ML, this connects to how much the loss would decrease if you allowed slightly larger weights.

**Q: When does strong duality hold?**

A: For convex problems with Slater's condition (strict feasibility exists: $\exists \mathbf{x}$ with $g(\mathbf{x}) < 0$ for all inequality constraints), strong duality holds — the primal and dual optimal values are equal. This is why the penalty/constrained equivalence works for L2 regularization on convex losses.

**Q: Why do deep learning losses have so many saddle points?**

A: In high dimensions, critical points where the Hessian has both positive and negative eigenvalues (saddles) vastly outnumber true local minima. The Hessian at a saddle always has a descent direction (along the negative-curvature eigenvector), so they are escapeable — unlike in low dimensions where getting "stuck" is more common.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Confusing "convex function" with "convex optimization."** A convex optimization problem minimizes a convex function over a convex set. The *loss surface of a neural network* is non-convex, even though individual components (ReLU, softmax cross-entropy) are convex functions of their inputs.
    - **Assuming the Hessian is always invertible.** If $H$ is singular (zero eigenvalue), Newton's method breaks down. Use damped Newton ($H + \epsilon I$) or trust-region methods.
    - **Forgetting Slater's condition for strong duality.** Without strict feasibility, the duality gap may be nonzero, and the Lagrange multiplier solution may not equal the penalty solution.
    - **Thinking L2 regularization always shrinks weights equally.** The shrinkage is proportional to each weight's contribution to the loss — weights that barely affect the loss shrink more, because $\nabla L$ is small relative to $\lambda w$.

## Connections

- **[Derivatives & Gradients](./derivatives-gradients.md)** — Multivariable calculus builds directly on gradient computation; you need partial derivatives before you can form the Hessian.
- **[Regularization](../../ml-fundamentals/regularization.md)** — L2, L1, and Elastic Net regularization all have constrained optimization formulations analyzed via Lagrange multipliers.
- **[Estimation Theory](../probability-statistics/estimation-theory.md)** — MAP estimation with Gaussian prior is exactly L2-regularized MLE; the Lagrange multiplier corresponds to the prior precision.
- **[SGD Variants](../../deep-learning/optimization/sgd-variants.md)** — Second-order methods (Newton, L-BFGS) use Hessian information; natural gradient uses the Fisher information matrix as a curvature-aware metric.

## References

- Boyd & Vandenberghe. *Convex Optimization*, Chapters 4-5 (Convexity and Duality).
- Goodfellow, Bengio, Courville. *Deep Learning*, Chapter 4 (Numerical Computation) and Chapter 8 (Optimization).
- Nocedal & Wright. *Numerical Optimization*, Chapter 2 (Fundamentals of Unconstrained Optimization) and Chapter 12 (Constrained Optimization).

## Where to go next

- Continue your journey with [Computational Graphs](./computational-graphs.md)
- Explore [Derivatives & Gradients](./derivatives-gradients.md)
- See [Constrained Optimization & Regularization](../../ml-fundamentals/regularization.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the Hessian matrix tell you about a critical point in a loss function?", "options": ["The learning rate to use", "The direction of steepest ascent", "The curvature: all positive eigenvalues means local min, all negative means max, mixed means saddle", "The number of training epochs needed"], "correct": 2, "explanation": "The Hessian captures second-order curvature information. Its eigenvalue signs classify critical points: all positive = local minimum (convex bowl), all negative = local maximum, mixed signs = saddle point. This is critical for understanding optimization landscapes in deep learning."}, {"question": "Why is L2 regularization equivalent to constrained optimization with a norm ball?", "options": ["They use different algorithms but reach the same answer", "Setting up the Lagrangian and applying KKT conditions shows the penalty coefficient maps to the Lagrange multiplier mu = lambda/2", "L2 regularization is an approximation of constrained optimization", "They are not equivalent in general"], "correct": 1, "explanation": "The Lagrangian of the constrained problem gives nabla L(w) = -2 mu w at optimality. For every lambda > 0 in the penalty form, there exists a constraint bound t such that the constrained problem has the same solution. Geometrically, the unconstrained minimum touches the norm ball contour."}, {"question": "Why can&#39;t we use Newton&#39;s method for deep learning optimization?", "options": ["Newton&#39;s method only works for convex functions", "Newton&#39;s method requires computing and inverting the Hessian, which costs O(n^2) storage and O(n^3) time — prohibitive for millions of parameters", "Newton&#39;s method does not converge for neural network losses", "Newton&#39;s method requires labeled validation data"], "correct": 1, "explanation": "Newton&#39;s method uses the update x = x - H^{-1} nabla f, requiring the Hessian (O(n^2) storage) and its inverse (O(n^3) computation). For deep learning with millions of parameters, this is infeasible. Quasi-Newton methods (L-BFGS) approximate the Hessian, and first-order methods (SGD, Adam) remain the workhorses."}, {"question": "What is the difference between convex and strictly convex functions?", "options": ["There is no difference", "Strictly convex requires f(ax + (1-a)y) < af(x) + (1-a)f(y) for a in (0,1) and x != y, guaranteeing at most one minimum", "Strictly convex functions have no minima", "Convex functions are always differentiable"], "correct": 1, "explanation": "Strict convexity replaces less-than-or-equal with strict less-than for interior points and distinct arguments. Strictly convex functions have at most one minimum (it&#39;s unique if it exists), while convex functions may have flat regions of minima. Example: f(x) = |x| is convex but not strictly convex (flat at minimum)."}]'>
</div>

<div class="flashcard-deck" data-deck-id="multivariable-calculus" data-cards='[
  {"front": "What does the Hessian matrix tell you about a critical point?", "back": "All positive Hessian eigenvalues means a local minimum. All negative means a local maximum. Mixed signs means a saddle point."},
  {"front": "Why is L2 regularization equivalent to constrained optimization with a norm ball?", "back": "The Lagrangian of the constrained problem maps the penalty coefficient lambda to the Lagrange multiplier mu via KKT conditions."},
  {"front": "Why can not we use Newton method for deep learning optimization?", "back": "Newton method requires computing and inverting the Hessian, costing O(n^2) storage and O(n^3) time, prohibitive for millions of parameters."},
  {"front": "What is the connection between the Hessian and the curvature of the loss surface?", "back": "The Hessian eigenvalues represent the curvature along each eigen-direction. Large positive curvature means the loss changes rapidly in that direction."},
  {"front": "What is a saddle point and why is it common in high-dimensional optimization?", "back": "A saddle point has both positive and negative Hessian eigenvalues. In high dimensions, saddle points are far more common than local minima since random Hessians often have mixed eigenvalue signs."},
  {"front": "Describe the bias-variance tradeoff for optimization algorithms.", "back": "First-order methods (SGD) have high variance but low per-iteration cost. Second-order methods (Newton) have low variance but high per-iteration cost. Adaptive methods balance both."}
]'></div>
