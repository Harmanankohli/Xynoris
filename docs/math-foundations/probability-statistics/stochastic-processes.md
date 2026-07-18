---
title: "Stochastic Processes"
tags:
  - probability-statistics
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Stochastic Processes

## TL;DR

A stochastic process is any system that evolves over time with randomness — like tomorrow's weather, a stock price, or a game character exploring a maze. The key simplifying assumption used almost everywhere in ML is the **Markov property**: the next state depends only on where you are right now, not how you got here. This is like a frog jumping between lily pads — where it lands next depends on which pad it's on, not its entire history of jumps. **Reinforcement learning** is built on this: an agent sees its current situation, takes an action, and moves to a new situation. The goal is to find a strategy (called a policy) that leads to the most reward over time.

## Intuition

A stochastic process is a story told by dice rolls. At each step, a die is rolled to determine what happens next. Tomorrow's weather depends on today's weather (Markov property), but not on the weather from last week.

A Markov chain is a frog hopping between lily pads. Where the frog lands next depends only on the current pad, not how it got there. The set of lily pads is the state space; the hopping probabilities are the transition matrix.

A random walk is a particularly simple frog: it can only hop to adjacent pads. In 1D, that's a step left or right with equal probability. Over time, the frog's position spreads out like a bell curve — that's the central limit theorem in action.

```mermaid
graph LR
    subgraph "Stochastic Process Types"
        A["Markov Chain:<br/>P(X_{t+1} | X_t, X_{t-1}, ...) = P(X_{t+1} | X_t)"]
        B["Random Walk:<br/>X_{t+1} = X_t + ε_t"]
        C["MDP:<br/>P(S_{t+1}, R_t | S_t, A_t)"]
    end
    subgraph "RL Connection"
        D["State = Markov chain node"]
        E["Policy = transition probabilities<br/>under agent control"]
        F["Return = cumulative discounted reward"]
    end
    A --> D
    B --> D
    C --> E
    C --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Markov Chains

A Markov chain is a sequence of random variables $X_0, X_1, X_2, \dots$ satisfying the Markov property:

$$P(X_{t+1} = s' \mid X_t = s, X_{t-1}, \dots, X_0) = P(X_{t+1} = s' \mid X_t = s)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a person with a very specific kind of memory loss: they remember exactly
    where they are right now but have completely forgotten how they got there. Every
    time they decide where to go next, only the current location matters — last week's
    route is irrelevant. The formula says the same thing: the probability of landing
    in state s' at time t+1 is the same whether you condition on just today's state
    X_t or on every state all the way back to the beginning X_0. The left side (all
    history) and the right side (just today) give the same answer. This forgetting
    property is what makes Markov chains mathematically tractable.

The future is independent of the past given the present. The chain is defined by:
- State space $\mathcal{S}$ (discrete or continuous)
- Transition matrix $\mathbf{P}$ where $P_{ss'} = P(X_{t+1} = s' \mid X_t = s)$
- Initial distribution $\pi_0$ over states

| Symbol | Meaning |
|---|---|
| $X_t$ | state at time $t$ |
| $\mathcal{S}$ | set of all possible states |
| $P_{ss'}$ | probability of moving from $s$ to $s'$ |
| $\pi_t$ | distribution over states at time $t$ |

**Mini-example:** Two-state weather: Sunny (S) → Rainy (R) with $P = [[0.9, 0.1], [0.5, 0.5]]$. If today is Sunny, $P(\text{Sunny tomorrow}) = 0.9$, $P(\text{Rainy tomorrow}) = 0.1$. After 10 steps, the distribution converges to the stationary distribution: $\pi = [0.833, 0.167]$.

???+ eli5 "🧸 Explain Like I'm 5"
    You're playing a board game where your next move only depends on which square you're on right now — not the roll that got you here. That's the Markov property: the game forgets the past. Markov chains answer: if you start on Square A and play forever, what fraction of time do you spend on each square? In weather terms: if it's sunny today, the chance of rain tomorrow is just based on today — no need to check last week's forecast.

### Stationary Distribution

A distribution $\pi$ is **stationary** if $\pi = \pi \mathbf{P}$. Once the chain reaches $\pi$, it stays there.

For irreducible (all states communicate) and aperiodic (no deterministic cycles) chains, $\pi$ is unique and the chain converges to it from any starting distribution. The **mixing time** is how many steps this takes.

The stationary distribution satisfies the **detailed balance** condition (for reversible chains):

$$\pi_s P_{ss'} = \pi_{s'} P_{s's}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a river ecosystem where water flows between two lakes. Detailed balance
    says the flow from Lake A to Lake B must exactly equal the flow from Lake B back
    to Lake A — what drains in one direction must be replaced in the other. In a
    Markov chain: the long-run fraction of time spent in state s (π_s) times the
    chance of jumping to s' equals the fraction in s' times the chance of jumping
    back to s. When this holds in both directions simultaneously, the chain is in
    perfect equilibrium. MCMC samplers like Metropolis-Hastings are engineered to
    satisfy detailed balance with respect to a target distribution — that way, running
    the chain long enough produces samples from exactly the distribution you want.

This is the principle behind MCMC — design a chain whose stationary distribution is your target.

### Random Walks

A random walk in $\mathbb{R}^d$:

$$X_{t+1} = X_t + \epsilon_t, \quad \epsilon_t \sim \mathcal{N}(0, \Sigma)$$

???+ eli5 "🧸 Explain Like I'm 5"
    A person leaves their house and takes random steps left or right, each step drawn
    from a bell-shaped distribution with zero average (ε_t ~ N(0, Σ)). The next
    position is the current position plus a random nudge. Because steps average to
    zero, they don't drift anywhere in expectation. But each step adds a bit of
    unpredictability, so the uncertainty about their position grows over time —
    specifically, the spread of possible positions grows as the square root of the
    number of steps taken. In 1D and 2D the person eventually wanders back to the
    starting point no matter what; in 3D and higher dimensions they may drift away
    forever. This simple process underlies diffusion models in generative AI, where
    noise is added step by step and then reversed.

or on a graph: from node $i$, move to a random neighbor with equal probability.

Key properties:
- **Unbiased:** $E[X_t] = X_0$ (for symmetric step distributions)
- **Variance grows linearly:** $\text{Var}[X_t] = t \cdot \Sigma$
- **Diffusion scaling:** in 1D, position after $t$ steps ≈ $\mathcal{N}(0, t \cdot \sigma^2)$
- **Recurrence vs. transience:** in 1D and 2D, simple random walks return to the origin infinitely often (recurrent). In 3D+, they eventually leave forever (transient).

This is the Pólya's random walk constant: a drunk man will find his way home (recurrent in 2D), but a drunk bird may never return (transient in 3D).

### Markov Decision Processes (MDPs)

An MDP extends Markov chains with actions and rewards, formalizing RL:

- State space $\mathcal{S}$
- Action space $\mathcal{A}$
- Transition function $P(s' \mid s, a)$ — next state depends on current state and action
- Reward function $R(s, a, s')$ — immediate reward
- Discount factor $\gamma \in [0, 1]$

The agent's behavior is a **policy** $\pi(a \mid s)$. The goal: maximize expected cumulative discounted reward:

$$G_t = \sum_{k=0}^\infty \gamma^k R_{t+k+1}$$

The **value function** $V^\pi(s) = \mathbb{E}_\pi[G_t \mid S_t = s]$ satisfies the Bellman equation:

$$V^\pi(s) = \sum_a \pi(a \mid s) \sum_{s', r} P(s', r \mid s, a) [r + \gamma V^\pi(s')]$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a savings account where every dollar you earn today is worth a little less
    than a dollar earned yesterday (γ is the discount rate). G_t is the total value
    of all future earnings starting from moment t — near earnings count nearly full,
    distant earnings are discounted heavily. The Bellman equation says something even
    cleverer: the total expected value of being in state s equals the immediate reward
    you expect right now, plus γ times the expected value of wherever you end up next.
    This is a self-referential definition — the value of where you are now is defined
    in terms of where you could be next. Solving it for all states simultaneously is
    the core task of reinforcement learning, and every algorithm (Q-learning, actor-
    critic, TD-learning) is a different way to approximate that solution.

This is the core equation of RL — every value-based RL algorithm (Q-learning, DQN, etc.) is an approximate way to solve this.

### Markov Chains in RL: The Environment

The RL environment is a Markov chain conditioned on actions:

$$P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots) = P(s_{t+1} \mid s_t, a_t)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine you're playing a video game and the only thing your robot helper can see is
    a single frozen screenshot — one frame, no motion. From that one frame, it can't tell
    if you're running fast or standing still, so it will make terrible decisions. Now
    imagine instead giving it the last four frames stacked together: suddenly it can see
    direction and speed. Those four frames together form a proper Markov state — they
    contain everything needed to predict what happens next. The formula says exactly this:
    once you know the current state s_t AND the action you just took a_t, you don't need
    any older states or older actions to know where you'll land next. The right choice of
    what counts as "current state" is therefore crucial — pack in too little and the
    Markov property breaks; pack in too much and the problem becomes needlessly huge.
    Getting this design right is one of the first engineering decisions in any RL project.

The Markov property in RL means the state must capture everything relevant about the past — this is the **Markov state** assumption. If the state only includes the current frame of a video game (not past frames), it's not Markovian because velocity information is lost. This is why RL often stacks frames.

### Gaussian Processes (GPs)

A Gaussian process is a distribution over functions where any finite set of function values has a multivariate Gaussian distribution:

$$f(x) \sim \mathcal{GP}(m(x), k(x, x'))$$

???+ eli5 "🧸 Explain Like I'm 5"
    Most predictions give you one answer — "tomorrow's temperature is 22°C." A Gaussian
    process gives you a whole family of plausible answers shaped like smooth curves. Think
    of a weather app that shows not just one forecast line but a shaded band: narrow where
    it's confident, wide where it's unsure. The mean function m(x) is the centre line —
    your best guess at every point. The kernel k(x, x') measures how similar two nearby
    points are expected to be — a large kernel value means "if the temperature at noon is
    high, the temperature at 1pm is probably high too." Smoothness, wigglyness, and how
    far apart two points can be before they stop influencing each other are all encoded
    in the kernel's shape. When you observe a few actual measurements, the band squeezes
    tight around those points and stays wide elsewhere — that's Bayesian updating happening
    over an entire function at once, not just over a single number.

Defined by a mean function $m(x)$ and a covariance kernel $k(x, x')$ (e.g., RBF kernel: $k(x, x') = \sigma^2 \exp(-\|x - x'\|^2 / 2\ell^2)$).

GPs are used in Bayesian optimization and as priors over functions. The kernel encodes our assumptions about smoothness, periodicity, and length scales.

### Poisson Process

A Poisson process models events occurring randomly in time:
- Events are independent
- Rate $\lambda$ (expected events per unit time)
- Number of events in interval $[0, t] \sim \text{Poisson}(\lambda t)$
- Inter-arrival times are exponential: $P(\text{wait} > t) = e^{-\lambda t}$

Used in modeling queueing systems, web traffic, and neural spike trains.

## Key Equations

1. **Markov Property** — the future depends only on the present:

$$P(X_{t+1} \mid X_t, X_{t-1}, \dots, X_0) = P(X_{t+1} \mid X_t)$$

   This is the defining assumption that makes Markov chains tractable — the complete history is irrelevant beyond the current state.

2. **Stationary Distribution** — the long-run equilibrium of a Markov chain:

$$\pi = \pi \mathbf{P}, \quad \sum_{s \in \mathcal{S}} \pi_s = 1, \quad \pi_s \geq 0$$

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a busy office building with six floors and an elevator whose riders choose
    floors somewhat randomly. On a slow Tuesday, you notice the elevator is empty on floor
    one almost never, always full on floor three. That pattern — how often each floor gets
    visited in the long run — is the stationary distribution. Equation 1 says the same
    thing in math: the next visit counts for each floor equal the current visit counts
    (π times P = π). Nothing changes floor to floor because the system has settled. The
    extra conditions — all probabilities sum to one, none are negative — just make sure
    the distribution is a legal probability. In practice this means: run a Markov chain
    long enough and where you find it is essentially a random draw from π, regardless of
    where you started. This property is what makes Markov chain Monte Carlo (MCMC)
    sampling work — you design a chain whose stationary distribution is the thing you
    want to sample from.

   The stationary distribution is the left eigenvector of $\mathbf{P}$ corresponding to eigenvalue 1. For irreducible aperiodic chains, it's unique and reached from any start.

3. **Bellman Equation** — the recursive value relationship at the heart of RL:

$$V^\pi(s) = \sum_a \pi(a \mid s) \sum_{s', r} P(s', r \mid s, a) [r + \gamma V^\pi(s')]$$

   The value of a state equals the expected immediate reward plus the discounted expected value of the next state, averaged over the policy and environment dynamics.

4. **Random Walk Variance** — the spread of a random walk grows with time:

$$\text{Var}[X_t] = t \cdot \sigma^2 \quad \text{(for i.i.d. steps with variance $\sigma^2$)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Go back to that Bellman equation from key equation 3. Each state has a score, and
    that score is defined by what comes next, which has its own score, and so on — like a
    chain of linked dominoes where each one's height is determined by the next one's
    height plus a bonus. Solving it means finding a self-consistent set of scores for
    every single state at the same time. Now for the random walk: imagine dropping ink
    into a glass of still water. The ink blob starts as a tiny dot and slowly spreads
    outward. After t seconds the blob's area is proportional to t — not to t squared.
    That's what Var equals t times σ² is saying: the spread grows linearly in time, so
    the radius (standard deviation) grows as the square root of t. A walk of 100 steps
    spreads only 10 times as far as a single step, not 100 times. This square-root
    slowdown is the hallmark of diffusion, and it appears again in diffusion models for
    image generation — noise is added and removed along this same spreading curve.

   The standard deviation grows as $\sqrt{t}$, not $t$. This is the diffusion scaling — a random walk goes nowhere in expectation but spreads out over time.

## Code Implementation

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import linalg

# --- Markov Chain Simulation ---
P = np.array([[0.9, 0.1],   # Sunny -> Sunny, Rainy
              [0.5, 0.5]])  # Rainy -> Sunny, Rainy
states = ['Sunny', 'Rainy']

def simulate_markov(P, n_steps=100, start=0):
    chain = np.zeros(n_steps, dtype=int)
    chain[0] = start
    for t in range(1, n_steps):
        chain[t] = np.random.choice(len(P), p=P[chain[t-1]])
    return chain

chain = simulate_markov(P, 1000, start=0)
sunny_fraction = np.mean(chain == 0)
print(f"Fraction of sunny days: {sunny_fraction:.3f} (stationary: 0.833)")

# --- Stationary Distribution via Eigenvector ---
eigvals, eigvecs = linalg.eig(P.T)
stationary = np.real(eigvecs[:, 0])
stationary = stationary / stationary.sum()
print(f"Stationary distribution: {stationary}")

# --- Detailed Balance Check ---
def check_detailed_balance(P, pi):
    n = len(P)
    for i in range(n):
        for j in range(n):
            lhs = pi[i] * P[i, j]
            rhs = pi[j] * P[j, i]
            if abs(lhs - rhs) > 1e-10:
                return False
    return True

print(f"Detailed balance holds: {check_detailed_balance(P, stationary)}")

# --- Random Walk ---
def random_walk_1d(n_steps=1000, p=0.5):
    steps = np.where(np.random.rand(n_steps) < p, 1, -1)
    position = np.cumsum(steps)
    return np.concatenate([[0], position])

# Multiple walks to see variance growth
n_walks = 1000
n_steps = 500
walks = np.array([random_walk_1d(n_steps) for _ in range(n_walks)])
mean_pos = walks.mean(axis=0)
var_pos = walks.var(axis=0)

print(f"Final mean position: {mean_pos[-1]:.3f} (expected ~0)")
print(f"Final variance: {var_pos[-1]:.3f} (expected ~{n_steps})")

# --- Random Walk on Graph ---
# Simple line graph: nodes 0-1-2-3-4
graph_adj = np.array([[0, 1, 0, 0, 0],
                       [1, 0, 1, 0, 0],
                       [0, 1, 0, 1, 0],
                       [0, 0, 1, 0, 1],
                       [0, 0, 0, 1, 0]])

def graph_random_walk(adj, start=2, n_steps=100):
    n = adj.shape[0]
    current = start
    positions = [current]
    for _ in range(n_steps):
        neighbors = np.where(adj[current] > 0)[0]
        current = np.random.choice(neighbors)
        positions.append(current)
    return positions

pos = graph_random_walk(graph_adj, start=2, n_steps=50)
print(f"Graph walk first 10 positions: {pos[:10]}")

# --- MDP Simulation (Simple Grid World) ---
class GridMDP:
    """3x3 grid, agent starts at (0,0), goal at (2,2)."""
    def __init__(self, gamma=0.9):
        self.states = [(r, c) for r in range(3) for c in range(3)]
        self.actions = ['up', 'down', 'left', 'right']
        self.gamma = gamma
        self.goal = (2, 2)

    def step(self, state, action):
        if state == self.goal:
            return state, 0, True  # Stay at goal

        r, c = state
        if action == 'up': r = max(0, r - 1)
        elif action == 'down': r = min(2, r + 1)
        elif action == 'left': c = max(0, c - 1)
        elif action == 'right': c = min(2, c + 1)

        new_state = (r, c)
        reward = 1 if new_state == self.goal else -0.1
        return new_state, reward, new_state == self.goal

# Value iteration for optimal policy
def value_iteration(env, theta=1e-6, max_iter=1000):
    V = {s: 0.0 for s in env.states}
    for _ in range(max_iter):
        delta = 0
        for s in env.states:
            if s == env.goal:
                continue
            v = V[s]
            V[s] = max(
                sum(env.gamma * V[env.step(s, a)[0]])
                for a in env.actions
            )
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    return V

env = GridMDP(gamma=0.9)
V = value_iteration(env)
print(f"Value at start (0,0): {V[(0,0)]:.4f}")
print(f"Value at goal (2,2): {V[(2,2)]:.4f}")

# --- Markov Chain with Absorbing States (Gamblers Ruin) ---
def gamblers_ruin(start=5, goal=10, p=0.5, max_steps=10000):
    """Simple random walk with absorbing barriers at 0 and goal."""
    position = start
    steps = [position]
    for _ in range(max_steps):
        if position == 0 or position == goal:
            break
        step = 1 if np.random.rand() < p else -1
        position += step
        steps.append(position)
    return steps, position == goal

gamble_result, won = gamblers_ruin(start=5, goal=10, p=0.5)
print(f"Gambler won: {won}, steps: {len(gamble_result)}")

# --- Gaussian Process (Simple 1D) ---
def rbf_kernel(x1, x2, length_scale=1.0, variance=1.0):
    sqdist = (x1[:, None] - x2[None, :])**2
    return variance * np.exp(-0.5 * sqdist / length_scale**2)

def sample_gp(x, kernel, n_samples=5):
    K = kernel(x, x)
    L = np.linalg.cholesky(K + 1e-8 * np.eye(len(x)))
    samples = L @ np.random.randn(len(x), n_samples)
    return samples

x_test = np.linspace(-5, 5, 100)
gp_samples = sample_gp(x_test, rbf_kernel, n_samples=3)
print(f"GP samples shape: {gp_samples.shape}")
```

## Interview Angle

!!! info "What Interviewers Want"
    - **Markov property:** "Your RL agent's state is a single frame of Atari. Is it Markovian?" No — velocity is invisible in one frame. Stack the last 4 frames to make the state approximately Markovian (position + velocity).
    - **Bellman equation:** "Derive the Bellman expectation equation." Start from $V^\pi(s) = E[G_t | S_t = s]$, expand $G_t = R_{t+1} + \gamma G_{t+1}$, use law of total expectation, marginalize over policy and dynamics.
    - **Mixing time:** "How fast does this Markov chain converge to stationarity?" Governed by the second largest eigenvalue: $\lambda_2$. Smaller $|\lambda_2|$ means faster mixing. MCMC tuning aims to minimize $|\lambda_2|$.

**Common question phrasings:**

- "What is the Markov property and why does it matter for reinforcement learning?"
- "Explain the Bellman equation and how it relates to dynamic programming."
- "What is the difference between a Markov chain and a Markov decision process?"

## Common Follow-Up Questions

- **Q: What is the difference between a Markov chain and a Hidden Markov Model (HMM)?**
  A: In a Markov chain, the state is observed. In an HMM, the state is hidden and only emissions (observations) are seen. The transition matrix governs hidden state dynamics; the emission matrix governs observations given states. HMMs are used in speech recognition, POS tagging, and genomic sequence analysis.

- **Q: How does the discount factor $\gamma$ affect learning in RL?**
  A: $\gamma = 0$ makes the agent myopic (only cares about immediate reward). $\gamma \to 1$ makes the agent far-sighted but slows convergence because returns have higher variance. In practice, $\gamma \approx 0.95\text{–}0.99$. The effective horizon is $1/(1-\gamma)$.

- **Q: What is the difference between a stationary distribution and a limiting distribution?**
  A: Stationary distribution $\pi$ satisfies $\pi = \pi P$. It's a fixed point. The limiting distribution is $\lim_{t \to \infty} \pi_0 P^t$ — if the chain is aperiodic, this equals $\pi$ regardless of $\pi_0$. Periodic chains reach a cycle in the limit.

- **Q: How does the Markov property connect to the concept of state in RL?**
  A: The state must summarize all relevant history. A Markovian state satisfies $P(S_{t+1} \mid S_t, A_t) = P(S_{t+1} \mid S_t, A_t, \text{all past states})$. This means the state includes everything needed to predict the future. Function approximation in RL (e.g., DQN with function approximators) tries to learn Markovian state representations.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Assuming all chains converge to a unique stationary distribution. Periodic chains (e.g., deterministic 2-state cycle) never converge to a single distribution — they oscillate. Irreducible aperiodic chains do.
    - **Mistake:** Confusing the Markov property (future independent of past given present) with independence (future and present are unrelated). Markov chains have rich dependence structure; the Markov property is a conditional independence, not unconditional.
    - **Mistake:** Treating non-Markovian environments as Markovian in RL. If you stack only 1 frame when you need 4, the state doesn't capture velocity. The agent will behave suboptimally because identical states require different actions depending on the hidden velocity.
    - **Mistake:** Forgetting to check whether a chain is reversible. Detailed balance ($\pi_i P_{ij} = \pi_j P_{ji}$) is a sufficient condition for stationarity but not necessary. Many chains (e.g., those with cycles) are not reversible but still have a stationary distribution.
    - **Mistake:** Using a random walk for exploration in RL with no safeguard. Random walk policies often get stuck in absorbing states (walls, boundaries) or have high variance in returns. Use entropy bonuses or exploration bonuses instead.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"stochastic-processes","label":"Stochastic Processes","url":"./"},"next":[{"id":"sampling-methods","label":"Sampling Methods","url":"./sampling-methods.md"}],"prereqs":[{"id":"probability-fundamentals","label":"Probability Fundamentals","url":"./probability-fundamentals.md","desc":"Random variables, expectation, conditional probability"},{"id":"distributions","label":"Distributions","url":"./distributions.md","desc":"Common probability distributions"}],"related":[{"id":"reinforcement-learning","label":"Reinforcement Learning","url":"../../deep-learning/reinforcement-learning/index.md","desc":"MDPs and Bellman equations"},{"id":"bayesian-inference","label":"Bayesian Inference","url":"./bayesian-inference.md","desc":"MCMC for posterior sampling"},{"id":"time-series","label":"Time Series","url":"../../ml-fundamentals/time-series-forecasting.md","desc":"Stochastic processes in finance"}]}'></div>

## References

- Norris, J. R. (1998). *Markov Chains.* (Theoretical foundation.)
- Sutton, R. & Barto, A. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. (Chapters 3-4 on MDPs and DP.)
- Levin, D. A., Peres, Y., & Wilmer, E. L. (2009). *Markov Chains and Mixing Times.*
- Grimmett, G. & Stirzaker, D. (2001). *Probability and Random Processes.* (Comprehensive reference.)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the Markov property state?", "options": ["All states are equally likely at any time", "The future is independent of the past given the present — P(X_{t+1} | X_t, X_{t-1}, ...) = P(X_{t+1} | X_t)", "The process is deterministic", "Every state can reach every other state"], "correct": 1, "explanation": "The Markov property: the conditional distribution of future states depends only on the current state, not the path taken to reach it. This is a conditional independence: X_{t+1} ⟂ X_{0:t-1} | X_t."}, {"question": "What is the key difference between a Markov chain and a Markov decision process (MDP)?", "options": ["Markov chains have continuous state spaces; MDPs have discrete", "MDPs add actions and rewards — the transition probabilities depend on the agent&#39;s choices, and the agent receives rewards for each transition", "Markov chains are deterministic; MDPs are stochastic", "There is no difference; they are the same thing"], "correct": 1, "explanation": "In a Markov chain, transitions follow fixed probabilities. In an MDP, transitions depend on the agent&#39;s action choice: P(s_{t+1} | s_t, a_t), and the agent receives rewards R(s_t, a_t, s_{t+1}). The MDP formalizes the RL problem: choose actions to maximize cumulative reward."}, {"question": "What is the stationary distribution of a Markov chain and when does it exist uniquely?", "options": ["It is the initial distribution; it always exists uniquely", "It is a distribution π = πP that is invariant under the transition matrix. For irreducible aperiodic chains, it is unique", "It is the eigenvalue of the transition matrix", "It only exists for reversible chains"], "correct": 1, "explanation": "Stationary distribution π satisfies π = πP. For a finite, irreducible (all states communicate), aperiodic (no deterministic cycles) Markov chain, the stationary distribution exists and is unique, and the chain converges to it from any starting distribution."}, {"question": "In 1D, how does the variance of a simple random walk&#39;s position scale with time?", "options": ["Var[X_t] ~ t^2", "Var[X_t] ~ t — the spread grows linearly with time", "Var[X_t] ~ sqrt(t)", "Var[X_t] ~ log(t)"], "correct": 1, "explanation": "For a simple symmetric random walk X_t = sum_{i=1}^t ε_i with Var[ε_i] = σ^2, Var[X_t] = t * σ^2. The standard deviation scales as sqrt(t). This is the diffusion scaling — the walk spreads out as the square root of time."}, {"question": "What condition must an RL environments state satisfy for the Markov property to hold?", "options": ["The state must be the raw sensory input", "The state must include all information from the past needed to predict the future, i.e., P(S_{t+1} | S_t, A_t) = P(S_{t+1} | S_t, A_t, history)", "The state must be low-dimensional", "The state must be discrete"], "correct": 1, "explanation": "For the Markov property to hold, the state must be a sufficient statistic of the history for predicting the future. In practice, this means stacking frames (for video) or including velocity/acceleration in the state representation. If the state is missing relevant information from the past, the environment appears non-stationary to the agent."}]'></div>

<div class="flashcard-deck" data-deck-id="stochastic-processes" data-cards='[
  {"front": "What is the Markov property?", "back": "P(X_{t+1} | X_t, X_{t-1}, ...) = P(X_{t+1} | X_t). Future depends on past only through the present."},
  {"front": "What is a stationary distribution?", "back": "π satisfying π = πP. For irreducible aperiodic chains, unique and reached from any start. Left eigenvector of P with eigenvalue 1."},
  {"front": "What is an MDP and how does it extend a Markov chain?", "back": "MDP: (S, A, P, R, γ). Transitions depend on actions: P(s_{t+1} | s_t, a_t). Agent maximizes cumulative discounted reward."},
  {"front": "What is the Bellman equation?", "back": "V^π(s) = Σ_a π(a|s) Σ_{s,r} P(s,r|s,a) [r + γ V^π(s)]. Recursive decomposition of value."},
  {"front": "How does a random walks variance scale with time?", "back": "Var[X_t] = t * σ^2. Standard deviation scales as sqrt(t). Diffusion scaling."},
  {"front": "What is the difference between recurrent and transient random walks?", "back": "1D and 2D simple random walks are recurrent (return to origin infinitely often). 3D+ is transient (eventually leave forever)."},
  {"front": "Why do RL agents stack frames?", "back": "To make the state Markovian. One frame lacks velocity; stacking 4 frames captures position + velocity, approximating the Markov property."}
]'></div>

