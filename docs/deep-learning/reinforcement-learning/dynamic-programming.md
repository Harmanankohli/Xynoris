---
title: "Dynamic Programming for RL"
tags:
  - reinforcement-learning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Dynamic Programming for RL

## TL;DR

**Dynamic programming for RL** covers the case where you already have a perfect map of the environment — you know exactly what happens after every action in every situation. When you have that map, you don't need to explore: you can plan on paper. The approach: work backwards from the goal, computing the best strategy for each situation based on what you already know about situations further ahead. The key insight is that the value of being in a situation equals the immediate reward plus the value of wherever you end up next — so you can build up optimal values starting from the end and working backwards. In practice, most real environments are too complex to have a perfect map, so you need trial-and-error methods (like Q-learning), but this theoretical approach is the foundation everything else builds on.

## Intuition

Imagine you have a complete map of a maze with marked distances between every pair of rooms. You don't need to walk the maze to find the shortest path — you can plan it on paper. DP is that plan-on-paper approach for MDPs: since you know $P(s' \mid s, a)$ and $R(s, a, s')$, you can compute optimal behavior without taking a single real step.

```mermaid
graph TD
    subgraph "Policy Iteration"
        A[Start with random policy π] --> B[Policy Evaluation: compute V^π]
        B --> C[Policy Improvement: make π greedy w.r.t V^π]
        C --> D{Changed?}
        D -->|Yes| B
        D -->|No| E[Optimal policy π*]
    end
    subgraph "Value Iteration"
        F[Start with V = 0] --> G[Apply Bellman optimality backup]
        G --> H{V converged?}
        H -->|No| G
        H -->|Yes| I[Derive optimal policy]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

The key insight: DP exploits the recursive structure of the Bellman equations. Each state's value is defined in terms of the values of successor states. This creates a fixed-point problem that you can solve by iteratively bootstrapping.

## How It Works

### Policy Evaluation (Prediction)

Policy evaluation computes $V^{\pi}$ for a given policy $\pi$. You iteratively apply the Bellman expectation equation until convergence:

$$V^{\pi}_{k+1}(s) = \sum_{a} \pi(a \mid s) \sum_{s'} P(s' \mid s, a) \left[R(s, a, s') + \gamma V^{\pi}_k(s')\right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    Policy evaluation asks: "how good is it to be in each state, if I always follow my current
    policy?" The answer starts as a rough guess (V_0 = 0 everywhere). Each iteration looks at
    each state s and replaces its value with a better estimate: average over what action my
    policy would take, average over where I'd end up (the world is noisy), and use the
    immediate reward plus the discounted value of where I land. Repeat until the values stop
    changing. It's like repeatedly asking "given my current estimate of the future, is each
    state's value correct?" until the estimates are self-consistent.

This is a Bellman backup — replace the current estimate of state $s$ with the expected value computed from its successors. The subscript $k$ tracks iteration, not time. Under standard conditions ($\gamma < 1$ or episodic tasks), this converges to $V^{\pi}$.

| Symbol | Meaning |
|---|---|
| $V^{\pi}_k(s)$ | value estimate of state $s$ at iteration $k$ under policy $\pi$ |
| $\pi(a \mid s)$ | probability of taking action $a$ in state $s$ under policy $\pi$ |
| $P(s' \mid s, a)$ | transition probability to state $s'$ |
| $R(s, a, s')$ | immediate reward |
| $\gamma$ | discount factor |

**Mini-example:** 2-state MDP: state A always goes to B (R=0), state B always terminates (R=+1). Policy: always go. $\gamma=0.9$. Start $V_0(A)=0, V_0(B)=0$. Iteration 1: $V_1(B) = 1$ (terminal), $V_1(A) = 0 + 0.9 \cdot 0 = 0$. Iteration 2: $V_1(B)=1 \to V_2(A) = 0 + 0.9 \cdot 1 = 0.9$. After convergence: $V(A)=0.9, V(B)=1$.

???+ eli5 "🧸 Explain Like I'm 5"
    Policy evaluation is like asking "if I follow this rulebook, how good is each room?" You start by guessing zero for every room. Then you update each room's score: look at every action the rulebook allows, check every door that action leads to, add the reward you get now plus the (discounted) score of the room you land in. Do this for all rooms, then repeat. Each round makes your guesses more accurate. After enough rounds, the scores stabilize and you have the true value of following that rulebook.

### Policy Improvement

Once you have $V^{\pi}$, you can improve the policy by acting greedily with respect to it:

$$\pi'(s) = \arg\max_a \sum_{s'} P(s' \mid s, a) \left[R(s, a, s') + \gamma V^{\pi}(s')\right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    Once you know how good each state is under the current policy, you can improve: at each
    state, ask "what action leads to the best combination of immediate reward + future value?"
    and switch to that action. This is a greedy step — just pick the single best option using
    the current value estimates. Policy improvement guarantees you can't make things worse
    (you can only pick something at least as good as before). Alternating between evaluation
    (computing values) and improvement (acting greedily) gives you policy iteration, which
    is proven to converge to the optimal policy.

The **policy improvement theorem** guarantees that the new policy $\pi'$ is at least as good as $\pi$: $V^{\pi'}(s) \ge V^{\pi}(s)$ for all $s$.

| Symbol | Meaning |
|---|---|
| $\pi'$ | improved policy (greedy with respect to $V^{\pi}$) |
| $\arg\max_a$ | action that maximizes the expression |

**Mini-example:** In state A, two actions: "stay" (stays in A, R=0) and "go" (goes to B, R=+1). $V^{\pi}(B)=1$, $\gamma=0.9$. Action "stay" value $= 0 + 0.9 \cdot V(A)$ (recursive). Action "go" value $= 1 + 0.9 \cdot 1 = 1.9$. Pick "go".

???+ eli5 "🧸 Explain Like I'm 5"
    Policy improvement is simple: look at each room, check every possible action, compute the best outcome using your current score estimates, and update the rulebook to pick that action. If the old rulebook said "when in room A, take door 2" but door 3 leads to a better future, you flip the rule. The policy improvement theorem says you never make things worse by doing this — each improvement step either keeps the same policy or finds a genuinely better one.

### Policy Iteration

Policy iteration alternates evaluation and improvement until the policy stabilizes:

```text
1. Initialize π arbitrarily
2. Repeat:
   a. Policy evaluation: Compute V^π (iterative Bellman expectation)
   b. Policy improvement: π'(s) = argmax_a Σ P(s'|s,a)[R + γ V^π(s')]
   c. If π' == π, done. Otherwise, π ← π'
```

Converges in **finite iterations** (for finite MDPs) because each step strictly improves the policy and there are only finitely many policies.

### Value Iteration

Value iteration combines evaluation and improvement into a single operation by applying the Bellman optimality equation:

$$V_{k+1}(s) = \max_a \sum_{s'} P(s' \mid s, a) \left[R(s, a, s') + \gamma V_k(s')\right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    Value iteration skips the separate evaluation step and uses the max directly: for each
    state, try every possible action and see which gives the best immediate reward plus future
    value, then set that as the new value estimate. It's like combining "what would happen if
    I did each action?" and "which is best?" into one sweep. Because γ < 1, each iteration
    contracts the estimation errors by factor γ — the errors shrink geometrically. Starting
    from V_0 = 0 everywhere, after enough sweeps the values converge to V* (the true optimal
    values), and the optimal policy is just to act greedily w.r.t. V*.

This is a contraction mapping — it converges to $V^*$ regardless of the starting $V_0$. Once converged, extract the optimal policy greedily.

| Symbol | Meaning |
|---|---|
| $V_{k+1}(s)$ | updated value estimate at iteration $k+1$ |
| $\max_a$ | the best action (optimal behavior) |

**Mini-example:** Same 2-state MDP. $V_0 = [0, 0]$. Iteration 1: $V_1(B)=1$ (terminal), $V_1(A) = \max(0 + 0.9 \cdot 0, 1 + 0.9 \cdot 1) = \max(0, 1.9) = 1.9$. After convergence: $V(A)=1.9, V(B)=1$. Policy: in A, pick "go".

???+ eli5 "🧸 Explain Like I'm 5"
    Value iteration cuts out the middle step. Instead of evaluating the rulebook and then improving it, you directly ask "what's the single best thing to do in each room by the numbers I have right now?" Then you update your numbers using that best action. Repeat. This converges faster per round and is simpler to code, but the trade-off is you don't get the precise value of any particular rulebook along the way — you jump straight toward the optimal values.

### Convergence Properties

| Method | Iterations | Per-iteration cost | Stopping criterion |
|--------|------------|-------------------|-------------------|
| Policy iteration | Few ($\approx |\Pi|$) | $O(|S|^3)$ solving linear system | Policy unchanged |
| Value iteration | Many ($\approx \frac{\log(1/\epsilon)}{\log(1/\gamma)}$) | $O(|S|^2|A|)$ one sweep | $\max_s |V_{k+1}(s)-V_k(s)| < \epsilon$ |

The **Bellman operator** $T$ defined as $(TV)(s) = \max_a \sum_{s'} P(s' \mid s, a)[R + \gamma V(s')]$ is a contraction in the sup norm with modulus $\gamma$. This guarantees linear convergence of value iteration.

## Key Equations

1. **Bellman Expectation Equation (Policy Evaluation):**

$$V^{\pi}(s) = \sum_{a} \pi(a \mid s) \sum_{s'} P(s' \mid s, a) \left[R(s, a, s') + \gamma V^{\pi}(s')\right]$$

   This expresses $V^{\pi}(s)$ as the expected immediate reward plus discounted expected future value when following $\pi$. It's a linear system in $V^{\pi}$ — solving it (or iterating) gives the value of the current policy.

   **Mini-example:** Gridworld 3x3, random policy, $\gamma=0.9$. Terminal state at (2,2) with R=+10. For state (0,0), the Bellman expectation gives $V(0,0) = \frac{1}{4} [V(0,1) + V(1,0) + V(0,0_{\text{wall}}) + V(0,0_{\text{wall}})]$ (with appropriate boundary handling). After convergence, states near the goal have higher values.

2. **Bellman Optimality Equation (Value Iteration):**

$$V^*(s) = \max_a \sum_{s'} P(s' \mid s, a) \left[R(s, a, s') + \gamma V^*(s')\right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    The Bellman equations say: the value of a state depends on the values of future states.
    The expectation version (policy evaluation) averages over actions according to the policy;
    the max version (optimality) picks the best action. Together they show why DP works: if
    you know the values of all successor states, you can compute the value of the current
    state exactly. The self-referential structure (V depends on V) seems circular but resolves
    because γ < 1 means the influence of future states shrinks geometrically — the system
    is a contraction, guaranteed to have one fixed point.

   The $\max$ operator replaces the expectation over $\pi$, making the equation nonlinear. This is the core of value iteration and the basis for the contraction mapping proof.

   **Mini-example:** Same 3x3 gridworld. After convergence, $V^*(0,0)$ might be 7.2 (sum of discounted rewards along the optimal path to the goal). The greedy policy extracts the optimal action: move toward the neighbor with the highest $V^*$ value.

## Code Implementation

### Value Iteration on a Gridworld

```python
import numpy as np

class GridworldDP:
    """Gridworld with known dynamics for dynamic programming."""
    def __init__(self, size=4, gamma=0.9, goal=(3, 3), penalty=-0.1):
        self.size = size
        self.gamma = gamma
        self.goal = goal
        self.penalty = penalty
        self.n_states = size * size
        self.n_actions = 4  # up, down, left, right
        # Build transition dynamics
        self._build_dynamics()

    def _state_to_coords(self, s):
        return divmod(s, self.size)

    def _coords_to_state(self, r, c):
        return r * self.size + c

    def _build_dynamics(self):
        """Build deterministic transition matrix P[s, a] = (s', r, done)."""
        actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
        self.P = []
        for s in range(self.n_states):
            r, c = self._state_to_coords(s)
            action_list = []
            for dr, dc in actions:
                nr, nc = r + dr, c + dc
                if (r, c) == self.goal:
                    action_list.append((s, 0.0, True))  # terminal
                elif 0 <= nr < self.size and 0 <= nc < self.size:
                    ns = self._coords_to_state(nr, nc)
                    action_list.append((ns, self.penalty, False))
                else:
                    action_list.append((s, self.penalty, False))  # wall bounce
            self.P.append(action_list)

    def value_iteration(self, theta=1e-4, max_iter=1000):
        """Value iteration: V_{k+1}(s) = max_a Σ P[R + γ V_k(s')]."""
        V = np.zeros(self.n_states)
        for i in range(max_iter):
            delta = 0
            for s in range(self.n_states):
                v_old = V[s]
                # Bellman optimality backup
                action_values = []
                for a in range(self.n_actions):
                    s_next, reward, _ = self.P[s][a]
                    action_values.append(reward + self.gamma * V[s_next])
                V[s] = max(action_values)
                delta = max(delta, abs(v_old - V[s]))
            if delta < theta:
                break
        return V

    def extract_policy(self, V):
        """Extract greedy policy from converged value function."""
        policy = np.zeros(self.n_states, dtype=int)
        arrow_map = {0: '↑', 1: '↓', 2: '←', 3: '→'}
        for s in range(self.n_states):
            if s == self._coords_to_state(*self.goal):
                continue
            action_values = []
            for a in range(self.n_actions):
                s_next, reward, _ = self.P[s][a]
                action_values.append(reward + self.gamma * V[s_next])
            policy[s] = np.argmax(action_values)
        return policy, arrow_map


# Run the solver
env = GridworldDP(size=4, gamma=0.9)
V_opt = env.value_iteration()

policy, arrows = env.extract_policy(V_opt)
print("Optimal value function (rounded):")
print(V_opt.reshape(4, 4).round(2))
print("\nOptimal policy:")
policy_grid = np.array([arrows[a] for a in policy]).reshape(4, 4)
policy_grid[3, 3] = 'G'
for row in policy_grid:
    print(' '.join(f'{c:2}' for c in row))
```

### Policy Iteration

```python
def policy_evaluation(env, policy, theta=1e-4, gamma=0.9):
    """Iterative policy evaluation: V^π."""
    V = np.zeros(env.n_states)
    while True:
        delta = 0
        for s in range(env.n_states):
            v_old = V[s]
            a = policy[s]
            s_next, reward, _ = env.P[s][a]
            V[s] = reward + gamma * V[s_next]
            delta = max(delta, abs(v_old - V[s]))
        if delta < theta:
            break
    return V

def policy_iteration(env, gamma=0.9):
    """Full policy iteration loop."""
    policy = np.random.randint(0, env.n_actions, size=env.n_states)
    while True:
        V = policy_evaluation(env, policy, gamma=gamma)
        policy_stable = True
        for s in range(env.n_states):
            if s == env._coords_to_state(*env.goal):
                continue
            old_action = policy[s]
            action_values = []
            for a in range(env.n_actions):
                s_next, reward, _ = env.P[s][a]
                action_values.append(reward + gamma * V[s_next])
            policy[s] = np.argmax(action_values)
            if old_action != policy[s]:
                policy_stable = False
        if policy_stable:
            break
    return policy

env = GridworldDP(size=4)
opt_policy = policy_iteration(env)
print("Policy iteration converged.")
```

## Interview Angle

Interviewers test DP knowledge to see if you understand the theoretical backbone of RL. The questions probe whether you can derive Bellman equations, compare DP to model-free methods, and reason about convergence.

1. "Derive the Bellman expectation equation for $V^{\pi}(s)$ and explain each term." — Start from the definition $V^{\pi}(s) = \mathbb{E}_\pi[G_t \mid S_t = s]$, expand by conditioning on $A_t$ and $S_{t+1}$, and pull out the immediate reward. Walk through the tower property.

2. "Why does value iteration converge? What's the contraction property?" — The Bellman optimality operator is a contraction in the sup norm with modulus $\gamma$. By the Banach fixed-point theorem, repeated application converges to the unique fixed point $V^*$ from any starting $V_0$.

3. "Compare policy iteration and value iteration. When would you use each?" — Policy iteration converges in fewer iterations (finite MDP, finite policies) but solving the linear system for evaluation costs $O(|S|^3)$. Value iteration has cheaper per-step cost $O(|S|^2|A|)$ but needs more iterations. Use policy iteration for small state spaces; use value iteration when states are large or you want simplicity.

4. "Can you use DP when you don't know the transition probabilities?" — No. DP requires $P(s' \mid s, a)$ and $R(s, a, s')$ explicitly. Without them, you need model-free methods: Monte Carlo, TD learning, Q-learning, or policy gradients. DP is the ideal case — it tells you what's possible when you have full knowledge.

5. "What's the Bellman operator and why does contraction matter for convergence proofs?" — $(TV)(s) = \max_a \sum_{s'} P[R + \gamma V(s')]$. It's a $\gamma$-contraction: $\|TV_1 - TV_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$. This guarantees linear convergence of value iteration and uniqueness of the fixed point.

6. "How would you modify value iteration if rewards are stochastic?" — Replace the deterministic $R(s, a, s')$ with the expected reward $\mathbb{E}[R \mid s, a, s']$ — you already sum over $s'$ weighted by $P(s' \mid s, a)$, so the expected reward is built in. The Bellman backup handles stochastic rewards naturally through the expectation.

7. "What is the curse of dimensionality for DP?" — The state space grows exponentially with the number of state variables. A robot with 10 joints and 10 positions per joint has $10^{10}$ states — DP becomes computationally infeasible. This motivates function approximation in deep RL.

## Common Mistakes & Misconceptions

- **Assuming DP is a practical RL algorithm**: DP requires a complete model of the environment. In real-world settings (robotics, games with unknown mechanics), you almost never have $P$ and $R$. DP is a theoretical foundation, not a deployed solution. Model-free methods exist for a reason.

- **Confusing Bellman expectation with Bellman optimality**: The expectation equation has $\sum_a \pi(a \mid s)$ (averaging over the policy). The optimality equation has $\max_a$ (picking the best action). These are different operators — the first is linear, the second is nonlinear due to the max.

- **Thinking value iteration learns the optimal policy directly**: Value iteration converges to $V^*$, not $\pi^*$ directly. You still need to extract the policy by acting greedily with respect to $V^*$. The extracted policy is guaranteed optimal, but it's a separate step.

- **Ignoring the stopping criterion**: Value iteration's convergence check $|V_{k+1} - V_k| < \epsilon$ doesn't directly bound the policy quality. The bound on the value loss is $\frac{2\epsilon\gamma}{1-\gamma}$. For small $\gamma$ that's fine; for $\gamma$ near 1 you need tighter $\epsilon$ to guarantee near-optimal policies.

- **Forgetting that DP requires finite state/action spaces**: The classic DP algorithms assume discrete, enumerable states. Continuous state spaces require discretization (which reintroduces the curse of dimensionality) or function approximation (which loses convergence guarantees).

## Connections

- **[RL Fundamentals](rl-fundamentals.md)** — DP is built on the Bellman equations introduced in RL Fundamentals. Understand the MDP framework and value functions before tackling DP.
- **[Q-Learning](q-learning.md)** — Q-learning is the model-free analogue of value iteration. DP applies Bellman backups with known dynamics; Q-learning approximates them from samples. Both use the same recursive idea but differ in whether they know $P$ and $R$.
- **[MCTS and Search](mcts-and-search.md)** — Monte Carlo Tree Search combines DP-like backups with sampling. Where DP would compute exact expectations over $P$, MCTS approximates them through rollouts.
- **[Multi-Armed Bandits](multi-armed-bandits.md)** — Bandits are single-state MDPs. DP over a single state reduces to computing the best action by comparing expected rewards — the same greedy improvement principle.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the Bellman expectation equation for V^π(s) compute?", "options": ["The maximum possible value from state s", "The expected cumulative reward from state s when following policy π", "The immediate reward from state s without considering future states", "The value of the optimal action in state s"], "correct": 1, "explanation": "The Bellman expectation equation decomposes V^π(s) as the expected immediate reward plus the discounted expected future reward when following policy π. It sums over actions weighted by π(a|s) and over next states weighted by the transition probabilities."}, {"question": "What is the key difference between value iteration and policy iteration?", "options": ["Policy iteration uses Monte Carlo sampling; value iteration uses TD learning", "Value iteration combines evaluation and improvement in one Bellman optimality backup; policy iteration alternates between full evaluation and greedy improvement", "Value iteration only works for deterministic MDPs; policy iteration works for stochastic MDPs", "Policy iteration converges slower than value iteration"], "correct": 1, "explanation": "Value iteration applies the Bellman optimality equation in a single update that both evaluates and improves. Policy iteration performs a full policy evaluation step (solving for V^π), then a separate improvement step. Policy iteration needs fewer iterations but each is more expensive."}, {"question": "Why does the Bellman optimality operator guarantee convergence of value iteration?", "options": ["It is a contraction mapping in the sup norm with modulus γ", "It is a linear operator with unique eigenvalues", "It monotonically increases all state values", "It converges only for deterministic MDPs"], "correct": 0, "explanation": "The Bellman optimality operator TV(s) = max_a Σ P[R + γ V(s&#39;)] is a γ-contraction in the sup norm. By the Banach fixed-point theorem, repeated application converges to the unique fixed point V* from any starting point, at a linear rate."}, {"question": "When can you NOT use dynamic programming for RL?", "options": ["When the state space is discrete and enumerable", "When the environment has known transition probabilities P and reward function R", "When you do not have a model of the environment dynamics", "When the MDP is finite"], "correct": 2, "explanation": "DP requires full knowledge of the MDP dynamics (P and R). Without a model of how the environment works, you cannot apply the Bellman backups that DP relies on. In those settings, you need model-free methods like Q-learning or policy gradients."}, {"question": "If value iteration converges and |V_{k+1} - V_k| < 10^{-6} for all states, are you guaranteed to have the optimal policy?", "options": ["No — the value error bound depends on γ and the convergence threshold", "Yes — any convergent value function gives the optimal policy", "No — you still need to run policy evaluation one more time", "Yes — value iteration directly produces the optimal policy without extraction"], "correct": 0, "explanation": "The bound on policy loss is 2εγ/(1-γ). For γ close to 1, a tiny ε in value space can still produce a suboptimal action in some states. Value iteration converges to V*, but the extracted greedy policy may not be optimal until V* is achieved exactly, which requires infinite iterations."}]'></div>

