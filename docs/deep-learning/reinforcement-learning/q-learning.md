---
title: "Q-Learning"
tags:
  - reinforcement-learning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Q-Learning

## TL;DR

**Q-learning** builds a table of scores: for every possible situation and every possible action, it tracks "how good is it to take this action here?" After each experience (took action A in situation S, got reward R, ended up in situation S'), the score for (S, A) gets updated to account for both the immediate reward and the best score reachable from the new situation. Over many episodes, these scores converge to the truly optimal values. **SARSA** is almost identical but more cautious — instead of always assuming you'll make the best move next, it accounts for the messy exploratory actions you'll actually take. Q-learning is the "optimist" (learns the ideal); SARSA is the "realist" (learns what you'll actually do). **Deep Q-Networks (DQN)** replace the table with a neural network, enabling Q-learning to work with complex inputs like raw game pixels.

## Intuition

Imagine you're a chef learning a new recipe. You try different ingredient combinations and taste the results. Q-learning is the optimist: after each bite, you assume you'll make the perfect choice next time, so your learning target uses the best possible next ingredient. SARSA is the realist: you learn based on what you actually plan to do next, including your mistakes. Both improve over time, but they learn different things — Q-learning learns the optimal recipe; SARSA learns the recipe you'll actually follow given your tendency to mess up.

```mermaid
graph LR
    subgraph "TD Learning Loop"
        A["State s_t"] --> B["Take action a_t"]
        B --> C["Observe r_t, s_{t+1}"]
        C --> D{Which update?}
        D -->|Q-Learning| E["Target = r_t + γ max_a Q(s_{t+1}, a)"]
        D -->|SARSA| F["Target = r_t + γ Q(s_{t+1}, a_{t+1})"]
        E --> G["Update Q(s_t, a_t)"]
        F --> G
        G --> A
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Temporal Difference Learning

TD learning is the bridge between Monte Carlo methods (wait for the true return) and DP (bootstrapping from known dynamics). The TD update uses a sample-based bootstrap:

$$V(S_t) \leftarrow V(S_t) + \alpha \left[R_t + \gamma V(S_{t+1}) - V(S_t)\right]$$


The quantity $\delta_t = R_t + \gamma V(S_{t+1}) - V(S_t)$ is the **TD error** — the difference between the observed 1-step return and the current estimate.

| Symbol | Meaning |
|---|---|
| $V(S_t)$ | estimated value of state $S_t$ |
| $\alpha$ | learning rate (step size) |
| $R_t$ | immediate reward after taking action |
| $\gamma$ | discount factor |
| $V(S_{t+1})$ | estimated value of next state |
| $\delta_t$ | TD error — the "surprise" |

**Mini-example:** State A value estimate 5.0. Take action, get reward 2.0, arrive at state B with estimate 6.0. $\gamma=0.9$, $\alpha=0.1$. Target $= 2.0 + 0.9 \times 6.0 = 7.4$. TD error $= 7.4 - 5.0 = 2.4$. New $V(A) = 5.0 + 0.1 \times 2.4 = 5.24$.

???+ eli5 "🧸 Explain Like I'm 5"
    TD learning is like guessing how many blocks are in a tower. You look at the stack so far and guess 20 blocks. Then a friend adds one more block and says "that's the last one." You now know the real total is the 1 you just saw plus whatever was below. If your guess was close, you only nudge it a little. If you were way off, you nudge it a lot. You don't need to see the whole tower taken apart — you update after each block. The "TD error" is just how surprised you were: big surprise, big correction; no surprise, no correction.

### Q-Learning (Off-Policy)

Q-learning extends TD learning to action-values. The update uses the maximum Q-value in the next state:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[R_t + \gamma \max_{a'} Q(S_{t+1}, a') - Q(S_t, A_t)\right]$$


The $\max$ over next actions means the target assumes optimal behavior in the next state, regardless of what the agent actually does. This is **off-policy** learning: the policy being learned (optimal) differs from the policy being followed (exploratory).

| Symbol | Meaning |
|---|---|
| $Q(S_t, A_t)$ | current Q-value estimate for state-action pair |
| $\max_{a'} Q(S_{t+1}, a')$ | best possible Q-value in the next state |
| $R_t + \gamma \max_{a'} Q(S_{t+1}, a')$ | TD target (1-step return under optimal behavior) |

**Mini-example:** Cliff walking: state = (row=1, col=0), action = RIGHT. Reward $=-1$, next state = (1, 1). $\max_a Q((1,1), a) = -5$ (close to cliff). $\gamma=1.0$, $\alpha=0.1$. Target $= -1 + 1.0 \times (-5) = -6$. Current $Q = -4$. New $Q = -4 + 0.1 \times (-6 - (-4)) = -4.2$.

???+ eli5 "🧸 Explain Like I'm 5"
    Q-learning is the optimist chef. Each bite of food, you write down "when I was at step X and used ingredient Y, the result was 10 dollars worth of flavor." But for the NEXT step, you assume you'll pick the absolute best ingredient — even though you might actually grab a random spice. So your notes always reflect the best possible future, not your clumsy real future. Over many meals, your recipe book describes the optimal path, even though you kept accidentally adding cinnamon.
### SARSA (On-Policy)

SARSA (State-Action-Reward-State-Action) replaces $\max_{a'}$ with the actual next action:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[R_t + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)\right]$$


Here $A_{t+1}$ is drawn from the current policy (e.g., $\epsilon$-greedy). This makes SARSA **on-policy**: it learns $Q^\pi$ — the value of the policy being executed, including its exploration.

| Symbol | Meaning |
|---|---|
| $Q(S_{t+1}, A_{t+1})$ | Q-value for the action actually taken in the next state |
| $A_{t+1}$ | next action chosen by the current policy |

**Mini-example:** Same cliff walking setup. $\epsilon=0.1$, with 10% chance the agent takes a random action next. If $\max_a Q((1,1), a) = -5$ but the actual $A_{t+1}$ (including $\epsilon$-greedy randomness) has expected value $-7$, SARSA uses $-7$ in the target, not $-5$. Result: SARSA learns a safer path away from the cliff.

???+ eli5 "🧸 Explain Like I'm 5"
    SARSA is the realist chef. Instead of assuming perfect next ingredient choices, you honestly record what you actually plan to do next — including the burnt garlic and spilled salt. If you know you sometimes make mistakes, your recipe book reflects that reality. The recipe becomes more cautious: "when near the hot stove, stand back, because I might slip." Same learning formula as Q-learning, just with the real next action instead of the dream next action.

### Off-Policy vs On-Policy: The Cliff Walking Example

The classic comparison is the **cliff walking** gridworld: the agent starts at S, goal at G, and the shortest path runs along a cliff. Falling off gives -100 reward and resets.

```text
S . . . . . . . . . . G
C C C C C C C C C C C C  ← cliff
```

- **Q-learning** learns the optimal path along the cliff edge (shortest, but every step risks falling during exploration).
- **SARSA** learns a safer path one row away from the cliff (longer but accounts for $\epsilon$-greedy exploration that might take a "cliff" action).

In practice: Q-learning is more sample-efficient asymptotically (it learns $Q^*$). SARSA is safer during training and often performs better in real systems where exploration mistakes have real costs.

### Eligibility Traces: Bridging TD and MC

The TD($\lambda$) algorithm unifies TD(0) and Monte Carlo through a decay trace:

$$V(S_t) \leftarrow V(S_t) + \alpha \delta_t E_t(s)$$

where $E_t(s) = \gamma \lambda E_{t-1}(s) + \mathbf{1}(S_t = s)$ is the **eligibility trace**. $\lambda=0$ recovers TD(0); $\lambda=1$ recovers Monte Carlo. Intermediate values blend the bias-variance trade-off.

$$E_t(s) = \begin{cases} \gamma \lambda E_{t-1}(s) + 1 & \text{if } S_t = s \\ \gamma \lambda E_{t-1}(s) & \text{otherwise} \end{cases}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Eligibility traces are like leaving footprints that fade over time. Every state you visit
    gets a glow (E_t(s) += 1). States you visited recently glow bright; states you haven't
    visited in a while fade out (multiplied by γλ < 1 each step). When you get a reward
    surprise (TD error δ_t), you update EVERY glowing state — brighter states get bigger
    updates. This is TD(λ): with λ=0, only the current state updates (TD(0)); with λ=1,
    all visited states update equally (Monte Carlo). Intermediate λ blends both — fast
    learning with short traces, unbiased returns with long traces.

| Symbol | Meaning |
|---|---|
| $E_t(s)$ | eligibility trace for state $s$ at time $t$ |
| $\lambda$ | trace decay parameter ($0 \le \lambda \le 1$) |
| $\mathbf{1}(S_t = s)$ | indicator: 1 if current state is $s$, else 0 |

## Code Implementation

### Tabular Q-Learning on Cliff World

```python
import numpy as np

class CliffWorld:
    """Cliff walking environment from Sutton & Barto."""
    def __init__(self, rows=4, cols=12):
        self.rows = rows
        self.cols = cols
        self.start = (3, 0)
        self.goal = (3, 11)
        self.cliff = [(3, c) for c in range(1, 11)]
        self.actions = [(0, 1), (0, -1), (-1, 0), (1, 0)]  # R, L, U, D
        self.n_actions = len(self.actions)

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        r, c = self.state
        dr, dc = self.actions[action]
        nr, nc = r + dr, c + dc
        # Boundaries
        nr = max(0, min(self.rows - 1, nr))
        nc = max(0, min(self.cols - 1, nc))
        # Cliff check
        if (nr, nc) in self.cliff:
            self.state = self.start
            return self.state, -100.0, True
        self.state = (nr, nc)
        if self.state == self.goal:
            return self.state, 0.0, True
        return self.state, -1.0, False


def q_learning(env, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1):
    """Off-policy Q-learning on cliff world."""
    Q = np.zeros((env.rows, env.cols, env.n_actions))
    rewards = []

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            r, c = state
            # Epsilon-greedy
            if np.random.random() < epsilon:
                action = np.random.randint(env.n_actions)
            else:
                action = np.argmax(Q[r, c])

            next_state, reward, done = env.step(action)
            nr, nc = next_state

            # Q-learning update: uses max over next actions
            td_target = reward + gamma * np.max(Q[nr, nc]) * (1 - done)
            Q[r, c, action] += alpha * (td_target - Q[r, c, action])

            state = next_state
            total_reward += reward

        rewards.append(total_reward)

    return Q, rewards


def sarsa(env, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1):
    """On-policy SARSA on cliff world."""
    Q = np.zeros((env.rows, env.cols, env.n_actions))
    rewards = []

    for _ in range(episodes):
        state = env.reset()
        r, c = state
        # Choose first action
        if np.random.random() < epsilon:
            action = np.random.randint(env.n_actions)
        else:
            action = np.argmax(Q[r, c])
        total_reward = 0
        done = False

        while not done:
            next_state, reward, done = env.step(action)
            nr, nc = next_state

            # Choose next action from current policy
            if np.random.random() < epsilon:
                next_action = np.random.randint(env.n_actions)
            else:
                next_action = np.argmax(Q[nr, nc])

            # SARSA update: uses the actual next action
            td_target = reward + gamma * Q[nr, nc, next_action] * (1 - done)
            Q[r, c, action] += alpha * (td_target - Q[r, c, action])

            state, r, c = next_state, nr, nc
            action = next_action
            total_reward += reward

        rewards.append(total_reward)

    return Q, rewards


# Compare Q-learning vs SARSA on cliff world
env = CliffWorld(rows=4, cols=12)
Q_q, rewards_q = q_learning(env, episodes=200)
Q_s, rewards_s = sarsa(env, episodes=200)

print(f"Q-learning average return (last 50): {np.mean(rewards_q[-50:]):.1f}")
print(f"SARSA average return (last 50):     {np.mean(rewards_s[-50:]):.1f}")

# Extract optimal path (Q-learning)
policy = np.argmax(Q_q, axis=2)
actions = ['→', '←', '↑', '↓']
print("\nQ-learning optimal policy (G = goal, C = cliff):")
for r in range(env.rows):
    row_str = ''
    for c in range(env.cols):
        if (r, c) in env.cliff:
            row_str += ' C '
        elif (r, c) == env.goal:
            row_str += ' G '
        elif (r, c) == env.start:
            row_str += ' S '
        else:
            row_str += f' {actions[policy[r, c]]} '
    print(row_str)
```

### Expected SARSA and Double Q-Learning

Expected SARSA replaces the sampled next action with its expectation:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[R_t + \gamma \sum_{a'} \pi(a' \mid S_{t+1}) Q(S_{t+1}, a') - Q(S_t, A_t)\right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    SARSA samples one next action and uses its Q-value. Expected SARSA instead takes the
    weighted average Q-value over all possible next actions, weighted by how likely the policy
    is to take each one. It's like: instead of rolling the dice and using whatever comes up,
    you calculate the expected value of the roll in advance. This reduces the variance of
    updates — no lucky or unlucky sample next-action — while still being on-policy (the
    expectation is over the current policy π).

This reduces variance compared to SARSA while keeping the on-policy character.

Double Q-learning addresses the **maximization bias** — Q-learning's $\max$ operator overestimates Q-values because it uses the same samples both to select and to evaluate actions:

```python
def double_q_learning(env, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1):
    """Double Q-learning with two Q-tables to reduce maximization bias."""
    Q1 = np.zeros((env.rows, env.cols, env.n_actions))
    Q2 = np.zeros((env.rows, env.cols, env.n_actions))
    rewards = []

    for _ in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            r, c = state
            Q_combined = Q1[r, c] + Q2[r, c]
            if np.random.random() < epsilon:
                action = np.random.randint(env.n_actions)
            else:
                action = np.argmax(Q_combined)

            next_state, reward, done = env.step(action)
            nr, nc = next_state

            # Randomly update one of the two Q-tables
            if np.random.random() < 0.5:
                best_a = np.argmax(Q1[nr, nc])
                td_target = reward + gamma * Q2[nr, nc, best_a] * (1 - done)
                Q1[r, c, action] += alpha * (td_target - Q1[r, c, action])
            else:
                best_a = np.argmax(Q2[nr, nc])
                td_target = reward + gamma * Q1[nr, nc, best_a] * (1 - done)
                Q2[r, c, action] += alpha * (td_target - Q2[r, c, action])

            state = next_state
            total_reward += reward

        rewards.append(total_reward)

    return Q1 + Q2, rewards
```

## Interview Angle

1. "Explain the difference between Q-learning and SARSA to a non-technical stakeholder." — Q-learning learns the best possible strategy regardless of mistakes. SARSA learns the strategy you'll actually follow including mistakes. On a cliff, Q-learning walks the edge (optimal but risky); SARSA steps back (safer but slower). Choose based on whether exploration mistakes have real costs.

2. "What is the maximization bias in Q-learning and how do you fix it?" — The $\max$ operator uses the same samples for selection and evaluation, causing overestimation. Double Q-learning maintains two independent Q-tables and uses one to select the best action and the other to estimate its value. This unbiased estimate removes the systematic overestimation.

3. "Why is Q-learning considered off-policy? Give a concrete example." — The update target $\max_{a'} Q(S_{t+1}, a')$ doesn't depend on the action actually taken. The agent can follow an $\epsilon$-greedy policy (or any exploratory policy) and still learn $Q^*$. Example: a robot exploring randomly can still learn the optimal factory route because the update assumes perfect future decisions.

4. "Compare TD(0), TD($\lambda$), and Monte Carlo methods for value estimation." — TD(0) updates after one step (biased, low variance, online). MC waits until episode end (unbiased, high variance, episodic only). TD($\lambda$) interpolates via eligibility traces, giving a spectrum from high-bias/low-variance to low-bias/high-variance. The trace parameter $\lambda$ tunes this trade-off.

5. "Does tabular Q-learning converge to $Q^*$? What assumptions are required?" — Yes, under standard stochastic approximation conditions: (1) each state-action pair visited infinitely often, (2) learning rates satisfy Robbins-Monro conditions ($\sum \alpha_t = \infty$, $\sum \alpha_t^2 < \infty$), (3) the MDP is finite and Markov. The convergence proof uses the stochastic approximation of the Bellman optimality operator.

6. "When would you use Expected SARSA instead of regular SARSA?" — Expected SARSA replaces the sampled next action with the expectation over all actions, reducing variance. Use it when you have a stochastic policy and want more stable learning. The computational cost is $O(|A|)$ per step instead of $O(1)$ for SARSA, so it's best for small action spaces.

7. "What happens to Q-learning as $\epsilon \to 0$? As $\epsilon \to 1$?" — As $\epsilon \to 0$, exploration vanishes — the agent always exploits its current Q estimates, potentially converging to a suboptimal policy (it never discovers better actions). As $\epsilon \to 1$, the agent explores almost randomly — learning is slow but converges to $Q^*$ eventually (assuming infinite visits to all state-action pairs).

## Common Mistakes & Misconceptions

- **Confusing off-policy with "learning from others"**: Off-policy means the target policy (being learned) differs from the behavior policy (being followed). It doesn't require a separate actor. Q-learning is off-policy even though the same agent both acts and learns — the split is at the algorithmic level, not the physical level.

- **Thinking SARSA learns $Q^*$**: SARSA learns $Q^\pi$ — the value of the current policy including exploration. Only as $\epsilon \to 0$ does $Q^\pi \to Q^*$. This is why SARSA gives different (safer) results on the cliff problem even after convergence: the Q-values account for the $\epsilon$-greedy behavior.

- **Setting $\alpha=1$ for "fast learning"**: With $\alpha=1$, each update completely replaces the old estimate with the new target. This ignores all past experience and makes learning extremely noisy. The typical range is $[0.01, 0.5]$. For non-stationary problems, a small constant $\alpha$ works better than decaying it.

- **Ignoring the exploration-exploitation balance**: A common mistake is decaying $\epsilon$ too fast. The agent needs sufficient exploration to discover good states before exploiting. In practice, monitor the exploration rate and the convergence of episode returns — if returns plateau early, you may have collapsed exploration too soon.

- **Applying Q-learning to continuing tasks without discounting**: Tabular Q-learning requires $\gamma < 1$ or episodic task structure for convergence, because the return could be infinite without discounting or episode termination. For continuing tasks, use average-reward settings or ensure $\gamma < 1$.

## Connections

- **[RL Fundamentals](rl-fundamentals.md)** — Q-learning builds on TD learning, value functions, and the Bellman equations. Make sure you understand the MDP framework and the TD error before diving into Q-learning.
- **[Deep Q-Networks](deep-q-networks.md)** — DQN extends Q-learning to high-dimensional state spaces using neural networks, replay buffers, and target networks. Double Q-learning becomes Double DQN.
- **[Multi-Armed Bandits](multi-armed-bandits.md)** — Bandits are Q-learning with a single state. The $\epsilon$-greedy strategy is inherited directly from bandit algorithms, and the exploration techniques (UCB, Thompson sampling) also apply to RL.
- **[Policy Gradient Methods](policy-gradient-methods.md)** — Q-learning learns a value function and derives a policy implicitly. Policy gradients directly parameterize the policy. Actor-critic methods combine both: the critic learns Q-values (like Q-learning) and the actor learns a policy (like policy gradients).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental difference between the Q-learning and SARSA update rules?", "options": ["Q-learning uses Q(s&#39;, a&#39;) while SARSA uses max_a Q(s&#39;, a)", "Q-learning uses max_a Q(s&#39;, a) while SARSA uses Q(s&#39;, a&#39;) for the actual next action", "Q-learning is on-policy while SARSA is off-policy", "Q-learning only works for deterministic environments"], "correct": 1, "explanation": "Q-learning updates with max_a Q(s&#39;, a) — the best possible next action, making it off-policy. SARSA updates with Q(s&#39;, a&#39;) for the action actually taken next, making it on-policy. This is the only difference in the formulas but leads to different learned behavior."}, {"question": "On the cliff walking problem, why does SARSA learn a safer path than Q-learning?", "options": ["SARSA uses a smaller learning rate", "SARSA accounts for epsilon-greedy exploration that might accidentally step off the cliff", "SARSA has a larger discount factor", "Q-learning is inherently risk-seeking"], "correct": 1, "explanation": "SARSA uses Q(s&#39;, a&#39;) where a&#39; is drawn from the current epsilon-greedy policy. If epsilon=0.1, there&#39;s a 10% chance the next action is random — potentially falling off the cliff. SARSA incorporates this risk into its Q-values, learning a safer path. Q-learning assumes optimal future behavior (max operator) and hugs the cliff edge."}, {"question": "What problem does Double Q-learning solve?", "options": ["It reduces the memory footprint of the Q-table", "It addresses the maximization bias where the max operator overestimates Q-values", "It speeds up convergence by updating two Q-values per step", "It enables learning in continuous action spaces"], "correct": 1, "explanation": "Standard Q-learning&#39;s max operator uses the same samples to select and evaluate actions, causing systematic overestimation — the maximization bias. Double Q-learning maintains two independent Q-tables and uses one to select the best action and the other to estimate its value, removing the bias."}, {"question": "What are the Robbins-Monro conditions for learning rate schedules, and why do they matter for Q-learning convergence?", "options": ["alpha_t must be constant throughout training", "Sum of alpha_t diverges and sum of alpha_t^2 converges — ensures enough learning but with diminishing step sizes", "alpha_t must decay exponentially to zero", "alpha_t must be proportional to the TD error"], "correct": 1, "explanation": "The Robbins-Monro conditions (sum alpha_t = infinity, sum alpha_t^2 < infinity) ensure the learning rate decays slowly enough to keep learning but fast enough to converge. A typical schedule is alpha_t = 1/t. If alpha decays too fast, the agent stops learning before convergence. If it doesn&#39;t decay, Q-values oscillate."}, {"question": "What happens if you set epsilon=0 from the start of Q-learning training?", "options": ["The agent converges faster to the optimal policy", "The agent always exploits its initial Q-values and never discovers better actions — likely converging to a suboptimal policy", "The Q-learning update becomes the same as SARSA", "The agent explores all actions equally"], "correct": 1, "explanation": "With epsilon=0, the agent always picks argmax Q(s,a) and never tries random actions. If the initial Q-values don&#39;t happen to direct the agent toward good states, it will never discover better actions. The agent converges to whatever local optimum the initial Q-values and greedy actions lead to."}]'></div>

