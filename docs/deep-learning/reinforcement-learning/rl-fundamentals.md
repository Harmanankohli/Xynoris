---
title: "RL Fundamentals"
tags:
  - deep-learning
  - reinforcement-learning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# RL Fundamentals

## TL;DR

**Reinforcement learning (RL)** is how you train an agent to make good decisions by trial and error — not by showing it labeled examples, but by letting it take actions and learn from the rewards (or penalties) it receives. Think of training a dog: you try a behavior, if it's good you get a treat, and over time you figure out which behaviors lead to more treats. In RL: the "agent" is the model, the "environment" is whatever the agent interacts with (a game, a robot simulator, etc.), and the "reward" is a score signal. The key challenge is that a good decision now might only pay off much later — the agent must learn to think ahead, not just grab the nearest reward. RL is what powers game-playing AIs (AlphaGo), robot control, and RLHF (the technique used to align language models with human preferences).

## Intuition

Imagine you're learning to play a video game. You don't know the rules (transition dynamics), but you can see the screen (state), press buttons (actions), and see your score change (reward). Over time, you learn which button presses in which situations lead to high scores.

RL formalizes this: an **agent** interacts with an **environment** in a loop. At each timestep, the agent sees a state, picks an action, gets a reward, and lands in a new state. The goal isn't to maximize immediate reward — it's to maximize the *total* reward over time. This distinction matters: eating candy gives +1 now but -10 later (cavity). The agent must learn to think ahead.

## How It Works

### Markov Decision Process (MDP)

An MDP is the formal definition of an RL problem. It's a tuple $(S, A, P, R, \gamma)$:

| Component | Symbol | Meaning |
|-----------|--------|---------|
| States | $S$ | All possible configurations of the environment |
| Actions | $A$ | All possible moves the agent can make |
| Transition probability | $P(s' \mid s, a)$ | Probability of reaching state $s'$ after taking action $a$ in state $s$ |
| Reward function | $R(s, a, s')$ | Immediate reward received after the transition |
| Discount factor | $\gamma \in [0, 1)$ | How much we care about future vs. immediate rewards |

**Markov property**: the future depends only on the current state, not on how you got there. This is the "memoryless" assumption — $P(s_{t+1} \mid s_t, a_t)$ is independent of $s_0, s_1, \ldots, s_{t-1}$.

**Episodic vs. continuing**: Episodic tasks have a terminal state (game ends, episode resets). Continuing tasks run forever (server load balancing, stock trading). Most interview problems are episodic.

### Agent-Environment Loop

```mermaid
sequenceDiagram
    participant A as Agent
    participant E as Environment

    loop Each timestep t
        E->>A: Observe state s_t
        A->>E: Choose action a_t
        E->>A: Return reward r_t, next state s_{t+1}
        Note over A: Update policy based on (s_t, a_t, r_t, s_{t+1})
    end
```

### Policies

A **policy** $\pi$ is the agent's strategy — a mapping from states to actions.

- **Deterministic policy**: $\pi(s) = a$ — always take action $a$ in state $s$.
- **Stochastic policy**: $\pi(a \mid s) = P(A_t = a \mid S_t = s)$ — probability distribution over actions.

The goal of RL is to find the **optimal policy** $\pi^*$ that maximizes expected cumulative discounted reward.

### Value Functions

Value functions estimate "how good" a state or state-action pair is under a given policy.

**State-value function** — expected cumulative reward starting from state $s$ and following policy $\pi$:

$$V^{\pi}(s) = \mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty} \gamma^t R_t \;\middle|\; S_0 = s\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **V^π(s)** is the expected total reward starting from state **s** and always following policy **π**. The sum **Σ γ^t R_t** adds up every reward **R_t** the agent earns at step **t**, but shrinks future rewards by **γ^t** — so a reward 10 steps away counts as only **γ¹⁰** times its face value. The expectation **E_π[...]** averages over the randomness in the environment and in **π**'s choices. **S_0 = s** anchors the calculation at the starting state.

**Action-value function** — expected cumulative reward starting from state $s$, taking action $a$, then following policy $\pi$:

$$Q^{\pi}(s, a) = \mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty} \gamma^t R_t \;\middle|\; S_0 = s, A_0 = a\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Every situation has a 'how good is it to be here?' score, and every move has a 'how good is this specific move?' score. The state-value **V^π(s)** is the total reward you expect from state **s** when following your usual strategy **π** — it answers 'how good is it to be here?' without picking a move. The action-value **Q^π(s, a)** pins down the first move too: 'if I'm in **s** and take action **a**, how good is my whole future?' **Q** bakes in the immediate choice, while **V** averages over every choice **π** would make. The discount factor **γ** means tomorrow's reward counts a bit less than today's, because plans can change — both measure future reward, just at different detail.
**Relationship between V and Q:**

$$V^{\pi}(s) = \sum_{a \in A} \pi(a \mid s) \, Q^{\pi}(s, a)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **V^π(s)** is a weighted average over all actions **a ∈ A**. The weight for each action is **π(a|s)** — the probability policy **π** assigns to picking that action in state **s**. The value of each action is **Q^π(s, a)** — how good that specific choice is. Summing the products gives V: the average Q-value you'd expect if you let **π** choose. If the policy always picks one action with probability 1, **V(s) = Q(s, that action)**. If it mixes several actions, **V** blends their Q-values proportionally.

This relationship lets us derive one from the other, which becomes useful when we only have access to one of them:

### Bellman Equations

The Bellman equations decompose value into immediate reward plus discounted future value. They're the foundation of nearly all RL algorithms.

**Bellman expectation equation for $V^{\pi}$:**

$$V^{\pi}(s) = \sum_{a} \pi(a \mid s) \sum_{s'} P(s' \mid s, a) \left[R(s, a, s') + \gamma \, V^{\pi}(s')\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **V^π(s)** decomposes into "now + discounted future." For each action **a** picked with probability **π(a|s)**, for each next state **s'** reached with probability **P(s'|s,a)**, you collect immediate reward **R(s, a, s')** plus **γ V^π(s')** — the discounted value of the state you land in. The double sum averages over both the randomness in **π** and the randomness in the environment's transitions. This recursive definition is what makes dynamic programming possible: **V(s)** is defined through **V(s')**.

**Bellman expectation equation for $Q^{\pi}$:**

$$Q^{\pi}(s, a) = \sum_{s'} P(s' \mid s, a) \left[R(s, a, s') + \gamma \sum_{a'} \pi(a' \mid s') \, Q^{\pi}(s', a')\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **Q^π(s, a)** is the expected total reward for taking action **a** in state **s**, then following **π** forever. The outer sum over **s'** averages over where the environment sends you (with probability **P(s'|s,a)**). Inside the brackets, you get immediate reward **R(s,a,s')** plus the discounted future: **γ Σ_{a'} π(a'|s') Q^π(s', a')**, which is **γ V^π(s')** — just the value of the next state under **π**. So **Q = immediate R + γV(next state)**, which recursively depends on more **Q** values.

**Bellman optimality equations** (for the optimal policy $\pi^*$):

$$V^*(s) = \max_{a} \sum_{s'} P(s' \mid s, a) \left[R(s, a, s') + \gamma \, V^*(s')\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **V*(s)** is the best possible value from state **s** — assuming you always make the optimal move. Instead of averaging over **π(a|s)**, you **max** over actions: you always pick the action **a** that gives the highest expected reward plus discounted future. The sum over **s'** still averages over environment randomness (you can't control that). This self-referential equation defines **V*** through itself, which is why you solve it iteratively (value iteration) rather than in closed form.

The optimal action-value function similarly bootstraps from the best next action:

$$Q^*(s, a) = \sum_{s'} P(s' \mid s, a) \left[R(s, a, s') + \gamma \max_{a'} Q^*(s', a')\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **Q*(s, a)** is the best possible total reward for committing to action **a** now, then playing optimally from there. After landing in **s'** (summing over possible next states via **P(s'|s,a)**), the optimal policy takes **max_{a'} Q*(s', a')** — the highest-valued action in the next state. This contrasts with **Q^π**: instead of following a fixed **π**, you always pick the best next move. Once you have **Q***, the entire optimal policy is just: in any state, pick **argmax_a Q*(s, a)**.

The optimal policy is greedy with respect to $Q^*$: $\pi^*(s) = \arg\max_a Q^*(s, a)$.

???+ eli5 "🧸 Explain Like I'm 5"
    The Bellman equations are a recursive budget for your future. **V^π(s)** says: my value equals the reward I get now, **R(s,a,s')**, plus the discounted value waiting ahead, **γ V^π(s')**. Each state's value is defined through the states it can reach, so you compute them by bootstrapping. The optimal version **V*(s)** swaps the average for **max**: take the single best move instead of following your usual strategy. Likewise **Q*(s,a) = Σ P(s'|s,a)[R + γ max_{a'} Q*(s',a')]** builds its estimate from the best next action. Once you have **Q***, the optimal policy is trivial — always pick **argmax_a Q*(s, a)**, the highest-scoring action — and that recursion is exactly what makes dynamic programming work.
### Dynamic Programming: Policy vs. Value Iteration

When the MDP is fully known (you have $P$ and $R$), you can solve it exactly.

**Policy iteration** alternates between:
1. **Policy evaluation**: Compute $V^{\pi}$ for the current policy $\pi$ by solving the Bellman expectation equations.
2. **Policy improvement**: Update $\pi$ to be greedy w.r.t. $V^{\pi}$.

Guaranteed to converge in finite iterations because each step improves or maintains the policy.

**Value iteration** combines both steps — iteratively apply the Bellman optimality equation:

$$V_{k+1}(s) = \max_{a} \sum_{s'} P(s' \mid s, a) \left[R(s, a, s') + \gamma \, V_k(s')\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Value iteration sweeps through all states and updates each one. **V_k(s)** is the current value estimate at iteration **k**. **V_{k+1}(s)** is the improved estimate: for each action **a**, compute the expected reward **R(s,a,s')** plus discounted current estimate **γ V_k(s')** of the next state, then take the **max** over actions. Repeat this for every state until the values stop changing. The subscript **k** tracks which "round" of iteration you're on — this is not time in the MDP, just the iteration counter.

Converges to $V^*$, then extract $\pi^*$ by acting greedily.

| Method | Convergence | Per-iteration cost | When to use |
|--------|-------------|-------------------|-------------|
| Policy iteration | Fewer iterations | Expensive (solve linear system) | Small state spaces |
| Value iteration | More iterations | Cheaper (one Bellman update) | Larger state spaces |

### Model-Free Learning: Monte Carlo vs. TD

In practice, you don't know $P$ and $R$. Model-free methods learn from experience without a model of the environment.

**Monte Carlo (MC) methods** wait until the episode ends, then use the actual returns to update values:

$$V(S_t) \leftarrow V(S_t) + \alpha \left[G_t - V(S_t)\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **V(S_t)** is your current guess of how good state **S_t** is. **G_t** is the actual total reward earned from that point to the end of the episode — the ground truth for this run. **G_t − V(S_t)** is the prediction error: positive means you underestimated (update up), negative means you overestimated (update down). **α** is the learning rate — how big a step to take toward the truth. After a full episode, every state visited gets its estimate nudged toward the return it actually earned.

where $G_t = R_t + \gamma R_{t+1} + \gamma^2 R_{t+2} + \cdots$ is the actual return from time $t$.

- Unbiased estimate of $V^{\pi}$
- High variance (depends on entire trajectory)
- Only works for episodic tasks
- Must wait until episode ends

**Temporal Difference (TD) methods** update after every step using the current estimate as a bootstrap:

$$V(S_t) \leftarrow V(S_t) + \alpha \left[R_t + \gamma V(S_{t+1}) - V(S_t)\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    TD(0) doesn't wait for the episode to end — it learns after every single step. **R_t** is the immediate reward just received. **γ V(S_{t+1})** is the discounted value of the next state using your current estimate. The sum **R_t + γ V(S_{t+1})** is the "1-step return" — what you earned now plus what you expect going forward. **R_t + γ V(S_{t+1}) − V(S_t)** is the **TD error δ_t**: how surprised you were. Multiply by **α** and add to your current estimate. This update can be done online, step by step, even for infinite-horizon tasks.

The term $\delta_t = R_t + \gamma V(S_{t+1}) - V(S_t)$ is the **TD error** — the surprise in the observed reward plus next-state value.

???+ eli5 "🧸 Explain Like I'm 5"
    Monte Carlo and TD are two speeds of the same learning loop. **Monte Carlo** waits for the whole drive, then compares the actual total **Gₜ** to your old guess and corrects it: **V(Sₜ) ← V(Sₜ) + α[Gₜ − V(Sₜ)]** — honest but slow. **TD** learns after every single turn using its own running estimate as the rest of the trip: if your next-intersection estimate says 25 more and you'd predicted 35, the **TD error δₜ = 30 − 35 = −5** flags your guess as too high, so you update **V(Sₜ) ← V(Sₜ) + α(−5)**. No waiting required. The cost is bias: TD trains against its own imperfect guess, so it's lower-variance but not perfectly accurate.
- Biased estimate (bootstraps from current $V$)
- Lower variance than MC
- Works for continuing tasks
- Updates online, no waiting for episode end

| Property | Monte Carlo | Temporal Difference |
|----------|------------|-------------------|
| Bias | Unbiased | Biased (bootstrapping) |
| Variance | High | Lower |
| Updates | End of episode | Every step |
| Task type | Episodic only | Episodic + continuing |

### Q-Learning (Off-Policy)

Q-learning learns the optimal action-value function $Q^*$ directly, regardless of the policy being followed:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[R_t + \gamma \max_{a'} Q(S_{t+1}, a') - Q(S_t, A_t)\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **Q(S_t, A_t)** is the current estimate of how good it was to take action **A_t** in state **S_t**. The target is **R_t + γ max_{a'} Q(S_{t+1}, a')**: what you actually got (**R_t**) plus the best possible future value from the next state (**max_{a'} Q(S_{t+1}, a')**). The difference — **target − current estimate** — is the TD error, scaled by **α**. Crucially, the **max** picks the best possible next action regardless of what the agent actually does next — this is the off-policy character of Q-learning.

**Key insight**: The update uses $\max_{a'} Q(S_{t+1}, a')$ — the best possible next action — not the action actually taken. This makes Q-learning **off-policy**: it can learn the optimal policy while following an exploratory one (e.g., $\epsilon$-greedy).

???+ eli5 "🧸 Explain Like I'm 5"
    Q-learning and SARSA learn the same maze but trust different futures. **Q-learning** is the optimist: after each step it assumes perfect play ahead, using **max_{a'} Q(s',a')** in its update **Q(s,a) ← Q(s,a) + α[r + γ max_{a'} Q(s',a') − Q(s,a)]**, so it learns the optimal path even while blundering randomly — that's **off-policy**. **SARSA** is the realist: it uses the action it actually plans next, **Q(s',a')**, including exploratory mistakes, learning the value of the policy it's truly running — **on-policy**. On a cliff task this shows sharply: Q-learning hugs the cliff edge (optimal but fragile), while SARSA steps back, having accounted for the chance it falls.
### SARSA (On-Policy)

SARSA (State-Action-Reward-State-Action) learns $Q^{\pi}$ for the policy being followed:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[R_t + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    SARSA looks identical to Q-learning except one symbol: **Q(S_{t+1}, A_{t+1})** instead of **max_{a'} Q(S_{t+1}, a')**. **A_{t+1}** is the action the agent actually chose next — including any exploratory or accidental choices made by the current policy. So SARSA evaluates the policy you're running, not the optimal policy. If the current policy sometimes makes costly exploratory mistakes, **Q(S_{t+1}, A_{t+1})** will reflect that cost, making SARSA more cautious near dangerous states than Q-learning.

The next action $A_{t+1}$ is drawn from the current policy (e.g., $\epsilon$-greedy). This makes SARSA **on-policy**: it learns the value of the policy it's actually executing, including the exploration.

```mermaid
graph LR
    subgraph "Q-Learning (Off-Policy)"
        Q1["s, a"] --> Q2["r, s'"]
        Q2 --> Q3["Update with max_a' Q(s', a')"]
        Q3 --> Q4["Learns optimal policy"]
    end

    subgraph "SARSA (On-Policy)"
        S1["s, a"] --> S2["r, s'"]
        S2 --> S3["Sample a' from policy"]
        S3 --> S4["Update with Q(s', a')"]
        S4 --> S5["Learns policy being followed"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Practical difference**: On the cliff-walking problem, Q-learning learns the optimal path right along the cliff edge (because it assumes optimal future behavior). SARSA learns a safer path away from the cliff (because it accounts for the $\epsilon$-greedy exploration that sometimes falls off).

### Tabular Q-Learning Algorithm

```text
Initialize Q(s, a) = 0 for all s, a
For each episode:
    Observe initial state s
    Repeat until terminal:
        Choose action a using ε-greedy policy from Q
        Take action a, observe r, s'
        Q(s, a) ← Q(s, a) + α[r + γ max_a' Q(s', a') - Q(s, a)]
        s ← s'
```

### Function Approximation and DQN

Tabular Q-learning stores a table of $|S| \times |A|$ values. This doesn't scale — a chess board has $10^{47}$ states, and Atari games have $256^{210 \times 160 \times 3}$ possible frames.

**Deep Q-Network (DQN)** replaces the Q-table with a neural network $Q(s, a; \theta)$ that approximates $Q^*(s, a)$.

DQN introduced two critical stabilization techniques:

**Experience replay buffer**: Store transitions $(s, a, r, s')$ in a buffer and sample random mini-batches for training. This breaks the correlation between consecutive samples that destabilizes neural network training.

**Target network**: Use a separate network $Q(s, a; \theta^{-})$ with frozen weights for computing the TD target. Update $\theta^{-}$ periodically (e.g., every 10,000 steps). Without this, the target moves with every update, creating a feedback loop that causes divergence.

The DQN loss function:

$$L(\theta) = \mathbb{E}_{(s,a,r,s') \sim \mathcal{D}} \left[\left(r + \gamma \max_{a'} Q(s', a'; \theta^{-}) - Q(s, a; \theta)\right)^2\right]$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    DQN swaps the giant lookup table for a neural network that guesses values. **Q(s, a; θ)** estimates the value of any state-action pair, and its loss is simply 'how far off was my guess?': compare the prediction to the target **r + γ max_{a'} Q(s', a'; θ⁻)**, square the gap, and average over a batch. The key is the **target network θ⁻** — a frozen copy whose weights change only slowly, so the target doesn't slide every step like a moving bullseye. The **replay buffer 𝒟** holds old transitions and feeds random mini-batches, breaking the correlation between consecutive frames — like practicing chess from scattered old positions instead of always replaying your last few moves.
```mermaid
graph TD
    A[Current state s] --> B[Q-Network Q· θ]
    B --> C["Select action a = argmax Q(s, a)"]
    C --> D[Execute action in environment]
    D --> E["Store s, a, r, s&#39; in replay buffer"]
    E --> F[Sample mini-batch from buffer]
    F --> G["Compute target: r + γ max Q(s', a'; θ⁻)"]
    G --> H["Update θ via gradient descent on MSE loss"]
    H --> I[Periodically copy θ → θ⁻]
    I --> B

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Exploration Strategies

The agent must try new actions to discover good strategies. Without exploration, it converges to whatever worked first — which may be suboptimal.

**$\epsilon$-greedy**: With probability $\epsilon$, take a random action; otherwise, take the greedy action. Simple, effective, widely used. Typically decay $\epsilon$ from 1.0 to 0.01 over training.

**Optimism in the face of uncertainty**: Initialize $Q(s, a)$ to a high value. The agent will try actions it hasn't tried much, because their estimates look promising. UCB (covered in the [bandits page](multi-armed-bandits.md)) is the principled version.

**Entropy bonuses**: Add the entropy of the policy to the objective function. This encourages the policy to stay stochastic (exploratory) rather than collapsing to a deterministic choice too early:

$$J_{\text{augmented}} = J + \beta \, H(\pi)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    **J** is the original RL objective (expected cumulative reward). **H(π) = −Σ_a π(a|s) log π(a|s)** is the entropy of the policy — high when the policy spreads probability evenly across many actions, zero when it picks one action with certainty. **β** is a temperature-like weight: increase **β** to push the policy toward more variety (exploration), decrease it to let the policy specialize. The augmented objective **J + βH(π)** trains the agent to earn rewards AND stay curious, avoiding premature specialization.

where $H(\pi) = -\sum_a \pi(a \mid s) \log \pi(a \mid s)$ and $\beta$ controls the exploration incentive. Used extensively in policy gradient methods and RLHF.

???+ eli5 "🧸 Explain Like I'm 5"
    Entropy rewards a model for not getting stuck in a rut. The entropy **H(π)** measures how adventurous the policy's menu is — high means it rotates through many actions, low means it's stuck repeating one. Adding **β · H(π)** to the reward is like paying a bonus for variety: make profitable moves, but keep trying new ones. The **β** knob sets how much you value exploration — at **β = 0** the model may settle on one safe action forever and miss a better one; turn **β** too high and it experiments so much it never perfects anything. In RLHF this keeps a language model from collapsing into repetitive safe responses while still chasing human preferences.
## Key Equations Summary

| Equation | Formula | Use |
|----------|---------|-----|
| Bellman expectation (V) | $V^{\pi}(s) = \sum_a \pi(a \mid s) \sum_{s'} P(s' \mid s,a)[R + \gamma V^{\pi}(s')]$ | Policy evaluation |
| Bellman optimality (V) | $V^*(s) = \max_a \sum_{s'} P(s' \mid s,a)[R + \gamma V^*(s')]$ | Value iteration |
| Q-learning update | $Q(s,a) \leftarrow Q(s,a) + \alpha[r + \gamma \max_{a'} Q(s',a') - Q(s,a)]$ | Off-policy control |
| SARSA update | $Q(s,a) \leftarrow Q(s,a) + \alpha[r + \gamma Q(s',a') - Q(s,a)]$ | On-policy control |
| DQN loss | $L = \mathbb{E}[(r + \gamma \max_{a'} Q(s',a';\theta^-) - Q(s,a;\theta))^2]$ | Deep RL |

## Code Implementation

### Tabular Q-Learning on a Gridworld

No external dependencies — pure numpy.

```python
import numpy as np

class GridWorld:
    """Simple gridworld: agent starts at (0,0), goal at (n-1, n-1)."""
    def __init__(self, n=5):
        self.n = n
        self.goal = (n - 1, n - 1)
        self.actions = [(0, 1), (0, -1), (1, 0), (-1, 0)]  # right, left, down, up
        self.n_actions = len(self.actions)

    def reset(self):
        self.state = (0, 0)
        return self.state

    def step(self, action):
        dr, dc = self.actions[action]
        r, c = self.state
        nr, nc = max(0, min(self.n - 1, r + dr)), max(0, min(self.n - 1, c + dc))
        self.state = (nr, nc)
        reward = 10.0 if self.state == self.goal else -0.1
        done = self.state == self.goal
        return self.state, reward, done


def q_learning(env, episodes=1000, alpha=0.1, gamma=0.99, epsilon_start=1.0,
               epsilon_end=0.01, epsilon_decay=0.995):
    """Tabular Q-learning with epsilon-greedy exploration."""
    n = env.n
    Q = np.zeros((n, n, env.n_actions))
    epsilon = epsilon_start
    rewards_per_episode = []

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False

        while not done:
            r, c = state

            # Epsilon-greedy action selection
            if np.random.random() < epsilon:
                action = np.random.randint(env.n_actions)
            else:
                action = np.argmax(Q[r, c])

            next_state, reward, done = env.step(action)
            nr, nc = next_state

            # Q-learning update
            td_target = reward + gamma * np.max(Q[nr, nc]) * (1 - done)
            td_error = td_target - Q[r, c, action]
            Q[r, c, action] += alpha * td_error

            state = next_state
            total_reward += reward

        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        rewards_per_episode.append(total_reward)

    return Q, rewards_per_episode


def extract_policy(Q, env):
    """Extract greedy policy from Q-table."""
    arrows = ['→', '←', '↓', '↑']
    policy = np.full((env.n, env.n), ' ', dtype=str)
    for r in range(env.n):
        for c in range(env.n):
            if (r, c) == env.goal:
                policy[r, c] = 'G'
            else:
                policy[r, c] = arrows[np.argmax(Q[r, c])]
    return policy


# Run training
env = GridWorld(n=5)
Q, rewards = q_learning(env, episodes=500)

print("Learned policy (G = goal):")
policy = extract_policy(Q, env)
for row in policy:
    print(' '.join(row))

print(f"\nAverage reward (last 100 episodes): {np.mean(rewards[-100:]):.2f}")
print(f"Q-value at start: {Q[0, 0].max():.2f}")
```

### SARSA vs Q-Learning Comparison

```python
import numpy as np

def sarsa(env, episodes=1000, alpha=0.1, gamma=0.99, epsilon=0.1):
    """Tabular SARSA (on-policy)."""
    n = env.n
    Q = np.zeros((n, n, env.n_actions))

    for _ in range(episodes):
        state = env.reset()
        r, c = state

        # Choose initial action from policy
        if np.random.random() < epsilon:
            action = np.random.randint(env.n_actions)
        else:
            action = np.argmax(Q[r, c])

        done = False
        while not done:
            next_state, reward, done = env.step(action)
            nr, nc = next_state

            # Choose next action from same policy (on-policy)
            if np.random.random() < epsilon:
                next_action = np.random.randint(env.n_actions)
            else:
                next_action = np.argmax(Q[nr, nc])

            # SARSA update — uses actual next action, not max
            td_target = reward + gamma * Q[nr, nc, next_action] * (1 - done)
            Q[r, c, action] += alpha * (td_target - Q[r, c, action])

            state = next_state
            r, c = state
            action = next_action

    return Q
```

## Interview Angle

**What interviewers ask:**

1. "Explain Q-learning to a product manager." — Q-learning is like learning a video game by trial and error. You build a cheat sheet that says "in this situation, this move is worth this many points." Over time, you find the best moves for every situation. The key insight is that you update your cheat sheet using the best possible next move, not the one you actually took — so you learn the optimal strategy even while playing randomly.

2. "What's the difference between on-policy and off-policy?" — On-policy (SARSA) learns the value of the policy it's actually executing, including exploration mistakes. Off-policy (Q-learning) learns the optimal policy regardless of how it explores. Think of it this way: SARSA asks "how good is my current strategy?" Q-learning asks "how good is the best possible strategy?"

3. "Why do we discount future rewards?" — Three reasons: (a) mathematically, it ensures infinite sums converge; (b) practically, it models uncertainty about the future — a reward tomorrow is less certain than one now; (c) computationally, it makes the Bellman equations contractive, guaranteeing convergence. Without discounting in a continuing task, the value of every state could be infinite.

4. "What's the difference between policy iteration and value iteration?" — Policy iteration alternates between fully evaluating the current policy and then improving it greedily. Value iteration does both in one step by applying the Bellman optimality equation. Policy iteration converges in fewer iterations but each iteration is more expensive (solving a linear system). Value iteration is simpler per step.

5. "Why does DQN need a replay buffer?" — Consecutive game frames are highly correlated (frame $t$ and frame $t+1$ are nearly identical). Training on correlated samples causes the network to overfit to the recent trajectory. The replay buffer stores past experiences and samples random mini-batches, breaking the correlation. It's the same principle as shuffling training data in supervised learning.

6. "Why does DQN need a target network?" — Without it, you're updating $Q(s,a)$ toward a target that itself changes with every gradient step. It's like chasing a moving target — the updates oscillate and can diverge. The target network freezes the weights used to compute the target, providing a stable learning signal. Periodically copying the main network's weights to the target network keeps the target current.

7. "When would you use SARSA instead of Q-learning?" — When the cost of exploration failures is high. Q-learning assumes optimal future behavior, so it learns paths that are optimal but fragile — if exploration causes a bad move, Q-learning doesn't account for that. SARSA learns the value of the exploratory policy, so it's more conservative. Classic example: Q-learning walks along a cliff edge; SARSA walks safely away from it.

**What they look for:**

- Can you explain RL concepts without jargon (the PM question)?
- Do you understand *why* techniques work, not just *what* they are?
- Can you connect RL theory to practical considerations (exploration cost, sample efficiency)?
- Do you know when to use on-policy vs off-policy methods?

## Common Mistakes & Misconceptions

- **Confusing the Markov property with "no history"**: The Markov property means the current state *summarizes* all relevant history. You can include history features in the state (e.g., stacking 4 game frames in Atari). The state doesn't have to be a single observation.
- **Thinking $\epsilon$-greedy is the only exploration strategy**: It's the simplest, but not always the best. UCB, Thompson sampling, entropy bonuses, and curiosity-driven exploration are all viable depending on the setting.
- **Assuming Q-learning always converges**: Tabular Q-learning converges with sufficient exploration and decaying learning rate. With function approximation (neural networks), Q-learning can diverge — this is the "deadly triad" (function approximation + bootstrapping + off-policy). DQN's replay buffer and target network are workarounds, not solutions.
- **Forgetting that the discount factor $\gamma$ affects the effective horizon**: With $\gamma = 0.99$, the agent considers roughly 100 steps ahead. With $\gamma = 0.9$, only about 10 steps. This is a design choice that should match the problem's temporal structure.
- **Treating RL as a supervised learning problem**: In SL, you have labeled examples. In RL, you have delayed, sparse rewards and must explore to find good behavior. The credit assignment problem (which action caused the reward?) is the fundamental challenge.

## Connections

- **[Policy Gradient Methods](policy-gradient-methods.md)** — Q-learning learns a value function and derives a policy from it. Policy gradient methods directly optimize the policy. Both are model-free; they differ in what they parameterize.
- **[Multi-Armed Bandits](multi-armed-bandits.md)** — Bandits are MDPs with a single state. If you understand Q-learning, bandits are the degenerate case where $Q(s,a) = Q(a)$.
- **[RLHF / Preference Optimization](../../genai/post-training/preference-optimization-advanced.md)** — RLHF uses PPO (a policy gradient method) to fine-tune LLMs. The reward model is trained on human preference data. DPO avoids RL entirely by framing preference optimization as supervised learning.
- **[Transformers](../architectures/transformers.md)** — The architecture used in both the LLM being fine-tuned and the reward model in RLHF.

## Where to go next

- Continue your journey with [Multi-Armed Bandits](multi-armed-bandits.md)
- Explore [Policy Gradient Methods](policy-gradient-methods.md)
- See [RLHF & Post-Training](../../genai/post-training/post-training-pipeline.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In Q-learning, what quantity is used to update Q(s, a)?", "options": ["The actual action taken in the next state, Q(s’, a’)", "The maximum Q-value over all actions in the next state, max_a’\u202fQ(s’, a’)", "The expected Q-value under the current policy", "The immediate reward only, ignoring future states"], "correct": 1, "explanation": "Q-learning uses max_a’ Q(s’, a’) as the bootstrap target, which corresponds to the optimal future value. This is what makes it off-policy: it learns Q* regardless of the exploratory policy being followed."}, {"question": "What is the key difference between SARSA and Q-learning?", "options": ["SARSA uses a neural network while Q-learning uses a table", "SARSA is on-policy (learns the value of the executed policy) while Q-learning is off-policy (learns the optimal policy)", "SARSA requires a model of the environment while Q-learning does not", "SARSA works only for episodic tasks while Q-learning works for both episodic and continuing tasks"], "correct": 1, "explanation": "SARSA updates Q(s,a) using Q(s’, a’) where a’ is drawn from the current policy (including exploration). Q-learning uses max Q(s’, a’), assuming optimal future behavior. This makes SARSA on-policy and Q-learning off-policy."}, {"question": "Why does DQN use an experience replay buffer?", "options": ["To store the optimal policy for deployment", "To break correlation between consecutive samples by randomly sampling past transitions", "To increase the reward signal during training", "To reduce the number of parameters in the neural network"], "correct": 1, "explanation": "Consecutive game frames are highly correlated, which destabilizes neural network training. The replay buffer stores past transitions and samples random mini-batches, decorrelating the training data — analogous to shuffling data in supervised learning."}, {"question": "What happens if you set the discount factor \u03b3 = 0?", "options": ["The agent considers all future rewards equally", "The agent only cares about immediate reward and ignores the future", "Training becomes unstable and diverges", "The agent explores more aggressively"], "correct": 1, "explanation": "With \u03b3 = 0, the return is just R_0 (the immediate reward). The agent becomes completely myopic, choosing actions that maximize only the next reward with no consideration for consequences."}, {"question": "What is the \u2018deadly triad\u2019 in RL?", "options": ["Sparse rewards, large state spaces, and continuous actions", "Function approximation + bootstrapping + off-policy learning, which can cause divergence", "Exploration, exploitation, and diminishing learning rates", "High variance, high bias, and non-stationarity"], "correct": 1, "explanation": "The deadly triad is the combination of function approximation (e.g., neural networks), bootstrapping (using estimates to update estimates, as in TD learning), and off-policy learning (Q-learning). Any two of the three are fine; all three together can cause divergence. DQN mitigates this with replay buffers and target networks."}]'></div>

<div class="flashcard-deck" data-deck-id="rl-fundamentals" data-cards='[
  {"front": "In Q-learning, what quantity is used to update Q(s,a)?", "back": "The maximum Q-value over all actions in the next state, max_a Q(s,a), which corresponds to the optimal future value and makes Q-learning off-policy."},
  {"front": "What is the key difference between SARSA and Q-learning?", "back": "SARSA is on-policy and learns the value of the executed policy using Q(s,a) for the actual next action. Q-learning is off-policy and learns the optimal policy using max Q(s,a)."},
  {"front": "Why does DQN use an experience replay buffer?", "back": "To break correlation between consecutive samples by randomly sampling past transitions, stabilizing neural network training."},
  {"front": "What are the two core value functions in RL?", "back": "State-value function V(s) gives expected cumulative reward from state s following the policy. Action-value function Q(s,a) gives expected cumulative reward taking action a in state s."},
  {"front": "What is the difference between Monte Carlo and TD learning?", "back": "MC waits until episode ends and uses actual returns (unbiased, high variance, episodic only). TD updates every step using bootstrapped estimates (biased, lower variance, continuing tasks)."},
  {"front": "Why does DQN need a target network?", "back": "Without it, the TD target changes with every gradient step, causing oscillation and divergence. The frozen target network provides a stable learning signal."},
  {"front": "What happens if you set the discount factor gamma to 0?", "back": "The agent becomes myopic, considering only immediate reward and ignoring all future consequences, making it unable to solve tasks requiring long-term planning."}
]'></div>

