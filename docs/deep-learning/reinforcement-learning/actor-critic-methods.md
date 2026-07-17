---
title: "Actor-Critic Methods"
tags:
  - reinforcement-learning
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Actor-Critic Methods

## TL;DR

Actor-critic methods combine the best of both worlds from value-based and policy-based RL. The **actor** learns a parameterized policy $\pi_\theta(a \mid s)$ that selects actions, while the **critic** learns a value function $V_w(s)$ or $Q_w(s, a)$ that evaluates how good the actor's choices are. The critic's evaluation produces a lower-variance gradient estimate than raw policy gradients because it uses bootstrapping instead of full-trajectory returns. A2C (Advantage Actor-Critic) is the synchronous version; A3C (Asynchronous Advantage Actor-Critic) uses parallel workers to decorrelate training data. The advantage function $A(s, a) = Q(s, a) - V(s)$ — measuring how much better an action is than average — is the critical variance-reduction technique that makes actor-critic methods practical.

## Intuition

Imagine a dance student (the actor) learning to tango with a coach (the critic) watching. The student tries a move, and the coach gives feedback: "that dip was good (positive advantage), but your footwork was sloppy (negative advantage for that sub-action)." The student adjusts based on how much better or worse each move was compared to their usual performance. The coach doesn't know the perfect dance either — they just know relative quality. Over time, the student learns better moves, and the coach gets better at judging them.

```mermaid
graph LR
    subgraph "Actor-Critic Loop"
        A["Environment"] --> B["State s"]
        B --> C["Actor π_θ(a|s)"]
        C --> D["Action a"]
        D --> A
        A --> E["Reward r, next state s'"]
        E --> F["Critic V_w(s)"]
        F --> G["TD Error δ = r + γV(s') - V(s)"]
        G --> H["Advantage estimate"]
        H --> C
        H --> F
    end
```

## How It Works

### From Policy Gradients to Actor-Critic

The policy gradient theorem gives us the gradient of the expected return with respect to policy parameters:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} \left[ \nabla_\theta \log \pi_\theta(a \mid s) \, Q^{\pi_\theta}(s, a) \right]$$
<!-- eli5-skip: explained in prose above -->

The REINFORCE algorithm approximates this by using the full Monte Carlo return $G_t$ as an unbiased estimate of $Q^{\pi_\theta}(s, a)$:

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^N \sum_{t} \nabla_\theta \log \pi_\theta(a_{i,t} \mid s_{i,t}) \, G_{i,t}$$
<!-- eli5-skip: explained in prose above -->

This is unbiased but high-variance — $G_t$ depends on the entire trajectory, accumulating all randomness along the way. Actor-critic methods replace $G_t$ with a bootstrapped estimate from the critic, trading off bias for lower variance.

| Symbol | Meaning |
|---|---|
| $\nabla_\theta J(\theta)$ | gradient of expected return |
| $\pi_\theta(a \mid s)$ | stochastic policy parameterized by $\theta$ |
| $\nabla_\theta \log \pi_\theta(a \mid s)$ | score function — direction to increase action probability |
| $Q^{\pi_\theta}(s, a)$ | true action-value under current policy |

**Mini-example:** Two actions (up, down) with policy parameters $\theta$ giving probabilities $[0.4, 0.6]$. Take action "up", get return $G_t = 5.0$. $\nabla_\theta \log \pi(\text{up} \mid s) = \nabla_\theta \log(0.4) = [\ldots]$. Multiply by $5.0$ to get the gradient. Over many episodes, actions with higher returns get higher probabilities.

???+ eli5 "🧸 Explain Like I'm 5"
    Policy gradients work like a slot machine player adjusting their strategy. You pull the lever, get some coins, and think "pulling the left lever gave me 5 coins this time — I should pull it more often." The gradient is just the direction to update your strategy. The problem is that 5 coins might be lucky or unlucky noise — you need many pulls to separate the signal. Actor-critic fixes this by having a friend estimate whether 5 coins is unusually good or just average for that machine.

### Advantage Function

The **advantage function** measures how much better an action is than the average action in that state:

$$A^{\pi}(s, a) = Q^{\pi}(s, a) - V^{\pi}(s)$$
<!-- eli5-skip: explained in prose above -->

Using the advantage in the policy gradient reduces variance without introducing bias (the baseline doesn't change the expected gradient):

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} \left[ \nabla_\theta \log \pi_\theta(a \mid s) \, A^{\pi_\theta}(s, a) \right]$$
<!-- eli5-skip: explained in prose above -->

In practice, you estimate the advantage using the TD error:

$$\hat{A}_t = \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$
<!-- eli5-skip: explained in prose above -->

For longer horizons, Generalized Advantage Estimation (GAE) provides a smoother, lower-variance estimate by exponentially weighting multiple TD errors.

| Symbol | Meaning |
|---|---|
| $A^{\pi}(s, a)$ | advantage — how much better action $a$ is than the policy's average in $s$ |
| $V^{\pi}(s)$ | baseline — the expected value of being in state $s$ |
| $\delta_t$ | TD error — one-step advantage estimate |

**Mini-example:** State value $V(s) = 3.0$. Action "left" gives $Q(s, \text{left}) = 4.5$, action "right" gives $Q(s, \text{right}) = 2.0$. Advantage of "left" $= 4.5 - 3.0 = +1.5$ (better than average). Advantage of "right" $= 2.0 - 3.0 = -1.0$ (worse than average). The policy gradient pushes up "left" and pushes down "right".

???+ eli5 "🧸 Explain Like I'm 5"
    The advantage function answers "was that move surprisingly good or surprisingly bad?" If you usually score 3 points per turn (that's V) and a particular move got you 5 points (that's Q), the advantage is +2 — better than your average. If it only got you 1 point, the advantage is -2. This tells the actor "do more of the +2 moves, do less of the -2 moves." You don't need to know the absolute score — just whether you overperformed or underperformed your average.

### Actor-Critic Architecture

Both actor and critic share the same state representation but output different things:

```text
           ┌─────────────────┐
           │    State s       │
           └────────┬────────┘
                    │
           ┌────────┴────────┐
           │  Shared Layers   │
           │  (e.g., ConvNets)│
           └────────┬────────┘
                    │
         ┌──────────┴──────────┐
         │                     │
   ┌─────┴─────┐        ┌─────┴─────┐
   │  Actor     │        │  Critic   │
   │ π_θ(a|s)   │        │ V_w(s)    │
   │ (actions)  │        │ (value)   │
   └─────┬─────┘        └─────┬─────┘
         │                     │
   Action a             TD Error δ
```

### A2C (Advantage Actor-Critic)

A2C is the synchronous version. Multiple workers collect experience in parallel, but they all wait for each other and update the shared model synchronously:

```text
For each iteration:
    1. N workers each collect T steps of experience
    2. Compute advantages using TD error or GAE
    3. Compute actor loss: L_actor = -log π(a|s) * A(s,a)
    4. Compute critic loss: L_critic = (V(s) - V_target)²
    5. Add entropy bonus: L_entropy = -β H(π(·|s))
    6. Update shared model with combined gradient
```

The total loss with entropy regularization:

$$L(\theta, w) = \mathbb{E}\left[ -\log \pi_\theta(a \mid s) \hat{A}_t + \frac{1}{2} \left(V_w(s) - V_{\text{target}}\right)^2 - \beta H(\pi_\theta(\cdot \mid s)) \right]$$
<!-- eli5-skip: explained in prose above -->

| Symbol | Meaning |
|---|---|
| $-\log \pi_\theta(a \mid s) \hat{A}_t$ | policy gradient loss — increase probability of good actions |
| $(V_w(s) - V_{\text{target}})^2$ | critic loss — MSE between predicted and target value |
| $H(\pi_\theta(\cdot \mid s))$ | policy entropy — encourages exploration |
| $\beta$ | entropy coefficient |

**Mini-example:** Policy $\pi = [0.6, 0.4]$ for two actions. Action taken: action 0. Advantage: $+0.5$. $-\log(0.6) \times 0.5 = -(-0.51) \times 0.5 = -0.26$. So the policy gradient loss is $-0.26$ (minimizing this increases $-\log \pi$, which increases $\pi(action 0)$ from 0.6 toward 1.0). Entropy $H = -(0.6 \log 0.6 + 0.4 \log 0.4) = 0.67$. With $\beta = 0.01$, the entropy bonus adds $0.01 \times 0.67$ to the loss, gently pushing the policy toward more stochasticity.

???+ eli5 "🧸 Explain Like I'm 5"
    The actor-critic loss is like a report card with three grades. The first grade (actor loss) says "this move was good — make it more often." The second (critic loss) says "your value prediction was off, get better at guessing." The third (entropy bonus) says "don't get too cocky — keep trying new things sometimes." Multiply each grade by its importance weight and add them up. That's the total loss the network trains to minimize.

### A3C (Asynchronous Advantage Actor-Critic)

A3C is A2C's asynchronous predecessor. Each worker maintains its own copy of the environment and accumulates gradients independently, updating the global model asynchronously. This decorrelates the workers' experience without needing a replay buffer:

```text
Worker 1 ── env ── collect T steps ── compute grad ──→ Global Network
Worker 2 ── env ── collect T steps ── compute grad ──→ (thread lock)
Worker 3 ── env ── collect T steps ── compute grad ──→ (update)
...                                                    
```

A3C was a breakthrough because it enabled stable deep RL without a replay buffer or target network. A2C simplified this by removing the asynchrony — it often matches A3C's performance with simpler implementation and better GPU utilization.

| Property | A2C (Synchronous) | A3C (Asynchronous) |
|----------|-------------------|-------------------|
| Workers | Parallel, synchronized | Parallel, independent |
| Updates | Single batch gradient | Individual per-worker |
| Hardware | GPU-friendly (large batches) | CPU-efficient (many threads) |
| Stability | More stable (larger batch) | Noisier (small updates) |
| Performance | Comparable (often slightly better) | Ground-breaking (original paper) |

## Code Implementation

### A2C on CartPole (PyTorch)

```python
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """Shared network with two output heads: actor (policy) and critic (value)."""
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        features = self.shared(x)
        logits = self.actor(features)
        value = self.critic(features)
        return logits, value

    def act(self, state):
        logits, value = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)
        action = dist.sample()
        return action.item(), value.item(), dist.log_prob(action)


class RunningMeanStd:
    """Track running mean and std for advantage normalization."""
    def __init__(self):
        self.mean = 0.0
        self.std = 1.0
        self.count = 1e-4

    def update(self, x):
        batch_mean = np.mean(x)
        batch_std = np.std(x) + 1e-8
        self.mean = 0.9 * self.mean + 0.1 * batch_mean
        self.std = 0.9 * self.std + 0.1 * batch_std

    def normalize(self, x):
        return (x - self.mean) / self.std


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """Compute Generalized Advantage Estimation."""
    advantages = []
    gae = 0
    values = values + [0]  # bootstrap for terminal
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
        gae = delta + gamma * lam * (1 - dones[t]) * gae
        advantages.insert(0, gae)
    returns = [adv + val for adv, val in zip(advantages, values[:-1])]
    return advantages, returns


def a2c_train(env_name="CartPole-v1", n_steps=5, total_timesteps=50000,
              gamma=0.99, lam=0.95, lr=3e-4, entropy_coef=0.01, max_grad_norm=0.5):
    """Train A2C on a Gymnasium environment using n-step returns."""
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    model = ActorCritic(state_dim, action_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    normalizer = RunningMeanStd()

    episode_rewards = []
    total_reward = 0
    state, _ = env.reset()
    timestep = 0

    while timestep < total_timesteps:
        # Collect n_steps of experience
        log_probs = []
        values = []
        rewards = []
        dones = []
        states = []

        for _ in range(n_steps):
            state_t = torch.FloatTensor(state).unsqueeze(0)
            action, value, log_prob = model.act(state_t)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            states.append(state)
            log_probs.append(log_prob)
            values.append(value)
            rewards.append(reward)
            dones.append(done)

            total_reward += reward
            state = next_state
            timestep += 1

            if done:
                episode_rewards.append(total_reward)
                total_reward = 0
                state, _ = env.reset()
                if len(episode_rewards) % 20 == 0:
                    avg = np.mean(episode_rewards[-20:])
                    print(f"Step {timestep}, Avg Reward (20 ep): {avg:.1f}")

        # Bootstrap value for the last state
        with torch.no_grad():
            _, last_value = model(torch.FloatTensor(state).unsqueeze(0))
            last_value = last_value.item()
        values.append(last_value)

        # Compute advantages and returns
        advantages, returns = compute_gae(rewards, values, dones, gamma, lam)

        # Normalize advantages across the batch
        normalizer.update(advantages)
        advantages = normalizer.normalize(advantages)

        # Convert to tensors for the update
        log_probs_tensor = torch.stack(log_probs)
        returns_tensor = torch.FloatTensor(returns)
        advantages_tensor = torch.FloatTensor(advantages)
        values_tensor = torch.FloatTensor(values[:-1])

        # Compute losses
        actor_loss = -(log_probs_tensor * advantages_tensor).mean()
        critic_loss = F.mse_loss(values_tensor, returns_tensor)
        entropy = -torch.stack([Categorical(
            F.softmax(model(torch.FloatTensor(s).unsqueeze(0))[0], dim=-1)
        ).entropy() for s in states]).mean()
        entropy_bonus = -entropy_coef * entropy

        total_loss = actor_loss + critic_loss + entropy_bonus

        # Update
        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

    env.close()
    return model, episode_rewards


# Run training (uncomment):
# model, rewards = a2c_train(total_timesteps=50000, n_steps=5)
# print(f"Final avg reward (last 100 ep): {np.mean(rewards[-100:]):.1f}")
```

### Multi-Threaded A3C Skeleton

```python
import threading
import copy

def worker_fn(model, optimizer, env_fn, worker_id, global_episodes):
    """Worker thread for A3C."""
    env = env_fn()
    while global_episodes.value < 1000:
        # Collect n_steps
        # Compute local gradients
        # Lock global model, apply gradients
        pass

# A3C uses multiple threads, each with its own environment copy
# Workers accumulate gradients asynchronously to the global model
# The global model is periodically synchronized to workers
```

## Interview Angle

1. "Explain the difference between REINFORCE and actor-critic methods." — REINFORCE uses the full Monte Carlo return $G_t$ as the policy gradient weight — unbiased but high variance. Actor-critic replaces $G_t$ with a bootstrapped estimate from the critic (e.g., $r_t + \gamma V(s_{t+1})$), which introduces bias but drastically reduces variance. The critic essentially provides a learned baseline that subtracts out the expected return, leaving only the advantage.

2. "What is the advantage function and why does it reduce variance in policy gradients?" — $A(s, a) = Q(s, a) - V(s)$ measures how much better an action is than average. Subtracting the baseline $V(s)$ doesn't change the expected gradient (it's a control variate), but it reduces variance because $Q(s, a)$ and $V(s)$ are correlated — when the state is intrinsically good, both are high; the difference removes the state-dependent baseline, leaving only the action-dependent signal.

3. "Compare A2C and A3C. When would you use one over the other?" — A2C synchronizes workers and computes one large batch gradient — more stable, better GPU utilization, simpler to implement. A3C uses asynchronous updates — more CPU-efficient (no waiting), provides natural decorrelation, but can be less sample-efficient. Use A2C if you have GPU resources; use A3C for CPU-only or very large-scale distributed training.

4. "How does the entropy bonus help in actor-critic training?" — The entropy bonus $-\beta H(\pi)$ penalizes low-entropy (overly confident) policies. Without it, the policy can collapse to a deterministic choice too early, before exploring enough to identify the truly best action. The entropy term keeps the policy stochastic during early training, similar to $\epsilon$-greedy exploration in Q-learning but smoother — it naturally anneals as learning progresses.

5. "Explain the bias-variance trade-off in using n-step returns vs GAE." — One-step TD ($n=1$, $\lambda=0$): high bias (bootstrapping from a potentially poor estimate), low variance. Monte Carlo return ($n=\infty$, $\lambda=1$): unbiased but high variance. GAE ($0 < \lambda < 1$) smoothly interpolates by exponentially weighting TD errors across multiple steps. $\lambda$ near 0 gives low-variance but biased estimates (like TD); $\lambda$ near 1 gives high-variance but low-bias (like MC). Tune $\lambda$ to match the environment's temporal credit assignment structure.

6. "Why does actor-critic need a shared network architecture? What are the alternatives?" — The parameters between the observation and the output heads can be shared (common feature extractor) or separate (two independent networks). Shared features are more sample-efficient because the same representations serve both the actor and critic. The downsides: optimization becomes trickier (one gradient interferes with the other), and you may need careful loss weighting. Separate networks avoid interference but double the parameter count.

7. "What happens if the critic is a very poor value estimator during early training?" — The actor receives noisy advantage estimates, leading to incorrect policy updates. The actor can unlearn good behaviors because the critic incorrectly judged them as low-advantage. This is why actor-critic methods often start with a warm-up phase where the critic learns to produce reasonable value estimates, or use a smaller learning rate for the actor relative to the critic.

8. "How does A2C handle the exploration-exploitation trade-off?" — Three mechanisms: (1) the entropy bonus explicitly penalizes deterministic policies, (2) the stochastic policy naturally explores by sampling from the action distribution, and (3) advantage estimation guides which actions to reinforce. The exploration is more organic than $\epsilon$-greedy — actions with similar advantages are tried with similar probabilities, and the policy only sharpens when evidence strongly favors one action.

## Common Mistakes & Misconceptions

- **Calling any policy+value architecture "actor-critic"**: The critic specifically provides a bootstrapped value estimate used in the policy gradient. If you train a policy and a value function separately (e.g., for evaluation), that's not actor-critic. The key is that the critic's output directly modifies the actor's gradient.

- **Forgetting to detach gradients for the advantage estimate**: When computing the critic loss, the TD target $r + \gamma V(s')$ should use a detached value for $V(s')$ — you don't want gradients flowing through the target. In A2C with GAE, the target values are computed with `torch.no_grad()`.

- **Setting entropy coefficient $\beta$ too high**: A large entropy bonus keeps the policy nearly uniform, preventing the actor from converging to a good policy. The policy stays exploratory but never exploits what it's learned. Typical values range from $0.001$ to $0.01$.

- **Ignoring gradient clipping**: Actor-critic gradients can be large and unstable. Gradient norm clipping (e.g., max norm 0.5) is essential for stable training. Without it, a single large advantage estimate can catastrophically update the policy.

- **Assuming A3C's asynchrony is always beneficial**: Asynchronous updates introduce stale gradients — a worker computes gradients on old parameters while the global model has been updated. A2C avoids this by synchronizing. The stale gradient problem can make A3C less stable than A2C in practice.

## Connections

- **[Policy Gradient Methods](policy-gradient-methods.md)** — Actor-critic methods extend REINFORCE by adding a learned baseline (critic). Understand the policy gradient theorem and the score function before tackling actor-critic.
- **[PPO](ppo.md)** — PPO is the most widely used actor-critic algorithm. It adds a clipped surrogate objective to prevent destructive policy updates. A2C is the simpler variant; PPO is the production-grade version.
- **[Deep Q-Networks](deep-q-networks.md)** — DQN is a pure critic method (learns Q, policy is implicit). Actor-critic adds an explicit actor. The dueling architecture's $V$ and $A$ streams are structurally similar to an actor-critic but used for Q-learning rather than policy gradients.
- **[RL Fundamentals](rl-fundamentals.md)** — The value functions $V$ and $Q$, TD learning, and the Bellman equations for policy evaluation are prerequisites. The critic is essentially a TD learner.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between REINFORCE (Monte Carlo policy gradient) and actor-critic methods?", "options": ["REINFORCE uses a learned value function as baseline; actor-critic uses the full return", "REINFORCE uses the full Monte Carlo return G_t (unbiased, high variance); actor-critic uses a bootstrapped estimate from the critic (biased, lower variance)", "REINFORCE works only for discrete actions; actor-critic works for continuous actions", "Actor-critic uses a Q-table; REINFORCE uses a neural network"], "correct": 1, "explanation": "REINFORCE uses the trajectory return G_t as the weight in the policy gradient, which is unbiased but high variance. Actor-critic replaces G_t with a bootstrapped estimate from the critic (e.g., r + γV(s&#39;)), introducing bias from imperfect value estimates but significantly reducing variance by not waiting for the full episode to complete."}, {"question": "What does the advantage function A(s, a) = Q(s, a) - V(s) measure in words?", "options": ["The absolute quality of taking action a in state s", "How much better action a is compared to the average action in state s", "The expected cumulative reward from state s", "The probability that action a is optimal"], "correct": 1, "explanation": "The advantage function subtracts the baseline V(s) (average value of the state) from Q(s,a) (value of taking action a). This tells you whether action a overperforms or underperforms relative to the policy&#39;s typical behavior in that state. A positive advantage means the action is better than average; negative means worse."}, {"question": "Why does A2C use parallel workers if it synchronizes them?", "options": ["To increase the total amount of computation per second", "To decorrelate the experience collected across workers, reducing the need for a replay buffer", "To train multiple independent models simultaneously", "To reduce the learning rate"], "correct": 1, "explanation": "Multiple workers running independent copies of the environment naturally decorrelate the experience they generate — different workers are at different points in the episode simultaneously. This breaks the temporal correlation problem without needing a replay buffer. The synchronous update then aggregates these decorrelated experiences into a single stable gradient step."}, {"question": "What is the role of entropy regularization in actor-critic methods?", "options": ["It reduces the variance of the value function estimate", "It encourages exploration by preventing the policy from becoming too deterministic too early", "It increases the learning rate for the critic", "It normalizes the advantage estimates across the batch"], "correct": 1, "explanation": "The entropy bonus H(π) = -Σ π(a|s) log π(a|s) is high when the policy distributes probability evenly across actions and zero when it picks one action with certainty. Adding -β H(π) to the loss penalizes low-entropy (overly confident) policies, encouraging the agent to keep trying different actions. This naturally anneals as confident actions produce higher returns."}, {"question": "What is a potential risk of setting the entropy coefficient β too high in A2C?", "options": ["The value function overestimates state values", "The policy stays nearly uniform and fails to converge to a good deterministic policy", "The critic learns faster than the actor, causing instability", "The advantage estimates become negatively biased"], "correct": 1, "explanation": "A high β means the entropy penalty dominates the actor&#39;s loss. The policy is penalized for becoming confident in any action, so it stays nearly random. The agent explores forever but never exploits what it has learned, preventing convergence to a good policy. Typical β values are 0.001-0.01, not 0.1 or higher."}]'></div>

