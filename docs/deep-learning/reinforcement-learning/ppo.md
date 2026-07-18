---
title: "Proximal Policy Optimization"
tags:
  - reinforcement-learning
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Proximal Policy Optimization

## TL;DR

**PPO (Proximal Policy Optimization)** is the go-to algorithm for training RL agents. The core problem it solves: when you update the policy to reinforce good behavior, if you change it too much at once, the new policy can be terrible. PPO adds a safety constraint — it caps how different the updated policy can be from the old one. Think of a juggling coach who says "try throwing the ball 5% higher, not 50% higher." Small, controlled improvements compound over time; wild swings just make you drop everything. This stability makes PPO reliable across many tasks, and it's the exact algorithm used in RLHF — the technique that fine-tunes language models to follow human instructions and be helpful.

## Intuition

You're learning to juggle. A coach watches you, then suggests: "try tossing the ball 5% higher." That's a small, safe change. If the coach said "completely change your throwing technique," you'd probably drop everything. PPO formalizes this intuition — it asks the question "how much can I change the policy without breaking what already works?" The answer is: only as much as the data from the old policy can justify. The clipped objective makes sure the new policy stays close enough to the old one that the advantage estimates remain statistically valid.

```mermaid
graph TD
    A["Collect trajectories with π_old"] --> B["Compute advantages (GAE)"]
    B --> C["Compute probability ratio r_t(θ)"]
    C --> D["Clip ratio to [1-ε, 1+ε]"]
    D --> E["Take min of clipped and unclipped objective"]
    E --> F["Multiple epochs of minibatch SGD"]
    F --> G{"KL divergence too high?"}
    G -->|Yes| H["Reduce learning rate"]
    G -->|No| I["Set π_old ← π_new, continue"]
    H --> I
    I --> A

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### The Trust Region Problem

Trust region methods like TRPO (Trust Region Policy Optimization) enforce a constraint on the KL divergence between old and new policies:

$$\max_\theta \mathbb{E}\left[\frac{\pi_\theta(a \mid s)}{\pi_{\theta_{\text{old}}}(a \mid s)} \hat{A}(s, a)\right] \quad \text{s.t.} \quad \bar{D}_{KL}(\pi_{\theta_{\text{old}}} \parallel \pi_\theta) \le \delta$$

???+ eli5 "🧸 Explain Like I'm 5"
    Plain policy gradient updates the policy in the direction that gets more reward, but a big
    step can overshoot and completely destroy the policy. TRPO adds a safety leash: the KL
    divergence between old and new policy must stay below δ. The ratio π_new/π_old is how much
    more (or less) likely the new policy is to take action a in state s — if this ratio is far
    from 1, the policies have diverged a lot. The advantage Â weights each action by how much
    better it is than average. TRPO maximizes weighted advantage while staying within the KL
    radius — like taking the biggest safe step you can without flying off the cliff.

TRPO solves this with a conjugate gradient + line search approach — effective but complex. PPO simplifies this by replacing the hard KL constraint with a soft penalty or, more commonly, with clipping.

| Symbol | Meaning |
|---|---|
| $\pi_\theta$ | new policy |
| $\pi_{\theta_{\text{old}}}$ | old policy (before update) |
| $\bar{D}_{KL}$ | average KL divergence between policies |
| $\delta$ | KL constraint threshold (trust region size) |
| $\hat{A}(s, a)$ | estimated advantage |

### The Clipped Surrogate Objective

PPO's objective penalizes changes to the probability ratio $r_t(\theta)$ that move outside $[1 - \epsilon, 1 + \epsilon]$:

$$L^{CLIP}(\theta) = \mathbb{E}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \;\text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    PPO replaces TRPO's expensive constrained optimization with a simpler trick. The ratio
    r_t = π_new/π_old measures how much the new policy diverges for this action. The clipped
    version limits r_t to stay in [1−ε, 1+ε] (typically ε=0.2). The min of the two versions
    means: if the unclipped gradient would push the ratio outside the band AND it's making
    things better (positive advantage), PPO ignores that gradient — it refuses to update too
    aggressively in a good direction. If the ratio is already outside the band, the clipped
    version flat-lines and provides zero gradient. Result: conservatively sized policy updates
    with no expensive second-order computations.

where $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ is the probability ratio.

| Symbol | Meaning |
|---|---|
| $r_t(\theta)$ | probability ratio — how much more/less likely the new policy makes the action |
| $\hat{A}_t$ | estimated advantage at time $t$ |
| $\epsilon$ | clipping hyperparameter (typically 0.1 or 0.2) |
| $\text{clip}(r, 1-\epsilon, 1+\epsilon)$ | clips ratio to safe range |

The $\min$ operator selects the more conservative of two options:
- If $\hat{A}_t > 0$ (action was good): we want to increase $r_t(\theta)$, but the clip prevents it from exceeding $1+\epsilon$.
- If $\hat{A}_t < 0$ (action was bad): we want to decrease $r_t(\theta)$, but the clip prevents it from going below $1-\epsilon$.

**Mini-example:** $\epsilon=0.2$, old policy probability of action = 0.5. New policy probability = 0.7. Ratio $r = 0.7/0.5 = 1.4$. Clip upper bound: $1+0.2 = 1.2$. If $\hat{A} = +2.0$: unclipped objective $= 1.4 \times 2.0 = 2.8$, clipped objective $= 1.2 \times 2.0 = 2.4$, $\min(2.8, 2.4) = 2.4$. The update is capped. If $\hat{A} = -1.0$: unclipped $= 1.4 \times (-1.0) = -1.4$, clipped $= 1.2 \times (-1.0) = -1.2$, $\min(-1.4, -1.2) = -1.4$ (no clip needed for negative advantage case — the minimum is the unclipped value).

???+ eli5 "🧸 Explain Like I'm 5"
    The clip is like a speed limiter on a car. You want the policy to improve (go faster), but you don't want it to wreck (change too fast). The clip says: "no matter how good the data looks, don't make an action more than 20% more likely (speed 20 over the limit) or 20% less likely (speed 20 below the limit)." The min operator picks the safer of the clipped and unclipped choice — it's the car's governor ensuring you never exceed safe bounds. This keeps learning stable episode after episode.

### The Full PPO Objective

The complete PPO loss combines the clipped policy objective with a value function loss and an entropy bonus:

$$L^{PPO}(\theta) = \mathbb{E}_t \left[ L^{CLIP}(\theta) - c_1 L^{VF}(\theta) + c_2 S[\pi_\theta](s_t) \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    The full PPO loss has three terms balanced by constants c_1 and c_2. The first (L^CLIP)
    is the policy improvement objective — increase the probability of good actions. The second
    (−c_1·L^VF) trains the value function simultaneously: better value estimates improve
    future advantage calculations. The third (+c_2·Entropy) adds a bonus for having a random,
    exploratory policy — without it the policy can collapse to always repeating the same
    action. Entropy is subtracted from the loss (adding it as a bonus maximizes it). PPO
    typically shares weights between the policy and value heads, so this combined loss trains
    both in one pass.

where $L^{VF}(\theta) = \left(V_\theta(s_t) - V_t^{\text{target}}\right)^2$ is the value function MSE loss, and $S[\pi_\theta](s_t)$ is the entropy bonus for exploration.

| Symbol | Meaning |
|---|---|
| $c_1$ | value loss coefficient |
| $c_2$ | entropy coefficient |
| $V_\theta(s_t)$ | predicted state value |
| $V_t^{\text{target}}$ | target value (typically from GAE returns) |

### Generalized Advantage Estimation (GAE)

GAE balances bias and variance in advantage estimation by exponentially weighting multiple TD errors:

$$\hat{A}^{GAE(\gamma, \lambda)}_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The advantage tells the policy "was this action better or worse than expected?" A one-step
    estimate (δ_t = reward + discounted next-value − current-value) is low-variance but biased
    by value function errors. A full Monte Carlo return is unbiased but very noisy. GAE blends
    the two: it's a weighted sum of 1-step, 2-step, 3-step TD errors, where (γλ)^l is the
    weight on the l-step error. λ=0 gives pure 1-step TD (low variance, higher bias); λ=1
    gives the full Monte Carlo return (unbiased, high variance). Typical λ=0.95 gets most of
    the bias reduction with only modest variance increase — the practical sweet spot for RL.

where $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ is the one-step TD error.

| Symbol | Meaning |
|---|---|
| $\lambda$ | GAE smoothing parameter ($0 \le \lambda \le 1$) |
| $\gamma$ | discount factor |
| $l$ | number of steps into the future |
| $\delta_t$ | one-step TD error |

GAE($\lambda$) interpolates:
- $\lambda = 0$: one-step TD advantage (high bias, low variance)
- $\lambda = 1$: Monte Carlo advantage (low bias, high variance)

**Mini-example:** Rewards $[1, 2, -1]$, values $[1.5, 2.0, 0.5]$, $\gamma=1$, $\lambda=0.95$. $\delta_0 = 1 + 1 \times 2.0 - 1.5 = 1.5$. $\delta_1 = 2 + 1 \times 0.5 - 2.0 = 0.5$. $\delta_2 = -1 + 1 \times 0 - 0.5 = -1.5$. $\hat{A}_0 = \delta_0 + 0.95 \times \delta_1 + 0.95^2 \times \delta_2 = 1.5 + 0.475 - 1.354 = 0.621$.

???+ eli5 "🧸 Explain Like I'm 5"
    GAE is like asking five friends instead of one. Each friend gives their opinion on how good your move was: friend 1 says "better than expected" (1-step TD), friend 2 also says "better" but saw more of the game (2-step), and so on. You blend their opinions by trusting friend 1 the most (full weight), friend 2 a bit less (λ weight), friend 3 even less (λ² weight), and so on. The λ knob controls how far you look into the future — λ near 0 means you mostly trust the first friend; λ near 1 means you listen to everyone equally and get a fuller but noisier picture.

### The PPO Algorithm

```text
For iteration = 1, 2, ...:
    For actor = 1, 2, ..., N:
        Run policy π_θ for T timesteps, collect {s_t, a_t, r_t}
        Compute advantages Â_t using GAE(γ, λ)

    Optimize surrogate L^{PPO} with minibatch SGD (K epochs):
        Sample mini-batch from collected data
        Compute r_t(θ) = π_θ(a_t|s_t) / π_old(a_t|s_t)
        L^{CLIP} = min(r_t(θ) Â_t, clip(r_t(θ), 1-ε, 1+ε) Â_t)
        Minimize combined loss L^{PPO}

    Set π_old ← π_current
```

Key hyperparameters: $\epsilon = 0.2$, $K = 3\text{--}10$ epochs, $\lambda = 0.95$, $\gamma = 0.99$.

### PPO in RLHF

PPO is the RL algorithm used in the RLHF pipeline for fine-tuning large language models:

```text
1. Supervised fine-tuning (SFT) on high-quality demonstrations
2. Train a reward model on human preference comparisons
3. Fine-tune the SFT model with PPO, using the reward model as the environment:
   - State: the prompt + generated tokens so far
   - Action: the next token to generate
   - Reward: score from the reward model (often with KL penalty)
```

The KL penalty in RLHF prevents the PPO-tuned model from diverging too far from the SFT model:

$$r_{\text{total}} = r_{\text{RM}}(x, y) - \beta \, D_{KL}(\pi_{\text{PPO}} \parallel \pi_{\text{SFT}})$$

???+ eli5 "🧸 Explain Like I'm 5"
    In RLHF, the reward model gives a score for how good the LLM's response is. But chasing
    reward without constraint leads the model to "reward hack" — finding responses that score
    highly but are degenerate or unsafe. The KL penalty β·KL keeps the PPO-tuned model close
    to the SFT baseline: if the tuned model's output distribution diverges too far from the
    original, the penalty grows and counteracts the reward. β is how much you care about
    staying close: large β = conservative fine-tuning (good safety, limited reward gains);
    small β = aggressive optimization (more reward improvement, more risk of divergence). This
    is the same idea as PPO's clipping, applied at the language generation level.

This KL term serves a similar purpose to PPO's clipping — it constrains the policy update — but applied at the sequence level rather than per-token.

## Code Implementation

### PPO on Continuous Control (PyTorch)

```python
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal


class ActorCritic(nn.Module):
    """Actor-critic for continuous action spaces with log std."""
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state):
        """Return value, action mean, and action distribution."""
        value = self.critic(state)
        features = self.actor_net(state)
        mean = self.actor_mean(features)
        std = self.actor_log_std.exp()
        return value, mean, std


class PPO:
    """PPO with clipped objective and GAE."""
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, lam=0.95,
                 clip_epsilon=0.2, epochs=10, mini_batch_size=64):
        self.gamma = gamma
        self.lam = lam
        self.clip_epsilon = clip_epsilon
        self.epochs = epochs
        self.mini_batch_size = mini_batch_size

        self.model = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

    def get_action(self, state, deterministic=False):
        state = torch.FloatTensor(state).unsqueeze(0)
        value, mean, std = self.model(state)
        dist = Normal(mean, std)
        if deterministic:
            action = mean
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action.squeeze(0).detach().numpy(), value.item(), log_prob.item()

    def compute_gae(self, rewards, values, dones, next_value):
        """Compute GAE advantages and returns."""
        advantages = []
        gae = 0
        values = values + [next_value]
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.lam * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        returns = [adv + val for adv, val in zip(advantages, values[:-1])]
        return advantages, returns

    def update(self, buffer):
        """Update policy using collected trajectories."""
        states, actions, log_probs_old, returns, advantages = buffer

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.epochs):
            # Mini-batch training
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            for start in range(0, len(states), self.mini_batch_size):
                idx = indices[start:start + self.mini_batch_size]
                batch_states = torch.FloatTensor(states[idx])
                batch_actions = torch.FloatTensor(actions[idx])
                batch_log_probs_old = torch.FloatTensor(log_probs_old[idx])
                batch_returns = torch.FloatTensor(returns[idx])
                batch_advantages = torch.FloatTensor(advantages[idx])

                # Evaluate current policy
                values, means, stds = self.model(batch_states)
                dists = Normal(means, stds)
                log_probs = dists.log_prob(batch_actions).sum(dim=-1)
                entropy = dists.entropy().sum(dim=-1).mean()

                # Probability ratio
                ratios = (log_probs - batch_log_probs_old).exp()

                # Clipped surrogate objective
                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1 - self.clip_epsilon,
                                    1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                values = values.squeeze()
                critic_loss = nn.MSELoss()(values, batch_returns)

                # Total loss (entropy coefficient 0.01)
                total_loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

                # Update
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()


def ppo_train(env_name="HalfCheetah-v4", total_timesteps=1_000_000,
              n_steps=2048, seed=42):
    """Train PPO on a continuous control environment."""
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = PPO(state_dim, action_dim)
    episode_rewards = []
    total_reward = 0
    timestep = 0
    state, _ = env.reset()

    while timestep < total_timesteps:
        # Collect trajectory
        buffer_states = []
        buffer_actions = []
        buffer_log_probs = []
        buffer_rewards = []
        buffer_dones = []
        buffer_values = []

        for _ in range(n_steps):
            action, value, log_prob = agent.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            buffer_states.append(state)
            buffer_actions.append(action)
            buffer_log_probs.append(log_prob)
            buffer_rewards.append(reward)
            buffer_dones.append(done)
            buffer_values.append(value)

            total_reward += reward
            state = next_state
            timestep += 1

            if done:
                episode_rewards.append(total_reward)
                total_reward = 0
                state, _ = env.reset()

        # Bootstrap value for last state
        _, next_value, _ = agent.get_action(state)
        advantages, returns = agent.compute_gae(
            buffer_rewards, buffer_values, buffer_dones, next_value)

        # Convert to arrays
        buffer = (
            np.array(buffer_states),
            np.array(buffer_actions),
            np.array(buffer_log_probs),
            np.array(returns),
            np.array(advantages),
        )
        agent.update(buffer)

        if len(episode_rewards) > 0 and timestep % 50000 == 0:
            avg = np.mean(episode_rewards[-20:]) if len(episode_rewards) >= 20 else np.mean(episode_rewards)
            print(f"Step {timestep}, Avg Reward (last 20 ep): {avg:.1f}")

    env.close()
    return agent


# Run training (uncomment — may take hours):
# agent = ppo_train(total_timesteps=200_000)
```

### PPO with Discrete Actions (for Atari)

```python
import torch.nn.functional as F
from torch.distributions import Categorical

class DiscreteActorCritic(nn.Module):
    """Actor-critic for discrete action spaces (e.g., Atari)."""
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.actor = nn.Linear(128, action_dim)
        self.critic = nn.Linear(128, 1)

    def forward(self, x):
        features = self.shared(x)
        logits = self.actor(features)
        value = self.critic(features)
        return value, logits

    def sample_action(self, state):
        _, logits = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        dist = Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)
```

## Interview Angle

1. "Explain the intuition behind PPO's clipped objective." — The clip prevents the policy from changing too much in a single update. If the probability ratio $r_t(\theta)$ exceeds $1+\epsilon$ for a good action, the objective is clipped to $1+\epsilon$, capping the incentive to make that action even more likely. For bad actions, the clip prevents $r_t(\theta)$ from falling below $1-\epsilon$, limiting the penalty. This keeps updates within a safe region without requiring the complex KL constraint of TRPO.

2. "Compare TRPO and PPO. Why is PPO preferred in practice?" — TRPO enforces a hard KL constraint via conjugate gradient and line search — complex but theoretically sound with monotonic improvement guarantees. PPO replaces this with a simple clipped objective — much easier to implement, compatible with GPU mini-batching, and works at least as well empirically. PPO is preferred because it's simpler, faster, and more widely applicable.

3. "How does GAE work and why is it important for PPO?" — GAE computes advantages as an exponentially weighted sum of TD errors. The $\lambda$ parameter interpolates between high-bias/low-variance ($\lambda=0$) and low-bias/high-variance ($\lambda=1$). PPO uses GAE because it provides smooth, low-variance advantage estimates that make the clipped objective's constraint meaningful — noisy advantages would cause the clip to fire on noise rather than signal.

4. "How is PPO used in RLHF for language model fine-tuning?" — The PPO-trained model (policy) generates text given a prompt (state). The reward model scores the generated text. A KL penalty term prevents the PPO policy from diverging too far from the supervised fine-tuned model, preserving language capabilities while optimizing for human preferences. The PPO update is applied per-token, treating the language model as the policy and the sequence of tokens as a trajectory.

5. "What happens if you set $\epsilon$ in PPO too high or too low?" — Too low ($\epsilon < 0.05$): the policy changes extremely slowly, hardly improving from the initial policy. Too high ($\epsilon > 0.5$): the clip rarely activates, and PPO degenerates into a vanilla policy gradient with potentially destructive updates. The standard value $\epsilon=0.2$ works well across most environments — it's large enough to allow meaningful improvement but tight enough to prevent collapse.

6. "Why does PPO use multiple epochs of minibatch SGD on the same trajectory data?" — PPO reuses each trajectory for $K$ inner gradient steps (typically 3-10), improving sample efficiency. This is safe because the clipped objective prevents the policy from exploiting the stale data — the clip limits how much each sample can influence the update per iteration. Without the clip, multiple epochs would use stale advantages and cause policy collapse.

7. "What is the role of the value function in PPO? How is it trained?" — The value function provides the baseline for advantage estimation in GAE. It's trained with MSE loss against the GAE returns. The value function must be accurate enough that the advantages (returns minus baseline) are informative. In practice, the value function and policy share most network parameters, and the value function loss coefficient $c_1$ (typically 0.5) balances both objectives.

8. "How does PPO handle the KL divergence constraint implicitly vs explicitly?" — TRPO uses an explicit KL constraint solved with conjugate gradient. PPO handles it implicitly through the clip: the clip range $(1-\epsilon, 1+\epsilon)$ maps approximately to an implicit KL trust region. For small changes, the relationship between clipping and KL is roughly $D_{KL} \approx \epsilon^2 / 2$ for symmetric bounds. The clip is a simpler, cheaper way to enforce a similar constraint.

## Common Mistakes & Misconceptions

- **Forgetting to use the old policy log-probabilities**: The probability ratio needs $\pi_{\theta_{\text{old}}}(a \mid s)$ — the log-probs from before the update. These must be stored during trajectory collection and held fixed during the inner epochs. A common bug is accidentally recomputing old log-probs with the updated policy.

- **Applying the clip to the advantage itself instead of the ratio**: The clip is $r_t(\theta) \hat{A}_t$ clipped to $[(1-\epsilon)\hat{A}_t, (1+\epsilon)\hat{A}_t]$, not $\hat{A}_t$ clipped independently. The ratio multiplies the advantage, and the clip constrains how much the ratio can amplify or dampen the advantage.

- **Setting $\lambda$ in GAE incorrectly**: $\lambda$ and $\gamma$ serve different purposes. $\gamma$ discounts future rewards (reducing horizon). $\lambda$ smooths the advantage estimate (reducing variance). Confusing them is common. $\gamma=0.99$ (long horizon) with $\lambda=0.95$ (moderate smoothing) works for most continuous control tasks.

- **Training the value function without detached targets**: When computing value function loss, target values (GAE returns) should use `detach()` to stop gradients from flowing through the target computation into the policy.

- **Assuming PPO guarantees monotonic improvement**: PPO does *not* have the same monotonic improvement guarantee as TRPO. The clip provides practical stability, not theoretical guarantees. In practice, PPO sometimes collapses policies, typically requiring hyperparameter tuning or reward scaling to recover.

## Connections

- **[Actor-Critic Methods](actor-critic-methods.md)** — PPO is an actor-critic algorithm. The actor is the policy network, the critic is the value network. PPO adds the clipped surrogate objective on top of the standard actor-critic architecture.
- **[RL Fundamentals](rl-fundamentals.md)** — The value functions, advantages, and TD error from RL Fundamentals are the inputs to PPO's loss function. PPO needs the critic to compute advantages via GAE.
- **[Deep Q-Networks](deep-q-networks.md)** — DQN (value-based) and PPO (policy-gradient) are the two dominant deep RL algorithm families. DQN works for discrete actions; PPO works for both discrete and continuous.
- **[RLHF / Post-Training](../../genai/post-training/post-training-pipeline.md)** — PPO is the RL algorithm used in the RLHF pipeline. The reward model replaces the environment, and the KL penalty regularizes against the SFT model.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What problem does the clipped objective in PPO solve?", "options": ["It prevents the learning rate from increasing too fast", "It stops the policy from changing too much in a single update by capping the probability ratio r_t(θ)", "It clips the rewards to prevent extreme values", "It limits the number of gradient steps per iteration"], "correct": 1, "explanation": "The clipped objective prevents destructive large policy updates. It caps the probability ratio r_t(θ) = π_new/π_old to [1-ε, 1+ε]. If a good action would become much more likely (ratio > 1+ε), the objective is capped. If a bad action would become much less likely (ratio < 1-ε), the penalty is capped. This keeps each update within a safe \"trust region\" without needing TRPO&#39;s complex KL constraint."}, {"question": "What does the λ parameter control in Generalized Advantage Estimation (GAE)?", "options": ["The discount factor for future rewards", "The bias-variance trade-off in advantage estimation — λ=0 gives high-bias/low-variance (TD-like) and λ=1 gives low-bias/high-variance (MC-like)", "The learning rate for the value function", "The clipping range for the PPO objective"], "correct": 1, "explanation": "GAE(λ) = Σ (γλ)^l δ_{t+l} where δ_t is the TD error. λ=0 uses only the 1-step TD error (high bias, low variance). λ=1 uses all future TD errors, equivalent to the Monte Carlo return (low bias, high variance). Intermediate values (e.g., λ=0.95) balance the trade-off by exponentially decaying the weight of future TD errors."}, {"question": "How is PPO used in the RLHF pipeline for LLM fine-tuning?", "options": ["PPO generates training data for supervised fine-tuning", "PPO fine-tunes the language model using a reward model as the environment, with a KL penalty to prevent divergence from the SFT model", "PPO replaces the transformer architecture entirely", "PPO is used only for evaluation, not training"], "correct": 1, "explanation": "In RLHF, the language model being fine-tuned is the policy (actor). The reward model scores completions from a preference dataset. PPO optimizes the policy to maximize reward while a KL penalty term D_KL(π_PPO || π_SFT) prevents the model from diverging too far from the supervised fine-tuned base, preserving language generation quality."}, {"question": "What happens if you set the PPO clipping parameter ε = 0?", "options": ["The policy can never change — the update always has ratio exactly 1, so no learning occurs", "The policy updates become the same as TRPO", "The agent converges faster to the optimal policy", "The clipping has no effect and training proceeds as vanilla policy gradient"], "correct": 0, "explanation": "With ε = 0, the clip range is [1, 1], meaning the ratio r_t(θ) is clipped to exactly 1. Since r_t(θ) = π_new/π_old, this forces π_new = π_old. No change in the policy is allowed regardless of the advantage signal. The policy gradient becomes zero, and the agent never learns from experience."}, {"question": "Why does PPO train for multiple epochs on the same trajectory data?", "options": ["To increase the variance of the gradient estimate", "To improve sample efficiency by reusing each trajectory for several gradient steps, which is safe because the clip prevents policy collapse from stale advantages", "To reduce the number of environment interactions needed for trajectory collection", "To ensure convergence to a global optimum"], "correct": 1, "explanation": "PPO typically runs 3-10 epochs of minibatch SGD on each collected trajectory. The clipped objective makes this safe — even though the advantages are computed from the old policy and become \"stale\" after the first epoch, the clip prevents the policy from changing so much that the stale advantages become misleading. This reuses data efficiently without collapsing."}]'></div>

