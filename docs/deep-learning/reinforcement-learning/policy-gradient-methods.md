---
title: "Policy Gradient Methods"
tags:
  - deep-learning
  - reinforcement-learning
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Policy Gradient Methods

## TL;DR

Instead of building a scoring table for every (situation, action) pair, **policy gradient methods** directly adjust the decision-making policy: run it, see how much total reward you collected, and nudge the policy parameters to make the good actions more likely and the bad ones less likely. It's like tuning a recipe by taste — you don't need to analyze every ingredient in isolation, just keep adjusting until it improves. The tricky part is that these adjustments are noisy (one unlucky episode can look like the policy is worse than it is). **PPO (Proximal Policy Optimization)** is the most widely used fix: it limits how much you change the policy in any one update, preventing catastrophically large steps that crash training. PPO is what's used in RLHF — the technique that trains language models to follow human preferences.

## Intuition

Imagine you're tuning a recipe. Value-based methods (Q-learning) build a detailed map of every ingredient combination and then pick the best. Policy gradient methods taste the dish, adjust the recipe slightly, and keep the changes that improve the flavor. You don't need to know every possible combination — just which direction to nudge the parameters.

The challenge: you can't just compute the gradient of "expected reward" because the environment is non-differentiable (you can't backpropagate through a game engine or a physical robot). Instead, you estimate the gradient from samples — run the policy many times, see which trajectories got high reward, and push the policy toward those actions.

## How It Works

### The Policy Gradient Theorem

We want to maximize the expected return under policy $\pi_\theta$:

$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T} \gamma^t R_t\right]$$

<!-- eli5-skip: explained in prose above -->

where $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$ is a trajectory.

The **policy gradient theorem** gives us:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, G_t\right]$$

<!-- eli5-skip: explained in prose above -->

where $G_t = \sum_{k=t}^{T} \gamma^{k-t} R_k$ is the return from time $t$.

???+ eli5 "🧸 Explain Like I'm 5"
    You're training a robot by rewarding the moves that worked. The robot follows a policy **π_θ** — a brain with parameters **θ** that picks the next action from the current state. The objective **J(θ)** is the average total score over many runs, but you can't differentiate through the maze, only watch what happens. The policy-gradient theorem says: run the robot many times and, for each action **aₜ** at state **sₜ**, compute **∇_θ log π_θ(aₜ | sₜ)** — how strongly you'd raise or lower that action's probability. Multiply by the return **Gₜ** (total future reward), and actions that scored well get reinforced while bad ones get suppressed — that's the update to **θ**.
### The Log-Derivative Trick

The derivation relies on a calculus identity:

$$\nabla_\theta \pi_\theta(a \mid s) = \pi_\theta(a \mid s) \nabla_\theta \log \pi_\theta(a \mid s)$$

<!-- eli5-skip: explained in prose above -->

This is just the chain rule: $\nabla \log f = \frac{\nabla f}{f}$, rearranged.

???+ eli5 "🧸 Explain Like I'm 5"
    The clever trick is rewriting the gradient so you never differentiate through the world. You want **∇_θ π_θ(a|s)** — how the probability of action **a** changes with parameters **θ** — but the environment isn't differentiable, only samplable. The identity **∇_θ π = π · ∇_θ log π** (just the chain rule on logarithms) turns that around. The **π** factor means this only matters for actions you actually sampled: you multiply the gradient by the probability of the action that occurred. So instead of backprop through the environment, you just need the gradient of the log-probability of the action you took, weighted by how good the outcome was — estimable straight from samples.
Starting from $\nabla_\theta J(\theta) = \nabla_\theta \mathbb{E}_{\pi_\theta}[G]$:

$$\nabla_\theta J(\theta) = \nabla_\theta \sum_\tau P(\tau \mid \theta) G(\tau) = \sum_\tau \nabla_\theta P(\tau \mid \theta) G(\tau)$$

<!-- eli5-skip: explained in prose above -->

Applying the log-derivative trick converts the gradient of the probability into a form estimable from samples:

$$= \sum_\tau P(\tau \mid \theta) \nabla_\theta \log P(\tau \mid \theta) G(\tau) = \mathbb{E}_{\tau \sim \pi_\theta}[\nabla_\theta \log P(\tau \mid \theta) G(\tau)]$$

<!-- eli5-skip: explained in prose above -->

Since $P(\tau \mid \theta) = \prod_t P(s_{t+1} \mid s_t, a_t) \pi_\theta(a_t \mid s_t)$, the transition probabilities don't depend on $\theta$, so:

$$\nabla_\theta \log P(\tau \mid \theta) = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A trajectory **τ** is just a story of states, actions, and rewards, and its likelihood factors cleanly. Its probability **P(τ|θ)** is the product of the policy's action chances and the environment's transition chances. Taking the log turns that product into a sum: **log P(τ|θ) = Σ log π_θ(aₜ|sₜ) + Σ log P(sₜ₊₁|sₜ, aₜ)**. The environment transitions **P(s'|s,a)** don't depend on **θ** — the maze doesn't care about the robot's brain — so when you differentiate only the policy terms survive: **∇_θ log P(τ|θ) = Σ ∇_θ log π_θ(aₜ|sₜ)**. That's the whole reason the policy gradient needs only your own action probabilities, never the world's dynamics.
```mermaid
graph TD
    A["Want: ∇_θ J(θ)"] --> B["Can't differentiate through environment"]
    B --> C["Log-derivative trick"]
    C --> D["∇_θ π(a|s) = π(a|s) · ∇_θ log π(a|s)"]
    D --> E["Sample trajectories under π_θ"]
    E --> F["Estimate gradient: Σ ∇_θ log π(a_t|s_t) · G_t"]
    F --> G["Update: θ ← θ + α · ∇_θ J(θ)"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### REINFORCE Algorithm

The simplest policy gradient algorithm:

```text
Initialize policy parameters θ
For each episode:
    Generate trajectory τ = (s_0, a_0, r_0, ..., s_T, a_T, r_T) using π_θ
    For each timestep t:
        Compute return G_t = Σ_{k=t}^{T} γ^{k-t} r_k
        Update: θ ← θ + α · ∇_θ log π_θ(a_t | s_t) · G_t
```

**Why it works**: Actions that led to high returns get their probability increased. Actions that led to low returns get their probability decreased. The gradient is an unbiased estimate of $\nabla_\theta J(\theta)$.

### The Variance Problem

REINFORCE works but converges slowly because of high variance. The return $G_t$ varies wildly between episodes — sometimes the same action gets a high return (lucky trajectory), sometimes low (unlucky). This noise makes the gradient estimate unreliable.

**Solution: subtract a baseline.** Instead of using $G_t$ directly, use $G_t - b(s_t)$ where $b(s_t)$ is any function that doesn't depend on the action. This reduces variance without introducing bias:

$$\nabla_\theta J(\theta) = \mathbb{E}\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, (G_t - b(s_t))\right]$$

<!-- eli5-skip: explained in prose above -->

**Why no bias?** The extra term $\mathbb{E}[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \, b(s_t)] = 0$ because $\sum_a \nabla_\theta \pi_\theta(a \mid s_t) \, b(s_t) = b(s_t) \nabla_\theta \sum_a \pi_\theta(a \mid s_t) = b(s_t) \nabla_\theta 1 = 0$.

The best baseline is $b(s_t) = V^{\pi}(s_t)$ — the state value function. This gives us the **advantage function**:

$$A^{\pi}(s_t, a_t) = G_t - V^{\pi}(s_t)$$

<!-- eli5-skip: explained in prose above -->

The advantage measures "how much better was this action than average for this state?" Low variance because $V^{\pi}(s_t)$ is a good predictor of the expected return.

???+ eli5 "🧸 Explain Like I'm 5"
    A baseline subtracts the 'expected' score so only surprisingly good moves get rewarded. The baseline **b(sₜ) = V^π(sₜ)** is the average return you'd expect from this state — like the class average for this test. The advantage **A(s,a) = Gₜ − V^π(sₜ)** then asks whether this action beat that expectation: a student scoring 85 on a hard test (average 60) did great, while 85 on an easy test (average 90) did poorly. Subtracting the baseline centers the signal at zero, so only actions *better than average* get reinforced and *worse-than-average* ones get suppressed — same gradient, far less noise.
### Actor-Critic Methods

REINFORCE with a baseline uses the full return $G_t$ (Monte Carlo). Actor-critic methods go further by using a learned value function to bootstrap (TD-style):

```mermaid
graph LR
    subgraph Actor
        A["π_θ(a|s) — policy"] --> B["Selects actions"]
    end
    subgraph Critic
        C["V_φ(s) — value function"] --> D["Evaluates states"]
    end
    B --> E["Takes action, observes r, s'"]
    E --> F["Compute TD error: δ = r + γV_φ(s') - V_φ(s)"]
    F --> G["Update actor: θ += α · ∇_θ log π_θ(a|s) · δ"]
    F --> H["Update critic: φ += β · ∇_φ (r + γV_φ(s') - V_φ(s))²"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

The **advantage estimate** using TD error: $\hat{A}_t \approx \delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$

This is biased (because $V_\phi$ is approximate) but has much lower variance than the full return.

### Generalized Advantage Estimation (GAE)

GAE balances bias and variance by combining multi-step advantage estimates:

$$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}$$

<!-- eli5-skip: explained in prose above -->

where $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ and $\lambda \in [0, 1]$.

???+ eli5 "🧸 Explain Like I'm 5"
    GAE is a smooth dial between instant feedback and waiting for the whole story. One-step TD (**λ = 0**) looks just one step ahead — quick but rough. Monte Carlo (**λ = 1**) waits until the hiker finishes and measures the real total — accurate but slow. GAE with **λ = 0.95** blends the two: peek a few steps ahead, then lean on the value estimate, like rechecking your prediction every few miles. The **γλ** factor exponentially decays the weight of far-future steps, so recent observations matter more because they're less uncertain — giving one knob that trades bias against variance.
- $\lambda = 0$: $\hat{A}_t = \delta_t$ — low variance, high bias (pure TD)
- $\lambda = 1$: $\hat{A}_t = G_t - V(s_t)$ — high variance, low bias (Monte Carlo)
- $\lambda = 0.95$: typical sweet spot

### PPO: Proximal Policy Optimization

PPO is the most widely used policy gradient algorithm. It solves the core instability problem in policy gradient methods: if the policy changes too much in one update, performance can collapse.

**Clipped surrogate objective:**

$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta) \hat{A}_t, \; \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_t\right)\right]$$

<!-- eli5-skip: explained in prose above -->

where:
- $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ is the probability ratio
- $\hat{A}_t$ is the estimated advantage
- $\epsilon$ is the clipping parameter (typically 0.1 or 0.2)

???+ eli5 "🧸 Explain Like I'm 5"
    PPO stops a single good update from overshooting. The ratio **r(θ) = π_θ(a|s) / π_{θ_old}(a|s)** measures how much louder or quieter you've made this action versus before. If the action was great (**Â > 0**) you want to turn it up, but PPO clips so you can't pass **1 + ε** — a max-volume cap. If it was bad (**Â < 0**) you want to turn it down, but not below **1 − ε** — a minimum volume. The **min** in the formula picks the more conservative of the raw change or the clipped one, preventing one wild adjustment from ruining the whole run — a guardrail that says 'improve, but not too fast.'
```mermaid
graph TD
    subgraph "When Â > 0 (good action)"
        A1["r(θ) increases beyond 1+ε"] --> A2["Clip prevents further increase"]
        A2 --> A3["Policy improvement is bounded"]
    end
    subgraph "When Â < 0 (bad action)"
        B1["r(θ) decreases below 1-ε"] --> B2["Clip prevents further decrease"]
        B2 --> B3["Policy degradation is bounded"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Why clipping works**: When $\hat{A}_t > 0$ (the action was better than expected), the ratio $r_t(\theta)$ wants to increase (make this action more likely). The clip at $1 + \epsilon$ caps how much the policy can change. When $\hat{A}_t < 0$ (the action was worse than expected), the clip at $1 - \epsilon$ prevents the policy from moving too far away. This is an approximation to a trust region — keeping the new policy close to the old one.

**KL penalty variant**: An alternative to clipping adds a KL divergence penalty:

$$L^{\text{KL}}(\theta) = \mathbb{E}_t\left[r_t(\theta) \hat{A}_t - \beta \, D_{\text{KL}}(\pi_{\theta_{\text{old}}} \| \pi_\theta)\right]$$

<!-- eli5-skip: explained in prose above -->

PPO uses clipping instead because it's simpler and doesn't require tuning $\beta$.

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of a hard cap, you could fine the policy whenever it drifts too far. That's what the KL penalty **β · D_KL(π_{θ_old} || π_θ)** does: it measures how different the new policy is from the old one via KL divergence and adds a cost proportional to **β**. Bigger drift, bigger penalty. But now you must tune **β**: too high and the policy can't improve; too low and it changes recklessly. PPO's clipping avoids this entirely — no extra hyperparameter, just a simple cap — which is why clipping became the default for the same safety at less tuning cost.
### From PPO on Games to PPO on Tokens

PPO was originally designed for game environments (Atari, MuJoCo). In RLHF, the "environment" is the language model itself:

| RL Concept | RLHF Mapping |
|-----------|-------------|
| Policy $\pi_\theta$ | Language model with parameters $\theta$ |
| State $s_t$ | The prompt + tokens generated so far |
| Action $a_t$ | The next token chosen from the vocabulary |
| Reward $R$ | Score from the reward model (trained on human preferences) |
| Trajectory | A complete generated response |
| Environment | The token-by-token generation process + reward model |

The KL penalty in RLHF ($D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$) prevents the fine-tuned model from straying too far from the pretrained model, preserving language quality while optimizing for human preferences.

## Key Equations Summary

| Equation | Formula | Purpose |
|----------|---------|---------|
| Policy gradient | $\nabla_\theta J = \mathbb{E}[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) G_t]$ | REINFORCE |
| With baseline | $\nabla_\theta J = \mathbb{E}[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) (G_t - b(s_t))]$ | Variance reduction |
| Advantage | $A(s, a) = G_t - V(s_t)$ or $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ | Actor-critic |
| GAE | $\hat{A}_t = \sum_l (\gamma\lambda)^l \delta_{t+l}$ | Bias-variance tradeoff |
| PPO clip | $L = \mathbb{E}[\min(r_t \hat{A}_t, \text{clip}(r_t, 1\pm\epsilon) \hat{A}_t)]$ | Stable policy updates |

## Code Implementation

### REINFORCE with Baseline on a Bandit

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class BanditEnv:
    """Multi-armed bandit with Gaussian rewards."""
    def __init__(self, n_arms=10):
        self.n_arms = n_arms
        # True mean rewards (unknown to agent)
        self.true_means = np.random.randn(n_arms)

    def step(self, action):
        return np.random.randn() + self.true_means[action]


class PolicyNetwork(nn.Module):
    """Simple policy for bandit: outputs action probabilities."""
    def __init__(self, n_arms):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_arms))

    def forward(self):
        return torch.softmax(self.logits, dim=0)


def reinforce_with_baseline(env, episodes=2000, lr=0.01, gamma=0.99):
    """REINFORCE with learned baseline for a multi-armed bandit."""
    policy = PolicyNetwork(env.n_arms)
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    baseline = 0.0  # Running average baseline
    baseline_lr = 0.01
    rewards_history = []

    for ep in range(episodes):
        # Sample action from policy
        probs = policy()
        action = torch.multinomial(probs, 1).item()

        # Get reward
        reward = env.step(action)
        rewards_history.append(reward)

        # Update baseline (running mean)
        baseline += baseline_lr * (reward - baseline)

        # Policy gradient with baseline
        log_prob = torch.log(probs[action])
        advantage = reward - baseline
        loss = -log_prob * advantage  # Gradient ascent via negative loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return policy, rewards_history


# Run
env = BanditEnv(n_arms=10)
policy, rewards = reinforce_with_baseline(env, episodes=3000)

print("True means:  ", np.round(env.true_means, 2))
print("Learned probs:", np.round(policy().detach().numpy(), 2))
print("Best arm (true):", np.argmax(env.true_means))
print("Best arm (learned):", torch.argmax(policy()).item())
print(f"Average reward (last 500): {np.mean(rewards[-500:]):.2f}")
print(f"Optimal average reward: {np.max(env.true_means):.2f}")
```

### PPO Clipped Objective (PyTorch)

```python
import torch
import torch.nn as nn

def ppo_clipped_loss(log_probs, old_log_probs, advantages, clip_epsilon=0.2):
    """
    Compute PPO clipped surrogate loss.

    Args:
        log_probs: log π_θ(a|s) under current policy
        old_log_probs: log π_θ_old(a|s) under previous policy
        advantages: estimated advantages A_t
        clip_epsilon: clipping parameter (typically 0.1-0.2)
    """
    # Probability ratio r(θ) = π_θ(a|s) / π_θ_old(a|s)
    ratio = torch.exp(log_probs - old_log_probs)

    # Unclipped objective
    surr1 = ratio * advantages

    # Clipped objective
    surr2 = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages

    # Take the minimum (pessimistic bound)
    loss = -torch.min(surr1, surr2).mean()

    return loss


# Example usage
log_probs = torch.randn(64, requires_grad=True)
old_log_probs = log_probs.detach()  # Fixed from previous iteration
advantages = torch.randn(64)

loss = ppo_clipped_loss(log_probs, old_log_probs, advantages)
loss.backward()

print(f"PPO loss: {loss.item():.4f}")
```

## Interview Angle

**What interviewers ask:**

1. "Derive the policy gradient." — Start from $J(\theta) = \mathbb{E}_{\pi_\theta}[G]$. Want $\nabla_\theta J$. Can't differentiate through the environment. Use the log-derivative trick: $\nabla_\theta \pi = \pi \cdot \nabla_\theta \log \pi$. This converts the gradient of an expectation into an expectation of a gradient, estimable from samples. Result: $\nabla_\theta J = \mathbb{E}[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \, G_t]$.

2. "Why does PPO clip?" — Without clipping, a large policy update can make the new policy very different from the one that collected the data. If the advantage estimate is wrong (which it always is, somewhat), a large update amplifies the error. Clipping bounds the probability ratio $r(\theta)$ to $[1-\epsilon, 1+\epsilon]$, approximating a trust region. This prevents catastrophically bad updates while still allowing meaningful improvement.

3. "What's the difference between REINFORCE and actor-critic?" — REINFORCE uses the full Monte Carlo return $G_t$ (unbiased, high variance). Actor-critic uses a learned value function to bootstrap, computing advantages as $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ (biased, low variance). Actor-critic is generally preferred because the variance reduction outweighs the small bias.

4. "Why not just use Q-learning for everything?" — Q-learning struggles with continuous action spaces (the $\max_a$ over a continuous set is expensive), stochastic policies (Q-learning is inherently deterministic), and environments where the policy is the natural parameterization (e.g., RLHF over a vocabulary of 50K tokens). Policy gradient methods handle all of these naturally.

5. "Explain RLHF to someone who knows RL but not LLMs." — The policy is a language model. Each "action" is choosing the next token. The "environment" is the text generation process. A reward model (trained on human comparisons of which response is better) scores complete responses. PPO fine-tunes the language model to maximize reward while staying close to the original model (KL penalty). It's like training a game-playing agent, but the game is "generate helpful text."

6. "Why is the advantage function better than raw returns?" — Raw returns $G_t$ have high variance because they depend on all future rewards, including noise. The advantage $A(s,a) = G_t - V(s)$ subtracts the expected return, centering the signal around zero. This means only actions that are *better than average* get reinforced, and *worse-than-average* actions get suppressed. Same gradient expectation, much lower variance.

7. "What is GAE and why does $\lambda$ matter?" — GAE computes advantages as an exponentially-weighted sum of $n$-step TD errors. $\lambda = 0$ gives pure TD (high bias, low variance). $\lambda = 1$ gives Monte Carlo (low bias, high variance). $\lambda = 0.95$ is the default because it balances the two. Think of it as choosing how far ahead to look before trusting the value function estimate.

**What they look for:**

- Can you derive the policy gradient from first principles?
- Do you understand the bias-variance tradeoff in advantage estimation?
- Can you explain why PPO is stable (clipping ≈ trust region)?
- Do you know the mapping from RL concepts to RLHF?

## Common Mistakes & Misconceptions

- **Forgetting that policy gradient is on-policy**: REINFORCE and PPO require data collected from the current policy. You can't reuse old trajectories without importance sampling corrections (which PPO's clipping approximates).
- **Thinking the log-derivative trick introduces approximation**: It's exact — it's a calculus identity. The approximation comes from using finite samples to estimate the expectation.
- **Confusing the advantage with the return**: The advantage $A(s,a)$ measures how much better an action is *compared to the average action in that state*. The return $G_t$ measures the total reward. Advantage is zero-mean; return is not.
- **Assuming PPO's clipping is the same as a hard constraint**: Clipping doesn't prevent the policy from changing — it just makes the objective stop rewarding changes beyond $\epsilon$. The actual policy ratio can exceed $[1-\epsilon, 1+\epsilon]$; it just doesn't get gradient signal to go further.
- **Not understanding why RLHF needs a KL penalty**: Without it, the language model would "hack" the reward model — generating text that scores high on reward but is incoherent or repetitive. The KL penalty keeps the fine-tuned model close to the pretrained model, preserving language quality.

## Connections

- **[RL Fundamentals](rl-fundamentals.md)** — Value-based methods (Q-learning) vs. policy-based methods. Both are model-free; they differ in what they parameterize.
- **[Multi-Armed Bandits](multi-armed-bandits.md)** — Contextual bandits are one-step MDPs; policy gradient methods apply to them directly.
- **[Preference Optimization](../../genai/post-training/preference-optimization-advanced.md)** — DPO (Direct Preference Optimization) reformulates RLHF without PPO, avoiding the reward model entirely. Understanding PPO helps you understand what DPO is replacing.
- **[RLHF Pipeline](../../genai/post-training/post-training-pipeline.md)** — The full post-training pipeline that uses PPO as one of its stages.

## Where to go next

- Continue your journey with [RL Fundamentals](rl-fundamentals.md)
- Explore [Multi-Armed Bandits](multi-armed-bandits.md)
- See [Preference Optimization](../../genai/post-training/preference-optimization-advanced.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the log-derivative trick used for in policy gradient methods?", "options": ["To compute the gradient of the value function", "To convert the gradient of a probability into a form estimable from samples: ∇_θ π = π · ∇_θ log π", "To normalize the reward signal", "To ensure the policy outputs valid probabilities"], "correct": 1, "explanation": "The log-derivative trick (a calculus identity) lets us express ∇_θ π_θ(a|s) as π_θ(a|s) · ∇_θ log π_θ(a|s). This converts the gradient of an expectation into an expectation that can be estimated from sampled trajectories."}, {"question": "Why does subtracting a baseline from the return not introduce bias in REINFORCE?", "options": ["Because the baseline is always zero", "Because E[∇_θ log π(a|s) · b(s)] = 0 when b does not depend on the action", "Because the baseline is computed on a separate dataset", "Because the learning rate cancels out the bias"], "correct": 1, "explanation": "The key identity is Σ_a ∇_θ π_θ(a|s) · b(s) = b(s) · ∇_θ Σ_a π_θ(a|s) = b(s) · ∇_θ 1 = 0. Any function of state only (not action) vanishes in expectation, so subtracting it doesn’’’t change the expected gradient."}, {"question": "In PPO, what happens when the probability ratio r(θ) exceeds 1 + ε for an action with positive advantage?", "options": ["The loss becomes infinite, causing training to crash", "The gradient is zeroed out — the objective stops rewarding further increases in that action’’’s probability", "The advantage is rescaled to compensate", "The policy is reset to the previous checkpoint"], "correct": 1, "explanation": "When r(θ) > 1+ε and A > 0, the clipped term (1+ε)·A becomes smaller than the unclipped term r·A. The min selects the clipped term, which is constant w.r.t. θ, so its gradient is zero. This prevents the policy from making the action even more likely beyond the trust region."}, {"question": "How does RLHF map the RL framework to language model fine-tuning?", "options": ["The state is the reward model score, the action is the loss value", "The policy is the LM, states are prompt+generated tokens, actions are next-token choices, and reward comes from a reward model trained on human preferences", "The environment is the training dataset and the reward is the loss function", "RLHF doesn’’’t use RL — it’’’s supervised learning with preference labels"], "correct": 1, "explanation": "In RLHF: policy = language model π_θ, state = (prompt, tokens so far), action = next token from vocabulary, reward = reward model score on complete response, environment = generation process. PPO fine-tunes the LM to maximize reward while a KL penalty keeps it close to the pretrained model."}, {"question": "What does the λ parameter control in GAE?", "options": ["The discount factor for future rewards", "The learning rate for the advantage estimator", "The bias-variance tradeoff: λ=0 gives pure TD (high bias, low variance), λ=1 gives Monte Carlo (low bias, high variance)", "The clipping threshold for the policy update"], "correct": 2, "explanation": "GAE computes advantages as an exponentially-weighted sum of multi-step TD errors. λ controls how many steps to look ahead: λ=0 uses only 1-step TD (δ_t), λ=1 accumulates all future TD errors (equivalent to G_t - V(s_t)). λ=0.95 is typical."}]'></div>

<div class="flashcard-deck" data-deck-id="policy-gradient-methods" data-cards='[
  {"front": "What is the log-derivative trick used for in policy gradient methods?", "back": "To convert the gradient of a probability into a form estimable from samples: gradient of pi = pi times gradient of log pi."},
  {"front": "Why does subtracting a baseline from the return not introduce bias in REINFORCE?", "back": "Because the expectation of gradient of log pi(a|s) times b(s) equals 0 when b does not depend on the action; the baseline vanishes in expectation."},
  {"front": "In PPO, what happens when the probability ratio r(theta) exceeds 1+epsilon for a positive advantage?", "back": "The objective stops rewarding further increases. The clipped term becomes smaller than the unclipped term, and the gradient becomes zero."},
  {"front": "How does RLHF map the RL framework to language model fine-tuning?", "back": "The policy is the language model, actions are next-token choices, reward comes from the reward model, and the KL penalty prevents drifting from the pretrained model."},
  {"front": "What is the difference between REINFORCE and actor-critic?", "back": "REINFORCE uses full Monte Carlo returns (unbiased, high variance). Actor-critic uses a learned value function to bootstrap (biased, lower variance)."},
  {"front": "What is GAE and what does lambda control?", "back": "GAE computes advantages as an exponentially-weighted sum of n-step TD errors. Lambda=0 gives pure TD, lambda=1 gives Monte Carlo, lambda=0.95 is the typical sweet spot."},
  {"front": "Why is PPO on-policy and why does that matter?", "back": "PPO requires data collected from the current policy. Old trajectories cannot be reused without importance sampling corrections, making PPO less sample-efficient but more stable."}
]'></div>

