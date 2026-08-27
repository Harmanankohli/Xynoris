---
title: "Multi-Agent Reinforcement Learning"
tags:
  - reinforcement-learning
  - multi-agent
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Multi-Agent Reinforcement Learning

## TL;DR

**Multi-Agent RL (MARL)** covers situations where multiple agents are learning simultaneously in the same environment — like a soccer game with an entire AI team. The core difficulty: each agent is essentially trying to learn a moving target, because all the other agents are also changing their behavior at the same time. The practical solution: during **training**, give each agent's coach a bird's-eye view of everything (all agents' positions, all their actions). During **deployment**, each agent only uses what it can locally observe. This separation — learn with global info, act on local info — is what makes the learned strategies realistic. Examples include AI teams in video games, multi-robot coordination, and AI trading systems where multiple bots compete.

## Intuition

You're playing soccer with teammates. You can only see your immediate surroundings (local observation), but during practice (training), the coach can see the whole field and gives advice. The coach knows everyone's position — that's centralized training. During the game (execution), you can only use what you see — decentralized execution. The challenge is that your teammates are also learning. Every time a teammate changes their strategy, the "environment" you experience changes too. MARL algorithms like MADDPG handle this by letting each agent's coach (critic) see the whole field, making learning stable despite everyone changing simultaneously.

```mermaid
graph TD
    subgraph "Centralized Training"
        A["Global State + All Actions"] --> B["Critic 1"]
        A --> C["Critic 2"]
        A --> D["Critic N"]
    end
    subgraph "Decentralized Execution"
        E["Local Obs 1"] --> F["Actor 1"] --> G["Action 1"]
        H["Local Obs 2"] --> I["Actor 2"] --> J["Action 2"]
        K["Local Obs N"] --> L["Actor N"] --> M["Action N"]
    end
    B -->|Advice| F
    C -->|Advice| I
    D -->|Advice| L

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### The Non-Stationarity Problem

In single-agent RL, the environment is stationary — $P(s' \mid s, a)$ doesn't change during training. In multi-agent settings, the transition function for agent $i$ depends on all agents' actions:

$$P(s' \mid s, a_1, a_2, \ldots, a_N)$$


Since other agents' policies $\pi_j$ change during training, the effective transition from agent $i$'s perspective is:

$$P_i(s' \mid s, a_i) = \sum_{a_{-i}} P(s' \mid s, a_i, a_{-i}) \, \prod_{j \ne i} \pi_j(a_j \mid s)$$


This is non-stationary — $\pi_j$ changes, so $P_i$ changes. Standard RL algorithms assume a stationary environment and can diverge in MARL settings.

| Symbol | Meaning |
|---|---|
| $a_i$ | action of agent $i$ |
| $a_{-i}$ | actions of all agents except $i$ |
| $\pi_j$ | policy of agent $j$ |
| $N$ | number of agents |

**Mini-example:** Two agents in a 2×2 grid sharing a goal. Agent A learns to go left while Agent B stays put. After A's policy changes, the "environment" for B changes — the goal is now reached differently. If B updates using standard Q-learning, its old experience (when A stayed put) contradicts new experience (when A moves), potentially causing B's Q-values to oscillate.

???+ eli5 "🧸 Explain Like I'm 5"
    Non-stationarity is like playing catch where your friend keeps changing how they throw. You learn to catch overhand throws, but then your friend switches to underhand. The "game" changed not because the rules changed, but because your friend changed. Each agent's learning creates a shifting environment for every other agent. MARL methods handle this by letting agents see more information during training so they understand that the world is changing because other agents are learning too.

### Centralized Training with Decentralized Execution (CTDE)

CTDE is the dominant paradigm in MARL. During training, a centralized critic has access to all agents' observations and actions. During execution, each agent's actor uses only its local observation:

**Training critic for agent $i$:**

$$Q_i^\mu(s, a_1, \ldots, a_N) = \mathbb{E}\left[ R_i + \gamma Q_i^{\mu'}(s', a_1', \ldots, a_N') \bigg|_{a_j' = \mu_j'(o_j')} \right]$$

**Execution actor for agent $i$:**

$$a_i = \mu_i(o_i)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Think of training a soccer team vs. playing a match. During training (centralized critic),
    the coach can watch ALL players at once — knowing where every player is and what everyone
    does — and score the whole team's strategy Q_i(s, a₁,...,aN). This richer information
    makes learning much more stable. During the actual match (decentralized actor), each player
    only sees what's in front of them and plays independently: a_i = μ_i(o_i). CTDE lets you
    train with full information but deploy with only local information — the learned policies
    internalize the coordination that the centralized critic guided during training.

where $\mu_i$ is the deterministic policy of agent $i$, $o_i$ is its local observation, and $s$ is the full state (available only during training).

### MADDPG (Multi-Agent DDPG)

MADDPG extends DDPG to multi-agent settings using CTDE. Key features:

1. **Centralized critics**: Each agent has a critic $Q_i(s, a_1, \ldots, a_N)$ that sees all actions.
2. **Decentralized actors**: Each agent's actor $\mu_i(o_i)$ sees only its own observation.
3. **Policy ensembles**: Each agent's policy is an ensemble of $K$ sub-policies, regularized by entropy, to improve exploration and prevent overfitting to other agents' specific policies.

The MADDPG critic update:

$$\mathcal{L}(\phi_i) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \left[ \left( Q_i^{\phi_i}(s, a_1, \ldots, a_N) - y_i \right)^2 \right]$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$y_i = r_i + \gamma \, Q_i^{\phi_i'}\left(s', \mu_1'(o_1'), \ldots, \mu_N'(o_N') \right)$$

The actor update uses the deterministic policy gradient:

$$\nabla_{\theta_i} J(\mu_i) = \mathbb{E}_{s \sim \mathcal{D}} \left[ \nabla_{\theta_i} \mu_i(o_i) \, \nabla_{a_i} Q_i^{\phi_i}(s, a_1, \ldots, a_N) \bigg|_{a_i = \mu_i(o_i)} \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    MADDPG extends the standard actor-critic recipe to multi-agent settings. The critic for
    agent i takes EVERYONE's actions as input — so it can learn "my reward depends on what
    you do too." The loss ℒ(φ_i) trains the critic to predict agent i's reward accurately
    (MSE between predicted Q and the TD target y_i). The target y_i uses a frozen copy of
    all agents' target policies to stabilize training. The actor gradient pushes agent i's
    policy toward actions that its own critic scores higher — the critic's joint view
    guides the actor's local decision-making.

| Symbol | Meaning |
|---|---|
| $\phi_i$ | critic parameters for agent $i$ |
| $\theta_i$ | actor parameters for agent $i$ |
| $\mathcal{D}$ | shared replay buffer |
| $\mu_i'$ | target policy for agent $i$ |
| $Q_i^{\phi_i}$ | centralized critic of agent $i$ |

### Cooperative vs Competitive vs Mixed

| Setting | Goal | Typical approach | Example |
|---------|------|-----------------|---------|
| **Cooperative** | Maximize shared reward | Value decomposition (VDN, QMIX), shared rewards | Robot swarm search, traffic light control |
| **Competitive** | Maximize individual reward (zero-sum) | Self-play, opponent modeling, minimax Q-learning | Go, chess, Starcraft |
| **Mixed** | General-sum with both cooperative and competitive elements | CTDE (MADDPG), hierarchical approaches | Multi-player video games, economic markets |

#### Value Decomposition Networks (VDN)

For cooperative settings with a shared global reward, VDN decomposes the global Q-function into a sum of individual Q-functions:

$$Q_{\text{tot}}(s, a_1, \ldots, a_N) = \sum_{i=1}^N Q_i(o_i, a_i)$$

???+ eli5 "🧸 Explain Like I'm 5"
    VDN says: the team's total value is just the sum of each player's individual value. Each
    player i has a Q_i(o_i, a_i) — how good is my action given what I can see? Add them all
    up to get Q_tot. This means each player can make independent greedy decisions (argmax own
    Q_i) and it's guaranteed to also maximize the team total — a huge simplification for
    decentralized execution. The downside: it can't capture synergies where "two players doing
    X together is worth more than their individual X's suggest."

#### QMIX

QMIX relaxes VDN's additive assumption by learning a monotonic mixing network:

$$Q_{\text{tot}}(s, a) = f(Q_1(o_1, a_1), \ldots, Q_N(o_N, a_N); s)$$

???+ eli5 "🧸 Explain Like I'm 5"
    QMIX improves on VDN by mixing individual Q-values nonlinearly instead of just summing.
    The mixing network f takes all Q_i's and the global state s, and combines them with
    nonnegative weights. Nonnegative weights ensure monotonicity: if agent i's individual Q
    goes up (holding others constant), the total Q also goes up. This guarantee means each
    agent can still do greedy local decisions and be consistent with joint-team-optimal
    behavior. But the nonlinear mix lets QMIX capture richer team synergies than VDN's sum.

where $f$ is a neural network with nonnegative weights (ensuring monotonicity: $\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0$), allowing more expressive value decompositions.

### Communication in MARL

Agents can improve coordination by communicating. The **commNet** architecture allows agents to broadcast messages after each step:

$$h_i^{(0)} = f_{\text{enc}}(o_i)$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$h_i^{(1)} = f_{\text{comm}}\left(h_i^{(0)}, \frac{1}{N} \sum_j h_j^{(0)}\right)$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$a_i = f_{\text{dec}}(h_i^{(1)})$$

???+ eli5 "🧸 Explain Like I'm 5"
    CommNet lets agents talk to each other — differentiably. Each agent i first reads its own
    observation and encodes it into a hidden state h_i^(0) (step 1). Then every agent
    broadcasts their hidden state and listens to the average of all others' broadcasts (step 2):
    the communication round mixes in the crowd's signal. Finally, each agent decodes the
    post-communication hidden state into an action (step 3). Because everything is
    differentiable, gradients flow through the communication channel — the encoder, message
    passing, and decoder all train together end-to-end.

The communication channel can be differentiable (trained end-to-end) or discrete (requiring reinforcement learning to learn the communication policy).

### Opponent Modeling

In competitive and mixed settings, agents benefit from modeling opponents. **LOLA** (Learning with Opponent-Learning Awareness) accounts for how the agent's policy affects the opponent's learning update:

$$\nabla_{\theta_i} \approx \frac{\partial J_i}{\partial \theta_i} + \frac{\partial J_i}{\partial \theta_j} \frac{\partial \theta_j}{\partial \theta_i}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Normal policy gradient only asks: "how does my policy change affect my reward directly?"
    LOLA adds a second term that asks: "how does my policy change affect my opponent's LEARNING
    — and thereby affect my future reward?" The extra term ∂J_i/∂θ_j × ∂θ_j/∂θ_i is like
    saying: "I can push you to learn a slightly different policy by changing my behavior, and
    if that helps me, I'll lean into it." This is opponent-aware meta-learning — exploiting
    the fact that opponents are also adapting.

where the second term approximates how changing agent $i$'s policy influences agent $j$'s learning.

## Code Implementation

### MADDPG-style Training on a Simple Environment

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random


class Actor(nn.Module):
    """Decentralized actor: maps local observation to action."""
    def __init__(self, obs_dim, action_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs):
        return self.net(obs)


class CentralizedCritic(nn.Module):
    """Centralized critic: takes all observations and all actions."""
    def __init__(self, n_agents, obs_dim, action_dim, hidden=128):
        super().__init__()
        input_dim = n_agents * (obs_dim + action_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, all_obs, all_actions):
        x = torch.cat([all_obs, all_actions], dim=-1)
        return self.net(x)


class ReplayBuffer:
    """Shared replay buffer for multi-agent experience."""
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state_tuple):
        # state_tuple: (obs_list, action_list, reward_list, next_obs_list, done_list)
        self.buffer.append(state_tuple)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        n_agents = len(batch[0][0])
        # Transpose batch to agent-first
        agents_data = [[] for _ in range(n_agents)]
        all_obs, all_actions, all_next_obs = [], [], []
        rewards = [[] for _ in range(n_agents)]
        dones = [[] for _ in range(n_agents)]

        for obs_list, action_list, reward_list, next_obs_list, done_list in batch:
            all_obs.append(np.concatenate(obs_list))
            all_actions.append(np.concatenate(action_list))
            all_next_obs.append(np.concatenate(next_obs_list))
            for i in range(n_agents):
                rewards[i].append(reward_list[i])
                dones[i].append(done_list[i])
                agents_data[i].append({
                    'obs': obs_list[i],
                    'action': action_list[i],
                    'next_obs': next_obs_list[i],
                })

        return {
            'all_obs': torch.FloatTensor(np.array(all_obs)),
            'all_actions': torch.FloatTensor(np.array(all_actions)),
            'all_next_obs': torch.FloatTensor(np.array(all_next_obs)),
            'rewards': [torch.FloatTensor(r) for r in rewards],
            'dones': [torch.FloatTensor(d) for d in dones],
            'agents': agents_data,
        }

    def __len__(self):
        return len(self.buffer)


class MADDPG:
    """Multi-Agent DDPG with centralized training and decentralized execution."""
    def __init__(self, n_agents, obs_dim, action_dim, lr=1e-3, gamma=0.95, tau=0.01):
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau

        self.actors = [Actor(obs_dim, action_dim) for _ in range(n_agents)]
        self.critics = [CentralizedCritic(n_agents, obs_dim, action_dim)
                        for _ in range(n_agents)]
        self.target_actors = [Actor(obs_dim, action_dim) for _ in range(n_agents)]
        self.target_critics = [CentralizedCritic(n_agents, obs_dim, action_dim)
                               for _ in range(n_agents)]

        # Hard copy target params
        for i in range(n_agents):
            self.target_actors[i].load_state_dict(self.actors[i].state_dict())
            self.target_critics[i].load_state_dict(self.critics[i].state_dict())

        self.actor_optimizers = [
            optim.Adam(self.actors[i].parameters(), lr=lr)
            for i in range(n_agents)
        ]
        self.critic_optimizers = [
            optim.Adam(self.critics[i].parameters(), lr=lr)
            for i in range(n_agents)
        ]

        self.replay = ReplayBuffer()

    def act(self, obs_list, noise_scale=0.1):
        """Execute decentralized policy (inference time)."""
        actions = []
        for i in range(self.n_agents):
            obs_t = torch.FloatTensor(obs_list[i]).unsqueeze(0)
            with torch.no_grad():
                action = self.actors[i](obs_t).squeeze(0).numpy()
            # Add exploration noise
            action += noise_scale * np.random.randn(self.action_dim)
            action = np.clip(action, -1.0, 1.0)
            actions.append(action)
        return actions

    def update(self, batch_size=128):
        """Centralized training update for all agents."""
        if len(self.replay) < batch_size:
            return

        batch = self.replay.sample(batch_size)

        for i in range(self.n_agents):
            all_obs = batch['all_obs']
            all_actions = batch['all_actions']
            all_next_obs = batch['all_next_obs']
            rewards = batch['rewards'][i].unsqueeze(-1)
            dones = batch['dones'][i].unsqueeze(-1)

            # Critic loss
            current_q = self.critics[i](all_obs, all_actions)

            # Target actions for next state
            with torch.no_grad():
                target_actions = []
                for j in range(self.n_agents):
                    agent_obs = torch.FloatTensor(
                        np.array([d['next_obs'] for d in batch['agents'][j]])
                    )
                    target_actions.append(self.target_actors[j](agent_obs))
                target_actions = torch.cat(target_actions, dim=-1)

                target_q = rewards + self.gamma * (1 - dones) * \
                    self.target_critics[i](all_next_obs, target_actions)

            critic_loss = nn.MSELoss()(current_q, target_q)
            self.critic_optimizers[i].zero_grad()
            critic_loss.backward()
            self.critic_optimizers[i].step()

            # Actor loss (centralized critic evaluates decentralized actor)
            actor_obs = torch.FloatTensor(
                np.array([d['obs'] for d in batch['agents'][i]])
            )
            actor_actions = self.actors[i](actor_obs)

            # Build full action tensor replacing agent i's actions
            full_actions = []
            for j in range(self.n_agents):
                if j == i:
                    full_actions.append(actor_actions)
                else:
                    agent_actions_j = torch.FloatTensor(
                        np.array([d['action'] for d in batch['agents'][j]])
                    )
                    full_actions.append(agent_actions_j)
            full_actions = torch.cat(full_actions, dim=-1)

            actor_loss = -self.critics[i](all_obs, full_actions).mean()
            self.actor_optimizers[i].zero_grad()
            actor_loss.backward()
            self.actor_optimizers[i].step()

        # Soft update target networks
        for i in range(self.n_agents):
            for target_param, param in zip(
                self.target_actors[i].parameters(),
                self.actors[i].parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )
            for target_param, param in zip(
                self.target_critics[i].parameters(),
                self.critics[i].parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1 - self.tau) * target_param.data
                )

    def save(self, path):
        torch.save({
            'actors': [a.state_dict() for a in self.actors],
            'critics': [c.state_dict() for c in self.critics],
        }, path)


# Example usage (requires a multi-agent environment):
# from pettingzoo.mpe import simple_spread_v3
# env = simple_spread_v3.parallel_env(N=3)
# maddpg = MADDPG(n_agents=3, obs_dim=env.observation_spaces['agent_0'].shape[0], action_dim=env.action_spaces['agent_0'].shape[0])
```

### Independent Q-Learning (Naive Baseline)

```python
def independent_q_learning(agents, env, episodes=500):
    """Naive independent Q-learning — each agent ignores others.
    
    Often fails due to non-stationarity.
    """
    for ep in range(episodes):
        obs = env.reset()
        done = False
        while not done:
            actions = [agent.act(o) for agent, o in zip(agents, obs)]
            next_obs, rewards, done, _ = env.step(actions)
            for i, agent in enumerate(agents):
                agent.update(obs[i], actions[i], rewards[i], next_obs[i], done)
            obs = next_obs
```

## Interview Angle

1. "What makes MARL fundamentally harder than single-agent RL?" — The non-stationarity problem: each agent's policy changes during training, so the transition function from any single agent's perspective constantly shifts. Standard RL algorithms assume stationarity and can diverge. Additional challenges include the combinatorial explosion of the joint action space, credit assignment in cooperative settings (which agent's action contributed to the reward?), and the need for coordination without explicit communication.

2. "Explain centralized training with decentralized execution (CTDE). Give an example." — During training, each agent's critic has access to global state and all agents' actions, enabling stable learning. During execution, each agent's actor uses only its local observations. Example: autonomous driving — during simulation training, a central critic observes all vehicles' positions, but each car's policy during deployment only uses its own camera and LIDAR data. MADDPG is the canonical CTDE algorithm.

3. "How does MADDPG handle the non-stationarity problem?" — MADDPG uses centralized critics that condition on all agents' actions $(a_1, \ldots, a_N)$. When agent $i$'s critic evaluates $Q_i(s, a_1, \ldots, a_N)$, changes in other agents' policies are reflected in the actions fed to the critic. The critic sees the joint action, so the effective transition remains stationary from its perspective. The actor's gradient is conditioned on other agents' actual actions, not on their learned policies.

4. "Compare VDN, QMIX, and MADDPG for cooperative MARL." — VDN assumes $Q_{\text{tot}} = \sum Q_i$ (simple additive). QMIX relaxes this to $Q_{\text{tot}} = f(Q_1, \ldots, Q_N)$ with a monotonic mixing network (more expressive). MADDPG uses CTDE with continuous actions and individual centralized critics. VDN/QMIX are for cooperative settings with a shared reward; MADDPG handles mixed settings with individual rewards.

5. "What is the credit assignment problem in cooperative MARL? How do value decomposition methods address it?" — When agents share a global reward, it's unclear which agent's action contributed to the reward. VDN and QMIX address this by decomposing the global Q-function into individual agent Q-functions. Each agent receives a "shaped" reward signal through its own $Q_i$, providing individual credit even though the team shares one reward. This resolves the ambiguity by learning per-agent value functions.

6. "How would you design a communication protocol between MARL agents? What trade-offs exist?" — Two approaches: differentiable communication (commNet, IC3Net) where messages pass through differentiable channels and are trained end-to-end with backpropagation — efficient but requires a differentiable medium. Discrete communication where agents learn to send and interpret messages via RL — more realistic but harder to train. Key trade-offs: bandwidth constraints, latency, message interpretability, and robustness to communication failures.

7. "What is self-play and why is it effective in competitive MARL?" — Self-play trains an agent by playing against copies of itself. As the agent improves, its opponents also improve, creating a natural curriculum. This avoids the need for human demonstration data. AlphaGo/AlphaZero used self-play to achieve superhuman performance. The risk is that self-play can converge to policies that exploit the current opponent but fail against different strategies (pathological equilibria), which is addressed by population-based training.

8. "Describe the difference between independent learners and joint action learners in MARL." — Independent learners (IQL, independent PPO) treat other agents as part of the environment and ignore their learning — simple but suffers from non-stationarity. Joint action learners (MADDPG, QMIX) explicitly model the joint action space — more stable but computationally expensive (action space grows exponentially with $N$). CTDE methods offer a middle ground: centralized critics handle joint actions during training, but decentralized actors keep execution tractable.

## Common Mistakes & Misconceptions

- **Treating independent Q-learning as a viable MARL baseline**: Independent Q-learning often fails even in simple multi-agent tasks because each agent's environment is non-stationary (other agents are learning). It can work with extensive hyperparameter tuning, but it's not a reliable baseline for comparing MARL algorithms.

- **Ignoring the exponential growth of the joint action space**: For $N$ agents each with $K$ actions, the joint action space has $K^N$ combinations. For continuous actions, the problem is even worse. Centralized critics in MADDPG scale linearly with $N$, not exponentially, because they take the concatenated action vector as input rather than enumerating all combinations.

- **Assuming CTDE implies global state availability at execution**: CTDE's centralized training can use information not available during execution, but the execution policy must be purely decentralized. A common mistake is accidentally feeding global state to actors at test time or using observations from other agents.

- **Confusing cooperative and competitive reward structures**: In cooperative MARL, agents share a single reward — the team succeeds or fails together. In competitive (zero-sum) settings, one agent's gain is another's loss. These require fundamentally different algorithms, though some (MADDPG) handle both.

- **Forgetting to handle varying numbers of agents**: Most MARL algorithms assume a fixed number of agents. Real applications often have variable agent counts (e.g., traffic lights that fail, vehicles that enter/leave). This requires attention mechanisms or permutation-invariant architectures.

## Connections

- **[Deep Q-Networks](deep-q-networks.md)** — MADDPG extends DDPG (a DQN variant for continuous actions) to multi-agent settings. The centralized critic uses the same TD learning and target network ideas from DQN.
- **[Actor-Critic Methods](actor-critic-methods.md)** — MARL methods like MADDPG use the actor-critic architecture, with decentralized actors and centralized critics. Understanding A2C/A3C is a prerequisite.
- **[PPO](ppo.md)** — Multi-agent PPO (MAPPO) applies PPO's clipped objective to multi-agent settings with shared or independent critics. PPO's stability benefits carry over, and MAPPO often matches MADDPG performance.
- **[RL Fundamentals](rl-fundamentals.md)** — The Bellman equations, Q-learning, and TD error are the foundation that MARL algorithms build on. The non-stationarity of MARL is a violation of the Markov assumption in single-agent RL.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental challenge that distinguishes MARL from single-agent RL?", "options": ["The environment has more states", "Non-stationarity — each agent&#39;s policy changes during training, making the environment from any single agent&#39;s perspective constantly shift", "MARL requires larger neural networks", "MARL has higher-dimensional observations"], "correct": 1, "explanation": "In MARL, each agent learns simultaneously. As agent B&#39;s policy changes, the transition function that agent A experiences changes too — the environment becomes non-stationary from A&#39;s perspective. Standard RL algorithms like Q-learning assume stationarity and can diverge in MARL settings."}, {"question": "What does CTDE (Centralized Training with Decentralized Execution) mean in practice?", "options": ["The central server executes the actions while agents train locally", "During training, critics access global information (all observations and actions). During execution, actors use only local observations", "All agents share one centralized neural network", "The environment is centralized but the reward is decentralized"], "correct": 1, "explanation": "CTDE is the dominant MARL paradigm. During training (simulation), each agent&#39;s critic observes all agents&#39; states and actions, enabling stable learning despite non-stationarity. During execution (deployment), each agent&#39;s actor uses only its own local observations — no communication or global state needed at inference time."}, {"question": "How does MADDPG address the non-stationarity problem?", "options": ["By freezing other agents&#39; policies during training", "By using a centralized critic that conditions on all agents&#39; observations and actions, making the environment stationary from the critic&#39;s perspective", "By training agents sequentially instead of simultaneously", "By using a shared replay buffer"], "correct": 1, "explanation": "MADDPG&#39;s centralized critic Q_i(s, a_1, ..., a_N) takes all agents&#39; actions as input. Changes in other agents&#39; policies are reflected as changes in the actions fed to the critic, not as changes to the transition function. This makes the effective transition stationary from the critic&#39;s perspective, enabling stable Q-learning."}, {"question": "In a fully cooperative MARL problem with a shared global reward, why can&#39;t each agent simply learn independently with standard Q-learning?", "options": ["Standard Q-learning cannot handle continuous state spaces", "Independent Q-learning fails because each agent&#39;s environment appears non-stationary — other agents&#39; changing policies alter the transition dynamics", "Independent Q-learning requires more memory", "Standard Q-learning doesn&#39;t have a replay buffer"], "correct": 1, "explanation": "In cooperative settings with a shared reward, each agent treats others as part of the environment. As other agents learn and change their policies, the transition function changes. Standard Q-learning assumes stationarity, so the agent&#39;s Q-values become inconsistent with the changing dynamics. This often leads to divergence or poor performance."}, {"question": "What is the key difference between VDN and QMIX value decomposition methods?", "options": ["VDN uses neural networks; QMIX uses linear functions", "VDN assumes Q_total = sum of individual Q_i; QMIX learns a monotonic mixing network that allows more expressive combinations while preserving the Individual-Global-Max property", "VDN is for competitive settings; QMIX is for cooperative settings", "VDN uses MADDPG-style critics; QMIX uses independent learning"], "correct": 1, "explanation": "VDN decomposes the global Q-function as a simple sum: Q_total = Σ Q_i(o_i, a_i). QMIX learns a mixing network f(Q_1, ..., Q_N; s) with nonnegative weights to ensure monotonicity (∂Q_total/∂Q_i ≥ 0). This preserves the Individual-Global-Max property (the joint optimal action is the same as the set of individual optimal actions) while allowing richer interactions between agents."}]'></div>

