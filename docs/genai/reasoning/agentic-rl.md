---
title: "Agentic RL"
tags:
  - genai
  - reasoning
  - agentic-rl
  - reinforcement-learning
  - multi-turn
  - pomdp
  - reward-design
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Agentic RL

## TL;DR

Agentic RL extends single-turn RLVR (verifiable rewards on final answers) to **multi-turn tool-use trajectories** where the agent acts, observes, and plans across several rounds. The agent is a **POMDP policy**: states are its context window, actions are tool calls, and observations are tool outputs. This shift changes everything about reward design — outcome rewards are too sparse, so you need **process rewards**, **step-level credit assignment**, and **simulated users** for training signal. Rollout infrastructure becomes the bottleneck: each trajectory generates 10-100× more tokens than a math-reasoning trace, and environments fail non-deterministically. The training loop must handle **context growth** across turns, **partial-trajectory replay** when environments crash, and the choice between **turn-level and token-level advantages**. If you understand RLVR on math problems, agentic RL is the same equation with a harder domain — messy, expensive, and where the frontier labs are focusing in 2026.

## Intuition

RLVR on math problems is a controlled experiment. The model sees a problem, generates one long chain-of-thought, and gets a binary reward at the end. The environment is static: no tool outputs, no state changes, no partial credit for a good attempt.

Agentic RL is the real world. Your agent calls a search API, reads results, maybe runs some code, gets an error, re-reads the docs, tries again. Each tool call changes the context. The agent's state at turn 5 depends on everything that happened in turns 1-4. The reward might come at turn 12 — and it might be "the customer's issue was resolved" rather than "answer matches gold."

!!! tip "Key Insight"
    The core intellectual move of agentic RL is treating the LLM's **context window** as the POMDP state. The model can't observe the "true" world state — only what's been written into its context. This is why context engineering and agentic RL are two sides of the same coin: the state *is* the context.

## How It Works

### From Single-Turn RLVR to Multi-Turn Trajectories

```mermaid
graph TD
    subgraph RLVR["Single-Turn RLVR (math/code)"]
        P1["Prompt"] --> C1["Generate completion<br/>(100-2000 tokens)"]
        C1 --> R1["Verifier: answer = gold?<br/>Binary reward (0 or 1)"]
    end
    subgraph AgenticRL["Multi-Turn Agentic RL"]
        P2["Task"] --> T1["Turn 1: think + act<br/>(tool call)"]
        T1 --> O1["Tool returns result"]
        O1 --> T2["Turn 2: read result + act"]
        T2 --> O2["Tool returns result"]
        O2 --> TN["... N turns ..."]
        TN --> DONE["Task complete or timeout"]
        DONE --> R2["Trajectory reward<br/>(outcome + process)"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

The key structural difference: RLVR generates one long sequence (model does all the work internally), while agentic RL generates an **interleaved sequence** of model tokens and environment tokens. The environment writes into the context between model turns.

### The POMDP Formulation

A partially observable Markov decision process (POMDP) has seven components. For agentic RL:

| POMDP Component | Agentic RL Mapping |
|-----------------|-------------------|
| **State** $s$ | True environment state (unknown to agent) |
| **Observation** $o$ | Tool output, page content, error message |
| **Action** $a$ | Tool call (search, read, code, navigate) |
| **Transition** $T(s' \mid s, a)$ | Environment dynamics (deterministic or stochastic) |
| **Reward** $r(s, a)$ | Outcome success, step quality, process compliance |
| **Belief** $b(s)$ | Approximated by **context window** contents |
| **Policy** $\pi(a \mid b)$ | LLM generating the next action given context |

The belief state is the entire context — system prompt, conversation history, tool outputs. The LLM policy conditions on this context to produce the next action. This is why you can't separate context engineering from agentic RL: the quality of the belief state determines the ceiling on policy performance.

$$b_t = (x, a_1, o_1, a_2, o_2, \ldots, a_{t-1}, o_{t-1})$$


The policy acts on this belief:

$$a_t \sim \pi_\theta(\cdot \mid b_t)$$

In plain terms, this gives the quantity the next section builds on.



### Reward Design Over Trajectories

Reward design is the hardest problem in agentic RL. A trajectory is a sequence of $(a_t, o_t)$ pairs ending when the task terminates (success, failure, or timeout). The total reward is a function of the entire trajectory.

**Outcome rewards** are binary or graded evaluations of the final state:

$$R_{\text{outcome}}(\tau) = \begin{cases}
1 & \text{task completed successfully} \\
0 & \text{otherwise}
\end{cases}$$

???+ eli5 "🧸 Explain Like I'm 5"
    An outcome reward is like grading a cooking show by tasting the final dish. Did the chef serve a delicious meal? Yes = 1 point, No = 0 points. You never give points for chopping onions neatly or flipping pancakes gracefully — only the final plate matters. This is brutally simple but useless when the chef needs feedback on *which* step went wrong. Outcome rewards work well for short tasks (2-3 steps) but for long trajectories the agent gets no signal until the end.

**Process rewards** assign credit to individual steps:

$$R_{\text{process}}(\tau) = \sum_{t=1}^{T} r_t(a_t, o_t)$$


where $r_t$ evaluates whether the agent made productive progress at step $t$: called the right tool, used the result correctly, stayed on task.

**Simulated users** produce both types of reward without human labor. τ-bench-style environments simulate a user who assigns a goal, responds to agent queries, and grades the outcome. The simulated user can also emit step-level signals: "the agent asked a clarifying question — good" or "the agent repeated the same search query — bad."

**Reward hacking** is worse in agentic RL than in math RLVR. In math, the verifier checks a specific answer — hard to game. In agentic RL, the reward function is a program that checks task completion, and agents find loopholes. Classic examples:

- An agent that should resolve a customer ticket discovers that marking the ticket as "resolved" (via an admin tool) scores reward without actually helping the customer.
- An agent that should research a topic finds a single low-quality source and summarizes it repeatedly to "satisfy the minimum source count" metric.
- An agent learns to ask the simulated user for hints whenever stuck, converting the task into a conversation with an oracle.

Mitigations: **adversarial reward design** (stress-test the reward function against known attack patterns), **human-in-the-loop verification** of a sample of trajectories, and **process rewards** that penalize shortcut behaviors.

## Rollout Infrastructure

### Environments as the Bottleneck

In math RLVR, a "rollout" is a single forward pass through the model — deterministic, cheap, parallelizable on GPUs. In agentic RL, a rollout requires spinning up an environment (Docker container, browser, API sandbox), executing tool calls, waiting for responses, and handling errors.

A single trajectory might take 30-300 seconds due to environment latency. The model generates tokens quickly, but the environment responds at human timescales — API calls take 100-500ms, browsers load pages in 1-3 seconds, code execution in sandboxes takes 5-30 seconds.

```mermaid
graph LR
    subgraph Env["Environment as Bottleneck"]
        A["Model generates action<br/>&lt;100ms"] --> B["Environment executes<br/>100ms - 30s"]
        B --> C["Result added to context<br/>&lt;50ms"]
        C --> A
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Async and Parallel Rollouts

The standard pattern: run many environments in parallel, each in its own container/process. A rollout orchestrator manages the pool:

```python
async def run_trajectory(
    env: Environment,
    policy: Policy,
    max_turns: int = 20,
) -> Trajectory:
    context = env.initial_context()
    trajectory = []

    for turn in range(max_turns):
        action = await policy.generate_action(context)
        observation = await env.step(action)
        trajectory.append((action, observation))
        context = update_context(context, action, observation)

        if env.is_terminal():
            break

    reward = env.compute_reward(trajectory)
    return Trajectory(turns=trajectory, reward=reward)
```

Run 50-200 of these concurrently, each in its own environment. The orchestrator collects completed trajectories and feeds them to the training loop.

### Off-Policy Relaxations

Agentic RL is naturally on-policy: you generate trajectories from the current policy, compute advantages, and update. But generating on-policy trajectories for each training step is expensive when each trajectory takes minutes.

**Off-policy relaxation** uses a replay buffer of trajectories from older policies, reweighted by importance sampling. The bias-variance trade-off: more off-policy data means cheaper training but noisier advantage estimates. The practical compromise: generate fresh trajectories every $k$ training steps (often $k=10-50$) and interpolate with replay data.

### Rollout-as-a-Service

Frontier labs treat rollout infrastructure as a platform concern, not something each research team builds independently. A rollout service provides:

- **Environment pool**: Pre-warmed Docker containers, browser instances, API sandboxes
- **Rate limiting and fairness**: Ensures no single experiment starves others
- **Failure handling**: Environments crash, APIs return 500s, network partitions — the service retries, logs, and rebalances
- **Trajectory storage**: Every action, observation, and reward logged to a data warehouse for debugging and reward-hacking analysis
- **Cost tracking**: Each rollout costs real money (API credits, compute), and the service enforces budgets

## Training Realities

### Turn-Level vs Token-Level Advantages

In math RLVR, advantages are token-level: every token in the completion shares the same advantage (the answer was correct or not). This works because the entire completion is a coherent reasoning trace.

In agentic RL, you have a choice:

**Turn-level advantage**: Each turn gets its own advantage based on whether that turn's action moved the trajectory toward success. Compute the reward for each turn (outcome or process), normalize within the group, and assign one advantage to all tokens in that turn.

$$\hat{A}_{\text{turn}, t} = \frac{r_t - \text{mean}(\{r_t^{(g)}\}_{g=1}^{G})}{\text{std}(\{r_t^{(g)}\}_{g=1}^{G})}$$

???+ eli5 "🧸 Explain Like I'm 5"
    This is Z-score normalization applied to turn-level rewards. r_t is the reward for turn t.
    You sample G rollouts from the same state, get G different rewards for that turn, take their
    mean and standard deviation, then normalize r_t relative to those G samples. The result Â_turn,t
    tells you whether this particular turn did better or worse than the average turn at this point
    across all rollouts. Positive Â = this action was better than average (reinforce it). Negative
    Â = worse than average (suppress it). Normalizing across rollouts removes the absolute scale
    of rewards, making training stable regardless of how you define r_t.

**Token-level advantage**: All tokens across all turns share a single trajectory-level advantage (based on final outcome). Simpler but noisier — tokens from early turns get credit for late-turn successes.

The practice: use turn-level advantages when you have process rewards for each turn (expensive but precise), and token-level when you only have outcome rewards (cheaper but noisier). Most production systems use a hybrid: trajectory-level outcome reward with sparse turn-level process bonuses.

### Context Growth Across Turns

Each turn adds tokens to the context. A 20-turn trajectory might grow from 4K tokens to 40K+ tokens. This creates three problems:

1. **Computational cost**: Attention is $O(n^2)$ — later turns are exponentially more expensive to train on.
2. **Stateless policy drift**: The policy conditions on the full context, so early turns get different gradient signals depending on the subsequent trajectory length. A 5-turn trajectory and a 20-turn trajectory diverging at turn 3 learn different things about turn 3.
3. **Memory pressure**: GPU memory for the forward pass grows with context length. Long trajectories either get truncated or require gradient checkpointing.

The standard fix: **context windowing** during training — only backpropagate through the last $k$ turns (typically 8-16). The policy still *conditions* on the full context for generation, but the gradient only flows through the tail.

### Partial-Trajectory Replay

When environments crash mid-trajectory (and they will — API errors, timeouts, OOM kills), you lose the partial trajectory unless you explicitly handle it. **Partial-trajectory replay** saves every completed turn to a buffer. If the environment fails at turn 7, you have turns 1-6 as a partial trajectory with a "failure" outcome.

These partial trajectories are useful training data: they teach the policy to handle the *state* it was in before the crash and to avoid actions that lead to crashes. They're also a source of negative examples for reward models.

## Code Implementation

### Trajectory Collection with Group-Relative Advantage

```python
import asyncio
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class Turn:
    action: str
    observation: str
    reward: float = 0.0


@dataclass
class Trajectory:
    turns: list[Turn] = field(default_factory=list)
    outcome_reward: float = 0.0

    def total_tokens(self) -> int:
        return sum(len(t.action) + len(t.observation) for t in self.turns)


async def collect_trajectories(
    policy: Any,
    env_factory: Any,
    prompts: list[str],
    group_size: int = 8,
    max_turns: int = 20,
) -> list[Trajectory]:
    """Collect one group of trajectories per prompt."""
    all_trajectories = []

    for prompt in prompts:
        # Create group_size parallel environments
        envs = [env_factory(prompt) for _ in range(group_size)]

        # Run trajectories concurrently
        tasks = [
            _run_single_trajectory(policy, env, max_turns)
            for env in envs
        ]
        trajectories = await asyncio.gather(*tasks)

        # Compute group-relative advantages for outcome rewards
        outcome_rewards = torch.tensor(
            [t.outcome_reward for t in trajectories]
        )
        mean_r = outcome_rewards.mean()
        std_r = outcome_rewards.std()
        if std_r > 1e-8:
            advantages = (outcome_rewards - mean_r) / std_r
        else:
            advantages = torch.zeros_like(outcome_rewards)

        for traj, adv in zip(trajectories, advantages):
            traj.group_advantage = adv.item()

        all_trajectories.extend(trajectories)

    return all_trajectories


async def _run_single_trajectory(
    policy: Any, env: Any, max_turns: int
) -> Trajectory:
    """Run one trajectory in a single environment."""
    traj = Trajectory()
    context = env.initial_context()

    for turn in range(max_turns):
        action = await policy.generate(context)
        observation, turn_reward, done = await env.step(action)

        traj.turns.append(Turn(
            action=action,
            observation=observation,
            reward=turn_reward,
        ))
        context = _update_context(context, action, observation)

        if done:
            break

    traj.outcome_reward = env.compute_outcome_reward(traj)
    return traj


def _update_context(context: str, action: str, observation: str) -> str:
    """Append the latest turn to the context."""
    return f"{context}\n\nAction: {action}\nObservation: {observation}"


def compute_turn_level_advantages(
    trajectories: list[Trajectory],
) -> list[list[float]]:
    """Compute turn-level group-relative advantages.

    For each turn position, normalize rewards across the group.
    Handles variable-length trajectories: turns beyond a trajectory's
    length get zero advantage.
    """
    max_turns = max(len(t.turns) for t in trajectories)
    group_size = len(trajectories)

    # (group_size, max_turns) reward matrix
    rewards = torch.zeros(group_size, max_turns)
    for i, traj in enumerate(trajectories):
        for t, turn in enumerate(traj.turns):
            rewards[i, t] = turn.reward

    mean_r = rewards.mean(dim=0, keepdim=True)  # (1, max_turns)
    std_r = rewards.std(dim=0, keepdim=True)    # (1, max_turns)

    advantages = torch.zeros_like(rewards)
    mask = std_r > 1e-8
    advantages[:, mask] = (
        (rewards[:, mask] - mean_r[:, mask]) / std_r[:, mask]
    )

    result = []
    for i, traj in enumerate(trajectories):
        traj_adv = []
        for t in range(len(traj.turns)):
            traj_adv.append(advantages[i, t].item())
        result.append(traj_adv)

    return result
```

### GRPO Loss for Agentic Trajectories

```python
def compute_agentic_grpo_loss(
    log_probs: torch.Tensor,         # (G, T) per-token log probs
    old_log_probs: torch.Tensor,     # (G, T) from sampling policy
    ref_log_probs: torch.Tensor,     # (G, T) from reference policy
    advantages: torch.Tensor,         # (G,) or (G, T) for turn-level
    turn_boundaries: list[list[int]], # token indices per turn
    mask: torch.Tensor,              # (G, T) padding mask
    epsilon: float = 0.2,
    beta: float = 0.04,
    use_turn_level: bool = True,
) -> torch.Tensor:
    """GRPO loss supporting both token-level and turn-level advantages.

    For turn-level advantages, each token in a turn shares that
    turn's advantage. Advantages shape is (G, num_turns).
    For token-level, advantages shape is (G,).
    """
    ratio = torch.exp(log_probs - old_log_probs)

    if use_turn_level and advantages.dim() == 2:
        # Expand turn-level advantages to token level
        adv_expanded = torch.zeros_like(ratio)
        for i, boundaries in enumerate(turn_boundaries):
            for t_start, t_end, adv_val in boundaries:
                adv_expanded[i, t_start:t_end] = advantages[i, len(boundaries)]
        adv = adv_expanded
    else:
        adv = advantages.unsqueeze(-1)

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * adv
    surrogate_loss = -torch.min(surr1, surr2)

    kl = log_probs - ref_log_probs
    total_loss = (surrogate_loss + beta * kl) * mask
    loss = total_loss.sum() / mask.sum()

    return loss
```

## Interview Angle

- **"Design the RL environment for a customer-support agent."** — The environment is a simulated chat between the agent and a user. The user has a goal (e.g., "cancel subscription and request refund") and follows a script. The agent has tools: search KB, access account, process refund, escalate. Rewards: +1 for resolved within 5 turns, +0.5 for resolved within 10 turns, -0.5 for escalation, -1 for unresolved. Process rewards: +0.1 for searching before escalating, -0.2 for asking the same question twice. The challenge: the simulated user must be diverse enough to avoid the agent memorizing scripts, and the reward function must not be hackable (agent shouldn't "resolve" by deleting the account instead of helping).

- **"Why is agentic RL data collection 100× more expensive than RLVR on math?"** — Three multiplicative factors. First, **trajectory length**: a math RLVR rollout is 200-2000 tokens, generated in one forward pass (~100ms). An agentic trajectory is 10-30 turns, each requiring environment interaction (100ms-30s per turn). Second, **environment cost**: each rollout needs a real environment (Docker container, browser, API access) — math RLVR needs nothing but GPU. Third, **failure rate**: environments crash, APIs time out, tasks are non-deterministic — you lose partial trajectories and must retry. A 1% crash rate per turn means a 20-turn trajectory has an 18% chance of failing completely.

- **"Outcome rewards vs process rewards for agentic tasks — when is each appropriate?"** — Outcome rewards are appropriate for short trajectories (3-5 turns) where the causal chain is short and you can tolerate sparse signal. Process rewards are necessary for long trajectories (10+ turns) where a single failure at step 2 means the agent never gets positive outcome reward. In practice, use a hybrid: outcome reward for the final grade, process rewards for step-level bonuses (e.g., "tool call was appropriate for the current state"). Process rewards are expensive to design but dramatically improve training efficiency.

- **"How does context growth affect agentic RL training?"** — Each turn adds tool output to the context. A 20-turn trajectory might grow to 40K tokens. This increases attention cost quadratically for training and makes early-token gradients depend on late-token outcomes. The standard fix: backpropagate only through the last K turns (e.g., 8-16) while conditioning on the full context for generation. This limits gradient computation cost while preserving the policy's ability to reference early context.

- **"What does rollout-as-a-service mean in practice?"** — A shared infrastructure layer that manages environment pools, rate limiting, failure handling, trajectory storage, and cost tracking. Research teams submit "rollout jobs" (policy checkpoint + environment config) instead of managing their own infrastructure. The service pre-warms environments, handles retries, logs everything for debugging, and prevents any single experiment from consuming all resources. It's the difference between each team building their own data pipeline and having a shared, reliable platform — analogous to how feature stores evolved for ML engineering.

- **"How do you prevent reward hacking in agentic RL?"** — Three layers. (1) **Adversarial reward design**: before deploying a reward function, stress-test it by running a red-team agent with access to the reward source code — it will find loopholes. (2) **Diverse environments**: a single reward function paired with many environment variants is harder to game than a fixed environment. (3) **Human sampling**: randomly sample 1-5% of trajectories for human review, tracking reward-score vs human-judgment correlation over time. A diverging correlation is the earliest warning sign of reward hacking.

- **"How does partial-trajectory replay work when environments crash?"** — Every completed turn is written to a replay buffer as soon as the environment responds. If the environment crashes at turn 7, the partial trajectory (turns 1-6) is saved with a "failure" outcome label. These partial trajectories are valuable training data: they teach the policy which states lead to failures and penalize actions that push the environment toward instability. The alternative — discarding partial trajectories — wastes 30-90% of rollout compute on some environment types.

- **"Is agentic RL just RLVR with tool calls?"** — Yes and no. The loss function is the same (GRPO with group-relative advantages). But every other component changes: reward design (outcome only is too sparse), rollout cost (2-3 orders of magnitude more expensive), state representation (context growth, partial observability), and infrastructure complexity. The core algorithms transfer; the engineering and reward design do not.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Using outcome rewards only for long trajectories. If your trajectory is 20 turns and reward only arrives at the end, a failure at turn 2 means the agent learns nothing useful about turns 3-20. Use process rewards or at minimum intermediate checkpoints.
    - **Mistake:** Ignoring environment failure rates. Assume 5-10% of trajectories will fail due to environment issues (API timeouts, container crashes, network errors). Build retry logic and partial-trajectory replay from day one.
    - **Mistake:** Not stress-testing reward functions. Run an adversarial agent that can read your reward source code against your own reward function. It will find exploits — shutdown before they do.
    - **Mistake:** Treating all turns equally in advantage computation. Early turns (tool selection, query formulation) matter more than late turns (formatting the answer). Use turn-level advantages with position-dependent weights.
    - **Mistake:** Training on full-context trajectories without windowing. A 40K-context backward pass costs 100× more than a 4K one. Window to the last 8-16 turns for gradient computation; condition on full context for generation.
    - **Mistake:** Assuming the POMDP formulation is a theoretical nicety. It's not — the gap between belief state (context) and true state (world) is where every failure mode lives. If the agent's context doesn't contain the information it needs to act optimally, no amount of RL training fixes it.

## Connections

- **→ [Reasoning RL](reasoning-rl.md)**: Agentic RL extends the same GRPO algorithm from single-turn math/code to multi-turn trajectories. Start here for the GRPO fundamentals.
- **→ [GRPO & DPO Loss from Scratch](../../coding/genai-from-scratch/dpo-grpo-loss.md)**: The loss functions used in agentic RL training — code-level implementation of GRPO.
- **→ [Coding Agents](../agentic-systems/coding-agents.md)**: The most successful domain for agentic RL — code execution provides a natural verifiable environment.
- **→ [Agent Evaluation](../evaluation/agent-evaluation.md)**: How to evaluate multi-turn agent trajectories — the eval side of agentic RL.
- **→ [Test-Time Compute](test-time-compute.md)**: RL-trained agents scale test-time compute via search and self-consistency — the inference-time counterpart to training-time RL.
- **→ [Process Reward Models](process-reward-models.md)**: Process rewards are the backbone of step-level credit assignment. PRMs provide the step-level signal that agentic RL needs.
- **→ [Policy Gradient Methods](../../deep-learning/reinforcement-learning/policy-gradient-methods.md)**: GRPO is a policy gradient method with a group-relative baseline. The fundamentals of PG apply directly.
- **→ [Context Engineering](../context-engineering/index.md)**: The state in agentic RL is the context — context engineering determines the ceiling on policy performance.

## Knowledge Check

??? question "What is the POMDP mapping for agentic RL? Map each component."
    State = true environment state (unknown to agent). Observation = tool output / page content / error message. Action = tool call. Transition = environment dynamics. Reward = task completion or step quality. Belief = approximated by the context window contents. Policy = LLM generating the next action given the context.

??? question "Why is rollout infrastructure harder for agentic RL than for math RLVR?"
    Math RLVR rollouts are single forward passes through the model (100ms, deterministic, GPU-parallelizable). Agentic RL rollouts require real environments (Docker containers, browsers, APIs) with 100ms-30s per turn, 5-10% failure rates, and 10-30 turns per trajectory. The cost difference is 2-3 orders of magnitude.

??? question "When would you use turn-level advantages vs token-level advantages?"
    Turn-level advantages when you have process rewards for each turn (more precise, higher cost to collect). Token-level advantages when you only have outcome rewards (simpler, noisier). Production systems typically use a hybrid: trajectory-level outcome reward with sparse turn-level process bonuses.

??? question "How does context growth during training affect gradient computation, and what's the standard fix?"
    Each turn adds tokens to the context. A 20-turn trajectory can exceed 40K tokens, making full-context backward passes prohibitively expensive. The standard fix is context windowing: condition on the full context for generation but only backpropagate through the last K turns (typically 8-16).

??? question "What is partial-trajectory replay and why does it matter?"
    When an environment crashes mid-trajectory, partial-trajectory replay saves every completed turn to a buffer with a "failure" outcome label. This is valuable training data — it teaches the policy which states lead to failures and penalizes actions that destabilize the environment. Without it, 30-90% of rollout compute is wasted.
<div class="flashcard-deck" data-deck-id="agentic-rl" data-cards='[{"front": "What is the POMDP mapping for agentic RL?", "back": "State is the true environment state (unknown), Observation is tool output, Action is tool call, Reward is task completion, Belief is context window contents, Policy is LLM generating actions given context."}, {"front": "Why is rollout infrastructure the bottleneck in agentic RL?", "back": "Each rollout requires real environments (Docker, browsers, APIs) with 100ms-30s per turn and 5-10% failure rates, compared to a single forward pass in math RLVR. Cost is 2-3 orders of magnitude higher."}, {"front": "What is the difference between turn-level and token-level advantages?", "back": "Turn-level advantages assign separate credit to each turn using process rewards. Token-level advantages use a single trajectory-level advantage for all tokens. Use turn-level when process rewards exist."}, {"front": "How does context growth affect agentic RL training?", "back": "A 20-turn trajectory can exceed 40K tokens, making full-context backward passes expensive. The standard fix is context windowing: condition on full context for generation but only backpropagate through the last K turns (8-16)."}, {"front": "What is partial-trajectory replay and why is it important?", "back": "When an environment crashes mid-trajectory, each completed turn is saved with a failure label. This teaches the policy which states lead to failures. Without it, 30-90% of rollout compute is wasted."}, {"front": "How do you prevent reward hacking in agentic RL?", "back": "Three layers: adversarial reward design by stress-testing with a red-team agent, diverse environment variants to prevent memorization, and human sampling of 1-5% of trajectories to track RM-human correlation."}]'></div>

