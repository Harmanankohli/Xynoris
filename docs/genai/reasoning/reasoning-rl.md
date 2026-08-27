---
title: "Reasoning RL"
tags:
  - genai
  - reasoning
  - rlhf
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Reasoning RL

## TL;DR

Reasoning models are trained using **Reinforcement Learning from Verifiable Rewards (RLVR)** — RL where the reward signal comes from checking whether the answer is objectively correct (math solutions, code test cases), not from human preferences. The dominant algorithm is **Group Relative Policy Optimization (GRPO)**, introduced by DeepSeek-R1, which replaces PPO's learned value network with a **group-relative baseline** computed from multiple sampled completions. This is simpler, more stable, and more memory-efficient than PPO. The training produces emergent behaviors — long chains of thought, self-verification, backtracking — that were never explicitly programmed. Key challenges: reward hacking (the model games the verifier), length exploitation (longer ≠ better), and designing rewards for non-verifiable domains.

## Intuition

Think of training a dog. **RLHF** is like training with a human judge — the dog does tricks, a human says "good boy" or "no," and the dog learns what the human likes. The problem: humans are inconsistent and expensive. **RLVR** is like training with an automatic obstacle course — the dog runs through it, sensors detect whether each obstacle was cleared, and the reward is objective. No human needed, and the signal is perfectly consistent.

**GRPO** adds a twist: instead of one dog at a time, you run 8 dogs through the same obstacle course simultaneously. Each dog's reward is judged relative to the group average — if most dogs fail but one succeeds, that one gets a big bonus. This "group relative" baseline is cheaper than training a separate judge (value network) to predict what "average" looks like.

!!! tip "Key Insight"
    GRPO's genius is replacing the value network (expensive, unstable, requires its own training) with a simple group mean. Run $G$ samples per prompt, compute their rewards, normalize within the group. The variance of the gradient estimate drops because the baseline adapts to each prompt's difficulty.

## The RLVR Recipe

### What Makes It "Verifiable"

The reward signal must be **objectively checkable**:

| Domain | Verifier | Reward Signal |
|--------|----------|---------------|
| Math | Execute solution, check answer | Binary: 1 if correct, 0 if wrong |
| Code | Run test cases | Fraction of tests passing |
| Logic | Proof checker | Binary: proof valid or not |
| Science | Closed-form answer | Binary: match gold answer |
| Open-ended | LLM judge | Soft: rubric-based score (weaker) |

The key insight from DeepSeek-R1: **binary verifiable rewards are enough**. You don't need a fancy learned reward model — just check if the answer is correct. The RL algorithm figures out the reasoning path.

### The R1 Training Pipeline

```mermaid
graph TD
    A["Base Model: DeepSeek-V3"] --> B["Stage 1: Cold Start SFT"]
    B --> C[Small set of long CoT examples]
    C --> D["Stage 2: RLVR with GRPO"]
    D --> E["Binary rewards: answer correct?"]
    E --> F{Emergent behaviors}
    F --> G[Long chain-of-thought]
    F --> H[Self-verification]
    F --> I[Backtracking on errors]
    F --> J["Reflection (#quot;wait, let me recheck#quot;)"]
    D --> K["Stage 3: Rejection Sampling SFT"]
    K --> L[Filter high-quality RL traces]
    L --> M["Stage 4: RLVR Round 2"]
    M --> N[Final Reasoning Model]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Stage 1 — Cold Start SFT**: A small set of long chain-of-thought examples (written by humans or distilled from an earlier model) teaches the model the *format* of reasoning. Without this, the RL exploration starts from a model that doesn't know how to produce structured reasoning.

**Stage 2 — RLVR with GRPO**: The main training. The model solves math/code problems, gets binary rewards, and learns to reason. This is where emergent behaviors appear.

**Stage 3 — Rejection Sampling SFT**: Filter the RL outputs for high-quality reasoning traces. Use these as SFT data to "lock in" good patterns and reset the policy before the next RL round. This prevents the policy from drifting too far.

**Stage 4 — RLVR Round 2**: A second RL round on the refined policy, often with harder problems.

## GRPO Deep Dive

### Why Not PPO?

PPO for LLMs (as in RLHF) requires:

1. **A value network** (critic): Same size as the policy model. Doubles memory requirements.
2. **Advantage estimation** via GAE: Requires storing full trajectories and computing discounted returns.
3. **Clipped surrogate loss**: Standard PPO clipping.

Problems for reasoning:
- The value network must predict the expected reward for a *partial reasoning trace* — extremely hard because reasoning is long and variable-length.
- Value network training is unstable for long sequences (hundreds to thousands of tokens).
- Memory cost: you need 4 models in memory (policy, reference, value, reward) instead of 3.

### GRPO: The Group-Relative Baseline

GRPO eliminates the value network entirely. For each prompt $x$, sample $G$ completions $\{y_1, \ldots, y_G\}$ from the current policy. Compute rewards $\{r_1, \ldots, r_G\}$. The advantage for each sample is.

$$\hat{A}_i = \frac{r_i - \text{mean}(\{r_1, \ldots, r_G\})}{\text{std}(\{r_1, \ldots, r_G\})}$$


That's it. The group mean is the baseline. No value network needed.

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of grading each answer in isolation, grade it relative to its siblings. For each prompt, generate a group of answers (say 8) and score each one. The advantage for any given answer = (its reward − the group's average) ÷ the group's spread. An answer scoring 9 when the group average is 5 gets a strong positive push; an answer scoring 3 gets pushed down. The baseline is always the current group — so if this prompt is hard and everyone scores low, even a score of 4 might be a "good" answer relative to siblings averaging 2. No separate value network to train; just compare answers within each group.

### The Full GRPO Loss

The GRPO loss combines clipped policy gradient with KL regularization against the reference policy.

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} \left[ \min\left( \frac{\pi_\theta(y_i|x)}{\pi_{\text{old}}(y_i|x)} \hat{A}_i, \ \text{clip}\left(\frac{\pi_\theta(y_i|x)}{\pi_{\text{old}}(y_i|x)}, 1-\epsilon, 1+\epsilon\right) \hat{A}_i \right) - \beta \, D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right]$$


where:
- $\pi_\theta$ is the current policy, $\pi_{\text{old}}$ is the policy that generated the samples
- $\hat{A}_i$ is the group-relative advantage (no value network!)
- $\epsilon$ is the PPO clipping parameter (typically 0.1–0.2)
- $\beta$ is the KL penalty coefficient
- $\pi_{\text{ref}}$ is the reference policy (frozen copy from before RL)

The KL term prevents the policy from drifting too far from the reference model, maintaining language quality and preventing collapse.

???+ eli5 "🧸 Explain Like I'm 5"
    The GRPO loss has two safety guardrails. First: clipping limits how far the model can shift its probabilities in one step — so a single bad batch can't make the model lurch wildly. Second: a KL penalty measures how far the model has drifted from the original frozen reference model and pulls it back if it strays too far (preventing collapse into nonsense). On top of these guardrails, the group-relative advantage score from the previous step decides the direction of updates: answers that beat the group average get reinforced, those that fall below get reduced. The result: safe, stable exploration.

### Token-Level Decomposition

In practice, the loss is computed per-token:

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \left[ \min\left( \rho_t \hat{A}_i, \ \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) \hat{A}_i \right) - \beta \, \text{KL}_t \right]$$


where $\rho_t = \frac{\pi_\theta(y_{i,t}|x, y_{i,<t})}{\pi_{\text{old}}(y_{i,t}|x, y_{i,<t})}$ is the per-token probability ratio.

### GRPO vs PPO Comparison

| Aspect | PPO | GRPO |
|--------|-----|------|
| Value network | Required (same size as policy) | Not needed |
| Baseline | Learned value function $V(s)$ | Group mean reward |
| Memory | 4 models (policy, ref, value, reward) | 3 models (policy, ref, reward) |
| Advantage | GAE over trajectory | Group-relative normalization |
| Stability | Value network can diverge | More stable (no learned baseline) |
| Long sequences | Value estimation hard for long CoT | No value estimation needed |

## Emergent Behaviors

When trained with RLVR, models develop behaviors that were never explicitly programmed:

### Long Chain-of-Thought

The model learns to generate hundreds of tokens of reasoning before answering. This emerges because longer reasoning leads to higher rewards on hard problems — the RL algorithm discovers that "thinking more" is a successful strategy.

### Self-Verification

The model spontaneously checks its own work:

```text
Let me verify: if x = 5, then 2x + 3 = 13. Yes, that matches the equation. ✓
```

This emerges because self-verification catches errors, leading to higher rewards.

### Backtracking

The model recognizes when its reasoning has gone wrong and starts over:

```text
Wait, that doesn't seem right. Let me try a different approach.
```

This is remarkable — the model learns to abandon failed reasoning paths, a behavior associated with deliberate problem-solving.

### Length Hacking and Mitigation

**The problem**: The model learns that longer answers tend to get higher rewards (correlation, not causation). It starts producing verbose, repetitive reasoning that adds no value.

```text
# Length hacking example
The answer is 5. Let me explain why. First, we note that... 
Actually, let me start over. The problem asks us to find x...
Let me verify this by checking... Yes, x = 5. Let me also verify...
(Note: the actual reasoning was 20 tokens; the rest is padding)
```

**Mitigations**:
1. **Length penalty**: Subtract a term proportional to answer length from the reward.
2. **Length-controlled sampling**: Ensure the group includes both short and long completions.
3. **Reward normalization by length**: Normalize rewards by answer length before computing advantages.
4. **Constrained generation**: Set a maximum thinking token budget.

## Reward Design

### Binary Verifiable Rewards

The simplest and most effective for math/code:

$$r(x, y) = \begin{cases} 1 & \text{if answer}(y) = \text{gold}(x) \\ 0 & \text{otherwise} \end{cases}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The binary verifiable reward is brutally simple: get the final answer exactly right and score 1; everything else scores 0. No partial credit, no style points, no subjective judgment. If the model writes "42" and the answer is "42" — reward. If the model writes "43" or even "42.0" — no reward. This is harsh but unchallengeable: the verifier can't be tricked by clever-sounding reasoning. The catch is that nine perfect reasoning steps followed by one wrong conclusion still scores zero — which is why this only works cleanly for tasks with objectively verifiable answers like math and code.

**Pros**: No reward model training, no reward hacking (hard to game a binary signal), perfectly consistent.
**Cons**: Only works for domains with objective answers. No credit for "almost correct" reasoning.

### Learned Reward Models

Train a reward model on human preferences or correctness labels:

$$r_\phi(x, y) = \sigma(f_\phi(x, y))$$

where $f_\phi$ is a Transformer that takes the question and full response and outputs a scalar logit.

**Pros**: Works for open-ended domains (writing, analysis). Can provide soft rewards.
**Cons**: Subject to reward hacking (model finds adversarial completions that score high but are bad). Requires expensive labeling.

### LLM-as-Judge Rewards

Use a strong LLM to evaluate responses against a rubric:

$$r(x, y) = \text{LLM judge}(x, y, \text{rubric})$$

???+ eli5 "🧸 Explain Like I'm 5"
    The learned reward model r_φ(x,y) = σ(f_φ(x,y)) passes a transformer's scalar output through
    a sigmoid — squashing the raw logit into a 0–1 probability. The transformer f_φ reads the full
    (question, response) pair and outputs one number that summarizes preference. LLM-as-judge
    r(x,y) = LLM_judge(x, y, rubric) skips training a reward model entirely — you just ask a
    strong LLM to score the response against a rubric. The trade-off: trained reward models are
    cheaper to run at scale (one forward pass of a small model) but require preference labels to
    train and are subject to reward hacking. LLM-as-judge is more flexible (no training data) but
    costs a full LLM inference per evaluation and can have its own biases.

The judge LLM scores responses against a predefined rubric. This gives you a reward signal for any domain without training a custom reward model.

**Pros**: Flexible, works for any domain, can encode complex criteria.
**Cons**: Expensive (requires LLM inference for each evaluation), inconsistent (judge LLM has its own biases), subject to position bias and verbosity bias.

### Process Supervision

Reward each reasoning step, not just the final answer:

$$r(x, y) = \sum_{t=1}^{T} r_t(x, y_{\leq t})$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Process Supervision, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

where $r_t$ is the step-level reward. Requires step-level annotations (expensive) or Monte Carlo estimation.

**Monte Carlo step-level annotation**: For each step $t$, roll out $K$ completions from step $t$ to the end. The step reward is the fraction of rollouts that reach the correct final answer:

$$r_t = \frac{1}{K} \sum_{k=1}^{K} \mathbb{1}[\text{answer}(y_{\leq t} \oplus y_t^{(k)}) = \text{gold}(x)]$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Process Supervision, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

The step reward is the proportion of rollouts reaching the correct answer from that partial trajectory.

## Data Considerations

### Problem Difficulty Curriculum

Start with easier problems and gradually increase difficulty. If you start with competition math on day one, the model never gets a reward signal (everything is wrong).

**Pass-rate filtering**: For each problem, estimate the model's current pass rate by sampling $N$ solutions. Only train on problems where the pass rate is between 10% and 90% — too easy teaches nothing, too hard gives no signal.

### On-Policy vs Off-Policy

- **On-policy**: Generate completions from the current policy. More accurate advantage estimates but expensive (must regenerate for each training step).
- **Off-policy**: Use completions from a previous policy. Cheaper but advantages are biased.

GRPO is naturally on-policy — you sample $G$ completions from $\pi_{\text{old}}$ for each training batch. The clipping mechanism handles the slight off-policy-ness between $\pi_{\text{old}}$ and $\pi_\theta$.

## Code Implementation

### GRPO Advantage Computation

```python
import torch

def compute_grpo_advantages(
    rewards: torch.Tensor,  # (G,) rewards for G sampled completions
) -> torch.Tensor:
    """Compute group-relative advantages for GRPO.
    
    Args:
        rewards: Tensor of shape (G,) with rewards for each sampled completion.
    
    Returns:
        advantages: Tensor of shape (G,) with normalized advantages.
    """
    mean_reward = rewards.mean()
    std_reward = rewards.std()
    
    # Avoid division by zero when all rewards are identical
    if std_reward < 1e-8:
        return torch.zeros_like(rewards)
    
    advantages = (rewards - mean_reward) / std_reward
    return advantages

def compute_grpo_loss(
    log_probs: torch.Tensor,        # (G, T) log probs from current policy
    old_log_probs: torch.Tensor,    # (G, T) log probs from sampling policy
    ref_log_probs: torch.Tensor,    # (G, T) log probs from reference policy
    advantages: torch.Tensor,        # (G,) group-relative advantages
    mask: torch.Tensor,              # (G, T) token mask (1 for response tokens)
    epsilon: float = 0.2,            # PPO clipping
    beta: float = 0.04,              # KL penalty coefficient
) -> torch.Tensor:
    """Compute GRPO loss with clipped surrogate and KL penalty.
    
    Args:
        log_probs: Current policy log probabilities per token.
        old_log_probs: Policy that generated the samples.
        ref_log_probs: Frozen reference policy.
        advantages: Group-relative advantages (one per sample).
        mask: Mask for response tokens (exclude prompt/padding).
        epsilon: Clipping parameter.
        beta: KL penalty weight.
    
    Returns:
        Scalar loss to minimize.
    """
    # Per-token probability ratio
    ratio = torch.exp(log_probs - old_log_probs)  # (G, T)
    
    # Expand advantages to (G, 1) for broadcasting
    adv = advantages.unsqueeze(-1)  # (G, 1)
    
    # Clipped surrogate loss (PPO-style)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * adv
    surrogate_loss = -torch.min(surr1, surr2)  # (G, T)
    
    # Per-token KL penalty
    kl = log_probs - ref_log_probs  # (G, T)
    
    # Combine and average over tokens and samples
    total_loss = (surrogate_loss + beta * kl) * mask
    loss = total_loss.sum() / mask.sum()
    
    return loss

# Full GRPO step example
def grpo_training_step(
    policy,
    ref_policy,
    tokenizer,
    prompts: list[str],
    group_size: int = 8,
    epsilon: float = 0.2,
    beta: float = 0.04,
):
    """One GRPO training step for a batch of prompts."""
    all_rewards = []
    all_log_probs = []
    all_old_log_probs = []
    all_ref_log_probs = []
    all_masks = []
    
    for prompt in prompts:
        # Sample G completions from current policy
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(policy.device)
        
        completions = []
        for _ in range(group_size):
            with torch.no_grad():
                output = policy.generate(
                    input_ids,
                    max_new_tokens=2048,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                )
            completions.append(output)
        
        # Compute rewards (binary: answer correct or not)
        rewards = []
        for comp in completions:
            text = tokenizer.decode(comp[0][input_ids.shape[1]:])
            reward = verify_answer(text)  # 1.0 if correct, 0.0 otherwise
            rewards.append(reward)
        
        rewards = torch.tensor(rewards, device=policy.device)
        advantages = compute_grpo_advantages(rewards)
        
        # Compute log probs from current policy, old policy, and reference
        for comp, adv in zip(completions, advantages):
            resp_ids = comp[0][input_ids.shape[1]:]
            mask = torch.ones(len(resp_ids), device=policy.device)
            
            log_p = policy(comp).logits.log_softmax(-1)
            old_log_p = log_p.detach()  # In practice, from the sampling policy
            ref_log_p = ref_policy(comp).logits.log_softmax(-1)
            
            # Gather log probs for the generated tokens
            # (simplified — real implementation indexes correctly)
            all_rewards.append(rewards)
            all_log_probs.append(log_p)
            all_old_log_probs.append(old_log_p)
            all_ref_log_probs.append(ref_log_p)
            all_masks.append(mask)
    
    # Stack and compute loss
    # (simplified — real implementation handles variable lengths)
    loss = compute_grpo_loss(
        torch.stack(all_log_probs),
        torch.stack(all_old_log_probs),
        torch.stack(all_ref_log_probs),
        torch.stack(all_rewards),
        torch.stack(all_masks),
        epsilon,
        beta,
    )
    return loss
```

## Relationship to RLHF and DPO

| Method | Reward Source | Algorithm | Value Network | Use Case |
|--------|-------------|-----------|---------------|----------|
| RLHF | Human preferences | PPO | Yes | Alignment, helpfulness |
| DPO | Human preferences (offline) | Direct optimization | No | Alignment (simpler) |
| RLVR | Verifiable correctness | GRPO | No | Reasoning, math, code |

RLVR doesn't replace RLHF — they solve different problems. RLHF aligns the model to human preferences (style, helpfulness, safety). RLVR trains the model to reason correctly. A complete post-training pipeline uses both: RLHF for alignment, then RLVR for reasoning.

## Interview Angle

- **"Why did GRPO replace PPO for reasoning training?"** — GRPO eliminates the value network, which is expensive (doubles memory), unstable for long sequences (reasoning traces are 1000+ tokens), and hard to train (predicting expected reward for a partial reasoning trace is extremely difficult). GRPO's group-relative baseline is simpler, more stable, and achieves comparable or better results. The group mean provides a prompt-difficulty-aware baseline without any learned component.

- **"How do you prevent reward hacking with an LLM judge?"** — Multiple strategies: (1) Use binary verifiable rewards when possible — hard to hack. (2) Ensemble multiple judges to reduce individual biases. (3) Penalize response length explicitly. (4) Regularly evaluate on held-out test sets with ground truth. (5) Use KL penalty to prevent the policy from drifting too far from the reference model, limiting adversarial exploration. (6) Monitor for degenerate patterns (repetition, format gaming) and add targeted penalties.

- **"What emergent behaviors appear in reasoning RL?"** — Long chain-of-thought (model discovers that thinking more helps), self-verification (model checks its own work), backtracking (model abandons failed reasoning paths), and reflection ("wait, let me reconsider"). These were never explicitly programmed — they emerge because they lead to higher rewards on verifiable tasks. The most surprising: the model learns to say "I'm not sure" and explore alternatives.

- **"Binary rewards vs learned reward models for reasoning?"** — Binary verifiable rewards are preferred when available (math, code) because they're impossible to hack and require no training. Learned RM is necessary for open-ended domains (writing, analysis) but is subject to reward hacking. The trend: push the boundary of verifiability (automated proof checkers, test case generation) rather than relying on learned RM for reasoning.

- **"How does the cold-start SFT phase work?"** — Before RL, you need a small SFT phase to teach the model the *format* of reasoning (long chain-of-thought with structure). Without this, the RL exploration starts from a model that produces short, unstructured outputs — the search space is too vast. The cold-start data is typically 1000–10000 examples of structured reasoning, either written by humans or distilled from an earlier reasoning model.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Confusing RLVR with RLHF. RLVR uses objective correctness rewards (answer right or wrong). RLHF uses subjective human preferences (this response is more helpful). They solve different problems and use different algorithms. Don't apply RLHF thinking to RLVR.
    - **Mistake:** Using learned RM for math/code reasoning. Binary verification is simpler, cheaper, and immune to reward hacking. Only use learned RM when objective verification is impossible.
    - **Mistake:** Ignoring the cold-start SFT phase. Jumping straight to RL from a base model fails because the model doesn't know how to produce structured reasoning. The search space is too large without the format prior.
    - **Mistake:** Not filtering problem difficulty. Training on problems that are too easy (model always gets them right) or too hard (model always gets them wrong) provides no learning signal. Filter to the 10–90% pass-rate range.
    - **Mistake:** Ignoring length hacking. Without length penalties, the model learns that longer = more reward and produces verbose, repetitive reasoning. Monitor average response length during training and add penalties if it grows unboundedly.

## Connections

- **→ [Test-Time Compute](test-time-compute.md)**: RL-trained reasoning models are the foundation for test-time compute scaling. Without RL training, chain-of-thought and tree search are much less effective.
- **→ [Reasoning Distillation](reasoning-distillation.md)**: After training a large reasoning model via RLVR, distill its capabilities into smaller models via SFT on its reasoning traces.
- **→ [RLHF & Preference Optimization](../post-training/preference-optimization-advanced.md)**: GRPO builds on the same PPO infrastructure used for RLHF, but replaces the value network with group-relative baselines.
- **→ [Synthetic Data](../synthetic-data/index.md)**: RL-generated reasoning traces become synthetic training data for distillation and iterative SFT.
- **→ [Reward Modeling Deep Dive](reward-modeling-deep-dive.md)**: The quality of RL training is bounded by the reward signal — deep dive into ORMs, PRMs, and automated supervision.
- **→ [Process Reward Models](process-reward-models.md)**: Step-level verification for reasoning — PRM architectures, training, and deployment with MCTS and beam search.
- **→ [Agent Evaluation](../evaluation/agent-evaluation.md)**: Evaluating RL-trained reasoning agents requires trajectory-level metrics beyond simple answer accuracy.
- **→ [Multi-Agent Orchestration](../agentic-systems/multi-agent-orchestration.md)**: RL-trained reasoning models serve as the cognitive core for individual agents in multi-agent systems.

## Knowledge Check

??? question "1. What is the key difference between GRPO and PPO for LLM training?"
    GRPO eliminates the learned value network (critic). Instead of using a value function to compute advantages, GRPO samples G completions per prompt and uses the group mean reward as the baseline. This reduces memory (no value network), improves stability (no value function to diverge), and works better for long reasoning traces where value estimation is hard.

??? question "2. Why are binary verifiable rewards preferred over learned reward models for reasoning?"
    Binary rewards (answer correct/incorrect) are impossible to hack, require no training, and are perfectly consistent. Learned reward models can be gamed by adversarial completions, require expensive labeling, and have their own biases. For domains with objective answers (math, code, logic), binary verification is strictly better.

??? question "3. What is the cold-start SFT phase and why is it necessary?"
    Before RL training, a small SFT phase (1000-10000 examples) teaches the model the format of structured reasoning (long chain-of-thought with steps, verification, backtracking). Without this, RL exploration starts from a model that produces short, unstructured outputs — the search space is too vast for RL to discover the reasoning format from scratch.

??? question "4. How does length hacking occur in reasoning RL and how is it mitigated?"
    The model learns that longer responses correlate with higher rewards (because harder problems require more reasoning). It starts producing verbose, repetitive padding. Mitigations: explicit length penalties in the reward, length-controlled sampling to ensure group diversity, reward normalization by length, and thinking token budgets.

??? question "5. What emergent behaviors appear during reasoning RL training?"
    Four key emergent behaviors: (1) Long chain-of-thought — the model discovers thinking more leads to better answers. (2) Self-verification — the model spontaneously checks its own work. (3) Backtracking — the model abandons failed reasoning paths. (4) Reflection — the model says "wait, let me reconsider" and explores alternatives. None of these are explicitly programmed — they emerge because they increase rewards.
<div class="flashcard-deck" data-deck-id="reasoning-rl" data-cards='[{"front": "What is RLVR and how does it differ from RLHF?", "back": "RLVR (Reinforcement Learning from Verifiable Rewards) uses objective correctness signals like math answers or code tests, while RLHF uses subjective human preferences. RLVR replaces human judges with automated verifiers."}, {"front": "How does GRPO eliminate the value network required by PPO?", "back": "GRPO samples G completions per prompt and uses the group mean reward as the baseline instead of a learned value function. This eliminates the need for a separate critic model, reducing memory and improving stability."}, {"front": "What is the cold-start SFT phase in the R1 training pipeline?", "back": "A small SFT phase (1000-10000 examples) teaches the base model the format of structured reasoning before RL begins. Without this, the RL exploration space is too vast for the model to discover reasoning patterns."}, {"front": "What emergent behaviors arise from reasoning RL training?", "back": "Long chain-of-thought, self-verification (checking own work), backtracking (abandoning failed paths), and reflection (reconsidering approach). These emerge because they lead to higher rewards."}, {"front": "What is length hacking and how is it mitigated?", "back": "The model learns longer responses correlate with higher rewards and produces verbose padding. Mitigations include length penalties, length-controlled sampling, reward normalization by length, and token budgets."}, {"front": "How does the GRPO loss prevent the policy from collapsing?", "back": "A KL penalty term keeps the policy close to a frozen reference model, while PPO-style clipping limits per-step probability shifts. Together these prevent mode collapse and maintain language quality."}]'></div>

