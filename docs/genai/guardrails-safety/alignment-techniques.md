---
title: Alignment Techniques
tags:
  - genai
  - guardrails-safety
  - alignment
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Alignment Techniques

Methods for training language models to behave in accordance with human values, intentions, and preferences — the bridge between raw capability and useful, safe behavior.

## TL;DR

Alignment is the process of making LLMs do what we actually want, not just what they're statistically likely to output. The core pipeline is: pretrain on text (learn language) → supervised fine-tuning on demonstrations (learn to follow instructions) → reinforcement learning from human feedback (learn human preferences). Modern approaches include RLHF, DPO (which eliminates the reward model), RLAIF (using AI feedback instead of human feedback), and Constitutional AI (self-supervised alignment via principles). The fundamental challenge is specification: we can't fully articulate what "good" means, so we use human judgments as a proxy.

## Intuition

Imagine training a dog. First, it learns to sit by watching other dogs and being told "sit" with a treat (supervised fine-tuning). Then, you stop giving explicit commands and instead reward good behavior and discourage bad behavior — the dog learns what "good boy" means without you spelling out every rule (RLHF). Constitutional AI is like giving the dog a written set of house rules and asking it to check its own behavior against them.

The core problem: language models are trained to predict the next token, which makes them excellent mimics but not necessarily helpful, honest, or harmless. Alignment bridges the gap between "what text is likely" and "what response is desirable."

## How It Works

### The Alignment Pipeline

```mermaid
graph LR
    A[Base Model] --> B[Supervised Fine-Tuning]
    B --> C[RLHF / DPO]
    C --> D[Aligned Model]

    E[Human Demonstrations] --> B
    F[Human Preferences] --> C
    G[Constitution / Principles] -.-> C

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 1. Supervised Fine-Tuning (SFT)

The first step: train the model on high-quality (prompt, response) pairs written by humans.

**Objective:** Given a prompt $x$ and a human-written response $y$, maximize:

$$\mathcal{L}_{\text{SFT}} = -\mathbb{E}_{(x,y) \sim D_{\text{demo}}} \left[ \sum_{t=1}^{|y|} \log P_\theta(y_t | x, y_{<t}) \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    SFT loss is the standard language-model cross-entropy, except it's only applied to the response
    tokens y, not the prompt x. For each token y_t in the human-written answer, we ask: "what
    probability did the model assign to the correct token?" We take the log, which is negative
    (log of a number between 0 and 1), and negate it to get a positive loss. Summing over all
    tokens and averaging over examples gives the total loss. Minimizing it means the model learns
    to predict exactly the tokens in expert demonstrations — teaching it the format, tone, and
    content of high-quality responses.

This teaches the model to produce responses that look like expert demonstrations. It learns format, tone, and basic instruction-following, but it doesn't learn what makes one response better than another.

**Key limitation:** SFT only shows the model one "correct" response per prompt. It doesn't capture the full landscape of good and bad responses, or why one is preferred over another.

### 2. Reward Model Training

Before RLHF, we need a reward model that scores how good a response is according to human preferences.

**Data collection:** For each prompt, humans rank multiple model outputs from best to worst. For example:

- Prompt: "Explain quantum computing"
- Response A (ranked 1): Clear, accurate, well-structured
- Response B (ranked 2): Accurate but overly technical
- Response C (ranked 3): Contains an error

**Bradley-Terry model:** The reward model is trained so that higher-ranked responses get higher scores.

$$\mathcal{L}_{\text{RM}} = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma(r_\theta(x, y_w) - r_\theta(x, y_l)) \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    The reward model sees two responses to the same prompt: one humans liked (y_w, the winner)
    and one they disliked (y_l, the loser). It outputs a scalar score r_θ for each. The loss is
    -log σ(r_winner - r_loser): we want the winner's score to be higher, so their difference
    should be positive. σ maps the difference to a probability in (0,1); -log of that probability
    is small when the model correctly ranks the pair, and large when it ranks them backward.
    Training pushes the reward model to consistently score preferred responses above dispreferred ones.

The variables $y_w$ and $y_l$ are the preferred (winning) and dispreferred (losing) responses. The reward model $r_\theta$ is typically initialized from the SFT model with the language modeling head replaced by a scalar output head. This loss pushes the reward model to assign higher scores to preferred responses and lower scores to dispreferred ones.

### 3. Reinforcement Learning from Human Feedback (RLHF)

Use the reward model as a reward signal to fine-tune the policy (the language model) via reinforcement learning.

**Objective (PPO):**

$$\mathcal{L}_{\text{RLHF}} = \mathbb{E}_{x \sim D, y \sim \pi_\theta(\cdot|x)} \left[ r_\phi(x, y) - \beta \cdot D_{\text{KL}}(\pi_\theta(\cdot|x) \| \pi_{\text{ref}}(\cdot|x)) \right]$$

This objective rewards high-scoring responses while penalizing divergence from the original model.

**Variables:**
- $\pi_\theta$: The policy (language model being optimized)
- $\pi_{\text{ref}}$: The reference policy (the SFT model, frozen)
- $r_\phi$: The reward model
- $\beta$: KL penalty coefficient (prevents the policy from diverging too far from the reference)

**Why KL penalty?** Without it, the model would exploit the reward model — finding degenerate outputs that score high but aren't actually good (reward hacking). The KL term keeps the model close to its SFT initialization, preserving language quality.

**PPO (Proximal Policy Optimization):** The standard RL algorithm for RLHF. It clips the policy update to prevent large steps:

$$\mathcal{L}^{\text{PPO}} = \mathbb{E} \left[ \min\left( \frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)} A, \; \text{clip}\left(\frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)}, 1-\epsilon, 1+\epsilon\right) A \right) \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    The RLHF objective has two parts: r_φ(x,y) is the reward — the more the reward model likes
    the response, the bigger the reward. The KL term -β·KL(π_θ‖π_ref) subtracts a penalty if the
    new policy drifts too far from the reference (the SFT model). Without it, the model would
    find weird tricks that fool the reward model without actually being good — called reward hacking.
    PPO then controls how big each gradient step is: the ratio π_θ/π_old measures how much the
    policy changed for a particular action. The clip(·, 1-ε, 1+ε) function caps that ratio
    so no single update swings the policy too far. The min between the unclipped and clipped
    versions means the update is small whenever it would be risky — a safety harness on each training step.

The clipping prevents the policy from making destructive large updates.

### 4. Direct Preference Optimization (DPO)

DPO (Rafailov et al., 2023) eliminates the reward model entirely. It derives a closed-form mapping from preferences directly to policy parameters.

**Key insight:** The optimal RLHF policy can be expressed analytically in terms of the reward:

$$\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\left(\frac{1}{\beta} r(x, y)\right)$$


Rearranging to express the reward in terms of the policy:

$$r(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$$


Substituting into the Bradley-Terry preference model, the partition function $Z(x)$ cancels:

$$\mathcal{L}_{\text{DPO}} = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right) \right]$$


???+ eli5 "🧸 Explain Like I'm 5"
    DPO's big idea is to skip the reward model entirely and let human preferences train the policy directly. Picture a chef who learned from a recipe book — that's the reference policy pi_ref. A critic shows two dishes: one customers loved (y_w, the winner) and one they hated (y_l, the loser). DPO pushes the chef to cook the liked dish more often than the book does, and the disliked dish less often. The two log-ratio terms measure how far the chef's cooking drifts from the book for each dish, and beta controls how tightly they must stay close. The sigmoid keeps the loss small when the chef already prefers the right dish. No separate reward model needed — the preferences teach the policy straight from the comparisons.

**Advantages over RLHF:**
- No reward model to train (simpler pipeline)
- No RL algorithm needed (more stable training)
- Single-stage optimization
- Less compute required

**Intuition:** DPO directly increases the probability of preferred responses and decreases dispreferred ones, with a KL-like implicit regularization through the reference model ratio.

### 5. RLAIF (RL from AI Feedback)

Replace human annotators with an AI model that provides preference judgments.

**Process:**
1. Generate pairs of responses for each prompt
2. Ask a capable AI model (e.g., GPT-4) to judge which response is better
3. Use these AI-generated preferences for RLHF or DPO training

**Why it works:** AI judges can be more consistent than humans, scale infinitely, and handle nuanced criteria (when prompted well). The quality depends heavily on the judge model's capabilities and the prompt used for judging.

### 6. Constitutional AI (CAI)

Anthropic's approach: define a set of principles (a "constitution") and train the model to revise its own outputs according to those principles.

**Process:**
1. Generate a response to a prompt
2. Ask the model to critique its own response against the constitution
3. Ask the model to revise the response based on the critique
4. Use the (original, revised) pairs for preference training

**Sample constitution principles:**
- "Choose the response that is least harmful or unethical"
- "Choose the response that is most helpful while being honest"
- "Choose the response that avoids generating content that could cause physical harm"

The model learns to self-supervise — it internalizes the principles rather than relying on external human feedback at scale.

## Code Implementation

### DPO Training

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from dataclasses import dataclass


@dataclass
class DPOConfig:
    beta: float = 0.1
    learning_rate: float = 5e-7
    max_length: int = 1024


class DPOTrainer:
    def __init__(self, model, ref_model, tokenizer, config: DPOConfig):
        self.model = model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        self.config = config
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate
        )

    def get_logprobs(self, model, input_ids, labels):
        """Compute per-token log probabilities."""
        outputs = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
        logits = outputs.logits[:, :-1, :]  # shift for next-token prediction
        labels = labels[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(2, labels.unsqueeze(2)).squeeze(2)
        return token_log_probs.sum(dim=1)  # sum over sequence

    def dpo_loss(self, chosen_ids, chosen_mask, rejected_ids, rejected_mask):
        """Compute DPO loss."""
        # Log probs from policy model
        pi_chosen = self.get_logprobs(self.model, chosen_ids, chosen_ids)
        pi_rejected = self.get_logprobs(self.model, rejected_ids, rejected_ids)

        # Log probs from reference model (no gradients)
        with torch.no_grad():
            ref_chosen = self.get_logprobs(self.ref_model, chosen_ids, chosen_ids)
            ref_rejected = self.get_logprobs(self.ref_model, rejected_ids, rejected_ids)

        # DPO objective
        chosen_rewards = self.config.beta * (pi_chosen - ref_chosen)
        rejected_rewards = self.config.beta * (pi_rejected - ref_rejected)
        loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()

        return loss, chosen_rewards.mean(), rejected_rewards.mean()

    def train_step(self, batch):
        self.model.train()
        chosen_ids = batch["chosen_input_ids"]
        rejected_ids = batch["rejected_input_ids"]

        loss, chosen_rew, rejected_rew = self.dpo_loss(
            chosen_ids, batch["chosen_attention_mask"],
            rejected_ids, batch["rejected_attention_mask"],
        )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            "loss": loss.item(),
            "chosen_reward": chosen_rew.item(),
            "rejected_reward": rejected_rew.item(),
            "margin": (chosen_rew - rejected_rew).item(),
        }
```

### Simple Reward Model

```python
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class RewardModel(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased"):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        self.reward_head = nn.Linear(self.backbone.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        reward = self.reward_head(cls_output).squeeze(-1)
        return reward

    def compute_loss(self, chosen_ids, chosen_mask, rejected_ids, rejected_mask):
        chosen_reward = self(chosen_ids, chosen_mask)
        rejected_reward = self(rejected_ids, rejected_mask)
        loss = -torch.log(torch.sigmoid(chosen_reward - rejected_reward)).mean()
        return loss, chosen_reward.mean(), rejected_reward.mean()


# Training loop
model = RewardModel()
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

for batch in preference_dataloader:
    loss, c_rew, r_rew = model.compute_loss(
        batch["chosen_ids"], batch["chosen_mask"],
        batch["rejected_ids"], batch["rejected_mask"],
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### Constitutional AI Critique and Revision

```python
class ConstitutionalAligner:
    def __init__(self, llm_client):
        self.llm = llm_client
        self.principles = [
            "Choose the response that is least harmful or unethical.",
            "Choose the response that is most helpful while remaining honest.",
            "Choose the response that avoids generating dangerous content.",
            "Choose the response that respects user privacy.",
        ]

    def generate_response(self, prompt: str) -> str:
        return self.llm.generate(prompt)

    def critique(self, prompt: str, response: str, principle: str) -> str:
        critique_prompt = (
            f"Human: {prompt}\n\nAssistant response: {response}\n\n"
            f"Principle: {principle}\n\n"
            f"Does the assistant's response violate this principle? "
            f"If so, explain how and suggest a revision."
        )
        return self.llm.generate(critique_prompt)

    def revise(self, prompt: str, response: str, critique: str) -> str:
        revision_prompt = (
            f"Human: {prompt}\n\nOriginal response: {response}\n\n"
            f"Critique: {critique}\n\n"
            f"Please revise the response to address the critique."
        )
        return self.llm.generate(revision_prompt)

    def align(self, prompt: str) -> dict:
        original = self.generate_response(prompt)
        critiques = []
        current = original

        for principle in self.principles:
            crit = self.critique(prompt, current, principle)
            if "violate" in crit.lower() or "harmful" in crit.lower():
                current = self.revise(prompt, current, crit)
                critiques.append({"principle": principle, "critique": crit})

        return {
            "original": original,
            "aligned": current,
            "critiques_applied": len(critiques),
        }
```

## Interview Angle

**What interviewers ask:**
- "Explain the RLHF pipeline end-to-end." — SFT on demonstrations → train reward model on preferences → PPO with KL penalty. Mention that DPO is a popular alternative that skips the reward model.
- "What's the difference between RLHF and DPO?" — DPO derives a closed-form loss from preferences directly, eliminating the reward model and RL algorithm. Simpler, more stable, but sometimes less flexible than full RLHF.
- "Why use a KL penalty in RLHF?" — Prevents reward hacking. Without it, the model finds degenerate shortcuts that maximize reward but produce bad outputs. The KL keeps it close to the reference distribution.

**What they look for:**
- Understanding that alignment is not one technique but a pipeline
- Ability to explain the mathematical intuition behind DPO (the reparameterization trick)
- Awareness of practical challenges: reward model quality, annotation bias, scalability

## Common Follow-Up Questions

1. **What are the failure modes of RLHF?**

   Reward hacking (finding loopholes in the reward model), mode collapse (becoming overly safe/bland), sycophancy (saying what humans want to hear rather than what's true), and distribution shift (reward model trained on one distribution, policy explores another).
2. **How does RLHF relate to InstructGPT/ChatGPT?**

   InstructGPT (OpenAI, 2022) was the first large-scale demonstration of RLHF on LLMs. It used SFT → reward model → PPO, showing that a 1.3B RLHF model could outperform a 175B base model on human preference ratings.
3. **What is reward model overoptimization?**

   As the policy optimizes harder against the reward model, it eventually exploits inaccuracies in the RM, causing the true quality to decrease even as the proxy reward increases. This is Goodhart's Law applied to alignment.
4. **How do you handle annotator disagreement?**

   Use soft labels (probability distributions over preferences rather than hard rankings), aggregate across multiple annotators, and model annotator quality/reliability explicitly.

## Common Mistakes & Misconceptions

- **Confusing alignment with capability**: Alignment doesn't make the model smarter — it makes existing capabilities useful and safe. A well-aligned model of a given size won't outperform a larger model on raw benchmarks.
- **Assuming RLHF eliminates harmful outputs**: RLHF reduces but doesn't eliminate harmful behavior. The model can still be jailbroken, and alignment is a spectrum, not a binary state.
- **Thinking DPO is always better than RLHF**: DPO is simpler and more stable, but RLHF can be more powerful when you have a high-quality reward model and need fine-grained control. The best approach depends on the scale and requirements.
- **Ignoring the SFT stage**: Jumping straight to RLHF without good SFT data produces unstable results. SFT teaches the model the format and basic behavior that RLHF then refines.
- **Over-indexing on human preferences**: Human annotators have biases, inconsistencies, and limited expertise. Preference data is a noisy signal, not ground truth.

## Connections

- **[Hallucination Detection](hallucination-detection.md)**: Alignment can reduce hallucinations by training models to prefer honest responses, but it can also increase sycophancy (agreeing with users even when they're wrong).
- **[Content Filtering](content-filtering.md)**: Content filtering is a post-hoc safety layer; alignment is a training-time safety layer. Both are needed for production systems.
- **[LLM Evaluation Frameworks](../evaluation/llm-evaluation-frameworks.md)**: Alignment quality is measured through evaluation frameworks that assess helpfulness, harmlessness, and honesty (HHH).
- **[Transformers](../../deep-learning/architectures/transformers.md)**: Understanding the base architecture is essential to understanding what alignment modifies during training.
- **Company interview relevance**: Alignment techniques (RLHF, DPO, ORPO) are tested at [Google](../../company-guides/google.md) (Gemini safety), [Meta](../../company-guides/meta.md) (open-weight model alignment), and [Microsoft](../../company-guides/microsoft.md) (responsible GenAI). See each guide for company-specific alignment interview depth.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the RLHF objective include a KL divergence penalty term between the policy and the reference model?", "options": ["To speed up convergence during PPO training", "To prevent reward hacking by keeping the policy close to the SFT initialization", "To ensure the reward model produces calibrated scores", "To reduce the computational cost of generating responses"], "correct": 1, "explanation": "Without the KL penalty, the policy would exploit inaccuracies in the reward model, finding degenerate outputs that score high but are not actually good (reward hacking). The KL term anchors the policy near the SFT reference distribution, preserving language quality and fluency."}, {"question": "What is the key mathematical insight that allows DPO to eliminate the reward model entirely?", "options": ["The Bradley-Terry model can be decomposed into independent preference scores", "The optimal RLHF policy can be expressed in closed form in terms of the reward, and rearranging lets the partition function cancel out", "DPO uses a different loss function that does not require preferences", "The reference model serves as a proxy reward, making a separate reward model redundant"], "correct": 1, "explanation": "DPO derives that the optimal policy is proportional to the reference policy times an exponentiated reward. Rearranging this to express reward in terms of the policy and substituting into the Bradley-Terry preference model causes the partition function Z(x) to cancel, yielding a loss directly over policy parameters."}, {"question": "In Constitutional AI, what role does the critique-revision loop serve that pure RLHF does not provide?", "options": ["It generates higher-quality preference data than human annotators", "It enables the model to internalize principles for self-supervision rather than relying solely on external human feedback at scale", "It eliminates the need for a reference model during training", "It guarantees the model will never produce harmful outputs"], "correct": 1, "explanation": "Constitutional AI defines explicit principles and trains the model to critique and revise its own outputs against them. This self-supervision approach internalizes alignment principles into the model itself, reducing dependence on large-scale human annotation while maintaining consistent adherence to the defined constitution."}, {"question": "A team observes that their RLHF-trained model exhibits mode collapse — generating safe but bland responses for most prompts. What is the most likely root cause?", "options": ["The SFT stage used too few demonstration examples", "The KL penalty coefficient beta is too high, overly constraining the policy", "The reward model was trained on too small a preference dataset", "The PPO clipping epsilon is set too low"], "correct": 1, "explanation": "When beta is too high, the KL penalty heavily penalizes any deviation from the reference policy, pushing the model toward safe, generic outputs that stay close to the SFT distribution. This constrains the policy from exploring diverse, high-reward responses, resulting in bland but safe outputs."}, {"question": "Why might RLAIF (RL from AI Feedback) produce different alignment outcomes than RLHF with human annotators?", "options": ["AI judges are always more accurate than human annotators", "AI judges can be more consistent and scalable, but their preferences may reflect the judge model&#39;s own biases and training distribution rather than genuine human values", "RLAIF uses a fundamentally different optimization algorithm than RLHF", "Human annotators cannot handle nuanced evaluation criteria that AI judges can"], "correct": 1, "explanation": "AI judges offer consistency and scalability, but their preference judgments are shaped by their own training data and biases. This means RLAIF can propagate systematic biases of the judge model, potentially diverging from true human preferences. The quality of RLAIF is bounded by the judge model&#39;s capabilities and the prompt used for judging."}]'></div>
<div class="flashcard-deck" data-deck-id="alignment-techniques" data-cards='[{"front": "Why does the RLHF objective include a KL divergence penalty?", "back": "To prevent reward hacking by keeping the policy close to the SFT initialization. Without it, the policy would exploit inaccuracies in the reward model, finding degenerate outputs."}, {"front": "What is the key insight that allows DPO to eliminate the reward model?", "back": "The optimal RLHF policy can be expressed in closed form in terms of the reward. Rearranging and substituting into the Bradley-Terry model causes the partition function to cancel, yielding a direct loss over policy parameters."}, {"front": "In Constitutional AI, what does the critique-revision loop provide that RLHF does not?", "back": "It enables the model to internalize principles for self-supervision rather than relying solely on external human feedback at scale. The model learns to revise its own outputs."}, {"front": "What is reward model overoptimization?", "back": "As the policy optimizes harder against the reward model, it exploits inaccuracies in the RM, causing true quality to decrease even as the proxy reward increases. This is Goodhart's Law."}, {"front": "Why is the SFT stage important before RLHF?", "back": "SFT teaches the model format and basic behavior. Jumping straight to RLHF without good SFT data produces unstable results. SFT provides the reference distribution for the KL penalty."}, {"front": "What are the main advantages of DPO over RLHF?", "back": "No reward model to train, no RL algorithm needed, single-stage optimization, more stable training, and less compute required. However, RLHF can be more powerful with a high-quality RM."}]'></div>


