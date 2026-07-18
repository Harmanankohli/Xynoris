---
title: RLHF & DPO
tags:
  - fine-tuning
  - alignment
  - "difficulty: advanced"
  - "company: openai"
  - "company: anthropic"
  - "company: google"
last_reviewed: 2026-07
---

# RLHF & DPO

Reinforcement Learning from Human Feedback and Direct Preference Optimization -- the alignment techniques that make language models helpful, harmless, and honest. RLHF uses a reward model trained on human preferences to optimize the policy via PPO. DPO eliminates the reward model entirely and directly optimizes on preference pairs.

## Alignment Pipeline

```mermaid
flowchart LR
    SFT["SFT<br/>Supervised Fine-Tune"] --> RM["Reward Model<br/>Train on preferences"]
    RM --> PPO["PPO<br/>RL Optimization"]
    PPO --> Aligned["Aligned Model"]
    SFT --> DPO["DPO<br/>Direct Preference<br/>Optimization"]
    DPO --> Aligned

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

RLHF is a three-stage pipeline: (1) Supervised Fine-Tuning (SFT) teaches the model to follow instructions, (2) a Reward Model (RM) learns human preferences by ranking response pairs, (3) Proximal Policy Optimization (PPO) uses the RM as a reward signal to further align the model. DPO simplifies this by showing that the RM is unnecessary -- you can optimize the same objective directly on preference pairs using a clever reparameterization. DPO is simpler, more stable, and increasingly preferred over PPO-based RLHF.

## Intuition

Imagine training a dog. Stage 1 (SFT): you show the dog exactly what "sit" means by physically guiding it. The dog learns the basic behavior. Stage 2 (Reward Model): you watch the dog perform variations of "sit" and give thumbs up to the good ones, thumbs down to the bad ones. Over time, you build an internal sense of what a "good sit" looks like. Stage 3 (RLHF/PPO): you let the dog try different approaches, using your internal sense of quality to give rewards. The dog optimizes for your approval.

DPO skips the middle step. Instead of building an internal sense of quality (reward model) and then training against it, DPO directly asks: "given two versions of a response, which one would the human prefer?" and adjusts the model to prefer the better one. It is like training the dog by always showing it pairs of behaviors and saying "this one, not that one" -- no explicit reward function needed.

The mathematical insight: under the standard RLHF framework, the optimal policy has a closed-form relationship with the reward function. DPO inverts this relationship, expressing the reward in terms of the policy. This lets you optimize the policy directly on preference data, bypassing the reward model entirely.

## How It Works

### The Full RLHF Pipeline

```mermaid
graph LR
    subgraph "Stage 1: SFT"
        A[Pre-trained LM] --> B[Instruction Data] --> C[SFT Model]
    end
    subgraph "Stage 2: Reward Model"
        C --> D[Generate Response Pairs]
        D --> E[Human Rankings]
        E --> F[Train Reward Model]
    end
    subgraph "Stage 3: PPO"
        C --> G[Policy Model]
        F --> H[Reward Signal]
        G --> I[PPO Update]
        C --> J[KL Constraint]
        I --> K[Aligned Model]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Stage 1: Supervised Fine-Tuning (SFT)

This is standard instruction tuning. The base model is fine-tuned on high-quality (instruction, response) demonstrations. This produces the SFT model $\pi_{\text{SFT}}$ which serves as both:
- The starting point for the RLHF policy
- The reference policy for KL regularization

### Stage 2: Reward Model Training

The reward model is trained on human preference data. For each prompt $x$, two or more responses $(y_1, y_2)$ are generated, and a human annotator selects the preferred response. The reward model $r_\phi(x, y)$ is trained with the Bradley-Terry preference model:

$$\mathcal{L}_{\text{RM}} = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))\right]$$


where $y_w$ is the preferred (winning) response, $y_l$ is the dispreferred (losing) response, and $\sigma$ is the sigmoid function. The reward model is typically initialized from the SFT model with the language modeling head replaced by a scalar value head.

**Practical details:**
- Dataset size: 50K-500K preference pairs
- Architecture: Same as the base LM, but output is a single scalar (remove the language modeling head, add a linear projection to 1 dimension)
- Training: 1-3 epochs, learning rate $1 \times 10^{-5}$ to $5 \times 10^{-5}$
- Quality: Inter-annotator agreement is typically 60-75%. Disagreements reflect genuine ambiguity, not annotator error.

### Stage 3: PPO Optimization

The policy $\pi_\theta$ is optimized to maximize the expected reward while staying close to the SFT model via a KL penalty:

$$\max_{\pi_\theta} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot|x)} \left[r_\phi(x, y) - \beta \text{KL}(\pi_\theta(\cdot|x) \| \pi_{\text{SFT}}(\cdot|x))\right]$$


The KL term is critical. Without it, the policy exploits the reward model -- it finds adversarial outputs that score high on the RM but are nonsensical (reward hacking). The KL constraint keeps the policy close to the SFT model, limiting how far it can drift.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to earn rewards for good answers while not forgetting how to behave normally. Picture training a dog with a treat dispenser (**r_ϕ**) and a rulebook (**π_SFT**) describing good behavior. The goal is to maximize the treats (**r_ϕ(x, y)**) while staying close to the rulebook. The KL penalty **β · KL(π_θ ‖ π_SFT)** is a leash: if the dog drifts too far from the rulebook's behavior, it gets yanked back. Without that leash, the dog learns to press the dispenser's buttons in weird ways to get treats without actually behaving well — that's reward hacking. The coefficient **β** sets leash length: a small β gives lots of freedom, a large β keeps it glued to the rulebook. The sweet spot improves on the reward signal without drifting into nonsense.

**PPO algorithm for RLHF:**

1. Sample a prompt $x$ from the dataset
2. Generate a response $y \sim \pi_\theta(\cdot | x)$
3. Compute reward: $R = r_\phi(x, y) - \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{SFT}}(y|x)}$
4. Compute advantages using GAE (Generalized Advantage Estimation)
5. Update $\pi_\theta$ with clipped PPO objective:

$$\mathcal{L}_{\text{PPO}} = \mathbb{E}\left[\min\left(\rho_t \hat{A}_t, \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) \hat{A}_t\right)\right]$$


where $\rho_t = \frac{\pi_\theta(a_t|s_t)}{\pi_{\text{old}}(a_t|s_t)}$ is the probability ratio, $\hat{A}_t$ is the advantage estimate, and $\epsilon$ is the clipping parameter (typically 0.2).

**PPO is notoriously tricky to implement and tune:**
- Requires 4 models in memory simultaneously: policy, reference (frozen SFT), reward model, and value model
- Sensitive to learning rate, KL coefficient $\beta$, clipping parameter $\epsilon$
- Reward hacking is common -- the policy finds ways to score high without being genuinely better
- Training is unstable -- reward can spike then collapse

### DPO: Direct Preference Optimization

DPO's key insight: the optimal policy under the RLHF objective has a closed-form relationship with the reward:

$$r(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$$


where $\pi^*$ is the optimal policy, $\pi_{\text{ref}}$ is the reference policy, and $Z(x)$ is the partition function.

**Inverting this to express the policy directly:**

Substituting into the Bradley-Terry model and canceling $Z(x)$:

$$\mathcal{L}_{\text{DPO}} = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$


This loss increases the likelihood of $y_w$ relative to $y_l$, with a reference-model-dependent baseline that prevents degenerate solutions.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is to skip the scoring rubric and just decide which of two answers is better. Picture a judge at a dog show comparing two puppies side by side. DPO doesn't need an elaborate scoring system (the reward model) — it only asks "which puppy would you pick?" For each pair the loss **L_DPO** takes the winner **y_w** and the loser **y_l** and measures how much more the policy favors the winner over the loser, compared with a frozen reference model (**π_ref**). If the policy already prefers the winner, the loss is tiny; if it wrongly favors the loser, the loss pushes it to flip that preference. The **β** knob controls how hard it adjusts — too high overcommits to the training pairs, too low barely moves. Because it's just a supervised loss, you skip the whole reward-model stage and the finicky PPO loop.

**Why DPO is simpler:**
- No reward model to train (saves one full training stage)
- No PPO (no value model, no advantage estimation, no clipping)
- Only 2 models in memory: the policy and the frozen reference
- Standard supervised training loop (just compute loss and backpropagate)
- More stable -- no reward hacking, no KL tuning instability

### DPO Gradient Analysis

The gradient of the DPO loss has an intuitive form:

$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta \mathbb{E}\left[\underbrace{\sigma(\hat{r}_l - \hat{r}_w)}_{\text{weight: how wrong the model is}}\left(\underbrace{\nabla_\theta \log \pi_\theta(y_w|x)}_{\text{increase } y_w \text{ probability}} - \underbrace{\nabla_\theta \log \pi_\theta(y_l|x)}_{\text{decrease } y_l \text{ probability}}\right)\right]$$


where $\hat{r}_y = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$ is the implicit reward. The weight $\sigma(\hat{r}_l - \hat{r}_w)$ is large when the model currently ranks the responses incorrectly (assigns higher implicit reward to $y_l$), focusing learning on the hardest examples.

## Key Equations

### RLHF Objective

This objective maximizes the expected reward from the reward model while penalizing the policy for diverging too far from the supervised fine-tuned model.

$$\max_{\pi_\theta} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot|x)} \left[r_\phi(x, y) - \beta \text{KL}(\pi_\theta(\cdot|x) \| \pi_{\text{SFT}}(\cdot|x))\right]$$


The KL penalty is essential — without it the policy exploits the reward model by generating adversarial outputs that score high but are nonsensical, a phenomenon called reward hacking.

### Bradley-Terry Reward Model Loss

This loss trains the reward model to assign higher scores to human-preferred responses and lower scores to dispreferred ones, using a pairwise ranking objective.

$$\mathcal{L}_{\text{RM}} = -\mathbb{E}_{(x, y_w, y_l)} \left[\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))\right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    The RLHF objective is a tug-of-war: r_φ(x,y) pulls the model toward responses humans liked,
    while the KL term β·KL(π‖π_SFT) pulls it back toward the original fine-tuned model. Without
    the KL brake the model learns to say whatever the reward model wants — even nonsense — because
    it can "hack" the score. β controls how hard the brake pulls. The Bradley-Terry reward loss
    trains the reward model itself: given a preferred response y_w and a dispreferred y_l, it
    maximizes σ(r(y_w) − r(y_l)) — the probability that the preferred response gets a higher
    score. σ is the sigmoid squashing that difference into a 0-to-1 probability, making it a
    binary "did the reward model rank these correctly?" classifier.

The sigmoid of the score difference turns the comparison into a binary classification problem: the preferred response should get a higher reward than the dispreferred one.

### DPO Loss

DPO replaces the explicit reward model by comparing the policy's and reference model's log-probabilities for preferred versus dispreferred responses.

$$\mathcal{L}_{\text{DPO}} = -\mathbb{E}_{(x, y_w, y_l)} \left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$


The loss increases when the model assigns higher relative probability to the dispreferred response, pushing it to favor the preferred response without needing a separate reward model.

### Implicit Reward in DPO

DPO reparameterizes the reward as the log-ratio of the policy's and reference model's probabilities, eliminating the need for a trained reward model.

$$\hat{r}(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$$


The reference model provides a stable baseline — without it, the policy could collapse by making dispreferred responses arbitrarily unlikely rather than making preferred responses more likely.

### KL Divergence (Token-Level)

This measures the total divergence between the policy and reference model across all tokens in a generated response, summed per position.

$$\text{KL}(\pi_\theta \| \pi_{\text{ref}}) = \mathbb{E}_{y \sim \pi_\theta}\left[\sum_{t=1}^{|y|} \log \frac{\pi_\theta(y_t | y_{<t}, x)}{\pi_{\text{ref}}(y_t | y_{<t}, x)}\right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    DPO avoids training a separate reward model by using the policy itself as a reward signal.
    The DPO loss compares how much the policy π_θ "prefers" y_w over y_l relative to a frozen
    reference model π_ref. β·log(π_θ(y_w)/π_ref(y_w)) is the implicit reward for the winner —
    it's large when the policy assigns much more probability to y_w than the reference did. The
    implicit reward r̂(x,y) = β·log(π/π_ref) is exactly that log-ratio: positive if the policy
    likes y more than the reference does, negative otherwise. The KL divergence sums log(π/π_ref)
    over every token position: each log ratio measures how much the policy changed its prediction
    at that token compared to the reference model. Summing across all tokens gives a total "how
    far did we drift?" score, which RLHF penalizes to prevent reward hacking.

The per-token formulation ensures the penalty applies at each generation step, preventing the policy from drifting too far on any individual token prediction.

## Code Implementation

### DPO Training Loop

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

def dpo_loss(policy_chosen_logps, policy_rejected_logps,
             ref_chosen_logps, ref_rejected_logps, beta=0.1):
    """Compute the DPO loss given log probabilities from policy and reference."""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
    return loss, chosen_rewards.mean(), rejected_rewards.mean()


def get_log_probs(model, input_ids, labels, attention_mask):
    """Compute per-sequence log probability."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]  # Shift for autoregressive
    labels = labels[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = torch.gather(log_probs, 2, labels.unsqueeze(2)).squeeze(2)
    # Mask padding tokens
    mask = (labels != -100).float()
    seq_log_probs = (token_log_probs * mask).sum(dim=1) / mask.sum(dim=1)
    return seq_log_probs


def dpo_training_step(policy_model, ref_model, tokenizer, batch, beta=0.1):
    """Single DPO training step."""
    # Tokenize chosen and rejected responses
    chosen_enc = tokenizer(batch["chosen"], padding=True, truncation=True,
                           return_tensors="pt").to(policy_model.device)
    rejected_enc = tokenizer(batch["rejected"], padding=True, truncation=True,
                             return_tensors="pt").to(policy_model.device)

    # Get log probs from policy (with gradients)
    policy_chosen_logps = get_log_probs(
        policy_model, chosen_enc["input_ids"],
        chosen_enc["input_ids"].clone(), chosen_enc["attention_mask"]
    )
    policy_rejected_logps = get_log_probs(
        policy_model, rejected_enc["input_ids"],
        rejected_enc["input_ids"].clone(), rejected_enc["attention_mask"]
    )

    # Get log probs from reference (no gradients)
    with torch.no_grad():
        ref_chosen_logps = get_log_probs(
            ref_model, chosen_enc["input_ids"],
            chosen_enc["input_ids"].clone(), chosen_enc["attention_mask"]
        )
        ref_rejected_logps = get_log_probs(
            ref_model, rejected_enc["input_ids"],
            rejected_enc["input_ids"].clone(), rejected_enc["attention_mask"]
        )

    loss, chosen_reward, rejected_reward = dpo_loss(
        policy_chosen_logps, policy_rejected_logps,
        ref_chosen_logps, ref_rejected_logps, beta=beta
    )
    return loss, chosen_reward, rejected_reward
```

### Reward Model Training

```python
class RewardModel(torch.nn.Module):
    """Reward model: takes a prompt+response, outputs a scalar score."""

    def __init__(self, base_model):
        super().__init__()
        self.backbone = base_model
        hidden_size = base_model.config.hidden_size
        self.reward_head = torch.nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True
        )
        last_hidden = outputs.hidden_states[-1]
        # Use the last token's representation as the sequence representation
        seq_lengths = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        reward = self.reward_head(last_hidden[batch_idx, seq_lengths])
        return reward.squeeze(-1)


def reward_model_loss(reward_chosen, reward_rejected):
    """Bradley-Terry preference loss."""
    return -F.logsigmoid(reward_chosen - reward_rejected).mean()
```

## Interview Angle

**What interviewers ask:**
- "Walk me through the RLHF pipeline." -- SFT (instruction tuning) to get a baseline assistant, reward model trained on human preferences (Bradley-Terry model), PPO to optimize the policy against the reward model with KL penalty to prevent reward hacking.
- "What is DPO and why is it better than PPO-based RLHF?" -- DPO eliminates the reward model by reparameterizing the RLHF objective. It directly optimizes on preference pairs using a simple supervised loss. Advantages: simpler implementation, more stable training, less memory (no reward model or value model), faster to train.
- "What is reward hacking and how do you prevent it?" -- The policy exploits weaknesses in the reward model to get high scores without genuine quality improvement. Prevention: KL penalty keeps policy close to SFT model, reward model ensemble for more robust scoring, periodic retraining of the reward model.
- "What is the KL penalty and why is it necessary?" -- KL divergence between the policy and the SFT reference model. Without it, the policy degenerates -- it finds adversarial outputs that score high on the reward model but are incoherent. The KL term keeps the policy in the distribution the reward model was trained on.
- "How do you collect preference data?" -- Show human annotators a prompt with 2+ model responses (often from the SFT model or variants). Annotators rank responses by quality. Inter-annotator agreement is typically 60-75%. Disagreements are handled via majority vote or soft labels.

**What they look for:**
- Complete understanding of the 3-stage pipeline (SFT -> RM -> PPO) and how DPO collapses it to 2 stages
- Ability to write the DPO loss function and explain each term
- Understanding of why KL regularization matters (reward hacking)
- Knowledge of practical challenges: annotation quality, reward hacking, PPO instability

## Common Follow-Up Questions

1. **Can you use DPO for iterative alignment?** -- Yes. After an initial DPO round, you can generate new response pairs from the updated model, collect fresh preferences, and run DPO again. This iterative DPO (or online DPO) can improve over single-round DPO.
2. **What is the difference between online and offline RLHF?** -- Online: the policy generates new responses during training, which are then scored by the reward model (PPO is online). Offline: training uses a fixed dataset of preference pairs (DPO is offline). Online methods generally perform better but are more expensive.
3. **How does PPO differ from standard policy gradient?** -- PPO clips the probability ratio to prevent large policy updates, improving stability. Standard policy gradient (REINFORCE) has high variance and can make destructively large updates. PPO's clipping parameter $\epsilon$ controls the trust region.
4. **What are the alternatives to DPO?** -- IPO (Identity Preference Optimization) addresses DPO's overfitting tendency. KTO (Kahneman-Tversky Optimization) works with only thumbs-up/thumbs-down data instead of pairs. ORPO (Odds Ratio Preference Optimization) combines SFT and preference optimization in one step.
5. **Why not just use a bigger reward model?** -- The reward model's accuracy matters, but a bigger RM means more compute per PPO step. There are diminishing returns -- a moderately sized RM with high-quality data often outperforms a large RM with noisy data.
6. **How does the $\beta$ parameter in DPO affect training?** -- $\beta$ controls how strongly the model is pushed to prefer $y_w$ over $y_l$. Higher $\beta$ means stronger preference learning but also higher risk of diverging from the reference model. Typical values: 0.1-0.5. It plays the same role as the KL coefficient in PPO.

## Common Mistakes & Misconceptions

- **Skipping SFT and going straight to RLHF/DPO.** The SFT stage is essential. Without it, the base model does not know how to produce assistant-like responses, and preference learning on incoherent completions is noisy and ineffective. SFT teaches format; RLHF/DPO teaches quality.
- **Not using a frozen reference model in DPO.** Without the reference model $\pi_{\text{ref}}$, DPO degenerates -- the model can collapse by making $y_l$ arbitrarily unlikely rather than making $y_w$ more likely. The reference provides a stable baseline.
- **Confusing the reward model's score with quality.** The reward model is an imperfect proxy. It can be gamed, it has biases correlated with response length (longer responses often get higher scores), and it degrades on out-of-distribution prompts. Never trust the RM score as ground truth.
- **Ignoring reward model length bias.** Reward models learn a spurious correlation: longer responses tend to get higher scores because preferred responses are often longer. Mitigate this by length-normalizing rewards or including length as a feature.
- **Using DPO with low-quality preference data.** DPO is sensitive to label noise. If many $y_w$/$y_l$ pairs are mislabeled or ambiguous, DPO overfits to the noise. Clean your preference data carefully; 80% agreement threshold is a common minimum.
- **Setting $\beta$ too high in DPO.** A large $\beta$ makes the model aggressively prefer $y_w$ over $y_l$, which can cause the policy to diverge far from the reference. This leads to degenerate outputs. Start with $\beta = 0.1$ and increase carefully.

## Connections

- **[Instruction Tuning](instruction-tuning.md)** -- The SFT stage that precedes RLHF/DPO. Instruction tuning is stage 1 of the alignment pipeline.
- **[Full Fine-Tuning](full-fine-tuning.md)** -- Both SFT and reward model training are forms of full fine-tuning.
- **[LoRA & PEFT Methods](lora-peft.md)** -- DPO and RLHF are commonly combined with LoRA for memory-efficient alignment.
- **[Transformers](../../deep-learning/architectures/transformers.md)** -- The architecture that RLHF/DPO operates on. Understanding attention and the language modeling head is prerequisite knowledge.
- **[Loss Functions](../../deep-learning/neural-network-basics/loss-functions.md)** -- The Bradley-Terry model and DPO loss are specialized pairwise ranking losses.
- **[Alignment Techniques](../../genai/guardrails-safety/alignment-techniques.md)** -- RLHF and DPO are the primary technical alignment methods; the broader alignment landscape includes constitutional AI, RLAIF, and red teaming.
- **[Entropy & KL Divergence](../../math-foundations/information-theory/entropy-kl-divergence.md)** — The KL penalty in RLHF is a direct application of KL divergence; understanding forward vs. reverse KL explains mode-seeking vs. mode-covering behavior.
- **[Reasoning & RL](../../genai/reasoning/reasoning-rl.md)** — How reinforcement learning extends beyond alignment into training reasoning capabilities in LLMs.
- **[Advanced Preference Optimization](../../genai/post-training/preference-optimization-advanced.md)** — Beyond DPO: KTO, IPO, ORPO, and other preference optimization variants.

## References

- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) -- Ouyang et al., 2022 (InstructGPT)
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) -- Rafailov et al., 2023
- [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325) -- Stiennon et al., 2020
- [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) -- Bai et al., 2022
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) -- Schulman et al., 2017

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the three stages of the RLHF pipeline, in order?", "options": ["Pre-training, Reward Model Training, DPO Alignment", "Supervised Fine-Tuning (SFT), Reward Model (RM) Training, PPO Optimization", "Data Collection, Model Distillation, Evaluation", "Prompt Engineering, Chain-of-Thought, Self-Play"], "correct": 1, "explanation": "RLHF has three sequential stages: (1) SFT teaches the model to follow instructions using human-written demonstrations, (2) a reward model is trained on human preference pairs using the Bradley-Terry model, (3) PPO optimizes the policy against the reward model with a KL penalty to prevent reward hacking."}, {"question": "Why is the KL penalty necessary in the RLHF objective?", "options": ["It reduces the model&#39;s vocabulary size for efficiency", "Without it, the policy exploits weaknesses in the reward model to get high scores without genuine quality improvement (reward hacking)", "It prevents the model from generating repetitive text", "It ensures the model stays within the training data distribution exactly"], "correct": 1, "explanation": "The KL divergence term keeps the policy close to the SFT reference model. Without this constraint, the policy finds adversarial outputs that score high on the reward model but are incoherent or nonsensical — a phenomenon called reward hacking. The KL term limits how far the policy can drift from known-good behavior."}, {"question": "How does DPO simplify the RLHF pipeline?", "options": ["DPO skips the SFT stage entirely", "DPO eliminates the reward model by reparameterizing the RLHF objective to directly optimize on preference pairs using a supervised loss", "DPO uses a simpler reward model that requires less training data", "DPO replaces PPO with supervised fine-tuning but keeps the reward model"], "correct": 1, "explanation": "DPO&#39;s key insight is that the optimal policy under the RLHF objective has a closed-form relationship with the reward function. By inverting this relationship, DPO expresses the reward in terms of the policy, eliminating the need for a separate reward model. This reduces the pipeline to just SFT + DPO, with only 2 models in memory instead of 4."}, {"question": "What does the weight term sigma(r_hat_l - r_hat_w) in the DPO gradient represent?", "options": ["The learning rate for the current training step", "A measure of how wrong the model&#39;s current ranking is — it is large when the model assigns higher implicit reward to the dispreferred response", "The KL divergence between the policy and reference model", "The probability of selecting the preferred response"], "correct": 1, "explanation": "The weight sigma(r_hat_l - r_hat_w) is large when the model currently ranks responses incorrectly (giving higher implicit reward to y_l than y_w). This focuses learning on the hardest examples where the model is most wrong, similar to how hard example mining works in other ML settings."}, {"question": "What is reward hacking in the context of RLHF?", "options": ["When the reward model overfits to the training data", "When the policy finds adversarial outputs that score high on the reward model but are not genuinely better — exploiting RM weaknesses", "When human annotators disagree on preference labels", "When the PPO algorithm fails to converge"], "correct": 1, "explanation": "Reward hacking occurs when the policy discovers outputs that achieve high reward model scores without actually being high quality. The policy exploits systematic weaknesses or biases in the RM (e.g., preferring longer responses, confident tone). The KL penalty is the primary defense, keeping the policy close to the SFT distribution the RM was trained on."}]'></div>

<div class="flashcard-deck" data-deck-id="rlhf-dpo" data-cards='[
  {"front": "What are the three stages of the RLHF pipeline?", "back": "1) SFT teaches the model to follow instructions using human-written demonstrations, 2) Reward Model trained on human preference pairs using Bradley-Terry model, 3) PPO optimizes the policy against the reward model with KL penalty."},
  {"front": "Why is the KL penalty necessary in RLHF?", "back": "Without the KL penalty, the policy exploits weaknesses in the reward model to get high scores without genuine quality improvement - a phenomenon called reward hacking. The KL term keeps the policy close to known-good behavior."},
  {"front": "How does DPO simplify the RLHF pipeline?", "back": "DPO eliminates the reward model by reparameterizing the RLHF objective. It directly optimizes on preference pairs using a supervised loss. No PPO, no value model, no reward model - just policy and frozen reference."},
  {"front": "What is the DPO loss function?", "back": "L_DPO = -E[log sigma(beta * log(pi_theta(y_w|x)/pi_ref(y_w|x)) - beta * log(pi_theta(y_l|x)/pi_ref(y_l|x)))]. It increases likelihood of preferred responses relative to dispreferred ones."},
  {"front": "What is reward hacking and how do you prevent it?", "back": "The policy finds adversarial outputs that score high on the reward model but are incoherent. Prevention: KL penalty, reward model ensemble, periodic retraining of the reward model."},
  {"front": "Why is the SFT stage essential before RLHF/DPO?", "back": "Without SFT, the base model does not know how to produce assistant-like responses, and preference learning on incoherent completions is noisy and ineffective. SFT teaches format; RLHF/DPO teaches quality."},
  {"front": "What is the difference between online and offline RLHF?", "back": "Online (PPO): the policy generates new responses during training scored by the reward model. Offline (DPO): training uses a fixed dataset of preference pairs. Online methods generally perform better but are more expensive."}
]'></div>
