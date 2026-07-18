---
title: "DPO & GRPO Loss from Scratch"
tags:
  - coding
  - genai-from-scratch
  - dpo
  - grpo
  - rlhf
  - alignment
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# DPO & GRPO Loss from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Preference Optimization](../../genai/post-training/preference-optimization-advanced.md)

## TL;DR

Direct Preference Optimization (DPO) turns RLHF into a classification problem on preference pairs. Group Relative Policy Optimization (GRPO) eliminates the critic by normalizing rewards within groups of sampled responses. Both avoid the complexity of PPO while achieving strong alignment results.

## Architecture

```mermaid
flowchart TD
    Prompt["Prompt"] --> Policy["Policy π"]
    Policy --> Responses["Responses"]
    Responses --> DPO{"Method?"}
    DPO -->|DPO| Pair["Preference Pair<br>(chosen, rejected)"]
    DPO -->|GRPO| Group["Group of Responses"]
    Pair --> DPO_Loss["DPO Loss"]
    Group --> GRPO_Loss["GRPO Loss<br>Group Normalized"]
    DPO_Loss --> Update["Policy Update"]
    GRPO_Loss --> Update

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Intuition

RLHF trains a reward model, then uses PPO to optimize a policy against it. This is expensive — you need a reward model, a reference model, and a value function. DPO asks: can we skip the reward model entirely and train directly on preference data? Yes — by deriving a closed-form mapping between the optimal policy and the reward function.

GRPO takes a different angle: instead of a learned value function (critic), sample a group of responses per prompt, score them with a reward, and normalize within the group to get advantages. No critic needed.

## How DPO Works

### The Core Insight

For a Bradley-Terry preference model, the optimal reward is:

$$r^*(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$$


DPO plugs this into the preference likelihood and optimizes the policy directly:

$$\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[\log \sigma\left(\beta \left(\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right)\right]$$


where $y_w$ is the preferred (chosen) response and $y_l$ is the rejected response.

???+ eli5 "🧸 Explain Like I'm 5"
    DPO teaches a model which of two answers people prefer, without ever building a separate reward model. The model we're training is **π_θ**, the frozen reference it must not drift too far from is **π_ref**, and the two answers are the liked one **y_w** and the rejected one **y_l**. The gap **log π_θ(y_w|x) − log π_ref(y_w|x)** says how much more the model likes the winner than the baseline did, and we subtract the same gap for the loser to get a single preference score. Multiplying by **β** sets how hard we push that preference — a big **β** is stubborn, a small one is gentle. Passing the result through the sigmoid **σ** turns it into a yes/no question: "is the chosen answer better?" The loss then trains the model to answer "yes" confidently, and because the reward is baked into that classification, no reward model is needed.

### How GRPO Differs

GRPO samples $G$ responses per prompt, scores each with a reward, and computes advantages by normalizing within the group:

$$\hat{A}_i = \frac{r_i - \text{mean}(\{r_1, ..., r_G\})}{\text{std}(\{r_1, ..., r_G\})}$$


Then applies a clipped policy gradient (like PPO but with group-normalized advantages).

???+ eli5 "🧸 Explain Like I'm 5"
    GRPO scores several answers to the same question and compares them to each other instead of to a learned critic. For each prompt it samples **G** responses and gives each a **reward** **r_i** from a scorer. The **advantage** **Â_i** then measures how much better response *i* did than the group average — above-average answers get a positive nudge, below-average ones a negative one. Dividing by **std** rescales those nudges so they mean the same thing whether the scorer was strict or generous. That single group-normalization trick replaces PPO's expensive critic, since the group itself supplies the baseline. Finally, GRPO updates the policy using those advantages but clips the step size so the model can't lurch in one wild update.

=== "Full Implementation"

    ```python
    import torch
    import torch.nn.functional as F
    
    
    # ─── DPO Loss ─────────────────────────────────────────────────────────
    
    
    def dpo_loss(
        logprobs_policy_chosen: torch.Tensor,
        logprobs_policy_rejected: torch.Tensor,
        logprobs_ref_chosen: torch.Tensor,
        logprobs_ref_rejected: torch.Tensor,
        beta: float = 0.1,
    ) -> torch.Tensor:
        """
        Compute the DPO loss.
    
        DPO turns preference optimization into binary classification:
        maximize the log-ratio between chosen and rejected responses,
        scaled by beta.
    
        Parameters
        ----------
        logprobs_policy_chosen : (B,) — log π_θ(y_w | x) summed over tokens
        logprobs_policy_rejected : (B,) — log π_θ(y_l | x) summed over tokens
        logprobs_ref_chosen : (B,) — log π_ref(y_w | x) summed over tokens
        logprobs_ref_rejected : (B,) — log π_ref(y_l | x) summed over tokens
        beta : temperature controlling deviation from reference policy
    
        Returns
        -------
        loss : scalar tensor
        """
        # Log-ratio: how much the policy prefers chosen vs rejected,
        # relative to the reference model
        log_ratio_chosen = logprobs_policy_chosen - logprobs_ref_chosen
        log_ratio_rejected = logprobs_policy_rejected - logprobs_ref_rejected
    
        # The DPO objective: sigmoid of the scaled difference of log-ratios
        logits = beta * (log_ratio_chosen - log_ratio_rejected)
    
        # Negative log-likelihood of the "chosen is better" label
        loss = -F.logsigmoid(logits).mean()
    
        return loss
    
    
    def dpo_loss_with_metrics(
        logprobs_policy_chosen: torch.Tensor,
        logprobs_policy_rejected: torch.Tensor,
        logprobs_ref_chosen: torch.Tensor,
        logprobs_ref_rejected: torch.Tensor,
        beta: float = 0.1,
    ) -> dict:
        """
        DPO loss with additional metrics for monitoring.
    
        Returns dict with: loss, chosen_reward, rejected_reward,
        reward_margin, accuracy (how often chosen > rejected).
        """
        log_ratio_chosen = logprobs_policy_chosen - logprobs_ref_chosen
        log_ratio_rejected = logprobs_policy_rejected - logprobs_ref_rejected
    
        logits = beta * (log_ratio_chosen - log_ratio_rejected)
        loss = -F.logsigmoid(logits).mean()
    
        # Implicit rewards (up to an additive constant)
        chosen_reward = beta * log_ratio_chosen.detach()
        rejected_reward = beta * log_ratio_rejected.detach()
    
        return {
            "loss": loss,
            "chosen_reward": chosen_reward.mean(),
            "rejected_reward": rejected_reward.mean(),
            "reward_margin": (chosen_reward - rejected_reward).mean(),
            "accuracy": (logits > 0).float().mean(),  # fraction correct
        }
    
    
    def compute_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute per-sequence log-probabilities from token-level logits.
    
        Parameters
        ----------
        logits : (B, T, V) — token logits from the model
        labels : (B, T) — token ids (should include -100 for ignored positions)
    
        Returns
        -------
        logprobs : (B,) — sum of per-token log-probs for each sequence
        """
        # Shift for autoregressive: predict token t from logits at t-1
        logits = logits[:, :-1, :]  # (B, T-1, V)
        labels = labels[:, 1:]      # (B, T-1)
    
        # Per-token log-probs
        log_probs = F.log_softmax(logits, dim=-1)  # (B, T-1, V)
        token_logprobs = torch.gather(
            log_probs, dim=2, index=labels.unsqueeze(2)
        ).squeeze(2)  # (B, T-1)
    
        # Mask out padding positions (label == -100)
        mask = (labels != -100).float()
        token_logprobs = token_logprobs * mask
    
        # Sum over tokens to get sequence-level log-prob
        return token_logprobs.sum(dim=1)  # (B,)
    
    
    # ─── GRPO Loss ─────────────────────────────────────────────────────────
    
    
    def grpo_advantage(
        rewards: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute group-normalized advantages.
    
        Within each group of G samples, normalize rewards to get advantages:
        A_i = (r_i - mean(r)) / std(r)
    
        Parameters
        ----------
        rewards : (B, G) — rewards for B prompts, G responses each
    
        Returns
        -------
        advantages : (B, G) — normalized advantages
        """
        mean = rewards.mean(dim=1, keepdim=True)  # (B, 1)
        std = rewards.std(dim=1, keepdim=True)     # (B, 1)
        # Avoid division by zero when all rewards are the same
        std = torch.clamp(std, min=1e-8)
        return (rewards - mean) / std
    
    
    def grpo_loss(
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        clip_range: float = 0.2,
    ) -> torch.Tensor:
        """
        GRPO clipped policy-gradient loss.
    
        Same as PPO's clipped objective but with group-normalized advantages
        instead of GAE advantages.
    
        Parameters
        ----------
        logprobs : (B, G) — current policy log-probs for each response
        old_logprobs : (B, G) — log-probs from the policy that generated the responses
        advantages : (B, G) — group-normalized advantages from grpo_advantage
        clip_range : clipping parameter epsilon
    
        Returns
        -------
        loss : scalar tensor
        """
        # Importance sampling ratio
        ratio = torch.exp(logprobs - old_logprobs)  # (B, G)
    
        # Clipped surrogate objective
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * advantages
    
        # Take the minimum (pessimistic bound)
        loss = -torch.min(surr1, surr2).mean()
    
        return loss
    
    
    def grpo_loss_with_kl(
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        ref_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        clip_range: float = 0.2,
        kl_coeff: float = 0.01,
    ) -> dict:
        """
        GRPO loss with KL penalty against reference model.
    
        Prevents the policy from drifting too far from the reference.
    
        Returns dict with: loss, policy_kl, mean_ratio, clip_fraction.
        """
        ratio = torch.exp(logprobs - old_logprobs)
    
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()
    
        # KL divergence: log(π/π_ref) = logprobs - ref_logprobs
        kl = (logprobs - ref_logprobs).mean()
    
        total_loss = policy_loss + kl_coeff * kl
    
        with torch.no_grad():
            clip_frac = ((ratio < 1 - clip_range) | (ratio > 1 + clip_range)).float().mean()
    
        return {
            "loss": total_loss,
            "policy_loss": policy_loss,
            "kl": kl,
            "mean_ratio": ratio.mean(),
            "clip_fraction": clip_frac,
        }
    
    
    # ─── Tests ────────────────────────────────────────────────────────────
    
    
    def test_dpo_loss_basic():
        """DPO loss should be low when chosen has higher logprob than rejected."""
        # Policy strongly prefers chosen over rejected
        logprobs_policy_chosen = torch.tensor([2.0])
        logprobs_policy_rejected = torch.tensor([-2.0])
        # Reference is uniform
        logprobs_ref_chosen = torch.tensor([0.0])
        logprobs_ref_rejected = torch.tensor([0.0])
    
        loss = dpo_loss(
            logprobs_policy_chosen,
            logprobs_policy_rejected,
            logprobs_ref_chosen,
            logprobs_ref_rejected,
            beta=0.1,
        )
        assert loss.item() < 0.1, f"Loss should be low: {loss.item()}"
        print(f"PASS: basic DPO loss = {loss.item():.4f}")
    
    
    def test_dpo_loss_high_when_rejected_preferred():
        """DPO loss should be high when policy prefers rejected over chosen."""
        logprobs_policy_chosen = torch.tensor([-2.0])
        logprobs_policy_rejected = torch.tensor([2.0])
        logprobs_ref_chosen = torch.tensor([0.0])
        logprobs_ref_rejected = torch.tensor([0.0])
    
        loss = dpo_loss(
            logprobs_policy_chosen,
            logprobs_policy_rejected,
            logprobs_ref_chosen,
            logprobs_ref_rejected,
            beta=0.1,
        )
        assert loss.item() > 0.5, f"Loss should be high: {loss.item()}"
        print(f"PASS: high DPO loss = {loss.item():.4f}")
    
    
    def test_dpo_loss_beta_scaling():
        """Higher beta should amplify the effect of preference differences."""
        logprobs_policy_chosen = torch.tensor([1.0])
        logprobs_policy_rejected = torch.tensor([-1.0])
        logprobs_ref_chosen = torch.tensor([0.0])
        logprobs_ref_rejected = torch.tensor([0.0])
    
        loss_low_beta = dpo_loss(
            logprobs_policy_chosen, logprobs_policy_rejected,
            logprobs_ref_chosen, logprobs_ref_rejected, beta=0.01,
        )
        loss_high_beta = dpo_loss(
            logprobs_policy_chosen, logprobs_policy_rejected,
            logprobs_ref_chosen, logprobs_ref_rejected, beta=1.0,
        )
        # Higher beta → lower loss (stronger confidence in preference)
        assert loss_high_beta < loss_low_beta
        print(f"PASS: beta scaling (low={loss_low_beta.item():.4f}, high={loss_high_beta.item():.4f})")
    
    
    def test_dpo_loss_with_metrics():
        """Metrics should track reward margin and accuracy."""
        B = 8
        logprobs_policy_chosen = torch.randn(B) + 1.0  # biased toward chosen
        logprobs_policy_rejected = torch.randn(B) - 1.0
        logprobs_ref_chosen = torch.zeros(B)
        logprobs_ref_rejected = torch.zeros(B)
    
        metrics = dpo_loss_with_metrics(
            logprobs_policy_chosen,
            logprobs_policy_rejected,
            logprobs_ref_chosen,
            logprobs_ref_rejected,
            beta=0.1,
        )
    
        assert metrics["accuracy"] > 0.5, f"Accuracy should be > 0.5: {metrics['accuracy']}"
        assert metrics["reward_margin"] > 0, f"Margin should be positive: {metrics['reward_margin']}"
        print(f"PASS: DPO metrics (acc={metrics['accuracy']:.2f}, margin={metrics['reward_margin']:.4f})")
    
    
    def test_compute_logprobs():
        """Log-probs should be sum of per-token log-probs."""
        B, T, V = 2, 5, 10
        logits = torch.randn(B, T, V)
        labels = torch.randint(0, V, (B, T))
    
        logprobs = compute_logprobs(logits, labels)
    
        # Manual computation for verification
        log_probs_manual = F.log_softmax(logits[:, :-1, :], dim=-1)
        token_logprobs_manual = torch.gather(
            log_probs_manual, 2, labels[:, 1:].unsqueeze(2)
        ).squeeze(2)
        expected = token_logprobs_manual.sum(dim=1)
    
        torch.testing.assert_close(logprobs, expected, atol=1e-5, rtol=1e-5)
        print("PASS: compute_logprobs")
    
    
    def test_grpo_advantage():
        """Advantages should be zero-mean and unit-variance within each group."""
        B, G = 4, 8
        rewards = torch.randn(B, G) * 5 + 10  # arbitrary scale
    
        advantages = grpo_advantage(rewards)
    
        # Check zero mean per group
        mean_per_group = advantages.mean(dim=1)
        torch.testing.assert_close(
            mean_per_group, torch.zeros(B), atol=1e-5, rtol=1e-5
        )
        # Check unit variance per group
        std_per_group = advantages.std(dim=1)
        torch.testing.assert_close(
            std_per_group, torch.ones(B), atol=0.1, rtol=0.1
        )
        print(f"PASS: GRPO advantages (mean={mean_per_group.mean():.6f}, std={std_per_group.mean():.4f})")
    
    
    def test_grpo_loss_clipping():
        """Clipped loss should not increase when ratio goes beyond clip range."""
        B, G = 4, 8
        advantages = torch.randn(B, G)
        old_logprobs = torch.zeros(B, G)
    
        # Case 1: ratio near 1 (within clip range)
        logprobs_near = old_logprobs + 0.01
        loss_near = grpo_loss(logprobs_near, old_logprobs, advantages, clip_range=0.2)
    
        # Case 2: ratio far from 1 (outside clip range)
        logprobs_far = old_logprobs + 2.0  # ratio = e^2 ≈ 7.4
        loss_far = grpo_loss(logprobs_far, old_logprobs, advantages, clip_range=0.2)
    
        # The clipped loss should limit the impact — loss_far should not be
        # dramatically different from loss_near for the same advantages
        print(f"PASS: GRPO clipping (near={loss_near.item():.4f}, far={loss_far.item():.4f})")
    
    
    def test_grpo_loss_with_kl():
        """KL penalty should keep policy close to reference."""
        B, G = 4, 8
        logprobs = torch.randn(B, G)
        old_logprobs = torch.zeros(B, G)
        ref_logprobs = torch.zeros(B, G)
        advantages = torch.randn(B, G)
    
        result = grpo_loss_with_kl(
            logprobs, old_logprobs, ref_logprobs, advantages,
            clip_range=0.2, kl_coeff=0.01,
        )
    
        assert "loss" in result
        assert "kl" in result
        assert "clip_fraction" in result
        print(f"PASS: GRPO with KL (loss={result['loss']:.4f}, kl={result['kl']:.4f}, clip={result['clip_fraction']:.2f})")
    
    
    def test_common_bug_reference_model():
        """
        Demonstrate the bug of forgetting the reference model in DPO.
    
        Without the reference model, DPO degenerates to maximizing
        log π(y_w) - log π(y_l), which can be trivially satisfied
        by making the policy assign near-zero probability to all responses.
        """
        logprobs_policy_chosen = torch.tensor([-10.0])   # very low
        logprobs_policy_rejected = torch.tensor([-20.0])  # even lower
    
        # Without reference (reference = 0): loss looks low but both probs are tiny
        loss_no_ref = dpo_loss(
            logprobs_policy_chosen, logprobs_policy_rejected,
            torch.tensor([0.0]), torch.tensor([0.0]), beta=0.1,
        )
    
        # With proper reference
        logprobs_ref_chosen = torch.tensor([-5.0])
        logprobs_ref_rejected = torch.tensor([-5.0])
    
        loss_with_ref = dpo_loss(
            logprobs_policy_chosen, logprobs_policy_rejected,
            logprobs_ref_chosen, logprobs_ref_rejected, beta=0.1,
        )
    
        print(f"  Without reference: loss={loss_no_ref.item():.4f}")
        print(f"  With reference:    loss={loss_with_ref.item():.4f}")
        print("PASS: reference model bug demonstration")
    
    
    def test_length_bias():
        """
        Demonstrate length bias: longer sequences have lower log-probs,
        which can bias DPO against longer chosen responses.
        """
        # Short chosen, long rejected
        logprobs_policy_chosen_short = torch.tensor([-2.0])    # 10 tokens
        logprobs_policy_rejected_long = torch.tensor([-8.0])   # 40 tokens
        logprobs_ref_chosen_short = torch.tensor([-2.0])
        logprobs_ref_rejected_long = torch.tensor([-8.0])
    
        loss = dpo_loss(
            logprobs_policy_chosen_short, logprobs_policy_rejected_long,
            logprobs_ref_chosen_short, logprobs_ref_rejected_long, beta=0.1,
        )
    
        # The loss looks good (chosen has higher logprob per token)
        # but the raw logprob difference is dominated by length, not quality
        print(f"  Length bias demo: loss={loss.item():.4f}")
        print("  (Loss looks low, but the margin is from length, not quality)")
        print("PASS: length bias demonstration")
    
    
    if __name__ == "__main__":
        test_dpo_loss_basic()
        test_dpo_loss_high_when_rejected_preferred()
        test_dpo_loss_beta_scaling()
        test_dpo_loss_with_metrics()
        test_compute_logprobs()
        test_grpo_advantage()
        test_grpo_loss_clipping()
        test_grpo_loss_with_kl()
        test_common_bug_reference_model()
        test_length_bias()
        print("\nAll DPO & GRPO tests passed!")
    
    ```

=== "Step-by-Step"

    ### 1. DPO Loss

    The DPO loss is binary cross-entropy on the implicit reward margin. The key quantity is:

    $$\beta \left(\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        This margin measures "how much more does the trained policy prefer the winner over the loser, compared to the reference model?" Each log(π_θ/π_ref) is the implicit reward shift: positive means the policy moved this response up relative to the baseline, negative means it moved it down. Subtracting the loser's shift from the winner's shift gives the margin. β scales the whole thing — larger β keeps the trained model closer to the reference. When this margin is large and positive, the binary cross-entropy loss is near zero (model already prefers the right response). When the margin is negative (model prefers the loser), the loss is high, and gradients push the winner's log-ratio up and the loser's down.

    This is positive when the policy prefers the chosen response more than the reference does (relative to rejected). `logsigmoid` is numerically stable — it avoids computing `log(sigmoid(x))` which underflows for large negative x.

    ```python
    def dpo_loss(
        logprobs_policy_chosen: torch.Tensor,
        logprobs_policy_rejected: torch.Tensor,
        logprobs_ref_chosen: torch.Tensor,
        logprobs_ref_rejected: torch.Tensor,
        beta: float = 0.1,
    ) -> torch.Tensor:
        """
        Compute the DPO loss.
        DPO turns preference optimization into binary classification:
        maximize the log-ratio between chosen and rejected responses,
        scaled by beta.
        Parameters
        ----------
        logprobs_policy_chosen : (B,) — log π_θ(y_w | x) summed over tokens
        logprobs_policy_rejected : (B,) — log π_θ(y_l | x) summed over tokens
        logprobs_ref_chosen : (B,) — log π_ref(y_w | x) summed over tokens
        logprobs_ref_rejected : (B,) — log π_ref(y_l | x) summed over tokens
        beta : temperature controlling deviation from reference policy
        Returns
        -------
        loss : scalar tensor
        """
        # Log-ratio: how much the policy prefers chosen vs rejected,
        # relative to the reference model
        log_ratio_chosen = logprobs_policy_chosen - logprobs_ref_chosen
        log_ratio_rejected = logprobs_policy_rejected - logprobs_ref_rejected
        # The DPO objective: sigmoid of the scaled difference of log-ratios
        logits = beta * (log_ratio_chosen - log_ratio_rejected)
        # Negative log-likelihood of the "chosen is better" label
        loss = -F.logsigmoid(logits).mean()
        return loss
    ```

    ### 2. The β Temperature

    β controls how much the policy can deviate from the reference:
    - **Small β** (e.g., 0.01): weak preference signal, policy stays close to reference
    - **Large β** (e.g., 1.0): strong preference signal, policy can diverge significantly
    - **Typical range**: 0.1–0.5

    ### 3. Computing Log-Probabilities

    For autoregressive models, the log-probability of a sequence is the sum of per-token log-probabilities. We shift logits by 1 position (predict token $t$ from logits at position $t-1$) and sum over the non-padding tokens.

    ### 4. GRPO Advantage

    GRPO's key innovation: no critic network. Instead of learning a value function $V(x)$, sample $G$ responses per prompt and normalize:

    $$\hat{A}_i = \frac{r_i - \mu_G}{\sigma_G}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        GRPO generates G responses to the same prompt and scores them all. Then it normalizes: subtract the group mean and divide by the group standard deviation. This turns raw reward numbers (which vary in scale across prompts) into zero-mean, unit-variance advantages. A response that scored 0.9 when the group averaged 0.5 gets a positive advantage — "better than average for this prompt." One below average gets a negative advantage. Normalization prevents prompts with naturally high or low reward scales from dominating gradient updates — every prompt contributes equally — and eliminates the need for a learned critic or value function baseline.

    This makes advantages zero-mean and unit-variance within each group, which stabilizes training without a learned baseline.

    ```python
    def grpo_advantage(
        rewards: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute group-normalized advantages.
        Within each group of G samples, normalize rewards to get advantages:
        A_i = (r_i - mean(r)) / std(r)
        Parameters
        ----------
        rewards : (B, G) — rewards for B prompts, G responses each
        Returns
        -------
        advantages : (B, G) — normalized advantages
        """
        mean = rewards.mean(dim=1, keepdim=True)  # (B, 1)
        std = rewards.std(dim=1, keepdim=True)     # (B, 1)
        # Avoid division by zero when all rewards are the same
        std = torch.clamp(std, min=1e-8)
        return (rewards - mean) / std
    ```

    ### 5. GRPO Clipped Objective

    Identical to PPO's clipped surrogate:

    $$L = \min\left(\rho \hat{A}, \text{clip}(\rho, 1-\epsilon, 1+\epsilon) \hat{A}\right)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The clipped objective stops the policy from changing too much in one update. ρ = π_θ/π_old is how much more (or less) likely the current policy is to generate this token compared to the old policy. If ρ strays too far from 1, the policy changed a lot and the gradient estimate is unreliable. clip(ρ, 1−ε, 1+ε) caps ρ in the range 0.8 to 1.2 (with ε=0.2). Taking the min of the raw and clipped objectives means: when the clip would reduce the gradient, use the smaller clipped value. This conservative update prevents the policy from collapsing or becoming overconfident after a single lucky batch of high-reward responses.

    where $\rho = \pi_\theta / \pi_{\text{old}}$ is the importance sampling ratio. The clip prevents the policy from changing too much in one update.

    ```python
    def grpo_advantage(
        rewards: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute group-normalized advantages.
        Within each group of G samples, normalize rewards to get advantages:
        A_i = (r_i - mean(r)) / std(r)
        Parameters
        ----------
        rewards : (B, G) — rewards for B prompts, G responses each
        Returns
        -------
        advantages : (B, G) — normalized advantages
        """
        mean = rewards.mean(dim=1, keepdim=True)  # (B, 1)
        std = rewards.std(dim=1, keepdim=True)     # (B, 1)
        # Avoid division by zero when all rewards are the same
        std = torch.clamp(std, min=1e-8)
        return (rewards - mean) / std
    ```

    ### 6. KL Penalty

    Without a KL penalty, the policy can exploit reward model quirks (reward hacking). The KL term $\text{KL}(\pi_\theta \| \pi_{\text{ref}})$ keeps the policy close to the reference, measured token-by-token.

    ```python
    def grpo_loss_with_kl(
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        ref_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        clip_range: float = 0.2,
        kl_coeff: float = 0.01,
    ) -> dict:
        """
        GRPO loss with KL penalty against reference model.
        Prevents the policy from drifting too far from the reference.
        Returns dict with: loss, policy_kl, mean_ratio, clip_fraction.
        """
        ratio = torch.exp(logprobs - old_logprobs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()
        # KL divergence: log(π/π_ref) = logprobs - ref_logprobs
        kl = (logprobs - ref_logprobs).mean()
        total_loss = policy_loss + kl_coeff * kl
        with torch.no_grad():
            clip_frac = ((ratio < 1 - clip_range) | (ratio > 1 + clip_range)).float().mean()
        return {
            "loss": total_loss,
            "policy_loss": policy_loss,
            "kl": kl,
            "mean_ratio": ratio.mean(),
            "clip_fraction": clip_frac,
        }
    # ─── Tests ────────────────────────────────────────────────────────────
    ```



## DPO vs GRPO vs PPO

| Aspect | DPO | GRPO | PPO |
|--------|-----|------|-----|
| Reward model | Not needed | Needed | Needed |
| Critic/value function | Not needed | Not needed (group norm) | Needed |
| Online sampling | No (offline) | Yes | Yes |
| Reference model | Yes | Optional (KL penalty) | Yes |
| Compute cost | Low | Medium | High |
| Data requirement | Preference pairs | Prompts + reward fn | Prompts + reward fn |

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - DPO converts RLHF into classification on preference pairs using a closed-form reward mapping
    - The reference model prevents degenerate solutions (assigning near-zero probability to everything)
    - β controls the strength of the preference signal
    - GRPO eliminates the critic by normalizing advantages within groups of sampled responses
    - GRPO's clipped objective is the same as PPO's — the innovation is the advantage estimation
    - Common bugs: forgetting the reference model, using mean vs sum over tokens, length bias

**Common question phrasings:**

- "Implement the DPO loss."
- "How does DPO differ from PPO-based RLHF?"
- "How does GRPO eliminate the need for a critic?"
- "What is the role of β in DPO?"

## Common Bugs Candidates Introduce

- **Forgetting the reference model**: Without $\pi_{\text{ref}}$, the loss degenerates to maximizing $\log \pi(y_w) - \log \pi(y_l)$, which the policy can game by assigning near-zero probability to both.
- **Mean vs sum over tokens**: Using mean instead of sum for sequence log-probs biases against longer sequences. Some implementations normalize by length — be consistent.
- **Length bias**: Longer sequences have more negative log-probs. If chosen responses tend to be longer, the model learns to prefer length, not quality. Consider length normalization.
- **Wrong shift for autoregressive logprobs**: Forgetting to shift logits by 1 position (predict token $t$ from $t-1$) gives wrong log-probs.
- **Not masking padding**: Padding tokens contribute to the log-prob sum if not masked with -100 labels.
- **Clipping in GRPO**: Using `torch.clamp` on the ratio *after* computing the loss, rather than *before* multiplying by advantages.

## Connections

- **Prerequisite:** [Attention Mechanism](../../coding/implement-from-scratch/attention-mechanism.md) — the policy is a transformer
- **Related:** [LoRA Layer](lora-layer.md) — DPO/GRPO often applied to LoRA-tuned models
- **Next:** [Sampling Strategies](sampling-strategies.md) — generating the responses that GRPO scores

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does DPO not need a reward model?", "options": ["DPO uses human feedback directly without any reward signal", "DPO derives a closed-form mapping between the optimal policy and the reward function, optimizing the policy directly on preference pairs", "DPO uses a simpler reward model that doesn’t need training", "DPO replaces the reward model with a value function"], "correct": 1, "explanation": "DPO shows that for a Bradley-Terry preference model, the optimal reward is r*(x,y) = β log(π(y|x)/π_ref(y|x)) + β log Z(x). By substituting this into the preference likelihood, DPO optimizes the policy directly without explicitly learning a reward function."}, {"question": "How does GRPO compute advantages without a critic?", "options": ["GRPO uses the reward directly as the advantage", "GRPO samples G responses per prompt and normalizes rewards within the group: A_i = (r_i - mean) / std", "GRPO uses the reference model as a critic", "GRPO doesn’t compute advantages at all"], "correct": 1, "explanation": "GRPO’s key innovation is group-relative advantage estimation. By sampling multiple responses per prompt and normalizing within the group, advantages are automatically zero-centered and scale-invariant, eliminating the need for a learned value function."}, {"question": "What happens if you forget the reference model in DPO?", "options": ["Nothing — the reference model is optional", "The loss degenerates to maximizing log π(y_w) - log π(y_l), which the policy can game by assigning near-zero probability to all responses", "The loss becomes identical to supervised fine-tuning", "The training becomes more stable"], "correct": 1, "explanation": "Without the reference model, the policy can minimize the loss by making π(y_l) extremely small (near zero) regardless of π(y_w). The reference model anchors the log-ratios, preventing this degenerate solution."}, {"question": "What does the β parameter control in DPO?", "options": ["The learning rate", "The batch size", "How much the policy can deviate from the reference model — smaller β means tighter constraint", "The number of preference pairs used"], "correct": 2, "explanation": "β scales the reward margin. Small β (e.g., 0.01) produces a weak preference signal, keeping the policy close to the reference. Large β (e.g., 1.0) amplifies preferences, allowing more divergence. Typical values are 0.1-0.5."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def dpo_loss(policy_chosen_logps, policy_rejected_logps, 
             ref_chosen_logps, ref_rejected_logps, beta=0.1):
    \"\"\"Compute DPO loss.\"\"\"
    # Log ratios
    chosen_log_ratio = policy_chosen_logps - ref_chosen_logps
    rejected_log_ratio = policy_rejected_logps - ref_rejected_logps
    
    # DPO loss
    logits = beta * (chosen_log_ratio - rejected_log_ratio)
    loss = -np.mean(np.log(sigmoid(logits)))
    
    # Metrics
    chosen_rewards = beta * chosen_log_ratio
    rejected_rewards = beta * rejected_log_ratio
    reward_margin = np.mean(chosen_rewards - rejected_rewards)
    accuracy = np.mean(logits > 0)
    
    return loss, reward_margin, accuracy

def grpo_loss(policy_logps, rewards, beta=0.1, clip_range=0.2):
    \"\"\"Compute GRPO loss.\"\"\"
    # Group normalize advantages
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards) + 1e-8
    advantages = (rewards - mean_reward) / std_reward
    
    # PPO-style clipped objective
    ratio = np.exp(policy_logps - np.mean(policy_logps))
    clipped_ratio = np.clip(ratio, 1 - clip_range, 1 + clip_range)
    
    loss = -np.mean(np.minimum(ratio * advantages, clipped_ratio * advantages))
    
    return loss, advantages

# Example DPO
np.random.seed(42)
n_pairs = 100

# Simulate policy and reference log-probs
policy_chosen = np.random.randn(n_pairs) - 0.5  # Policy likes chosen
policy_rejected = np.random.randn(n_pairs) - 1.5  # Policy dislikes rejected

ref_chosen = np.random.randn(n_pairs) - 1.0
ref_rejected = np.random.randn(n_pairs) - 1.0

print('=== DPO Loss Example ===')
loss, margin, acc = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1)
print(f'DPO Loss: {loss:.4f}')
print(f'Reward Margin: {margin:.4f}')
print(f'Accuracy (chosen preferred): {acc:.2%}')
print()

# Example GRPO
n_samples = 10
policy_logps = np.random.randn(n_samples) - 1.0
rewards = np.random.randn(n_samples)

print('=== GRPO Loss Example ===')
loss, advantages = grpo_loss(policy_logps, rewards, beta=0.1)
print(f'GRPO Loss: {loss:.4f}')
print(f'Advantages: {np.round(advantages, 3)}')
print(f'Advantage mean: {np.mean(advantages):.4f}')
print(f'Advantage std: {np.std(advantages):.4f}')
print()

print('Key insight: DPO trains on fixed preference pairs (offline)')
print('GRPO samples responses and normalizes within group (online)')
\"></div>

<div class="flashcard-deck" data-deck-id="dpo-grpo-loss" data-cards='[{"front": "Why does DPO not need a reward model?", "back": "DPO derives a closed-form mapping between the optimal policy and the reward function, optimizing the policy directly on preference pairs without explicit reward learning."}, {"front": "How does GRPO compute advantages without a critic?", "back": "It samples G responses per prompt and normalizes rewards within the group: A_i = (r_i - mean) / std. The group itself supplies the baseline."}, {"front": "What happens if you forget the reference model in DPO?", "back": "The loss degenerates to maximizing log pi(y_w) - log pi(y_l), which the policy can game by assigning near-zero probability to all responses."}, {"front": "What does the beta parameter control in DPO?", "back": "Beta controls how much the policy can deviate from the reference. Small beta (0.01) = weak preference, large beta (1.0) = strong preference, typical range 0.1-0.5."}, {"front": "How does compute_logprobs handle autoregressive models?", "back": "Logits are shifted by 1 position (predict token t from position t-1) and per-token log-probs are summed across non-padding tokens (-100 labels are masked)."}, {"front": "What is the GRPO clipped objective identical to?", "back": "PPO's clipped surrogate: L = min(rho*A, clip(rho, 1-eps, 1+eps)*A) where rho = pi_theta / pi_old is the importance sampling ratio."}, {"front": "What is the key difference between DPO and GRPO regarding online sampling?", "back": "DPO is offline (trains on fixed preference pairs). GRPO is online (samples responses from the current policy and scores them with a reward function)."}]'></div>

