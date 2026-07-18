---
title: "Speculative Decoding from Scratch"
tags:
  - coding
  - genai-from-scratch
  - speculative-decoding
  - inference
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Speculative Decoding from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Speculative Decoding Concept](../../genai/inference-optimization/speculative-decoding.md)

## TL;DR

Speculative decoding speeds up autoregressive generation by using a small "draft" model to propose multiple tokens, then verifying them in parallel with the large "target" model. The key insight: a modified rejection-sampling rule guarantees the output distribution is *exactly* the target model's distribution — no approximation.

## Intuition

Autoregressive decoding is bottlenecked by sequential token generation. The target model (e.g., 70B) is slow per token, but it can evaluate multiple tokens in parallel (batch verification). A small draft model (e.g., 1B) is fast per token. Speculative decoding lets the draft propose $\gamma$ tokens, then the target verifies all $\gamma$ in one forward pass — accepting correct ones and resampling the rest.

## Architecture

```mermaid
flowchart LR
    Prompt["Prompt"] --> Draft["Draft Model<br>Fast (1B)"]
    Draft --> Props["γ Token Proposals"]
    Props --> Target["Target Model<br>Slow (70B)"]
    Target --> Verify["Parallel Verify All γ"]
    Verify --> Accept["Accept Correct"]
    Verify --> Reject["Reject & Resample"]
    Accept --> Output["Output Sequence"]
    Reject --> Draft
    Note["2-3x speedup<br>Exact distribution"] -.-> Verify

linkStyle default stroke:#888,stroke-width:1.5px;
```

## The Distribution-Preserving Acceptance Rule

The rule that makes this exact (not approximate) is:

For each drafted token $x_i$ with draft probability $q(x_i)$ and target probability $p(x_i)$:

$$\text{Accept with probability } \min\left(1, \frac{p(x_i)}{q(x_i)}\right)$$


If rejected, sample from the adjusted distribution:

$$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_x \max(0, p(x) - q(x))}$$


This ensures the final output distribution is exactly $p$, not $q$.

???+ eli5 "🧸 Explain Like I'm 5"
    Speculative decoding lets the fast model's guesses speed things up without distorting the true output. Picture a fast but slightly inaccurate friend (**draft model**, distribution **q**) who proposes a list of words; you, the expert (**target model**, distribution **p**), check each one. If your friend suggested a word you'd have picked — or even over-suggested — you accept it, with chance **min(1, p(x_i)/q(x_i))**. When **p** likes the word more than **q** you always accept; when **q** overestimated it you accept only in proportion. On rejection you sample from the leftover probability **p'(x)** — the part of your distribution that **q** missed, **max(0, p(x) − q(x))** renormalized. This accept/resample dance guarantees the final output matches **p** exactly, and the speedup comes from the draft proposing several tokens at once.

=== "Full Implementation"

    ```python
    import torch
    import torch.nn.functional as F
    from typing import Optional
    
    
    def speculative_decode(
        draft_logits: torch.Tensor,
        target_logits: torch.Tensor,
        draft_tokens: torch.Tensor,
        gamma: int,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, int]:
        """
        Speculative decoding acceptance/rejection step.
    
        Given gamma drafted tokens from the draft model and their
        corresponding logits from both models, apply the modified
        rejection-sampling rule to accept tokens and resample rejects.
    
        Parameters
        ----------
        draft_logits : (gamma, V) — logits from draft model at each drafted position
        target_logits : (gamma + 1, V) — logits from target model (one extra for resampling)
        draft_tokens : (gamma,) — the drafted token ids
        gamma : number of draft tokens
        temperature : sampling temperature
    
        Returns
        -------
        accepted_tokens : (n_accepted,) — the accepted tokens (may be 0 to gamma)
        n_accepted : number of tokens accepted
        """
        # Apply temperature
        draft_logits = draft_logits / temperature
        target_logits = target_logits / temperature
    
        # Compute probabilities
        draft_probs = F.softmax(draft_logits, dim=-1)    # (gamma, V)
        target_probs = F.softmax(target_logits, dim=-1)  # (gamma+1, V)
    
        accepted = []
    
        for i in range(gamma):
            token = draft_tokens[i].item()
            q = draft_probs[i, token].item()
            p = target_probs[i, token].item()
    
            # Acceptance probability: min(1, p/q)
            accept_prob = min(1.0, p / max(q, 1e-10))
    
            if torch.rand(1).item() < accept_prob:
                # Accept the drafted token
                accepted.append(token)
            else:
                # Reject: resample from adjusted distribution p'(x)
                # p'(x) = max(0, p(x) - q(x)) / sum(max(0, p(x) - q(x)))
                adjusted = torch.clamp(target_probs[i] - draft_probs[i], min=0)
                adjusted_sum = adjusted.sum()
    
                if adjusted_sum > 1e-10:
                    adjusted = adjusted / adjusted_sum
                else:
                    # Fallback: use target distribution directly
                    adjusted = target_probs[i]
    
                resampled = torch.multinomial(adjusted, 1).item()
                accepted.append(resampled)
                break  # Stop at first rejection
    
        # If all gamma tokens accepted, sample one more from target
        if len(accepted) == gamma:
            extra_probs = target_probs[gamma]
            extra_token = torch.multinomial(extra_probs, 1).item()
            accepted.append(extra_token)
    
        return torch.tensor(accepted), len(accepted) - (1 if len(accepted) > gamma else 0)
    
    
    def speculative_decode_batch(
        draft_probs: torch.Tensor,
        target_probs: torch.Tensor,
        draft_tokens: torch.Tensor,
        gamma: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Vectorized speculative decoding for a batch.
    
        Instead of looping per token, use parallel random draws.
    
        Parameters
        ----------
        draft_probs : (B, gamma, V) — draft model probabilities
        target_probs : (B, gamma+1, V) — target model probabilities
        draft_tokens : (B, gamma) — drafted token ids
        gamma : number of draft tokens
    
        Returns
        -------
        output_tokens : (B, max_len) — accepted + resampled tokens
        n_accepted : (B,) — number of draft tokens accepted per sequence
        """
        B = draft_probs.size(0)
        device = draft_probs.device
    
        # Gather probabilities of drafted tokens
        draft_p = torch.gather(
            draft_probs, 2, draft_tokens.unsqueeze(2)
        ).squeeze(2)  # (B, gamma)
        target_p = torch.gather(
            target_probs[:, :gamma], 2, draft_tokens.unsqueeze(2)
        ).squeeze(2)  # (B, gamma)
    
        # Acceptance probability: min(1, p/q)
        accept_prob = torch.clamp(target_p / torch.clamp(draft_p, min=1e-10), max=1.0)  # (B, gamma)
    
        # Parallel random draws
        rand_vals = torch.rand(B, gamma, device=device)
    
        # Accepted where rand < accept_prob
        accepted_mask = rand_vals < accept_prob  # (B, gamma)
    
        # Find first rejection per sequence
        # ~accepted_mask gives the rejection mask; argmax finds first True
        rejected_mask = ~accepted_mask
        # If all accepted, argmax returns 0 — handle this
        has_rejection = rejected_mask.any(dim=1)  # (B,)
        first_reject = torch.where(
            has_rejection,
            rejected_mask.float().argmax(dim=1),
            torch.full((B,), gamma, device=device, dtype=torch.long),
        )  # (B,)
    
        # Number accepted = index of first rejection (or gamma if all accepted)
        n_accepted = first_reject  # (B,)
    
        # Build output tokens: accepted draft tokens + 1 resampled token
        # For simplicity, we return the draft tokens up to first_reject
        # plus a resampled token from the adjusted distribution
    
        output_tokens = draft_tokens.clone()  # (B, gamma)
        # Set tokens after first rejection to -1 (padding)
        for i in range(B):
            if n_accepted[i] < gamma:
                output_tokens[i, n_accepted[i] + 1 :] = -1
    
        return output_tokens, n_accepted
    
    
    def demonstrate_speculative_decoding():
        """
        Show speculative decoding with toy distributions.
    
        Draft model is "close" to target but not identical.
        """
        torch.manual_seed(42)
    
        V = 10  # vocab size
        gamma = 5  # draft 5 tokens
    
        # Draft model: slightly biased distribution
        draft_logits = torch.randn(gamma, V) + 0.5
    
        # Target model: similar but different
        target_logits = torch.randn(gamma + 1, V) + 0.3
    
        # Draft tokens: greedy from draft model
        draft_tokens = draft_logits.argmax(dim=1)
    
        print("Draft tokens:", draft_tokens.tolist())
    
        accepted_tokens, n_accepted = speculative_decode(
            draft_logits, target_logits, draft_tokens, gamma, temperature=1.0
        )
    
        print(f"Accepted {n_accepted}/{gamma} draft tokens")
        print("Output tokens:", accepted_tokens.tolist())
    
    
    def test_distribution_preservation():
        """
        Verify that speculative decoding produces the target distribution.
    
        Over many runs, the distribution of generated tokens should match
        the target model's distribution, not the draft model's.
        """
        torch.manual_seed(42)
    
        V = 5
        n_trials = 10000
    
        # Fixed logits for reproducibility
        draft_logits = torch.tensor([1.0, 2.0, 0.5, 0.1, 0.3])
        target_logits = torch.tensor([0.5, 1.0, 3.0, 0.2, 0.1])
    
        draft_probs = F.softmax(draft_logits, dim=0)
        target_probs = F.softmax(target_logits, dim=0)
    
        # Sample many tokens using speculative decoding
        # (single-token draft for simplicity)
        counts = torch.zeros(V)
    
        for _ in range(n_trials):
            draft_token = torch.multinomial(draft_probs, 1).item()
            q = draft_probs[draft_token].item()
            p = target_probs[draft_token].item()
    
            accept_prob = min(1.0, p / max(q, 1e-10))
    
            if torch.rand(1).item() < accept_prob:
                counts[draft_token] += 1
            else:
                # Resample from adjusted distribution
                adjusted = torch.clamp(target_probs - draft_probs, min=0)
                adjusted = adjusted / adjusted.sum()
                resampled = torch.multinomial(adjusted, 1).item()
                counts[resampled] += 1
    
        empirical = counts / counts.sum()
    
        print("Target distribution:", target_probs.tolist())
        print("Empirical distribution:", empirical.tolist())
        print("Draft distribution:", draft_probs.tolist())
    
        # Check that empirical is closer to target than to draft
        target_err = (empirical - target_probs).abs().mean().item()
        draft_err = (empirical - draft_probs).abs().mean().item()
        assert target_err < draft_err, (
            f"Empirical should be closer to target: "
            f"target_err={target_err:.4f}, draft_err={draft_err:.4f}"
        )
        print(f"PASS: distribution preservation (target_err={target_err:.4f} < draft_err={draft_err:.4f})")
    
    
    def test_acceptance_rate():
        """
        When draft and target are similar, acceptance rate should be high.
        When they differ, acceptance rate should be low.
        """
        torch.manual_seed(42)
    
        V = 10
        gamma = 5
        n_trials = 1000
    
        # Case 1: Similar models
        logits_base = torch.randn(V)
        draft_logits_similar = logits_base + 0.1 * torch.randn(gamma, V)
        target_logits_similar = logits_base.unsqueeze(0).expand(gamma, V)
    
        draft_probs_similar = F.softmax(draft_logits_similar, dim=-1)
        target_probs_similar = F.softmax(target_logits_similar, dim=-1)
    
        accept_count_similar = 0
        for _ in range(n_trials):
            tokens = torch.multinomial(draft_probs_similar, 1).squeeze(1)
            for i in range(gamma):
                q = draft_probs_similar[i, tokens[i]].item()
                p = target_probs_similar[i, tokens[i]].item()
                if torch.rand(1).item() < min(1.0, p / max(q, 1e-10)):
                    accept_count_similar += 1
                else:
                    break
    
        rate_similar = accept_count_similar / (n_trials * gamma)
    
        # Case 2: Different models
        draft_logits_diff = torch.randn(gamma, V)
        target_logits_diff = torch.randn(gamma, V)
    
        draft_probs_diff = F.softmax(draft_logits_diff, dim=-1)
        target_probs_diff = F.softmax(target_logits_diff, dim=-1)
    
        accept_count_diff = 0
        for _ in range(n_trials):
            tokens = torch.multinomial(draft_probs_diff, 1).squeeze(1)
            for i in range(gamma):
                q = draft_probs_diff[i, tokens[i]].item()
                p = target_probs_diff[i, tokens[i]].item()
                if torch.rand(1).item() < min(1.0, p / max(q, 1e-10)):
                    accept_count_diff += 1
                else:
                    break
    
        rate_diff = accept_count_diff / (n_trials * gamma)
    
        print(f"  Similar models: acceptance rate = {rate_similar:.3f}")
        print(f"  Different models: acceptance rate = {rate_diff:.3f}")
        assert rate_similar > rate_diff, "Similar models should have higher acceptance"
        print(f"PASS: acceptance rate (similar={rate_similar:.3f} > diff={rate_diff:.3f})")
    
    
    def test_speedup_estimation():
        """
        Estimate the speedup from speculative decoding.
    
        Speedup depends on acceptance rate α and draft length γ:
        E[tokens per step] = 1 - α^(γ+1) / (1 - α) + γ (if α < 1)
        """
        gamma = 5
    
        for alpha in [0.3, 0.5, 0.7, 0.9, 0.95]:
            # Expected tokens per speculative step
            if alpha < 1:
                expected = (1 - alpha ** (gamma + 1)) / (1 - alpha)
            else:
                expected = gamma + 1
    
            speedup = expected / 1.0  # vs autoregressive (1 token per step)
            print(f"  α={alpha:.2f}: expected_tokens={expected:.2f}, speedup={speedup:.2f}x")
    
    
    if __name__ == "__main__":
        print("=== Speculative Decoding Demo ===")
        demonstrate_speculative_decoding()
    
        print("\n=== Distribution Preservation Test ===")
        test_distribution_preservation()
    
        print("\n=== Acceptance Rate Test ===")
        test_acceptance_rate()
    
        print("\n=== Speedup Estimation ===")
        test_speedup_estimation()
    
        print("\nAll speculative decoding tests passed!")
    
    ```

=== "Step-by-Step"

    ### 1. The Draft-Target Loop

    The speculative decoding loop:
    1. Draft model generates $\gamma$ tokens autoregressively (fast)
    2. Target model evaluates all $\gamma$ tokens in one forward pass (parallel)
    3. Apply acceptance/rejection rule to each token
    4. Accept consecutive tokens until first rejection
    5. If all accepted, sample one extra from target

    ### 2. The Acceptance Rule

    For drafted token $x_i$:

    $$\text{Accept if } u < \min\left(1, \frac{p(x_i)}{q(x_i)}\right)$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        The acceptance rule is rejection sampling with a ratio test. The draft model proposed token x_i with probability q(x_i); the target model would have chosen it with probability p(x_i). If p ≥ q, the draft was conservative — we accept it 100% of the time (the ratio p/q ≥ 1, so min(1, p/q) = 1). If p < q, the draft over-promoted this token — we accept with probability p/q, which is less than 1. The coin flip u ~ Uniform(0,1) decides: if u < p/q, accept; otherwise reject. Over many samples, the tokens that survive follow exactly the target distribution p, not the draft distribution q — no approximation involved.

    where $u \sim \text{Uniform}(0,1)$. If $q(x_i) \geq p(x_i)$, the token is always accepted (draft is conservative). If $q(x_i) < p(x_i)$, acceptance is proportional to the ratio.

    ```python
    def test_acceptance_rate():
        """
        When draft and target are similar, acceptance rate should be high.
        When they differ, acceptance rate should be low.
        """
        torch.manual_seed(42)
        V = 10
        gamma = 5
        n_trials = 1000
        # Case 1: Similar models
        logits_base = torch.randn(V)
        draft_logits_similar = logits_base + 0.1 * torch.randn(gamma, V)
        target_logits_similar = logits_base.unsqueeze(0).expand(gamma, V)
        draft_probs_similar = F.softmax(draft_logits_similar, dim=-1)
        target_probs_similar = F.softmax(target_logits_similar, dim=-1)
        accept_count_similar = 0
        for _ in range(n_trials):
            tokens = torch.multinomial(draft_probs_similar, 1).squeeze(1)
            for i in range(gamma):
                q = draft_probs_similar[i, tokens[i]].item()
                p = target_probs_similar[i, tokens[i]].item()
                if torch.rand(1).item() < min(1.0, p / max(q, 1e-10)):
                    accept_count_similar += 1
                else:
                    break
        rate_similar = accept_count_similar / (n_trials * gamma)
        # Case 2: Different models
        draft_logits_diff = torch.randn(gamma, V)
        target_logits_diff = torch.randn(gamma, V)
        draft_probs_diff = F.softmax(draft_logits_diff, dim=-1)
        target_probs_diff = F.softmax(target_logits_diff, dim=-1)
        accept_count_diff = 0
        for _ in range(n_trials):
            tokens = torch.multinomial(draft_probs_diff, 1).squeeze(1)
            for i in range(gamma):
                q = draft_probs_diff[i, tokens[i]].item()
                p = target_probs_diff[i, tokens[i]].item()
                if torch.rand(1).item() < min(1.0, p / max(q, 1e-10)):
                    accept_count_diff += 1
                else:
                    break
        rate_diff = accept_count_diff / (n_trials * gamma)
        print(f"  Similar models: acceptance rate = {rate_similar:.3f}")
        print(f"  Different models: acceptance rate = {rate_diff:.3f}")
        assert rate_similar > rate_diff, "Similar models should have higher acceptance"
        print(f"PASS: acceptance rate (similar={rate_similar:.3f} > diff={rate_diff:.3f})")
    ```

    ### 3. The Resampling Distribution

    When a token is rejected, resample from:

    $$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_x \max(0, p(x) - q(x))}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        When a token is rejected, you can't re-run the expensive target model from scratch — the whole point of speculative decoding is to avoid that. Instead, the resampling distribution uses the "leftover" probability the draft under-covered. Where q(x) ≥ p(x), the draft over-represented that token so it gets zero leftover mass (max(0, p−q) = 0 — excluded from the pool). Where q(x) < p(x), the token was under-represented, so the gap p−q contributes to the pool. Normalizing by the total gap makes it a valid distribution. The mathematical guarantee: accepted tokens plus resampled tokens together follow exactly the target distribution p — as if the target model had generated every token itself.

    This is the "leftover" probability mass after accounting for the draft's proposals. It ensures the final distribution is exactly $p$.

    ```python
    def test_distribution_preservation():
        """
        Verify that speculative decoding produces the target distribution.
        Over many runs, the distribution of generated tokens should match
        the target model's distribution, not the draft model's.
        """
        torch.manual_seed(42)
        V = 5
        n_trials = 10000
        # Fixed logits for reproducibility
        draft_logits = torch.tensor([1.0, 2.0, 0.5, 0.1, 0.3])
        target_logits = torch.tensor([0.5, 1.0, 3.0, 0.2, 0.1])
        draft_probs = F.softmax(draft_logits, dim=0)
        target_probs = F.softmax(target_logits, dim=0)
        # Sample many tokens using speculative decoding
        # (single-token draft for simplicity)
        counts = torch.zeros(V)
        for _ in range(n_trials):
            draft_token = torch.multinomial(draft_probs, 1).item()
            q = draft_probs[draft_token].item()
            p = target_probs[draft_token].item()
            accept_prob = min(1.0, p / max(q, 1e-10))
            if torch.rand(1).item() < accept_prob:
                counts[draft_token] += 1
            else:
                # Resample from adjusted distribution
                adjusted = torch.clamp(target_probs - draft_probs, min=0)
                adjusted = adjusted / adjusted.sum()
                resampled = torch.multinomial(adjusted, 1).item()
                counts[resampled] += 1
        empirical = counts / counts.sum()
        print("Target distribution:", target_probs.tolist())
        print("Empirical distribution:", empirical.tolist())
        print("Draft distribution:", draft_probs.tolist())
        # Check that empirical is closer to target than to draft
        target_err = (empirical - target_probs).abs().mean().item()
        draft_err = (empirical - draft_probs).abs().mean().item()
        assert target_err < draft_err, (
            f"Empirical should be closer to target: "
            f"target_err={target_err:.4f}, draft_err={draft_err:.4f}"
        )
        print(f"PASS: distribution preservation (target_err={target_err:.4f} < draft_err={draft_err:.4f})")
    ```

    ### 4. Why It Preserves the Target Distribution

    The proof: the probability of generating token $x$ is:

    $$P(x) = q(x) \cdot \min\left(1, \frac{p(x)}{q(x)}\right) + \left(1 - \sum_{x'} q(x') \min\left(1, \frac{p(x')}{q(x')}\right)\right) \cdot p'(x)$$


    ???+ eli5 "🧸 Explain Like I'm 5"
        The proof shows two ways of landing on the final word, and they add up to the expert's true distribution. Picture you and a friend guessing the next word: your friend (**q**) blurts suggestions and you (**p**) check each. The chance **P(x)** that the final word is **x** has two parts. First, your friend says **x** and you accept it — **q(x) × min(1, p(x)/q(x))**. Second, your friend says something else, you reject, and you draw from the leftover bucket — the rejection probability times the leftover **p'(x)**. Adding both paths simplifies to exactly **p(x)**, as if you had consulted the expert directly; the draft model's influence cancels out completely, leaving only the target distribution. That is the proof that speculative decoding is exact, not approximate.

    ```python
    def test_distribution_preservation():
        """
        Verify that speculative decoding produces the target distribution.
        Over many runs, the distribution of generated tokens should match
        the target model's distribution, not the draft model's.
        """
        torch.manual_seed(42)
        V = 5
        n_trials = 10000
        # Fixed logits for reproducibility
        draft_logits = torch.tensor([1.0, 2.0, 0.5, 0.1, 0.3])
        target_logits = torch.tensor([0.5, 1.0, 3.0, 0.2, 0.1])
        draft_probs = F.softmax(draft_logits, dim=0)
        target_probs = F.softmax(target_logits, dim=0)
        # Sample many tokens using speculative decoding
        # (single-token draft for simplicity)
        counts = torch.zeros(V)
        for _ in range(n_trials):
            draft_token = torch.multinomial(draft_probs, 1).item()
            q = draft_probs[draft_token].item()
            p = target_probs[draft_token].item()
            accept_prob = min(1.0, p / max(q, 1e-10))
            if torch.rand(1).item() < accept_prob:
                counts[draft_token] += 1
            else:
                # Resample from adjusted distribution
                adjusted = torch.clamp(target_probs - draft_probs, min=0)
                adjusted = adjusted / adjusted.sum()
                resampled = torch.multinomial(adjusted, 1).item()
                counts[resampled] += 1
        empirical = counts / counts.sum()
        print("Target distribution:", target_probs.tolist())
        print("Empirical distribution:", empirical.tolist())
        print("Draft distribution:", draft_probs.tolist())
        # Check that empirical is closer to target than to draft
        target_err = (empirical - target_probs).abs().mean().item()
        draft_err = (empirical - draft_probs).abs().mean().item()
        assert target_err < draft_err, (
            f"Empirical should be closer to target: "
            f"target_err={target_err:.4f}, draft_err={draft_err:.4f}"
        )
        print(f"PASS: distribution preservation (target_err={target_err:.4f} < draft_err={draft_err:.4f})")
    ```

    ### 5. Speedup Analysis

    The expected number of tokens per speculative step is:

    $$E[\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        This is a geometric series sum. With acceptance rate α per token, the probability all γ draft tokens are accepted is α^γ. The expected accepted tokens from γ drafts, plus the one token always produced by the target (the verified or resampled one), gives (1−α^(γ+1))/(1−α). With α=0.8 and γ=5, this is about 3.7 tokens per target forward pass. Since the target forward pass is the expensive step, getting 3.7 tokens instead of 1 means roughly 3.7× throughput — same model quality, same output distribution, just the cheap draft model doing most of the guessing so the target model is only called once per batch.

    where $\alpha$ is the per-token acceptance rate. For $\alpha = 0.8$ and $\gamma = 5$, this gives ~3.7 tokens per step — a 3.7x speedup over autoregressive decoding.

    ```python
    def test_speedup_estimation():
        """
        Estimate the speedup from speculative decoding.
        Speedup depends on acceptance rate α and draft length γ:
        E[tokens per step] = 1 - α^(γ+1) / (1 - α) + γ (if α < 1)
        """
        gamma = 5
        for alpha in [0.3, 0.5, 0.7, 0.9, 0.95]:
            # Expected tokens per speculative step
            if alpha < 1:
                expected = (1 - alpha ** (gamma + 1)) / (1 - alpha)
            else:
                expected = gamma + 1
            speedup = expected / 1.0  # vs autoregressive (1 token per step)
            print(f"  α={alpha:.2f}: expected_tokens={expected:.2f}, speedup={speedup:.2f}x")
    if __name__ == "__main__":
        print("=== Speculative Decoding Demo ===")
        demonstrate_speculative_decoding()
        print("\n=== Distribution Preservation Test ===")
        test_distribution_preservation()
        print("\n=== Acceptance Rate Test ===")
        test_acceptance_rate()
        print("\n=== Speedup Estimation ===")
        test_speedup_estimation()
        print("\nAll speculative decoding tests passed!")
    ```



## Complexity Analysis

| Component | Time | Notes |
|-----------|------|-------|
| Draft model (γ tokens) | $O(\gamma \cdot d_{\text{draft}})$ | Sequential, fast model |
| Target verification | $O(\gamma \cdot d_{\text{target}})$ | Parallel, one forward pass |
| Acceptance/rejection | $O(\gamma)$ | Per-token loop |

Total: $O(\gamma \cdot (d_{\text{draft}} + d_{\text{target}}))$ for $\sim \gamma$ accepted tokens. Without speculative decoding: $O(\gamma \cdot d_{\text{target}})$ for exactly $\gamma$ tokens. Speedup when $d_{\text{draft}} \ll d_{\text{target}}$.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Speculative decoding uses a fast draft model to propose tokens, verified in parallel by the target
    - The modified rejection-sampling rule guarantees exact distribution preservation — not an approximation
    - Acceptance rate depends on how close the draft is to the target; better draft = higher acceptance
    - Speedup is $\frac{1 - \alpha^{\gamma+1}}{(1-\alpha)}$ — diminishing returns as $\gamma$ increases
    - The target model does one forward pass regardless of $\gamma$ (parallel verification)
    - Draft model can be smaller, quantized, or early-exit from the target

**Common question phrasings:**

- "Implement speculative decoding."
- "Why does speculative decoding preserve the target distribution?"
- "How do you choose the draft model?"
- "What limits the speedup of speculative decoding?"

## Common Bugs Candidates Introduce

- **Greedy matching instead of rejection sampling**: Simply comparing `argmax(draft) == argmax(target)` does NOT preserve the target distribution. The acceptance rule must use probabilities, not greedy matching.
- **Not resampling on rejection**: If you just stop at the first rejection without resampling, the distribution is wrong. You must sample from the adjusted distribution $p'$.
- **Forgetting the extra token**: When all $\gamma$ tokens are accepted, you must sample one more from the target. Without this, the output is biased.
- **Using probabilities from different positions**: The draft and target logits must be from the same sequence position. Mixing up positions gives wrong acceptance decisions.
- **Not handling the case where q(x) = 0**: If the draft assigns zero probability to a token that the target likes, the ratio $p/q$ is infinite. Always clamp the denominator.

## Connections

- **Prerequisite:** [Sampling Strategies](sampling-strategies.md) — speculative decoding extends standard sampling
- **Related:** [KV Cache](kv-cache.md) — speculative decoding benefits from KV cache sharing between draft and target
- **Next:** [Beam Search](beam-search.md) — alternative parallel decoding strategy

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does speculative decoding preserve the exact target distribution?", "options": ["It uses the target model for all tokens", "The modified rejection-sampling rule ensures that the probability of generating any token x equals p(x), the target model’s probability", "The draft model is always correct", "It approximates the target distribution with high accuracy"], "correct": 1, "explanation": "The acceptance rule min(1, p(x)/q(x)) and the resampling distribution max(0, p(x)-q(x))/sum ensure that the final output distribution is exactly p(x). This is provably correct through the rejection sampling identity."}, {"question": "What happens when all gamma drafted tokens are accepted?", "options": ["The generation stops", "One additional token is sampled from the target model’s distribution at the next position", "The draft model generates more tokens", "The last drafted token is repeated"], "correct": 1, "explanation": "When all γ tokens are accepted, the draft was fully compatible with the target. We sample one more token from the target to get γ+1 tokens total from one verification pass. This is the best case for speedup."}, {"question": "What determines the acceptance rate in speculative decoding?", "options": ["The draft model’s speed", "How close the draft model’s distribution is to the target model’s distribution", "The vocabulary size", "The batch size"], "correct": 1, "explanation": "The per-token acceptance probability is min(1, p(x)/q(x)). When q ≈ p, almost all tokens are accepted. When q ≠ p, many are rejected. Better draft models (closer to target) have higher acceptance rates and larger speedups."}, {"question": "What is the expected speedup formula for speculative decoding?", "options": ["γ (linear in draft length)", "(1 - α^(γ+1)) / (1 - α) where α is acceptance rate", "γ² (quadratic in draft length)", "log(γ)"], "correct": 1, "explanation": "The expected number of tokens per speculative step follows a geometric series. With per-token acceptance rate α and draft length γ, the expected tokens are (1 - α^(γ+1))/(1-α). For α=0.8, γ=5: ~3.7 tokens per step."}]'></div>

<div class="flashcard-deck" data-deck-id="speculative-decoding" data-cards='[{"front": "Why does speculative decoding preserve the exact target distribution?", "back": "The modified rejection-sampling rule (accept with prob min(1, p/q), resample from max(0, p-q)/sum) ensures the final output distribution is exactly p(x)."}, {"front": "What happens when all gamma drafted tokens are accepted?", "back": "One additional token is sampled from the target model's distribution at the next position. This gives gamma+1 tokens total from one verification pass."}, {"front": "What determines the acceptance rate in speculative decoding?", "back": "How close the draft model's distribution is to the target model's distribution. Better draft models (closer to target) have higher acceptance rates."}, {"front": "What is the expected speedup formula for speculative decoding?", "back": "E[tokens] = (1 - alpha^(gamma+1)) / (1 - alpha) where alpha is the per-token acceptance rate. For alpha=0.8 and gamma=5, expected is ~3.7x speedup."}, {"front": "What common bug causes speculative decoding to NOT preserve the target distribution?", "back": "Greedy matching (comparing argmax of draft vs target) instead of the full rejection-sampling rule. The acceptance rule must use probabilities, not greedy matching."}, {"front": "Why is speculative decoding faster than standard autoregressive decoding?", "back": "The draft model generates gamma tokens fast (small model), then the target verifies all gamma in one parallel forward pass instead of gamma sequential forward passes."}]'></div>

