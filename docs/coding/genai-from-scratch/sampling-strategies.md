---
title: "Sampling Strategies from Scratch"
tags:
  - genai
  - sampling
  - "difficulty: medium"
---

# Sampling Strategies from Scratch

## TL;DR

After the model produces logits, we need a strategy to pick the next token. Greedy is deterministic but boring. Temperature controls randomness. Top-k and top-p truncate the distribution. Repetition penalty discourages loops. We implement all of them from scratch with numpy.

## Intuition

The model outputs a probability distribution over all tokens. How we sample from that distribution determines whether the output is robotic, creative, or nonsensical. Think of it like choosing a restaurant: greedy always picks your top choice, temperature makes you more adventurous, top-k only considers your top 5, and top-p considers enough options to cover 90% of your preference.

!!! tip "Why Not Always Greedy?"
    Greedy decoding ($\arg\max$) produces the highest-probability token at each step, but the highest-probability *sequence* often requires occasionally picking lower-probability tokens. This is the "greedy trap" — locally optimal choices can be globally suboptimal.

## How It Works

### Temperature

Rescale logits before softmax:

$$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

- $T \to 0$: distribution becomes one-hot (greedy)
- $T = 1$: unchanged distribution
- $T > 1$: distribution flattens (more random)

### Top-k Sampling

Keep only the $k$ tokens with highest logits, mask the rest to $-\infty$, then sample.

### Top-p (Nucleus) Sampling

Sort tokens by probability (descending), include tokens until their cumulative probability reaches $p$, mask the rest, then sample.

### Repetition Penalty

Scale down logits for tokens that have already appeared:

$$z_i' = \begin{cases} z_i / \theta & \text{if } i \in \text{generated tokens} \\ z_i & \text{otherwise} \end{cases}$$

where $\theta > 1$ is the penalty factor.

## Key Equations

**Temperature scaling:**

$$p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

**Top-p selection:**

$$S = \min\left\{S' \subseteq V : \sum_{i \in S'} p_i \geq p\right\}$$

**Repetition penalty:**

$$z_i' = z_i \cdot \mathbb{1}[i \notin H] + \frac{z_i}{\theta} \cdot \mathbb{1}[i \in H]$$

where $H$ is the set of previously generated token IDs.

## Code Implementation

```python
import numpy as np


def softmax(x, axis=-1):
    """Numerically stable softmax."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def apply_temperature(logits, temperature=1.0):
    """
    Scale logits by temperature.

    Args:
        logits: (vocab_size,) raw model outputs
        temperature: scaling factor. 0 = greedy, 1 = no change, >1 = flatter

    Returns:
        (vocab_size,) scaled logits
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    return logits / temperature


def apply_repetition_penalty(logits, generated_ids, penalty=1.2):
    """
    Apply repetition penalty to previously generated tokens.

    For each token in generated_ids:
    - If logit > 0: divide by penalty (reduce probability)
    - If logit < 0: multiply by penalty (reduce probability further)

    This follows the Ctrl paper's formulation, used by HuggingFace.

    Args:
        logits: (vocab_size,)
        generated_ids: list of previously generated token IDs
        penalty: float >= 1.0 (1.0 = no penalty)

    Returns:
        (vocab_size,) penalized logits
    """
    if penalty == 1.0:
        return logits

    penalized = logits.copy()
    for token_id in set(generated_ids):
        if penalized[token_id] > 0:
            penalized[token_id] /= penalty
        else:
            penalized[token_id] *= penalty
    return penalized


def top_k_filter(logits, k):
    """
    Keep only the top-k logits, mask the rest to -inf.

    Args:
        logits: (vocab_size,)
        k: number of tokens to keep

    Returns:
        (vocab_size,) filtered logits
    """
    if k <= 0:
        raise ValueError("k must be > 0")
    k = min(k, len(logits))

    # Find the k-th largest value
    threshold = np.sort(logits)[-k]

    # Mask everything below threshold
    filtered = np.where(logits >= threshold, logits, -np.inf)
    return filtered


def top_p_filter(logits, p):
    """
    Nucleus sampling: keep the smallest set of tokens whose
    cumulative probability >= p.

    Args:
        logits: (vocab_size,)
        p: cumulative probability threshold (0, 1]

    Returns:
        (vocab_size,) filtered logits
    """
    if p <= 0 or p > 1:
        raise ValueError("p must be in (0, 1]")

    # Sort logits in descending order
    sorted_indices = np.argsort(logits)[::-1]
    sorted_logits = logits[sorted_indices]

    # Convert to probabilities
    sorted_probs = softmax(sorted_logits)

    # Cumulative probabilities
    cum_probs = np.cumsum(sorted_probs)

    # Find the cutoff: first token where cum_prob > p
    # Keep tokens up to and including that token
    cutoff_mask = cum_probs - sorted_probs >= p
    # Shift mask: we want to INCLUDE the token that crosses the threshold
    cutoff_mask = np.roll(cutoff_mask, 1)
    cutoff_mask[0] = False

    # Build filtered logits
    filtered = np.full_like(logits, -np.inf)
    for i, idx in enumerate(sorted_indices):
        if not cutoff_mask[i]:
            filtered[idx] = logits[idx]

    return filtered


def sample(logits, temperature=1.0, top_k=0, top_p=1.0,
           generated_ids=None, repetition_penalty=1.0):
    """
    Complete sampling pipeline: repetition penalty -> temperature
    -> top-k -> top-p -> sample.

    Args:
        logits: (vocab_size,) raw model outputs
        temperature: sampling temperature (0 = greedy)
        top_k: 0 means disabled
        top_p: 1.0 means disabled
        generated_ids: list of previous token IDs (for repetition penalty)
        repetition_penalty: 1.0 means disabled

    Returns:
        int: sampled token ID
    """
    logits = logits.copy().astype(np.float64)

    # 1. Repetition penalty (before temperature)
    if generated_ids and repetition_penalty != 1.0:
        logits = apply_repetition_penalty(logits, generated_ids,
                                          repetition_penalty)

    # 2. Temperature scaling
    logits = apply_temperature(logits, temperature)

    # 3. Top-k filtering
    if top_k > 0:
        logits = top_k_filter(logits, top_k)

    # 4. Top-p filtering
    if top_p < 1.0:
        logits = top_p_filter(logits, top_p)

    # 5. Convert to probabilities
    probs = softmax(logits)

    # 6. Handle edge case: all -inf (shouldn't happen with valid params)
    if np.all(np.isinf(logits)):
        raise ValueError("All logits are -inf after filtering")

    # 7. Sample (or greedy if temperature ~ 0)
    if temperature < 1e-8:
        return int(np.argmax(logits))

    # Normalize to fix floating point issues
    probs = probs / probs.sum()

    return int(np.random.choice(len(probs), p=probs))


def greedy(logits):
    """Deterministic: always pick the highest logit."""
    return int(np.argmax(logits))


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)
    vocab_size = 100
    logits = np.random.randn(vocab_size)

    print("=== Greedy ===")
    print(f"  Token: {greedy(logits)}, Logit: {logits[greedy(logits)]:.4f}")

    print("\n=== Temperature=0.7 ===")
    results = [sample(logits, temperature=0.7) for _ in range(10)]
    print(f"  Sampled: {results}")

    print("\n=== Top-k=5 ===")
    results = [sample(logits, top_k=5) for _ in range(10)]
    print(f"  Sampled: {results}")

    print("\n=== Top-p=0.9 ===")
    results = [sample(logits, top_p=0.9) for _ in range(10)]
    print(f"  Sampled: {results}")

    print("\n=== Combined: temp=0.8, top_k=10, top_p=0.95 ===")
    results = [sample(logits, temperature=0.8, top_k=10, top_p=0.95)
               for _ in range(10)]
    print(f"  Sampled: {results}")

    print("\n=== With Repetition Penalty ===")
    generated = [42, 42, 42]  # token 42 appeared 3 times
    results = [sample(logits, temperature=1.0, generated_ids=generated,
                      repetition_penalty=1.5) for _ in range(10)]
    print(f"  Token 42 selected: {results.count(42)}/10 times")
    results_no_pen = [sample(logits, temperature=1.0) for _ in range(100)]
    print(f"  Without penalty, token 42 selected: {results_no_pen.count(42)}/100 times")
```

## Step-by-Step Walkthrough

### 1. Repetition Penalty Applied First

Repetition penalty operates on raw logits before any other transformation. This is important — applying it after temperature would change its effect. The penalty reduces the logit for already-generated tokens, making them less likely to be sampled again.

### 2. Temperature Scales the Distribution

Dividing logits by $T$ before softmax controls the "sharpness" of the distribution. Small $T$ makes the peak sharper (more deterministic); large $T$ makes it flatter (more random). This is equivalent to raising probabilities to the power $1/T$.

### 3. Top-k Truncates by Count

Keep only the $k$ highest-logit tokens. Simple and effective, but the cutoff is rigid — if the 5th and 6th tokens have very similar probabilities, the 6th is completely eliminated.

### 4. Top-p Truncates by Probability Mass

Sort by probability, keep adding tokens until cumulative probability reaches $p$. This is adaptive: when the model is confident, fewer tokens survive; when uncertain, more survive. It handles the rigidity problem of top-k.

### 5. Order Matters

The standard pipeline is: repetition penalty → temperature → top-k → top-p → softmax → sample. Each stage modifies the logits before the next. The order is not arbitrary — for example, top-k after temperature means the temperature affects which tokens make it into the top-k.

## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Temperature | $O(V)$ | $O(V)$ |
| Repetition penalty | $O(|H|)$ | $O(V)$ |
| Top-k (sort) | $O(V \log V)$ | $O(V)$ |
| Top-p (sort + cumsum) | $O(V \log V)$ | $O(V)$ |
| Softmax + sample | $O(V)$ | $O(V)$ |

where $V$ = vocab size (~50k for GPT-2, ~128k for LLaMA 3), $H$ = history length.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Temperature controls the entropy of the sampling distribution
    - Top-k is fixed, top-p is adaptive — top-p is almost always preferred
    - Repetition penalty is applied to raw logits, not probabilities
    - Greedy is a special case of temperature sampling ($T \to 0$)
    - Real systems combine these: e.g., temperature=0.7 + top_p=0.9 is common

**Common question phrasings:**

- "How do you control the randomness of LLM output?"
- "What's the difference between top-k and top-p sampling?"
- "Implement temperature sampling from scratch."

## Common Follow-Up Questions

- **Q: Why not just use temperature?**
  A: Temperature alone doesn't prevent sampling from the long tail. With $T=1$, you might still sample a token with probability $10^{-8}$. Top-k/top-p act as a safety net.

- **Q: What about beam search?**
  A: Beam search maintains $B$ candidates and is better for tasks with a clear correct answer (translation, summarization). Sampling is better for creative generation. See [Beam Search](beam-search.md).

- **Q: What is min-p sampling?**
  A: A newer strategy that keeps tokens with probability $\geq p_{\text{min}} \times p_{\text{max}}$, where $p_{\text{max}}$ is the most probable token's probability. It adapts to confidence like top-p but is simpler.

## Common Mistakes & Bugs

!!! warning "Watch Out"
    - **Softmax instability with large logits**: Raw logits can be very large (e.g., 100+). Dividing by small temperature makes them even larger. Always use the numerically stable softmax: subtract the max before exp.
    - **Not renormalizing after filtering**: After top-k or top-p, the remaining probabilities don't sum to 1. Always apply softmax again (or normalize explicitly) before sampling.
    - **Applying temperature after top-k**: If you apply temperature after top-k, the ranking might change. Standard order: temperature first, then top-k/top-p.
    - **Repetition penalty on probabilities instead of logits**: The penalty is multiplicative on logits. Applying it to probabilities has a different (and usually weaker) effect.
    - **Not handling all-inf after filtering**: If top-k=1 and the top logit is -inf (shouldn't happen but defensive code), sampling crashes. Always check for edge cases.
    - **Off-by-one in top-k**: `np.argsort(logits)[-k]` gives the k-th largest value. Tokens with logit >= this threshold are kept, which might be more than k if there are ties.

## Connections

- **Prerequisite:** [BPE Tokenizer](bpe-tokenizer.md) — sampled token IDs get decoded back to text
- **Related:** [Beam Search](beam-search.md) — alternative decoding strategy that maintains multiple candidates
- **Next:** [LoRA Layer](lora-layer.md) — fine-tuning changes the logits that sampling operates on
