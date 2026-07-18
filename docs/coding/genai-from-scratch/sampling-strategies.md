---
title: "Sampling Strategies from Scratch"
tags:
  - genai
  - sampling
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Sampling Strategies from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Decoding Strategies](../../genai/llm-internals/decoding-strategies.md)

## TL;DR

After the model produces logits, we need a strategy to pick the next token. Greedy is deterministic but boring. Temperature controls randomness. Top-k and top-p truncate the distribution. Repetition penalty discourages loops. We implement all of them from scratch with numpy.

## Intuition

The model outputs a probability distribution over all tokens. How we sample from that distribution determines whether the output is robotic, creative, or nonsensical. Think of it like choosing a restaurant: greedy always picks your top choice, temperature makes you more adventurous, top-k only considers your top 5, and top-p considers enough options to cover 90% of your preference.

!!! tip "Why Not Always Greedy?"
    Greedy decoding ($\arg\max$) produces the highest-probability token at each step, but the highest-probability *sequence* often requires occasionally picking lower-probability tokens. This is the "greedy trap" — locally optimal choices can be globally suboptimal.

## Architecture

```mermaid
flowchart LR
    Logits["Model Logits"] --> Strategy{"Sampling Strategy"}
    Strategy -->|Greedy| Argmax["argmax<br>Deterministic"]
    Strategy -->|Temperature| Temp["Softmax(T)\nCreativity Control"]
    Strategy -->|Top-k| TopK["Top-k Truncation"]
    Strategy -->|Top-p| TopP["Nucleus Sampling"]
    Strategy -->|RepPenalty| Rep["Repetition Penalty"]
    Temp --> Token["Next Token"]
    TopK --> Token
    TopP --> Token

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

After the model produces logits, we apply a pipeline of transformations before sampling the next token. Each strategy modifies the logits or the resulting probability distribution differently:

- **Temperature** rescales logits by dividing by $T$ before softmax, controlling randomness
- **Top-k** keeps only the $k$ highest-logit tokens, masking the rest to $-\infty$
- **Top-p** keeps a variable number of tokens based on cumulative probability
- **Repetition penalty** scales down logits for tokens that have already been generated
- **Combined pipeline** applies them in order: repetition penalty $\to$ temperature $\to$ top-k $\to$ top-p $\to$ softmax $\to$ sample

## Key Equations

**Temperature scaling:**

$$p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$


**Top-p selection:**

$$S = \min\left\{S' \subseteq V : \sum_{i \in S'} p_i \geq p\right\}$$


**Repetition penalty:**

$$z_i' = z_i \cdot \mathbb{1}[i \notin H] + \frac{z_i}{\theta} \cdot \mathbb{1}[i \in H]$$


where $H$ is the set of previously generated token IDs.

???+ eli5 "🧸 Explain Like I'm 5"
    The big picture is that these three formulas are three knobs that shape one probability distribution. **Temperature** scales the raw scores **z_i** before they become probabilities — divide by **T**, and a small gap between scores becomes huge (nearly deterministic) or tiny (nearly random). **Top-p** then picks the smallest set of tokens whose combined probability reaches **p**, so the model naturally tightens the set when confident and loosens it when unsure. **Repetition penalty** divides the score **z_i** of every already-seen token by **θ**, making repeats less likely without banning them outright. Used together — temperature for overall randomness, top-p as a safety net against rare tokens, repetition penalty to break loops — they give precise control, all applied before the final softmax.

=== "Temperature"

    Temperature rescales logits before softmax by dividing by $T$:

    $$p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$


    - $T \to 0$: distribution becomes one-hot (greedy)
    - $T = 1$: unchanged distribution
    - $T > 1$: distribution flattens (more random)

    ???+ eli5 "🧸 Explain Like I'm 5"
        Temperature controls how adventurous the sampler is when picking the next token. Picture a row of candy jars, each labeled with the model's raw score **z_i** for that token; **temperature** **T** decides how picky you are. With **T → 0** you always grab the highest-scoring jar — pure greed. With **T = 1** you sample in proportion to the scores exactly as they are. With **T > 1** you blur the gaps: a jar scored 10 looks almost as good as one scored 9, so you wander more randomly. Dividing by **T** before the **softmax** dampens the gaps for large **T** and sharpens them for small **T**, sliding the distribution from flat-and-random to spiky-and-focused.

    ```python
    import numpy as np
    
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
    ```

=== "Top-k"

    Top-k sampling keeps only the $k$ tokens with the highest logits, masks the rest to $-\infty$, then samples from the filtered distribution. Simple and effective, but the cutoff is rigid — if the 5th and 6th tokens have very similar probabilities, the 6th is completely eliminated.

    ```python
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
    ```

=== "Top-p"

    Top-p (nucleus) sampling sorts tokens by probability (descending), includes tokens until their cumulative probability reaches $p$, masks the rest, then samples. This is adaptive: when the model is confident, fewer tokens survive; when uncertain, more survive, handling the rigidity problem of top-k.

    $$S = \min\left\{S' \subseteq V : \sum_{i \in S'} p_i \geq p\right\}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Top-p finds the smallest group of highest-probability words that together cover probability p. Sort all words from most to least likely, then keep adding to the group until the running total hits p. Sample from just that group, renormalized. When the model is confident (one word has probability 0.9), only that word and maybe one backup pass the threshold. When the model is uncertain (many words all have similar small probabilities), a large group passes. This adaptive "nucleus" handles model uncertainty automatically — unlike top-k, which always samples from exactly k candidates regardless of whether the model is certain or confused.

    ```python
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
        cutoff_mask = cum_probs - sorted_probs >= p
        cutoff_mask = np.roll(cutoff_mask, 1)
        cutoff_mask[0] = False
    
        # Build filtered logits
        filtered = np.full_like(logits, -np.inf)
        for i, idx in enumerate(sorted_indices):
            if not cutoff_mask[i]:
                filtered[idx] = logits[idx]
    
        return filtered
    ```

=== "Repetition Penalty"

    Scale down logits for tokens that have already appeared:

    $$z_i' = \begin{cases} z_i / \theta & \text{if } i \in \text{generated tokens} \\ z_i & \text{otherwise} \end{cases}$$


    where $\theta > 1$ is the penalty factor. Applied to raw logits before any other transformation.

    ???+ eli5 "🧸 Explain Like I'm 5"
        The repetition penalty stops the model from looping the same token forever. It is like building a playlist and already having picked a song three times; a friend nudges you toward something new — that nudge is the factor **θ**. Every token already seen gets its score **z_i** divided by **θ** (which is greater than 1), pushing it down the list, while unused tokens keep their original scores. The penalty is applied to the raw logits before temperature and filtering. A larger **θ**, say 1.5, strongly discourages repeats, whereas **θ = 1** does nothing — a simple way to break degenerate loops like "the the the the."

    ```python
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
    ```

=== "Combined Pipeline"

    The standard pipeline applies operations in strict order: repetition penalty $\to$ temperature $\to$ top-k $\to$ top-p $\to$ softmax $\to$ sample. Each stage modifies the logits before the next. The order is not arbitrary — for example, top-k after temperature means the temperature affects which tokens make it into the top-k.

    ```python
    def softmax(x, axis=-1):
        """Numerically stable softmax."""
        shifted = x - np.max(x, axis=axis, keepdims=True)
        exp_x = np.exp(shifted)
        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
    
    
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
            generated_ids: list of previous token IDs
            repetition_penalty: 1.0 means disabled
    
        Returns:
            int: sampled token ID
        """
        logits = logits.copy().astype(np.float64)
    
        if generated_ids and repetition_penalty != 1.0:
            logits = apply_repetition_penalty(logits, generated_ids,
                                              repetition_penalty)
    
        logits = apply_temperature(logits, temperature)
    
        if top_k > 0:
            logits = top_k_filter(logits, top_k)
    
        if top_p < 1.0:
            logits = top_p_filter(logits, top_p)
    
        probs = softmax(logits)
    
        if np.all(np.isinf(logits)):
            raise ValueError("All logits are -inf after filtering")
    
        if temperature < 1e-8:
            return int(np.argmax(logits))
    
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
        generated = [42, 42, 42]
        results = [sample(logits, temperature=1.0, generated_ids=generated,
                          repetition_penalty=1.5) for _ in range(10)]
        print(f"  Token 42 selected: {results.count(42)}/10 times")
        results_no_pen = [sample(logits, temperature=1.0) for _ in range(100)]
        print(f"  Without penalty, token 42 selected: {results_no_pen.count(42)}/100 times")
    ```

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
    - Apply repetition penalty to raw logits, not probabilities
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

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What happens to the sampling distribution as temperature T approaches 0?", "options": ["The distribution becomes uniform (all tokens equally likely)", "The distribution becomes one-hot, equivalent to greedy decoding (always picking the argmax)", "The distribution becomes undefined", "The model outputs random tokens"], "correct": 1, "explanation": "As T → 0, dividing logits by T amplifies the difference between the highest logit and all others, making the softmax output approach a one-hot vector on the argmax token. This is mathematically equivalent to greedy decoding. T=1 leaves the distribution unchanged; T>1 flattens it."}, {"question": "What is the key advantage of top-p (nucleus) sampling over top-k sampling?", "options": ["Top-p is computationally cheaper than top-k", "Top-p is adaptive — when the model is confident fewer tokens survive, when uncertain more survive, while top-k always keeps exactly k tokens regardless of confidence", "Top-p always produces higher quality output than top-k", "Top-p does not require temperature scaling"], "correct": 1, "explanation": "Top-p adapts to the model&#39;s confidence: when one token has 95% probability, only that token survives at p=0.9; when probabilities are spread across many tokens, more survive. Top-k always keeps exactly k tokens regardless of distribution shape, which can be too restrictive (cutting similar-probability tokens) or too permissive."}, {"question": "In the standard sampling pipeline, in what order should the operations be applied to the logits?", "options": ["Temperature → Top-k → Top-p → Repetition penalty → Softmax", "Repetition penalty → Temperature → Top-k → Top-p → Softmax → Sample", "Top-k → Top-p → Temperature → Repetition penalty → Softmax", "Softmax → Temperature → Top-k → Top-p → Repetition penalty"], "correct": 1, "explanation": "The standard pipeline is: repetition penalty → temperature → top-k → top-p → softmax → sample. Repetition penalty operates on raw logits before any transformation. Temperature then scales the distribution. Top-k and top-p truncate. Finally softmax converts to probabilities for sampling. The order matters — for example, temperature before top-k means temperature affects which tokens make it into the top-k set."}, {"question": "Why might greedy decoding (always picking the argmax token) produce suboptimal text?", "options": ["Greedy decoding is too slow for real-time generation", "The highest-probability sequence often requires occasionally picking lower-probability tokens at individual steps — locally optimal choices can be globally suboptimal", "Greedy decoding introduces too much randomness", "Greedy decoding cannot handle multi-byte unicode characters"], "correct": 1, "explanation": "This is the greedy trap: the token with the highest probability at each step may not lead to the highest probability complete sequence. For example, choosing a slightly less likely word at step 3 might set up a much better continuation at steps 4-10. Sampling explores these alternatives."}, {"question": "How does the repetition penalty work and when is it applied in the sampling pipeline?", "options": ["It reduces the probability of all tokens equally, applied after softmax", "It scales down logits for previously generated tokens — dividing by penalty if logit > 0, multiplying if logit < 0 — applied to raw logits before temperature scaling", "It removes previously generated tokens from the vocabulary entirely", "It increases the probability of previously generated tokens to maintain context"], "correct": 1, "explanation": "Repetition penalty operates on raw logits (not probabilities) before any other transformation. For each previously generated token, if its logit is positive, it is divided by the penalty factor (>1), reducing it; if negative, it is multiplied by the penalty, making it more negative. Both cases reduce the probability of re-sampling that token."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def temperature_scale(logits, temperature):
    return softmax(logits / temperature)

def top_k_filter(logits, k):
    top_k_indices = np.argsort(logits)[-k:]
    filtered = np.full_like(logits, -np.inf)
    filtered[top_k_indices] = logits[top_k_indices]
    return filtered

def top_p_filter(logits, p):
    probs = softmax(logits)
    sorted_indices = np.argsort(probs)[::-1]
    cumprobs = np.cumsum(probs[sorted_indices])
    
    # Find cutoff
    cutoff_idx = np.searchsorted(cumprobs, p) + 1
    keep_indices = sorted_indices[:cutoff_idx]
    
    filtered = np.full_like(logits, -np.inf)
    filtered[keep_indices] = logits[keep_indices]
    return filtered

# Example logits (simulating model output)
np.random.seed(42)
vocab_size = 10
logits = np.random.randn(vocab_size)
tokens = [f'token_{i}' for i in range(vocab_size)]

print('Original logits:', np.round(logits, 3))
print()

# Greedy
greedy_idx = np.argmax(logits)
print(f'Greedy: {tokens[greedy_idx]} (logit: {logits[greedy_idx]:.3f})')

# Temperature scaling
for T in [0.5, 1.0, 2.0]:
    probs = temperature_scale(logits, T)
    print(f'Temperature {T}: top token = {tokens[np.argmax(probs)]}, '
          f'max prob = {probs.max():.3f}, entropy = {-np.sum(probs * np.log2(probs + 1e-10)):.3f}')

print()

# Top-k
for k in [2, 3, 5]:
    filtered = top_k_filter(logits, k)
    probs = softmax(filtered)
    print(f'Top-k={k}: kept tokens = {np.sum(probs > 0)}, '
          f'prob sum = {probs.sum():.3f}')

print()

# Top-p
for p in [0.5, 0.8, 0.9]:
    filtered = top_p_filter(logits, p)
    probs = softmax(filtered)
    print(f'Top-p={p}: kept tokens = {np.sum(probs > 0)}, '
          f'prob sum = {probs.sum():.3f}')
"></div>

<div class="flashcard-deck" data-deck-id="sampling-strategies" data-cards='[{"front": "What happens to the sampling distribution as temperature T approaches 0?", "back": "The distribution becomes one-hot, equivalent to greedy decoding (always picking the argmax). T=1 leaves unchanged; T>1 flattens."}, {"front": "What is the key advantage of top-p (nucleus) sampling over top-k?", "back": "Top-p is adaptive: when confident, fewer tokens survive; when uncertain, more survive. Top-k always keeps exactly k tokens regardless of confidence."}, {"front": "What is the correct order of operations in the standard sampling pipeline?", "back": "Repetition penalty -> Temperature -> Top-k -> Top-p -> Softmax -> Sample."}, {"front": "Why is repetition penalty applied to raw logits, not probabilities?", "back": "The penalty is multiplicative on logits (dividing by theta). Applying it to probabilities has a different and usually weaker effect."}, {"front": "What is the greedy trap in decoding?", "back": "Greedy decoding picks the highest-probability token at each step, but the highest-probability sequence often requires occasionally picking lower-probability tokens."}, {"front": "How does temperature scaling mathematically work?", "back": "Dividing logits by T before softmax: p_i = exp(z_i/T) / sum(exp(z_j/T)). Small T sharpens, large T flattens the distribution."}, {"front": "What is min-p sampling?", "back": "A newer strategy that keeps tokens with probability >= p_min * p_max where p_max is the most probable token's probability. It adapts to confidence like top-p but is simpler."}]'></div>

