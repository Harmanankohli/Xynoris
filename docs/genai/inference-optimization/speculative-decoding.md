---
title: "Speculative Decoding"
tags:
  - genai
  - inference-optimization
  - speculative-decoding
  - draft-then-verify
  - acceptance-rejection
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Speculative Decoding

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Decoding Strategies](../llm-internals/decoding-strategies.md)
    - [KV-Cache](../llm-internals/kv-cache.md)


## TL;DR

**Speculative decoding** is a clever trick to make large language models generate text faster. LLMs generate tokens one at a time, and the big model (which produces the best quality) is slow. The trick: use a small, fast model to draft several tokens at once, then have the big model verify them all in a single pass (which is fast because checking is parallelizable, unlike generating). If the small model's drafts agree with what the big model would have generated, accept them — you've generated multiple tokens for the cost of one. If they disagree, reject them and fall back to the big model. Crucially, the math works out so that the final output is statistically identical to having the big model generate every token — no quality loss. This typically gives 2–3x speedup when the small and large models agree frequently.

## Intuition

Imagine a senior engineer (target model) who writes code one keystroke at a time — slow but accurate. Now imagine a junior engineer (draft model) who can type fast but makes mistakes. The strategy: let the junior type a whole line, then the senior scans it and marks which characters are wrong. The senior only needs to read the line once (parallel verification), not type it character by character. If the junior's line is mostly correct, you save a lot of time. If the junior is terrible, you've wasted effort reading bad code and still have to redo it.

The mathematical trick: the rejection sampling step ensures that tokens accepted from the draft are distributed *exactly* as if the target model had generated them. You get the speed of the draft with the quality of the target.

## How It Works

### The Core Loop

Standard autoregressive decoding generates one token per forward pass of the target model. For a sequence of length $n$, that's $n$ sequential forward passes. Speculative decoding replaces this with:

1. **Draft phase**: The draft model autoregressively generates $k$ candidate tokens $x_1, x_2, \ldots, x_k$ (cheap, fast model)
2. **Verify phase**: The target model evaluates all $k$ positions in a single forward pass, producing probabilities $p(x_i \mid x_{<i})$ for each position
3. **Accept/reject**: Walk through the $k$ positions; accept draft token $x_i$ with probability $\min\left(1, \frac{p(x_i)}{q(x_i)}\right)$ where $q$ is the draft distribution. On first rejection, resample from a corrected distribution and discard the rest

```mermaid
flowchart LR
    subgraph Draft["Draft Model (cheap)"]
        D1["x₁"] --> D2["x₂"] --> D3["x₃"] --> D4["x₄"]
    end
    subgraph Verify["Target Model (expensive, one pass)"]
        V1["verify x₁\naccept ✓"] --> V2["verify x₂\naccept ✓"] --> V3["verify x₃\nreject ✗"]
    end
    subgraph Result["Output"]
        R1["x₁, x₂, x₃'\n(+ original x₄..)"]
    end
    Draft --> Verify --> Result

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Draft-Verify Loop Detail

```mermaid
sequenceDiagram
    participant D as Draft Model
    participant T as Target Model
    participant S as Sampling Gate

    D->>D: Auto-regressive k tokens
    D->>T: Candidate sequence
    T->>T: Single forward pass
    T->>S: Accept/reject per token
    alt All accepted
        S->>T: Generate bonus token
        T-->>D: k+1 tokens output
    else Reject at position i
        S->>T: Resample token i
        T-->>D: i accepted tokens
    end
    D->>D: Continue drafting
```

### The Acceptance Theorem

**Claim**: The rejection sampling procedure produces tokens distributed exactly according to the target model $p$, regardless of the draft model $q$.

**Proof sketch (intuition level)**: For a single position, the probability that the draft token $x$ is accepted is:

$$P(\text{accept } x) = \min\left(1, \frac{p(x)}{q(x)}\right)$$

The joint probability that the draft proposes $x$ AND we accept it is:

$$q(x) \cdot \min\left(1, \frac{p(x)}{q(x)}\right) = \min(q(x), p(x))$$

This is exactly $p(x)$ truncated at $q(x)$. The "leftover" probability mass $p(x) - \min(q(x), p(x))$ is captured by the resampling step on rejection. Together, these two components reconstruct $p(x)$ exactly.

Formally, the probability of outputting token $x$ is:

$$P(\text{output } x) = \min(q(x), p(x)) + \left(1 - \sum_{x'} \min(q(x'), p(x'))\right) \cdot \frac{p(x) - \min(q(x), p(x))}{1 - \sum_{x'} \min(q(x'), p(x'))} = p(x)$$

???+ eli5 "🧸 Explain Like I'm 5"
    The acceptance rule is rejection sampling in disguise. When the draft model q is more confident
    about token x than the target model p (q(x) > p(x)), we can only accept x with probability
    p(x)/q(x) — otherwise the output distribution would be skewed toward the draft model's biases.
    When p(x) ≥ q(x), always accept. The joint probability of "draft proposes x AND we accept" =
    min(q(x), p(x)). The "leftover" mass — where p exceeds what accept+propose covers — is captured
    by resampling on rejection. The final probability of outputting x: min(q,p) from accepted drafts
    + leftovers from rejections = p(x) exactly. The target model's distribution is preserved with
    zero quality loss, while the draft model provides a free speedup.

This holds position-by-position (with conditioning on previously accepted tokens), so the full joint distribution over the accepted sequence matches the target model exactly.

### Why Verification of $k$ Tokens Costs One Pass

In a Transformer, the self-attention computation for position $i$ depends on all positions $< i$. But with KV caching, we can process all $k$ draft tokens in a single forward pass:

- The target model's forward pass computes logits for all $k+1$ positions simultaneously (the $+1$ is for the token after the last draft token, in case all $k$ are accepted)
- Each position's computation uses the cached KV from previous positions
- The compute cost is dominated by the matrix multiplications, which are batched across the $k$ positions

This means the marginal cost of verifying $k$ tokens is roughly the same as generating one token — the "free lunch" that makes speculative decoding work.

### Draft Model Choices

| Draft Type | Example | Acceptance Rate | Overhead |
|-----------|---------|-----------------|----------|
| Small LM | 1B model drafts for 70B target | Moderate (60-80%) | Separate model weights |
| N-gram | Prompt lookup decoding | High for repetitive text | Near zero |
| Self-speculative | Medusa heads, EAGLE | High (70-90%) | Extra prediction heads |
| Jacobi iteration | Parallel decoding via fixed-point | Variable | No extra model |

**Medusa**: Adds multiple prediction heads to the target model, each predicting a token at a future position ($t+1, t+2, \ldots, t+k$). No separate draft model needed — the heads share the backbone's hidden states. Uses tree attention to handle multiple candidate continuations.

**EAGLE**: Trains a lightweight autoregressive head on top of the target model's feature vectors (not logits). Achieves higher acceptance rates than Medusa because it preserves autoregressive structure for the draft.

### Acceptance-Rate Economics

The effective speedup of speculative decoding depends on the acceptance rate $\alpha$ (probability that a draft token is accepted):

$$\text{Speedup} \approx \frac{k \cdot \alpha + 1}{1 + c \cdot k}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that a cheap model drafts several tokens, and one expensive check either accepts them all or corrects the first mistake. Picture a relay where the draft runner sprints ahead several steps carrying the baton, and the expensive anchor runner verifies each hand-off. If the drafts are good (high acceptance rate), most hand-offs pass and you win big; if they stumble (low acceptance rate), the anchor spends more time fixing than running. The small cost of running the draft runner — negligible next to the anchor's, but not zero — is why the speedup isn't unlimited.

where $c$ is the ratio of draft model cost to target model cost (typically 0.01–0.1 for a small draft), and the $+1$ accounts for the token generated on rejection or after all $k$ are accepted.

Key tradeoffs:

- **High $\alpha$ (>$c$)**: Speculation helps. More draft tokens accepted per round = fewer target model calls
- **Low $\alpha$ ($<c$)**: Speculation hurts. You spend compute on draft tokens that get rejected, adding overhead without reducing target model calls
- **Optimal $k$**: Increases with $\alpha$. For $\alpha = 0.8$, $k = 5\text{–}8$ is typical. For $\alpha = 0.5$, $k = 2\text{–}3$ is better

```mermaid
graph LR
    A["High acceptance rate α"] --> B["Use large k (5-8)"]
    C["Low acceptance rate α"] --> D["Use small k (1-2)"]
    E["α < draft_cost_ratio c"] --> F["Disable speculation"]
    B --> G["Large speedup (2-3×)"]
    D --> H["Modest speedup (1.2-1.5×)"]
    F --> I["Negative speedup — hurts"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Interaction with Batching

Speculative decoding complicates batch scheduling:

- **Variable-length verification**: Different requests in a batch may accept different numbers of draft tokens, creating alignment issues
- **Synchronization barrier**: All requests must complete verification before the next batch can proceed
- **Batch-level acceptance**: Some systems use "all-or-nothing" acceptance per batch to simplify scheduling, sacrificing per-request optimality

In practice, serving frameworks like vLLM implement speculative decoding at the request level within a continuous batching loop, accepting the scheduling complexity for the throughput gains.

## Key Equations

**Acceptance probability**: Accept the draft token if the target model's probability for it is at least as high as the draft model's; otherwise accept with probability proportional to the ratio:

$$P(\text{accept } x_i) = \min\left(1, \frac{p(x_i \mid x_{<i})}{q(x_i \mid x_{<i})}\right)$$


???+ eli5 "🧸 Explain Like I'm 5"
    A junior typist (**draft model**) rushes through a sentence and hands it to a senior editor (**target model**). The editor compares each word to what they would have written. If the junior's word is the same, it stays. If it is different, the editor **rejects** it and writes their own. The acceptance probability says: the more the junior's guess matches the editor's, the more words you keep — and the fewer times the editor has to type from scratch.

**Resampling distribution on rejection**: When a draft token is rejected, we sample a new token from the residual probability mass — the portion of the target distribution not already covered by the draft:

$$p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x'} \max(0, p(x') - q(x'))}$$


**Expected accepted tokens per round**: If each draft token is accepted independently with probability $\alpha$, the expected number of tokens accepted before the first rejection follows a geometric series:

$$\mathbb{E}[\text{accepted}] = \frac{1 - \alpha^{k+1}}{1 - \alpha}$$


???+ eli5 "🧸 Explain Like I'm 5"
    Flip a biased coin that lands heads with some probability (the acceptance rate). How many heads do you expect before the first tail in a fixed number of flips? That is exactly what this formula answers. A higher acceptance rate means more accepted tokens before a rejection, so each speculative round produces more output — the sweet spot of speculative decoding.

where $\alpha$ is the per-token acceptance rate (assuming it's constant across positions).

## Code Implementation

### Greedy Speculative Decoding

```python
import torch
import torch.nn.functional as F
from typing import List, Tuple

class SpeculativeDecoder:
    """Greedy speculative decoding with a draft and target model."""

    def __init__(self, draft_model, target_model, tokenizer, k: int = 5):
        self.draft = draft_model
        self.target = target_model
        self.tokenizer = tokenizer
        self.k = k

    def draft_tokens(self, prompt_ids: torch.Tensor, n: int) -> List[int]:
        """Generate n tokens autoregressively with the draft model."""
        tokens = []
        ids = prompt_ids.clone()
        for _ in range(n):
            with torch.no_grad():
                logits = self.draft(ids)
            next_token = logits[:, -1].argmax(dim=-1)  # greedy
            tokens.append(next_token.item())
            ids = torch.cat([ids, next_token.unsqueeze(0)], dim=-1)
        return tokens

    def verify_and_accept(
        self, prompt_ids: torch.Tensor, draft_tokens: List[int]
    ) -> Tuple[List[int], bool]:
        """
        Verify draft tokens against target model in one pass.
        Returns (accepted_tokens, all_accepted).
        """
        # Build full sequence: prompt + draft tokens
        candidate_ids = torch.cat([
            prompt_ids,
            torch.tensor([draft_tokens], device=prompt_ids.device)
        ], dim=-1)

        # Target model evaluates all positions in one forward pass
        with torch.no_grad():
            target_logits = self.target(candidate_ids)  # shape: [1, seq_len, vocab]

        # Verify each draft token greedily
        accepted = []
        for i, draft_tok in enumerate(draft_tokens):
            pos = prompt_ids.shape[1] + i
            target_tok = target_logits[:, pos - 1].argmax(dim=-1).item()

            if target_tok == draft_tok:
                accepted.append(draft_tok)
            else:
                # Rejection: use the target model's token instead
                accepted.append(target_tok)
                return accepted, False  # stop at first mismatch

        # All k tokens accepted — generate one more from target
        next_pos = prompt_ids.shape[1] + len(draft_tokens)
        bonus_tok = target_logits[:, next_pos - 1].argmax(dim=-1).item()
        accepted.append(bonus_tok)
        return accepted, True

    def generate(self, prompt_ids: torch.Tensor, max_tokens: int = 100) -> torch.Tensor:
        """Full speculative decoding loop."""
        generated = prompt_ids.clone()
        total_accepted = 0
        total_target_calls = 0

        while generated.shape[1] - prompt_ids.shape[1] < max_tokens:
            # Phase 1: Draft k tokens
            draft_toks = self.draft_tokens(generated, self.k)

            # Phase 2: Verify in one target pass
            accepted, all_accepted = self.verify_and_accept(generated, draft_toks)
            total_target_calls += 1

            # Phase 3: Append accepted tokens
            accepted_tensor = torch.tensor([accepted], device=generated.device)
            generated = torch.cat([generated, accepted_tensor], dim=-1)
            total_accepted += len(accepted)

        tokens_generated = generated.shape[1] - prompt_ids.shape[1]
        print(f"Generated {tokens_generated} tokens with {total_target_calls} target calls")
        print(f"Avg tokens per target call: {tokens_generated / total_target_calls:.2f}")
        return generated
```

### Simulating Acceptance Rate

```python
import random

def simulate_acceptance_rate(alpha: float, k: int, n_trials: int = 10000) -> float:
    """Simulate expected tokens generated per speculative round."""
    total_tokens = 0
    for _ in range(n_trials):
        accepted = 0
        for _ in range(k):
            if random.random() < alpha:
                accepted += 1
            else:
                break
        # +1 for the resampled or bonus token
        total_tokens += accepted + 1
    return total_tokens / n_trials

# Show how acceptance rate affects efficiency
for alpha in [0.5, 0.6, 0.7, 0.8, 0.9]:
    for k in [3, 5, 8]:
        avg = simulate_acceptance_rate(alpha, k)
        speedup = avg / (1 + 0.05 * k)  # assuming draft is 5% of target cost
        print(f"α={alpha}, k={k}: avg_tokens={avg:.2f}, effective_speedup={speedup:.2f}x")
```

## Interview Angle

- **"How does speculative decoding work?"** — A cheap draft model proposes $k$ tokens; the expensive target model verifies all $k$ in one pass via a single forward pass. Rejection sampling ensures the output distribution matches the target exactly. The speedup comes from parallel verification: checking $k$ tokens costs roughly the same as generating one.
- **"When does speculation hurt throughput?"** — When the draft model's acceptance rate is below the cost ratio $c = \text{cost}_{\text{draft}} / \text{cost}_{\text{target}}$. If the draft is wrong more often than it's cheap, you waste compute on rejected tokens. Also hurts when the draft model itself is expensive (e.g., 13B drafting for 70B).
- **"Why doesn't speculative decoding change the output distribution?"** — The acceptance theorem: each draft token is accepted with probability $\min(1, p/q)$, and on rejection, resampled from $\max(0, p-q) / \sum \max(0, p-q)$. The combined probability of outputting any token $x$ is exactly $p(x)$.
- **"How do Medusa and EAGLE differ from standard speculative decoding?"** — They avoid a separate draft model. Medusa adds parallel prediction heads to the target model's last hidden state. EAGLE trains a lightweight autoregressive head on feature vectors. Both achieve higher acceptance rates than independent draft models because they share the target's representations.
- **"How does speculative decoding interact with batching?"** — Different requests may accept different numbers of tokens, creating variable-length outputs within a batch. Scheduling must handle this asymmetry — either pad to the minimum accepted (wastes compute) or use request-level tracking within continuous batching.
- **"What's the optimal number of draft tokens $k$?"** — It depends on the acceptance rate $\alpha$. For $\alpha = 0.8$, $k = 5\text{–}8$ is optimal. For $\alpha = 0.5$, $k = 2\text{–}3$. The optimal $k$ satisfies $\alpha^k \approx c$ (draft cost ratio). Beyond that, additional draft tokens are likely rejected.

## Common Mistakes

- **Confusing speculative decoding with parallel decoding**: Speculative decoding is still sequential — the draft model generates tokens autoregressively. Only the verification step is parallel. Methods like Medusa or Jacobi attempt true parallelism but with lower acceptance rates.
- **Ignoring the draft model overhead**: The speedup formula must account for draft model compute. A 1B draft model running on the same GPU as the 70B target may cause memory contention and cache eviction, negating the theoretical speedup.
- **Assuming constant acceptance rate**: Acceptance rate varies by position (higher early in predictable sequences, lower in creative/diverse generations) and by domain (code > creative writing). A system tuned on one domain may underperform on another.
- **Overlooking the bonus token**: When all $k$ draft tokens are accepted, you get one "free" token from the target model (the $k+1$-th position). This is critical for the expected throughput calculation.

## Connections

- **→ [Continuous Batching](continuous-batching.md)**: Speculative decoding interacts with continuous batching; variable acceptance counts create scheduling complexity.
- **→ [Serving Frameworks](serving-frameworks.md)**: vLLM and SGLang implement speculative decoding as a serving optimization.
- **→ [Quantization](quantization.md)**: Speculative decoding and quantization are complementary — both reduce per-token latency through different mechanisms.
- **→ [GPU Memory Management](gpu-memory-management.md)**: Draft model weights must fit alongside the target model's KV cache; memory budgeting is critical.

## Knowledge Check

??? question "What does the acceptance probability $\min(1, p(x)/q(x))$ guarantee?"
    It guarantees that the output distribution of speculative decoding is exactly the target model's distribution $p$. When $q(x) > p(x)$, we reject with probability $1 - p(x)/q(x)$, and the resampling step compensates for the deficit. The combined probability of outputting token $x$ is exactly $p(x)$.

??? question "Why can't you just use the draft model's output directly?"
    The draft model has a different distribution $q \neq p$. Using its output directly would change the generation quality — you'd be sampling from $q$ instead of $p$. Speculative decoding adds the verify/reject step specifically to preserve $p$.

??? question "A draft model has acceptance rate 0.9 and cost ratio 0.05. The target model generates 1 token in 100ms. What's the expected time per output token with $k = 5$?"
    Expected tokens per round ≈ $(1 - 0.9^6) / (1 - 0.9) = 5.59$ tokens (including bonus). Time per round = draft time ($5 \times 2\text{ms} = 10\text{ms}$) + target verification ($100\text{ms}$) = $110\text{ms}$. Effective time per token ≈ $110 / 5.59 ≈ 19.7\text{ms}$, a ~5× speedup over 100ms/token.

??? question "What happens if the draft model is identical to the target model?"
    The acceptance rate would be 1.0 (since $p = q$), but the "draft" model costs the same as the target, so you'd double the compute for no speedup. Speculative decoding only helps when the draft is significantly cheaper than the target, even if it's less accurate.

??? question "How does EAGLE achieve higher acceptance rates than Medusa?"
    EAGLE's draft head is autoregressive — it conditions on its own previous predictions when drafting the next token. Medusa's heads are parallel and independent, so head $i+1$ cannot condition on head $i$'s prediction. This autoregressive structure in EAGLE better matches the target model's sequential nature.

<div class="flashcard-deck" data-deck-id="speculative-decoding" data-cards='[
  {"front": "How does speculative decoding work?", "back": "A small draft model proposes k tokens. The large target model verifies all k in one parallel forward pass. Accepted tokens are kept; rejected ones are resampled for an identical output distribution."},
  {"front": "Can speculative decoding hurt throughput?", "back": "Yes. If the draft model has low agreement with the target (low acceptance rate), the overhead of running both models can reduce throughput compared to using the target alone."},
  {"front": "What makes speculative decoding mathematically lossless?", "back": "A rejection sampling scheme guarantees the output distribution is exactly identical to the target model alone. It is a speedup technique, not an approximation."},
  {"front": "Why can the target model verify k tokens in a single forward pass?", "back": "The target model processes all k proposed positions in parallel, similar to prefill. Verifying k tokens costs roughly the same as generating one autoregressive token."},
  {"front": "What is the ideal acceptance rate for speculative decoding?", "back": "Acceptance rate should exceed 70% for effective speedup. Below that, the draft model is a poor match for the target and speedup diminishes."},
  {"front": "How does speculative decoding interact with the KV cache?", "back": "The draft and target models typically share the same KV cache structure. The draft&#39;s proposed tokens are verified by the target, and the KV cache is updated with the final accepted tokens."}
]'></div>

