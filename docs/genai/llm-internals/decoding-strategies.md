---
title: "Decoding Strategies"
tags:
  - genai
  - llm-internals
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Decoding Strategies

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Tokenization Deep Dive](tokenization-deep-dive.md)
    - [Language Models](../../nlp/language-models/gpt-family.md)

## TL;DR

Decoding strategies determine how to select the next token from the model's logits. **Greedy** picks the highest-probability token; **beam search** tracks multiple candidates; **temperature scaling** and **top-k/top-p** sampling control randomness. **Speculative decoding** uses a draft model to achieve 2-3x speedup without quality loss. **Constrained decoding** forces output to follow a grammar or schema.

## Intuition

Decoding is like choosing words while writing. Greedy is always picking the most obvious next word — grammatically correct but predictable. Temperature controls how adventurous you are: low temperature = safe choices, high temperature = creative but risky. Top-k/top-p/nucleus = "only consider the top N plausible options, ignore the rest." Speculative decoding is like having a fast assistant draft sentences that you then review and approve — much faster than writing everything yourself.

!!! tip "Key Insight"
    There's no single "best" decoding strategy. Deterministic tasks (code generation, extraction) use greedy or low-temperature sampling. Creative tasks (story writing, brainstorming) use higher temperature with top-p. Production systems often use temperature=0 for reproducibility.

## How It Works

### Autoregressive Generation

LLMs generate one token at a time. At each step $t$:

$$P(x_t | x_{<t}) = \text{softmax}(z_t / T)$$

<!-- eli5-skip: explained in prose above -->

where $z_t$ are the raw logits and $T$ is the temperature. The next token is selected from this distribution.

???+ eli5 "🧸 Explain Like I'm 5"
    At each step the model scores every possible next word — thousands of candidates — then picks one. First it divides all scores by a temperature value and runs them through softmax to get probabilities. Low temperature makes the winner dominate (nearly always picks the top score); high temperature flattens things out so outsiders have a fair shot. Then it rolls a weighted die using those probabilities. Every sampling strategy — greedy, top-k, nucleus — starts here and then reshapes the distribution before the die is rolled. This formula is the engine; everything else is a filter applied before the final pick.

### Greedy Decoding

Always pick the token with highest probability:

$$x_t = \arg\max_v P(v | x_{<t})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Greedy decoding is the simplest strategy: always pick whichever next word the model scores highest. No randomness, no exploration — just the most likely option every single time. It's fast and gives the same output every run, but it's also predictable to a fault: the model keeps looping back to the same "safe" continuations and generates repetitive text. Like a student who always gives the most obvious textbook answer — probably correct, but rarely creative.

### Beam Search

Maintain $B$ candidate sequences (beams). At each step, expand each beam by all possible next tokens, then keep the top $B$ candidates by cumulative log-probability:

$$\text{score}(x_{1:t}) = \sum_{i=1}^{t} \log P(x_i | x_{<i})$$

<!-- eli5-skip: notation restatement -->

**Length normalization** (prevents bias toward short sequences):

$$\text{score}_{\text{normalized}} = \frac{\sum_{i=1}^{t} \log P(x_i | x_{<i})}{t^\alpha}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of committing to one path, beam search keeps several promising sentences going in parallel — like exploring multiple routes through a maze simultaneously. At each step every path spawns all possible next words and you keep only the top few by their running score (the sum of log-probabilities of all words chosen so far). There's a catch: multiplying many small probabilities makes longer sequences look worse just because they're longer. Length normalization fixes this by dividing the total score by a power of the length — otherwise the model would always prefer short, safe answers over longer, richer ones.

where $\alpha \in [0.5, 1.0]$ is the length penalty.

**Used by**: Machine translation, summarization (where you want the single best output).

### Temperature Scaling

Reshapes the logit distribution:

$$P(x_t = v) = \frac{\exp(z_v / T)}{\sum_{v'} \exp(z_{v'} / T)}$$

<!-- eli5-skip: notation restatement -->

- $T = 1.0$: Original distribution (no change).
- $T \to 0$: Approaches greedy (one-hot on the max logit).
- $T > 1.0$: Flatter distribution (more random, more diverse).
- $T = 0.5$: Moderate sharpening (common for code generation).

### Top-k Sampling

Keep only the $k$ most probable tokens, renormalize:

$$P'(v) = \begin{cases} \frac{P(v)}{\sum_{v' \in \text{top-}k} P(v')} & \text{if } v \in \text{top-}k \\ 0 & \text{otherwise} \end{cases}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Top-k keeps only the most likely candidates and zeroes out everyone else. If k is 50, the 50 most probable next words survive; the other 49,950 get zero probability. The remaining probabilities are rescaled to still sum to 100%, and then you sample from those survivors. The problem: the cut is a fixed number regardless of how the model actually feels. When the model is 95% sure about one word, you're still dragging along 49 near-zero stragglers. When it's uncertain, 50 might not be enough to capture all the reasonable options. It's blunt but simple.

**Problem**: Fixed $k$ doesn't adapt to the distribution's shape. When the model is confident (one token has 95% probability), $k=50$ includes 49 junk tokens. When uncertain, $k=50$ might cut off reasonable options.

### Top-p (Nucleus) Sampling

Keep the smallest set of tokens whose cumulative probability exceeds $p$:

$$V_p = \arg\min_{V' \subseteq V} |V'| \quad \text{s.t.} \quad \sum_{v \in V'} P(v) \geq p$$

<!-- eli5-skip: notation restatement -->

**Advantage over top-k**: Adapts to the distribution. When the model is confident, the nucleus is small (maybe 1-2 tokens). When uncertain, it's larger. Common $p = 0.9$ or $p = 0.95$.

### Min-p Sampling

Filter tokens by a threshold relative to the top token's probability:

$$V_{\text{min-p}} = \{v : P(v) \geq p_{\text{min}} \times P(v_{\text{top}})\}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Min-p sets the cutoff based on how confident the top choice already is. Find the word with the highest probability, multiply it by a small fraction (say 0.1), and that becomes the floor — any word below that floor is cut. If the front-runner has 50% probability and the fraction is 0.1, the cutoff is 5%. If the model is uncertain and the best guess is only 10%, the cutoff drops to 1%, keeping many more options open. Confident model = aggressive pruning; uncertain model = wider sampling. More adaptive than top-k (which always keeps the same count) without the cumulative-sum bookkeeping of top-p.

If $P(v_{\text{top}}) = 0.5$ and $p_{\text{min}} = 0.1$, only tokens with $P(v) \geq 0.05$ are considered.

**Advantage**: Naturally adapts to distribution shape like top-p, but with a more intuitive threshold. Gaining popularity in open-source LLM inference.

### Frequency and Presence Penalties

Modify logits before sampling to discourage repetition:

**Frequency penalty**: Subtract proportional to how often the token has appeared:

$$z'_v = z_v - \alpha \cdot \text{count}(v)$$

<!-- eli5-skip: notation restatement -->

**Presence penalty**: Subtract a fixed amount if the token has appeared at all:

$$z'_v = z_v - \beta \cdot \mathbb{1}[\text{count}(v) > 0]$$

<!-- eli5-skip: notation restatement -->

**Repetition penalty** (another variant):

$$z'_v = \begin{cases} z_v / \theta & \text{if } v \in \text{generated and } z_v > 0 \\ z_v \times \theta & \text{if } v \in \text{generated and } z_v < 0 \end{cases}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Three different ways to discourage the model from repeating itself. **Frequency penalty** is a progressive tax — each additional time a word appears, its score drops by a fixed amount per occurrence, so the 5th use costs 5× more than the 1st. **Presence penalty** is a flat entry fee — once a word appears at all, its score drops by a fixed amount regardless of how many times it's been used. **Repetition penalty** works differently: it shrinks the score of any word that's already appeared (positive scores get divided down, negative scores get pushed lower). All three reduce repetition, just with different shapes of discouragement.

where $\theta > 1$ penalizes previously generated tokens.

### Speculative Decoding

Use a small, fast **draft model** to propose $\gamma$ tokens, then verify them with the large **target model** in one forward pass:

1. Draft model autoregressively generates $\gamma$ candidate tokens.
2. Target model scores all $\gamma$ tokens in parallel (one forward pass, $\gamma$ times faster than $\gamma$ decode steps).
3. Accept tokens greedily from left to right until the first rejection.
4. Resample the rejected position from the adjusted distribution.

**Key property**: The output distribution is *exactly* identical to sampling from the target model alone — speculative decoding is a speedup, not an approximation.

**Expected acceptance rate** $\alpha$ depends on draft-target agreement. Speedup:

$$\text{speedup} = \frac{\gamma \cdot \alpha + 1}{\gamma / \gamma_{\text{draft}} + 1}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The speedup formula divides expected tokens gained by time spent. In the numerator: how many draft guesses are accepted on average (draft count × acceptance rate), plus one guaranteed token from the big model's final verification. In the denominator: the time the fast draft model takes for all those guesses (small, since it's much cheaper) plus the one full pass from the big model. At 80% acceptance rate and 4 draft tokens, you get roughly 3.4 accepted tokens at the cost of a bit more than one big-model call — about a 2.7× speedup in practice.

In practice, 2-3x speedup with $\gamma = 4-5$.

### Constrained Decoding

Force the output to conform to a grammar or JSON schema:

1. At each step, compute which tokens are valid given the grammar state.
2. Set logits of invalid tokens to $-\infty$ before sampling.
3. The model can only select grammar-valid tokens.

**Used by**: Structured output (JSON mode), function calling, code generation with specific syntax.

## Key Equations

**Softmax with temperature**:

$$P(x_t = v) = \frac{\exp(z_v / T)}{\sum_{v'} \exp(z_{v'} / T)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Temperature is a sharpness knob on the probability distribution. Divide every score by the temperature before applying softmax. A temperature below 1 amplifies differences — the leader dominates even more — giving focused, deterministic output. A temperature above 1 compresses differences — trailing candidates get a bigger slice of the pie — giving more varied, creative output. Temperature 1.0 leaves the distribution unchanged. Softmax just converts these adjusted scores into percentages that sum to 100%, so you can sample from them. The whole spectrum from "always pick the obvious word" to "try something surprising" lives in this one knob.

**Top-p nucleus selection**:

$$V_p = \arg\min_{V'} \left| V' \right| \quad \text{s.t.} \quad \sum_{v \in V'} P(v) \geq p, \quad V' = \{v : P(v) \geq P(v_{k})\}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Top-p adapts to how confident the model is. Sort all candidate words by probability from highest to lowest. Keep adding them to a shortlist until their combined probability crosses the threshold (say 90%). Sample only from that shortlist. When the model is confident about one word, that word alone might already cover 95% of the probability — so only it makes the cut. When the model is uncertain, many words each carry small probabilities and you need more to reach 90%, so the shortlist grows. The shortlist automatically contracts and expands to match the model's certainty.

**Speculative decoding acceptance probability**:

$$P(\text{accept token } x) = \min\left(1, \frac{P_{\text{target}}(x)}{P_{\text{draft}}(x)}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A fast assistant drafts words; a careful expert reviews them. The expert accepts a draft word only if they would have used it themselves. When the expert's probability for that word is at least as high as the draft's, accept immediately. When the expert would have been less likely to use it, accept with probability equal to the ratio. Otherwise reject and let the expert write their own word. The clever part: this rule guarantees the final text has exactly the same statistical distribution as if the expert had written everything themselves — the assistant only adds speed, never changes the outcome.

**Expected tokens per speculative step**:

$$\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Think of flipping a coin that lands heads (accepted) with some probability per token. You draft several tokens in a row and flip for each; the moment you get tails (rejection), the round ends. The expected number of accepted tokens before the first tail is what this formula computes — a geometric series. With an 80% acceptance rate and 4 draft tokens, you average 3.4 accepted tokens per round. Higher acceptance rate or more draft tokens both push this number higher, which is why tuning the draft length matters for maximizing speedup.

## Comparison Table

| Strategy | Deterministic? | Quality | Speed | Use Case |
|----------|---------------|---------|-------|----------|
| Greedy | Yes | Low diversity | Fastest | Extraction, classification |
| Beam Search | Yes | High (single best) | Slow ($B$ beams) | Translation, summarization |
| Temperature | No | Varies | Fast | Creative writing |
| Top-k | No | Good | Fast | General sampling |
| Top-p | No | Better | Fast | General sampling (adaptive) |
| Min-p | No | Good | Fast | Open-source inference |
| Speculative | No* | Same as target | 2-3x faster | Latency-critical serving |
| Constrained | Depends | Valid output | Slight overhead | JSON, code, function calling |

## Code Implementation

### Sampling Strategies

```python
import torch

def sample_next_token(
    logits: torch.Tensor,  # (batch, vocab_size)
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    frequency_penalty: float = 0.0,
    token_counts: dict = None,
) -> torch.Tensor:
    """Apply sampling strategies to logits."""

    # Temperature scaling
    if temperature > 0:
        logits = logits / temperature

    # Frequency penalty
    if frequency_penalty > 0 and token_counts:
        for token_id, count in token_counts.items():
            logits[:, token_id] -= frequency_penalty * count

    probs = torch.softmax(logits, dim=-1)

    # Min-p filtering
    if min_p > 0:
        top_probs = probs.max(dim=-1, keepdim=True).values
        mask = probs < min_p * top_probs
        probs[mask] = 0
        probs /= probs.sum(dim=-1, keepdim=True)

    # Top-k filtering
    if top_k > 0:
        top_k_values, _ = torch.topk(probs, top_k)
        threshold = top_k_values[:, -1].unsqueeze(-1)
        probs[probs < threshold] = 0
        probs /= probs.sum(dim=-1, keepdim=True)

    # Top-p (nucleus) filtering
    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        # Find cutoff
        cutoff_mask = cumulative - sorted_probs > top_p
        sorted_probs[cutoff_mask] = 0
        # Scatter back
        probs = torch.zeros_like(probs).scatter(-1, sorted_indices, sorted_probs)
        probs /= probs.sum(dim=-1, keepdim=True)

    # Sample (or greedy if temperature ~0)
    if temperature == 0:
        return probs.argmax(dim=-1)
    else:
        return torch.multinomial(probs, num_samples=1).squeeze(-1)
```

### Speculative Decoding

```python
import torch

def speculative_decode(
    draft_model,
    target_model,
    prompt_ids: torch.Tensor,
    gamma: int = 4,
    max_tokens: int = 100,
) -> torch.Tensor:
    """Speculative decoding: draft model proposes, target model verifies."""
    device = prompt_ids.device
    generated = prompt_ids.clone()

    while generated.shape[1] < max_tokens:
        # Step 1: Draft model generates gamma tokens
        draft_tokens = []
        draft_probs = []
        draft_input = generated.clone()

        for _ in range(gamma):
            with torch.no_grad():
                draft_logits = draft_model(draft_input)
            probs = torch.softmax(draft_logits[:, -1], dim=-1)
            token = torch.multinomial(probs, 1)
            draft_tokens.append(token)
            draft_probs.append(probs)
            draft_input = torch.cat([draft_input, token], dim=1)

        draft_tokens = torch.cat(draft_tokens, dim=1)  # (1, gamma)

        # Step 2: Target model scores all draft tokens in one forward pass
        verify_input = torch.cat([generated, draft_tokens], dim=1)
        with torch.no_grad():
            target_logits = target_model(verify_input)

        # Step 3: Accept/reject from left to right
        n_accepted = 0
        for i in range(gamma):
            pos = generated.shape[1] + i - 1
            target_probs = torch.softmax(target_logits[:, pos], dim=-1)
            draft_prob = draft_probs[i].gather(1, draft_tokens[:, i:i+1])
            target_prob = target_probs.gather(1, draft_tokens[:, i:i+1])

            # Acceptance criterion
            accept_prob = torch.min(torch.ones_like(target_prob), target_prob / draft_prob)
            if torch.rand(1) < accept_prob:
                n_accepted += 1
            else:
                # Resample from adjusted distribution
                adjusted = torch.clamp(target_probs - draft_probs[i], min=0)
                adjusted /= adjusted.sum()
                resampled = torch.multinomial(adjusted, 1)
                generated = torch.cat([generated, draft_tokens[:, :i], resampled], dim=1)
                break
        else:
            # All accepted — also sample one bonus token from target
            bonus_probs = torch.softmax(target_logits[:, -1], dim=-1)
            bonus = torch.multinomial(bonus_probs, 1)
            generated = torch.cat([generated, draft_tokens, bonus], dim=1)

    return generated
```

### Constrained JSON Decoding

```python
import torch

def constrained_sample_json(logits: torch.Tensor, tokenizer, state: dict) -> int:
    """Sample next token constrained to valid JSON structure."""
    vocab_size = logits.shape[-1]

    # Determine valid token set based on current JSON state
    valid_tokens = get_valid_json_tokens(tokenizer, state)

    # Mask invalid tokens
    mask = torch.full_like(logits, float('-inf'))
    for token_id in valid_tokens:
        mask[:, token_id] = 0

    masked_logits = logits + mask
    probs = torch.softmax(masked_logits, dim=-1)
    return torch.multinomial(probs, 1).squeeze(-1)

# In practice, use libraries like:
# - outlines (https://github.com/outlines-dev/outlines)
# - lm-format-enforcer
# - vllm's guided decoding
```

## Interview Angle

- **"What's the difference between temperature, top-k, and top-p?"** — Temperature reshapes the entire distribution (sharp vs flat). Top-k truncates to a fixed number of candidates. Top-p truncates adaptively to the smallest set covering p% probability. Top-p is generally preferred because it adapts to the model's confidence.
- **"How does speculative decoding work and why doesn't it change output quality?"** — A small draft model proposes tokens. The large model verifies them in parallel. Accepted tokens are kept; rejected tokens are resampled from the adjusted distribution. Mathematically, the output distribution is identical to the target model.
- **"When would you use beam search vs sampling?"** — Beam search for tasks with a single correct answer (translation, summarization). Sampling for open-ended generation (chat, creative writing) where diversity matters.

## Common Follow-Up Questions

- **Q: Why not always use speculative decoding?**
  A: It requires a good draft model that's correlated with the target. If agreement is low (different architectures, different training), the acceptance rate drops and speedup vanishes. It also adds system complexity.

- **Q: What temperature should I use for code generation?**
  A: Typically 0.0-0.2. Code is syntactically constrained and high-entropy sampling introduces bugs. For unit test generation or brainstorming solutions, 0.6-0.8 works.

- **Q: How does constrained decoding interact with sampling?**
  A: Constrained decoding masks invalid tokens (sets logits to $-\inf$) before applying temperature/top-k/top-p. The sampling strategy operates only over valid tokens. You can still have randomness within the valid set.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Using top-k and top-p together naively. Apply top-k first, then top-p on the remaining tokens. Some implementations do the reverse, which can produce unexpected results.
    - **Mistake:** Setting temperature=0 and expecting non-determinism. Temperature=0 means greedy — the output is fully deterministic (modulo floating-point non-determinism on GPU).
    - **Mistake:** Using beam search for chat/instruction models. Beam search optimizes for the single highest-probability sequence, which often produces generic, repetitive text. Modern instruction-tuned models are trained with sampling.
    - **Mistake:** Not adjusting temperature when changing models. A temperature of 0.7 for GPT-4 may produce very different diversity than 0.7 for LLaMA, because the underlying logit distributions differ.

## Connections

- **→ [Tokenization Deep Dive](tokenization-deep-dive.md)**: Decoding operates over the tokenizer's vocabulary. Token boundaries affect where sampling decisions are made.
- **→ [KV-Cache](kv-cache.md)**: Speculative decoding shares KV-cache between draft and target models. Beam search multiplies KV-cache by beam width.
- **→ [Attention Variants](attention-variants.md)**: Attention patterns influence the logit distribution, which decoding strategies then shape.
- **→ [Context Windows](context-windows.md)**: Long-context models need decoding strategies that handle the distribution shift at different context positions.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key property of speculative decoding that makes it lossless?", "options": ["The draft model is always identical to the target model", "The output distribution is exactly identical to sampling from the target model alone", "It uses greedy decoding for all tokens to ensure determinism", "The draft model is fine-tuned on the target model&#39;s outputs"], "correct": 1, "explanation": "Speculative decoding uses an acceptance/rejection criterion based on the ratio of target and draft probabilities. Rejected tokens are resampled from an adjusted distribution, guaranteeing that the final output distribution matches the target model exactly—it is a speedup, not an approximation."}, {"question": "Why is top-p (nucleus) sampling generally preferred over top-k sampling?", "options": ["Top-p is faster to compute because it doesn&#39;t require sorting", "Top-p adapts to the model&#39;s confidence—when confident, the nucleus is small; when uncertain, it&#39;s larger", "Top-k always produces higher quality outputs than top-p", "Top-p guarantees diversity while top-k does not"], "correct": 1, "explanation": "Top-k uses a fixed cutoff regardless of distribution shape. When the model is confident (e.g., one token at 95%), top-k=50 includes 49 junk tokens. Top-p adapts dynamically: a small nucleus when confident, a larger one when uncertain, making it more robust across varying contexts."}, {"question": "What happens when you set temperature=0 during generation?", "options": ["The model samples uniformly from all tokens", "The model applies greedy decoding, always selecting the highest-probability token", "The model returns an error because temperature must be positive", "The model uses beam search with beam width 1"], "correct": 1, "explanation": "As temperature approaches 0, the softmax distribution approaches a one-hot vector on the maximum logit. This is equivalent to greedy decoding—the output becomes fully deterministic (modulo floating-point non-determinism on GPU)."}, {"question": "In constrained decoding, how are invalid tokens prevented from being selected?", "options": ["Invalid tokens are removed from the vocabulary entirely", "Logits of invalid tokens are set to negative infinity before applying softmax and sampling", "The model is retrained to never generate invalid tokens", "A rejection sampling loop discards invalid outputs after generation"], "correct": 1, "explanation": "Constrained decoding computes which tokens are valid given the current grammar state, then masks invalid tokens by setting their logits to -inf. The softmax assigns near-zero probability to masked tokens, so sampling operates only over grammar-valid options while preserving randomness within the valid set."}, {"question": "What is the purpose of length normalization in beam search?", "options": ["To speed up the search by reducing the number of beams", "To prevent bias toward shorter sequences, which accumulate higher log-probabilities simply by having fewer terms", "To ensure all beams have the same number of tokens before comparison", "To normalize the vocabulary distribution at each step"], "correct": 1, "explanation": "Beam search scores sequences by cumulative log-probability, which naturally favors shorter sequences (fewer negative terms). Length normalization divides by t^alpha, where t is the sequence length and alpha is a penalty factor, ensuring fair comparison between sequences of different lengths."}]'></div>

<div class="flashcard-deck" data-deck-id="decoding-strategies" data-cards='[
  {"front": "What is the difference between greedy decoding and beam search?", "back": "Greedy picks the highest-probability token at each step. Beam search tracks multiple candidate sequences (beams) and chooses the best overall, reducing greedy errors."},
  {"front": "How does temperature affect token generation?", "back": "Temperature reshapes the logit distribution. Low temperature sharpens it (more deterministic), high temperature flattens it (more random). T=0 equals greedy decoding."},
  {"front": "Why is top-p sampling generally preferred over top-k?", "back": "Top-p adapts dynamically to model confidence: small nucleus when confident, larger when uncertain. Top-k uses a fixed cutoff regardless of distribution shape."},
  {"front": "How does speculative decoding achieve speedup without quality loss?", "back": "A draft model proposes tokens; the target model verifies them in parallel. Rejected tokens are resampled from an adjusted distribution, guaranteeing identical output distribution."},
  {"front": "What does constrained decoding do?", "back": "It masks invalid tokens by setting their logits to -inf before sampling, ensuring output follows a specified grammar or schema while preserving randomness within the valid set."},
  {"front": "When would you use beam search vs sampling?", "back": "Beam search for tasks with a single correct answer (translation, summarization). Sampling for open-ended generation (chat, creative writing) where diversity matters."}
]'></div>

