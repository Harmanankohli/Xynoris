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

where $z_t$ are the raw logits and $T$ is the temperature. The next token is selected from this distribution.

???+ eli5 "🧸 Explain Like I'm 5"
    Every time the model writes a word, it looks at everything it has written so far (**x_<t**) and calculates a score (**z_t**) for every possible next word. Dividing by temperature **T** and running through softmax turns those raw scores into probabilities. The model then rolls a weighted die to pick the next word. At **T = 1**, it uses the probabilities as-is. Crank **T** up and every word gets an equal shot; dial it down and the safest choice dominates. This single formula is the engine behind all sampling strategies — everything else just tweaks the probability distribution before the die roll.

### Greedy Decoding

Always pick the token with highest probability:

$$x_t = \arg\max_v P(v | x_{<t})$$

???+ eli5 "🧸 Explain Like I'm 5"
    Greedy decoding is the "always pick the tallest stack" strategy. You look at the probability of every possible next word **v** given everything so far **x_<t**, and grab whichever **v** has the highest **P(v | x_<t)**. No randomness, no exploration — just grab the best-looking option every single time. It's fast and deterministic, but it's also predictable: you'll often get repetitive text because the model keeps choosing the same "safe" continuation it always would. It's like a student who always gives the textbook answer — correct but boring.

### Beam Search

Maintain $B$ candidate sequences (beams). At each step, expand each beam by all possible next tokens, then keep the top $B$ candidates by cumulative log-probability:

$$\text{score}(x_{1:t}) = \sum_{i=1}^{t} \log P(x_i | x_{<i})$$
<!-- eli5-skip: notation restatement -->

**Length normalization** (prevents bias toward short sequences):

$$\text{score}_{\text{normalized}} = \frac{\sum_{i=1}^{t} \log P(x_i | x_{<i})}{t^\alpha}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of following just one path through a maze, beam search keeps **B** parallel paths (beams). At each step, every beam spawns all possible next-word children, then you rank every child by the total log-probability **score** of the entire path so far and keep the top **B**. It's like a race where only the fastest runners survive each lap. But there's a catch: multiplying many small probabilities together makes long sequences look worse than short ones. Length normalization divides the score by **t^α** (where **t** is length and **α** is between 0.5 and 1.0), giving longer sequences a fairer chance. This prevents the model from always picking the shortest, safest sentence.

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

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a leaderboard showing the top 1,000 possible next words ranked by probability. Top-k says: "ignore everyone below rank **k** and redistribute their probability equally among the survivors." If **k = 50**, you keep the top 50 words and give the rest zero chance. The problem is that **k** is fixed — when the model is really sure (one word at 95%), you're still forced to keep 49 near-zero longshots in the running. When it's uncertain, 50 words might not be enough. The renormalization step ensures the survivors' probabilities still sum to 1 after cutting the field.

**Problem**: Fixed $k$ doesn't adapt to the distribution's shape. When the model is confident (one token has 95% probability), $k=50$ includes 49 junk tokens. When uncertain, $k=50$ might cut off reasonable options.

### Top-p (Nucleus) Sampling

Keep the smallest set of tokens whose cumulative probability exceeds $p$:

$$V_p = \arg\min_{V' \subseteq V} |V'| \quad \text{s.t.} \quad \sum_{v \in V'} P(v) \geq p$$
<!-- eli5-skip: notation restatement -->

**Advantage over top-k**: Adapts to the distribution. When the model is confident, the nucleus is small (maybe 1-2 tokens). When uncertain, it's larger. Common $p = 0.9$ or $p = 0.95$.

### Min-p Sampling

Filter tokens by a threshold relative to the top token's probability:

$$V_{\text{min-p}} = \{v : P(v) \geq p_{\text{min}} \times P(v_{\text{top}})\}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Min-p is like setting a minimum height requirement at an amusement park ride — but the bar moves depending on the tallest kid in line. The top token has probability **P(v_top)**, and you set a bar at **p_min × P(v_top)**. Any word scoring below the bar is out. If the leader has 50% and **p_min = 0.1**, the cutoff is 5% — words below that are eliminated. If the leader only has 10%, the cutoff drops to 1%, keeping more options. This adapts naturally: confident models prune aggressively, uncertain models keep more candidates. It's more intuitive than top-p because the threshold is a fraction of the leader, not an arbitrary count.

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

???+ eli5 "🧸 Explain Like I'm 5"
    These three penalties are anti-repetition rules. **Frequency penalty** is a progressive tax — each time a word **v** has been used, its score **z_v** gets reduced by **α × count(v)**. Use "the" five times and it costs five times as much to reuse. **Presence penalty** is a flat fee — once a word has appeared at all, its score drops by a fixed **β** regardless of how many times. **Repetition penalty** takes a different approach: for words already used, it divides positive scores by **θ** (shrinking them) and multiplies negative scores by **θ** (amplifying them). All three make the model less likely to repeat itself, but the mechanism differs: one punishes frequency, one punishes existence, and one reshapes the score distribution.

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

???+ eli5 "🧸 Explain Like I'm 5"
    The numerator **γ · α + 1** counts how many tokens you get on average per speculative step: **γ** guesses times the acceptance rate **α**, plus one bonus token from the target model when all guesses pass. The denominator **γ / γ_draft + 1** is how long each step takes relative to normal — the draft model runs **γ** tokens but is **γ_draft** times faster than the target, so the time cost is roughly **1/γ_draft** per guess. If the draft agrees with the target 80% of the time (**α = 0.8**) and guesses 4 tokens ahead (**γ = 4**), you get about 3.4 tokens per step but only pay ~1.25x the cost of one step — yielding a **~2.7x** speedup.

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

???+ eli5 "🧸 Explain Like I'm 5"
    Think of a voting board where each candidate **v** has a score **z_v**. Raw scores can be wildly different — one candidate might have 10 points, another 2. Dividing all scores by **temperature T** changes how competitive the race is. At **T = 0.5**, scores are magnified and the winner dominates (confident, deterministic). At **T = 1.0**, it's the natural race. At **T = 2.0**, scores are compressed and longshots get a real chance (creative, random). Softmax then converts these scaled scores into vote percentages that sum to 1. The temperature knob lets you tune between "play it safe" and "take a risk."

**Top-p nucleus selection**:

$$V_p = \arg\min_{V'} \left| V' \right| \quad \text{s.t.} \quad \sum_{v \in V'} P(v) \geq p, \quad V' = \{v : P(v) \geq P(v_{k})\}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a talent show where judges rank contestants by score. Top-p says: "keep adding contestants to the lineup until their combined scores reach **p**% of the total (say 90%), then cut everyone else." If one contestant dominates with 95%, only they make the cut (**V_p** is tiny). If scores are evenly spread, many contestants qualify. This adapts automatically — when the model is confident, the nucleus is small; when unsure, it's larger. Top-p = 0.9 means "I'll only consider tokens that together cover 90% of the probability."

**Speculative decoding acceptance probability**:

$$P(\text{accept token } x) = \min\left(1, \frac{P_{\text{target}}(x)}{P_{\text{draft}}(x)}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    A fast student (draft model) guesses answers on a quiz. The teacher (target model) checks each answer. If the teacher agrees — the draft gave **x** with probability **P_draft(x)** and the teacher would have too — the answer is accepted. If the teacher's confidence **P_target(x)** is lower than the draft's, we accept with probability **P_target/P_draft** (a coin flip weighted by agreement). If the teacher disagrees entirely, we reject and resample. This ensures the final answers follow the teacher's distribution exactly — the draft just speeds things up without changing quality.

**Expected tokens per speculative step**:

$$\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Suppose you flip a biased coin **γ** times — heads means "accepted." The expected number of heads before the first tails follows a geometric series. Here **α** is the chance each token is accepted, and **γ** is how many tokens you guess ahead. If **α = 0.8** and **γ = 4**, on average you get about 3.4 accepted tokens per speculative step instead of 1. The formula **(1 - α^{γ+1}) / (1 - α)** sums the geometric series: each additional guess adds **α^k** expected tokens. Higher acceptance rates or longer speculation windows mean more free tokens per step.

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
