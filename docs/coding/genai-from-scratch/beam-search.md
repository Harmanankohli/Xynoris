---
title: "Beam Search from Scratch"
tags:
  - genai
  - decoding
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Beam Search from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Decoding Strategies](../../genai/llm-internals/decoding-strategies.md)

## TL;DR

We implement beam search — a smarter alternative to greedy decoding for language model generation. Greedy decoding picks the single most likely next word at each step, which can paint itself into a corner: a word that looks best locally might lead to a poor overall sentence. Beam search instead keeps several candidate sequences going in parallel (the "beams"), expands all of them at each step, and keeps only the top candidates overall. By exploring multiple paths simultaneously rather than committing to one, it consistently finds better complete sequences. It works well for tasks with a correct answer (translation, summarization) but produces repetitive text for creative tasks where randomness is desirable.

## Intuition

Greedy search picks the best token at each step but can miss globally optimal sequences. Exhaustive search considers all possibilities but is exponential. Beam search is the middle ground: keep the $B$ best partial sequences at each step.

!!! tip "Analogy"
    Imagine exploring a maze. Greedy always takes the most promising door. Exhaustive tries every path. Beam search keeps a leaderboard of the $B$ most promising partial paths and extends all of them in parallel.

## Architecture

```mermaid
flowchart TD
    Start["BOS Token"] --> Beams["B Beams"]
    Beams --> Expand["Expand Each Beam"]
    Expand --> Score["Score B×V Candidates"]
    Score --> Prune["Keep Top B"]
    Prune --> Check["All Finished?"]
    Check -->|No| Expand
    Check -->|Yes| Output["Top Sequences"]
    Note1["Length Normalization"] -.-> Score
    Note2["N-gram Blocking"] -.-> Expand

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Basic Algorithm

1. Start with $B$ copies of the start token (or a single start with $B$ possible first tokens).
2. For each beam, compute the model's next-token distribution.
3. Expand each beam into $V$ candidates (one per vocab token).
4. Score all $B \times V$ candidates by cumulative log-probability.
5. Keep the top $B$ candidates.
6. Repeat until all beams produce an end-of-sequence token or reach max length.

### Length Normalization

Without normalization, shorter sequences always score higher (log-probabilities are negative and accumulate). Length normalization fixes this:

$$\text{score}(y) = \frac{\log P(y)}{|y|^\alpha}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Log probability sums up negative numbers — each word adds another negative log. A 3-word sentence accumulates 3 negatives; a 10-word sentence accumulates 10. Without correction, the 3-word sentence always scores higher even if the 10-word sentence is far better. Dividing by |y|^α balances the playing field: with α=0 there's no correction and short wins unfairly; with α=1 you compare average log-probability per token; α=0.6 is a common sweet spot that gently rewards completeness without going all the way to strict per-token averaging.

where $\alpha \in [0, 1]$ controls how much to penalize length. $\alpha = 0$ is no normalization; $\alpha = 1$ is pure per-token average.

### N-gram Blocking

To prevent repetitive output, we can ban n-grams that have already appeared in the current beam. If adding a token would create a repeated n-gram, we set its logit to $-\infty$.

## Key Equations

**Beam search score:**

$$\text{score}(y_{1:t}) = \sum_{i=1}^{t} \log P(y_i | y_{1:i-1})$$


**Length-normalized score:**

$$\text{score}_{\text{norm}}(y_{1:t}) = \frac{1}{|y|^\alpha} \sum_{i=1}^{t} \log P(y_i | y_{1:i-1})$$


**Complexity:**

$$O(B \times V \times T)$$


where $B$ = beam width, $V$ = vocab size, $T$ = max sequence length.

???+ eli5 "🧸 Explain Like I'm 5"
    Beam search keeps a small leaderboard of the **B** most promising partial answers instead of committing to one or chasing all of them. At each step it extends every one of those **B** candidates by a single token, then keeps only the top **B** by combined score. The raw **score(y)** is the sum of the log-probabilities of each step, **Σ log P(y_i | y_{1:i-1})** — how plausible the whole path is so far. Shorter paths look unfairly good simply because they accumulate fewer negative numbers, so **length normalization** divides by the path length raised to a power **α** to even things out. With **α = 0** there is no correction; with **α = 1** you score pure average quality per step; systems often pick **α = 0.6** as a compromise.

=== "Full Implementation"

    ```python
    import numpy as np
    from dataclasses import dataclass, field
    from typing import List, Optional, Set, Tuple
    
    
    def log_softmax(logits, axis=-1):
        """Numerically stable log-softmax."""
        shifted = logits - np.max(logits, axis=axis, keepdims=True)
        log_sum = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
        return shifted - log_sum
    
    
    @dataclass
    class Beam:
        """A single beam (candidate sequence)."""
        tokens: List[int]
        log_prob: float
        finished: bool = False
    
        def __len__(self):
            return len(self.tokens)
    
        def score(self, length_penalty=0.6):
            """Length-normalized score."""
            length = len(self.tokens)
            if length == 0:
                return self.log_prob
            return self.log_prob / (length ** length_penalty)
    
    
    def get_ngrams(tokens, n):
        """Extract all n-grams from a token sequence."""
        ngrams = set()
        for i in range(len(tokens) - n + 1):
            ngrams.add(tuple(tokens[i:i + n]))
        return ngrams
    
    
    def apply_ngram_blocking(logits, beam_tokens, no_repeat_ngram_size=2):
        """
        Set logit to -inf for tokens that would create a repeated n-gram.
    
        Args:
            logits: (vocab_size,)
            beam_tokens: list of tokens in the current beam
            no_repeat_ngram_size: n-gram size to block (0 = disabled)
    
        Returns:
            (vocab_size,) filtered logits
        """
        if no_repeat_ngram_size <= 0 or len(beam_tokens) < no_repeat_ngram_size - 1:
            return logits
    
        blocked = logits.copy()
        n = no_repeat_ngram_size
    
        # Get all existing n-grams
        if len(beam_tokens) >= n:
            # The prefix that would complete an n-gram if matched
            prefix = tuple(beam_tokens[-(n - 1):]) if n > 1 else ()
    
            # Find all n-grams that start with this prefix
            for i in range(len(beam_tokens) - n + 1):
                ngram = tuple(beam_tokens[i:i + n])
                if n > 1 and ngram[:-1] == prefix:
                    # The last token of this n-gram would repeat
                    blocked[ngram[-1]] = -np.inf
                elif n == 1:
                    # For unigrams, block all previously seen tokens
                    blocked[beam_tokens[i]] = -np.inf
    
        return blocked
    
    
    def beam_search(
        log_prob_fn,
        bos_token_id: int,
        eos_token_id: int,
        vocab_size: int,
        beam_width: int = 5,
        max_len: int = 50,
        length_penalty: float = 0.6,
        no_repeat_ngram_size: int = 0,
        early_stopping: bool = True,
        num_return_sequences: int = 1,
    ) -> List[Beam]:
        """
        Beam search decoding.
    
        Args:
            log_prob_fn: function(tokens) -> (vocab_size,) log-probabilities
                Given the current beam's token sequence, return log P(next_token | tokens)
            bos_token_id: beginning of sequence token
            eos_token_id: end of sequence token
            vocab_size: vocabulary size
            beam_width: number of beams to maintain
            max_len: maximum generation length
            length_penalty: alpha for length normalization (0 = none)
            no_repeat_ngram_size: block repeated n-grams (0 = disabled)
            early_stopping: stop when beam_width finished sequences found
            num_return_sequences: how many sequences to return
    
        Returns:
            List of Beam objects, sorted by score (best first)
        """
        assert num_return_sequences <= beam_width
    
        # Initialize with BOS token
        initial_beam = Beam(tokens=[bos_token_id], log_prob=0.0)
        beams = [initial_beam]
        finished = []
    
        for step in range(max_len):
            if not beams:
                break
    
            # Collect all candidates
            candidates = []
    
            for beam in beams:
                if beam.finished:
                    candidates.append(beam)
                    continue
    
                # Get log-probabilities for next token
                logits = log_prob_fn(beam.tokens)
                log_probs = log_softmax(logits)
    
                # Apply n-gram blocking
                if no_repeat_ngram_size > 0:
                    log_probs = apply_ngram_blocking(
                        log_probs, beam.tokens, no_repeat_ngram_size
                    )
    
                # Expand: top beam_width tokens from this beam
                top_indices = np.argsort(log_probs)[-beam_width:]
    
                for idx in top_indices:
                    idx = int(idx)
                    new_log_prob = beam.log_prob + log_probs[idx]
                    new_tokens = beam.tokens + [idx]
                    new_finished = (idx == eos_token_id)
    
                    candidates.append(Beam(
                        tokens=new_tokens,
                        log_prob=new_log_prob,
                        finished=new_finished,
                    ))
    
            # Score all candidates and keep top beam_width
            candidates.sort(key=lambda b: b.score(length_penalty), reverse=True)
    
            beams = []
            for c in candidates:
                if c.finished:
                    finished.append(c)
                else:
                    beams.append(c)
    
                if len(beams) >= beam_width:
                    break
    
            # Early stopping: enough finished sequences
            if early_stopping and len(finished) >= beam_width:
                break
    
        # Add any remaining beams as candidates
        finished.extend(beams)
    
        # Sort by score and return top sequences
        finished.sort(key=lambda b: b.score(length_penalty), reverse=True)
        return finished[:num_return_sequences]
    
    
    # --- Demo: simulated language model ---
    if __name__ == "__main__":
        np.random.seed(42)
        vocab_size = 20
        eos_token_id = 0
        bos_token_id = 1
    
        # Simulate a "language model" with a random log-probability function
        # In practice, this would call the actual model
        W = np.random.randn(5, vocab_size) * 0.5  # fake weights
    
        def fake_log_prob_fn(tokens):
            """Fake model: log-probs depend on last few tokens."""
            context = tokens[-5:] if len(tokens) >= 5 else tokens
            # Pad context
            while len(context) < 5:
                context = [0] + context
            idx = np.array(context)
            logits = W[np.arange(5), idx].sum(axis=0)
            # Make EOS more likely as sequence gets longer
            logits[eos_token_id] += len(tokens) * 0.3
            return logits
    
        print("=== Beam Search (beam_width=3) ===")
        results = beam_search(
            fake_log_prob_fn,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            vocab_size=vocab_size,
            beam_width=3,
            max_len=10,
            length_penalty=0.6,
            num_return_sequences=3,
        )
    
        for i, beam in enumerate(results):
            print(f"  Beam {i+1}: tokens={beam.tokens}, "
                  f"log_prob={beam.log_prob:.3f}, "
                  f"score={beam.score(0.6):.3f}")
    
        print("\n=== With N-gram Blocking (n=2) ===")
        results = beam_search(
            fake_log_prob_fn,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            vocab_size=vocab_size,
            beam_width=3,
            max_len=10,
            length_penalty=0.6,
            no_repeat_ngram_size=2,
            num_return_sequences=3,
        )
    
        for i, beam in enumerate(results):
            print(f"  Beam {i+1}: tokens={beam.tokens}, "
                  f"log_prob={beam.log_prob:.3f}")
    
        print("\n=== Greedy (beam_width=1) vs Sampling vs Beam ===")
        # Greedy
        greedy_result = beam_search(
            fake_log_prob_fn, bos_token_id, eos_token_id, vocab_size,
            beam_width=1, max_len=10, num_return_sequences=1,
        )
        print(f"  Greedy: {greedy_result[0].tokens}")
    
        # Beam
        beam_result = beam_search(
            fake_log_prob_fn, bos_token_id, eos_token_id, vocab_size,
            beam_width=5, max_len=10, num_return_sequences=1,
        )
        print(f"  Beam-5: {beam_result[0].tokens}")
    
    ```

=== "Step-by-Step"

    ### 1. Initialization

    We start with a single beam containing just the BOS token with log-probability 0. This is the root of our search tree.

    ### 2. Expansion

    Each beam produces $V$ children (one per vocab token). With $B$ beams, this gives $B \times V$ candidates. The log-probability of each child is the parent's log-prob plus the log-prob of the new token.

    ### 3. Pruning

    We sort all $B \times V$ candidates by their length-normalized score and keep only the top $B$. This is where beam search differs from exhaustive search — it prunes the search tree aggressively.

    ### 4. Length Normalization

    Without it, shorter sequences always win because log-probabilities are negative and accumulate. The formula $\frac{\log P(y)}{|y|^\alpha}$ balances sequence quality with length. $\alpha = 0.6$ is a common default (used in the original Transformer paper).

    ### 5. N-gram Blocking

    Before expansion, we check if adding a token would create a repeated n-gram. If so, we set that token's logit to $-\infty$. This prevents common failure modes like "the the the" or "I think I think I think."

    ```python
    def apply_ngram_blocking(logits, beam_tokens, no_repeat_ngram_size=2):
        """
        Set logit to -inf for tokens that would create a repeated n-gram.
        Args:
            logits: (vocab_size,)
            beam_tokens: list of tokens in the current beam
            no_repeat_ngram_size: n-gram size to block (0 = disabled)
        Returns:
            (vocab_size,) filtered logits
        """
        if no_repeat_ngram_size <= 0 or len(beam_tokens) < no_repeat_ngram_size - 1:
            return logits
        blocked = logits.copy()
        n = no_repeat_ngram_size
        # Get all existing n-grams
        if len(beam_tokens) >= n:
            # The prefix that would complete an n-gram if matched
            prefix = tuple(beam_tokens[-(n - 1):]) if n > 1 else ()
            # Find all n-grams that start with this prefix
            for i in range(len(beam_tokens) - n + 1):
                ngram = tuple(beam_tokens[i:i + n])
                if n > 1 and ngram[:-1] == prefix:
                    # The last token of this n-gram would repeat
                    blocked[ngram[-1]] = -np.inf
                elif n == 1:
                    # For unigrams, block all previously seen tokens
                    blocked[beam_tokens[i]] = -np.inf
        return blocked
    ```



## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Log-prob computation | $O(B \times T_{\text{model}})$ | $O(B \times T)$ |
| Candidate expansion | $O(B \times V)$ | $O(B \times V)$ |
| Sorting/pruning | $O(B \times V \log(B \times V))$ | $O(B)$ |
| **Total per step** | $O(B \times V)$ | $O(B \times V)$ |
| **Full generation** | $O(B \times V \times T)$ | $O(B \times T)$ |

where $B$ = beam width, $V$ = vocab size, $T$ = output length, $T_{\text{model}}$ = model forward pass cost.

!!! warning "Beam Search is Slow"
    Beam search is $B$ times slower than greedy because you run the model $B$ times per step (once per beam). In practice, batched inference amortizes this somewhat, but it's still significantly more expensive than sampling.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Beam search is a heuristic search, not optimal — it can miss the true best sequence
    - Length normalization is essential — without it, short outputs dominate
    - Beam width trades off quality vs. compute: larger $B$ explores more but costs more
    - For open-ended generation, sampling is preferred; beam search for structured tasks
    - N-gram blocking prevents degenerate repetition

**Common question phrasings:**

- "Implement beam search for a sequence generation task."
- "Why is beam search better than greedy but not optimal?"
- "When would you use beam search vs. sampling?"

## Common Follow-Up Questions

- **Q: Why isn't beam search optimal?**
  A: Because it prunes beams at each step. The globally best sequence might require going through a locally suboptimal intermediate step that gets pruned. Exhaustive search would find it but is exponential.

- **Q: What beam width should I use?**
  A: For machine translation, 4-10 is typical. For summarization, 3-5. Beyond 10, diminishing returns set in quickly. Always tune on your validation set.

- **Q: What about diverse beam search?**
  A: Standard beam search tends to produce very similar beams. Diverse beam search adds a dissimilarity bonus between beams, encouraging more varied outputs. It's used when you want multiple distinct alternatives.

## Common Mistakes & Bugs

!!! warning "Watch Out"
    - **No length normalization**: Without it, beam search strongly prefers shorter sequences. A 2-token sequence with log-prob -3.0 beats a 10-token sequence with log-prob -5.0, even if the longer one is much better.
    - **Wrong length penalty direction**: $\alpha > 0$ penalizes shorter sequences (divides by $|y|^\alpha$). Setting $\alpha < 0$ would reward shorter sequences — usually not what you want.
    - **Forgetting to check EOS**: If you don't mark beams as finished when they produce EOS, they keep generating forever. And finished beams shouldn't be expanded further.
    - **Mixing up log-prob and prob**: The score function must use log-probabilities (additive), not probabilities (multiplicative). Summing probabilities is numerically unstable and semantically wrong.
    - **N-gram blocking off by one**: The prefix for n-gram matching is the last $n-1$ tokens, not $n$ tokens. Getting this wrong means blocking doesn't trigger when it should.

## Connections

- **Prerequisite:** [Sampling Strategies](sampling-strategies.md) — beam search is an alternative to sampling-based decoding
- **Related:** [Attention Mechanism](../../coding/implement-from-scratch/attention-mechanism.md) — the model that produces the log-probabilities
- **Next:** [RoPE Encoding](rope-encoding.md) — position encoding in the models beam search operates on

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is length normalization necessary in beam search?", "options": ["To reduce memory usage during generation", "To prevent shorter sequences from always scoring higher due to accumulating negative log-probabilities", "To speed up the beam search algorithm", "To ensure all beams produce the same length output"], "correct": 1, "explanation": "Log-probabilities are negative and accumulate over time, so shorter sequences naturally have higher (less negative) scores. Length normalization divides by |y|^α to penalize shorter sequences and balance quality with length."}, {"question": "What is the time complexity of beam search per generation step?", "options": ["O(V × T)", "O(B × V)", "O(B² × V)", "O(B × T)"], "correct": 1, "explanation": "At each step, each of the B beams is expanded into V candidates (one per vocab token), giving B × V candidates. Sorting and pruning these candidates is O(B × V log(B × V)), but the dominant term per step is O(B × V)."}, {"question": "How does n-gram blocking prevent repetitive output in beam search?", "options": ["It removes duplicate tokens from the vocabulary", "It sets the logit to -∞ for tokens that would create a repeated n-gram in the current beam", "It reduces the beam width when repetition is detected", "It adds a penalty to the length normalization formula"], "correct": 1, "explanation": "N-gram blocking checks if adding a token would complete an n-gram that already exists in the beam. If so, that token&#39;s logit is set to -∞, effectively preventing the model from selecting it and breaking repetitive loops."}, {"question": "Why is beam search considered a heuristic search rather than an optimal one?", "options": ["It only works for translation tasks", "It prunes beams at each step, potentially discarding intermediate steps that lead to the globally best sequence", "It requires a fixed beam width determined at compile time", "It cannot handle variable-length output sequences"], "correct": 1, "explanation": "Beam search keeps only the top B candidates at each step. The globally best sequence might require passing through a locally suboptimal intermediate step that gets pruned. Exhaustive search would find the true optimum but is exponential."}, {"question": "What is the recommended length penalty α value from the original Transformer paper, and what does α = 0 represent?", "options": ["α = 1.0; α = 0 means maximum length penalty", "α = 0.6; α = 0 means no length normalization", "α = 0.5; α = 0 means equal weighting of all tokens", "α = 0.6; α = 0 means only shortest sequences are returned"], "correct": 1, "explanation": "The original Transformer paper uses α = 0.6 as a common default. When α = 0, the denominator becomes |y|^0 = 1, so there is no length normalization at all and shorter sequences are naturally favored."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def beam_search(vocab_size, log_probs_fn, beam_width=3, max_len=5, length_penalty=0.6):
    \"\"\"Simple beam search demonstration.\"\"\"
    # Start with empty sequence
    beams = [(0.0, [])]  # (score, sequence)
    
    for step in range(max_len):
        all_candidates = []
        
        for score, seq in beams:
            # Get log probs for next token
            logits = log_probs_fn(seq)
            log_probs = logits - np.log(np.sum(np.exp(logits)))  # normalize
            
            # Expand beam
            for token in range(vocab_size):
                new_seq = seq + [token]
                new_score = score + log_probs[token]
                all_candidates.append((new_score, new_seq))
        
        # Apply length normalization
        scored = []
        for score, seq in all_candidates:
            length = len(seq)
            if length > 0:
                normalized_score = score / (length ** length_penalty)
            else:
                normalized_score = score
            scored.append((normalized_score, score, seq))
        
        # Sort and keep top beams
        scored.sort(reverse=True, key=lambda x: x[0])
        beams = [(s[1], s[2]) for s in scored[:beam_width]]
    
    return beams

# Example: simple language model
np.random.seed(42)
vocab_size = 5
tokens = ['the', 'cat', 'sat', 'on', 'mat']

def log_probs_fn(seq):
    \"\"\"Dummy log probability function.\"\"\"
    logits = np.random.randn(vocab_size)
    if len(seq) > 0:
        # Bias toward continuing sequence
        logits[seq[-1]] += 1.0
    return logits

# Run beam search
print('Beam Search Results (beam_width=3):')
results = beam_search(vocab_size, log_probs_fn, beam_width=3, max_len=4)

for i, (score, seq) in enumerate(results):
    token_str = ' '.join([tokens[t] for t in seq])
    print(f'  Beam {i+1}: score={score:.3f}, tokens={seq}, text=\"{token_str}\"')

print()
print('Comparison: Greedy vs Beam Search')
print('Greedy picks highest prob token at each step')
print('Beam search keeps top-k candidates and explores more paths')
"></div>

<div class="flashcard-deck" data-deck-id="beam-search" data-cards='[{"front": "Why is length normalization necessary in beam search?", "back": "Log-probabilities are negative and accumulate, so shorter sequences always score higher. Length normalization divides by |y|^alpha to balance quality with length."}, {"front": "What is the time complexity of beam search per generation step?", "back": "O(B * V): each of B beams is expanded into V candidates (one per vocab token), then sorted and pruned."}, {"front": "How does n-gram blocking prevent repetitive output in beam search?", "back": "It sets the logit to -inf for tokens that would create a repeated n-gram in the current beam, preventing the model from selecting them."}, {"front": "Why is beam search considered a heuristic rather than optimal?", "back": "It prunes beams at each step, potentially discarding intermediate steps that lead to the globally best sequence. Exhaustive search would find it but is exponential."}, {"front": "What is the default length penalty alpha value used in the original Transformer paper?", "back": "alpha = 0.6. This balances sequence quality with length, penalizing shorter sequences without being too aggressive."}, {"front": "When would you use beam search vs sampling?", "back": "Beam search for tasks with clear correct answers (translation, summarization). Sampling for creative generation (storytelling, dialogue)."}]'></div>

