---
title: "BLEU & ROUGE"
tags:
  - nlp
  - evaluation
  - metrics
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# BLEU & ROUGE

## TL;DR

BLEU (Bilingual Evaluation Understudy) and ROUGE (Recall-Oriented Understudy for Gisting Evaluation) are n-gram overlap metrics for evaluating generated text against reference text. BLEU emphasizes **precision** — what fraction of generated n-grams appear in the reference. ROUGE emphasizes **recall** — what fraction of reference n-grams appear in the generation. BLEU is standard for machine translation; ROUGE is standard for summarization.

## Intuition

Imagine a student writes an essay summarizing a passage. BLEU checks: "Of the phrases the student used, how many appeared in the reference answer?" (precision-focused). ROUGE checks: "Of the phrases in the reference answer, how many did the student include?" (recall-focused).

Neither metric cares about meaning. If you generate a sentence that is semantically perfect but uses different words, both metrics will penalize it. This is their fundamental limitation — they measure surface-level overlap, not semantic correctness.

## How It Works

### BLEU

BLEU was designed for machine translation (Papineni et al., 2002). It computes precision at multiple n-gram levels (typically 1 through 4) and combines them.

**Step 1: Modified n-gram precision**

For each n-gram in the candidate, clip its count to the maximum count in any single reference:

$$P_n = \frac{\sum_{\text{n-gram} \in \text{candidate}} \min(\text{count}_{\text{cand}}(\text{n-gram}), \max_{r \in \text{refs}} \text{count}_r(\text{n-gram}))}{\sum_{\text{n-gram} \in \text{candidate}} \text{count}_{\text{cand}}(\text{n-gram})}$$

The clipping prevents gaming by repeating common words.

**Step 2: Brevity penalty (BP)**

Without a length penalty, the system could output a single high-precision word and score perfectly. The brevity penalty penalizes short candidates:

$$BP = \begin{cases} 1 & \text{if } c > r \\ \exp(1 - r/c) & \text{if } c \le r \end{cases}$$

where $c$ is candidate length and $r$ is the effective reference length (closest reference length for single-reference, sum of minimum-per-sentence for multi-reference).

**Step 3: Combined score**

$$\text{BLEU} = BP \cdot \exp\left(\sum_{n=1}^{N} w_n \log P_n\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    BLEU checks how many n-grams from your translation appear in the human reference. P_n is
    precision for n-grams of length n: clipped count (capped at the reference count to prevent
    repeat-word tricks) over total count in candidate. BP handles short-answer cheating: if your
    translation is shorter than the reference, BP = exp(1 - r/c) < 1 penalizes it. The final
    score takes the geometric mean of P_1 through P_4 (unigrams to 4-grams) so both word choice
    (P_1) and phrase fluency (P_4) must be good. BLEU-4 ranges 0–1; values above 0.4 are generally
    considered good for MT.

Standard BLEU-4 uses $N=4$ and uniform weights $w_n = 1/4$, giving the geometric mean of $P_1$ through $P_4$.

### ROUGE

ROUGE (Lin, 2004) was designed for summarization. Several variants exist:

**ROUGE-N**: Recall of n-grams:

$$\text{ROUGE-N} = \frac{\sum_{\text{n-gram} \in \text{ref}} \min(\text{count}_{\text{ref}}(\text{n-gram}), \text{count}_{\text{cand}}(\text{n-gram}))}{\sum_{\text{n-gram} \in \text{ref}} \text{count}_{\text{ref}}(\text{n-gram})}$$

**ROUGE-L**: Based on longest common subsequence (LCS). Let $LCS(X,Y)$ be the length of the LCS between reference $X$ (length $m$) and candidate $Y$ (length $n$):

$$R_{lcs} = \frac{LCS(X,Y)}{m}, \quad P_{lcs} = \frac{LCS(X,Y)}{n}$$

The F-measure combines recall and precision with a weighting parameter.

$$F_{lcs} = \frac{(1+\beta^2) R_{lcs} P_{lcs}}{R_{lcs} + \beta^2 P_{lcs}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    ROUGE measures recall — of all n-grams in the reference, what fraction appeared in the candidate?
    This is opposite to BLEU's precision. ROUGE-N counts n-gram matches in the reference's denominator,
    so generating a longer summary can only help recall (unlike BLEU where longer hurts precision).
    ROUGE-L uses the longest common subsequence (LCS): words don't need to be adjacent, just in order.
    R_lcs = LCS/m (recall: what fraction of reference words are in the sequence?) and P_lcs = LCS/n
    (precision: what fraction of candidate words are in the sequence?). The F_lcs formula combines
    them with weight β² — standard β=1 gives equal weight to precision and recall (harmonic mean).

With $\beta = 1$ (standard), this is harmonic mean of recall and precision.

**ROUGE-S**: Skip-bigram co-occurrence — counts pairs of words in the candidate that appear in the reference regardless of position.

### BLEU vs. ROUGE at a Glance

| Aspect | BLEU | ROUGE |
|--------|------|-------|
| Primary measure | Precision | Recall |
| Standard domain | Machine translation | Summarization |
| Length handling | Brevity penalty | None (recall inherently penalizes short) |
| N-gram levels | 1–4 (geometric mean) | N (typically 1, 2, L) |
| Multiple references | Supported natively | Typically single reference |

### Why They're Still Used

Despite known limitations, BLEU and ROUGE remain standard because they are:
- Fast to compute (no model needed)
- Deterministic and reproducible
- Correlated with human judgment at the corpus level (less so at the sentence level)

## Key Equations

**BLEU (standard BLEU-4):**

BLEU combines the geometric mean of n-gram precisions with a brevity penalty, producing a single score between 0 and 1.

$$\text{BLEU} = BP \cdot \exp\left(\frac{1}{4}\sum_{n=1}^{4}\log P_n\right)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to check how much of what the model wrote also appears in the reference, at multiple phrase lengths. Each **Pₙ** is the n-gram precision: what fraction of the model's n-word phrases matched the reference. The sum **1/4 Σ log Pₙ** takes a geometric mean across lengths 1–4, and **exp(·)** converts back to a 0-to-1 score. The **BP** factor is a length penalty that kicks in when the candidate is too short, preventing the model from gaming the score by outputting only a single perfectly matched word.

A higher BLEU score means the generated text shares more n-grams with the reference, but the score punishes outputs that are too short via the brevity penalty.

**Brevity Penalty:**

The brevity penalty prevents the system from cheating by outputting only a few high-precision words.

$$BP = \min\left(1, \exp\left(1 - \frac{r}{c}\right)\right)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to stop the model from cheating by generating very short but high-precision outputs. When candidate length **c** exceeds reference length **r**, **BP = 1** — no penalty for being verbose. When **c** is shorter than **r**, **BP = exp(1 − r/c)**. At half the reference length (**c = r/2**), the exponent becomes **1 − 2 = −1**, giving **BP ≈ 0.37**, which cuts the BLEU score by nearly two-thirds. The further **c** falls below **r**, the harsher the penalty.

When the candidate is shorter than the reference, the penalty exponentially reduces the score — a candidate half the reference length gets a BP of 0.37.

**ROUGE-N recall:**

ROUGE-N measures what fraction of reference n-grams appear in the generated text, emphasizing coverage of the source content.

$$\text{ROUGE-N} = \frac{\sum_{g \in \text{ref}} \text{count}_{\text{match}}(g)}{\sum_{g \in \text{ref}} \text{count}_{\text{ref}}(g)}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to count how many of the reference's n-grams the model managed to cover. The numerator tallies each reference n-gram **g** up to however many times it also appears in the candidate (**count_match(g)**); the denominator is the total reference n-gram count (**count_ref(g)**). A score of 0.7 means the model covered 70% of the reference n-grams. Because it measures what fraction of the reference the model captured (recall), ROUGE-N suits summarization — a good summary should include the key content from the source.

Higher ROUGE-N means the generated text captures more of the reference's content — a summary that includes most of the key phrases from the reference scores well.

**ROUGE-L F-score:**

ROUGE-L uses the longest common subsequence to capture sentence-level structure, rewarding matching word order without requiring exact n-gram overlap.

$$F_{lcs} = \frac{2 \cdot R_{lcs} \cdot P_{lcs}}{R_{lcs} + P_{lcs}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to reward matching words in the right order, even when they are not contiguous. **R_lcs = LCS(X,Y)/m** is recall: of the **m** reference words, how many appear in order somewhere in the candidate? **P_lcs = LCS(X,Y)/n** is precision: of the **n** candidate words, how many form a valid sub-sequence of the reference? **F_lcs** harmonically combines both — a high score means the model produced well-ordered content that substantially overlaps the reference without being too long or too short.

The F-score balances precision and recall of the LCS, making it more flexible than ROUGE-N for tasks where word order variation is acceptable.

## Code Implementation

```python
import collections
import math


def compute_bleu(reference_tokens, candidate_tokens, max_n=4):
    """
    Compute BLEU score for a single sentence.

    Args:
        reference_tokens: list of tokens (single reference)
        candidate_tokens: list of tokens (candidate translation)
        max_n: maximum n-gram order (default 4 for BLEU-4)

    Returns:
        BLEU score (float, 0 to 1)
    """
    # Compute modified n-gram precision for each order
    precisions = []
    for n in range(1, max_n + 1):
        cand_ngrams = _get_ngrams(candidate_tokens, n)
        ref_ngrams = _get_ngrams(reference_tokens, n)

        # Clip counts
        clipped = 0
        total = 0
        for ngram, count in cand_ngrams.items():
            clipped += min(count, ref_ngrams.get(ngram, 0))
            total += count

        if total == 0:
            precisions.append(0.0)
        else:
            precisions.append(clipped / total)

    # Geometric mean (in log space)
    if any(p == 0 for p in precisions):
        return 0.0

    log_avg = sum(math.log(p) for p in precisions) / max_n

    # Brevity penalty
    c = len(candidate_tokens)
    r = len(reference_tokens)
    bp = 1.0 if c > r else math.exp(1 - r / c)

    return bp * math.exp(log_avg)


def compute_rouge_l(reference_tokens, candidate_tokens):
    """
    Compute ROUGE-L F-score for a single sentence.

    Args:
        reference_tokens: list of tokens (reference summary)
        candidate_tokens: list of tokens (candidate summary)

    Returns:
        ROUGE-L F-score (float, 0 to 1)
    """
    m, n = len(reference_tokens), len(candidate_tokens)
    if m == 0 or n == 0:
        return 0.0

    # LCS via dynamic programming
    lcs_len = _lcs_length(reference_tokens, candidate_tokens)

    recall = lcs_len / m
    precision = lcs_len / n

    if recall + precision == 0:
        return 0.0

    return 2 * recall * precision / (recall + precision)


def _get_ngrams(tokens, n):
    """Count n-grams in a token list."""
    ngrams = collections.Counter()
    for i in range(len(tokens) - n + 1):
        ngrams[tuple(tokens[i:i+n])] += 1
    return ngrams


def _lcs_length(a, b):
    """Compute length of longest common subsequence."""
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i-1] == b[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]
```

## Interview Angle

**Common question**: "What are the problems with BLEU?"

Expected points to hit:
- **Surface-level only**: Synonyms and paraphrases get zero credit. "The cat sat on the mat" vs. "A feline rested on the rug" scores near 0 despite identical meaning.
- **Corpus vs. sentence level**: BLEU is reliable averaged over thousands of sentences but unreliable for individual sentences. Never use it for single-example evaluation.
- **Reference bias**: BLEU only measures overlap with provided references. A valid translation not in the references is penalized.
- **Short output bias**: Without BP, short outputs win. With BP, there's still a soft preference for lengths near the reference.
- **N-gram weight sensitivity**: BLEU-1 (unigram only) correlates better with adequacy; higher-order n-grams measure fluency but are sparse.

**Common question**: "When would you use ROUGE over BLEU?"

- ROUGE-L is more flexible than BLEU for summarization because it captures sentence-level structure via LCS without requiring exact n-gram matches.
- ROUGE is recall-oriented, which makes sense for summarization (capture the key information from the source).
- BLEU's precision orientation makes sense for translation (don't add things not in the source).

## Common Follow-Up Questions

1. **"How do you compute BLEU with multiple references?"**

   Take the maximum count for each n-gram across all references (that's what $\max_{r \in \text{refs}}$ in the formula does). This rewards any valid translation present in at least one reference.

2. **"What's a good BLEU score?"**

   Highly domain-dependent. State-of-the-art machine translation achieves 30-40 BLEU on standard benchmarks. Below 20 usually means poor quality. But BLEU scores are not comparable across language pairs or domains.

3. **"Can BLEU be gamed?"**

   Yes. Repeating high-frequency n-grams from the reference inflates unigram precision. The modified (clipped) precision mitigates this but doesn't eliminate the problem.

4. **"What replaces BLEU/ROUGE?"** - BERTScore (embedding-based overlap), BLEURT (learned metric), COMET (neural MT evaluation), and human evaluation. But BLEU/ROUGE remain standard for reproducibility.

## Common Mistakes

- **Tokenization matters**: BLEU scores are highly sensitive to tokenization. Always use the same tokenizer (typically `tokenizer.perl` from Moses for MT, or whitespace splitting). Comparing BLEU across tokenizations is invalid.
- **Reporting BLEU on a single sentence**: It's meaningless. BLEU is a corpus-level metric.
- **Ignoring the brevity penalty**: Reporting raw n-gram precision without BP rewards trivially short outputs.
- **Using BLEU for open-ended generation**: BLEU assumes a tight reference distribution. For creative or diverse generation tasks (dialogue, story writing), BLEU is anti-correlated with quality.
- **Confusing ROUGE-L with ROUGE-N**: ROUGE-L captures word order via LCS; ROUGE-2 captures bigram overlap. They measure different things.

## Connections

- **Perplexity**: Perplexity is intrinsic (no generation needed); BLEU/ROUGE are extrinsic (require generating output). Perplexity can be high while BLEU is high, and vice versa.
- **Brevity penalty and precision-recall tradeoff**: BLEU's BP is analogous to the precision-recall tradeoff. A short candidate has high precision but gets penalized for low recall of the reference content.
- **BERTScore**: Uses contextual embeddings to compute soft token alignment, addressing BLEU's synonym problem. BLEU-1 unigram precision is the "hard" version of what BERTScore does softly.
- **F-score**: ROUGE-L's $F_1$ score is the standard F-score from information retrieval. BLEU's geometric mean is analogous but operates in log space over precision only.
- **Attention and coverage**: In seq2seq models, attention coverage metrics were proposed as an alternative to BLEU for evaluating whether the model "covers" all source content — directly addressing BLEU's recall weakness.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental difference between BLEU and ROUGE?", "options": ["BLEU is for summarization and ROUGE is for translation", "BLEU emphasizes precision (what fraction of generated n-grams appear in the reference) while ROUGE emphasizes recall (what fraction of reference n-grams appear in the generation)", "BLEU uses unigrams only while ROUGE uses bigrams", "They are identical metrics with different names"], "correct": 1, "explanation": "BLEU measures modified n-gram precision with a brevity penalty, making it precision-oriented and suitable for translation (do not add things not in the source). ROUGE measures recall of reference n-grams in the candidate, making it recall-oriented and suitable for summarization (capture key information from the source)."}, {"question": "What does the brevity penalty in BLEU prevent?", "options": ["It prevents very long outputs from scoring high", "It prevents very short high-precision outputs from scoring perfectly by penalizing candidates shorter than the reference length", "It prevents duplicate n-grams in the output", "It prevents outputs that share no n-grams with the reference"], "correct": 1, "explanation": "Without BP, a system could output a single high-precision word and achieve perfect unigram precision. BP = exp(1 - r/c) when c <= r penalizes short candidates. A candidate half the reference length gets BP = exp(1-2) = 0.37, dramatically reducing its score."}, {"question": "Why should BLEU not be used to evaluate individual sentences?", "options": ["BLEU is too computationally expensive for single sentences", "BLEU is reliable averaged over thousands of sentences but unreliable for individual sentences because n-gram overlap is sparse at the sentence level, making scores noisy and uninformative", "BLEU can only be computed at the corpus level", "Individual sentences do not have reference translations"], "correct": 1, "explanation": "At the sentence level, many valid translations share few n-grams with a single reference, producing misleadingly low BLEU scores. Conversely, short coincidental overlaps can produce misleadingly high scores. BLEU is designed as a corpus-level metric where these effects average out over thousands of examples."}, {"question": "What is ROUGE-L based on and why is it more flexible than ROUGE-N for summarization?", "options": ["ROUGE-L uses logistic regression for scoring", "ROUGE-L uses the longest common subsequence (LCS) which captures sentence-level word order without requiring exact n-gram matches, making it more flexible than strict n-gram overlap", "ROUGE-L uses learned embeddings", "ROUGE-L counts unique words in the summary"], "correct": 1, "explanation": "ROUGE-L measures the longest common subsequence between reference and candidate, capturing word order and content coverage without requiring contiguous n-gram matches. This makes it more flexible than ROUGE-1 or ROUGE-2 for summarization where the same information can be expressed with different word arrangements."}, {"question": "What is the key limitation shared by both BLEU and ROUGE?", "options": ["They require too much computation", "They measure surface-level n-gram overlap rather than semantic correctness, so a semantically perfect paraphrase using different words scores near zero", "They can only evaluate English text", "They require multiple references to compute"], "correct": 1, "explanation": "Both metrics reward lexical overlap, not semantic equivalence. The cat sat on the mat vs. a feline rested on the rug scores near zero despite identical meaning. Modern alternatives like BERTScore use contextual embeddings to compute soft token alignment, addressing this synonym and paraphrase problem."}]'></div>

<div class="flashcard-deck" data-deck-id="bleu-rouge" data-cards='[{"front": "What is the fundamental difference between BLEU and ROUGE?", "back": "BLEU measures precision (what fraction of generated n-grams appear in reference). ROUGE measures recall (what fraction of reference n-grams appear in generation)."}, {"front": "What does the brevity penalty in BLEU prevent?", "back": "It prevents very short high-precision outputs from scoring perfectly by penalizing candidates shorter than the reference length with BP = exp(1 - r/c)."}, {"front": "Why should BLEU not be used for individual sentences?", "back": "N-gram overlap is sparse at the sentence level, making scores noisy. BLEU is reliable when averaged over thousands of sentences."}, {"front": "What is ROUGE-L based on and why is it flexible?", "back": "ROUGE-L uses longest common subsequence (LCS) which captures word order without requiring exact n-gram matches, making it flexible for summarization."}, {"front": "What is the key limitation shared by BLEU and ROUGE?", "back": "They measure surface n-gram overlap rather than semantic correctness. A semantically perfect paraphrase using different words scores near zero."}, {"front": "What modern alternative addresses the synonym problem in BLEU/ROUGE?", "back": "BERTScore uses contextual embeddings to compute soft token alignment, addressing the synonym and paraphrase problem that BLEU/ROUGE miss."}]'></div>

