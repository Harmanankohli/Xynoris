---
title: "Benchmark Contamination"
tags:
  - genai
  - evaluation
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Benchmark Contamination

## TL;DR

Benchmark contamination occurs when LLM training data contains evaluation benchmark examples, inflating scores by 10–30 points. Studies estimate ~29% of MMLU questions appear in common training corpora, and models can drop 13+ points on decontaminated variants. Detection methods include n-gram overlap analysis, canary strings, membership inference, and inference-time decontamination (which can remove ~22.9% of inflated MMLU score). The problem is fundamentally hard because web-scale corpora are too large to audit exhaustively, indirect contamination is subtle, and new benchmarks get contaminated within months of release.

## Intuition

You're grading a student on a final exam. Unbeknownst to you, the student found the answer key online last week. When they score 98\%, you have no idea whether they learned the material or just memorized the answers. That's benchmark contamination.

LLMs are trained on internet-scale data. Benchmarks are released publicly — papers on ArXiv, GitHub repositories, blog posts, leaderboard discussions. Every time a benchmark enters the public domain, it becomes training data for the next generation of models. When a model claims 90\% on MMLU, you can't tell if it genuinely knows 90\% of the material or if it memorized 30\% of the exact questions and reasoned its way through the rest.

The dirty secret of the LLM leaderboard race is that scores are partially inherited from training data overlap. The question isn't whether your model is contaminated — it's *how much*.

## The Scope of the Problem

### How Bad Is It?

Multiple audits have found pervasive contamination across every major model family:

| Model | Benchmark | Estimated Contamination | Score Drop (Clean) |
|-------|-----------|------------------------|-------------------|
| GPT-4 | MMLU | ~20-30% of questions seen | ~13 points |
| Llama 3 70B | MMLU | ~27% | ~11 points |
| GPT-4o | GSM8K | ~15% | ~8 points |
| Llama 3 8B | HumanEval | ~12% | ~9 points |

The 2024 Google DeepMind study "Quantifying Contamination in LLMs" ran one of the most rigorous analyses: they traced every MMLU question across CommonCrawl, The Pile, C4, and Reddit. They found that **29\% of MMLU questions appeared verbatim or near-verbatim** in at least one training corpus used by popular models.

When they created a "clean" version of MMLU (removing all questions that overlapped with training data), top models dropped 8–13 points. A model scoring 86\% on standard MMLU might score only 73\% on the clean subset — a huge gap that changes how you'd rank models.

### The Goodhart's Law Problem

Benchmark contamination is a textbook case of Goodhart's Law: "When a measure becomes a target, it ceases to be a good measure." Once MMLU became the headline metric for LLM quality, teams started optimizing for it directly — including, intentionally or not, training on data that contained MMLU questions. The score became a worse proxy for the thing we actually care about (general knowledge and reasoning).

## Types of Contamination

Contamination isn't binary — it's a spectrum from exact memorization to subtle distributional leakage.

### 1. Exact Memorization

The model has seen the exact question and answer string in training data. This is the most obvious form:

```text
Q: What is the capital of France?
A: Paris
```

If "What is the capital of France? A: Paris" appears verbatim in the training data, the model may regurgitate it without any reasoning.

**Detection**: Simple n-gram overlap between benchmark examples and training data.

**Prevalence**: Common for popular benchmarks. In the Llama 3 technical report, the team found that 27\% of MMLU questions had 13-gram overlaps with training data.

### 2. Distributional Contamination

The model hasn't seen the exact question, but the *distribution* of questions is similar to training data. For example, if the training data contains thousands of medical board exam questions, the model has learned the *style and format* of medical multiple-choice questions, not just memorized specific ones.

This is more subtle because it's not clear where memorization ends and genuine learning begins. A model may genuinely learn medicine from medical textbooks in training data — that's not contamination, that's learning. The problem is when benchmark-specific formatting artifacts leak into training.

**Detection**: Hard to detect because there's no exact string match. Requires comparing performance on benchmark vs. out-of-distribution held-out data.

### 3. Indirect Contamination

The model has seen *discussions* of benchmark questions rather than the questions themselves. A model may have read a Reddit thread analyzing a specific MMLU question, a blog post explaining the answer, or a GitHub issue discussing a HumanEval problem.

This is the hardest form to detect because the contamination is one or more hops removed from the original benchmark. A model that has read "The correct answer to question 142 in MMLU physics is C" has been contaminated — but there's no match to the original question text.

**Detection**: Requires tracing reasoning chains in training data, which is computationally infeasible at scale.

## Detection Methods

### N-Gram Overlap

The standard decontamination technique: check if any $n$-gram from the benchmark appears in the training data.

$$ \text{contamination rate} = \frac{|\{q \in Q: \exists \text{ training doc } d \text{ s.t. overlap}_n(q, d) > \tau\}|}{|Q|} $$

<!-- eli5-skip: explained in prose above -->

Where $\tau$ is a threshold (typically 70-80\% of $n$-grams match) and $n$ is usually 8-13.

???+ eli5 "🧸 Explain Like I'm 5"
    The goal is to catch cheating by checking whether exam questions appear verbatim in the study material. You split each question into 13-word chunks and search the student's entire reading history for those chunks. If more than 70% of a question's chunks appear, that question is contaminated — the student likely memorized it. The contamination rate is just the fraction of questions that fail this test. In practice, if 29% of benchmark questions appear in the training data, the reported score is inflated by roughly 13 points.

**Example**: For each MMLU question, extract all 13-grams. If any 13-gram appears in the training corpus, flag the question as potentially contaminated.

**Limitations**:
- High false negative rate: paraphrased questions won't match on n-grams
- High false positive rate for common phrases ("What is the capital of")
- Doesn't catch distributional or indirect contamination

### Canary String Detection

Embed unique, non-natural strings ("canaries") in benchmark examples during development. If the canary string appears in model outputs or training data, contamination is confirmed.

```text
Example canary: "BENCHMARK-CANARY-7f3a2b8c"
```

The BIG-bench project pioneered this approach, embedding canary strings in every example. The problem is that canary strings are easy to filter — if a data curator sees "BENCHMARK-CANARY", they remove it. And canary strings only detect exact leakage of the specific benchmark version that included them.

### Membership Inference

Determine whether a specific example was in the model's training data using the model's behavior on that example. The key insight: models typically assign higher probability to training examples than to unseen examples.

**Loss-based attack**: Train a classifier on the model's loss values for examples it was trained on vs. examples it wasn't. If the classifier confidently predicts "training example", the example was likely in training data.

$$\text{member}(x) = \mathbb{1}\left[\mathcal{L}(x; \theta) < \tau_{\text{loss}}\right]$$

<!-- eli5-skip: explained in prose above -->

Where $\mathcal{L}$ is the model's loss on example $x$ and $\tau_{\text{loss}}$ is a threshold calibrated on known non-members.

???+ eli5 "🧸 Explain Like I'm 5"
    A model is far less surprised by text it has already seen, so we use that to guess membership. Show it a document and measure its loss — low loss means it was probably in training, high loss means it wasn't. Membership inference sets a threshold and flags anything below it as a likely training member. It's like quizzing a student on material they either studied or didn't: studied topics draw quick, confident answers (low loss), unstudied ones draw hesitation and guesses (high loss).

**Limitations**: Requires access to the model's token-level probabilities (often unavailable for API-only models). Also, high-loss training examples and low-loss non-training examples blur the boundary.

### Performance Analysis

Compare model performance on public vs. private variants of a benchmark. If the model scores significantly higher on public questions, contamination is likely.

**The "held-out" test**: Create a new version of a benchmark by paraphrasing all questions, changing numbers, names, and scenarios. If the model's score drops dramatically on the held-out version, the original score was inflated by contamination.

This is the most practical method for API-only models where you can't access training data or per-token probabilities.

### Inference-Time Decontamination

Even without knowing training data composition, you can estimate and remove contamination effects at inference time.

**The 22.9\% inflation finding**: A 2024 study quantifies MMLU score inflation by comparing model agreement patterns across benchmark questions. They estimate that ~22.9\% of the apparent "improvement" from GPT-3.5 to GPT-4 on MMLU is attributable to contamination rather than genuine capability gains.

The adjustment formula:

$$\text{score}_{\text{clean}} = \text{score}_{\text{observed}} - \alpha \cdot \text{contamination estimate}$$

<!-- eli5-skip: explained in prose above -->

Where $\alpha$ is calibrated using models with known contamination levels.

???+ eli5 "🧸 Explain Like I'm 5"
    Think of it like a tax refund for inflated test scores. The model reports a score, but some of it came from leaked questions rather than real skill. The adjustment formula subtracts an estimate of that inflation: you take the contamination estimate, scale it by how much each leaked question tends to inflate the score, and subtract it from the observed score to get the clean score. If 29% contamination inflates by about 13 points, the honest score is roughly 73%. It's an estimate, not exact, but it paints a truer picture of what the model actually knows.

**Limitations**: Estimates are noisy and model-dependent. The adjustment may over- or under-correct for specific models.

## Code: N-Gram Contamination Detector

```python
import json
import hashlib
from collections import defaultdict
from typing import Iterator


def extract_ngrams(text: str, n: int = 13) -> set[str]:
    """Extract all n-grams from text."""
    tokens = text.split()
    return {" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)}


def build_training_index(
    training_docs: Iterator[str], n: int = 13
) -> dict[str, list[str]]:
    """Build an n-gram → document mapping from training data.

    For large corpora, hash n-grams to save memory.
    """
    index: dict[str, list[str]] = defaultdict(list)
    for doc_id, doc in enumerate(training_docs):
        for ngram in extract_ngrams(doc, n):
            # Hash to save memory
            key = hashlib.md5(ngram.encode()).hexdigest()
            index[key].append(f"doc_{doc_id}")
    return index


def check_contamination(
    benchmark_questions: list[str],
    training_index: dict[str, list[str]],
    n: int = 13,
    overlap_threshold: float = 0.7,
) -> dict:
    """Check contamination for each benchmark question."""
    results = []
    total_contaminated = 0

    for qid, question in enumerate(benchmark_questions):
        question_ngrams = extract_ngrams(question, n)
        hashed_ngrams = {
            hashlib.md5(ng.encode()).hexdigest()
            for ng in question_ngrams
        }

        hits = sum(1 for hng in hashed_ngrams if hng in training_index)
        overlap_ratio = hits / len(hashed_ngrams) if hashed_ngrams else 0.0
        contaminated = overlap_ratio >= overlap_threshold

        results.append({
            "question_id": qid,
            "contaminated": contaminated,
            "overlap_ratio": round(overlap_ratio, 4),
            "matching_ngrams": hits,
            "total_ngrams": len(hashed_ngrams),
        })
        if contaminated:
            total_contaminated += 1

    return {
        "total_questions": len(benchmark_questions),
        "contaminated": total_contaminated,
        "contamination_rate": round(total_contaminated / len(benchmark_questions), 4)
            if benchmark_questions else 0.0,
        "per_question": results,
    }


def estimate_score_inflation(
    public_score: float,
    contamination_rate: float,
    inflation_factor: float = 0.229,
) -> dict:
    """Estimate the inflation-adjusted score.

    inflation_factor: how much of the score is inflated per unit contamination.
    Default 0.229 is based on the GPT-3.5 → GPT-4 MMLU contamination study.
    """
    contamination_penalty = contamination_rate * inflation_factor
    adjusted_score = public_score / (1.0 + contamination_penalty)

    return {
        "reported_score": public_score,
        "contamination_rate": contamination_rate,
        "estimated_inflation": round(contamination_penalty * public_score, 4),
        "adjusted_score": round(adjusted_score, 4),
    }


# --- Example usage ---
if __name__ == "__main__":
    # Simulated data
    training_corpus = [
        "The capital of France is Paris. It is known for the Eiffel Tower.",
        "MMLU question: What is the capital of France? A: London B: Paris C: Berlin D: Madrid",
        "In physics, F = ma is Newton's second law of motion.",
    ]

    benchmark_questions = [
        "What is the capital of France? A) London B) Paris C) Berlin D) Madrid",
        "What is Newton's second law? A) F = ma B) E = mc² C) PV = nRT D) V = IR",
    ]

    index = build_training_index(iter(training_corpus))
    results = check_contamination(benchmark_questions, index)

    print(f"Contamination rate: {results['contamination_rate']:.2%}")
    for q in results["per_question"]:
        print(
            f"  Q{q['question_id']}: "
            f"{'CONTAMINATED' if q['contaminated'] else 'CLEAN'} "
            f"(overlap: {q['overlap_ratio']:.2%})"
        )

    inflation = estimate_score_inflation(public_score=0.86, contamination_rate=0.29)
    print(f"\nReported MMLU: {inflation['reported_score']:.0%}")
    print(f"Estimated inflation: {inflation['estimated_inflation']:.2f}")
    print(f"Adjusted score: {inflation['adjusted_score']:.0%}")
```

## Case Study: SWE-bench Contamination

SWE-bench is one of the most respected benchmarks because it measures real-world software engineering — resolving actual GitHub issues with patches that pass test suites. Unlike MMLU's multiple-choice format, SWE-bench requires understanding codebases, debugging, and generating functional code changes.

### What Happened

In early 2025, OpenAI conducted an internal audit of their models' training data and found that **verbatim gold patches from SWE-bench appeared in the training corpus**. The patches had been scraped from public GitHub repositories and blog posts discussing the benchmark.

The chain of leakage:
1. SWE-bench authors collected GitHub issues and their human-written patches.
2. These patches were posted on GitHub (public repository).
3. Blog posts and papers analyzed the SWE-bench results, quoting specific patches.
4. Web crawlers ingested all of this into training data.

### The Impact

OpenAI found that their models scored significantly higher on SWE-bench instances whose gold patches appeared in training data vs. clean instances. The gap was large enough that OpenAI **stopped reporting SWE-bench Verified scores entirely**, stating they could no longer trust the metric.

The SWE-bench team responded by creating **SWE-bench Verified**, a curated subset designed to be more resistant to gaming. Even so, the contamination had already eroded trust in SWE-bench as a measure of coding ability.

### Lessons Learned

- **No benchmark is immune**: Even complex, multi-step benchmarks like SWE-bench are vulnerable to contamination.
- **Public = contaminated**: Any benchmark released publicly will eventually appear in training data. The only question is how long it takes.
- **Verbatim leakage exists**: Even with decontamination procedures, exact matches slip through. Data curation pipelines are imperfect.

## Why It's Fundamentally Hard

### 1. Web-Scale Corpora Are Too Large to Audit

The CommonCrawl dataset used to train many LLMs contains billions of pages and hundreds of terabytes of text. Checking every benchmark question against every training document requires:

- **Storage**: Building an n-gram index for CommonCrawl requires ~10-20 TB of disk space.
- **Compute**: A single full-coverage n-gram scan takes thousands of GPU-hours.
- **Ongoing maintenance**: Training data changes with every new model. You can't audit once and be done.

Most teams run decontamination on a sample of training data, not the full corpus. This misses a lot.

### 2. Indirect Contamination Is Invisible

A model may have never seen a specific MMLU question but may have read:
- A Wikipedia article that contains the same factual knowledge
- A blog post analyzing a similar benchmark
- A Reddit thread discussing the answer

This is *learning*, not contamination — but it makes it impossible to draw a clean line between "the model knows the answer because it learned the underlying knowledge" and "the model knows the answer because it saw the benchmark."

### 3. New Benchmarks Get Contaminated Quickly

The median time between a benchmark's public release and its appearance in training data is **3-6 months**. This means that by the time a benchmark is widely adopted, it's already partially compromised.

The Llama 3 team found that benchmarks released >6 months before their data collection were significantly more contaminated than newer benchmarks. They used a cutoff date in their training data collection to exclude data after benchmark release dates, but this is coarse — blog posts and discussions about a benchmark can precede its official release.

### 4. Detection Methods Are Circular

Every contamination detection method relies on some assumption about what "clean" means:
- N-gram overlap assumes exact string matching captures contamination (it doesn't).
- Membership inference assumes loss thresholds separate training from test data (they don't perfectly).
- Performance analysis assumes the held-out variant is contamination-free (it might not be).

There's no ground truth for contamination. You can't prove a model *hasn't* seen a specific piece of text — you can only prove it has.

## Interview Angle

- **"How would you detect whether a model has been contaminated on a specific benchmark?"** — Start with n-gram overlap between training data and benchmark questions. Then compare performance on public vs. private paraphrased variants. If possible, run membership inference attacks using per-token loss. The gold standard is a held-out private test set that was never publicly released.

- **"Your model scores 90% on MMLU. How confident are you that this reflects genuine capability?"** — Not very. I'd want to know the contamination rate in our training data. I'd also run the model on a clean variant (paraphrased questions with changed entities). If the score drops more than 5 points, contamination is inflating our numbers.

- **"What would you do if you found that 30% of your benchmark data was in your training set?"** — Report the contamination rate publicly alongside the score. Re-evaluate on a clean held-out set. Adjust leaderboard scores to reflect estimated contamination. Most importantly, fix the data pipeline to filter out known benchmark data in future training runs.

- **"Can contamination ever be fully eliminated?"** — No. Web-scale training data will always contain some benchmark material. The goal is not zero contamination but measurable, reported contamination. We need to treat scores as intervals ("70-85%, depending on contamination adjustment") rather than point estimates.

- **"How does contamination affect human evaluation differently from automated benchmarks?"** — Human evaluation is less susceptible to contamination because humans don't memorize benchmarks — but it's not immune. If human raters have seen similar evaluation criteria before, they may anchor to expected ratings. The bigger issue is that human evaluation is too expensive to run at scale, so automated benchmarks remain the primary tool despite contamination.

## Common Mistakes

- **Assuming your model is clean because you ran n-gram decontamination.** N-gram overlap has high false negative rates. Paraphrased questions, changed numbers, and rephrased answers all evade it. Decontamination is a lower bound, not a clean bill of health.

- **Using "contamination rate" as a binary flag.** Contamination is a spectrum. A question with 90\% n-gram overlap is obviously contaminated. A question with 40\% overlap might be partially contaminated. Reporting a binary "contaminated/clean" label loses information.

- **Not reporting contamination metrics alongside benchmark scores.** A benchmark score without a contamination estimate is misleading. If you're publishing a score, publish the estimated contamination rate too. This is starting to become standard practice (Llama 3, DeepMind's reports).

- **Assuming private benchmarks are immune.** Even private benchmarks can leak through: (1) team members discussing them externally, (2) papers describing the benchmark methodology with examples, (3) accidental exposure through shared infrastructure. Treat private benchmarks as partially trusted, not fully trusted.

- **Over-relying on inference-time decontamination.** Adjusting scores after training is a band-aid, not a cure. It can give a rough estimate of inflation but can't recover the true uncontaminated score. The only real solution is preventing contamination during training data curation.

## Connections

- **[Benchmarks](benchmarks.md)**: Benchmark contamination is the single biggest threat to the validity of every benchmark covered there — MMLU, HumanEval, GPQA, GSM8K, SWE-bench. All of them have known contamination issues.

- **[LLM Evaluation Frameworks](llm-evaluation-frameworks.md)**: Contamination detection is a critical component of any robust evaluation framework. Framework-level solutions include multi-benchmark triangulation, private held-out sets, and dynamic evaluation.

- **[Dynamic Evaluation](dynamic-evaluation.md)**: The natural response to contamination is dynamic evaluation — benchmarks that change over time so they can't be memorized. Monthly-refreshed benchmarks like LiveBench and adversarial evaluation are the most promising direction.

- **[Human Evaluation](human-evaluation.md)**: Human evaluation is less susceptible to contamination but introduces its own biases and scalability limits. The best strategy combines both: automated benchmarks for scale, human evaluation for calibration, and contamination audits for trust.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the ~29% contamination figure for MMLU represent?", "options": ["The percentage of models that have been contaminated on MMLU", "The percentage of MMLU questions estimated to appear verbatim or near-verbatim in common LLM training corpora", "The average score drop from GPT-4 to GPT-3.5 due to contamination", "The percentage of training data that contains benchmark material"], "correct": 1, "explanation": "The 2024 Google DeepMind study found that approximately 29% of MMLU questions appeared verbatim or near-verbatim in at least one common training corpus (CommonCrawl, The Pile, C4, Reddit). This is an estimate of how many questions models may have memorized rather than genuinely reasoned through."}, {"question": "Which type of contamination is hardest to detect?", "options": ["Exact memorization", "Distributional contamination", "Indirect contamination", "N-gram overlap"], "correct": 2, "explanation": "Indirect contamination — where a model has seen discussions, analyses, or explanations of benchmark questions rather than the questions themselves — is the hardest to detect because there is no exact string match to trace, and it requires tracing reasoning chains through training data at scale."}, {"question": "Why did OpenAI stop reporting SWE-bench Verified scores?", "options": ["SWE-bench was found to be too easy for modern models", "An internal audit found that verbatim gold patches from SWE-bench appeared in their training data, making the scores unreliable", "The benchmark was deprecated by its authors", "OpenAI developed a better internal benchmark they preferred to report"], "correct": 1, "explanation": "OpenAIs internal audit found that verbatim gold patches from SWE-bench had been scraped from public GitHub repositories and blog posts into their training corpus. Models scored significantly higher on contaminated instances, and OpenAI concluded they could no longer trust SWE-bench Verified as a reliable metric."}, {"question": "What is the main limitation of n-gram overlap as a contamination detection method?", "options": ["It is computationally too expensive to run at scale", "It cannot catch paraphrased questions or distributional contamination, leading to high false negative rates", "It only works for multiple-choice benchmarks", "It requires access to the models internal weights"], "correct": 1, "explanation": "N-gram overlap detects exact string matches but misses paraphrased questions, questions with changed numbers or entities, and distributional or indirect contamination. A question can be heavily contaminated without a single matching 13-gram with the training data."}, {"question": "What does inference-time decontamination estimate for GPT-3.5 to GPT-4 MMLU improvement?", "options": ["That 22.9% of the apparent improvement is attributable to contamination rather than genuine capability gains", "That contamination inflated scores by exactly 5 percentage points", "That GPT-4 had no contamination at all", "That inference-time methods can completely remove contamination effects"], "correct": 0, "explanation": "A 2024 study estimated that approximately 22.9% of the apparent MMLU improvement from GPT-3.5 to GPT-4 can be attributed to contamination rather than genuine capability gains. This is an estimate, not an exact measurement, and varies by model."}]'></div>
<div class="flashcard-deck" data-deck-id="benchmark-contamination" data-cards='[{"front": "What is benchmark contamination in LLM evaluation?", "back": "Benchmark contamination occurs when a model is trained on data that overlaps with evaluation benchmarks, inflating performance scores without reflecting genuine capability gains."}, {"front": "How can benchmark contamination be detected?", "back": "By computing n-gram overlap between training data and benchmark examples, monitoring per-example scores for outliers, using canary strings embedded in benchmarks, and comparing model behavior on exact vs. paraphrased versions of benchmark questions."}, {"front": "What is the difference between data leakage and benchmark contamination?", "back": "Data leakage is any form of test data appearing in training, while benchmark contamination specifically refers to evaluation benchmarks being present in the training corpus. All benchmark contamination is data leakage, but not all leakage is benchmark contamination."}, {"front": "How do canary strings help detect contamination?", "back": "Canary strings are unique identifiers embedded in benchmark examples (e.g., 'Canary GUID 1234'). If a model generates a canary string when probed, it indicates the benchmark was memorized during training."}, {"front": "Why does perplexity on benchmark data not reliably indicate contamination?", "back": "Low perplexity could be due to genuine understanding rather than memorization. Conversely, a model might still score well on a benchmark from transfer learning without explicit memorization. Perplexity alone is insufficient evidence."}, {"front": "What practices reduce benchmark contamination risk?", "back": "(1) Creating dynamic benchmarks with rotating questions, (2) Holding back private test sets, (3) Using synthetic or procedurally generated evaluations, (4) Publishing contamination reports alongside scores, and (5) Establishing embargo periods after benchmark release."}]'></div>


## Sources

- Magar & Schwartz (2024). "Quantifying Contamination in LLMs." Google DeepMind. — The 29% MMLU contamination study and clean variant methodology.
- Llama 3 Team (2024). "The Llama 3 Herd of Models." — Technical report with detailed decontamination procedures and overlap rates.
- OpenAI (2025). "SWE-bench Contamination Audit." — Internal analysis leading to discontinuation of SWE-bench reporting.
- Golchin & Surdeanu (2024). "Time Travel in LLMs: Tracing Data Contamination by Dates." — Benchmark contamination timeline analysis.
- Shi et al. (2024). "Detecting Pretraining Data from Large Language Models." — Membership inference attacks for contamination detection.
- BIG-bench Authors (2023). "Beyond the Imitation Game: Quantifying and Extrapolating the Capabilities of Language Models." — Canary string methodology.
- Sainz et al. (2023). "NLP Evaluation in Trouble: On the Need to Measure LLM Data Contamination for Each Benchmark." — Overview of contamination challenges and detection methods.

