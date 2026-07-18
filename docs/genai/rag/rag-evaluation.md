---
title: RAG Evaluation & Diagnostics
tags:
  - genai
  - rag
  - evaluation
  - metrics
  - testing
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# RAG Evaluation & Diagnostics

## TL;DR

RAG evaluation is hard because the retriever and generator are coupled: improving retrieval can degrade generation and vice versa. The solution is to evaluate each component independently with targeted metrics, then run end-to-end tests. For retrieval: Recall@k, Precision@k, MRR, NDCG. For generation: faithfulness (NLI-based), answer relevance (LLM-as-judge), and completeness (checklist coverage). The RAGAS framework bundles these into four metrics — Faithfulness, Answer Relevancy, Context Precision, Context Recall. Build an eval harness, track regressions per deployment, and isolate failures using an error taxonomy.

## Intuition

Evaluating a RAG system is like judging a chef who works with an assistant who picks ingredients. If the dish is bad, was it because the assistant picked the wrong ingredients (retrieval failure), or because the chef cooked them poorly (generation failure)? Or both? You can't tell from the final dish alone. You need to taste the ingredients separately, check each cooking step, and track which failures happen most often. RAG evaluation means isolating the retriever, evaluating the generator with fixed context, and running end-to-end tests with gold-standard answers.

## How It Works

### Retrieval Evaluation

**Metrics:**

| Metric | What It Measures | When to Use |
|--------|-----------------|-------------|
| **Recall@k** | Fraction of relevant documents in top-k | High-recall use cases (legal discovery, literature review) |
| **Precision@k** | Fraction of top-k results that are relevant | High-precision use cases (fact-checking, Q&A) |
| **MRR** (Mean Reciprocal Rank) | Rank position of the first relevant result | Single-answer questions (name, date, definition) |
| **NDCG** (Normalized Discounted Cumulative Gain) | Ranking quality with graded relevance | When relevance has levels (exact, partial, irrelevant) |
| **Hit Rate** | Whether any relevant document appears in top-k | Binary relevance tasks |

**Building eval sets:**

- **Human-annotated:** Domain experts label (query, document, relevance) triples. Gold standard but expensive. Typically 200-1000 pairs.
- **Synthetic:** Use an LLM to generate questions from your documents. Then treat each document as relevant for its generated question. Cheap and scalable, but may not reflect real user queries.
- **Hybrid:** Generate synthetic questions, then have humans spot-check and fix a subset.

**Retrieval diagnostics:**

- **Embedding similarity distribution analysis:** Plot similarity scores for relevant vs. irrelevant pairs. If they overlap heavily, your embeddings can't discriminate well.
- **Chunk quality inspection:** Read a sample of retrieved chunks. Are they coherent? Do they start/end mid-sentence? Do they contain the answer or just tangential context?

### Generation Evaluation

**Faithfulness / Groundedness:** What fraction of claims in the generated answer are supported by the retrieved passages? Use an NLI model (e.g., `TrueTeacher`, `NLI-Megabert`) to check each claim against the context. A faithful answer should have near-100% support.

$$\text{Faithfulness} = \frac{\text{\# supported claims}}{\text{\# total claims}}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Faithfulness checks whether every claim in the answer is actually backed by the retrieved notes. Picture a student writing an open-book essay: for each sentence they write, you ask 'is this really in the notes?' If 8 of 10 sentences trace back to the source, the **faithfulness** score is 0.8. The other 2 sentences are made up — that is **hallucination**. An NLI model acts as a strict teacher, checking each claim against the documents one by one, so unsupported statements get caught before they reach the user.

**Answer relevance:** Does the answer actually address the query? Score with LLM-as-judge: "On a scale of 1-5, how relevant is this answer to the query?" Relevance can be high even with hallucinations (a correct-sounding answer that's not grounded).

**Completeness:** Define a checklist of required information. For a query like "What are the symptoms and treatments of migraine?", the checklist is: {symptoms mentioned, treatments mentioned, at least 2 symptoms, at least 2 treatments}. Score is fraction of checklist items covered.

**Hallucination detection:**

| Method | Approach | Accuracy | Latency |
|--------|----------|----------|---------|
| NLI model | Entailment between claims and context | High (0.85-0.95 F1) | ~100ms per claim |
| LLM-as-judge | Prompt LLM to flag unsupported claims | Very high (0.90-0.98 F1) | ~1s per claim |
| Confidence score | Token-level probability of generation | Lower (0.60-0.75 F1) | Free (from logits) |

### End-to-End Evaluation

**Answer correctness:** Compare against gold-standard answers using exact match, token-level F1, or semantic similarity. BERTScore and BLEU are popular but correlate poorly with human judgment for generative answers. Use LLM-as-judge for the most reliable signal.

**RAGAS framework** — four metrics with clear formulas:

1. **Faithfulness:** $F = \frac{|\text{supported claims}|}{|\text{total claims}|}$

2. **Answer Relevancy:** $AR = \frac{1}{|\text{generated questions}|} \sum_{q \in \text{gen}} \text{sim}(q, \text{original query})$

3. **Context Precision:** $CP@k = \frac{\sum_{i=1}^k (P@i \cdot rel_i)}{\text{total relevant docs}}$

4. **Context Recall:** $CR = \frac{|\text{relevant retrieved docs}|}{|\text{total relevant docs in corpus}|}$

**Human evaluation:** Three common protocols:
- **Pairwise comparison:** Show annotators two answers (A vs. B), ask which is better.
- **Likert scale:** Rate each answer on 1-5 for correctness, relevance, and fluency.
- **Error categorization:** Classify each error as hallucination, omission, contradiction, irrelevant.

### Evaluation Frameworks & Tools

| Tool | Metrics | Strengths | Weaknesses |
|------|---------|-----------|------------|
| **RAGAS** | Faithfulness, Answer Relevancy, Context Precision, Context Recall | Purpose-built for RAG, easy to use | Limited to 4 metrics |
| **DeepEval** | 14+ metrics including RAGAS, hallucination, bias, toxicity | Broad coverage, customizable | Steeper learning curve |
| **LangSmith** | Trace evaluation, dataset management, human annotation feedback | Full platform (traces + evals) | Vendor lock-in, cost |

## Visual Explanation

```mermaid
graph TD
    TQ[Test Queries] --> Retriever

    subgraph Retrieval_Eval[Retrieval Evaluation]
        Retriever --> Retrieved[Retrieved Documents]
        Labels[Relevance Labels] --> Metrics[Recall@k, Precision@k, MRR]
        Retrieved --> Metrics
    end

    subgraph Generation_Eval[Generation Evaluation]
        Retriever --> Fixed_Context[Fixed Retrieved Context]
        Fixed_Context --> Generator[LLM Generator]
        Generator --> Answer[Generated Answer]
        Answer --> Faithful[Faithfulness NLI]
        Answer --> Relevance[Answer Relevancy]
        Answer --> Completeness[Completeness Checklist]
        Gold[Gold-Standard Answer] --> Correctness[Answer Correctness]
        Answer --> Correctness
    end

    subgraph Dashboard[Metrics Dashboard]
        Faithful --> Report
        Relevance --> Report
        Completeness --> Report
        Correctness --> Report
        Metrics --> Report
        Report[Regression Report]
    end

    Dashboard --> Action[Debug & Improve]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

```python
from typing import Any
from collections import Counter
from openai import OpenAI
import numpy as np

client = OpenAI()

# --- Faithfulness Scoring (NLI-based) ---
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli"

def decompose_into_claims(text: str) -> list[str]:
    """Split generated answer into atomic claims."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": (
                "Split the following text into atomic claims, one per line. "
                "Each claim must be verifiable independently.\n\n" + text
            ),
        }],
        temperature=0.0,
    )
    return [
        line.strip()
        for line in response.choices[0].message.content.strip().split("\n")
        if line.strip()
    ]

def faithfulness_score(answer: str, context: list[str], nli_fn: callable) -> float:
    """Compute Faithfulness = supported_claims / total_claims."""
    claims = decompose_into_claims(answer)
    if not claims:
        return 1.0

    supported = 0
    full_context = " ".join(context)
    for claim in claims:
        if nli_fn(claim, full_context):
            supported += 1

    return supported / len(claims)

# --- Context Precision (RAGAS-style) ---
def context_precision_at_k(
    retrieved_docs: list[dict[str, Any]],
    relevance_labels: dict[str, bool],
    k: int,
) -> float:
    """
    Compute Context Precision@k.

    CP@k = sum(P@i * rel_i for i=1..k) / total_relevant_docs
    """
    relevant_count = 0
    total = 0.0

    for i, doc in enumerate(retrieved_docs[:k], start=1):
        is_relevant = relevance_labels.get(doc["id"], False)
        if is_relevant:
            relevant_count += 1
        precision_at_i = relevant_count / i
        if is_relevant:
            total += precision_at_i

    all_relevant = sum(relevance_labels.values())
    if all_relevant == 0:
        return 0.0

    return total / all_relevant

# --- LLM-as-Judge for Answer Relevancy ---
def answer_relevancy(query: str, answer: str) -> float:
    """Score answer relevancy on 1-5 using LLM-as-judge."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "system",
            "content": (
                "You are evaluating a RAG system. Rate the answer's relevance "
                "to the query on a scale of 1-5 (1=completely irrelevant, "
                "5=perfectly addresses the query). Return only the number."
            ),
        }, {
            "role": "user",
            "content": f"Query: {query}\n\nAnswer: {answer}",
        }],
        temperature=0.0,
    )
    return float(response.choices[0].message.content.strip())

# --- Eval Harness ---
class RAGEvalHarness:
    """Run retrieval and generation eval metrics over a test set."""

    def __init__(self, retrieve_fn: callable, generate_fn: callable):
        self.retrieve_fn = retrieve_fn
        self.generate_fn = generate_fn

    def evaluate(
        self,
        test_cases: list[dict[str, Any]],
        relevance_labels: dict[str, dict[str, bool]],
        top_k: int = 5,
    ) -> dict[str, float]:
        recall_scores, precision_scores = [], []
        faithfulness_scores, relevance_scores = [], []

        for case in test_cases:
            query = case["query"]
            gold_answer = case.get("gold_answer")

            # Retrieval eval
            docs = self.retrieve_fn(query, top_k=top_k * 2)[:top_k]
            labels = relevance_labels.get(query, {})
            relevant = sum(1 for d in docs if labels.get(d["id"], False))
            recall_scores.append(relevant / max(sum(labels.values()), 1))
            precision_scores.append(relevant / max(len(docs), 1))

            # Generation eval (with fixed context)
            if gold_answer:
                answer = self.generate_fn(query, docs)
                context_texts = [d["text"] for d in docs]
                faithfulness_scores.append(
                    faithfulness_score(answer, context_texts, nli_fn=self._nli_check)
                )
                relevance_scores.append(answer_relevancy(query, answer))

        return {
            "Recall@k": np.mean(recall_scores) if recall_scores else 0.0,
            "Precision@k": np.mean(precision_scores) if precision_scores else 0.0,
            "Faithfulness": np.mean(faithfulness_scores) if faithfulness_scores else 0.0,
            "Answer Relevancy": np.mean(relevance_scores) if relevance_scores else 0.0,
        }

    def _nli_check(self, claim: str, context: str) -> bool:
        """Placeholder NLI check. Replace with actual NLI model inference."""
        return True
```

## Interview Angle

- **"How do you evaluate a RAG system?"** — Isolate the retriever and generator. For retrieval: Recall@k, Precision@k, MRR with a labeled eval set. For generation: faithfulness (NLI-based), answer relevance (LLM-as-judge), and completeness (checklist coverage). Then run end-to-end with RAGAS metrics.
- **"How do you build an eval set for RAG?"** — Human annotation for gold-standard relevance labels (200-1000 pairs). Supplement with synthetic questions generated by LLM from your documents. Hybrid approach: synthetic generation + human spot-checking.
- **"What is the RAGAS framework?"** — Four metrics: Faithfulness (claims supported by context), Answer Relevancy (answer addresses query), Context Precision (relevant docs ranked high), Context Recall (all relevant docs retrieved). Each has a clear formula and can be computed without human labels.
- **"A RAG system produces incorrect answers — how do you diagnose the root cause?"** — Use the error taxonomy: retrieval miss (relevant doc not retrieved), retrieval noise (too many irrelevant docs in context), generation hallucination (answer not grounded in retrieved docs), generation incompleteness (answer misses required information). Component isolation tells you which component is failing.
- **"How do you track RAG quality over time?"** — Build a regression testing pipeline. Run the eval harness on every deployment. Track metrics per commit. Set thresholds: faithfulness must stay above 0.9, Recall@5 above 0.8. Alert on regressions.
- **"How do you use LLM-as-judge for RAG evaluation?"** — Prompt an LLM to score answers for relevance, correctness, or faithfulness. LLM-as-judge correlates well with human judgment (0.8-0.9 Spearman). But it's expensive ($0.001 per eval call) and can be biased toward its own style of answer.

## Common Follow-Up Questions

1. How do you deal with noisy human annotations for retrieval eval sets?
2. How do you evaluate a RAG system that has no gold-standard answers?
3. How do you set threshold values for RAGAS metrics per use case?
4. How do you handle multi-turn RAG evaluation?
5. What do you do when faithfulness and answer relevance disagree?

## Common Mistakes

- **Evaluating only end-to-end accuracy.** End-to-end metrics don't tell you which component is failing. Always measure retrieval and generation independently.
- **Using the same data for eval that was used to select chunk size or embedding model.** This inflates your metrics. Hold out a separate eval set for final evaluation.
- **Not evaluating on real user queries.** Synthetic queries are easy but may not reflect real query distribution. Log and analyze real user queries, then build an eval set that matches their distribution.
- **Ignoring the cost of eval.** Running LLM-as-judge on every test query adds up. At 1000 test queries with GPT-4o-mini, that's ~$1 per eval run. If you eval every deployment, it compounds. Use cheaper proxies (NLI models, token-level metrics) for frequent runs.
- **Not tracking metric correlations.** A retrieval improvement may degrade generation (e.g., more context = more distraction for the LLM). Track retrieval and generation metrics together and watch for trade-offs.

## System Design Angle

**Eval pipeline architecture:**

```text
Test Query Set → Retrieval → Retrieve & Score (Recall@k, Precision@k)
              ↘ Fixed Context → Generation → Score (Faithfulness, Relevancy)
                                            → Compare with Gold Answer (Correctness)
```

**Infrastructure:**
- Test query store: SQLite or Parquet file (100-1000 queries).
- Eval runner: batch script or CI step (runs on every PR).
- Metrics dashboard: Streamlit or Grafana.
- Regression alerts: threshold-based (e.g., Faithfulness < 0.85 → pager).

**Cost of evaluation:**
- 500 test queries
- Retrieval eval: 500 × 5 retrievals = 2500 vector searches ($0.00 self-hosted)
- Generation eval: 500 LLM calls × ~500 tokens = 250K tokens (~$0.50 with GPT-4o-mini)
- LLM-as-judge: 500 eval calls (~$0.50)
- NLI model: 500 × 5 claims = 2500 NLI inferences (free if self-hosted)
- Total per run: ~$1-2. Run on every deployment.

**When to invest in eval infrastructure:**
- You're shipping RAG to production (baseline monitoring).
- You're iterating on chunk size, embedding model, or reranker (metric comparisons).
- You're adding new data sources (regression detection).

## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: The pipeline being evaluated. Understand it before measuring it.
- **→ [Guardrails & Safety: Hallucination Detection](../guardrails-safety/hallucination-detection.md)**: NLI-based and LLM-based hallucination methods overlap directly with faithfulness evaluation.
- **→ [Evaluation: LLM Evaluation Frameworks](../evaluation/llm-evaluation-frameworks.md)**: RAGAS, DeepEval, LangSmith — tools and patterns for LLM eval.
- **→ [Evaluation: LLM-as-Judge](../../nlp/evaluation/llm-as-judge.md)**: The LLM-as-judge technique that powers answer relevance scoring.
- **→ [Advanced RAG](advanced-rag.md)**: Evaluate whether advanced techniques actually improve quality over naive RAG.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is it important to evaluate the retriever and generator independently in a RAG system?", "options": ["Because they use different models", "Because the two components are coupled: improving retrieval can degrade generation and vice versa. Independent evaluation isolates which component is failing", "Because the retriever cannot be evaluated with the same metrics as the generator", "Because it is cheaper to evaluate each component separately"], "correct": 1, "explanation": "RAG evaluation is hard because the retriever and generator interact. Better retrieval provides more context, which can distract the LLM and reduce faithfulness. Worse retrieval limits the LLM to less context, which can improve faithfulness but reduce completeness. Independent evaluation with component isolation identifies where the actual failure lies, rather than just measuring the coupled output."}, {"question": "What does the RAGAS Faithfulness metric measure?", "options": ["How quickly the RAG system responds", "The fraction of claims in the generated answer that are supported by the retrieved context", "How many documents were retrieved", "The diversity of the retrieved documents"], "correct": 1, "explanation": "Faithfulness measures whether the generated answer stays grounded in the retrieved context. The answer is decomposed into atomic claims, and each claim is verified against the context using an NLI model. A high faithfulness score means most claims are supported by the retrieved passages, indicating low hallucination."}, {"question": "Which metric would you prioritize for a legal discovery use case where missing a relevant document is very costly?", "options": ["Precision@k", "Recall@k", "Answer Relevancy", "Faithfulness"], "correct": 1, "explanation": "In legal discovery, missing a relevant document (false negative) is far more costly than retrieving an irrelevant one (false positive). Recall@k measures the fraction of relevant documents that appear in the top-k results. High recall ensures you are not missing relevant documents, even if it means tolerating some irrelevant ones in the result set."}, {"question": "How do you diagnose the root cause when a RAG system produces an incorrect answer?", "options": ["Blame the LLM for hallucinating", "Use error taxonomy: check for retrieval miss (relevant doc not found), retrieval noise (too many irrelevant docs), generation hallucination (claims not grounded), or generation incompleteness (missing information)", "Re-train the embedding model", "Increase the number of retrieved documents"], "correct": 1, "explanation": "The RAG error taxonomy identifies four failure modes: (1) retrieval miss the relevant document was not retrieved at all, (2) retrieval noise too many irrelevant documents distracted the LLM, (3) generation hallucination the LLM made claims not supported by the retrieved context, and (4) generation incompleteness the answer is factually correct but misses key information the user asked for. Each failure mode requires a different fix."}, {"question": "What is the primary limitation of using synthetic queries for RAG evaluation?", "options": ["Synthetic queries are free to generate", "LLM-generated queries may not reflect real user query distribution, causing inflated or misleading metrics", "Synthetic queries cannot be used for generation evaluation", "Synthetic queries require human annotation"], "correct": 1, "explanation": "LLM-generated queries tend to be well-formed and match the documents they were generated from, unlike real user queries which are often vague, misspelled, or framed differently. An evaluation set built entirely from synthetic queries will likely overestimate real-world performance. The best practice is to supplement synthetic queries with real user queries logged from production."}]'></div>
<div class="flashcard-deck" data-deck-id="rag-evaluation" data-cards='[{"front": "What are the three dimensions of RAG evaluation?", "back": "Retrieval quality (precision, recall, MRR, NDCG), generation quality (faithfulness, relevance, completeness), and end-to-end quality (overall answer correctness, user satisfaction). Each dimension requires different metrics and evaluation approaches."}, {"front": "How do you evaluate retrieval quality independently from generation?", "back": "Use retrieval-specific metrics: Precision@k (fraction of relevant results in top-k), Recall@k (fraction of all relevant documents retrieved), MRR (reciprocal rank of first relevant), and NDCG (rank-weighted relevance)."}, {"front": "How do you evaluate answer faithfulness in RAG?", "back": "Check whether the generated answer is fully supported by the retrieved context. Automatic metrics include NLI-based faithfulness scores, token-level entailment, and LLM-as-judge evaluation. Human evaluation remains the gold standard."}, {"front": "What is the RAGAS evaluation framework?", "back": "RAGAS (Retrieval Augmented Generation Assessment) measures four dimensions: faithfulness (answer supported by context), answer relevance (answers the question), context precision (retrieved context is relevant), and context recall (all relevant info retrieved)."}, {"front": "What is the role of LLM-as-judge in RAG evaluation?", "back": "An LLM is prompted to evaluate each RAG output on specific criteria (faithfulness, relevance, completeness) with a scoring rubric. This enables scalable automated evaluation but requires careful prompt design and calibration."}, {"front": "How do you build a RAG evaluation dataset?", "back": "Create query-answer pairs with ground-truth answers and relevant document IDs. Augment with edge cases (ambiguous queries, out-of-domain questions, multi-hop reasoning). Include known negatives to test refusal when no relevant info exists."}]'></div>


