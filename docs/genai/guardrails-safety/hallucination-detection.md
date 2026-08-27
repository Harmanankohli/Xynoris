---
title: Hallucination Detection
tags:
  - genai
  - guardrails-safety
  - hallucination-detection
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Hallucination Detection

Identifying when LLMs generate plausible-sounding but factually incorrect or ungrounded content, and techniques to detect and prevent these failures.

## TL;DR

Hallucinations are outputs that are fluent and confident but factually wrong or unverifiable. Detection methods fall into three categories: (1) knowledge-based verification against external sources, (2) self-consistency checks where the model's own outputs are cross-examined, and (3) uncertainty quantification that flags low-confidence generations. No single method eliminates hallucinations entirely — production systems layer multiple approaches. The key insight is that hallucination is not a bug but an inherent property of how autoregressive models maximize likelihood: they optimize for plausibility, not truth.

## Intuition

Imagine a student taking an open-book exam. Without the book, they'd rely on memory — sometimes right, sometimes confidently wrong. With the book, they can verify claims against a ground truth. But even with the book, they might misread it or fill in gaps with assumptions.

An LLM without retrieval is like the student without the book — it generates from learned patterns, which blend facts with plausible-sounding fabrications. Hallucination detection is the process of building guardrails: some check the "book" (external knowledge), some ask the student to explain their reasoning and look for contradictions (self-consistency), and some measure how sure the student actually is (uncertainty). The best systems do all three.

## How It Works

### Why Hallucinations Happen

Hallucinations arise from the fundamental training objective. Language models are trained to predict the next token given context, optimizing maximum likelihood:

$$\mathcal{L} = -\sum_{t=1}^{T} \log P(x_t | x_{<t}; \theta)$$

???+ eli5 "🧸 Explain Like I'm 5"
    The training loss says: for every token in the training text, score how surprised the model was
    to see it given everything before it. log P(x_t | x_{<t}) is large (close to 0) when the model
    predicted x_t confidently, and very negative when it was surprised. Summing and negating turns
    this into a loss to minimize — the model learns to be less surprised by training data. But the
    objective only rewards predicting what text looks like, not whether facts are true. A confident
    hallucination and a confident fact look identical to the loss function. That's why fluency and
    factual accuracy are separate axes — only the first is directly optimized.

This objective rewards fluency and statistical patterns, not factual accuracy. The model learns that certain token sequences are common in training data — it has no mechanism to distinguish "true" from "plausible." At inference time, sampling from this distribution naturally produces both facts and fabrications that follow the same linguistic patterns.

### Detection Taxonomy

```mermaid
graph TD
    A[Hallucination Detection] --> B[Knowledge-Based]
    A --> C[Self-Consistency]
    A --> D[Uncertainty-Based]
    A --> E[Classifier-Based]

    B --> B1[Retrieval Augmented Verification]
    B --> B2[Knowledge Graph Checking]
    B --> B3[Named Entity Verification]

    C --> C1[Self-Check GPT]
    C --> C2[Multi-Sample Agreement]
    C --> C3[Chain-of-Thought Verification]

    D --> D1[Token-Level Entropy]
    D --> D2[Logit-Based Confidence]
    D --> D3[Semantic Entropy]

    E --> E1[Fine-tuned Hallucination Classifier]
    E --> E2[NLI-Based Detection]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 1. Knowledge-Based Verification

The most intuitive approach: check claims against a trusted knowledge source.

**Retrieval-Augmented Verification (RAV):**
1. Generate the model's response
2. Extract factual claims from the response
3. Retrieve relevant documents from a trusted corpus
4. Verify each claim against retrieved evidence

**Claim extraction** decomposes a response into atomic statements. For example, "Barack Obama, the 44th president, was born in Hawaii" becomes:
- Claim 1: Barack Obama was the 44th president
- Claim 2: Barack Obama was born in Hawaii

Each claim is then independently verifiable.

**Natural Language Inference (NLI) based verification** frames the problem as textual entailment. Given evidence $e$ and claim $c$, an NLI model predicts:

$$P(\text{entailment} | e, c), \quad P(\text{contradiction} | e, c), \quad P(\text{neutral} | e, c)$$

???+ eli5 "🧸 Explain Like I'm 5"
    An NLI model reads a pair (evidence e, claim c) and outputs three probabilities that sum to 1:
    entailment (the evidence supports the claim), contradiction (the evidence contradicts it), or
    neutral (the evidence says nothing about the claim). For hallucination detection, feed in a
    retrieved document as evidence and one atomic claim from the model's response as the claim.
    If P(contradiction) is above a threshold τ, flag the claim as hallucinated. If neither
    entailment nor contradiction is high (neutral dominates), there's no evidence either way — the
    claim can't be verified against this document.

A claim is flagged as hallucinated if $P(\text{contradiction}) > \tau$ or if no entailment is found with high confidence.

### 2. Self-Consistency Methods

These exploit the idea that a truthful statement should be reproducible, while hallucinations are often inconsistent across samples.

**SelfCheckGPT:**
1. Generate the main response $r_0$
2. Sample $k$ additional responses $r_1, \ldots, r_k$ for the same prompt using stochastic decoding
3. For each sentence in $r_0$, check how many of $r_1, \ldots, r_k$ support it
4. Sentences with low agreement are flagged as potential hallucinations

The intuition: if the model "knows" a fact, it will consistently reproduce it. If it's hallucinating, different samples will diverge.

**Formalized:** For sentence $s_i$ in the main response:

$$\text{consistency}(s_i) = \frac{1}{k} \sum_{j=1}^{k} \mathbb{1}[\text{supports}(r_j, s_i)]$$


Sentences where $\text{consistency}(s_i) < \tau$ are flagged.

### 3. Uncertainty Quantification

Measures the model's own confidence in its outputs.

**Token-level entropy:** For each generated token, compute the entropy of the next-token distribution:

$$H_t = -\sum_{v \in V} P(v | x_{<t}) \log P(v | x_{<t})$$

???+ eli5 "🧸 Explain Like I'm 5"
    For uncertainty scoring, the formula turns model confidence into a signal you can threshold or route. Low certainty is a cue to verify, ask for more context, or escalate instead of answering blindly.


High entropy indicates the model is uncertain, which correlates with hallucination risk.

???+ eli5 "🧸 Explain Like I'm 5"
    The basic idea is that a model about to hallucinate tends to be uncertain even when it sounds sure. Picture the model picking its next word. If it's confident — 90% sure it should be 'Paris' — the probability distribution is sharp and entropy H_t is low. If it's torn between ten words, the distribution is flat and H_t is high. The formula sums −P(v) log P(v) over every word v in the vocabulary V; a flat distribution makes that sum large. Because high entropy marks guesswork, scanning H_t at each step flags the spots most likely to be fabricated — the moments the model was guessing rather than knowing.

**Semantic entropy** (Kuhn et al., 2023) groups semantically equivalent generations into clusters and computes entropy over meaning-level distributions rather than token-level. This addresses the issue where different phrasings of the same fact produce different token probabilities but convey the same meaning.

$$H_{\text{semantic}} = -\sum_{c \in C} P(c) \log P(c)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For uncertainty scoring, the formula turns model confidence into a signal you can threshold or route. Low certainty is a cue to verify, ask for more context, or escalate instead of answering blindly.


where $C$ is the set of semantic clusters and $P(c) = \sum_{r \in c} P(r)$ aggregates probabilities of all responses in cluster $c$.

### 4. Fine-Tuned Classifiers

Train a dedicated model to detect hallucinations in LLM outputs.

**Approach:**
1. Collect a dataset of (prompt, response, hallucination_label) triples
2. Fine-tune a model (often based on the same LLM or a smaller encoder like DeBERTa)
3. Deploy as a post-generation filter

**Fava (Factuality Verification with Augmented LLMs)** fine-tunes an LLM to both detect and correct hallucinations by training on augmented data where hallucinations are synthetically injected.

## Code Implementation

### Self-Consistency Hallucination Detection

```python
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer, util
import torch


class HallucinationDetector:
    def __init__(self, model_name="meta-llama/Llama-2-7b-chat-hf"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="auto"
        )
        self.sim_model = SentenceTransformer("all-MiniLM-L6-v2")

    def generate_response(self, prompt, max_new_tokens=512, temperature=0.7):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
            )
        return self.tokenizer.decode(output[0], skip_special_tokens=True)

    def split_into_sentences(self, text):
        """Simple sentence splitter — use spaCy for production."""
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]

    def selfcheck_consistency(self, prompt, main_response, num_samples=5):
        """SelfCheckGPT-style consistency scoring."""
        sentences = self.split_into_sentences(main_response)
        if not sentences:
            return []

        # Generate additional samples
        samples = [
            self.generate_response(prompt, temperature=0.9)
            for _ in range(num_samples)
        ]

        # Encode sentences and samples
        sent_embs = self.sim_model.encode(sentences, convert_to_tensor=True)
        sample_embs = [
            self.sim_model.encode(self.split_into_sentences(s), convert_to_tensor=True)
            for s in samples
        ]

        # Score each sentence
        scores = []
        for i, sent_emb in enumerate(sent_embs):
            agreements = 0
            for sample_emb in sample_embs:
                if len(sample_emb) == 0:
                    continue
                # Check if any sentence in the sample is similar
                cos_scores = util.cos_sim(sent_emb, sample_emb)[0]
                if cos_scores.max() > 0.7:  # similarity threshold
                    agreements += 1
            scores.append(agreements / num_samples)

        return list(zip(sentences, scores))

    def token_entropy_check(self, prompt, threshold=2.0):
        """Flag high-entropy generation positions."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0]  # (seq_len, vocab_size)

        probs = torch.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)

        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        flagged = [
            (tok, ent.item())
            for tok, ent in zip(tokens, entropy)
            if ent.item() > threshold
        ]
        return flagged


# Usage
detector = HallucinationDetector()
prompt = "Explain the history of the city of Atlantis."
main_response = detector.generate_response(prompt)
results = detector.selfcheck_consistency(prompt, main_response, num_samples=3)

for sentence, score in results:
    status = "SUPPORTED" if score >= 0.6 else "POSSIBLE HALLUCINATION"
    print(f"[{status}] (consistency={score:.2f}) {sentence}")
```

### NLI-Based Claim Verification

```python
from transformers import pipeline


class NLIVerifier:
    def __init__(self):
        self.nli = pipeline(
            "text-classification",
            model="cross-encoder/nli-deberta-v3-large",
            top_k=None,
        )

    def verify_claim(self, evidence: str, claim: str) -> dict:
        result = self.nli(f"{evidence} [SEP] {claim}")
        scores = {r["label"].lower(): r["score"] for r in result[0]}
        return {
            "entailment": scores.get("entailment", 0),
            "contradiction": scores.get("contradiction", 0),
            "neutral": scores.get("neutral", 0),
            "verdict": (
                "supported" if scores.get("entailment", 0) > 0.7
                else "hallucinated" if scores.get("contradiction", 0) > 0.7
                else "uncertain"
            ),
        }

    def verify_response(self, evidence: str, claims: list[str]) -> list[dict]:
        return [
            {"claim": claim, **self.verify_claim(evidence, claim)}
            for claim in claims
        ]


# Usage
verifier = NLIVerifier()
evidence = "Python was created by Guido van Rossum and first released in 1991."
claims = [
    "Python was created by Guido van Rossum.",
    "Python was first released in 2005.",
    "Python is a programming language.",
]
results = verifier.verify_response(evidence, claims)
for r in results:
    print(f"[{r['verdict'].upper()}] {r['claim']}")
```

## Interview Angle

**What interviewers ask:**
- "How would you detect hallucinations in a production LLM system?" — They want you to describe a layered approach, not a single technique. Mention retrieval-based verification, self-consistency, and uncertainty as complementary methods.
- "What's the difference between intrinsic and extrinsic hallucination detection?" — Intrinsic checks internal model signals (entropy, attention). Extrinsic checks against external knowledge (retrieval, knowledge graphs).
- "How do you evaluate a hallucination detector?" — Precision/recall on labeled hallucination datasets, but also downstream impact: does filtering hallucinations improve user trust without over-rejecting correct outputs?

**What they look for:**
- Understanding that hallucination is a spectrum (minor inaccuracy vs. complete fabrication)
- Knowledge of trade-offs: self-consistency needs multiple samples (latency cost), retrieval needs a good knowledge base (coverage gaps), uncertainty is model-specific
- Practical awareness: you can't eliminate hallucinations entirely, only reduce and detect them

## Common Follow-Up Questions

1. **How does temperature affect hallucination rates?**

   Higher temperature increases diversity but also hallucination risk. Lower temperature makes outputs more deterministic and factually safer but can cause repetitive or bland responses. There's no universal sweet spot.
2. **Can chain-of-thought prompting reduce hallucinations?**

   Partially. CoT forces the model to show its reasoning, which can expose contradictions and improve factual accuracy. But it can also produce more elaborate hallucinations that are harder to detect.
3. **What's the relationship between model size and hallucination?**

   Larger models generally hallucinate less on common knowledge but can hallucinate more confidently on obscure topics. They're better at generating plausible-sounding but wrong answers.
4. **How do you handle hallucinations in RAG systems?**

   Verify that generated claims are actually supported by retrieved documents. The retrieval step provides grounding, but the model can still hallucinate by ignoring or misinterpreting retrieved context.

## Common Mistakes & Misconceptions

- **Treating hallucination as binary**: Hallucination exists on a spectrum — from minor factual drift to complete fabrication. Detection thresholds should reflect severity.
- **Over-relying on self-consistency**: A model can consistently reproduce wrong information if that misinformation was prevalent in training data. Consistency measures confidence, not truth.
- **Ignoring the hallucination-evaluation paradox**: Using an LLM to evaluate LLM hallucinations is circular. The evaluator model can hallucinate too. Ground evaluations in external, verifiable sources whenever possible.
- **Confusing hallucination with creativity**: In creative tasks, generating novel content is desirable. Hallucination detection should be scoped to factual claims, not applied uniformly across all outputs.
- **Assuming retrieval eliminates hallucination**: RAG reduces but doesn't eliminate hallucinations. The model can still generate claims not in the retrieved context or misinterpret the context.

## Connections

- **[RAG Fundamentals](../rag/rag-fundamentals.md)**: Retrieval-Augmented Generation is the primary architectural approach to reducing hallucinations by grounding outputs in retrieved evidence.
- **[Content Filtering](content-filtering.md)**: Complementary safety layer — hallucination detection catches factual errors, content filtering catches harmful content.
- **[LLM Evaluation Frameworks](../evaluation/llm-evaluation-frameworks.md)**: Hallucination metrics (faithfulness, factual accuracy) are key components of systematic LLM evaluation.
- **[Alignment Techniques](alignment-techniques.md)**: RLHF and constitutional AI can reduce hallucination rates by training models to prefer honest responses.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the maximum likelihood training objective inherently produce hallucinations rather than treating them as implementation bugs?", "options": ["The objective includes an explicit hallucination term that can be removed", "The objective rewards fluency and statistical plausibility, not factual accuracy — the model has no mechanism to distinguish true from plausible-sounding sequences", "Hallucinations are caused by insufficient training data and can be eliminated with more data", "The objective only causes hallucinations in smaller models due to capacity constraints"], "correct": 1, "explanation": "Language models are trained to maximize the probability of the next token given context. This rewards producing statistically plausible sequences, not factually correct ones. The model learns patterns from training data that blend facts with plausible fabrications — it has no internal truth-verification mechanism. Hallucination is therefore an inherent property of the training objective, not a fixable bug."}, {"question": "What is the key advantage of semantic entropy over token-level entropy for hallucination detection?", "options": ["Semantic entropy is faster to compute than token-level entropy", "Semantic entropy groups semantically equivalent generations into meaning-level clusters, so different phrasings of the same fact do not artificially inflate uncertainty", "Semantic entropy works on all model architectures while token-level entropy only works on transformers", "Semantic entropy can detect hallucinations in real-time without generating multiple samples"], "correct": 1, "explanation": "Token-level entropy can be misleading because the same fact can be expressed with different token sequences that have different probabilities, creating artificial uncertainty. Semantic entropy addresses this by clustering generations by meaning first, then computing entropy over meaning distributions. This gives a more accurate signal of whether the model is uncertain about the underlying fact versus just the phrasing."}, {"question": "Why is self-consistency checking (SelfCheckGPT) insufficient as a sole hallucination detection method?", "options": ["It requires too many GPU resources to be practical", "It only works on factual claims and cannot detect logical errors", "A model can consistently reproduce misinformation that was prevalent in its training data, making consistency a measure of confidence, not truth", "It introduces too much latency for production use"], "correct": 1, "explanation": "Self-consistency checks whether the model produces the same answer across multiple samples. However, if a false claim was prevalent in the training data (e.g., a common misconception), the model will consistently reproduce it with high agreement. Consistency measures the model&#39;s confidence in its learned patterns, not whether those patterns reflect ground truth. External verification against trusted sources is still needed."}, {"question": "In a RAG-based system, why might the model still hallucinate even when relevant documents are successfully retrieved?", "options": ["Retrieved documents are always irrelevant to the query", "The model can generate claims not present in the retrieved context or misinterpret the context because generation is still driven by learned patterns, not strictly grounded in the evidence", "RAG systems do not actually reduce hallucination rates", "The retrieval step introduces noise that increases hallucination"], "correct": 1, "explanation": "RAG provides grounding evidence, but the autoregressive generation process can still produce claims that go beyond or contradict the retrieved context. The model may blend retrieved information with learned patterns, fill gaps with plausible-sounding details, or misinterpret ambiguous passages. Retrieval reduces hallucination risk but does not eliminate it — claim-level verification against the retrieved evidence is still necessary."}, {"question": "What is the hallucination-evaluation paradox, and how should it be addressed in practice?", "options": ["It is impossible to evaluate hallucination detectors at all", "Using an LLM to evaluate LLM hallucinations is circular because the evaluator model can hallucinate too — evaluations should be grounded in external, verifiable sources and human judgment", "The paradox only applies to open-source models, not proprietary ones", "It means hallucination detection metrics are always unreliable and should be ignored"], "correct": 1, "explanation": "When you use an LLM to judge whether another LLM is hallucinating, the judge model is subject to the same failure modes — it can hallucinate during evaluation, creating circular reasoning. To address this, ground evaluations in external knowledge bases, fact-check against verified databases, use human annotators for labeled datasets, and employ NLI models trained on factual entailment rather than relying on generative LLMs as evaluators."}]'></div>
<div class="flashcard-deck" data-deck-id="hallucination-detection" data-cards='[{"front": "Why does the maximum likelihood training objective inherently produce hallucinations?", "back": "The objective rewards fluency and statistical plausibility, not factual accuracy. The model learns patterns from training data that blend facts with plausible fabrications \u2014 it has no truth-verification mechanism."}, {"front": "What is the key advantage of semantic entropy over token-level entropy?", "back": "Semantic entropy groups semantically equivalent generations into meaning-level clusters, so different phrasings of the same fact do not artificially inflate uncertainty."}, {"front": "What are the three main categories of hallucination detection?", "back": "Knowledge-based verification (checking against external sources), self-consistency checks (cross-examining the model's own outputs), and uncertainty quantification (flagging low-confidence generations)."}, {"front": "What is the main limitation of self-consistency methods for hallucination detection?", "back": "A model can consistently reproduce wrong information if that misinformation was prevalent in training data. Consistency measures confidence, not truth."}, {"front": "How does temperature affect hallucination rates?", "back": "Higher temperature increases diversity but also hallucination risk. Lower temperature makes outputs more deterministic and factually safer but can cause repetitive responses."}, {"front": "What is the hallucination-evaluation paradox?", "back": "Using an LLM to evaluate LLM hallucinations is circular \u2014 the evaluator model can hallucinate too. Ground evaluations in external, verifiable sources whenever possible."}]'></div>


