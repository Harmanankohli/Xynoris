---
title: "Design a Long Context Document Analysis System"
tags:
  - genai
  - system-design
  - long-context
  - legal-tech
  - kv-cache
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Design a Long Context Document Analysis System

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Attention Engineering](../../genai/inference-optimization/attention-engineering.md)
    - [Long Context Engineering](../../genai/inference-optimization/long-context-engineering.md)
    - [KV Cache Optimization](../../genai/inference-optimization/kv-cache-optimization.md)
    - [Prefix Caching](../../genai/inference-optimization/prefix-caching.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A long-context document analysis system lets you ask "what are the termination clauses in this 500-page contract?" without reading it yourself. The model reads the whole document in its context window, but processing 500,000 tokens costs real money and takes time. The engineering challenge is caching the document's representation so subsequent questions on the same contract are fast and cheap, and highlighting exactly which passage in the contract contains the answer so a lawyer can verify it.

## Problem Statement

> **Interviewer prompt:** Design a legal document analysis system that processes 500K-token contracts. Lawyers upload contracts and ask questions about specific clauses, obligations, dates, and parties. The system must index the full contract, support ad-hoc queries with <3 second latency, highlight relevant passages, and track version diffs across contract revisions. It handles 1,000 concurrent users and 10M+ documents in storage.

## TL;DR

This is a long-context RAG system with a twist: instead of chunking, we use long-context models (128K–1M window) with aggressive KV cache optimization and prefix caching for repeated legal clause patterns. The key design decisions revolve around the chunking-vs-long-context trade-off, attention strategy selection, and cost management at scale.

## Clarifying Questions to Ask

- **Contract length distribution**: Is 500K tokens the max or typical? If typical, we need 1M+ context. If max, we can optimize for the median (50–100K tokens for most contracts).
- **Query types**: Are these free-form questions or structured queries (e.g., "Find all termination clauses")? Structured queries benefit from pre-extraction.
- **Accuracy requirements**: Is the system used for discovery (high recall needed) or for negotiation support (high precision)? Legal use demands near-perfect citation.
- **Chunking tolerance**: Can we split documents, or must the model see the full context? Cross-clause reasoning (e.g., "Does the termination clause in Section 12 conflict with the indemnification in Section 8?") requires full-document context.
- **Document formats**: PDF, scanned images, DOCX? We need OCR for scanned documents and structured extraction for native digital formats.

## High-Level Architecture

```mermaid
graph TD
    A[Lawyer Uploads Contract] --> B[Document Ingestion Pipeline]
    B --> C{Format Detector}
    C -->|PDF/DOCX| D[Text Extractor]
    C -->|Scanned| E[OCR Engine<br/>Tesseract / Azure]
    D --> F[Structure Parser<br/>Section / Clause Tree]
    E --> F
    F --> G[Chunking Strategy<br/>Selector]
    G --> H[Long Context Index<br/>Full Document + KV Cache]
    G --> I[Chunk Index<br/>Semantic + Hybrid]
    H --> J[Long Context Model<br/>128K–1M Context]
    I --> K[Retrieval Augmented<br/>Generator]
    J --> L[Answer + Citations]
    K --> L
    L --> M[Lawyer Review UI]

    N[Prefix Cache<br/>Repeated Clauses] --> J
    O[Version Diff Engine] --> F
    P[Clause Database<br/>Pre-indexed Legal Patterns] --> I

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **long-context document understanding system** with retrieval augmentation as a fallback:

1. **Full-document ingestion**: Parse contracts into structured sections (clauses, definitions, parties, dates).
2. **Query understanding**: Classify the query type (factual extraction, cross-clause reasoning, summarization, diff analysis).
3. **Answer generation**: Use a long-context model (128K–1M tokens) with the full document as context. Fall back to chunked RAG when the document exceeds the model's context window.
4. **Citation generation**: The model must cite specific clause numbers and line ranges.

### Model Architecture

The core is a **decoder-only transformer with extended context**:

- **Base model**: A model with 128K–1M context window (Claude, Gemini 1.5 Pro, or Llama-3.1-405B with YaRN extension).
- **Attention mechanism**: Flash Attention-2 for IO-aware attention computation. Ring attention for distributed attention across GPUs.
- **KV cache optimization**: Multi-query attention (MQA) for reduced cache size. 8-bit KV cache quantization.

### Evaluation Metrics

| Metric | Target |
|--------|--------|
| Answer accuracy (lawyer-verified) | >95% |
| Citation accuracy (correct clause) | >98% |
| Latency (p50) | <3s |
| Latency (p99) | <8s |
| Context window utilization | >80% (avg) |
| Cache hit rate (prefix) | >40% |
| Cost per query | <$0.10 |

## Step 2: Data

### Document Ingestion Pipeline

- **Format detection**: Extract file metadata, detect if native text (DOCX, PDF with text layer) or scanned (no text layer).
- **Text extraction**: PyMuPDF for PDFs, python-docx for DOCX, Tesseract for OCR.
- **Structure parsing**: Use a layout model (LayoutLM or Nougat) to identify section headers, clause numbers, definitions, tables.
- **Metadata extraction**: Contract date, parties, governing law, effective date via regex + NER.

### Clause Pre-indexing

- **Clause database**: Pre-index 10,000+ common legal clause types (termination, indemnification, force majeure, confidentiality) from public SEC filings.
- **Embedding**: Encode each clause type with a legal-domain embedding model (Legal-BERT or CaseLaw-BERT).
- **Purpose**: Enable fast retrieval of similar clauses across contracts for comparison queries.

### Version Diff Data

- **Diff granularity**: Token-level diff between versions, with semantic change classification (minor wording, material obligation change, new clause, removed clause).
- **Training data**: 100K+ contract version pairs labeled with change types.

## Step 3: Model

### Long Context Model

The core design decision: **Chunking vs. Long Context**.

| Approach | Pros | Cons |
|----------|------|------|
| Chunking + RAG | Works with any model, lower cost | Lost-in-the-middle, cross-chunk reasoning fails |
| Full long context | Cross-clause reasoning, accurate citations | High cost, GPU memory limits, slow |
| Hybrid (long context + chunk fallback) | Best of both | Complex routing, two code paths |

**Our choice:** Hybrid with long-context as primary, chunked RAG as fallback.

**Attention strategy selection:**

| Strategy | When to Use | Latency Impact |
|----------|-------------|----------------|
| Full attention (Flash-2) | Document < 128K tokens | O(n²), ~2s for 128K |
| Sparse (sliding window + global) | Document 128K–500K | O(n × w), ~0.5s for 128K |
| Ring attention (distributed) | Document > 500K | O(n² / gpu), 4× A100 for 1M |

### KV Cache Management

KV cache size for a 70B model with 128K tokens:

```text
Cache size = 2 × L × n_kv_h × d_h × seq_len × bytes_per_param
           = 2 × 80 × 8 × 128 × 128K × 2 (FP16)
           ≈ 40 GB per sequence
```

That's larger than the model weights (~140GB for 70B in FP16). At 1,000 concurrent users, we cannot hold all caches in GPU memory.

**Optimizations we apply:**

1. **KV cache offloading**: Offload idle caches to CPU DRAM. Recall to GPU on next query from the same user. Adds ~100ms recall latency but reduces GPU memory pressure by 5–10×.
2. **KV cache quantization**: Store cached K/V in INT8 (4× compression with <1% accuracy loss). INT4 for very long tail.
3. **Prefix caching**: Legal documents share common clauses. Cache KV for the first N tokens of a standard NDA template. Reuse across contracts from the same law firm.
4. **Selective eviction**: Drop KV entries for low-attention tokens (e.g., boilerplate recitals) using attention-score-based eviction (H2O / StreamingLLM).

### Prefix Caching in Detail

```text
Contract A: [Standard NDA Header][Section 1: Definition of Confidential Information][Section 2: Term]
Contract B: [Standard NDA Header][Section 1: Definition of Confidential Information][Section 2: Exclusions]

Shared prefix: "Standard NDA Header + Section 1" → 500 tokens
Cache hit: KV for these 500 tokens is reused for Contract B
Saving: 500 tokens of prefill compute (~40% of total)
```

In practice, law firms use templates. The first 10–30% of most contracts from the same firm is identical. Prefix caching reduces prefill latency by 30–50%.

## Step 4: Serving & Inference

### Request Flow

```text
Lawyer uploads 200K-token contract (50 per hour, bursty)
  → Document ingestion (OCR, structure parse, clause extraction): ~30s (async)
  → Prefill contract into long-context model: stores KV cache
  → Index contract for chunk retrieval (fallback path)

Lawyer asks: "What are all payment obligations in this contract?"
  → Prefix cache lookup: check if similar query on this document exists: ~5ms
  → [Cache hit?] Return cached answer
  → [Cache miss] Route to long-context model:
      TTFT (time to first token): ~800ms (Flash-2, 200K tokens)
      Generation: ~200ms for answer
  → Citation post-processing: verify clause references ~50ms
  → Total: ~1–3s
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Concurrent users | 1,000 |
| Documents stored | 10M+ |
| Avg document size | 80K tokens |
| Max document size | 500K tokens |
| Queries per second | ~50 (bursty, lawyer-paced) |
| KV cache size (GPU) | 40 GB × 1,000 active sessions = unrealistic |
| KV cache size (CPU offload) | 40 GB × 10,000 = 400 GB DRAM |

### Infrastructure

- **GPU serving**: 8× H100 (80GB) for long-context inference. Each H100 handles 2–3 concurrent long-context sessions.
- **CPU offload**: 1TB DRAM (distributed across 4 nodes) for KV cache storage.
- **Index cluster**: 10 nodes with 64GB RAM for vector search (chunk fallback).
- **OCR workers**: 20 CPU nodes for text extraction (async, event-driven).

### Cost Estimation

| Component | Cost | Notes |
|-----------|------|-------|
| GPU inference (8× H100) | ~$25/hr | Reserved instances |
| CPU offload + index | ~$5/hr | Standard compute |
| Storage (10M docs) | ~$2/hr | S3-equivalent object storage |
| OCR pipeline | ~$1/hr | Serverless functions |
| **Total per hour** | **~$33/hr** | |
| **Cost per query** | **~$0.02** | At 50 QPS sustained |

Compare with API-based approach (Claude/Gemini API): $0.01–0.05 per 1K input tokens. For 200K-token query, that's $2–10 per query — uneconomical at scale. Self-hosting is 10–100× cheaper for long-context workloads.

## Step 5: Edge Cases

### Document Exceeds Context Window

If the contract exceeds the model's 1M context limit:

1. **Chunk and route**: Split into chunks that fit. Route each chunk independently.
2. **Hierarchical summarization**: Summarize each chunk, then summarize the summaries. Use the summary tree for cross-chunk reasoning.
3. **Clause-level retrieval**: Use the pre-built clause index to retrieve only relevant sections. Trade off: loses cross-clause context.

### Lost in the Middle

Long-context models exhibit a U-shaped recall curve — information in the middle of the context is retrieved less accurately.

Mitigations:
- **Section-aware prompting**: Structure the prompt as `[Section 1]... [Section 2]...` with clear markers.
- **Position randomization**: During prefill, randomize section order so the model doesn't learn position bias.
- **Re-query with reordering**: If the first answer seems wrong, re-query with sections in a different order.

### Version Diff Queries

Lawyers ask: "What changed between v3 and v4 of this contract?"

- **Token-level diff**: Compute edit distance on the tokenized contracts.
- **Semantic change classification**: Classify each diff span as `minor_wording`, `material_change`, `new_clause`, `removed_clause`, `unchanged`.
- **Diff-aware prompting**: Insert diff annotations inline: `DELETE: [original text] INSERT: [new text]`.
- **KV cache reuse**: Only refill the KV cache for changed sections. Unchanged sections reuse the previous version's cache.

### Hallucination in Legal Context

Hallucination is catastrophic in legal use. Mitigations:

- **Citation verification**: The model must output clause numbers. A citation verifier (separate model) checks if the cited text actually supports the claim.
- **Retrieval-backed generation**: Even with long-context, add retrieved passages as additional evidence.
- **Confidence thresholding**: If answer confidence < 0.9, surface alternative interpretations instead of a single answer.

## Common Mistakes

1. **Ignoring the lost-in-the-middle problem**: Just because a model accepts 500K tokens doesn't mean it uses them all equally. Design for the U-shaped recall curve.
2. **Over-reliance on chunking**: Chunking breaks cross-clause reasoning. If your system chunks, design chunk overlap and cross-chunk attention mechanisms.
3. **No KV cache offloading**: Trying to keep all KV caches in GPU memory limits concurrency to a handful of users. Offload aggressively.
4. **No prefix caching for template documents**: Legal documents are template-based. Prefix caching can reduce latency by 30–50% by reusing KV from shared boilerplate.
5. **Ignoring cost asymmetry**: For long documents, input tokens dominate cost (100× output tokens). Optimize prefill, not generation.
6. **Assuming linear scaling**: Attention is O(n²). Doubling context quadruples compute. Always measure expected latency before promising SLA.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | 500K-token contracts, cross-clause reasoning, clause citation, version diffs |
| 3–7 min | Chunking vs Long Context | Trade-off analysis, hybrid strategy, attention strategy selection |
| 7–11 min | KV Cache Management | Cache sizing, offloading, quantization, selective eviction |
| 11–15 min | Prefix Caching | Template-based contracts, cache reuse patterns, law firm optimization |
| 15–19 min | Serving Architecture | Flash-2, ring attention, CPU offload, scaling estimates |
| 19–23 min | Cost Estimation | Self-hosted vs API, cost per query at scale, GPU utilization |
| 23–27 min | Edge Cases | Document > window, lost-in-the-middle, version diffs, hallucination |
| 27–30 min | Evaluation | Citation accuracy, latency, cache hit rates, lawyer satisfaction |

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Clear understanding of the chunking-vs-long-context trade-off with concrete thresholds
    - Deep knowledge of KV cache internals (sizing, quantization, offloading)
    - Awareness of the lost-in-the-middle phenomenon and mitigations
    - Cost analysis: knows when self-hosting beats API for long-context workloads
    - Practical edge cases: version diffs, template reuse, hallucination in legal
    - Attention strategy selection based on document size and latency requirements

**Common question phrasings:**

- "Design a system that processes 500K-token legal documents."
- "How do you manage the KV cache for 1,000 concurrent long-context users?"
- "When would you use chunking vs long-context models?"
- "How does prefix caching help with legal documents?"
- "Estimate the cost of this system at scale."

## Connections

- **Prerequisite:** [Attention Engineering](../../genai/inference-optimization/attention-engineering.md) — attention strategy selection for long contexts
- **Related:** [Long Context Engineering](../../genai/inference-optimization/long-context-engineering.md) — extending context windows
- **Related:** [KV Cache Optimization](../../genai/inference-optimization/kv-cache-optimization.md) — cache management techniques
- **Related:** [Prefix Caching](../../genai/inference-optimization/prefix-caching.md) — cache reuse for shared prefixes
- **Next:** [Serving and Inference](../framework/serving-and-inference.md) — production deployment

## Knowledge Check

<div class="quiz" data-questions='[{"question": "For a 70B model with 80 layers, 8 KV heads, d_k=128, and 128K context, approximately how much GPU memory does the KV cache consume per sequence?", "options": ["4 GB", "10 GB", "40 GB", "100 GB"], "correct": 2, "explanation": "Cache size = 2 x L x n_kv_h x d_h x seq_len x bytes = 2 x 80 x 8 x 128 x 128K x 2 = 40 GB. This exceeds the model weights and is the key bottleneck for long-context serving."}, {"question": "Why is prefix caching particularly effective for legal document analysis?", "options": ["Legal documents are always shorter than 10K tokens", "Legal documents from the same law firm share 10-30% boilerplate prefix text, enabling KV cache reuse", "Prefix caching only works with Flash Attention", "Legal documents use unique vocabulary that benefits from prefix caching"], "correct": 1, "explanation": "Law firms use templates. The first 10-30% of contracts from the same firm (NDA headers, definitions, boilerplate) is often identical across documents. Prefix caching stores the KV for this shared prefix, so new documents reuse the cached computation, reducing prefill latency by 30-50%."}, {"question": "What is the lost-in-the-middle problem in long-context models?", "options": ["Models lose track of the middle of their output generation", "Models exhibit a U-shaped recall curve where information in the middle of the context is retrieved less accurately than information at the beginning or end", "The middle layers of the transformer consume the most memory", "Long documents are often truncated in the middle during tokenization"], "correct": 1, "explanation": "Long-context models show a U-shaped accuracy pattern: information at the start and end of the context is retrieved accurately, but accuracy drops significantly for information in the middle 40-60%. This is a known limitation that requires mitigations like section-aware prompting and position randomization."}, {"question": "In the hybrid chunking-vs-long-context strategy, when should you fall back to chunked RAG?", "options": ["Always use chunked RAG to save costs", "When the document exceeds the model&#39;s context window or when latency requirements can&#39;t be met with full context", "Never use chunked RAG for legal documents", "Only for scanned documents"], "correct": 1, "explanation": "The hybrid approach uses full long-context as primary for documents within the context window. Chunked RAG is the fallback when the document exceeds the window (500K+ tokens) or when cost/latency constraints make full-context inference impractical for the specific query."}, {"question": "Why might self-hosting a long-context model be more economical than using an API for this workload?", "options": ["Self-hosting is always cheaper than APIs", "At scale, API costs for long input tokens ($2-10 per 200K-token query) far exceed the amortized GPU cost per query (~$0.02 with self-hosting)", "APIs don&#39;t support long context", "Self-hosting eliminates the need for GPU hardware"], "correct": 1, "explanation": "For long-context workloads, input tokens dominate. API pricing is linear in input token count, making a 200K-token query cost $2-10. Self-hosted inference amortizes GPU cost across many queries, achieving ~$0.02 per query at 50 QPS — a 100x cost reduction."}]' />

<div class="flashcard-deck" data-deck-id="long-context-system" data-cards='[{"front": "For a 70B model with 128K context, approximately how much GPU memory does the KV cache consume per sequence?", "back": "Approximately 40 GB per sequence (2 x 80 layers x 8 KV heads x 128 d_k x 128K tokens x 2 bytes). This exceeds the model weights and is the key bottleneck for long-context serving."}, {"front": "Why is prefix caching particularly effective for legal document analysis?", "back": "Law firms use templates. The first 10-30% of contracts from the same firm (NDA headers, definitions, boilerplate) is often identical, enabling KV cache reuse that reduces prefill latency by 30-50%."}, {"front": "What is the lost-in-the-middle problem in long-context models?", "back": "Models exhibit a U-shaped recall curve: information at the start and end of the context is retrieved accurately, but accuracy drops significantly for information in the middle 40-60%."}, {"front": "What KV cache optimization techniques are used to handle 1,000 concurrent users?", "back": "KV cache offloading to CPU DRAM, INT8 quantization for 4x compression with <1% accuracy loss, prefix caching for shared boilerplate, and selective eviction of low-attention tokens."}, {"front": "When does self-hosted long-context inference beat API-based approaches?", "back": "For 200K-token queries, API costs $2-10 per query while self-hosted costs ~$0.02. Self-hosting is 10-100x cheaper for long-context workloads at scale."}, {"front": "How does the system handle documents that exceed the model's context window?", "back": "Three strategies: chunk and route each chunk independently, hierarchical summarization (summarize chunks then summaries), or clause-level retrieval using the pre-built clause index."}]'></div>


## Sources

- [Long Context Engineering](../../genai/inference-optimization/long-context-engineering.md)
- [KV Cache Optimization](../../genai/inference-optimization/kv-cache-optimization.md)
- [Prefix Caching](../../genai/inference-optimization/prefix-caching.md)
- [Lost in the Middle: How Language Models Use Long Contexts (Liu et al., 2023)](https://arxiv.org/abs/2307.03172)
- [Ring Attention with Blockwise Transformers (Liu et al., 2023)](https://arxiv.org/abs/2310.01801)
- [H2O: Heavy-Hitter Oracle for Efficient Generative Inference (Zhang et al., 2023)](https://arxiv.org/abs/2306.14048)
