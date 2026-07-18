---
title: "45-Min Walkthrough: RAG Knowledge Assistant"
tags:
  - ml-system-design
  - mock-interviews
  - rag
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# 45-Min Walkthrough: RAG Knowledge Assistant

This timed, minute-by-minute script simulates a real 45-minute ML system design interview for a Retrieval-Augmented Generation (RAG) knowledge assistant at an enterprise.

???+ eli5 "🧸 Explain Like I'm 5"
    This walkthrough demonstrates a 45-minute RAG system design interview from start to finish. RAG questions are now common at companies building enterprise AI products, and the challenge is navigating retrieval quality, access control, latency, and hallucination mitigation all within the interview time box — this script shows exactly how to prioritize and structure those decisions.

## Scenario

> **Company**: A large enterprise with 10M+ internal documents (Confluence wikis, Google Docs, PDFs, emails, Slack threads, code documentation). Employees spend hours searching for answers across fragmented knowledge silos.
> **Ask**: Design a RAG-based knowledge assistant that answers employee questions grounded in company documents, with source citations and access control.
> **Constraints**: Must handle multi-hop reasoning, stay current with document updates, enforce document-level access control, and minimize hallucination. Latency target: first token < 2s, full response < 10s.

---

## Format Overview

| Phase | Time | Focus |
|-------|------|-------|
| Clarification | 0–5 min | Document types, access control, query complexity, hallucination tolerance |
| Metrics | 5–10 min | Retrieval quality, generation quality, user satisfaction |
| Data & Indexing | 10–18 min | Document processing, chunking, embeddings, vector DB |
| Retrieval | 18–25 min | Hybrid search, re-ranking, multi-hop reasoning |
| Generation | 25–33 min | LLM selection, prompt engineering, grounding, hallucination mitigation |
| Serving | 33–40 min | Architecture, caching, streaming, cost optimization |
| Evaluation | 40–45 min | Automated eval, human eval, monitoring |

---

## Minute-by-Minute Script

### Phase 1: Problem Clarification (Minutes 0–5)

**Interviewer Prompt**:

> "Design a RAG-based knowledge assistant for our enterprise. Employees ask questions and get answers grounded in our 10M+ internal documents, with source citations."

**Good Candidate Response**:

Before I design this, I need to clarify several dimensions:

1. **Document types**: You mentioned 10M documents — what formats? Confluence, Google Docs, PDFs, emails, Slack? Each has different parsing challenges (tables in PDFs, threads in Slack, nested pages in Confluence).

2. **Access control**: Not all employees can see all documents. Do we need document-level access control enforced at retrieval time? Or is it coarser (department-level)?

3. **Query complexity**: Are we handling simple factual lookups ("What's our vacation policy?") or multi-hop reasoning ("Compare our Q3 revenue targets across all product lines and identify which ones are at risk")?

4. **Update frequency**: How often do documents change? Do answers need to reflect edits within minutes, or is daily re-indexing acceptable?

5. **Hallucination tolerance**: How critical is factual accuracy? Can the model say "I'm not sure" when it can't find a good answer, or must it always provide something?

6. **Multi-language**: Is the knowledge base in one language or multiple?

7. **Scale**: How many concurrent users? What's the expected QPS for the assistant?

8. **Integration**: Should this be a standalone app, a Slack bot, integrated into the internal search portal, or all of the above?

**Average Candidate Response**:

We'd embed all the documents into a vector database, then when a user asks a question, we'd find the most similar documents and pass them to an LLM to generate an answer.

**What's Wrong**: Doesn't ask about access control, document types, query complexity, or hallucination handling. Treats RAG as a simple pipeline without production concerns.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "Access control is document-level. ~30% of docs are restricted." | This means we must filter by permissions at retrieval time, not just at display time. We need to store ACL metadata alongside embeddings and filter before returning results to the LLM. Leaking a restricted document in the context is a security violation. |
| "Multi-hop questions are common — e.g., 'What did the VP of Engineering say about the Q4 roadmap in last week's all-hands?'" | Multi-hop requires iterative retrieval: first retrieve the all-hands document, then retrieve the VP's section, then retrieve Q4 roadmap details. This is more complex than single-shot retrieval. |
| "We absolutely cannot hallucinate. Wrong answers are worse than no answer." | This means we need strong grounding mechanisms — the model should only answer based on retrieved context, and should refuse to answer when context is insufficient. Confidence scoring and faithfulness checks are critical. |

---

### Phase 2: Metrics (Minutes 5–10)

**Interviewer Prompt**:

> "Good questions. Assume document-level ACL, multi-hop queries, daily re-indexing is fine, hallucination is unacceptable, single language, 1000 concurrent users. How would you evaluate this system?"

**Good Candidate Response**:

RAG evaluation requires metrics at two levels — retrieval quality and generation quality — because failures at each stage are different.

**Retrieval Metrics**:

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **Recall@10** | Do the top 10 retrieved chunks contain the answer? | > 0.90 |
| **MRR** | How early is the first relevant chunk? | > 0.70 |
| **nDCG@10** | Ranking quality of retrieved chunks | > 0.80 |
| **Context Precision** | Of retrieved chunks, how many are relevant? | > 0.70 |

**Generation Metrics (RAGAS Framework)**:

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **Faithfulness** | Is the answer grounded in retrieved context? | > 0.95 |
| **Answer Relevance** | Does the answer address the question? | > 0.85 |
| **Context Relevance** | Is the retrieved context relevant to the question? | > 0.75 |
| **Hallucination Rate** | % of answers with claims not in the context | < 2% |

**User Experience Metrics**:

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **Thumbs Up/Down Rate** | User satisfaction | > 80% positive |
| **Task Completion Rate** | Did the user find what they needed? | > 70% |
| **Time-to-Answer** | How long until the user gets a useful response | < 10s |
| **Source Click-Through** | Do users verify citations? | Track, don't optimize |
| **Refusal Rate** | % of queries where the system says "I don't know" | 5-15% (too low = hallucinating, too high = not useful) |

**Key Insight**: The refusal rate is a critical signal. A system that never says "I don't know" is hallucinating. A system that says it too often isn't useful. The sweet spot depends on the domain — for a knowledge assistant, 5-15% refusal is healthy.

**Average Candidate Response**:

We'd measure accuracy — whether the answer is correct. We could also look at user ratings (thumbs up/down) and response time.

**What's Wrong**: "Accuracy" is undefined for generative systems. Doesn't decompose into retrieval vs generation metrics. Doesn't discuss faithfulness or hallucination rate.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you automatically measure faithfulness?" | Two approaches: (1) NLI-based: check if each claim in the answer is entailed by the retrieved context using a natural language inference model. (2) LLM-as-judge: use a separate LLM to evaluate whether each claim is supported by the context. Option 2 is more expensive but more accurate. |
| "How do you build a human evaluation pipeline?" | Sample 100 queries/week. Have domain experts rate each answer on: (1) correctness, (2) completeness, (3) faithfulness to source, (4) citation accuracy. Use these to calibrate automated metrics and catch regressions. |
| "What about multi-hop evaluation?" | Create a test set of multi-hop questions with known ground-truth answers. Evaluate whether the system can: (1) retrieve all necessary documents, (2) reason across them, (3) produce a complete answer with all citations. |

---

### Phase 3: Data & Indexing (Minutes 10–18)

**Interviewer Prompt**:

> "Good metrics. Now let's talk about how you'd process and index the 10M documents."

**Good Candidate Response**:

**Document Processing Pipeline**:

```text
Source Systems (Confluence, Drive, Slack, Email, Code Docs)
  → Connectors (crawl/API)
  → Document Parser
    → PDF: PyMuPDF / Unstructured.io
    → HTML/Confluence: BeautifulSoup + custom parser
    → Slack: thread reconstruction
    → Email: MIME parsing + thread flattening
    → Code: AST-based parsing
  → Metadata Extractor
    → title, author, date, department, access_control_list
  → Chunker
  → Embedding Model
  → Vector Database + Metadata Store
```

**Chunking Strategy — The Most Important Decision**:

| Strategy | How It Works | Tradeoffs |
|----------|-------------|-----------|
| **Fixed-size** | Split every 512 tokens with 50-token overlap | Simple, but breaks context mid-sentence |
| **Semantic** | Split at paragraph/section boundaries | Preserves meaning, but variable chunk sizes |
| **Recursive** | Split by headers → sections → paragraphs → sentences | Hierarchical, respects document structure |
| **Document-aware** | Custom rules per document type (table rows, FAQ pairs, code functions) | Best quality, highest engineering effort |

**My choice**: Recursive chunking with document-type-specific overrides.
- Documents: split by H2 headers first, then by H3, then by paragraphs. Each chunk = 1 chunk + metadata (source, section path, access control).
- Target chunk size: 512 tokens (balances context richness with retrieval precision).
- Overlap: 50 tokens between adjacent chunks (maintains context continuity).
- Special handling: tables kept intact, code blocks kept intact, FAQ pairs as single chunks.

**Chunk Metadata**:
```json
{
  "chunk_id": "uuid",
  "source_id": "confluence:page:12345",
  "source_type": "confluence",
  "title": "Q4 Engineering Roadmap",
  "section_path": "Engineering > Planning > Q4 2025",
  "author": "jane@company.com",
  "last_updated": "2025-09-15",
  "access_control": ["engineering", "product"],
  "chunk_index": 3,
  "total_chunks": 12
}
```

**Embedding Model Selection**:

| Model | Dimensions | Tradeoffs |
|-------|-----------|-----------|
| `text-embedding-3-large` (OpenAI) | 3072 | High quality, API cost, data leaves network |
| `gte-large` (Alibaba) | 1024 | Good quality, open-source, self-hosted |
| `e5-large-v2` (Microsoft) | 1024 | Strong retrieval, open-source |
| **Fine-tuned domain model** | 768 | Best quality on internal data, requires training data |

**My choice**: Start with `text-embedding-3-large` for quality, then fine-tune a smaller model on internal query-document pairs for cost optimization. Fine-tuning on domain data typically improves retrieval by 5-15%.

**Vector Database**:

| Option | Tradeoffs |
|--------|-----------|
| **Pinecone** | Managed, easy, but data leaves your VPC |
| **Weaviate** | Open-source, hybrid search, self-hosted |
| **Milvus** | Open-source, high performance, GPU-accelerated |
| **pgvector** | PostgreSQL extension, simple, limited scale |

**My choice**: Weaviate or Milvus (self-hosted) because we need:
1. Vector + keyword hybrid search (not just vector)
2. Metadata filtering (access control)
3. Self-hosting for data security (internal documents)
4. Scale to 10M+ chunks

**Average Candidate Response**:

We'd split documents into chunks of 500 tokens, embed them with an embedding model, and store them in Pinecone. When a user asks a question, we embed the query and find the most similar chunks.

**What's Wrong**: Naive fixed-size chunking. No discussion of metadata, access control, or chunking strategy. Uses Pinecone (data leaves the network) for internal documents.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you enforce access control at retrieval time?" | Store ACL as metadata on each chunk. At query time, get the user's permissions from the identity provider, then filter the vector search to only return chunks where the user has access. This is a pre-filter in the vector DB query, not a post-filter. |
| "How do you handle document updates?" | Incremental indexing: when a document changes, re-chunk and re-embed only that document. Use a document hash to detect changes. For deleted documents, remove all associated chunks. Run a daily reconciliation job to catch any drift. |
| "What about tables and structured data?" | Tables are challenging because semantic meaning depends on row/column context. Options: (1) serialize table rows as natural language, (2) use a table-specific embedding model, (3) keep table as a single chunk with surrounding context. I'd use option 3 for small tables and option 1 for large tables. |

---

### Phase 4: Retrieval Strategy (Minutes 18–25)

**Interviewer Prompt**:

> "Good indexing design. How would you retrieve the right chunks for a given query?"

**Good Candidate Response**:

Naive top-K vector search isn't enough. I'd use a multi-stage retrieval pipeline.

**Stage 1: Query Understanding**:
```text
User Query: "What did the VP of Engineering say about Q4 roadmap?"
  → Query Classification: multi-hop, factual
  → Query Decomposition:
      Sub-query 1: "VP of Engineering" → person lookup
      Sub-query 2: "Q4 roadmap" → topic lookup
      Sub-query 3: Combine: documents by VP of Engineering about Q4 roadmap
  → Query Expansion: add synonyms ("engineering plan", "Q4 goals", "tech strategy")
```

**Stage 2: Hybrid Retrieval**:

| Method | What It Catches | Implementation |
|--------|----------------|----------------|
| **BM25** | Exact keyword matches ("Q4 roadmap") | Elasticsearch with same chunks |
| **Semantic Search** | Conceptual matches ("quarterly engineering plan") | Vector ANN search |
| **Metadata Filter** | Access control, recency, source type | Pre-filter on vector DB |

**Merge**: Reciprocal Rank Fusion (RRF)
```text
RRF_score(d) = Σ 1 / (k + rank_i(d))   for each retrieval path i
k = 60 (standard smoothing parameter)
```

**Why hybrid?** BM25 catches exact matches (important for technical terms, names, acronyms). Semantic search catches conceptual matches (important for natural language queries). Neither alone is sufficient.

**Stage 3: Re-ranking**:

Use a **cross-encoder** to re-rank the top 50 retrieved chunks:

```python
# Cross-encoder scoring
scores = cross_encoder.rank(
    query="What did the VP of Engineering say about Q4 roadmap?",
    documents=top_50_chunks,
    top_k=10
)
```

Cross-encoders are more accurate than bi-encoders because they see the full query-document interaction, not just pre-computed embeddings. They're too slow for all 10M chunks but fine for 50.

**Stage 4: Context Assembly**:

From the top 10 re-ranked chunks, assemble the context for the LLM:
- Deduplicate chunks from the same source
- Order by relevance (most relevant first)
- Include metadata (source, section, date) as inline citations
- Respect token budget (max ~8K tokens of context for the LLM)

**Multi-hop Reasoning**:

For complex queries that require information from multiple documents:

```text
Approach: Iterative Retrieval
  Round 1: Retrieve initial set based on full query
  Round 2: Identify gaps → generate sub-queries → retrieve additional context
  Round 3: If needed, retrieve again based on intermediate reasoning
  
Stop when: context is sufficient OR max 3 rounds reached
```

This is more expensive but necessary for queries like "Compare Q3 targets vs actuals across product lines."

**Average Candidate Response**:

We'd embed the query and do a cosine similarity search against the vector database to find the top 10 most similar chunks. We'd pass those to the LLM.

**What's Wrong**: Only vector search (no hybrid). No re-ranking. No multi-hop reasoning. No query understanding or decomposition.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you handle queries where retrieval fails?" | Confidence scoring: if the top retrieved chunks have low similarity scores (< threshold), the system should refuse to answer rather than hallucinate. Also implement a "suggest documents" feature — show the user what was retrieved so they can refine their query. |
| "Why not just use a larger context window?" | Three problems: (1) cost — more tokens = more API cost, (2) "lost in the middle" — LLMs attend less to middle content, (3) relevance dilution — more context means more noise. Retrieval + re-ranking gives cleaner, more focused context. |
| "How do you handle access control during retrieval?" | Pre-filter: the vector DB query includes a metadata filter for the user's permissions. This means restricted chunks are never returned, even in the top-K results. Post-filtering is a security risk because the embedding index might leak information. |

---

### Phase 5: Generation (Minutes 25–33)

**Interviewer Prompt**:

> "Good retrieval pipeline. Now let's talk about the LLM generation step."

**Good Candidate Response**:

**LLM Selection**:

| Model | Tradeoffs |
|-------|-----------|
| **GPT-4o** | Best quality, highest cost, API dependency, data leaves network |
| **Claude 3.5 Sonnet** | Strong quality, good at following instructions, API |
| **Llama 3.1 70B** | Good quality, self-hosted, no data leaves network, GPU cost |
| **Mixtral 8x7B** | Good quality, efficient, self-hosted |

**My choice**: Llama 3.1 70B self-hosted for data security (internal documents). Use GPT-4o or Claude for evaluation and as a quality benchmark.

**Prompt Engineering**:

```python
system_prompt = """You are an enterprise knowledge assistant. Your job is to answer 
questions based ONLY on the provided context. 

Rules:
1. ONLY use information from the provided context. Do not use your own knowledge.
2. If the context doesn't contain enough information, say "I don't have enough 
   information to answer this question" and suggest what documents might help.
3. Always cite your sources using [Source: document_name, section] format.
4. If multiple sources provide different perspectives, present all of them.
5. Be concise but complete. Prefer bullet points for multi-part answers."""

user_prompt = f"""Context:
{formatted_context}

Question: {user_query}

Answer based only on the context above. Cite your sources."""
```

**Grounding Techniques**:

| Technique | How It Works |
|-----------|-------------|
| **Strict system prompt** | Instruct the model to ONLY use provided context |
| **Citation enforcement** | Require [Source: ...] citations for every claim |
| **Confidence scoring** | Ask the model to rate its confidence (1-5) |
| **Faithfulness check** | Post-generation verification: is each claim in the context? |

**Hallucination Mitigation** — Layered defense:

```text
Layer 1: Prompt engineering (system prompt instructs no hallucination)
Layer 2: Context-only instruction (don't use parametric knowledge)
Layer 3: Faithfulness verification (post-generation check)
Layer 4: Confidence scoring (refuse if confidence < threshold)
Layer 5: Citation verification (check that cited sources actually contain the claim)
```

**Handling Edge Cases**:

| Case | Response Strategy |
|------|-------------------|
| Context is insufficient | "I don't have enough information. Try searching for: [suggested documents]" |
| Question is ambiguous | "I found information about X and Y. Which one are you asking about?" |
| Contradictory sources | "According to [Source A], X. According to [Source B], Y. These may reflect different time periods." |
| Question requires current info | "My information was last updated on [date]. For the latest, check [source]." |

**Average Candidate Response**:

We'd pass the retrieved chunks to GPT-4 with a prompt like "Answer the question based on the context." The model would generate an answer and we'd return it.

**What's Wrong**: No discussion of grounding, hallucination mitigation, or citation enforcement. No consideration of data security (using GPT-4 for internal documents).

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you verify faithfulness automatically?" | Use a separate LLM call: "For each claim in the following answer, determine if it is supported by the context. Return a list of claims with SUPPORTED/NOT SUPPORTED labels." If any claim is NOT SUPPORTED, flag the answer for review or refuse to return it. |
| "How do you handle the 'lost in the middle' problem?" | LLMs attend more to the beginning and end of the context. Put the most relevant chunks first (from re-ranking) and the second most relevant last. Less relevant chunks go in the middle. Also, keep total context under 8K tokens to minimize the effect. |
| "What about chain-of-thought for complex questions?" | For multi-hop questions, use chain-of-thought: "First, let me identify the relevant information about X. Then, I'll find information about Y. Finally, I'll compare them." This improves reasoning quality and makes the answer more structured. |

---

### Phase 6: Serving (Minutes 33–40)

**Interviewer Prompt**:

> "Good generation design. How would you architect the serving system for 1000 concurrent users?"

**Good Candidate Response**:

**System Architecture**:

```text
User Interface (Slack bot / Web app / API)
  → API Gateway (auth, rate limiting)
  → Query Service
    → Query Understanding (intent, decomposition)
    → Access Control Check (get user permissions)
    → Retrieval Service
      → BM25 Search (Elasticsearch)  ─┐
      → Vector Search (Weaviate)      ├→ RRF Merge
      → Metadata Filter (ACL)        ─┘
      → Re-ranking (Cross-encoder)
      → Context Assembly
    → LLM Service
      → Prompt Assembly
      → LLM Inference (streaming)
      → Faithfulness Check (async)
    → Response
      → Stream tokens to user
      → Attach source citations
      → Log for evaluation
```

**Caching Strategy**:

| Cache Layer | What | Hit Rate | TTL |
|-------------|------|----------|-----|
| **Query cache** | Full response for exact-match queries | ~20% | 1 hour |
| **Embedding cache** | Query embeddings | ~40% | 24 hours |
| **Retrieval cache** | Top-K chunks for similar queries | ~30% | 30 min |
| **Document chunk cache** | Frequently accessed chunks | ~60% | 1 hour |

**Streaming for Better UX**:
```text
Instead of waiting for the full response:
  → Stream tokens from the LLM as they're generated
  → First token in < 2 seconds
  → Full response in < 10 seconds
  → Citations attached at the end
```

**Cost Optimization**:

| Optimization | Savings |
|-------------|---------|
| Cache common queries | ~20% reduction in LLM calls |
| Smaller model for simple queries | Route factual queries to Llama 8B, complex to 70B |
| Batch embedding computation | Amortize GPU overhead |
| Prompt compression | Reduce context tokens without losing information |

**Model Routing**:
```text
Query Complexity Classifier:
  → Simple factual: Llama 8B (fast, cheap)
  → Complex reasoning: Llama 70B (slower, better)
  → Multi-hop: Llama 70B + iterative retrieval (slowest, best)
```

**Average Candidate Response**:

We'd deploy the LLM behind a REST API. When a user asks a question, we'd retrieve the relevant chunks, put them in a prompt, and call the LLM. We'd cache responses for common questions.

**What's Wrong**: No streaming, no model routing, no detailed caching strategy. Treats serving as just "call the LLM."

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you handle LLM latency for complex queries?" | Three strategies: (1) streaming — show tokens as they're generated, (2) model routing — use a smaller model for simple queries, (3) speculative generation — start generating while still retrieving additional context for multi-hop queries. |
| "How do you control costs at scale?" | Cache aggressively, route to smaller models when possible, compress prompts (remove redundant context), and set per-user rate limits. Monitor cost per query and alert if it spikes. |
| "What if the vector database goes down?" | Fallback to BM25-only retrieval from Elasticsearch. The quality degrades (no semantic matching) but the system stays functional. Also maintain a read replica of the vector DB for failover. |

---

### Phase 7: Evaluation & Monitoring (Minutes 40–45)

**Interviewer Prompt**:

> "Almost done. How would you evaluate and monitor this system?"

**Good Candidate Response**:

**Automated Evaluation Pipeline**:

```text
Weekly Evaluation Run:
  → Sample 500 queries from production logs
  → Run through RAG pipeline
  → Automated scoring:
      - Retrieval: Recall@10, MRR, nDCG (against human-labeled ground truth)
      - Generation: RAGAS faithfulness, answer relevance, context relevance
  → Compare against previous week
  → Alert if any metric degrades > 5%
```

**Human Evaluation**:
- Sample 100 queries/week for expert review
- Rate on: correctness, completeness, faithfulness, citation quality
- Use to calibrate automated metrics and catch edge cases
- Monthly: deep-dive review of "I don't know" responses (are we refusing too much?)

**Production Monitoring**:

| Monitor | What to Track | Alert Threshold |
|---------|---------------|-----------------|
| Faithfulness score | % of answers fully grounded in context | < 95% |
| Hallucination rate | % of answers with unsupported claims | > 2% |
| Retrieval recall | Are we finding the right documents? | Drop > 5% week-over-week |
| Refusal rate | % of queries where system says "I don't know" | > 20% or < 3% |
| Latency (first token) | Time to first streamed token | > 3s |
| Latency (full response) | Time to complete response | > 15s |
| Cost per query | Total LLM + embedding API cost | > $0.05/query |
| Access control violations | Any restricted doc leaked? | Any occurrence |
| Document staleness | Avg age of indexed documents | > 7 days |

**Feedback Loop**:
```text
User Feedback (thumbs up/down)
  → Downvoted answers reviewed by humans
  → Identify failure mode: retrieval miss? hallucination? outdated info?
  → Fix: adjust retrieval? update prompt? re-index documents?
  → Add to evaluation test set
  → Re-run evaluation to verify fix
```

**Average Candidate Response**:

We'd track user ratings (thumbs up/down) and monitor response time. If ratings drop, we'd investigate. We'd also do A/B tests when changing the model.

**What's Wrong**: No automated evaluation. No faithfulness monitoring. No cost tracking. No feedback loop for continuous improvement.

---

## Common Mistakes

1. **Naive chunking**: Fixed-size token splitting without considering document structure breaks context mid-sentence. Use recursive or document-aware chunking — the setup cost pays off in retrieval quality.

2. **No hybrid search**: Vector search alone misses exact keyword matches (important for names, acronyms, technical terms). Combine with BM25.

3. **No re-ranking**: Top-K vector search returns relevant but not necessarily the best chunks. A cross-encoder re-ranker on the top 50 adds latency but significantly improves quality — a worthwhile trade-off for enterprise accuracy needs.

4. **Ignoring access control**: Leaking restricted documents in the LLM context is a security violation. Enforce ACL as a pre-filter in the vector DB query.

5. **No hallucination mitigation**: Just "pass context to LLM" is not enough. Need layered defense: prompt engineering, faithfulness checking, confidence scoring, citation verification.

6. **No query understanding**: Complex queries need decomposition. "Compare X and Y" requires different retrieval than "What is X?" Handle this before retrieval.

7. **Using cloud APIs for internal data**: Sending internal documents to OpenAI's API may violate data policies. Use self-hosted models for sensitive data — the cost premium buys data residency.

8. **No caching**: LLM calls are expensive. Caching common queries can reduce costs by 20-30% and improve latency — the trade-off is staleness risk, so expire aggressively for time-sensitive data.

9. **No monitoring for faithfulness**: If you don't measure hallucination rate, you can't catch it. Automated faithfulness scoring should run weekly.

10. **Treating RAG as one-shot**: Complex queries need iterative retrieval. Single-shot retrieval misses multi-hop reasoning.

---

## Scoring Rubric

### Strong Hire

- [ ] Asks about document types, access control, query complexity, and hallucination tolerance before designing
- [ ] Defines retrieval and generation metrics separately, using RAGAS framework, with refusal rate as a key signal
- [ ] Designs a chunking strategy that respects document structure with metadata and access control
- [ ] Proposes hybrid retrieval (BM25 + semantic) with cross-encoder re-ranking and multi-hop reasoning
- [ ] Discusses LLM selection tradeoffs, prompt engineering, grounding, and layered hallucination mitigation
- [ ] Architects serving with streaming, caching, model routing, and cost optimization
- [ ] Designs automated evaluation pipeline with faithfulness monitoring and human review
- [ ] Addresses security (access control, data residency) and production concerns (staleness, cost)

### Hire

- [ ] Asks some questions but misses access control or multi-hop complexity
- [ ] Defines metrics but doesn't decompose into retrieval vs generation or use RAGAS
- [ ] Discusses chunking but doesn't go deep on strategy or metadata
- [ ] Proposes hybrid retrieval but misses re-ranking or multi-hop
- [ ] Discusses LLM generation but lacks depth on grounding or hallucination mitigation
- [ ] Addresses serving at a high level but lacks streaming or cost optimization
- [ ] Mentions monitoring but lacks automated faithfulness evaluation

### No Hire

- [ ] Doesn't ask clarifying questions
- [ ] Only mentions "accuracy" without decomposing the pipeline
- [ ] Proposes naive fixed-size chunking without considering document structure
- [ ] Only uses vector search without hybrid or re-ranking
- [ ] No discussion of hallucination mitigation or grounding
- [ ] No consideration of access control or data security
- [ ] No evaluation methodology beyond user ratings

---

## Key Takeaways

1. **Chunking is the most important decision**: How you split documents determines retrieval quality. Recursive or document-aware chunking with proper metadata beats naive fixed-size splitting.

2. **Hybrid search is essential**: Use vector search for semantic understanding and BM25 for exact keyword matching. Neither alone is sufficient for enterprise search.

3. **Re-ranking is cheap and high-impact**: A cross-encoder re-ranker on the top 50 retrieved chunks significantly improves generation quality with minimal latency cost.

4. **Hallucination requires layered defense**: Prompt engineering alone isn't enough. Faithfulness checking, confidence scoring, and citation verification are all necessary.

5. **Access control is a retrieval-time concern**: Don't filter after retrieval — enforce permissions as a pre-filter in the vector DB query to prevent information leakage.

6. **Streaming is expected**: Users won't wait 10 seconds for a blank screen. Stream tokens as they're generated, with citations attached at the end.

7. **Cost optimization matters**: LLM calls are expensive. Cache aggressively, route simple queries to smaller models, and compress prompts to reduce token usage.

## Walkthrough

???+ example "Step 1: Requirements"

    Enterprise with 10M+ internal documents (Confluence, Google Docs, PDFs, emails, Slack). 1K concurrent users. Latency: first token <2s, full response <10s. Document-level access control (~30 % of docs restricted). Multi-hop reasoning required ("Compare Q3 targets vs actuals across product lines"). Hallucination unacceptable — system must refuse when context is insufficient. Daily re-indexing acceptable. Self-hosted LLM required for data security (internal documents cannot leave the network).

??? example "Step 2: Metrics"

    **Retrieval:** Recall@10 (>0.90), MRR (>0.70), nDCG@10 (>0.80), Context Precision (>0.70). **Generation (RAGAS):** Faithfulness (>0.95), Answer Relevance (>0.85), Context Relevance (>0.75), Hallucination Rate (<2 %). **UX:** Thumbs up/down (>80 % positive), task completion rate (>70 %), time-to-answer (<10s), source click-through (track don't optimize), refusal rate (5–15 % — too low = hallucinating, too high = not useful). Key insight: refusal rate is a critical diagnostic signal.

??? example "Step 3: Data & Indexing"

    **Document processing:** connectors for each source system → parser (PyMuPDF for PDF, BeautifulSoup for Confluence, thread reconstruction for Slack, MIME for email) → metadata extractor (title, author, date, department, ACL). **Chunking — recursive:** split by H2 → H3 → paragraph boundaries; target 512 tokens with 50-token overlap. Special handling: tables intact, code blocks intact, FAQ pairs as single chunks. **Metadata per chunk:** chunk_id, source_id, source_type, title, section_path, author, last_updated, ACL, chunk_index, total_chunks. **Embedding:** start with text-embedding-3-large (3072-d), then fine-tune smaller model on internal data for 5–15 % retrieval improvement. **Vector DB:** Weaviate or Milvus (self-hosted) for hybrid search (vector + keyword + metadata filtering). 10M+ chunks.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[User Query] --> B[Query Understanding<br/>Intent + Decomposition]
        B --> C[BM25<br/>Elasticsearch]
        B --> D[Vector Search<br/>Weaviate/Milvus]
        C --> E[RRF Merge<br/>Top-50]
        D --> E
        E --> F[Cross-Encoder<br/>Re-Rank Top-10]
        F --> G[Context Assembly<br/>Dedup + Order + Cite]
        G --> H[LLM Generation<br/>Llama-3.1-70B]
        H --> I[Faithfulness Check<br/>NLI-based]
        I --> J{Pass?}
        J -->|Yes| K[Response + Citations]
        J -->|No| L[Refuse / Flag for Review]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    **Stage 1 — Query Understanding:** classify query type (factual/multi-hop/informational), decompose into sub-queries for multi-hop cases, expand with synonyms. **Stage 2 — Hybrid Retrieval:** BM25 (exact keyword match) + vector ANN (semantic match) with ACL pre-filter. RRF merge → top-50. **Stage 3 — Re-Ranking:** cross-encoder (MiniLM or similar) on top-50 → top-10 most relevant chunks. **Stage 4 — Generation:** Llama-3.1-70B (self-hosted) with strict prompt: "Answer ONLY from context, cite sources [Source: doc, section], refuse if insufficient." Multi-hop: iterative retrieval up to 3 rounds. **Stage 5 — Faithfulness Check:** post-generation NLI-based verification — each claim checked against retrieved context. Unsupported claims trigger refusal or flag for review.

??? example "Step 5: Serving & Monitoring"

    Architecture: API gateway → query service (intent + ACL check) → retrieval service (BM25 + vector search + RRF ~30ms) → re-ranking (~15ms) → context assembly (~5ms) → LLM inference (first token <2s, full response <10s, streaming) → faithfulness check (async, ~500ms) → response. **Caching:** full response for exact-match queries (1h TTL, ~20 % hit rate), query embeddings (24h, ~40 %), retrieval results (30min, ~30 %), document chunks (1h, ~60 %). **Cost optimization:** route simple factual queries to Llama-8B (fast/cheap), complex reasoning to Llama-70B. Cache common queries (~20 % LLM call reduction). Prompt compression to reduce token usage. **Monitoring:** faithfulness score (<95 % alert), hallucination rate (>2 %), retrieval recall (WoW drop >5 %), refusal rate (>20 % or <3 %), latency (first token >3s, full >15s), cost per query (>$0.05), ACL violations (any occurrence), document staleness (>7 days). Weekly human eval of 100 queries (correctness, completeness, faithfulness, citation quality). Feedback loop: downvoted answers → failure mode analysis → training data → A/B test → deploy.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What chunking strategy is recommended for enterprise RAG and why?", "options": ["Fixed-size 512-token chunks with no overlap", "Recursive chunking respecting document structure (H2 → H3 → paragraphs) with 50-token overlap and special handling for tables and code", "Split by sentence boundaries", "Process entire documents in a single chunk"], "correct": 1, "explanation": "Recursive chunking respects document structure — splitting by headers first preserves semantic boundaries. 50-token overlap maintains context continuity. Tables and code blocks stay intact. This produces higher-quality chunks than fixed-size splitting, which breaks context mid-sentence."}, {"question": "Why must access control be enforced as a pre-filter in vector DB queries, not a post-filter?", "options": ["Pre-filters are faster", "Pre-filtering ensures restricted chunks are never returned to the LLM context — post-filtering is a security risk because the embedding index might leak information about restricted documents", "Post-filters don&#39;t work with vector databases", "Pre-filters are required by the vector DB API"], "correct": 1, "explanation": "Post-filtering retrieves restricted chunks and then removes them, but the embedding index has already revealed that restricted documents exist and are similar to the query. Pre-filtering ensures restricted chunks are never retrieved, preventing information leakage at the vector search level."}, {"question": "What is the RAGAS framework and which metric is most critical for production RAG?", "options": ["A retrieval benchmark — Recall@10 is most critical", "A RAG evaluation framework measuring faithfulness, answer relevance, and context relevance — faithfulness (> 0.95) is most critical as it detects hallucinations", "A caching framework — hit rate is most critical", "A chunking framework — chunk quality is most critical"], "correct": 1, "explanation": "RAGAS evaluates three dimensions: faithfulness (is the answer grounded in context?), answer relevance (does it address the question?), and context relevance (is retrieved context relevant?). Faithfulness is most critical — it directly measures hallucination, which is the #1 production risk."}, {"question": "What is a healthy refusal rate for a RAG knowledge assistant?", "options": ["0% — the system should always answer", "5-15% — too low means hallucinating, too high means not useful", "50% — most questions can&#39;t be answered", "100% — always refuse to be safe"], "correct": 1, "explanation": "A system that never says \\\"I don&#39;t know\\\" is hallucinating (making up answers from insufficient context). A system that says it too often isn&#39;t useful. The 5-15% sweet spot indicates the system appropriately recognizes when context is insufficient and refuses rather than confabulate."}, {"question": "Why is hybrid search (BM25 + semantic) essential for enterprise RAG?", "options": ["BM25 is always better than semantic search", "BM25 catches exact keyword matches (names, acronyms, technical terms) while semantic search catches conceptual matches — neither alone is sufficient for enterprise content", "Semantic search is always better than BM25", "Using both doubles the cost without benefit"], "correct": 1, "explanation": "Enterprise content has both exact terms (\\\"Q4 roadmap\\\", \\\"VP of Engineering\\\") and conceptual queries (\\\"quarterly engineering plans\\\"). BM25 excels at the former, semantic search at the latter. Reciprocal Rank Fusion merges both ranked lists, catching matches that either method alone would miss."}]'></div>

<div class="flashcard-deck" data-deck-id="45-min-rag-system" data-cards='[{"front": "What chunking strategy is recommended for enterprise RAG and why?", "back": "Recursive chunking respecting document structure (H2 to H3 to paragraphs) with 50-token overlap and special handling for tables and code blocks."}, {"front": "Why must access control be enforced as a pre-filter in vector DB queries?", "back": "Post-filtering retrieves restricted chunks first and then removes them, leaking information that restricted documents exist. Pre-filtering prevents this."}, {"front": "What is the RAGAS framework and which metric is most critical?", "back": "A RAG evaluation framework measuring faithfulness, answer relevance, and context relevance \u2014 faithfulness above 0.95 is most critical for detecting hallucinations."}, {"front": "What is the multi-stage retrieval pipeline for enterprise RAG?", "back": "Query understanding and decomposition, hybrid retrieval (BM25 + semantic), cross-encoder re-ranking, and context assembly with deduplication."}, {"front": "How do you mitigate hallucinations in a RAG system?", "back": "Layered defense: strict system prompt, context-only instruction, faithfulness verification, confidence scoring, and citation verification."}, {"front": "What are the key serving considerations for a RAG system at 1000 concurrent users?", "back": "Streaming for UX (first token under 2s), model routing (small model for simple queries, large for complex), aggressive caching, and cost optimization."}]'></div>
