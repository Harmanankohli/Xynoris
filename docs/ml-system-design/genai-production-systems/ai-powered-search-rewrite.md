---
title: AI-Powered Search Enhancement
tags:
  - ml-system-design
  - genai
  - search
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# AI-Powered Search Enhancement

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [RAG Fundamentals](../../genai/rag/rag-fundamentals.md)

???+ eli5 "🧸 Explain Like I'm 5"
    AI-powered search enhancement layers an LLM on top of a traditional search engine to make it smarter. Instead of matching keywords, it rewrites ambiguous queries into clearer ones, summarizes the top results into a direct answer, and suggests follow-up questions. The engineering challenge is doing this without blowing the latency budget — your LLM calls add 200–500ms on top of a search that already needs to feel instant, so everything must be carefully pipelined and cached.

## Problem Statement

Design a system that uses LLMs to improve search quality through query rewriting, result summarization, and follow-up suggestions. The system must integrate with an existing search engine, maintain low latency, and measurably improve relevance.

---

## Why This Matters

Traditional search relies on keyword matching and learned ranking. LLMs bridge the gap between how users express intent and how documents are indexed. Query rewriting expands sparse queries, summarization extracts answers from results, and follow-up questions guide exploration.

Interviewers ask this to test your ability to augment (not replace) existing infrastructure with LLM capabilities while managing latency and cost.

---

## Query Rewriting

### Types of Rewriting

```mermaid
graph TB
    A[User Query] --> B[Query Analyzer]
    B --> C[Typo Correction]
    B --> D[Query Expansion]
    B --> B2[Natural Language to Structured]
    B --> E[Intent Classification]
    B --> F[Entity Extraction]

    C --> G[Rewritten Query]
    D --> G
    B2 --> G
    E --> G
    F --> G
    G --> H[Search Engine]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Typo Correction

```python
class TypoCorrector:
    def __init__(self):
        # Use small, fast model or edit distance
        self.corrections = load_common_corrections()

    def correct(self, query: str) -> str:
        # Fast path: dictionary lookup
        words = query.split()
        corrected = []
        for word in words:
            if word in self.corrections:
                corrected.append(self.corrections[word])
            elif self.is_likely_typo(word):
                corrected.append(self.suggest_correction(word))
            else:
                corrected.append(word)
        return " ".join(corrected)
```

### Query Expansion

Expand sparse queries to improve recall:

| Original | Expanded |
|----------|----------|
| "python error" | "python error handling exception traceback debugging" |
| "return policy" | "return policy refund exchange return window days" |
| "headache" | "headache migraine pain relief symptoms treatment" |

```python
class QueryExpander:
    def expand(self, query: str, context: dict = None) -> list[str]:
        # Generate multiple query variants
        variants = [query]

        # Synonym expansion
        synonyms = self.get_synonyms(query)
        if synonyms:
            variants.append(f"{query} {' '.join(synonyms)}")

        # Contextual expansion (based on user history, domain)
        if context and context.get("domain"):
            domain_terms = self.get_domain_terms(query, context["domain"])
            variants.append(f"{query} {' '.join(domain_terms)}")

        return variants
```

### Natural Language to Structured

Convert conversational queries to structured search:

| Natural Language | Structured Query |
|-----------------|------------------|
| "hotels in Paris under $200 with pool" | `type:hotel, location:Paris, max_price:200, amenity:pool` |
| "recent papers by Hinton on transformers" | `author:Hinton, topic:transformers, date:>2023` |
| "size 10 red Nike running shoes" | `brand:Nike, type:shoe, color:red, size:10, category:running` |

```python
QUERY_REWRITE_PROMPT = """
Convert this natural language search query into a structured search query.

User query: {query}
Search domain: {domain}

Output JSON:
{{
    "keywords": ["primary", "search", "terms"],
    "filters": {{"field": "value"}},
    "intent": "find|compare|learn|buy",
    "rewrite": "cleaned version of original query"
}}
"""
```

---

## Result Summarization

### Google AI Overview Style

Generate a summary from top search results:

```mermaid
graph LR
    A[Search Results] --> B[Top-K Selection]
    B --> C[Content Extraction]
    C --> D[LLM Summarization]
    D --> E[Source Attribution]
    E --> F[AI Summary Card]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Summary Generation

```python
SUMMARY_PROMPT = """
Based on these search results, provide a concise answer to the user's query.

User query: {query}

Search results:
{results}

Instructions:
1. Answer the query directly in 2-3 sentences
2. Include key facts with source attribution [1][2]
3. If results conflict, note the disagreement
4. If results don't answer the query, say so
5. Be factual, don't speculate

Format:
**Summary:** [direct answer]
**Key points:**
- [point 1] [1]
- [point 2] [2]
**Sources:** [numbered list of URLs]
"""
```

### When to Show Summaries

| Query Type | Show Summary? | Reason |
|-----------|---------------|--------|
| Factual question | Yes | Direct answer available |
| How-to | Yes | Steps can be synthesized |
| Navigational | No | User wants specific site |
| Exploratory | Maybe | Depends on query |
| News/Recent | Yes with caveat | Note recency |

```python
def should_show_summary(query: str, intent: str, results: list) -> bool:
    if intent == "navigational":
        return False
    if intent == "transactional":
        return False
    if len(results) < 3:
        return False  # Not enough to summarize
    if self.is_factual_query(query) or self.is_how_to(query):
        return True
    return self.confidence_threshold(query, results) > 0.7
```

---

## Follow-Up Questions

Suggest related queries to guide exploration:

```python
FOLLOWUP_PROMPT = """
The user searched for: "{query}"
They saw these results: {result_titles}

Suggest 3 follow-up queries that would help them explore further.
Make them progressively more specific or related.

Output JSON array of strings.
"""
```

Example:
```text
User: "how to train a puppy"
Follow-ups:
1. "puppy training schedule by age"
2. "positive reinforcement training techniques"
3. "common puppy training mistakes to avoid"
```

---

## Integration with Existing Search

```mermaid
graph TB
    A[User Query] --> B[Query Understanding Layer]
    B --> C[Rewritten Query]
    B --> D[Original Query]
    C --> E[Existing Search Engine]
    D --> E
    E --> F[Search Results]
    F --> G{Should enhance?}
    G -->|Yes| H[LLM Enhancement]
    G -->|No| I[Return Standard Results]
    H --> J[Summary Generation]
    H --> K[Follow-up Suggestions]
    J --> L[Enhanced Results Page]
    K --> L
    I --> L

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Key principle:** LLM is a layer on top, not a replacement. The existing search engine does retrieval and ranking. LLM does understanding and presentation.

---

## Latency Management

### When to Show LLM-Enhanced vs Traditional

```mermaid
graph TB
    A[Query] --> B[Cache Check]
    B -->|Hit| C[Return Cached Enhancement]
    B -->|Miss| D["Parallel: Search + LLM"]
    D --> E[Search Results Ready]
    D --> F[LLM Enhancement Ready]
    E --> G[Show Search Results Immediately]
    F --> H[Stream Enhancement Above]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Strategy: Progressive enhancement.**

1. Show traditional search results immediately (P50: 200ms)
2. Stream LLM summary as it generates (starts at ~300ms, complete at ~2s)
3. Append follow-up questions when ready (~1.5s)

### Latency Budget

| Component | Target | Strategy |
|-----------|--------|----------|
| Query rewriting | < 50ms | Small model, caching |
| Search retrieval | < 200ms | Existing infrastructure |
| Summary generation | < 1500ms | Streaming, parallel |
| Follow-up generation | < 1000ms | Async, cached |

### Caching Strategy

```python
class EnhancementCache:
    def get(self, query: str) -> Optional[Enhancement]:
        # Exact match
        result = self.exact_cache.get(self.normalize(query))
        if result and not result.is_stale():
            return result

        # Semantic match (embedding similarity > 0.95)
        similar = self.semantic_cache.find_similar(query, threshold=0.95)
        if similar and not similar.is_stale():
            return similar

        return None

    def cache_ttl(self, query_type: str) -> int:
        ttls = {
            "factual": 86400 * 7,      # 1 week
            "how_to": 86400 * 3,        # 3 days
            "product": 86400,           # 1 day
            "news": 3600,               # 1 hour
        }
        return ttls.get(query_type, 86400)
```

---

## Evaluation

### Relevance Improvement

| Metric | Before LLM | After LLM | Method |
|--------|-----------|-----------|--------|
| NDCG@10 | 0.72 | 0.78 | Offline eval on judgment set |
| Click-through rate | 12% | 15% | A/B test |
| Query reformulation rate | 25% | 18% | Users don't need to re-search |
| Zero-result rate | 8% | 3% | Query expansion catches more |

### Engagement with AI Summaries

| Metric | Target | Measurement |
|--------|--------|-------------|
| Summary view rate | > 60% | % of queries showing summary |
| Summary click-through | > 10% | % clicking source links in summary |
| Summary helpfulness | > 70% | Thumbs up/down feedback |
| Follow-up click rate | > 15% | % clicking suggested queries |

### A/B Testing

```python
# Traffic allocation
EXPERIMENTS = {
    "query_rewrite": {
        "control": 0.5,      # No rewriting
        "treatment": 0.5,    # With rewriting
        "metrics": ["relevance", "ctr", "reformulation_rate"]
    },
    "ai_summary": {
        "control": 0.5,      # No summary
        "treatment": 0.5,    # With summary
        "metrics": ["engagement", "session_length", "satisfaction"]
    }
}
```

---

## Cost Model

| Component | Cost per 1M queries | Notes |
|-----------|---------------------|-------|
| Query rewriting | $50-100 | Small model, cached heavily |
| Summary generation | $500-1000 | GPT-4o-mini, not all queries |
| Follow-up suggestions | $200-400 | Cached aggressively |
| **Total** | **$750-1500** | **~$0.001 per query** |

Cost reduction strategies:
- Cache aggressively (60-80% cache hit rate)
- Only enhance queries that benefit (skip navigational, transactional)
- Use smaller models for simpler tasks (typo correction, expansion)
- Batch non-real-time processing

---

## Interview Tips

**Start with:** "I'd add LLM capabilities as a layer on top of the existing search engine, not replace it. The search engine handles retrieval; LLM handles understanding and presentation."

**Key decisions to discuss:**
1. Which queries to enhance vs pass through (cost vs coverage)
2. Streaming vs blocking for summaries (latency vs completeness)
3. Cache invalidation strategy (freshness vs cost)

**Common follow-ups:**
- "How do you handle hallucinated summaries?" → Citation requirement, grounding check, confidence threshold
- "What about latency impact?" → Progressive enhancement: show results immediately, stream summary async
- "How do you measure success?" → Relevance metrics (NDCG), engagement (CTR), user satisfaction (thumbs up/down)

**Anti-patterns to mention:**
- Replacing the search engine with LLM (too slow, too expensive)
- Showing summaries for all queries (wasteful, some queries don't benefit)
- Not caching (repeated queries are very common)
- Ignoring latency (users expect search in < 500ms)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the system use progressive enhancement (showing traditional results immediately, then streaming the LLM summary) rather than waiting for the LLM to finish before returning any results?", "options": ["Progressive enhancement reduces LLM token costs", "Users expect search results in under 500ms; blocking on LLM generation (1.5-2s) would violate this expectation and increase abandonment", "Progressive enhancement is required for accessibility compliance", "LLM summaries cannot be rendered without the underlying search results being visible first"], "correct": 1, "explanation": "Traditional search results can be returned in ~200ms, while LLM summary generation takes 1.5-2 seconds. If the system blocked on the LLM before showing anything, users would perceive search as broken or slow. Progressive enhancement shows the familiar results page immediately, then streams the AI summary above it as it generates. This keeps the perceived latency within user expectations while still delivering the LLM-enhanced experience."}, {"question": "Why does the caching strategy assign different TTLs based on query type (factual=7 days, news=1 hour)?", "options": ["Different query types have different cache storage costs", "The answer freshness requirements vary: factual answers are stable over time while news changes rapidly, so caching news for too long returns stale information", "Query types require different embedding models for cache lookup", "Shorter TTLs are assigned to queries with higher traffic volume"], "correct": 1, "explanation": "Cache TTL should reflect how quickly the underlying answer becomes stale. Factual queries (\"What is the capital of France?\") have stable answers that rarely change, so a 7-day TTL is safe and reduces LLM costs. News queries (\"latest earthquake in Japan?\") have answers that change hourly, so a 1-hour TTL prevents serving outdated information. A one-size-fits-all TTL would either waste LLM calls on stable queries or serve stale answers on volatile ones."}, {"question": "What is the key principle behind integrating LLM capabilities with an existing search engine, and why is it important?", "options": ["LLMs should replace the search engine entirely for better accuracy", "LLMs should be a layer on top of the existing engine — the search engine handles retrieval and ranking while LLMs handle understanding and presentation", "LLMs should only be used for indexing, not querying", "The search engine should handle presentation while LLMs handle retrieval"], "correct": 1, "explanation": "The existing search engine has years of infrastructure investment in retrieval, ranking, indexing, and scaling. LLMs are excellent at natural language understanding, summarization, and generating suggestions, but are too slow and expensive to replace retrieval entirely. By positioning the LLM as an enhancement layer (query rewriting, summarization, follow-up suggestions) on top of the existing engine, you get the best of both worlds: fast, reliable retrieval plus intelligent presentation."}, {"question": "Why should the system skip LLM enhancement for navigational and transactional queries?", "options": ["Navigational queries are too short for LLM processing", "Navigational queries want a specific site and transactional queries want to take an action; neither benefits from summarization, so enhancing them wastes cost with no user value", "LLMs cannot understand navigational intent", "Skipping these queries reduces vector database load"], "correct": 3, "explanation": "Navigational queries (\"facebook login\") have a single clear destination — the user wants a specific URL, not a synthesized answer. Transactional queries (\"buy iPhone 15\") want to complete an action, not read a summary. Generating AI summaries for these query types adds latency and cost without improving the user experience. The should_show_summary function correctly returns False for these intent types, focusing LLM spend on queries that genuinely benefit (factual, how-to)."}, {"question": "How does the system measure whether LLM-enhanced search is actually improving relevance, beyond just tracking engagement metrics?", "options": ["By counting the total number of LLM API calls per day", "By comparing NDCG@10 on a human-labeled judgment set between control (no LLM) and treatment (with LLM) groups in an A/B test", "By monitoring LLM model latency percentiles", "By tracking the number of cache hits vs misses"], "correct": 1, "explanation": "Engagement metrics (CTR, session length) can be misleading — users might click more because the summary is interesting, not because it is relevant. NDCG@10 computed on a human-labeled judgment set directly measures whether the top-10 results are more relevant with LLM enhancements. The A/B test framework compares this metric between control and treatment groups, providing a rigorous causal measurement of relevance improvement (e.g., the documented 0.72 to 0.78 NDCG@10 gain)."}]'></div>
