---
title: "Design Autocomplete and Search Suggestions"
tags:
  - ml-system-design
  - search-ranking
  - autocomplete
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Design Autocomplete and Search Suggestions

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Query Understanding](query-understanding.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Autocomplete is the dropdown that appears as you type "air max" into Google — predicting what you'll type next before you finish. To respond within 50ms at 100K requests per second (one per keystroke), the system precomputes popular queries and serves them from a fast in-memory store, blending global popularity with your personal search history. The challenge is staying fresh: yesterday's trending search (a breaking news event) must appear within minutes, not hours.

## Problem Statement

Design the autocomplete system for a search engine that provides real-time query suggestions as users type. The system must return relevant suggestions within 50ms, handle 100K QPS (one request per keystroke), and balance between popular queries, personalized suggestions, and trending topics.

## Clarifying Questions to Ask

- **Latency**: What's the latency budget? Autocomplete must feel instant — target <50ms p99. This is tighter than regular search.
- **Trigger frequency**: Do we send a request on every keystroke, or debounce? Debouncing at 150-300ms reduces load but feels less responsive.
- **Suggestion count**: How many suggestions to show? Typically 5-10 on desktop, 3-5 on mobile.
- **Personalization**: Should suggestions be personalized per user, or globally ranked? Personalization improves relevance but adds latency.
- **Content filtering**: Do we need to filter offensive, illegal, or brand-damaging suggestions? Yes — this is critical for production systems.

## High-Level Architecture

```mermaid
graph LR
    A[User Types<br/>per keystroke] --> B[Debounce<br/>150ms]
    B --> C[Query Prefix<br/>n-i-k-e]
    C --> D[Prefix Lookup<br/>Trie / FST]
    D --> E[Top-K Candidates<br/>~100 suggestions]
    E --> F[ML Ranker<br/>Re-rank]
    F --> G[Filter<br/>Safe, diverse]
    G --> H[Top 5-10<br/>Suggestions]

    I[Query Logs] --> J[Suggestion Index<br/>Offline Build]
    J --> D

    K[Trending Service] --> F
    L[User History] --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Prefix Matching with Trie

### Trie Data Structure

A trie (prefix tree) stores all known queries and enables fast prefix lookup.

```text
Trie structure:
root
├── n
│   ├── i
│   │   ├── k
│   │   │   ├── e (score: 95)
│   │   │   │   ├── " " (score: 90)
│   │   │   │   │   ├── s (score: 85)
│   │   │   │   │   │   ├── h (score: 80)
│   │   │   │   │   │   │   ├── o (score: 75)
│   │   │   │   │   │   │   │   ├── e (score: 70) → "nike shoe"
│   │   │   │   │   │   │   │   └── s (score: 65) → "nike shoes"
│   │   │   │   │   │   └── o (score: 60) → "nike shoes"
│   │   │   │   └── a (score: 55) → "nike air"
│   │   └── n (score: 50) → "nin..."
│   └── e (score: 45) → "ne..."
└── a (score: 40) → "a..."
```

| Operation | Trie Complexity | Notes |
|-----------|----------------|-------|
| Insert | O(m) | m = query length |
| Prefix lookup | O(m + k) | m = prefix length, k = results |
| Space | O(N × L) | N = queries, L = avg length |

### Trie Optimizations

| Optimization | Technique | Impact |
|-------------|-----------|--------|
| Compressed trie | Merge single-child nodes | 60-80% space reduction |
| Top-K at each node | Store precomputed top-K suggestions | O(1) lookup per prefix |
| FST (Finite State Transducer) | Compact, immutable, memory-mapped | Used by Elasticsearch/Lucene |
| Sharded tries | Shard by first character | Parallel lookup |

### FST (Finite State Transducer)

Elasticsearch and Lucene use FSTs for autocomplete. An FST is a deterministic acyclic finite state automaton that maps input sequences to output values.

| Property | FST | Trie |
|----------|-----|------|
| Space | Very compact (shared suffixes) | Higher (each node separate) |
| Lookup | O(m) | O(m) |
| Mutability | Immutable (rebuild on update) | Mutable |
| Memory mapping | Yes (mmap) | No |
| Industry use | Elasticsearch, Solr | Custom implementations |

**Interview tip**: Mention FSTs as the production-grade alternative to basic tries. They're more space-efficient and support memory mapping for large dictionaries.

## Step 2: Suggestion Data Sources

### Data Sources for Building the Suggestion Index

| Source | Volume | Quality | Update Frequency |
|--------|--------|---------|-----------------|
| Query logs | Billions of queries | High (user-validated) | Daily |
| Click logs | Clicked suggestions | Very high | Daily |
| Trending queries | Real-time popular queries | Medium (may be noise) | Real-time |
| Product catalog | Product names, brands, categories | High | On catalog update |
| User history | Individual user's past queries | High (for that user) | Real-time |

### Query Log Processing

```text
Raw query logs (10B queries/month)
  → Normalize (lowercase, trim, Unicode normalize)
  → Deduplicate and count frequencies
  → Filter (remove PII, offensive content, very low frequency)
  → Score (frequency × recency × click-through)
  → Build prefix index (top-K per prefix)
  → Deploy to suggestion service
```

### Scoring Formula

```text
suggestion_score = α × log(frequency)
                 + β × recency_boost(age)
                 + γ × click_through_rate
                 + δ × diversity_bonus
```

| Factor | Weight | Purpose |
|--------|--------|---------|
| Frequency (log scale) | α = 0.5 | Popular queries first |
| Recency boost | β = 0.2 | Trending queries get a boost |
| CTR on suggestions | γ = 0.2 | Suggestions users actually click |
| Diversity bonus | δ = 0.1 | Avoid 10 near-identical suggestions |

## Step 3: ML-Ranked Suggestions

### Feature-Based Ranking

| Feature Category | Examples |
|-----------------|---------|
| **Prefix features** | Prefix length, prefix frequency, is prefix a word |
| **Suggestion features** | Query frequency, query length, query CTR, category |
| **Context features** | Time of day, day of week, device type, location |
| **User features** | User history overlap, past category preferences |
| **Freshness features** | Trending score, age of first occurrence |

### Ranking Model

| Model | Pros | Cons |
|-------|------|------|
| Heuristic score (frequency × recency) | Simple, fast | No personalization |
| Logistic regression | Fast, interpretable | Limited capacity |
| LambdaMART | Strong on tabular features | Needs training data |
| Two-tower neural | Captures user-query interaction | Slower, needs embeddings |

**Production choice**: LambdaMART with 50+ features. ~1ms inference for 100 candidates. Retrain daily on suggestion click logs.

### Personalized Suggestions

```mermaid
graph TD
    A[User types "n-i"] --> B[Global Suggestions<br/>nike, nintendo, nike shoes...]
    A --> C[Personalized Suggestions<br/>from user history]
    B --> D["Merge & Re-rank"]
    C --> D
    D --> E[Top 5-10 Suggestions]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Personalization Signal | Example | Impact |
|-----------------------|---------|--------|
| Past queries | User searched "nike air max" before | Boost "nike air max" |
| Past purchases | User bought running shoes | Boost running-related suggestions |
| Browsing history | User viewed electronics | Boost tech queries |
| Location | User in NYC | Boost "nike store near me" |

**Privacy consideration**: Personalization requires user history. Must handle opt-out, GDPR, and data retention policies.

## Step 4: Latency Optimization

### Latency Budget Breakdown

| Stage | Budget | Technique |
|-------|--------|-----------|
| Network (client → server) | 10ms | CDN, edge computing |
| Prefix lookup | 5ms | In-memory FST/trie |
| Ranking | 5ms | Lightweight model, precomputed scores |
| Filtering | 2ms | Bloom filters for blocked terms |
| Network (server → client) | 10ms | Compressed response |
| **Total** | **~35ms p50** | — |

### Caching Strategy

| Cache Layer | What | Hit Rate | TTL |
|------------|------|----------|-----|
| Browser cache | Last N suggestions | 30-50% | 5 min |
| CDN edge cache | Popular prefix → suggestions | 60-80% | 1 hour |
| Application cache | All prefix lookups | 90%+ | 15 min |
| Precomputed index | Top-K per prefix | 100% (index) | Rebuilt daily |

### Debouncing

Don't send a request on every keystroke:

| Strategy | Behavior | Latency | Load |
|----------|----------|---------|------|
| Every keystroke | Request on each character | Best UX | 100K QPS |
| Debounce 150ms | Wait 150ms after last keystroke | Good UX | ~30K QPS |
| Debounce 300ms | Wait 300ms after last keystroke | Acceptable | ~15K QPS |
| Progressive | After 2 chars: 300ms; after 4+: 100ms | Good UX | ~20K QPS |

**Interview tip**: Progressive debouncing is the best tradeoff. Users typing short prefixes (1-2 chars) are less certain, so longer debounce is acceptable. As the prefix grows, suggestions become more specific and users expect faster feedback.

## Step 5: Filtering and Safety

### Content Filtering Pipeline

```mermaid
graph LR
    A[Suggestion Candidates] --> B[Profanity Filter<br/>Blocklist]
    B --> C[PII Filter<br/>SSN, phone, email]
    C --> C2[Legal Filter<br/>DMCA, trademark]
    C2 --> D[Diversity Filter<br/>No 10 near-identical]
    D --> E[Safe Suggestions]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Filter | What It Catches | Method |
|--------|----------------|--------|
| Profanity | Offensive language | Blocklist + ML classifier |
| PII | Personal information in suggestions | Regex + NER |
| Legal | Trademark violations, DMCA | Manual blocklist + legal review |
| Diversity | Too similar suggestions | Edit distance clustering |
| Misinformation | Health/political misinformation | Domain-specific blocklists |

### Diversity in Suggestions

Don't show 10 variations of the same query:

```text
Bad:  "nike shoes", "nike shoe", "nike shoes men", "nike shoes women", ...
Good: "nike shoes", "nike air max", "nike running shoes", "nike store near me", ...
```

**Technique**: Cluster suggestions by semantic similarity, then sample from different clusters.

## Step 6: Mobile vs. Desktop

| Aspect | Mobile | Desktop |
|--------|--------|---------|
| Suggestions shown | 3-5 | 8-10 |
| Debounce | 300ms (slower typists) | 150ms |
| Autocorrect | Aggressive (fix typos) | Minimal |
| Vertical space | Limited (above keyboard) | More (dropdown) |
| Personalization | More (location, app context) | Less |
| Tap target | Larger (thumb-friendly) | Smaller (mouse) |
| Voice input | Common (ASR → text) | Rare |

### Mobile-Specific Features

| Feature | Description |
|---------|-------------|
| Autocorrect integration | Suggest corrections alongside completions |
| Trending suggestions | "Trending now" section in suggestions |
| Category suggestions | "Nike in Shoes", "Nike in Clothing" |
| Visual suggestions | Product images in suggestion dropdown |
| Voice autocomplete | ASR partial transcript → suggestions |

## Step 7: LLM-Powered Suggestions

### Use Cases

| Use Case | Example | LLM Role |
|----------|---------|---------|
| Query reformulation | "cheap laptop" → "affordable laptops under $500" | Rewrite suggestion |
| Conversational suggestions | "what's a good..." → "what's a good laptop for college students" | Complete the sentence |
| Disambiguation | "apple" → "apple (fruit)", "apple (technology)" | Intent clarification |
| Trending explanation | "why is everyone searching for..." | Context generation |

### LLM Integration Pattern

```text
User types: "best laptop for"
  → Traditional autocomplete: "best laptop for college", "best laptop for gaming"
  → LLM-powered: "best laptop for college students 2024",
                  "best laptop for video editing under $1000",
                  "best laptop for programming"
```

| Approach | Latency | Cost | Quality |
|----------|---------|------|---------|
| Pre-computed (offline LLM) | Same as traditional | Low | Good |
| Real-time LLM | 100-500ms | High | Best |
| Hybrid (cache LLM suggestions) | <50ms after first | Medium | Good |

**Interview tip**: Pre-compute LLM suggestions for head queries (top 10K) offline. For tail queries, fall back to traditional autocomplete. Real-time LLM is too slow for autocomplete.

## Common Mistakes

1. **No debouncing**: Sending a request on every keystroke creates 100K+ QPS and wastes resources. Implement progressive debouncing.
2. **Stale suggestions**: Showing queries from months ago that are no longer relevant. Refresh the suggestion index at least daily.
3. **No content filtering**: A single offensive suggestion can make headlines. Implement profanity, PII, and legal filtering before deployment.
4. **Ignoring diversity**: Showing "nike shoes", "nike shoe", "nike shoes for men", "nike shoes for women" wastes valuable screen space. Cluster and diversify.
5. **Over-personalizing**: Showing only personalized suggestions can create a filter bubble. Mix personalized and trending/global suggestions.
6. **Not logging suggestion clicks**: Without logging which suggestions users click, you can't improve the ranking model or detect stale suggestions.

## Interview Angle

**Time allocation (30 min)**:

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem framing | 100K QPS, <50ms latency, per-keystroke requests |
| 3-8 min | Trie / FST | Prefix matching, compressed trie, top-K precomputation |
| 8-12 min | Data sources | Query logs, trending, user history, scoring formula |
| 12-16 min | ML ranking | Features, LambdaMART, personalized suggestions |
| 16-20 min | Latency | Debouncing, caching (CDN + app), precomputed index |
| 20-24 min | Filtering | Profanity, PII, legal, diversity |
| 24-27 min | Mobile vs. desktop | Fewer suggestions, autocorrect, voice input |
| 27-30 min | LLM integration | Pre-computed for head queries, hybrid approach |

**What interviewers look for**:
- Awareness of the extreme latency requirement (<50ms)
- Knowledge of trie/FST data structures for prefix matching
- Understanding of the data pipeline (query logs → scoring → index)
- Practical approach to filtering and safety
- Ability to reason about personalization tradeoffs

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are FSTs (Finite State Transducers) preferred over basic tries for autocomplete in production systems like Elasticsearch?", "options": ["FSTs support mutable updates", "FSTs are more space-efficient with shared suffixes and support memory mapping for large dictionaries", "FSTs have faster insertion time", "FSTs support regex queries natively"], "correct": 1, "explanation": "FSTs share suffixes across entries making them much more compact than tries, and they support memory mapping (mmap) which allows the index to be loaded efficiently. This is why Elasticsearch and Lucene use FSTs for autocomplete rather than basic tries."}, {"question": "What is the recommended debouncing strategy for autocomplete that balances UX and load?", "options": ["Send a request on every keystroke for best responsiveness", "Progressive debouncing: 300ms after 2 characters, 100ms after 4+ characters", "Fixed 500ms debounce for all prefix lengths", "No debouncing with aggressive server-side caching"], "correct": 1, "explanation": "Progressive debouncing recognizes that users typing short prefixes (1-2 chars) are less certain and can tolerate longer waits, while longer prefixes are more specific and users expect faster feedback. This reduces server load compared to per-keystroke requests while maintaining good UX."}, {"question": "How should LLM-powered suggestions be integrated into an autocomplete system given latency constraints?", "options": ["Run LLMs in real-time for all queries", "Pre-compute LLM suggestions for top 10K head queries offline, fall back to traditional autocomplete for tail queries", "Use LLMs only for spell correction", "Replace the entire autocomplete pipeline with an LLM"], "correct": 1, "explanation": "Real-time LLM inference (100-500ms) is too slow for autocomplete which requires <50ms latency. Pre-computing suggestions for head queries offline gives the quality benefit of LLMs for the most common queries while traditional autocomplete handles the long tail efficiently."}, {"question": "What content filtering is essential before deploying autocomplete suggestions in production?", "options": ["Only diversity filtering to avoid similar suggestions", "Profanity filtering, PII detection, legal/trademark filtering, and diversity filtering", "Only spell checking", "No filtering is needed if the suggestion index is curated"], "correct": 1, "explanation": "A single offensive suggestion can generate significant negative press. Production systems must filter profanity (blocklist + ML classifier), PII like SSNs and phone numbers (regex + NER), legal issues like trademark violations, and ensure diversity to avoid showing 10 near-identical suggestions."}, {"question": "What scoring formula components should be weighted for autocomplete suggestion ranking?", "options": ["Only query frequency matters", "Frequency (log scale), recency boost, CTR on suggestions, and diversity bonus", "Only recency for trending queries", "Exact match score and nothing else"], "correct": 1, "explanation": "A production scoring formula combines log(frequency) for popularity, recency boost for trending queries, CTR to prioritize suggestions users actually click, and a diversity bonus to avoid redundant suggestions. Typical weights are 0.5 frequency, 0.2 recency, 0.2 CTR, 0.1 diversity."}]'></div>
