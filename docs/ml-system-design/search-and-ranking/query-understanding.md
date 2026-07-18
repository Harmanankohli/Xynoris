---
title: "Query Understanding"
tags:
  - ml-system-design
  - search-ranking
  - query-understanding
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Query Understanding

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Autocomplete and Suggestions](autocomplete-and-suggestions.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Query understanding is what happens before the search engine looks anything up: it fixes typos ("nik" → "Nike"), figures out what the user really wants ("iPhone case" means product, not information about phone cases), and expands abbreviations ("sz 10" → "size 10"). Without this step, a search for "nik air mx 90 mens sz 10" finds nothing because no product is described exactly that way. Query understanding bridges the gap between how people type and how data is indexed.

## Problem Statement

Design the query understanding pipeline that transforms raw user queries into enriched, structured representations before retrieval. The system must handle misspellings, ambiguous intents, abbreviations, and implicit context — turning "nik air mx 90 mens sz 10" into a structured query that retrieves the right Nike Air Max 90 shoes in men's size 10.

## Clarifying Questions to Ask

- **Latency budget**: Query understanding is on the critical path. Can we spend 10-20ms, or is it <5ms?
- **Query languages**: Is this single-language or multilingual? Multilingual query understanding is significantly harder.
- **Domain specifics**: E-commerce queries differ from web search queries. E-commerce has more structured attributes (brand, size, color) embedded in queries.
- **Personalization scope**: Should query understanding vary per user? ("apple" → tech vs. fruit based on user history)
- **Logging**: Do we log rewritten queries for analytics and model improvement?

## Query Understanding Pipeline

```mermaid
graph LR
    A[Raw Query] --> B[Language Detection]
    B --> C[Spell Correction]
    C --> D[Query Normalization]
    D --> E[Tokenization]
    E --> F[NER / Tagging]
    F --> G[Intent Classification]
    G --> H[Query Expansion]
    H --> I[Query Segmentation]
    I --> J[Structured Query]
    J --> K[Retrieval Layer]

    L[User Context] --> G
    L --> H
    M[Query Log DB] --> C
    M --> H

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Intent Classification

### Intent Taxonomy

| Intent Type | Description | Example Query | % of Queries |
|-------------|-------------|---------------|-------------|
| **Navigational** | User wants a specific page/brand | "nike official site", "amazon login" | 15-20% |
| **Informational** | User wants to learn something | "best running shoes for flat feet" | 40-50% |
| **Transactional** | User wants to buy/act | "buy sony wh-1000xm5 black" | 30-40% |

### Intent Classification Model

| Approach | Pros | Cons |
|----------|------|------|
| Rule-based (regex, keyword lists) | Fast (<1ms), interpretable | Brittle, doesn't generalize |
| Logistic regression + n-grams | Fast, good baseline | Limited semantic understanding |
| Fine-tuned BERT | High accuracy (95%+) | Slower (~10ms), needs labeled data |
| LLM zero-shot | No training data needed | Expensive, slow, unpredictable |

**Production choice**: Fine-tuned DistilBERT (66M params) for classification. ~5ms inference, 94% accuracy. Rules as fallback for high-confidence navigational queries.

### Intent-Dependent Processing

| Intent | Pipeline Behavior |
|--------|------------------|
| Navigational | Skip expansion, boost exact brand/site match, return homepage or category page |
| Informational | Expand aggressively, enable semantic retrieval, return diverse results |
| Transactional | Expand with product attributes, boost product pages, enable filters |

**Interview tip**: Show that you understand intent changes the entire downstream pipeline. A navigational query shouldn't get synonym expansion — "nike" should not expand to "adidas."

## Step 2: Query Rewriting

### Spell Correction

| Approach | How It Works | Accuracy | Latency |
|----------|-------------|----------|---------|
| Edit distance | Levenshtein distance to dictionary words | 80% | <1ms |
| Noisy channel model | P(correction) = P(typo\|correction) × P(correction) | 88% | ~2ms |
| Character-level LSTM | Seq2seq on character sequences | 93% | ~5ms |
| T5/BART fine-tuned | Encoder-decoder on (misspelled, correct) pairs | 96% | ~15ms |

**Production approach**: Two-stage — fast edit-distance candidate generation, then neural reranker (character-level LSTM) to select the best correction. Only trigger when the query has no or very few results.

### Query Normalization

| Transformation | Example |
|---------------|---------|
| Case folding | "iPhone 15 Pro" → "iphone 15 pro" |
| Unicode normalization | "café" → "cafe" |
| Abbreviation expansion | "tv" → "television", "lrg" → "large" |
| Unit normalization | "6ft cable" → "6 foot cable" |
| Remove special characters | "c++ tutorial" → "c++ tutorial" (preserve meaningful symbols) |

### LLM-Powered Query Rewriting

Use LLMs for complex rewrites that rule-based systems miss:

```text
Input:  "that samsung phone with the good camera under 500"
Output: "samsung galaxy phone best camera price < 500 USD"

Input:  "something like airpods but cheaper"
Output: "wireless earbuds similar to apple airpods price < 100"
```

**Tradeoffs**:

| Aspect | Rule-based | LLM-powered |
|--------|-----------|-------------|
| Latency | <5ms | 50-200ms |
| Cost | Near-zero | $0.001-0.01 per query |
| Coverage | Limited patterns | Arbitrary rewrites |
| Consistency | Deterministic | May hallucinate |
| Production use | All queries | Top 10% complex queries only |

## Step 3: Named Entity Recognition (NER) in Queries

### Entity Types for E-Commerce

| Entity Type | Examples | Extraction Method |
|------------|---------|-------------------|
| Brand | "nike", "samsung", "dyson" | Dictionary lookup + NER |
| Product | "air max 90", "galaxy s24" | NER model |
| Attribute | "black", "size 10", "wireless" | Pattern matching + NER |
| Price | "under $100", "cheap" | Regex patterns |
| Category | "shoes", "laptop", "headphones" | Taxonomy lookup |

### NER Pipeline

```text
Query: "nike air max 90 mens black size 10 under 150"

Entities extracted:
  brand:     "nike"
  product:   "air max 90"
  gender:    "mens"
  color:     "black"
  size:      "10"
  price_max: 150
  category:  "shoes" (inferred from brand + product)
```

**Model**: Fine-tuned BERT-NER or spaCy with custom entity types. ~5ms per query. Augment with dictionary lookup for brands and categories (handles 80% of cases).

### Structured Query Generation

Convert extracted entities into structured filters:

```json
{
  "text_query": "air max 90",
  "filters": {
    "brand": "nike",
    "gender": "mens",
    "color": "black",
    "size": "10",
    "price_max": 150
  },
  "intent": "transactional",
  "category": "shoes"
}
```

This structured query can now route to the appropriate index (product search) with attribute filters applied before ranking.

## Step 4: Query Expansion

### Synonym Expansion

| Method | How It Works | Quality |
|--------|-------------|---------|
| Static synonym dictionary | Manually curated mappings | High precision, low coverage |
| Word2Vec/GloVec neighbors | Top-K nearest words in embedding space | Noisy — "cat" → "dog" |
| Query log co-occurrence | Queries that lead to clicks on same documents | High quality, domain-specific |
| Contextual embeddings | BERT-based expansion with context | Best quality, slower |

**Production approach**: Combine static synonyms (for known mappings like "laptop" → "notebook") with query log co-occurrence (for discovering "bluetooth speaker" → "wireless speaker").

### Query Expansion Risks

| Risk | Example | Mitigation |
|------|---------|-----------|
| Over-expansion | "apple" → "apple samsung google" | Limit to top-2 expansions, track precision |
| Intent drift | "running shoes" → "running shoes jogging sneakers trainers athletic" | Score expansion quality, cap at 3 terms |
| Semantic drift | "java" (island) → "java programming" | Use intent to gate expansion |

**Interview tip**: Always mention the risks of expansion. Over-expansion is a common failure mode that degrades precision. The solution is to expand conservatively and measure the impact on end-to-end relevance.

## Step 5: Query Segmentation

Break the query into semantically meaningful segments:

```text
Query: "best wireless noise cancelling headphones under 200"

Segments:
  [qualifier: best]
  [feature: wireless]
  [feature: noise cancelling]
  [product: headphones]
  [price: under 200]
```

### Segmentation Approaches

| Approach | Method | Tradeoff |
|----------|--------|----------|
| Rule-based | Segment on known attribute patterns | Fast but brittle |
| CRF (Conditional Random Fields) | Sequence labeling on query tokens | Good for structured queries |
| BiLSTM-CRF | Neural sequence labeling | Better generalization |
| Span-based NER | BERT + span extraction | Best accuracy, slower |

## Step 6: Faceted Search Integration

Query understanding feeds directly into faceted search — the filter sidebar on search results pages.

```mermaid
graph TD
    A["Query: wireless headphones"] --> B[Query Understanding]
    B --> C["Category: Headphones"]
    B --> D["Feature: Wireless"]
    C --> E[Available Facets]
    D --> E
    E --> F["Brand: Sony 45, Bose 32, JBL 28..."]
    E --> G["Price: $25-50, $50-100, $100-200..."]
    E --> H["Feature: Noise Cancelling 60, Mic 85..."]
    E --> I["Rating: 4+ stars 120, 3+ stars 180..."]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Dynamic Facet Generation

| Facet Type | Source | Update Frequency |
|-----------|--------|-----------------|
| Category | Product taxonomy | Daily |
| Brand | Entity extraction from catalog | Daily |
| Price ranges | Bucketed from product prices | Hourly |
| Attributes | NER from product descriptions | Daily |
| Ratings | Aggregated from reviews | Real-time |

## Step 7: Personalized Query Understanding

### Personalization Signals

| Signal | Example | Impact |
|--------|---------|--------|
| Search history | User often searches for "vegan recipes" | "milk" → plant milk, not dairy |
| Purchase history | User bought an iPhone | "case" → phone case, not suitcase |
| Location | User in NYC | "pizza" → NYC pizzerias |
| Device | Mobile user | Shorter queries, more transactional |
| Time of day | Late night query | "delivery" implied |

### Personalization Architecture

```text
Query: "apple"
  → User context: past searches for iPhones, AirPods
  → Intent classification: navigational (Apple Inc.)
  → Skip fruit-related expansions
  → Boost Apple products in retrieval
  → No synonym expansion (brand query)
```

**Interview tip**: Personalization is a great differentiator in interviews. Show that you understand it's not just about the model — it's about using the right signals at the right stage of the pipeline.

## Step 8: LLM-Powered Query Understanding

### Use Cases for LLMs

| Task | LLM Role | Latency | When to Use |
|------|---------|---------|------------|
| Complex query rewriting | Rewrite ambiguous queries | 50-200ms | High-ambiguity queries only |
| Intent disambiguation | "apple" → tech or fruit? | 50-200ms | When signals conflict |
| Query decomposition | "laptops like macbook but cheaper under 1000" → multiple queries | 100-300ms | Complex multi-intent queries |
| Zero-shot NER | Extract entities without training data | 50-200ms | New domains, rare entities |

### LLM Integration Pattern

```mermaid
graph LR
    A[Query] --> B{Complexity classifier}
    B -->|Simple| C[Rule-based pipeline]
    B -->|Complex| D[LLM query understanding]
    C --> E[Structured query]
    D --> E
    E --> F[Retrieval]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Cost-latency tradeoff**: Run the LLM path for only the top 10-20% most complex queries. Use a lightweight classifier (logistic regression on query length, OOV rate, ambiguity score) to route.

## Common Mistakes

1. **Over-expanding queries**: Adding too many synonyms dilutes precision. "laptop" → "laptop notebook computer portable" may match tablet cases and computer bags. Cap expansion at 2-3 terms.
2. **Ignoring intent for expansion**: Expanding navigational queries ("nike") with competitor brands destroys the user experience. Gate expansion on intent.
3. **Spell correction on valid queries**: "R" is a valid query (programming language). Overzealous spell correction "corrects" it to "are." Use a confidence threshold.
4. **Not logging rewrites**: If you don't log the before/after of query rewrites, you can't debug relevance issues or improve the system.
5. **Treating all queries the same**: A 1-word brand query needs completely different processing than a 10-word descriptive query. Segmented, intent-aware pipelines are essential.

## Interview Angle

**Time allocation (30 min)**:

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem framing | Transform raw queries into structured, enriched representations |
| 3-7 min | Intent classification | Navigational/informational/transactional, intent-dependent pipeline |
| 7-11 min | Spell correction & normalization | Two-stage (fast candidate + neural reranker), normalization rules |
| 11-15 min | NER & entity extraction | Brand/product/attribute extraction, structured query generation |
| 15-19 min | Query expansion | Synonyms, co-occurrence, over-expansion risks |
| 19-23 min | Query segmentation | Breaking queries into meaningful segments |
| 23-27 min | Personalization | User context, intent disambiguation, signal integration |
| 27-30 min | LLM integration | When to use LLMs, cost-latency tradeoffs, routing |

**What interviewers look for**:
- Pipeline thinking — how stages compose and depend on each other
- Awareness of failure modes (over-expansion, spell correction errors)
- Intent-aware processing (different intents need different treatment)
- Practical tradeoffs (rules vs. models, latency vs. accuracy)
- Personalization awareness without over-engineering

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why should query expansion be gated on intent classification?", "options": ["Expansion is always harmful", "Expanding a navigational query like nike with competitor brand synonyms destroys the user experience, while expanding an informational query improves recall", "Intent classification is only needed for spell correction", "All queries benefit equally from expansion"], "correct": 1, "explanation": "A navigational query like nike should not be expanded to include adidas or puma because the user has a specific destination in mind. Intent-dependent processing ensures expansion is applied aggressively for informational queries but skipped or limited for navigational and high-confidence transactional queries."}, {"question": "What is the recommended two-stage approach for spell correction in production search systems?", "options": ["Use a large language model for all queries", "Fast edit-distance candidate generation followed by a neural reranker to select the best correction, only triggered when the query has no or very few results", "Always apply spell correction regardless of result count", "Use only rule-based correction for all queries"], "correct": 1, "explanation": "A two-stage approach balances latency and accuracy. Fast edit-distance methods generate correction candidates in <1ms, then a character-level LSTM reranker selects the best one (~5ms). The system only triggers correction when the original query returns few or no results, avoiding unnecessary corrections on valid queries."}, {"question": "What is the main risk of query expansion and how is it mitigated?", "options": ["Expansion never causes problems", "Over-expansion dilutes precision by matching irrelevant documents, mitigated by capping expansion at 2-3 terms and measuring end-to-end relevance impact", "Expansion always improves recall equally", "The only risk is increased latency"], "correct": 1, "explanation": "Over-expansion is the most common failure mode. Expanding laptop to laptop notebook computer portable may match tablet cases and computer bags. Mitigations include capping at 2-3 expansion terms, scoring expansion quality, and measuring the impact on end-to-end search relevance rather than just recall."}, {"question": "How should LLM-powered query understanding be integrated into a production pipeline?", "options": ["Use LLMs for all queries to maximize quality", "Route only the top 10-20% most complex queries to an LLM path based on a lightweight complexity classifier, using rule-based processing for the rest", "Use LLMs only for offline batch processing", "LLMs should replace the entire query understanding pipeline"], "correct": 1, "explanation": "LLM inference (50-200ms) is too expensive and slow for all queries. A lightweight classifier (logistic regression on query length, OOV rate, ambiguity score) routes complex queries to the LLM path while simple queries are handled by the fast rule-based pipeline in <5ms."}, {"question": "What is the key difference between intent classification outputs for navigational, informational, and transactional queries?", "options": ["They all trigger the same pipeline", "Each intent type triggers different downstream behavior: navigational skips expansion and boosts exact brand match, informational enables semantic retrieval, transactional boosts product pages with attribute filters", "Intent classification only affects ranking, not retrieval", "All intents use synonym expansion equally"], "correct": 1, "explanation": "Intent changes the entire downstream pipeline. Navigational queries skip expansion and return homepage/category pages. Informational queries expand aggressively and enable semantic retrieval for diverse results. Transactional queries expand with product attributes and boost product pages with filters."}]'></div>
