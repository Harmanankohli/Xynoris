---
title: "Entity Extraction at Scale"
tags:
  - ml-system-design
  - nlp-systems
  - entity-extraction
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Entity Extraction at Scale

> **Problem**: Design a system to extract structured entities (people, organizations, products, dates, monetary values) from unstructured text across billions of documents — powering knowledge graphs, search enrichment, and product catalog augmentation.

???+ eli5 "🧸 Explain Like I'm 5"
    Entity extraction scans billions of text documents and pulls out structured facts: "Apple (ORG) launched the iPhone 16 (PRODUCT) on September 9 (DATE) for 999 dollars (MONEY)." Instead of manually tagging every entity, you train a model to recognize them in context. At scale, this powers search (find all news about Apple), knowledge graphs (what products did Apple release this year?), and catalog enrichment (auto-fill product attributes from descriptions).
## Requirements

### Functional
- Extract named entities from text across multiple domains (news, e-commerce, support tickets)
- Support entity types: PERSON, ORG, LOCATION, DATE, MONEY, PRODUCT, CUSTOM types
- Incremental processing as new documents arrive
- Link extracted entities to a canonical knowledge base (Wikidata, internal KB)
- Provide confidence scores per extraction

### Non-Functional
- **Scale**: Billions of documents, millions of new documents/day
- **Latency**: < 200ms for real-time extraction (single document); batch throughput > 10K docs/sec
- **Accuracy**: Entity-level F1 > 0.92 on standard benchmarks (CoNLL, OntoNotes)
- **Extensibility**: Add new entity types without retraining the entire pipeline
- **Cost**: < $0.001 per document for batch processing

## Architecture Overview

```mermaid
flowchart TB
    subgraph Ingestion
        A[Document Sources] --> B[Message Queue<br/>Kafka / SQS]
    end

    subgraph Extraction Pipeline
        B --> C[Preprocessor<br/>language detect, cleaning]
        C --> D{Real-time or Batch?}
        D -->|Real-time| E[Online NER Model<br/>GPU inference service]
        D -->|Batch| F[Batch NER Pipeline<br/>Spark + model workers]
        E --> G[Entity Linker]
        F --> G
    end

    subgraph Post-Processing
        G --> H[Confidence Filter<br/>threshold ≥ 0.85]
        H --> I[Canonicalization<br/>alias resolution, dedup]
        I --> J[Knowledge Graph<br/>Neo4j / Neptune]
    end

    subgraph Feedback Loop
        J --> K[Human Review Queue]
        K --> L[Annotation Platform]
        L --> M[Model Retraining]
        M --> E
        M --> F
    end

    J --> N[Search Index<br/>Elasticsearch]
    J --> O[API / Downstream Services]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## NER Approaches

### Classical Sequence Labeling

| Approach | Architecture | Strengths | Weaknesses |
|----------|-------------|-----------|------------|
| CRF | Linear chain CRF with hand-crafted features | Fast, interpretable | Feature engineering bottleneck |
| BiLSTM-CRF | BiLSTM encoder + CRF decoding layer | Captures context well, strong baseline | Slow inference, no subword info |
| Transformer-CRF | BERT/RoBERTa encoder + CRF head | State-of-the-art on benchmarks | Expensive at scale, GPU-heavy |
| Span-based | Classify all spans directly | Handles overlapping entities | O(n²) span enumeration |

### Modern Approaches

```text
Traditional Pipeline (BiLSTM-CRF):
┌─────────┐   ┌──────────┐   ┌──────────┐   ┌─────────┐
│ Tokens   │→ │ Embedding│→ │ BiLSTM   │→ │ CRF     │→ Tags
│          │   │ (GloVe)  │   │ (2-layer)│   │ Decode  │
└─────────┘   └──────────┘   └──────────┘   └─────────┘

LLM-based Extraction:
┌─────────┐   ┌──────────────────────────────┐   ┌──────────┐
│ Text     │→ │ "Extract all organizations   │→ │ Parse    │→ Entities
│          │   │  from: {text}"              │   │ Response │
└─────────┘   └──────────────────────────────┘   └──────────┘
```

### LLM-Powered Extraction

| Method | Prompt Strategy | Use Case | Trade-off |
|--------|----------------|----------|-----------|
| Zero-shot | "Extract entities from: {text}" | Simple domains, few entity types | Lower precision, cheapest |
| Few-shot | 3-5 examples in prompt | Domain-specific types | Good precision, moderate cost |
| Fine-tuned SLM | Train on domain corpus | High-volume, consistent schema | Best accuracy, upfront investment |
| Structured output | JSON schema enforcement | API integration, strict format | Reliable parsing, slower |

**Interview tip**: Start with a fine-tuned transformer (BERT-base) for the bulk pipeline. Use LLMs for few-shot extraction of rare/new entity types where labeled data is scarce. This hybrid approach shows pragmatism.

## Knowledge Graph Construction

### Entity Linking Pipeline

```mermaid
flowchart LR
    A[Raw Entity Mention] --> B[Candidate Generation<br/>alias table, fuzzy match]
    B --> C[Ranking Model<br/>context similarity, popularity]
    C --> D[Link / Create New]
    D --> E[Canonical Entity ID]
    E --> F[Knowledge Graph Edge]

linkStyle default stroke:#888,stroke-width:1.5px;
```

- **Alias tables**: Map surface forms to canonical entities ("Google" → Q95, "Alphabet Inc" → Q95)
- **Disambiguation**: Use document context to resolve "Apple" (company vs fruit)
- **Novel entities**: When no candidate scores above threshold, create a new canonical entity with provenance

### Graph Schema

| Node Type | Properties | Example |
|-----------|-----------|---------|
| PERSON | name, aliases, description | "Tim Cook" |
| ORG | name, type, industry, founded | "Apple Inc", tech, 1976 |
| LOCATION | name, geo coordinates, type | "Cupertino, CA" |
| PRODUCT | name, category, price_range | "iPhone 15" |
| EVENT | name, date, location | "WWDC 2024" |

| Edge Type | Meaning | Example |
|-----------|---------|---------|
| WORKS_AT | employment | Tim Cook → Apple |
| LOCATED_IN | headquarters | Apple → Cupertino |
| PRODUCES | manufacturing | Apple → iPhone 15 |
| ACQUIRED | M&A | Apple → Beats (2014) |

## Scale Architecture

### Batch Processing

- **Framework**: Apache Spark with model parallelism across workers
- **Partitioning**: Hash partition by document source for locality
- **Deduplication**: SimHash on document content to skip near-duplicates
- **Checkpointing**: Save extraction state every 10K documents for fault tolerance
- **Throughput**: ~50K docs/sec on 100 GPU workers with distilled models

### Incremental Processing

| Strategy | When to Use | Mechanism |
|----------|-------------|-----------|
| Full reprocess | Schema change, new entity types | Re-run entire corpus |
| Delta processing | New documents only | Kafka consumer groups |
| Incremental update | Entity graph changes only | CDC on entity table |
| Windowed reprocess | Drift detected in quality metrics | Sliding window over time |

**Interview tip**: Mention that real systems rarely do full reprocessing. Design for incremental from day one — it's a common follow-up question.

### Model Distillation for Scale

```text
Teacher: BERT-large (340M params, ~10ms/doc on A100)
    ↓ distillation
Student: DistilBERT (66M params, ~3ms/doc on T4)
    ↓ quantization (INT8)
Production: DistilBERT-INT8 (~1.5ms/doc on T4)
```

Accuracy trade-off: ~1-2% F1 drop for 6x throughput improvement.

## Evaluation

### Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| Entity-level Precision | Correct entities / predicted entities | > 0.93 |
| Entity-level Recall | Correct entities / true entities | > 0.90 |
| Entity-level F1 | Harmonic mean of P and R | > 0.92 |
| Slot Filling Accuracy | Correct type + span + value | > 0.88 |
| Linking Accuracy | Correct KB link given correct mention | > 0.95 |

### Error Analysis Framework

| Error Type | Example | Mitigation |
|-----------|---------|------------|
| Boundary errors | "New York" vs "New York City" | Span-based models, post-processing heuristics |
| Type confusion | "Apple" as ORG vs PRODUCT | Context-aware models, entity type priors |
| Missed entities | Rare entity not in training data | Data augmentation, LLM few-shot fallback |
| Spurious entities | "The rock" as entity when it's a phrase | Confidence thresholding, negative mining |

## Product Catalog Enrichment (Real-World)

### Amazon / eBay Use Case

```mermaid
flowchart TB
    A[Seller Product Listing<br/>title, description, images] --> B[NLP Entity Extraction<br/>brand, model, size, color]
    A --> C[CV Attribute Extraction<br/>color, pattern, material]
    B --> D[Attribute Fusion]
    C --> D
    D --> E[Catalog Matching<br/>existing product or new?]
    E -->|Match| F[Link to Existing ASIN]
    E -->|New| G[Create New Catalog Entry]
    F --> H[Enrich with Extracted Attributes]
    G --> H
    H --> I[Structured Product Page]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Key challenges:
- **Seller text quality**: Misspellings, abbreviations, non-English fragments
- **Schema alignment**: Map free-text attributes to structured taxonomy
- **Deduplication**: Same product listed by multiple sellers with different descriptions
- **Scale**: Millions of new listings per day, need real-time processing for search indexing

## Interview Tips

1. **Start simple, add complexity**: Begin with a BiLSTM-CRF or fine-tuned BERT. Don't jump to LLMs unless the interviewer pushes for it.

2. **Address the full pipeline**: Extraction is only 30% of the system — entity linking, deduplication, and graph construction are where production complexity lives.

3. **Discuss trade-offs explicitly**: LLM vs fine-tuned model is a latency/accuracy/cost trade-off. Show you can quantify it.

4. **Mention hybrid approaches**: Use a fast model for 90% of documents, route low-confidence extractions to a more powerful model or human review.

5. **Know your benchmarks**: CoNLL-2003 (F1 ~94-96%), OntoNotes 5.0 (F1 ~91-93%), ACE 2005. These are table stakes for NER discussions.

6. **Don't forget evaluation**: Propose a human evaluation pipeline alongside automatic metrics — production NER has edge cases that F1 doesn't capture.

7. **Entity linking is underrated**: Many candidates stumble when asked "what happens after extraction?" Linking to a canonical KB is critical for downstream value.

## Common Pitfalls

| Pitfall | Why It Happens | Fix |
|---------|---------------|-----|
| Over-reliance on LLMs | Easiest to prototype | Benchmark cost/latency; use for cold-start only |
| Ignoring entity linking | Extraction feels like the hard part | Design linking from the start — it's where value compounds |
| No feedback loop | Annotation is expensive | Budget 10-20% of project cost for ongoing annotation |
| Static entity types | Business needs evolve | Design taxonomy versioning and model fine-tuning pipelines |
| Single-language assumption | English-first thinking | Plan for multilingual from day one (multilingual BERT, language detection) |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is entity linking (connecting extracted mentions to a canonical knowledge base) more valuable than extraction alone?", "options": ["Linking is faster than extraction", "Extraction identifies mentions but linking resolves them to canonical entities — \\\"Apple\\\" the company vs \\\"apple\\\" the fruit — enabling knowledge graph construction and deduplication", "Linking requires less training data", "Extraction and linking are the same thing"], "correct": 1, "explanation": "Entity extraction finds mentions in text. Entity linking resolves them to canonical entities in a knowledge base (Wikidata, internal KB). \\\"Google\\\" and \\\"Alphabet Inc\\\" both link to the same entity. Without linking, you have disconnected mentions; with linking, you have a knowledge graph."}, {"question": "What is the recommended hybrid approach for entity extraction at scale?", "options": ["Use LLMs for all extraction", "Use a fine-tuned transformer (BERT-base) for 90% of documents, route low-confidence extractions to a more powerful model or human review", "Use only rule-based extraction", "Train a new model for each document type"], "correct": 1, "explanation": "A hybrid approach uses a fast, fine-tuned model for the bulk pipeline (~90% of documents) and routes low-confidence extractions to a more powerful model or human review. This balances cost ($0.001/doc for batch) with quality, and uses LLMs for rare entity types where labeled data is scarce."}, {"question": "What is the approximate accuracy trade-off of model distillation for entity extraction at scale?", "options": ["10-15% F1 drop for 2x speedup", "1-2% F1 drop for 6x throughput improvement", "No accuracy loss with distillation", "50% F1 drop for 100x speedup"], "correct": 1, "explanation": "Distilling BERT-large (340M params, ~10ms/doc) to DistilBERT (66M params, ~3ms/doc) with INT8 quantization (~1.5ms/doc) achieves approximately 1-2% F1 drop for a 6x throughput improvement. This is the standard trade-off for production NER at scale."}, {"question": "What pipeline stages exist beyond entity extraction in a production system?", "options": ["Extraction is the final stage", "Entity linking (resolve to canonical KB), deduplication (same entity different mentions), canonicalization (alias resolution), and knowledge graph construction", "Only storage is needed", "Only a search index is needed"], "correct": 1, "explanation": "Extraction is only 30% of the system. Post-extraction includes: entity linking (candidate generation + ranking to resolve to KB), deduplication (same entity mentioned differently), canonicalization (alias resolution), and knowledge graph construction (building edges between entities)."}, {"question": "Why should you design for incremental processing from day one rather than full reprocessing?", "options": ["Incremental is always more accurate", "Real systems rarely do full reprocessing — designing for incremental (delta processing via Kafka, CDC on entity tables) is more practical and cost-effective at billions of documents", "Full reprocessing is too slow to ever use", "Incremental processing requires less infrastructure"], "correct": 1, "explanation": "At billions of documents, full reprocessing is prohibitively expensive. Incremental processing handles new documents as they arrive (Kafka consumer groups), updates entity graphs on changes (CDC), and only does full reprocessing when schema changes or new entity types are added."}]'></div>

<div class="flashcard-deck" data-deck-id="entity-extraction-at-scale" data-cards='[{"front": "What is entity extraction and how is it used at scale?", "back": "Entity extraction pulls structured facts from unstructured text: people, organizations, products, dates, monetary values. At scale it powers knowledge graphs, search enrichment, and product catalog augmentation."}, {"front": "What is the pipeline architecture for entity extraction?", "back": "Preprocessing (language detection, tokenization) -> Span detection (BERT-based NER model) -> Entity classification (type assignment) -> Entity resolution (linking to knowledge base) -> Post-processing (deduplication, validation)."}, {"front": "How does entity resolution link extracted entities to a knowledge base?", "back": "Each extracted entity string is matched against a knowledge base using fuzzy string matching, context embeddings, and relationship constraints. Ambiguous mentions ('Apple' the company vs. fruit) are disambiguated using document context."}, {"front": "What is the challenge of entity extraction at web scale?", "back": "Processing billions of documents requires cost-efficient inference. Strategies include batch processing, model distillation (teacher-student), and tiered extraction (cheap models for obvious entities, expensive models for ambiguous cases)."}, {"front": "How does entity extraction handle multiple languages?", "back": "Multilingual models (XLM-R, mBERT) provide cross-lingual entity recognition. Language-specific fine-tuning handles writing system differences. Entity linking normalizes across languages to the same knowledge base ID."}, {"front": "What evaluation metrics are used for entity extraction?", "back": "Precision (are extracted entities correct?), Recall (are all entities found?), F1 score, and exact match accuracy. Entity-level evaluation is stricter than span-level because both boundary and type must be correct."}, {"front": "How does the system handle domain-specific entities (medical, legal, technical terms)?", "back": "Domain-specific fine-tuning on labeled corpora, domain-adapted tokenizers for technical terms, and specialized knowledge bases (UMLS for medical, CaseLaw for legal) for entity resolution."}]'></div>
