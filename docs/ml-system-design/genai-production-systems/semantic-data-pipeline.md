---
title: Semantic Data Pipeline (LLM-Powered)
tags:
  - ml-system-design
  - genai
  - data-pipeline
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Semantic Data Pipeline (LLM-Powered)

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Synthetic Data Generation](../../genai/synthetic-data/synthetic-data-generation.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A semantic data pipeline uses LLMs to extract structured information from messy text at scale: take millions of news articles, extract the company name, date, event type, and sentiment into a clean database. Unlike template-based extraction, the LLM understands meaning — "filed for Chapter 11" and "went bankrupt" extract to the same structured field. The engineering challenge is running millions of LLM calls cost-effectively and validating that the extractions are accurate enough to trust downstream.

## Problem Statement

Design an LLM-powered data processing pipeline that extracts structured information from unstructured documents at scale. The system must handle millions of documents cost-effectively while maintaining extraction quality through validation and human review.

---

## Why This Matters

Enterprises sit on mountains of unstructured data: contracts, invoices, support tickets, product descriptions, resumes. Traditional NLP pipelines struggle with format variation and complex extraction. LLMs unlock high-quality extraction but introduce cost and latency challenges at scale.

Interviewers ask this to test your ability to design a system that bridges unstructured and structured data while managing LLM costs and quality.

---

## Use Cases

| Domain | Input | Extracted Output |
|--------|-------|-----------------|
| Contract analysis | PDF contracts | Clauses, parties, dates, obligations, penalties |
| Resume parsing | Resumes, CVs | Skills, experience, education, contact info |
| Product attributes | Product descriptions | Category, specs, materials, dimensions |
| Support tickets | Free-text tickets | Issue type, severity, product, sentiment |
| Invoice processing | Scanned invoices | Vendor, line items, totals, dates |
| Medical records | Clinical notes | Diagnoses, medications, procedures |

---

## Architecture

```mermaid
graph TB
    subgraph "Document Intake"
        A1[File Upload API]
        A2[Email Ingestion]
        A3[Database Source]
        A4[Web Crawler]
    end

    subgraph "Pre-Processing"
        B1[Document Parser]
        B2[OCR if needed]
        B3[Chunking]
        B4[Metadata Extraction]
    end

    subgraph "LLM Extraction"
        C1[Prompt Template Selection]
        C2[LLM API Call]
        C3[Response Parsing]
    end

    subgraph "Validation"
        D1[Schema Validation]
        D2[Confidence Scoring]
        D3[Business Rule Checks]
        D4[Cross-field Validation]
    end

    subgraph "Quality Assurance"
        E1[Auto-approve high confidence]
        E2[Human review queue]
        E3[Feedback loop]
    end

    subgraph "Output"
        F1[Structured Database]
        F2[API Access]
        F3[Analytics Dashboard]
    end

    A1 --> B1
    A2 --> B1
    A3 --> B1
    A4 --> B1
    B1 --> B2
    B2 --> B3
    B3 --> B4
    B4 --> C1
    C1 --> C2
    C2 --> C3
    C3 --> D1
    D1 --> D2
    D2 --> D3
    D3 --> D4
    D4 --> E1
    D4 --> E2
    E2 --> E3
    E1 --> F1
    E2 --> F1
    F1 --> F2
    F1 --> F3

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Document Processing

### Parsing

Handle multiple formats:

| Format | Parser | Notes |
|--------|--------|-------|
| PDF | PyMuPDF, pdfplumber | Tables, multi-column |
| DOCX | python-docx | Track changes, comments |
| HTML | BeautifulSoup, trafilatura | Clean boilerplate |
| Images | Tesseract, Azure Vision | OCR for scanned docs |
| Email | mail-parser | Headers, body, attachments |

### Chunking Strategy

Long documents exceed context windows. Chunk intelligently:

```python
class DocumentChunker:
    def chunk(self, document: Document, max_tokens: int = 4000) -> list[Chunk]:
        # Try semantic boundaries first
        if document.has_sections():
            chunks = self.chunk_by_section(document)
        elif document.has_paragraphs():
            chunks = self.chunk_by_paragraph(document)
        else:
            chunks = self.chunk_by_token(document, max_tokens)

        # Ensure each chunk fits in context
        return [self.trim_to_limit(c, max_tokens) for c in chunks]

    def chunk_by_section(self, doc: Document) -> list[Chunk]:
        sections = doc.get_sections()
        chunks = []
        current = Chunk()
        for section in sections:
            if current.token_count + section.token_count > self.max_tokens:
                chunks.append(current)
                current = Chunk()
            current.add(section)
        if current:
            chunks.append(current)
        return chunks
```

**Overlap:** Include 10-20% overlap between chunks to avoid losing context at boundaries.

---

## LLM Extraction

### Prompt Template Design

```python
EXTRACTION_PROMPT = """
Extract the following fields from this document.

Document type: {doc_type}
Document text:
---
{chunk_text}
---

Extract as JSON:
{{
    "field1": {{"value": "...", "confidence": 0.0-1.0}},
    "field2": {{"value": "...", "confidence": 0.0-1.0}},
    ...
}}

Rules:
- If a field is not found, set value to null and confidence to 0.0
- Confidence reflects how certain you are about the extracted value
- For dates, use ISO 8601 format
- For amounts, include currency
"""
```

### Model Selection by Complexity

| Task Complexity | Model | Cost per 1K docs | Latency |
|----------------|-------|------------------|---------|
| Simple (regex-like fields) | GPT-4o-mini | $0.15 | Fast |
| Medium (structured extraction) | GPT-4o | $1.50 | Medium |
| Complex (reasoning required) | Claude Sonnet | $3.00 | Medium |
| Very complex (legal, medical) | Claude Opus | $15.00 | Slow |

**Default:** Start with smaller models, escalate to larger models only when confidence is low.

---

## Batch Processing

### Cost-Effective Scaling

For millions of documents, API costs dominate. Optimize aggressively.

```mermaid
graph TB
    A[1M Documents] --> B[Classifier]
    B --> C["Simple: 60% - 600K docs"]
    B --> D["Medium: 30% - 300K docs"]
    B --> E["Complex: 10% - 100K docs"]

    C --> F["Mini Model: $90"]
    D --> G["Standard Model: $450"]
    E --> H["Premium Model: $1500"]

    F --> I["Total: $2040"]
    G --> I
    H --> I

    I --> J["vs All Premium: $15000"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Savings: 86% cost reduction by routing by complexity.**

### Batching Strategy

```python
class BatchProcessor:
    def __init__(self, batch_size: int = 50, max_concurrent: int = 100):
        self.batch_size = batch_size
        self.semaphore = asyncio.Semaphore(max_concurrent)

    async def process_batch(self, documents: list[Document]) -> list[Result]:
        # Group similar documents for consistent prompting
        grouped = self.group_by_type(documents)

        tasks = []
        for doc_type, docs in grouped.items():
            for batch in self.chunk_list(docs, self.batch_size):
                tasks.append(self.process_group(batch, doc_type))

        return await asyncio.gather(*tasks)

    async def process_group(self, docs: list[Document], doc_type: str) -> list[Result]:
        async with self.semaphore:
            # Use batch API if provider supports it
            if self.provider.supports_batch:
                return await self.provider.batch_complete(docs, doc_type)
            # Otherwise, concurrent individual calls
            return await asyncio.gather(*[
                self.extract(doc, doc_type) for doc in docs
            ])
```

### Caching

Cache extraction results to avoid re-processing:
- **Document hash → result:** Exact duplicate detection
- **Template + similar content → result:** Semantic caching for near-duplicates
- **Partial results:** Cache per-chunk extractions, merge for multi-chunk docs

---

## Quality Assurance

### Confidence Scoring

```python
class QualityGate:
    HIGH_CONFIDENCE = 0.85
    MEDIUM_CONFIDENCE = 0.60

    def route(self, extraction: Extraction) -> str:
        avg_confidence = mean(extraction.field_confidences())

        if avg_confidence >= self.HIGH_CONFIDENCE:
            return "auto_approve"
        elif avg_confidence >= self.MEDIUM_CONFIDENCE:
            return "spot_check"  # Random sample for human review
        else:
            return "full_review"
```

### Validation Rules

```python
VALIDATION_RULES = {
    "invoice": [
        RequiredFields(["vendor", "total", "date"]),
        DateRange("date", max_future_days=0, max_past_days=365),
        SumCheck("line_items", "total", tolerance=0.01),
        CurrencyConsistency(["subtotal", "tax", "total"]),
    ],
    "contract": [
        RequiredFields(["parties", "effective_date"]),
        DateOrder("effective_date", "termination_date"),
        PartyCount(min=2),
    ]
}
```

### Human Review Interface

Priority queue sorted by:
1. Low confidence extractions
2. High-value documents (large contracts, VIP customers)
3. New document types (model hasn't seen before)
4. Random sample for quality monitoring

---

## Schema Evolution

### Adding New Fields

```python
class SchemaVersion:
    v1 = {"vendor": str, "total": float, "date": str}
    v2 = {**v1, "payment_terms": str, "line_items": list}
    v3 = {**v2, "currency": str, "tax_id": str}
```

Migration strategy:
- New fields are optional by default
- Backfill old documents on-demand (re-process when accessed)
- Prompt templates are versioned alongside schemas
- Extraction results include schema version

### Changing Requirements

When business needs change:
1. Update schema (add optional fields)
2. Update prompt template (version bump)
3. Re-process affected documents (batch job)
4. Validate new extractions
5. Promote new schema version

---

## Comparison with Traditional NLP

| Aspect | Traditional NLP | LLM Pipeline |
|--------|----------------|--------------|
| Setup time | Weeks (training) | Hours (prompting) |
| Format variation | Poor (needs retraining) | Good (handles naturally) |
| Accuracy on simple tasks | High | High |
| Accuracy on complex tasks | Medium | High |
| Cost per document | Very low | Medium |
| Latency | Very low | Medium |
| Maintenance | High (retraining) | Low (prompt updates) |

**Hybrid approach:** Use traditional NLP for simple, high-volume extraction (regex, NER). Use LLMs for complex, variable documents.

---

## Interview Tips

**Start with:** "The core challenge is balancing extraction quality with cost at scale. I'd design a tiered system that routes documents to the right model based on complexity."

**Key decisions to discuss:**
1. How to route documents to models (classifier vs confidence-based escalation)
2. Chunking strategy for long documents (semantic vs fixed-size)
3. When to use human review vs automated approval

**Common follow-ups:**
- "How do you handle a new document type?" → Few-shot examples in prompt, start with human review, gradually automate
- "What about hallucinated extractions?" → Confidence scoring + validation rules + cross-field consistency checks
- "How do you measure pipeline quality?" → Extraction accuracy, human review rate, cost per correct extraction

**Anti-patterns to mention:**
- Using the most expensive model for all documents (wasteful)
- No validation layer (LLMs hallucinate structured data)
- Processing everything through LLMs (regex works fine for simple patterns)
- No feedback loop (human corrections should improve the system)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How much cost savings does routing documents by complexity achieve compared to using the premium model for all documents?", "options": ["50% reduction", "70% reduction", "86% reduction", "95% reduction"], "correct": 2, "explanation": "By classifying documents into simple (60%, mini model), medium (30%, standard model), and complex (10%, premium model), the system achieves 86% cost reduction — $2,040 vs $15,000 for processing 1M documents with all premium models."}, {"question": "What is the recommended chunking strategy for documents that exceed context windows?", "options": ["Fixed-size token splitting at exactly 4000 tokens", "Semantic boundaries first (sections, paragraphs), with 10-20% overlap between chunks", "Split by sentence boundaries with no overlap", "Process the entire document in a single LLM call using a large context model"], "correct": 1, "explanation": "Intelligent chunking tries semantic boundaries first (sections, then paragraphs), ensuring each chunk fits the context limit. Including 10-20% overlap between chunks prevents losing context at boundaries, which is critical for maintaining extraction quality."}, {"question": "What confidence threshold triggers full human review in the quality gate?", "options": ["Below 0.95", "Below 0.85", "Below 0.60", "Below 0.30"], "correct": 2, "explanation": "Documents with average confidence below 0.60 are routed to full review. Those between 0.60-0.85 go to spot-check (random sampling), and those above 0.85 are auto-approved. This tiered approach focuses human effort where it&#39;s most needed."}, {"question": "Why does the LLM extraction prompt include a confidence field for each extracted value?", "options": ["To reduce token usage by allowing null values", "To enable the quality gate to route low-confidence extractions for human review", "To make the prompt more structured for the LLM", "To comply with regulatory requirements"], "correct": 1, "explanation": "Confidence scores enable the quality gate to make routing decisions — high-confidence extractions are auto-approved, medium ones are spot-checked, and low-confidence ones get full human review. This creates an efficient human-in-the-loop system."}, {"question": "What is the recommended overlap percentage between document chunks?", "options": ["0% — chunks should be completely separate", "5%", "10-20%", "50%"], "correct": 2, "explanation": "10-20% overlap between chunks ensures that information at chunk boundaries isn&#39;t lost. Without overlap, a sentence split across two chunks might be missed by the extraction model. Too much overlap wastes tokens and can cause duplicate extractions."}]'></div>
