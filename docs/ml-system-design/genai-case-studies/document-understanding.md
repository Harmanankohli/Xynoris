---
title: "Design a Document Understanding System"
tags:
  - genai
  - document-understanding
  - ocr
  - information-extraction
  - vision-language-model
  - structured-output
last_reviewed: 2026-07
---

# Design a Document Understanding System

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Vision-Language Models](../../genai/multimodal/vision-language-models.md)

???+ eli5 "🧸 Explain Like I'm 5"
    A document understanding system reads a photo of an invoice and returns structured JSON — vendor, date, line items, total — without a human typing it. The trick is that invoices from different companies look completely different, so you can't hard-code the field locations. Modern systems use vision-language models that understand both what the text says and where it appears on the page, then validate the output against business rules (does the subtotal plus tax actually equal the total?).

## Problem Statement

> **Interviewer prompt:** Design a system that extracts structured data from unstructured documents — invoices, contracts, medical records, tax forms. The system must classify document types, extract key fields with high accuracy, handle diverse layouts, validate extracted data against schemas, and route uncertain extractions to human reviewers. Target: process millions of documents per month with >95% field-level accuracy.

## Clarifying Questions to Ask

- **Document types**: How many distinct document types? Are layouts relatively consistent (invoices) or highly variable (contracts)?
- **Accuracy vs. cost**: Is 95% field accuracy sufficient, or do certain fields (dollar amounts, dates) require 99%+?
- **Human-in-the-loop**: Is there an existing review team? What's their capacity and SLA?
- **Compliance**: Are there privacy requirements (HIPAA for medical, PCI for financial)? Must PII be redacted in logs?
- **Input format**: Are documents scanned images, native PDFs, emails, or a mix? What's the average page count?

## High-Level Architecture

```mermaid
graph TD
    A[Document Upload<br/>API / Email / Scan] --> B[Document Classifier]
    B --> C{Document Type}
    C -->|Invoice| D[Invoice Extractor]
    C -->|Contract| E[Contract Extractor]
    C -->|Medical| F[Medical Extractor]
    C -->|Unknown| G[General Extractor]

    D --> H[Schema Validator]
    E --> H
    F --> H
    G --> H

    H -->|Valid| I[Confidence Scorer]
    H -->|Invalid| J[Error Handler<br/>Regenerate or Flag]

    I -->|High confidence| K[Structured Output<br/>JSON / Database]
    I -->|Low confidence| L[Human Review Queue]
    L --> M[Review UI]
    M -->|Approved| K
    M -->|Corrected| N[Feedback Pipeline]
    N --> O[Model Fine-tuning]

    P[PII Redactor] --> B
    Q[Audit Logger] --> K

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **document understanding pipeline** combining classification, extraction, and validation:

1. **Document classification**: Determine the document type (invoice, contract, W-2, lab report, etc.) from the visual layout and content.
2. **Information extraction**: Extract structured fields (name, date, amount, clause) from the document using either traditional OCR+NER or Vision-Language Models (VLMs).
3. **Schema validation**: Verify extracted data conforms to expected formats, ranges, and cross-field constraints.
4. **Confidence scoring**: Assess extraction reliability and route low-confidence results to human review.

### Extraction Approaches

| Approach | Pros | Cons | Best For |
|----------|------|------|----------|
| OCR → Layout → NER | Fast, cheap, well-understood | Struggles with complex layouts | High-volume, consistent layouts |
| VLM direct (GPT-4o, Gemini) | Handles any layout, zero-shot | Expensive, slower | Variable layouts, low volume |
| Template matching | Very fast, deterministic | Brittle to layout changes | Standardized forms (tax, medical) |
| Hybrid (template + VLM fallback) | Balances speed and flexibility | More complex | Production systems |

### Evaluation Metrics

| Metric | Target |
|--------|--------|
| Classification accuracy | >99% |
| Field-level extraction accuracy | >95% |
| Field-level accuracy (critical fields) | >99% |
| Processing latency (per document) | <30 sec |
| Human review rate | <15% |
| Review turnaround time | <4 hours |
| Monthly throughput | 2M+ documents |
| PII redaction recall | >99.5% |

## Step 2: Data

### Document Sources

- **API upload**: REST endpoint for programmatic submission. PDF, PNG, TIFF, JPEG.
- **Email ingestion**: Parse attachments from inbound emails. Handle forwarded chains.
- **Scanner integration**: Batch scan workflows for physical documents.
- **Cloud storage**: Watch S3/GCS buckets for new file arrivals.

### Training Data

- **Classification**: 50K labeled documents across 20+ types. Balanced class distribution.
- **Extraction**: 10K documents per type with human-annotated field bounding boxes and values. Each annotation includes:
  - Field name (e.g., `invoice_date`, `total_amount`)
  - Bounding box coordinates
  - Extracted text value
  - Ground truth value
- **Validation rules**: Schema definitions per document type (field types, ranges, cross-field constraints).

### Document Preprocessing

- **Scan quality**: Auto-rotate, deskew, denoise scanned images. Detect and flag low-quality scans (blurry, too dark).
- **Page splitting**: Multi-page documents split into individual pages. Maintain page ordering.
- **Format conversion**: Convert all inputs to a common format (PNG at 300 DPI for image-based processing, or native text for digital PDFs).

## Step 3: Model

### Document Classifier

- **Model**: EfficientNet-B3 (26M params) fine-tuned on document page images.
- **Input**: First page image resized to 224×224.
- **Output**: Document type label + confidence score.
- **Inference**: ~10ms per image on GPU.
- **Fallback**: If confidence < 0.9, route to the general extractor.

### Extraction: OCR + Layout + NER Pipeline

**Step 1 — OCR**:
- **Engine**: Tesseract 5, PaddleOCR, or Google Document Vision API.
- **Output**: Text with bounding box coordinates per word/line.
- **Accuracy**: >95% character accuracy on clean scans, >85% on noisy scans.

**Step 2 — Layout Analysis**:
- **Model**: LayoutLMv3 (133M params) or DiT (Document Image Transformer).
- **Purpose**: Identify document regions (header, line items, totals, signatures).
- **Output**: Region bounding boxes with labels.

**Step 3 — Field Extraction (NER)**:
- **Model**: LayoutLMv3 fine-tuned on token classification (BIO tags per field).
- **Input**: OCR text + layout coordinates + document type embedding.
- **Output**: Field-value pairs with confidence scores.

### Extraction: VLM Direct Approach

- **Model**: GPT-4o (API) or InternVL2 (self-hosted).
- **Prompt**:

```text
Extract the following fields from this {document_type}:
- vendor_name: string
- invoice_date: date (YYYY-MM-DD)
- total_amount: number
- line_items: array of {description, quantity, unit_price}
- due_date: date (YYYY-MM-DD)

Return as JSON. If a field is not found, set it to null.
```

- **Input**: Document image (base64) or multi-page PDF.
- **Advantages**: Zero-shot extraction, handles novel layouts, no OCR preprocessing needed.
- **Disadvantages**: ~2–5 sec per document, $0.01–0.05 per page, hallucination risk.

### Hybrid Strategy

```python
def extract(document):
    doc_type = classify(document)
    confidence_threshold = 0.95

    if doc_type in STANDARD_TEMPLATES:
        # Fast path: template + OCR
        result = template_extract(document, doc_type)
        if result.confidence > confidence_threshold:
            return result

    # Fallback: VLM extraction
    result = vlm_extract(document, doc_type)
    return result
```

### Schema Validation

Per-document-type validation rules:

```json
{
  "invoice": {
    "invoice_date": {"type": "date", "required": true},
    "total_amount": {"type": "number", "min": 0, "max": 10000000},
    "line_items_total": {"type": "number", "cross_field": "equals(total_amount, sum(line_items))"},
    "vendor_name": {"type": "string", "min_length": 2},
    "due_date": {"type": "date", "after": "invoice_date"}
  }
}
```

- **Validation failures**: Trigger re-extraction with a different approach (OCR → VLM fallback, or vice versa).
- **Cross-field checks**: `sum(line_item_totals) == total_amount`, `due_date > invoice_date`.

## Step 4: Serving & Inference

### Processing Flow

```text
Document arrives (2M/month, ~700K/day, ~8 docs/sec sustained, ~50 peak)
  → Preprocessing (rotate, denoise, convert): ~200ms
  → Classification (EfficientNet): ~10ms
  → [Fast path] Template + OCR extraction: ~2 sec
  → [Slow path] VLM extraction: ~3 sec
  → Schema validation: ~50ms
  → Confidence scoring: ~10ms
  → [If high confidence] Store structured output: ~20ms
  → [If low confidence] Queue for human review
  → Audit logging (async): ~10ms
  → Total: <3 sec (fast path), <5 sec (slow path)
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Documents per month | 2,000,000 |
| Documents per second (avg) | 8 |
| Documents per second (peak) | 50 |
| Pages per document (avg) | 3 |
| Extraction workers (GPU) | 20 |
| OCR workers (CPU) | 30 |
| VLM API calls (fallback) | ~30% of docs |
| Human review queue | ~15% of docs |
| Storage per document | ~50KB (structured JSON + audit log) |

### Infrastructure

- **Preprocessing**: CPU workers (30 pods) for image processing and OCR.
- **Classification + NER**: GPU workers (20 × A10G) for LayoutLMv3 inference.
- **VLM calls**: API-based (GPT-4o) with rate limiting. Self-hosted fallback for cost control.
- **Queue**: Kafka for document ingestion. Separate queues for fast-path and slow-path processing.
- **Storage**: PostgreSQL for structured outputs. S3 for original documents and audit logs.
- **Review UI**: Web-based annotation tool with side-by-side document view and extracted field editing.

!!! warning "Hallucination in VLM Extraction"
    VLMs can "hallucinate" field values that look plausible but are wrong (e.g., generating a reasonable-looking date that doesn't appear in the document). Always validate VLM outputs against the source document. Use bounding box grounding — require the VLM to cite the page region where each field was found.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Classification**: 5K test documents. Target: >99% accuracy.
- **Extraction**: 2K annotated documents per type. Measure field-level precision, recall, and F1.
- **Critical fields**: Separate metrics for high-stakes fields (dollar amounts, dates, names). Target: >99% accuracy.
- **Latency**: Measure p50/p95/p99 processing time per document type.

### Human Review Analysis

- **Review rate**: Track % of documents routed to human review. Target: <15%.
- **Correction rate**: % of reviewed documents that require correction. High correction rate indicates model quality issues.
- **Review turnaround**: Time from queue entry to completion. Target: <4 hours.
- **Feedback loop**: Corrections feed into model retraining. Monthly retraining on corrected examples.

### Continuous Improvement

- **Error taxonomy**: Classify extraction errors (OCR error, layout misinterpretation, field confusion, hallucination). Address each category differently.
- **Template updates**: When document layouts change (new invoice template from a vendor), update the template matcher.
- **Active sampling**: Prioritize reviewing documents where the model is uncertain (confidence 0.7–0.9) for maximum learning value.

## Step 6: Edge Cases & Scale

### Multi-Page Documents

- Contracts and medical records can be 10–100+ pages.
- **Strategy**: Process pages in parallel. Use cross-page context for fields that span pages (e.g., "continued on next page" tables).
- **Summary extraction**: For contracts, use the LLM to generate a structured summary of key clauses after extracting per-page fields.

### Handwritten Documents

- Handwriting requires specialized OCR (Google Handwriting Recognition, TrOCR).
- **Strategy**: Detect if document contains handwriting (CNN classifier). Route to handwriting-specific pipeline.
- **Accuracy**: Handwritten fields have lower extraction accuracy (~80%). Always route to human review.

### Degraded Documents

- Stained, torn, or faded documents have poor OCR accuracy.
- **Strategy**: Run a quality check on the preprocessed image. If quality score < threshold, request a re-scan or route to human review with a quality warning.

### PII Redaction & Compliance

- **Detection**: NER model for PII (names, SSN, DOB, addresses) + regex for structured PII.
- **Redaction**: Replace PII with masked placeholders in logs and audit trails.
- **Retention**: Original documents retained per compliance policy (7 years for financial, per HIPAA for medical).
- **Access control**: Role-based access to document data. Audit all access.

### Scaling to Millions

- **Horizontal scaling**: Stateless workers behind a message queue. Auto-scale based on queue depth.
- **Priority queues**: Rush orders (SLA-bound documents) get priority processing.
- **Batch processing**: Non-urgent documents processed in overnight batches at lower cost.

## Common Mistakes

1. **No human-in-the-loop**: Automated extraction is never 100% accurate. Without human review for uncertain cases, errors propagate to downstream systems.
2. **Ignoring layout**: Pure text extraction loses spatial information (tables, columns, headers). Always use layout-aware models.
3. **One model for all document types**: Invoices and contracts have fundamentally different structures. Use type-specific extractors with a common backbone.
4. **No validation layer**: Extracted data without schema validation leads to downstream errors (wrong dates, negative amounts, mismatched totals).
5. **Treating VLM as ground truth**: VLMs hallucinate. Always cross-validate VLM outputs against OCR text or require bounding box grounding.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | Millions/month, diverse layouts, >95% accuracy, human review |
| 3–7 min | Pipeline Architecture | Classify → extract → validate → confidence score → route |
| 7–11 min | Extraction Approaches | OCR+Layout+NER vs. VLM direct. Hybrid strategy |
| 11–15 min | Model Design | LayoutLMv3 for NER, GPT-4o for VLM fallback, EfficientNet for classification |
| 15–19 min | Schema Validation | Per-type schemas, cross-field checks, re-extraction on failure |
| 19–23 min | Scale & Infrastructure | 20 GPU workers, Kafka queues, fast/slow path separation |
| 23–27 min | Human-in-the-Loop | Review queue, correction feedback, active sampling for retraining |
| 27–30 min | Edge Cases | Multi-page, handwriting, degraded docs, PII redaction, compliance |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In a hybrid document extraction system, why does the fast path (template + OCR) run before the VLM fallback?", "options": ["Templates are more accurate than VLMs", "Templates are cheaper but cannot handle novel layouts, so VLM covers the long tail", "VLMs cannot process PDFs", "Templates do not require any preprocessing"], "correct": 1, "explanation": "Template matching is fast and deterministic for standardized layouts, making it ideal as a first pass. However, templates are brittle to layout changes and cannot generalize. The VLM fallback handles variable or unseen layouts at higher cost and latency, so using it only when the template path fails optimizes both speed and coverage."}, {"question": "Why is bounding box grounding recommended when using VLMs for field extraction?", "options": ["It reduces the number of tokens the VLM must process", "It forces the VLM to cite where each value appears, making hallucinated fields detectable", "Bounding boxes improve OCR accuracy on the source document", "It replaces the need for schema validation entirely"], "correct": 1, "explanation": "VLMs can hallucinate plausible-looking field values that do not actually appear in the document. By requiring the model to also output the bounding box region where it found each value, you can verify that the extracted text actually exists at that location. This makes hallucinated extractions detectable and is a critical safeguard for production accuracy."}, {"question": "What is the primary purpose of active sampling in the human review feedback loop?", "options": ["To reduce the total number of documents processed by the system", "To prioritize reviewing documents where model confidence is in the 0.7-0.9 range for maximum learning value", "To ensure every document gets human review before storage", "To balance the review queue evenly across all reviewers"], "correct": 2, "explanation": "Active sampling focuses human review effort on documents where the model is most uncertain (confidence 0.7-0.9), rather than reviewing random documents or only the lowest-confidence ones. Documents in this range are close to the decision boundary, so reviewer corrections provide the highest gradient signal for model retraining. High-confidence documents are likely correct, and very low-confidence ones may be too noisy to learn from efficiently."}, {"question": "Why does the architecture use separate Kafka queues for fast-path and slow-path document processing?", "options": ["To comply with data residency regulations for different document types", "To allow independent scaling and prevent slow VLM processing from blocking fast template extraction", "To segregate PII-containing documents from non-PII documents", "To enable different retention policies for different document types"], "correct": 1, "explanation": "Separate queues decouple the fast path (template + OCR, ~2 sec) from the slow path (VLM fallback, ~3-5 sec). Without separation, a burst of complex documents requiring VLM processing would queue up and increase latency for simple template-matched documents. Independent queues allow each path to scale its worker pool separately and maintain consistent latency SLAs."}, {"question": "In the schema validation step, what happens when a cross-field constraint like sum(line_items) == total_amount fails?", "options": ["The document is immediately routed to human review", "The system logs the error and discards the document", "The system triggers re-extraction using a different approach (e.g., switching from OCR to VLM or vice versa)", "The validation failure is ignored if the field-level confidence scores are above 0.9"], "correct": 2, "explanation": "When cross-field validation fails, the system assumes the extraction error may be systematic (e.g., the OCR pipeline misread a digit). Rather than immediately escalating to human review, it re-extracts using the alternative approach — if the fast path failed, it falls back to VLM, and vice versa. This automated retry can resolve many validation failures without human intervention, keeping the review rate below the 15% target."}]'></div>

<div class="flashcard-deck" data-deck-id="document-understanding" data-cards='[{"front": "Why does a hybrid system run template + OCR before VLM fallback?", "back": "Templates are fast and deterministic for standardized layouts. VLM fallback handles variable or unseen layouts at higher cost and latency. Using VLM only when template fails optimizes speed and coverage."}, {"front": "Why is bounding box grounding recommended when using VLMs for field extraction?", "back": "It forces the VLM to cite where each value appears on the page, making hallucinated fields detectable. If a value does not actually exist at the cited location, it can be rejected."}, {"front": "What is the purpose of active sampling in the human review feedback loop?", "back": "It prioritizes reviewing documents where model confidence is in the 0.7-0.9 range for maximum learning value, focusing human effort on cases that most improve model accuracy."}, {"front": "What are the three extraction approaches compared in the document understanding system?", "back": "OCR + Layout + NER (fast, cheap, struggles with complex layouts), VLM direct (handles any layout, zero-shot but expensive), and hybrid template + VLM fallback (balances speed and flexibility)."}, {"front": "How does the system handle multi-page documents like contracts?", "back": "Pages are processed in parallel with cross-page context for fields that span pages. For contracts, an LLM generates a structured summary of key clauses after per-page field extraction."}, {"front": "What cross-field validation checks does the schema validator perform?", "back": "Checks include type validation, range constraints, required fields, cross-field equality (sum of line items equals total), and temporal ordering (due date after invoice date)."}]'></div>

