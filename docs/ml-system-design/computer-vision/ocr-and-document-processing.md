# OCR and Document Processing

> **Problem**: Design a system to process receipts, invoices, and forms — extracting structured data (vendor, date, line items, totals) from unstructured document images, handling varied layouts, and supporting both template-based and template-free extraction.

## Requirements

### Functional
- Extract text from document images (receipts, invoices, forms, IDs)
- Parse structured fields: vendor name, date, line items, total, tax
- Handle varied layouts (different vendors, different form templates)
- Support multiple document types: receipts, invoices, tax forms, IDs, contracts
- Table extraction from documents
- Handwriting recognition (for forms with handwritten fields)

### Non-Functional
- **Scale**: 10M+ documents/day
- **Latency**: < 2s per document end-to-end
- **Accuracy**: Field-level accuracy > 0.95 for receipts; > 0.90 for invoices
- **Language**: Support English + top 10 business languages
- **Availability**: 99.9% uptime

## Architecture Overview

```mermaid
flowchart TB
    subgraph Input
        A[Document Image<br/>photo, scan, PDF] --> B[Document Preprocessor]
    end

    subgraph Preprocessing
        B --> C[Deskew & Denoise<br/>image cleanup]
        C --> D[Document Classifier<br/>receipt, invoice, form, ID]
        D --> E[Layout Analysis<br/>region detection]
    end

    subgraph OCR Pipeline
        E --> F[Text Detection<br/>CRAFT / DBNet]
        F --> G[Text Recognition<br/>TrOCR / PaddleOCR]
        G --> H[Post-Processing<br/>spell correction, normalization]
    end

    subgraph Extraction
        H --> I{Extraction Method}
        I -->|Template-based| J[Template Matching<br/>known layouts]
        I -->|Template-free| K[Key-Value Extraction<br/>NER / relation model]
        I -->|VLM-based| L[Vision-Language Model<br/>GPT-4V / LLaVA]
        J & K & L --> M[Structured Output<br/>JSON with confidence scores]
    end

    subgraph Validation
        M --> N[Business Rule Validation<br/>totals match, dates valid]
        N --> O{Passes validation?}
        O -->|Yes| P[Return Structured Data]
        O -->|No| Q[Human Review Queue]
    end
```

## OCR Pipeline

### Text Detection

| Model | Architecture | Speed | Accuracy |
|-------|-------------|-------|----------|
| CRAFT | Character Region Awareness | ~30ms | Excellent for arbitrary text |
| DBNet | Differentiable Binarization | ~20ms | Fast, good accuracy |
| EAST | Efficient and Accurate ST | ~15ms | Legacy, decent accuracy |
| TextFuseNet | Multi-level feature fusion | ~50ms | Best for curved text |

### Text Recognition

| Model | Architecture | Speed | Accuracy |
|-------|-------------|-------|----------|
| TrOCR | Transformer encoder-decoder | ~50ms/line | State-of-the-art |
| PaddleOCR | CRNN + attention | ~10ms/line | Fast, good accuracy |
| EasyOCR | CRNN + CTC | ~15ms/line | Open source, multi-language |
| Tesseract 5 | LSTM-based | ~20ms/line | Legacy, widely used |
| Cloud Vision API | Proprietary | ~200ms/page | Best accuracy, expensive |

### OCR Post-Processing

| Step | What It Does | Example |
|------|-------------|---------|
| Spell correction | Fix OCR errors | "lnvoice" → "Invoice" |
| Number normalization | Standardize formats | "1,234.56" vs "1.234,56" |
| Date parsing | Normalize date formats | "01/02/23" → "2023-01-02" |
| Currency detection | Identify currency symbols | "$", "€", "¥" |
| Line item alignment | Match quantities with items | "2x Widget" → {item: "Widget", qty: 2} |

## Layout Analysis

### Region Detection

```mermaid
flowchart LR
    A[Document Image] --> B[Layout Model<br/>Detectron2 / LayoutLM]
    B --> C[Regions]
    C --> D[Header Region<br/>vendor, logo, address]
    C --> E[Line Items Region<br/>table of products/services]
    C --> F[Summary Region<br/>subtotal, tax, total]
    C --> G[Footer Region<br/>payment info, terms]
```

### Layout Models

| Model | Input | Output | Best For |
|-------|-------|--------|----------|
| Detectron2 (Layout) | Image | Region bounding boxes | General document layout |
| LayoutLMv3 | Image + text | Semantic regions + relations | Understanding document structure |
| DocFormer | Image + text | Multi-modal features | Complex layouts |
| Table Transformer | Image | Table structure (rows, cols) | Table extraction |

## Key-Value Extraction

### Template-Based vs Template-Free

| Approach | How It Works | Pros | Cons |
|----------|-------------|------|------|
| Template-based | Match against known layouts (coordinate rules) | Very fast, high accuracy for known templates | Breaks on new layouts |
| Template-free (NER) | Sequence labeling on OCR text | Handles any layout | Needs training data |
| Template-free (relation) | Extract key-value pairs via relation model | More flexible | Complex to train |
| VLM-based | Ask a vision-language model to extract fields | Zero-shot, handles any layout | Slow, expensive |

### Template-Free Extraction Model

```
OCR output:
  "ACME Corp"
  "Date: 01/15/2024"
  "Item          Qty    Price"
  "Widget A       2     $10.00"
  "Widget B       1     $25.00"
  "Subtotal:           $45.00"
  "Tax:                 $3.60"
  "Total:              $48.60"

Model output:
  {
    "vendor": "ACME Corp",
    "date": "2024-01-15",
    "line_items": [
      {"name": "Widget A", "qty": 2, "unit_price": 10.00, "total": 20.00},
      {"name": "Widget B", "qty": 1, "unit_price": 25.00, "total": 25.00}
    ],
    "subtotal": 45.00,
    "tax": 3.60,
    "total": 48.60
  }
```

### Extraction Architectures

| Architecture | Method | Accuracy | Speed |
|-------------|--------|----------|-------|
| BERT + NER | Token classification on OCR text | High | Fast |
| LayoutLMv3 | Multi-modal (text + layout + image) | Highest | Medium |
| Donut | End-to-end (image → structured output) | High | Medium |
| GPT-4V / Claude | VLM prompting | Good zero-shot | Slow |

## Table Extraction

### Table Detection and Structure Recognition

```mermaid
flowchart LR
    A[Document Image] --> B[Table Detector<br/>region detection]
    B --> C[Table Structure Model<br/>rows, columns, cells]
    C --> D[Cell Content Recognition<br/>OCR per cell]
    D --> E[Table Reconstruction<br/>row-column mapping]
    E --> F[Structured Table<br/>CSV / JSON]
```

### Table Extraction Models

| Model | What It Does | Approach |
|-------|-------------|----------|
| Table Transformer | Detect tables + recognize structure | End-to-end transformer |
| CascadeTabNet | Table detection + structure | Cascade object detection |
| PubTables-1M | Table structure recognition | Trained on 1M tables |
| GPT-4V | Direct table extraction from image | Zero-shot VLM |

## VLM-Based Approach

### When to Use Vision-Language Models

| Scenario | Use VLM? | Reasoning |
|----------|----------|-----------|
| High-volume, known layouts | No | Template or fine-tuned model is faster/cheaper |
| Varied layouts, small volume | Yes | Zero-shot handles any format |
| Handwritten forms | Yes | VLMs handle handwriting well |
| Complex multi-page documents | Yes | VLMs understand document flow |
| Real-time, high throughput | No | Too slow and expensive |

### VLM Prompt Design

```
System: Extract structured data from this receipt/invoice image.
Return JSON with fields:
- vendor_name, vendor_address
- date (ISO format)
- line_items: [{description, quantity, unit_price, total}]
- subtotal, tax, total
- currency

If a field is not found, set it to null.
```

**Interview tip**: VLMs are great for prototyping and handling edge cases, but too expensive for high-volume production. Propose a hybrid: fine-tuned model for bulk processing, VLM for complex/ambiguous documents.

## ID Verification

### ID Processing Pipeline

```mermaid
flowchart LR
    A[ID Document Image] --> B[Document Type Classifier<br/>passport, driver's license, national ID]
    B --> C[Face Detection<br/>extract portrait photo]
    B --> D[OCR<br/>extract text fields]
    C --> E[Face Matching<br/>compare with selfie]
    D --> F[Field Extraction<br/>name, DOB, ID number]
    E & F --> G[Verification Decision]
    G --> H{Match + Valid?}
    H -->|Yes| I[Approved]
    H -->|No| J[Manual Review]
```

### Anti-Spoofing

| Attack Type | Detection Method |
|-------------|-----------------|
| Printed copy | Texture analysis, moiré pattern detection |
| Screen display | Screen reflection detection, refresh rate analysis |
| Digital manipulation | Metadata analysis, tampering detection model |
| Mask / 3D print | Liveness detection, depth estimation |

## Evaluation

### Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| Character Error Rate (CER) | Character-level errors in OCR | < 2% |
| Word Error Rate (WER) | Word-level errors in OCR | < 5% |
| Field-level Accuracy | Correct extraction per field | > 0.95 (receipts), > 0.90 (invoices) |
| Document-level Accuracy | All fields correct on a document | > 0.85 |
| Table Extraction F1 | Correct cell content + structure | > 0.90 |
| End-to-end Latency | Full pipeline time | < 2s |

### Error Analysis

| Error Type | Example | Mitigation |
|-----------|---------|------------|
| OCR errors | "0" read as "O" in total | Post-processing, business rules |
| Layout confusion | Address mistaken for vendor name | Layout-aware models |
| Line item misalignment | Wrong quantity matched to item | Table structure recognition |
| Handwriting errors | Illegible handwritten fields | VLM fallback, human review |

## Interview Tips

1. **Start with document type**: Receipts, invoices, forms, and IDs have different complexity levels. Clarify before designing.

2. **OCR is just the first step**: The real challenge is structured extraction from OCR output. Discuss the key-value extraction pipeline.

3. **Template-based vs template-free**: Template-based is fast and accurate for known layouts but doesn't scale. Template-free (NER/relation models) handles any layout but needs training data. Propose a hybrid.

4. **VLMs are the modern approach**: Mention GPT-4V / Claude for zero-shot extraction, but be clear about cost and latency trade-offs.

5. **Table extraction is a common follow-up**: Many documents have tables (invoices, financial statements). Discuss table detection, structure recognition, and cell content extraction.

6. **Validation is critical**: Business rules (subtotal + tax = total, date is valid, amounts are positive) catch OCR errors that models miss. Always propose a validation layer.

7. **Human-in-the-loop is essential**: No OCR system is 100% accurate. Design the review queue and feedback loop for continuous improvement.
