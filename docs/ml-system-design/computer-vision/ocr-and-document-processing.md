---
title: OCR and Document Processing
tags:
  - ml-system-design
  - computer-vision
  - ocr
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# OCR and Document Processing

> **Problem**: Design a system to process receipts, invoices, and forms — extracting structured data (vendor, date, line items, totals) from unstructured document images, handling varied layouts, and supporting both template-based and template-free extraction.

???+ eli5 "🧸 Explain Like I'm 5"
    OCR turns a photo of a receipt into "Vendor: Starbucks, Date: 2026-07-11, Total: 7.50 dollars." First it reads the text from the image, then it understands what each piece of text means in context. The hard part is that invoices from different companies look completely different — one puts the total in the top right, another at the bottom. Modern document AI uses vision-language models to understand layout and content together, without needing a template for each document type.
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
        B --> C["Deskew & Denoise<br/>image cleanup"]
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

linkStyle default stroke:#888,stroke-width:1.5px;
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

linkStyle default stroke:#888,stroke-width:1.5px;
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

```text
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

linkStyle default stroke:#888,stroke-width:1.5px;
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

```text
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
    A[ID Document Image] --> B["Document Type Classifier<br/>passport, driver&#39;s license, national ID"]
    B --> C[Face Detection<br/>extract portrait photo]
    B --> D[OCR<br/>extract text fields]
    C --> E[Face Matching<br/>compare with selfie]
    D --> F[Field Extraction<br/>name, DOB, ID number]
    E & F --> G[Verification Decision]
    G --> H{Match + Valid?}
    H -->|Yes| I[Approved]
    H -->|No| J[Manual Review]

linkStyle default stroke:#888,stroke-width:1.5px;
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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the correct order of stages in a production OCR pipeline for document processing?", "options": ["Text detection, text recognition, post-processing, layout analysis, extraction", "Document classification, layout analysis, text detection, text recognition, extraction, validation", "Text recognition, text detection, extraction, validation, post-processing", "Layout analysis, extraction, text detection, text recognition, validation"], "correct": 1, "explanation": "A production OCR pipeline first classifies the document type, then analyzes its layout to identify regions, detects text regions, recognizes characters, extracts structured fields, and finally validates the output against business rules."}, {"question": "Which model architecture combines text, layout coordinates, and image features for document understanding?", "options": ["TrOCR, which uses a transformer encoder-decoder for character recognition", "CRAFT, which detects character regions using heatmap predictions", "LayoutLMv3, which fuses text, spatial layout, and visual features in a multi-modal transformer", "Tesseract 5, which uses LSTM networks for sequence recognition"], "correct": 2, "explanation": "LayoutLMv3 is specifically designed for document understanding and jointly processes text content, 2D spatial coordinates, and visual features. This multi-modal approach captures both what the text says and where it appears on the page."}, {"question": "When should you choose template-free extraction (NER/relation models) over template-based extraction?", "options": ["When processing high volumes of documents with a single known layout", "When latency requirements are under 100ms per document", "When documents come from many different vendors with varied layouts", "When you need the highest possible accuracy on a fixed set of templates"], "correct": 2, "explanation": "Template-free extraction using NER or relation models handles arbitrary layouts without requiring pre-defined coordinate rules for each template. This is essential when processing documents from diverse sources where layouts vary significantly."}, {"question": "Why are vision-language models (VLMs) like GPT-4V not recommended as the primary extraction method for high-volume production OCR?", "options": ["VLMs cannot understand document structure or table layouts", "VLMs require proprietary training data that is difficult to obtain", "VLMs produce lower accuracy than fine-tuned models on structured extraction tasks", "VLMs are too slow and expensive per document compared to specialized models for high-throughput scenarios"], "correct": 3, "explanation": "While VLMs offer impressive zero-shot extraction capabilities, they require seconds per document and have high API costs, making them impractical for processing millions of documents daily. A hybrid approach uses fine-tuned models for bulk processing and VLMs for complex edge cases."}, {"question": "What is the primary purpose of the business rule validation layer in an OCR extraction pipeline?", "options": ["To retrain the OCR model on documents that fail extraction", "To normalize date formats and currency symbols across different locales", "To verify semantic consistency such as subtotal plus tax equals total, and flag errors the model missed", "To route documents to the correct template-based extractor"], "correct": 2, "explanation": "Business rule validation catches logical errors that statistical models cannot, such as verifying that subtotal plus tax equals the total amount, dates are valid, and amounts are positive. This layer provides a deterministic safety net on top of model predictions."}]'></div>

<div class="flashcard-deck" data-deck-id="ocr-and-document-processing" data-cards='[{"front": "What is the two-stage pipeline for OCR-based document processing?", "back": "Stage 1: Text detection (locate text regions via CRAFT, DBNet) -> Text recognition (recognize characters via CRNN, TrOCR). Stage 2: Document understanding (extract structured fields via layout analysis or VLM)."}, {"front": "How does the system handle varied document layouts without templates?", "back": "Vision-language models (LayoutLM, Donut) understand both visual layout and text content jointly. They learn to find 'total' on the left side and its value on the right without explicit position templates."}, {"front": "What is the challenge of extracting structured data from receipts and invoices?", "back": "Every vendor has a different layout: one puts the total in the top right, another at the bottom. Key-value extraction must identify fields by semantic meaning and spatial relationships, not fixed positions."}, {"front": "How does OCR handle low-quality images (blurry, skewed, low resolution)?", "back": "Preprocessing (deskew, contrast enhancement, super-resolution) improves image quality. Synthetic data augmentation during training (blur, noise, perspective transforms) makes the model robust to real-world image quality."}, {"front": "What is the challenge with handwriting recognition in OCR?", "back": "Handwriting varies dramatically between individuals and across languages. Specialized handwriting models (TrOCR, handwritten text recognition) require large labeled datasets and are less accurate than printed text OCR."}, {"front": "How is document extraction evaluated?", "back": "Field-level accuracy (are extracted vendor name, date, total correct?), character error rate (CER) for OCR, and end-to-end extraction rate (fully correct documents / total documents). Each metric captures different quality aspects."}, {"front": "How does the system handle multi-page and multi-document processing?", "back": "Page separation detection, document boundary detection, and batch processing pipelines. Each page is processed independently, then results are merged at the document level with deduplication and cross-page validation."}]'></div>
