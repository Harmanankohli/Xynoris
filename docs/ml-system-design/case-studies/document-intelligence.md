---
title: Design a Document Intelligence System
tags:
  - ml-system-design
  - case-studies
  - document-intelligence
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Design a Document Intelligence System

???+ eli5 "🧸 Explain Like I'm 5"
    Document intelligence turns unstructured PDFs and scanned forms into structured data. Feed in an invoice → get back vendor name, amount, date, line items as a JSON object. Feed in a contract → extract clauses, parties, dates, obligations. The system combines OCR (reading text from images), NLP (understanding what it means), and structured extraction (putting it in the right fields). At 10 million documents a day, this replaces enormous amounts of manual data entry.

## Problem Statement

Design a document intelligence system for an enterprise platform that processes 10M+ documents per day (contracts, invoices, forms, reports, emails). The system must extract structured information, classify document types, answer questions about document content, and enable semantic search across the document corpus. Processing latency for individual documents must be under 5 seconds, and the search system must handle 5K QPS.

## Clarifying Questions to Ask

- **Document types**: What types of documents are we processing? Structured (invoices, forms), semi-structured (contracts, reports), or unstructured (emails, notes)? Each requires different extraction strategies.
- **Information extraction**: What specific fields need to be extracted? Fixed schema (invoice number, date, total) or open-ended entity extraction?
- **Question answering**: Is QA over single documents or across the full corpus? Are questions factual ("What is the termination date?") or analytical ("Summarize all obligations")?
- **Multilingual**: Are documents in a single language or multiple languages? Do we need cross-lingual search?
- **Compliance**: Are there PII/PHI redaction requirements? Data residency constraints?

## High-Level Architecture

```mermaid
graph LR
    A[Document Upload] --> B[Document Ingestion Pipeline]
    B --> C[Document Parser<br/>Layout + OCR]
    C --> D[Document Type<br/>Classifier]
    D --> E[Information<br/>Extraction Pipeline]
    D --> F[Embedding<br/>Generator]
    
    E --> G[Structured Data<br/>Store]
    F --> H[Vector Index<br/>Qdrant/Pinecone]
    F --> I[Elasticsearch<br/>Full-Text Index]
    
    J[Search Query] --> K[Query Processor]
    K --> H
    K --> I
    K --> L[Hybrid Search<br/>Fusion]
    L --> M[Search Results]
    
    N[Question] --> O[QA Pipeline<br/>RAG]
    O --> H
    O --> P[LLM Answer<br/>Generation]
    P --> Q[Answer + Citations]
    
    G --> R[Analytics<br/>Dashboard]
    
    S[Feedback Loop] --> T[Model Retraining]
    T --> D
    T --> E

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **multi-task system** combining several ML problems:

1. **Document classification**: Multi-class classification (document type: contract, invoice, form, report, email, memo).
2. **Information extraction**: Named entity recognition (NER) + relation extraction for structured field extraction.
3. **Document question answering**: Extractive QA (find the answer span in the document) or generative QA (synthesize an answer from the document).
4. **Semantic search**: Dense retrieval over document embeddings with cross-encoder reranking.

### Objective Functions

- **Classification**: Cross-entropy over document types.
- **Information extraction**: Token-level cross-entropy for NER (BIO tagging scheme), plus relation extraction loss for field linking.
- **QA**: Span extraction loss (start/end token prediction) for extractive QA. For generative QA, standard autoregressive loss.
- **Search**: Contrastive loss (InfoNCE) for learning document embeddings. LambdaMART for reranking.

### Evaluation Metrics

| Task | Metrics |
|------|---------|
| Classification | Accuracy, F1 per class, confusion matrix |
| Information Extraction | Field-level F1, exact match rate per field type |
| QA | F1 / Exact Match (SQuAD-style), human evaluation for answer quality |
| Search | NDCG@10, MRR, Recall@100 |
| End-to-end | Processing latency, throughput, user satisfaction |

## Step 2: Data

### Data Sources

- **Document corpus**: 10M+ documents/day. Formats: PDF, Word, scanned images, emails (EML/MSG), HTML. Average document: 5-20 pages.
- **Ground truth labels**: 500K+ documents with human-annotated types, extracted fields, and QA pairs.
- **Layout annotations**: Bounding boxes for text blocks, tables, figures, headers. Available for ~100K documents from layout annotation tools.
- **User feedback**: Search click-through data, QA answer ratings (thumbs up/down), extraction correction logs.

### Feature Engineering

- **Text features**: Full document text, paragraph-level text, sentence-level text, token-level features.
- **Layout features**: Bounding box coordinates, font size, font style (bold/italic), relative position on page, text block type (header, body, footer, table cell).
- **Visual features**: Page image (for scanned documents), CNN-extracted visual features per region.
- **Structural features**: Document length, number of pages, presence of tables, presence of signatures, section headers.
- **Metadata features**: File type, creation date, author, document language.

### Labeling

- **Document type**: Human-labeled for 500K documents. Active learning to select the most informative documents for labeling.
- **Information extraction**: Field annotations (entity + value + bounding box) for 200K documents across 10 document types.
- **QA pairs**: 1M question-document-answer triples. Generated via a combination of human annotation and LLM-assisted generation with human verification.

## Step 3: Model

### Document Parsing & Layout Understanding

- **Model**: LayoutLMv3 (Microsoft) — a multimodal transformer that jointly encodes text, layout, and image.
  - **Why LayoutLMv3**: State-of-the-art on document understanding benchmarks. Handles text + spatial layout + visual features in a unified architecture. Works for both scanned and digital documents.
  - **Architecture**: 24-layer transformer, 340M parameters. Text tokens enriched with 2D position embeddings (bounding box coordinates). Visual features from a CNN/ ViT backbone.
  - **Fine-tuning tasks**: Document classification (CLS token → softmax), NER (token-level BIO tags), key-value extraction (linking fields to values via relation extraction).

### Document Classification

- **Model**: Fine-tuned LayoutLMv3 with a classification head on the [CLS] token.
- **Performance**: ~97% accuracy on 10 document types.
- **Inference**: ~200ms per page on GPU.

### Information Extraction (NER + Relation Extraction)

- **Model**: Fine-tuned LayoutLMv3 with token-level BIO tagging for NER, plus a relation extraction head for linking entities (e.g., linking "Invoice Number" label to "INV-2024-1234" value).
- **Fields extracted**: ~30 fields across all document types (dates, amounts, parties, addresses, terms, etc.).
- **Performance**: ~92% field-level F1 across all document types. >95% for well-structured types (invoices), ~85% for unstructured types (contracts).
- **Table extraction**: Dedicated table detection model (CascadeTabNet) + table structure recognition (table-transformer). Extracts tables as structured CSV/JSON.

### Question Answering (RAG Pipeline)

- **Retrieval**: Dense retrieval using document chunk embeddings (E5-Large, 335M params). Each document chunked into 512-token segments with 128-token overlap. Embeddings stored in a vector database (Qdrant).
- **Reranking**: Cross-encoder (MiniLM-L6, 22M params) reranks top-20 retrieved chunks by relevance to the question.
- **Answer generation**: Fine-tuned LLM (Llama-3-8B or Mistral-7B) with the top-5 chunks as context. Generates an answer with citations (page number, paragraph reference).
- **Why RAG over fine-tuning**: Documents change daily. Fine-tune your LLM on the corpus and you'll retrain every time a document updates. RAG separates retrieval from generation — the retrieval index updates in real-time, the LLM stays fixed. That's the difference between a system that scales and one that doesn't.

### Semantic Search

- **Embedding model**: E5-Large (335M params) fine-tuned on document retrieval pairs. Produces 1024-d embeddings per chunk.
- **Indexing**: 100M+ document chunks indexed in Qdrant (or Pinecone). ANN search with HNSW index.
- **Reranking**: Cross-encoder reranks top-20 results. Adds ~15ms but significantly improves precision.

## Step 4: Serving & Inference

### Document Processing Pipeline

```text
Document upload (10M/day ≈ 115 docs/sec)
  → Document parsing (OCR + layout extraction): ~1-2 sec/page
  → Document classification: ~200ms
  → Information extraction (NER): ~300ms per page
  → Embedding generation: ~100ms per chunk
  → Index into vector DB + Elasticsearch
  → Store extracted fields in structured DB
  → Total per document (5 pages avg): ~5 sec
```

### Search & QA Serving

```text
Search query (5K QPS)
  → Query embedding: ~5ms
  → Vector search (Qdrant HNSW): ~10ms for top-100
  → Full-text search (Elasticsearch): ~10ms for top-100
  → Hybrid fusion (RRF): ~2ms
  → Cross-encoder reranking (top-20): ~15ms
  → Total: ~40ms p99

Question answering
  → Query embedding + retrieval: ~15ms
  → Reranking: ~15ms
  → LLM generation (8B params, 5 context chunks): ~500ms
  → Total: ~600ms p99
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Documents processed/day | 10M |
| Pages processed/day | 50M (avg 5 pages/doc) |
| Document processing latency | <5 sec per document |
| Search QPS | 5K |
| Search latency p99 | 40ms |
| QA latency p99 | 600ms |
| Document chunks indexed | 100M+ |
| Vector index size | 100M × 1024-d = ~400GB |
| Full-text index size | ~500GB |
| Model parameters (LayoutLMv3) | 340M |
| Model parameters (E5-Large) | 335M |
| Model parameters (QA LLM) | 8B |

### Infrastructure

- **Document parsing**: GPU cluster (50 T4 GPUs) for OCR and layout extraction. PaddleOCR for multi-language OCR.
- **ML inference**: Dedicated GPU pods for LayoutLMv3 (NER/classification) and embedding generation.
- **Vector database**: Qdrant cluster (10 nodes, 400GB total). HNSW index with ef_search=128.
- **Elasticsearch**: 20-node cluster for full-text search.
- **QA LLM**: 8B model served via vLLM on 4x A100 GPUs. Quantized (AWQ 4-bit) for cost efficiency.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Classification**: Accuracy and per-class F1 on a held-out set of 50K labeled documents.
- **NER**: Field-level F1 on 10K annotated documents. Segment by document type.
- **QA**: F1/EM on a 5K QA pair test set. Human evaluation for answer quality (fluency, accuracy, citation correctness) on 500 pairs.
- **Search**: NDCG@10 on 10K human-judged query-document pairs.

### A/B Testing

- **Search quality**: Interleaving experiments (team-draft) to compare retrieval/reranking models.
- **QA quality**: Human evaluation of answers from new vs. old model on 200 questions. Score accuracy, completeness, and hallucination rate.
- **Processing pipeline**: Compare extraction accuracy on a fixed set of 1K documents when deploying new NER models.

### Monitoring

- **Extraction accuracy**: Track field-level accuracy on a daily sample of 100 documents reviewed by humans.
- **Search relevance**: Monitor click-through rate on search results. Alert if CTR drops >5%.
- **QA hallucination**: Run daily checks where the QA model answers questions with known answers. Alert if accuracy drops.

## Step 6: Edge Cases & Scale

### Scanned Documents & OCR Errors

- Scanned documents (20-30% of corpus) have OCR errors. LayoutLMv3's visual features help compensate. Use spell correction as a post-processing step for extracted text.
- For low-quality scans (blurry, skewed), apply image preprocessing (deskewing, binarization, super-resolution) before OCR.

### Multi-Page & Long Documents

- Documents with 50+ pages exceed transformer context limits. Strategy:
  - Page-level processing: classify and extract per page, then aggregate.
  - Sliding window: process 512-token chunks with 128-token overlap.
  - For QA: use retrieval to find the most relevant pages, then run the LLM on those pages only.

### Multilingual Documents

- LayoutLMv3 supports 50+ languages. For languages without fine-tuning data, use zero-shot cross-lingual transfer and augment with machine-translated training data.

### Table Extraction

- Tables in documents (especially invoices and reports) require specialized handling. Use CascadeTabNet for table detection and table-transformer for structure recognition. Extract as structured CSV/JSON.

### Data Privacy & PII

- PII detection model (fine-tuned NER for names, SSNs, addresses, account numbers) runs before storage. Redact or mask PII based on compliance requirements.
- Data residency: ensure documents from EU users are processed and stored in EU-based infrastructure (GDPR compliance).

## Common Mistakes

1. **Text-only extraction ignoring layout**: Document layout carries critical information. "Total: $1,234.56" means different things depending on whether it's in a table, a footer, or a header. Layout-aware models (LayoutLMv3) significantly outperform text-only models.
2. **One model for all document types**: Contracts and invoices have very different structures. A single model underperforms compared to type-specific models. Classify first, then route to specialized extractors.
3. **No feedback loop**: Extraction errors compound. If the system incorrectly extracts "Invoice Date" as "Due Date," downstream processes fail. Log corrections from users and feed them back into training.
4. **Ignoring document quality**: Assuming all documents are clean PDFs. In reality, 20-30% are scanned images with OCR noise. Preprocess aggressively and evaluate on realistic noisy inputs.
5. **Not chunking for search/QA**: Indexing entire documents as single vectors loses fine-grained semantic information. Chunk into 512-token segments for precise retrieval.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem & Requirements | 10M docs/day, 5K QPS search, multi-task: classify, extract, search, QA |
| 3-7 min | Document Parsing | OCR + layout extraction, LayoutLMv3 for multimodal understanding |
| 7-12 min | Information Extraction | NER + relation extraction, 30 fields, field-level F1 ~92% |
| 12-16 min | QA Pipeline | RAG: dense retrieval → cross-encoder rerank → LLM generation with citations |
| 16-20 min | Semantic Search | E5-Large embeddings, Qdrant HNSW, hybrid search (dense + full-text) |
| 20-24 min | Serving & Scale | 115 docs/sec processing, 5K QPS search, 40ms search p99, 600ms QA p99 |
| 24-27 min | Evaluation | Per-task metrics, human evaluation for QA, extraction accuracy monitoring |
| 27-30 min | Edge Cases | Scanned docs, long documents, multilingual, PII redaction |

## Walkthrough

???+ example "Step 1: Requirements"

    Enterprise platform processes 10M documents/day (PDFs, scanned images, Word, emails) averaging 5 pages each — 50M pages/day. Per-document latency <5s. Semantic search handles 5K QPS with p99 latency <40ms. Question answering over single documents and across the full corpus must complete in <600ms. Documents span 50+ languages; 20–30 % are scanned images with OCR noise.

??? example "Step 2: Metrics"

    | Task | Metric | Target |
    |------|--------|--------|
    | Document classification | Accuracy, per-class F1 | > 97 % across 10 types |
    | Information extraction | Field-level F1 | > 92 % overall, > 95 % for invoices |
    | Question answering | F1/EM (SQuAD-style) | > 85 % F1 |
    | Semantic search | NDCG@10, MRR, Recall@100 | NDCG@10 > 0.80 |
    | End-to-end | Processing latency, throughput | <5s/doc, 115 docs/sec |

??? example "Step 3: Data & Features"

    500K+ human-annotated documents with type labels, extracted fields, and QA pairs. Layout annotations (bounding boxes, font metadata) for ~100K documents. **Features:** text tokens + 2D position embeddings (bounding box coordinates) + visual features from CNN backbone — all encoded jointly by LayoutLMv3. Structural features (document length, presence of tables/signatures) and metadata (file type, creation date, author) complement the multimodal representation. 1M QA pairs generated via human annotation + LLM-assisted generation with verification.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[Document Upload] --> B[LayoutLMv3<br/>340M params]
        B --> C[Doc Type<br/>Classifier]
        B --> D[NER Head<br/>BIO tagging]
        B --> E[Relation Extraction<br/>Key-Value]
        C --> F[Type-Specific<br/>Extractor]
        D --> F
        E --> F
        F --> G[Structured Data<br/>30 fields]
        A --> H[E5-Large<br/>Chunk Embedding]
        H --> I[Qdrant Index<br/>100M+ chunks]
        I --> J[RAG QA<br/>Llama-3-8B]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    LayoutLMv3 (24-layer transformer, 340M params) jointly encodes text, layout, and image. Classifier head on [CLS] token (~97 % accuracy). NER uses token-level BIO tagging for 30 field types; relation extraction links fields to values. Table extraction via CascadeTabNet + table-transformer. For QA, E5-Large (335M params) produces 1024-d chunk embeddings indexed in Qdrant (100M+ chunks). Cross-encoder (MiniLM-L6) reranks top-20 chunks; Llama-3-8B generates answer with citations.

??? example "Step 5: Serving & Monitoring"

    Document pipeline: OCR + layout extraction (1–2s/page) → LayoutLMv3 classification (200ms) → NER (300ms/page) → embedding generation (100ms/chunk) → indexing. Search: query embedding (5ms) → vector ANN (10ms) + BM25 (10ms) → RRF fusion → cross-encoder rerank (15ms) → total ~40ms p99. **Monitoring:** field-level accuracy on 100 daily reviewed documents, search CTR (alert if drop >5 %), QA hallucination checks on known-answer questions. PII redaction runs pre-storage. Data residency enforced for GDPR compliance.

<div class="quiz" data-questions='[{"question": "Why is LayoutLMv3 preferred over a text-only model for document intelligence?", "options": ["It jointly encodes text, layout, and visual features, capturing spatial relationships critical for understanding document structure", "It has fewer parameters and is cheaper to deploy", "It supports more languages than text-only models", "It eliminates the need for OCR preprocessing"], "correct": 0, "explanation": "LayoutLMv3 is a multimodal transformer that jointly encodes text tokens, 2D position embeddings (bounding box coordinates), and visual features. This is critical because document layout carries semantic meaning — the same text in a table footer vs. a header has different significance."}, {"question": "In the QA pipeline, why is RAG preferred over fine-tuning the LLM directly on the document corpus?", "options": ["RAG models are always smaller and cheaper to serve", "RAG avoids hallucination completely", "Documents change daily, and RAG does not require retraining the LLM when the corpus changes — the retrieval component stays current via real-time indexing", "RAG produces higher-quality answers than a fine-tuned LLM in all cases"], "correct": 2, "explanation": "RAG separates retrieval from generation. When new documents are added, only the retrieval index is updated, not the LLM weights. This makes the system responsive to daily corpus changes without the cost and latency of retraining a large language model."}, {"question": "What is the purpose of using Reciprocal Rank Fusion (RRF) in the document search system?", "options": ["To compute the final answer for the QA pipeline", "To retrain the embedding model on user click data", "To reduce the dimensionality of document embeddings", "To merge results from dense vector search and full-text Elasticsearch search into a single ranked list"], "correct": 3, "explanation": "RRF fuses the ranked lists from the dense retrieval (vector similarity) and sparse retrieval (Elasticsearch full-text) into a single combined ranking. This hybrid approach captures both semantic similarity and keyword matching, improving overall search quality."}, {"question": "Why are documents chunked into 512-token segments with 128-token overlap before embedding?", "options": ["To comply with the maximum file size limits of vector databases", "To enable precise retrieval of relevant passages rather than losing fine-grained information in whole-document embeddings", "To reduce the total number of vectors stored in the index", "To speed up the OCR processing pipeline"], "correct": 1, "explanation": "Indexing entire documents as single vectors loses fine-grained semantic information. Chunking allows the retrieval system to find and return specific relevant passages. The 128-token overlap ensures that information spanning chunk boundaries is not lost."}, {"question": "What is the primary role of CascadeTabNet in the document intelligence pipeline?", "options": ["Classifying the overall document type", "Generating embeddings for table content", "Detecting the presence and location of tables within a document page", "Extracting relationships between entities across different pages"], "correct": 2, "explanation": "CascadeTabNet is a specialized model for table detection — it identifies where tables appear in a document by predicting bounding boxes. After detection, a separate table-transformer model handles structure recognition to extract the table as structured CSV/JSON data."}]'></div>
