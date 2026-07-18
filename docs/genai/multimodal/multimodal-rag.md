---
title: Multimodal RAG
tags: [multimodal, rag, colpali, clip, blip-2, document-intelligence, ocr, embeddings]
last_reviewed: 2026-07
---

# Multimodal RAG

## TL;DR

Text-only RAG fails when documents contain **charts, tables, diagrams, images, and layouts** that carry meaning — a financial report's bar chart, a medical scan, a technical diagram with spatial annotations. **Multimodal RAG** retrieves and reasons over mixed-modality content. Approaches: **OCR + text extraction** (parse to text, then standard RAG), **image RAG** (embed document pages as images with CLIP/BLIP-2), **hybrid** (combine both). **ColPali** introduced late-interaction retrieval over document page images using a Vision Transformer, achieving state-of-the-art document retrieval without OCR. **BLIP-2** provides multimodal embeddings via a Q-Former that bridges a frozen image encoder and a frozen LLM. Enterprise document intelligence combines layout analysis, table extraction, OCR, and multimodal understanding for production pipelines.

## Intuition

Imagine you're a research assistant asked to find "the quarter with the highest revenue growth" in a 100-page annual report. The answer is in a bar chart on page 47. If you only had the text (OCR'd), you'd get a messy table of numbers without the visual pattern that makes the answer obvious. If you only had the image, you'd need to "read" the chart. Multimodal RAG gives you both — the ability to search across text AND visual content, and to reason over whichever representation best answers the question.

The key insight: **documents are not just text**. Page layout, font sizes, charts, tables, and images are all information. Converting everything to plain text loses this structure. Multimodal RAG preserves it.

## How It Works

### Why Text-Only RAG Fails

| Document Element | Text-Only RAG Problem | Example |
|-----------------|----------------------|---------|
| **Charts/Graphs** | No textual representation of visual trends | Revenue trend line in annual report |
| **Tables** | OCR often mangles structure | Merged cells, complex headers |
| **Diagrams** | Spatial relationships lost in text | Architecture diagrams, flowcharts |
| **Layout** | Reading order ≠ semantic order | Multi-column layouts, sidebars |
| **Images** | Completely lost | Medical scans, product photos |
| **Handwriting** | OCR struggles | Annotated notes, signatures |

### Multimodal Embedding Approaches

**CLIP-based document embeddings**:
- Encode each document page as an image via CLIP's image encoder
- Encode queries via CLIP's text encoder
- Retrieve by cosine similarity

Limitations: CLIP was trained on natural images and captions, not document layouts. It struggles with fine-grained text, small numbers, and spatial relationships.

**BLIP-2 Q-Former**:
- A lightweight Transformer that bridges a frozen image encoder (ViT) and a frozen LLM
- Learns to extract language-relevant visual features
- Can be used as a multimodal embedding model

```mermaid
flowchart LR
    D[Document Page\nas Image] --> VE[Frozen\nViT-E]
    VE --> QF[Q-Former\nLearnable Queries]
    QF --> E[Multimodal\nEmbedding]
    Q["Query: What is the\nrevenue in Q3?"] --> TE[Frozen\nText Encoder]
    TE --> QE[Query\nEmbedding]
    E --> SIM[Cosine\nSimilarity]
    QE --> SIM

linkStyle default stroke:#888,stroke-width:1.5px;
```

### ColPali: Late-Interaction Document Retrieval

ColPali is the state-of-the-art for document retrieval. It uses a Vision Transformer to encode document pages as images and applies **late interaction** (à la ColBERT) for retrieval:

1. **Document encoding**: Each page image → ViT → grid of patch embeddings (not a single vector)
2. **Query encoding**: Text query → text encoder → token embeddings
3. **Late interaction scoring**: For each query token, find the maximum similarity with any document patch. Sum across query tokens.

$$\text{Score}(q, d) = \sum_{i=1}^{|q|} \max_{j \in d} \text{sim}(\mathbf{q}_i, \mathbf{d}_j)$$


The late interaction score sums the maximum similarity between each query token and all document patches.

**Why this works**: Instead of compressing a whole page into one vector (losing fine details), each patch retains its local information. The query "Q3 revenue" can match the specific patch containing that number in a table, even if the page also contains charts, logos, and other text.

???+ eli5 "🧸 Explain Like I'm 5"
    ColPali keeps every patch of a page as its own searchable token instead of squishing the page into one number. Picture a document page as a grid of tiny stickers; ColPali leaves each sticker separate rather than averaging them away. When you search 'Q3 revenue,' every word of your query scans all page stickers (each small patch of the page) and finds its best match; those matches are summed into the final score. So the system can pinpoint the exact corner of the page that answers you, even when the rest is logos and charts.

```mermaid
flowchart TD
    P[PDF Page] --> IMG[Render as Image\n1024×768]
    IMG --> VIT[PaliGemma ViT]
    VIT --> PATCH[Grid of Patch\nEmbeddings 1024×128]
    Q["Query: Q3 revenue\ngrowth rate"] --> TE[Text Encoder]
    TE --> QTOK[Query Token\nEmbeddings]
    PATCH --> LI[Late Interaction\nMaxSim Scoring]
    QTOK --> LI
    LI --> SCORE[Relevance Score]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### OCR vs Image RAG vs Hybrid

| Approach | How it works | Strengths | Weaknesses |
|----------|-------------|-----------|------------|
| **OCR + Text RAG** | Extract text → chunk → embed → retrieve | Works with existing text RAG pipeline, good for dense text | Loses layout, tables mangled, no images |
| **Image RAG** | Embed page images → retrieve visually | Preserves layout, charts, diagrams | Expensive to store/embed, CLIP struggles with text |
| **ColPali** | Late-interaction ViT over page images | Best of both worlds — visual + textual understanding | Large model, needs GPU serving |
| **Hybrid** | OCR text + page images, dual retrieval | Maximum coverage | Complex pipeline, retrieval fusion needed |

### Document Layout Analysis

For enterprise documents, layout analysis extracts structural information:

1. **Object detection**: Detect regions (text blocks, tables, figures, headers)
2. **Reading order**: Determine the correct sequence to read regions
3. **Table extraction**: Parse table structure (rows, columns, cells)
4. **OCR**: Extract text from detected regions with position metadata

Tools: LayoutLMv3, DocFormer, PaddleOCR, Surya, Azure Document Intelligence.

**LayoutLMv3** jointly models text, layout, and image — treating document understanding as a multimodal problem:

$$\text{LayoutLMv3}(\text{text tokens}, \text{bbox coordinates}, \text{image patches}) \rightarrow \text{document representations}$$

???+ eli5 "🧸 Explain Like I'm 5"
    LayoutLMv3 processes a document as three interleaved streams: the text tokens (OCR output),
    the bounding box coordinates of each token on the page, and image patches from the scanned page.
    All three go into a transformer that attends across all of them simultaneously. A word like
    "TOTAL" gets its text embedding, its position on the page (bottom-right corner), and the visual
    appearance of the surrounding region — together these tell the model it's a summary row in a
    table. The output is a rich representation for each token that captures both what it says and
    where it is, which makes it powerful for tasks like key-value extraction from receipts and forms.

This joint embedding captures the spatial and semantic structure of documents.

### Enterprise Document Intelligence Pipeline

```mermaid
flowchart TD
    DOC[Document\nPDF/Image] --> DA[Document Analysis]
    DA --> OCR[OCR\nText + Position]
    DA --> LA[Layout Analysis\nRegions + Types]
    DA --> TE[Table Extraction\nRows/Columns]
    OCR --> IDX[Indexing]
    LA --> IDX
    TE --> IDX
    IDX --> VDB[Vector DB\nText + Image Embeddings]

    Q[User Query] --> RET[Dual Retrieval]
    VDB --> RET
    RET --> RERANK[Reranking\nCross-encoder]
    RERANK --> LLM[LLM with\nMultimodal Context]
    LLM --> A[Answer with\nSource Citations]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

**ColPali late interaction (MaxSim)**:

$$\text{Score}(q, d) = \sum_{i=1}^{|q|} \max_{j \in \text{patches}(d)} \mathbf{q}_i \cdot \mathbf{d}_j$$

**BLIP-2 Q-Former objective** (Image-Text Matching + Image-Text Contrastive):

$$\mathcal{L}_{\text{ITC}} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(\text{sim}(\mathbf{z}_i, \mathbf{t}_i)/\tau)}{\sum_{j} \exp(\text{sim}(\mathbf{z}_i, \mathbf{t}_j)/\tau)}$$

**Multimodal retrieval fusion** (reciprocal rank fusion):

$$\text{RRF}(d) = \sum_{r \in \text{retrievers}} \frac{1}{k + \text{rank}_r(d)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Three scoring functions for multimodal RAG. ColPali's MaxSim score: for each query token q_i,
    find the document patch d_j it matches best (max over patches), take their dot product, then sum
    across all query tokens. This gives full credit if any part of the document page is relevant to
    any part of the query — perfect for visual documents where a single figure may answer the question.
    BLIP-2's ITC loss (same structure as InfoNCE): for each image embedding z_i, push it closer to
    its matching text t_i than to all other texts in the batch. This trains the Q-Former to produce
    image representations that align with text. RRF fuses scores from multiple retrievers: for each
    retriever, add 1/(k + rank) where rank is how that retriever ranks the document. k=60 prevents
    high weight on very top ranks. Summing across retrievers merges rankings without needing
    calibrated scores — a document ranked 2nd by both text search and image search ends up near the
    top of the merged list.

where $k$ is a constant (typically 60) and $\text{rank}_r(d)$ is document $d$'s rank in retriever $r$.

## Code Implementation

### ColPali Document Retrieval

```python
from colpali_engine.models import ColPali, ColPaliProcessor
from PIL import Image
import torch

# Load model
model = ColPali.from_pretrained("vidore/colpali-v1.3", torch_dtype=torch.float16)
processor = ColPaliProcessor.from_pretrained("vidore/colpali-v1.3")

# Encode document pages as images
pages = [Image.open(f"page_{i}.png") for i in range(100)]
doc_inputs = processor(images=pages).to(model.device)
doc_embeddings = model(**doc_inputs)  # list of patch embedding tensors

# Encode query
query = "What was the revenue growth in Q3?"
query_inputs = processor(text=query).to(model.device)
query_embedding = model(**query_inputs)

# Late interaction scoring
scores = []
for doc_emb in doc_embeddings:
    # MaxSim: for each query token, max similarity with any doc patch
    sim_matrix = torch.einsum("qd,nd->qn", query_embedding, doc_emb)
    score = sim_matrix.max(dim=1).values.sum()
    scores.append(score.item())

top_k = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:5]
print(f"Top pages: {top_k}")
```

### Hybrid Retrieval with Reranking

```python
from sentence_transformers import CrossEncoder

def hybrid_retrieve(query, text_retriever, image_retriever, k=10):
    """Retrieve from both text and image index, then rerank."""
    text_results = text_retriever.search(query, k=k)
    image_results = image_retriever.search(query, k=k)

    # Reciprocal rank fusion
    scores = {}
    for rank, doc in enumerate(text_results):
        scores[doc.id] = scores.get(doc.id, 0) + 1 / (60 + rank)
    for rank, doc in enumerate(image_results):
        scores[doc.id] = scores.get(doc.id, 0) + 1 / (60 + rank)

    # Sort by fused score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]

    # Cross-encoder reranking
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    pairs = [(query, get_page_text(doc_id)) for doc_id, _ in ranked]
    rerank_scores = reranker.predict(pairs)

    final_ranked = sorted(
        zip([doc_id for doc_id, _ in ranked], rerank_scores),
        key=lambda x: x[1], reverse=True
    )
    return final_ranked
```

### BLIP-2 Multimodal Embeddings

```python
from transformers import Blip2Model, Blip2Processor

model = Blip2Model.from_pretrained("Salesforce/blip2-opt-2.7b")
processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")

def get_multimodal_embedding(image, text=None):
    """Get multimodal embedding from image (and optional text)."""
    inputs = processor(images=image, text=text, return_tensors="pt")
    with torch.no_grad():
        # Q-Former outputs are the multimodal embeddings
        outputs = model.vision_model(inputs.pixel_values)
        qformer_outputs = model.qformer(
            query_embeds=model.query_tokens.expand(outputs[0].shape[0], -1),
            encoder_hidden_states=outputs[0],
        )
    return qformer_outputs.last_hidden_state.mean(dim=1)  # [1, d]
```

## Interview Angle

- **"Why doesn't text-only RAG work for documents?"** — Documents contain charts, tables, diagrams, and layout that carry meaning. OCR loses spatial structure, mangles tables, and can't represent visual content.
- **"How does ColPali work?"** — Encodes document pages as images via ViT, uses late interaction (MaxSim) for retrieval. Each page is a set of patch embeddings, not a single vector. Query tokens match against the most relevant patches.
- **"OCR vs image-based document retrieval?"** — OCR works for dense text but fails on visual content. Image-based (ColPali) handles both but is more expensive. Hybrid approaches give maximum coverage.
- **"How do you handle tables in RAG?"** — Options: table extraction (structured JSON), table-to-text conversion, or image-based retrieval (ColPali treats tables as visual elements). TableQA models (TaPas) can answer questions over extracted table structures.

## Common Follow-Up Questions

1. How do you handle documents with mixed languages?
2. What's the cost comparison between OCR-based and image-based pipelines?
3. How do you evaluate multimodal RAG (beyond text-only faithfulness metrics)?
4. How does ColPali compare to embedding the OCR text?
5. How do you handle documents that are hundreds of pages long?

## Common Mistakes

- **Assuming OCR is sufficient**: OCR extracts characters but loses layout, fonts, colors, chart data, and spatial relationships. "The bar chart shows Q3 at 45%" is not in the OCR output.
- **Using CLIP for document retrieval**: CLIP was trained on natural images, not documents. It struggles with fine text, numbers, and structured layouts. Use ColPali or document-specific models.
- **Ignoring page-level vs chunk-level retrieval**: Text RAG chunks documents into paragraphs. Multimodal RAG can retrieve whole pages (ColPali) or regions (layout analysis). Page-level is simpler and often sufficient.
- **Not evaluating on visual questions**: If your test set only has text-answerable questions, you'll never know your system fails on charts and diagrams. Include visual questions in evaluation.
- **Over-engineering the pipeline**: Start with OCR + text RAG. Only add image retrieval when you have evidence that visual content matters for your use case. Complexity has cost.

## Connections

- **→ [Vision-Language Models](vision-language-models.md)**: CLIP and BLIP-2 provide the multimodal embeddings that power retrieval and understanding.
- **→ [RAG Fundamentals](../rag/rag-fundamentals.md)**: Multimodal RAG extends the standard RAG pipeline with visual retrieval and multimodal context.
- **→ [Embedding Models](../rag/embedding-models.md)**: Multimodal embeddings (CLIP, ColPali) serve the same role as text embeddings but across modalities.
- **→ [Reranking](../rag/reranking.md)**: Cross-encoder reranking is even more important in multimodal RAG where retrieval results come from heterogeneous sources.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does ColPali use late interaction (MaxSim) instead of compressing each document page into a single embedding vector?", "options": ["Single vectors are too large to store efficiently in a vector database", "Late interaction preserves fine-grained patch-level information, allowing a query token to match a specific patch containing the answer", "Single vectors cannot be compared using cosine similarity", "Late interaction is computationally cheaper than single-vector retrieval"], "correct": 1, "explanation": "ColPali encodes each page as a grid of patch embeddings rather than a single vector. The MaxSim scoring finds the best-matching patch for each query token, so a query like &#39;Q3 revenue&#39; can pinpoint the exact patch containing that number in a table. Single-vector compression loses this fine-grained spatial information."}, {"question": "How does BLIP-2 bridge a frozen image encoder and a frozen LLM without fine-tuning either?", "options": ["It uses a cross-attention adapter that maps image features into the LLM vocabulary space", "It uses a Q-Former — a lightweight Transformer with learnable queries that extract language-relevant visual features from the image encoder", "It concatenates image pixel values with text tokens directly into the LLM", "It trains a shared encoder that handles both modalities simultaneously"], "correct": 1, "explanation": "BLIP-2 introduces the Q-Former, a small Transformer whose learnable query tokens attend to frozen image encoder outputs. This extracts language-relevant visual features without modifying either the image encoder or the LLM. The Q-Former outputs are then projected into the LLM token space as soft visual prompts."}, {"question": "What problem does reciprocal rank fusion (RRF) solve in hybrid multimodal retrieval?", "options": ["It normalizes embedding dimensions across different retrieval models", "It combines ranked lists from heterogeneous retrievers (text + image) into a single unified ranking", "It removes duplicate documents from retrieval results", "It calibrates retrieval scores to probabilities"], "correct": 1, "explanation": "RRF merges ranked lists from multiple retrievers by computing RRF(d) = Σ 1/(k + rank_r(d)). This score-based fusion handles the fact that text and image retrievers produce incomparable raw scores — RRF only depends on rank position, making it robust to score distribution differences across retrieval modalities."}, {"question": "Why is CLIP not ideal for document retrieval despite working well for natural images?", "options": ["CLIP cannot process images at all — it only works with text", "CLIP was trained on natural image-caption pairs, so it struggles with fine-grained text, numbers, and structured document layouts", "CLIP embeddings are too high-dimensional for efficient document indexing", "CLIP requires OCR preprocessing before it can encode document images"], "correct": 1, "explanation": "CLIP&#39;s training data (natural images with captions) doesn&#39;t include document-style content. It struggles to read small text, distinguish numbers, and understand spatial layouts in documents. Models like ColPali, trained on document images, significantly outperform CLIP for document understanding tasks."}, {"question": "In an enterprise document intelligence pipeline, why is cross-encoder reranking especially important for multimodal RAG?", "options": ["It reduces the latency of the retrieval pipeline", "It ensures retrieved documents are from trusted sources", "Retrieval results come from heterogeneous sources (text + image), so reranking with a cross-encoder provides a consistent relevance signal across modalities", "It converts image retrieval results into text format for the LLM"], "correct": 2, "explanation": "Multimodal RAG combines results from text-based and image-based retrievers that use different scoring mechanisms. A cross-encoder reranker evaluates each (query, document) pair jointly, providing a consistent relevance score regardless of which retriever surfaced the document. This is more critical than in text-only RAG where all results share the same scoring framework."}]'></div>
<div class="flashcard-deck" data-deck-id="multimodal-rag" data-cards='[{"front": "What is multimodal RAG and why is it needed?", "back": "Multimodal RAG retrieves and reasons over mixed-modality content (charts, tables, diagrams, images). Text-only RAG fails because documents contain visual elements that carry meaning lost in plain text extraction."}, {"front": "What are the three approaches to multimodal RAG?", "back": "OCR plus text extraction parses documents to text then uses standard RAG. Image RAG embeds document pages as images using CLIP or BLIP-2. Hybrid approaches combine both text and image retrieval."}, {"front": "How does ColPali achieve state-of-the-art document retrieval?", "back": "ColPali uses late-interaction retrieval over document page images with a Vision Transformer. It computes per-patch embeddings and compares them to query token embeddings, enabling fine-grained visual matching without OCR."}, {"front": "What is BLIP-2 Q-Former?", "back": "A Querying Transformer that bridges a frozen image encoder and a frozen LLM. It learns to extract visual features most relevant to text queries via cross-attention between learned query tokens and image features."}, {"front": "What enterprise document intelligence involves beyond retrieval?", "back": "Layout analysis to identify document structure, table extraction with structure preservation, high-quality OCR for text, and multimodal understanding to reason over charts, tables, and diagrams together."}, {"front": "What are the failure modes of text-only RAG on documents?", "back": "Charts lose visual trends, tables get mangled by OCR, diagrams lose spatial relationships, layout structure is ignored (multi-column, sidebars), and images are completely invisible to the retrieval system."}, {"front": "How does late interaction retrieval work in ColPali?", "back": "Each query token embedding is compared to each document patch embedding independently via cosine similarity, and the scores are summed. This avoids compressing the entire document into a single vector, preserving fine-grained matching."}]'></div>


