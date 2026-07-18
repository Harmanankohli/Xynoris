---
title: Image Search and Similarity
tags:
  - ml-system-design
  - computer-vision
  - visual-search
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Image Search and Similarity

> **Problem**: Design a visual search system (like Google Lens or Pinterest Lens) that lets users search by image — finding visually similar products, detecting near-duplicates, and building scalable image retrieval with embedding-based similarity.

???+ eli5 "🧸 Explain Like I'm 5"
    Image search converts "find me this shirt in a different color" into a mathematical lookup: encode the query image into an embedding vector, search a database of 100M product image embeddings for the nearest neighbors. The engineering challenge is making that search fast at scale — you can't compare your vector against 100M others one by one in time for a user request; you need approximate nearest neighbor (ANN) indexes that find close results in milliseconds.

## Requirements

### Functional
- Given a query image, return the top-K most visually similar images
- Support multiple similarity types: exact duplicates, near-duplicates, semantic similarity
- Product visual search: find similar products from a catalog of 100M+ items
- Support text-to-image search (multimodal)
- Provide real-time results (< 500ms end-to-end)

### Non-Functional
- **Scale**: 100M+ images in catalog; 1M+ queries/day
- **Latency**: < 200ms for embedding computation; < 500ms total with retrieval
- **Recall@10**: > 0.90 (relevant item in top-10 results)
- **Index size**: < 100GB for 100M embeddings (768-dim, compressed)
- **Freshness**: New catalog images searchable within 1 hour

## Architecture Overview

```mermaid
flowchart TB
    subgraph Indexing Pipeline
        A[Catalog Images<br/>100M+ products] --> B[Image Preprocessor<br/>resize, normalize]
        B --> C[Embedding Model<br/>CLIP / DINOv2 / fine-tuned]
        C --> D[768-dim Embedding]
        D --> E[Dimensionality Reduction<br/>PCA to 128-dim]
        E --> F[ANN Index<br/>FAISS / ScaNN / Pinecone]
    end

    subgraph Query Pipeline
        G[User Query<br/>image or text] --> H[Preprocessing]
        H --> I[Embedding Model<br/>same model as indexing]
        I --> J[Query Embedding]
        J --> K[ANN Search<br/>top-100 candidates]
        K --> L[Re-ranking Model<br/>fine-tuned similarity]
        L --> M[Top-K Results]
    end

    subgraph Serving
        M --> N[Result Store<br/>image URLs, metadata]
        N --> O[API Response<br/>images + similarity scores]
    end

    subgraph Feedback
        O --> P[User Clicks / Engagement]
        P --> Q[Contrastive Learning<br/>model improvement]
        Q --> C
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Visual Embeddings

### Embedding Models

| Model | Architecture | Embedding Dim | Training | Best For |
|-------|-------------|---------------|----------|----------|
| CLIP ViT-B/16 | Vision Transformer + text encoder | 512 | Contrastive (image-text) | Multimodal search |
| CLIP ViT-L/14 | Larger Vision Transformer | 768 | Contrastive (image-text) | Higher accuracy |
| DINOv2 ViT-L | Self-supervised ViT | 1024 | Self-supervised | Visual features, no text |
| SigLIP | Sigmoid loss CLIP | 768 | Contrastive (image-text) | Better calibration |
| BLIP-2 | Q-Former + frozen encoders | 768 | Generative + contrastive | Rich understanding |
| Fine-tuned ResNet | CNN backbone + projection head | 128-512 | Triplet/supervised | Domain-specific |

### Model Selection Guide

```mermaid
flowchart TD
    A["What&#39;s your search type?"] --> B{Text-to-image?}
    B -->|Yes| C[CLIP / SigLIP<br/>multimodal embeddings]
    B -->|No| D{Domain-specific?}
    D -->|Yes| E[Fine-tuned model<br/>with domain data]
    D -->|No| F{Need visual details<br/>or semantic understanding?}
    F -->|Visual details| G[DINOv2<br/>self-supervised features]
    F -->|Semantic| H[CLIP<br/>text-aligned features]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Embedding Quality

| Metric | What It Measures | Good Score |
|--------|-----------------|------------|
| Recall@10 | Relevant items in top-10 | > 0.90 |
| Recall@100 | Relevant items in top-100 | > 0.95 |
| MRR (Mean Reciprocal Rank) | Average 1/rank of first relevant | > 0.70 |
| nDCG@10 | Normalized discounted cumulative gain | > 0.75 |

## Near-Duplicate Detection

### Approaches

| Method | How It Works | Speed | Accuracy |
|--------|-------------|-------|----------|
| Perceptual hashing (pHash) | DCT-based hash of resized image | < 1ms | Good for exact/near-exact |
| Difference hashing (dHash) | Adjacent pixel differences | < 1ms | Fast, moderate accuracy |
| CNN embedding distance | Cosine distance of embeddings | ~10ms | Best semantic similarity |
| SIFT/ORB matching | Local feature point matching | ~50ms | Best for partial matches |

### Hashing for Deduplication

```text
Image → Resize (32×32) → Grayscale → DCT → Top-left 8×8 → Binary hash (64 bits)

Similarity = 1 - (Hamming distance / 64)

Threshold: distance < 10 → near-duplicate
```

**Interview tip**: Perceptual hashing is the go-to for exact/near-exact duplicate detection. Embedding-based similarity is for semantic similarity (different images of the same product). They serve different use cases.

## Similarity Learning

### Loss Functions

| Loss | How It Works | When to Use |
|------|-------------|-------------|
| Triplet loss | Anchor, positive, negative triplet | Classic metric learning |
| Contrastive loss | Pull similar pairs, push dissimilar | Binary similarity |
| NT-Xent (CLIP-style) | In-batch negatives, temperature-scaled | Multimodal, large batches |
| SupCon | Supervised contrastive with class labels | When you have class labels |
| Circle loss | Unified optimization of similarity | Balanced optimization |

### Triplet Mining

```text
Anchor: Running shoe image
Positive: Same product, different angle
Negative: Different product (hard negative: similar shoe from another brand)

Mining strategies:
- Random: Easy negatives, slow convergence
- Hard: Hardest negative, risk of collapsed embeddings
- Semi-hard: Negative farther than positive but within margin (best balance)
```

### Training Data Pipeline

```mermaid
flowchart LR
    A[Product Catalog<br/>images + metadata] --> B[Positive Pairs<br/>same product, different views]
    A --> C[Negative Pairs<br/>different products, same category]
    B & C --> D[Training Dataset]
    D --> E[Contrastive Training<br/>with hard negative mining]
    E --> F[Embedding Model]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## ANN Indexing

### ANN Algorithms

| Algorithm | Library | Recall@10 | Speed | Memory |
|-----------|---------|-----------|-------|--------|
| HNSW | FAISS, hnswlib | 0.98 | ~0.1ms | High |
| IVF-PQ | FAISS | 0.95 | ~0.5ms | Low |
| ScaNN | Google ScaNN | 0.97 | ~0.2ms | Medium |
| DiskANN | Microsoft | 0.95 | ~1ms | Disk-based |
| Pinecone | Managed service | 0.95 | ~5ms | Cloud-managed |

### Index Design

```mermaid
flowchart TD
    A[100M embeddings<br/>768-dim each] --> B{Memory budget?}
    B -->|> 300GB RAM| C[HNSW<br/>highest recall, fastest]
    B -->|50-300GB RAM| D[IVF-PQ<br/>product quantization]
    B -->|< 50GB RAM| E[IVF-PQ + OPQ<br/>aggressive compression]
    B -->|Disk-based| F[DiskANN<br/>SSD-backed]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Quantization

| Method | Compression | Recall Impact | Use Case |
|--------|-------------|---------------|----------|
| Flat (no compression) | 1x | Perfect | Small datasets (< 1M) |
| Product Quantization (PQ) | 8-32x | -2-5% recall | Large-scale |
| OPQ (Optimized PQ) | 8-32x | -1-3% recall | Better than PQ |
| Scalar Quantization (SQ8) | 4x | -1% recall | Simple, fast |
| Binary quantization | 32x | -5-10% recall | Extreme compression |

## Serving Architecture

### Embedding Computation

| Strategy | Latency | Cost | Freshness |
|----------|---------|------|-----------|
| Pre-compute all | 0ms at query | High storage | Stale until recomputed |
| On-the-fly | 10-50ms per image | GPU compute | Always fresh |
| Hybrid (cache + compute) | 0-50ms | Medium | Mostly fresh |

### Production Serving Stack

```mermaid
flowchart LR
    A[Query Image] --> B[CDN / Cache<br/>check for cached embedding]
    B -->|Cache hit| C[Return embedding]
    B -->|Cache miss| D[GPU Inference<br/>compute embedding]
    D --> E[Cache embedding]
    E --> C
    C --> F[ANN Search<br/>FAISS / Pinecone]
    F --> G[Re-ranker<br/>optional fine-grained model]
    G --> H[Result Assembly<br/>images + metadata]
    H --> I[API Response]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Caching Strategy

| Cache Level | Key | TTL | Hit Rate |
|-------------|-----|-----|----------|
| Embedding cache | Image hash | 24h | ~40% (popular products) |
| Query cache | Query embedding hash | 1h | ~20% (repeated searches) |
| Result cache | Top-K set hash | 30min | ~15% |
| CDN | Image URL | 7d | ~60% (image delivery) |

## Product Visual Search (Real-World)

### Pinterest Lens

| Feature | Implementation |
|---------|---------------|
| Visual search | CLIP embeddings + HNSW index |
| Shop the look | Object detection + product matching |
| Style matching | Fine-tuned similarity on fashion pairs |
| Real-time | Pre-computed embeddings, ANN search |

### Google Lens

| Feature | Implementation |
|---------|---------------|
| General visual search | Large-scale CLIP + web index |
| Product search | Product-specific embeddings + shopping index |
| Text in images | OCR + visual search combined |
| Landmark recognition | Specialized landmark model + knowledge graph |

### E-Commerce Visual Search

```mermaid
flowchart TB
    A[User uploads<br/>product photo] --> B[Embedding Model]
    B --> C[ANN Search<br/>against catalog]
    C --> D[Category Filter<br/>same product type]
    D --> E[Re-ranking<br/>price, popularity, relevance]
    E --> F[Visual Search Results<br/>similar products]
    F --> G[User clicks / buys]
    G --> H[Feedback Signal<br/>for model improvement]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Multimodal Search (Text + Image)

### CLIP-Based Multimodal Search

```text
Text query: "red dress with floral pattern"
    ↓ CLIP text encoder
Text embedding (512-dim)
    ↓ ANN search
Similar image embeddings
    ↓
Retrieved images matching the description
```

### Composed Image Retrieval

```text
Query: Reference image of a blue sofa + text "but in green"
    ↓
Combined embedding = image_embedding + text_delta
    ↓
Search for images matching the composed query
```

## Interview Tips

1. **Distinguish similarity types**: Exact duplicates (hashing), near-duplicates (embedding distance), semantic similarity (CLIP). They're different systems.

2. **ANN indexing is the scale challenge**: 100M images at 768-dim is ~300GB. Discuss FAISS, ScaNN, and compression strategies (PQ, OPQ).

3. **Embedding model choice matters**: CLIP for multimodal (text+image), DINOv2 for pure visual, fine-tuned for domain-specific. Don't just default to CLIP.

4. **Two-stage retrieval**: ANN for fast candidate retrieval (top-100), then a slower re-ranker for precision (top-10). This is the standard pattern.

5. **Caching is essential**: Embeddings are expensive to compute. Pre-compute for the catalog, cache query embeddings, and use CDN for image delivery.

6. **Feedback loop improves quality**: User clicks and engagement signals can be used for contrastive learning to improve embeddings over time.

7. **Mention real systems**: Pinterest Lens, Google Lens, and Amazon visual search are great examples to reference. They show you understand production scale.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Which method is best suited for detecting exact or near-exact duplicate images in a catalog of 100M products?", "options": ["Perceptual hashing (pHash) using DCT-based binary hashes", "CLIP embeddings with cosine similarity thresholding", "SIFT/ORB local feature point matching", "Fine-tuned ResNet with triplet loss"], "correct": 0, "explanation": "Perceptual hashing produces compact 64-bit hashes and compares images via Hamming distance in under 1ms. It excels at detecting exact and near-exact duplicates but lacks semantic understanding, which is where embedding-based methods shine."}, {"question": "You have 100M embeddings at 768 dimensions and a memory budget of 100GB RAM. Which ANN indexing approach is most appropriate?", "options": ["HNSW with flat storage for maximum recall", "IVF-PQ with product quantization to compress embeddings", "DiskANN with SSD-backed storage for unlimited scale", "Binary quantization for extreme 32x compression"], "correct": 1, "explanation": "At 768 dimensions and 100M vectors, flat storage requires approximately 300GB which exceeds the budget. IVF-PQ with product quantization achieves 8-32x compression, fitting within 100GB while maintaining 95% recall at 100."}, {"question": "Which loss function does CLIP use to learn aligned image-text embeddings across large batches?", "options": ["Triplet loss with semi-hard negative mining", "Contrastive loss with binary pull/push objectives", "NT-Xent (normalized temperature-scaled cross-entropy) with in-batch negatives", "Circle loss with unified similarity optimization"], "correct": 2, "explanation": "CLIP uses NT-Xent, which treats other samples in the batch as negatives and applies temperature scaling to the softmax. This enables efficient training on millions of image-text pairs without explicit negative mining."}, {"question": "What is the standard two-stage retrieval pattern in production visual search systems?", "options": ["First rank by popularity, then re-rank by visual similarity", "First filter by metadata, then perform exhaustive embedding search", "First retrieve using perceptual hashing, then verify with CNN features", "First retrieve top-100 candidates via ANN search, then re-rank top-10 with a fine-grained model"], "correct": 3, "explanation": "The two-stage pattern uses fast approximate nearest neighbor search to retrieve a broad candidate set (top-100), then applies a slower but more accurate re-ranker to produce the final top-K results. This balances latency and precision."}, {"question": "What is the approximate cache hit rate for pre-computed embeddings on popular product images, and why is this cache level critical?", "options": ["~40%, because popular products dominate query traffic and embedding computation is expensive", "~20%, because repeated text queries generate identical embeddings", "~15%, because result sets are frequently re-queried", "~60%, because CDN caching covers most embedding requests"], "correct": 0, "explanation": "Embedding caches achieve roughly 40% hit rates on popular products since a small fraction of the catalog drives most queries. Pre-computing and caching these embeddings avoids repeated GPU inference calls, which are the most expensive step in the pipeline."}]'></div>

<div class="flashcard-deck" data-deck-id="image-search-and-similarity" data-cards='[{"front": "How does visual search (like Google Lens) work?", "back": "Encode the query image into an embedding vector via a CNN/ViT, then search a database of 100M+ product image embeddings using ANN to find the nearest neighbors in milliseconds."}, {"front": "What is the two-stage training approach for visual embeddings?", "back": "Stage 1: Pretrain on large-scale data (ImageNet, Instagram) with self-supervised or supervised learning. Stage 2: Fine-tune with contrastive learning (triplet loss, InfoNCE) on domain-specific product pairs."}, {"front": "What are the key ANN index choices for visual search at scale?", "back": "HNSW for high recall at moderate memory cost, IVF-PQ for memory efficiency with slight recall loss, and product quantization for compression. The choice depends on the trade-off between speed, memory, and accuracy."}, {"front": "How does the system handle near-duplicate detection?", "back": "Images that are visually near-identical (different crops, filters, resolutions) map to nearby embedding vectors. A separate near-duplicate detection step using localized feature matching (SIFT, DELF) filters duplicates."}, {"front": "How are product images kept fresh in the vector index?", "back": "New products are encoded and inserted at upload time. Periodic full re-indexing handles deletions and embedding model updates. Incremental index updates (FAISS IndexIDMap) add new vectors without rebuilding."}, {"front": "What is the challenge of multi-modal search (text + image)?", "back": "Users may search by image with additional text filters (color, price). The system must combine visual similarity search with metadata filtering and learn a joint embedding space for text and images."}, {"front": "How is visual search evaluated in production?", "back": "Recall@K (is the target item in top-K?), precision@K, mean average precision (MAP), and user engagement metrics (click-through rate on visual search results, conversion rate)."}]'></div>
