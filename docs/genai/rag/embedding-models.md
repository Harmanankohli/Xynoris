---
title: Embedding Models
tags:
  - genai
  - rag
  - embeddings
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Embedding Models

## TL;DR

The embedding model determines what "similar" means in your RAG system. Choose the wrong model and retrieval quality collapses — no matter how good your vector database or LLM is. Key choices include dimensionality (384 to 3072), max input length, domain specificity, and speed. Models range from lightweight open-source (`all-MiniLM-L6-v2`, 384d) to frontier API models (`text-embedding-3-large`, 3072d).

## Intuition

Imagine a giant library where every book is placed on a shelf based on its *meaning*, not its title. Books about cooking are near each other, far from books about quantum physics. An embedding model is the librarian that reads each book and decides where to shelve it. When you ask a question, the librarian reads your question and walks to the shelf where books on that topic live. The "distance" the librarian walks is the similarity score. A better librarian (better embedding model) places books more accurately, so you find relevant books faster.

## How It Works

### Architecture

Modern text embedding models are typically **encoder-only Transformers** (BERT-style) with a pooling head:

1. **Tokenization**: Text is split into subword tokens.
2. **Transformer encoder**: Multiple self-attention layers produce contextualized token embeddings.
3. **Pooling**: Token embeddings are aggregated into a single vector. Common strategies:
   - **CLS token**: Use the `[CLS]` token's hidden state.
   - **Mean pooling**: Average all token hidden states (most common for modern models).
   - **Max pooling**: Element-wise max across tokens.
4. **Normalization**: The output vector is L2-normalized so cosine similarity equals dot product.

### Training

Embedding models are trained with **contrastive learning**: pull semantically similar pairs close, push dissimilar pairs apart. The InfoNCE loss:

$$\mathcal{L} = -\log \frac{\exp(\text{sim}(\mathbf{q}, \mathbf{d}^+) / \tau)}{\exp(\text{sim}(\mathbf{q}, \mathbf{d}^+) / \tau) + \sum_{j=1}^{N} \exp(\text{sim}(\mathbf{q}, \mathbf{d}_j^-) / \tau)}$$


where $\mathbf{d}^+$ is a positive (relevant) document, $\mathbf{d}_j^-$ are negatives, and $\tau$ is a temperature parameter.

???+ eli5 "🧸 Explain Like I'm 5"
    An embedding model learns where each text belongs by studying pairs it should and shouldn't match. Picture a gallery wall where paintings about dogs sit near each other and space paintings sit far away. Contrastive learning shows the model a matching pair — a query and a relevant document — and pulls them together, while pushing the query away from wrong documents. The temperature setting controls how picky that curator is: a low temperature demands tight, strict clusters, a high temperature lets matches spread out. After training, every text has a wall position that reflects its meaning.

Modern models (e.g., E5, GTE, BGE) use **instruction-tuned embeddings**: the input is prefixed with a task instruction like `"query: "` or `"passage: "` to improve task-specific performance.

### Key Model Families

| Model | Dimensions | Max Tokens | Notes |
|-------|-----------|------------|-------|
| `all-MiniLM-L6-v2` | 384 | 256 | Fast, good baseline, open-source |
| `bge-large-en-v1.5` | 1024 | 512 | Strong open-source, instruction-tuned |
| `text-embedding-3-small` | 1536 | 8191 | OpenAI, good cost/quality tradeoff |
| `text-embedding-3-large` | 3072 | 8191 | OpenAI, best quality, supports dimensionality reduction |
| `voyage-3` | 1024 | 32000 | Voyage AI, strong on code and long-context |
| `cohere-embed-v3` | 1024 | 512 | Supports search_document / search_query prefixes |

### Dimensionality Tradeoff

Higher dimensions capture more semantic nuance but cost more to store and search:

| Dimensions | Storage per 1M vectors | Search latency (approx) |
|-----------|----------------------|------------------------|
| 384 | ~1.5 GB | ~5ms |
| 1024 | ~4 GB | ~15ms |
| 3072 | ~12 GB | ~45ms |

`text-embedding-3-large` supports **Matryoshka embeddings** — you can truncate to 256, 512, or 1024 dimensions with graceful quality degradation, enabling storage/speed tradeoffs without re-embedding.

## Key Equations

**Cosine similarity** (default for normalized embeddings): Measures the angle between two vectors, independent of their magnitude — identical direction gives 1.0, perpendicular gives 0:

$$\text{cos sim}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{||\mathbf{a}|| \cdot ||\mathbf{b}||}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.

For L2-normalized vectors, this simplifies to dot product:

$$\text{cos sim}(\mathbf{a}, \mathbf{b}) = \mathbf{a} \cdot \mathbf{b}$$

**InfoNCE loss** (contrastive training objective): The loss pushes the positive document $\mathbf{d}^+$ closer to query $\mathbf{q}$ than all $N$ in-batch negatives, with temperature $\tau$ controlling the sharpness:

$$\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(\mathbf{q} \cdot \mathbf{d}^+ / \tau)}{\sum_{i=0}^{N} \exp(\mathbf{q} \cdot \mathbf{d}_i / \tau)}$$

**Asymmetric embedding** (query vs. passage encoding): Queries and passages use different encoder prefixes so the model learns distinct representations for short, ambiguous questions vs. longer, precise documents:

$$\mathbf{q} = f_{\text{query}}(\text{"query: "} + x), \quad \mathbf{d} = f_{\text{passage}}(\text{"passage: "} + y)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Cosine similarity measures the angle between two embedding vectors — 1 means the same direction
    (most similar), 0 means perpendicular (unrelated). Dividing by both vector lengths normalizes for
    magnitude, so only direction matters. When embeddings are pre-normalized to unit length, this
    simplifies to just a dot product a·b. InfoNCE trains the embedding model: for a (query, correct
    document) pair, the loss pushes their dot product to be higher than all dot products with wrong
    documents sampled from the same batch. Temperature τ controls sharpness — low τ makes the model
    focus hard on the top candidate, high τ allows softer training signal. Asymmetric encoding adds a
    "query:" or "passage:" prefix before encoding: the model learns that short ambiguous questions and
    long precise passages should be represented differently for best retrieval.

This allows the model to learn different representations for queries (short, often ambiguous) and documents (long, typically more precise).

## Code Implementation

```python
from sentence_transformers import SentenceTransformer
import numpy as np

# --- Using a local open-source model ---
model = SentenceTransformer("BAAI/bge-large-en-v1.5")

queries = ["What is retrieval-augmented generation?"]
documents = [
    "RAG combines retrieval with generation to reduce hallucination in LLMs.",
    "The capital of France is Paris.",
    "Vector databases store high-dimensional embeddings for similarity search.",
]

# Encode with instruction prefixes
query_emb = model.encode(["query: " + q for q in queries], normalize_embeddings=True)
doc_emb = model.encode(["passage: " + d for d in documents], normalize_embeddings=True)

# Similarity search
scores = query_emb @ doc_emb.T
ranked = np.argsort(-scores[0])
for idx in ranked:
    print(f"Score: {scores[0][idx]:.4f} | {documents[idx]}")

# --- Using OpenAI's API ---
from openai import OpenAI
client = OpenAI()

response = client.embeddings.create(
    model="text-embedding-3-large",
    input=["What is RAG?", "RAG grounds LLMs in external knowledge."],
    dimensions=1024,  # Matryoshka: use fewer dims to save storage
)
for item in response.data:
    print(f"Index {item.index}: dim={len(item.embedding)}")
```

## Interview Angle

- **"How do you choose an embedding model?"** — Consider: (1) domain (general vs. code vs. biomedical), (2) latency budget (local small model vs. API call), (3) max input length (need to embed long docs?), (4) dimensions (storage cost), (5) benchmark performance on MTEB leaderboard.
- **"What's the difference between query and document embeddings?"** — Asymmetric encoding. Queries are short and ambiguous; documents are long and precise. Models like BGE and E5 use instruction prefixes to learn separate representations.
- **"How do you handle embedding model upgrades?"** — You must re-embed the entire corpus. Design your pipeline to support dual-index (old + new) during migration and A/B test retrieval quality before cutting over.

## Common Follow-Up Questions

1. How do you evaluate embedding quality beyond cosine similarity?
2. What is the MTEB leaderboard and how reliable is it?
3. How do you handle multilingual embeddings?
4. Can you use the same embedding model for text and images?
5. What's the tradeoff between fine-tuning an embedding model vs. using a larger pre-trained one?

## Common Mistakes

- **Query-document asymmetry.** Using the same encoding for queries and documents when the model expects different prefixes (e.g., BGE uses `"query: "` and `"passage: "`).
- **Ignoring max token length.** Passing 8000 tokens to a model with a 512-token limit silently truncates. Check your model's limit and chunk accordingly.
- **Mixing embedding models.** Embedding the index with one model and querying with another produces meaningless similarity scores. Always use the same model for both.
- **Not normalizing.** If embeddings aren't L2-normalized, cosine similarity and dot product give different results. Normalize or use the right metric.
- **Over-trusting benchmarks.** MTEB scores are averages across diverse tasks. A model that scores well overall may underperform on your specific domain. Always evaluate on your own data.

## System Design Angle

Embedding model choice is a foundational system design decision:

- **Latency**: A local model (e.g., `bge-base` on GPU) embeds in ~5ms. An API call (OpenAI, Cohere) takes 50-200ms + network. For real-time query embedding, local is preferred. For batch indexing, API is fine.
- **Cost**: At scale, embedding billions of tokens via API adds up. $0.00013/1K tokens for `text-embedding-3-small` × 1B tokens = $130K. Self-hosted inference on a single A100 can reduce this 10-50x.
- **Versioning**: Embedding model upgrades require full re-embedding. Design a migration pipeline: dual-write to old + new index, evaluate, then cut over. Store the model version alongside each vector.
- **Dimensionality reduction**: Use Matryoshka embeddings or PCA to reduce dimensions for storage-constrained scenarios. 1024 → 256 dimensions saves 75% storage with ~2-5% quality loss.
- **Multi-modal**: If your system handles images + text, consider a multi-modal embedding model (e.g., CLIP, Voyage Multimodal) so both modalities share a vector space.

## Walkthrough

???+ example "Step 1: Understanding Embedding Architecture"
    An embedding model is an encoder-only Transformer (BERT-style) with a pooling head. It converts variable-length text into a fixed-dimensional vector. The pipeline: tokenize → Transformer encoder produces contextualized token embeddings → pooling layer aggregates them into a single vector (mean pooling is most common) → L2 normalization so cosine similarity equals dot product. The vector captures semantic meaning: similar texts have nearby vectors. The embedding dimension (384 to 3072) determines how much nuance the model can capture, directly trading off against storage cost and search latency.

??? example "Step 2: Model Selection — Dimensions, Tokens, Domain"
    Choose an embedding model based on four criteria. **Dimensions**: higher = more nuance but more storage. 384d (`all-MiniLM-L6-v2`) is fast and cheap; 3072d (`text-embedding-3-large`) captures fine-grained semantics. **Max tokens**: must exceed your chunk size, or the model silently truncates. **Domain**: general models work for most text; domain-specialized models (PubMedBERT for biomedical, CodeBERT for code) improve retrieval on vertical corpora. **Cost**: open-source models (BGE, E5) can be self-hosted on GPU; API models (OpenAI, Cohere) cost per token but require no infrastructure.

??? example "Step 3: Asymmetric Encoding — Query vs. Passage"
    Queries (short, ambiguous, conversational) and documents (long, precise, declarative) have different distributions. Asymmetric encoding uses separate instruction prefixes — `"query: "` for queries and `"passage: "` for documents — so the model learns distinct representations for each. Models like BGE, E5, and Cohere support this. Using the same encoding for both (symmetric) degrades retrieval because the model hasn't learned to align the two distributions. Always check whether your embedding model expects prefixes and apply them during both indexing and querying.

??? example "Step 4: Dimensionality, Storage & Speed Tradeoffs"
    Higher dimensions capture more nuance but cost more. 384d vectors: ~1.5 GB per million, ~5ms search. 3072d vectors: ~12 GB per million, ~45ms search. `text-embedding-3-large` supports Matryoshka embeddings — you can truncate to 256, 512, or 1024 dimensions with graceful quality degradation, enabling storage/speed tradeoffs without re-embedding. For storage-constrained scenarios, use PCA or Matryoshka to reduce dimensions. The cost of storage and search grows linearly with dimension, so optimizing dimension is one of the highest-ROI decisions in a production RAG system.

??? example "Step 5: Evaluation, Upgrades & Production"
    Evaluate embedding quality on your own data with a retrieval test set — MTEB benchmarks may not reflect your domain. When upgrading models, you must re-embed the entire corpus because vectors from different models occupy incompatible spaces. Design a dual-index migration: build the new index alongside the old one, A/B test retrieval quality, then cut over. For production, consider self-hosting if query volume exceeds ~100K queries/day (API costs dominate). Monitor embedding API latency and error rates — a 200ms embedding call adds directly to query latency.

## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: Embeddings power the retrieval step of RAG.
- **→ [Chunking Strategies](chunking-strategies.md)**: Chunk size must fit within the embedding model's max input length.
- **→ [Vector Databases](vector-databases.md)**: The embedding dimension determines vector DB storage and index configuration.
- **→ [Retrieval Strategies](retrieval-strategies.md)**: Dense retrieval uses embeddings; sparse retrieval uses token overlap. Hybrid combines both.
- **→ [Reranking](reranking.md)**: Rerankers use cross-encoders (not bi-encoders like embeddings) for higher accuracy at higher cost.
- **[Contrastive Embeddings from Scratch](../../coding/genai-from-scratch/contrastive-embeddings.md)** — Implement the InfoNCE loss and contrastive training loop that powers modern embedding models.
- **[Self-Supervised Learning](../../deep-learning/training-practices/self-supervised-learning.md)** — The training paradigm behind embedding models; contrastive pre-training and masked autoencoding.
- **→ [Domain-Specific RAG](domain-specific-rag.md)**: Domain-tuned embeddings (PubMedBERT, Legal-BERT, CodeBERT) and fine-tuning strategies for vertical RAG.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is asymmetric embedding and why is it used?", "options": ["Using different embedding dimensions for queries and documents to save storage", "Encoding queries and documents with different instruction prefixes so the model learns separate representations for short ambiguous queries vs long precise documents", "Using two different embedding models for the same text", "Embedding text in both forward and reverse token order"], "correct": 1, "explanation": "Asymmetric embedding uses different instruction prefixes like query: and passage: to let the model learn different representations. Queries are typically short and ambiguous while documents are long and precise, so separate encoding improves retrieval quality. Models like BGE and E5 use this approach."}, {"question": "What are Matryoshka embeddings in the context of text-embedding-3-large?", "options": ["Embeddings that automatically resize based on input text length", "Embeddings that can be truncated to fewer dimensions with graceful quality degradation, enabling storage and speed tradeoffs", "Embeddings that contain multiple layers of semantic information", "A training technique that produces embeddings at multiple stages"], "correct": 1, "explanation": "Matryoshka embeddings allow you to truncate the full 3072-dimensional vector to 256, 512, or 1024 dimensions while maintaining reasonable quality. This enables tradeoffs between storage cost and search latency without needing to re-embed the corpus with a different model."}, {"question": "Why must you re-embed your entire corpus when upgrading to a new embedding model?", "options": ["The new model uses a different tokenizer that changes text length", "Vectors from different models occupy incompatible vector spaces, so mixing them produces meaningless similarity scores", "Old embeddings expire after a certain time period", "New models require a different vector database format"], "correct": 1, "explanation": "Each embedding model maps text to its own learned vector space. Vectors from model A and model B are not comparable because they occupy different geometric spaces. You must re-embed the entire corpus with the new model and design a migration pipeline with dual-index support."}, {"question": "What loss function is used to train modern embedding models with contrastive learning?", "options": ["Cross-entropy loss over vocabulary tokens", "Mean squared error between query and document embeddings", "InfoNCE loss which pulls semantically similar pairs close and pushes dissimilar pairs apart", "Binary cross-entropy for relevant vs irrelevant classification"], "correct": 2, "explanation": "InfoNCE loss is the standard contrastive training objective. It maximizes the similarity between a query and its positive (relevant) document while minimizing similarity to negative documents, scaled by a temperature parameter. This teaches the model to place semantically similar texts near each other in vector space."}, {"question": "What is the most common mistake when using embedding models in a RAG pipeline?", "options": ["Using too many dimensions for the embeddings", "Query-document asymmetry where queries and documents are encoded differently than the model expects, such as missing required instruction prefixes", "Storing embeddings in a vector database instead of a relational database", "Using cosine similarity instead of Euclidean distance"], "correct": 1, "explanation": "Many embedding models like BGE and E5 expect different prefixes for queries vs passages. Using the same encoding for both (or omitting prefixes entirely) produces degraded retrieval quality. This query-document asymmetry is the most common and easily avoidable mistake."}]'></div>
<div class="flashcard-deck" data-deck-id="embedding-models" data-cards='[{"front": "What determines the quality of an embedding model for RAG?", "back": "Dimensionality (384 to 3072), max input length, domain specificity, and inference speed. The model must produce similar embeddings for semantically similar texts. The wrong model collapses retrieval quality regardless of other system components."}, {"front": "What is the typical architecture of text embedding models?", "back": "Encoder-only Transformers (BERT-style) with a pooling head. Tokenization produces subword tokens, the encoder produces contextualized embeddings, and pooling (CLS token, mean pooling, or attention-weighted) aggregates them into a single vector."}, {"front": "How are embedding models trained for retrieval tasks?", "back": "Contrastive learning on pairs of similar and dissimilar texts. The InfoNCE loss pulls positive pairs together and pushes negative pairs apart in the embedding space. Hard negative mining significantly improves retrieval quality."}, {"front": "What is Matryoshka Representation Learning (MRL)?", "back": "Training embeddings to support multiple dimensionalities from a single model. The first N dimensions contain the most important information, so you can truncate to lower dimensions (e.g., 256 instead of 3072) with minimal quality loss."}, {"front": "What is the difference between symmetric and asymmetric embeddings?", "back": "Symmetric embeddings are used when query and document are similar in length and structure (e.g., paraphrase detection). Asymmetric embeddings handle short queries against long documents, requiring specialized training or separate encoders."}, {"front": "How do you evaluate embedding model quality?", "back": "MTEB (Massive Text Embedding Benchmark) evaluates across retrieval, clustering, classification, reranking, and STS tasks. BEIR focuses specifically on retrieval performance. Domain-specific eval on your own data is also critical."}]'></div>


