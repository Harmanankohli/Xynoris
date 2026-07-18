---
title: "Image Retrieval"
tags:
  - computer-vision
  - retrieval
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Image Retrieval

## TL;DR

Image retrieval finds images in a database that are visually similar to a query image. The modern approach is **metric learning**: train a deep CNN to map images to an embedding space where distance reflects visual similarity. Contrastive loss, triplet loss, and ArcFace define how pairs or triplets of images should be positioned relative to each other. Once embeddings are computed, retrieval reduces to nearest neighbor search — made scalable by Approximate Nearest Neighbor (ANN) indexes like HNSW. For production systems serving billions of images, the engineering challenge is maintaining recall under tight latency budgets through a combination of embedding quantization, ANN indexing, and re-ranking.

## Intuition

Image retrieval converts a visual problem into a vector search problem. Take every image in your database and run it through a model that outputs a 128-D or 512-D vector (embedding). The goal: similar images should have similar vectors (small cosine distance). When a user queries with a photo, compute its vector and search the database for the nearest neighbors.

The difficulty is that "visual similarity" is task-dependent. For product search, two different camera models should have different embeddings even though they look similar. For duplicate detection, the same photo at different resolutions should have nearly identical embeddings. The loss function defines what "similar" means.

!!! tip "Analogy"
    Image retrieval is like organizing a massive photo album by placing each photo in a giant coordinate space. Similar photos (same person, same landmark) should end up near each other. The metric learning loss is the rulebook for where each new photo should go: "put the red car photos together, but separate them from blue car photos — and the different-angle shots of the same car should touch each other." Once the album is organized, finding a similar photo means dropping a new photo into the space and looking at its neighbors.

## Key Equations

### 1. Contrastive Loss

The simplest metric learning loss. Takes pairs of images: positive pairs (similar) should be close; negative pairs (dissimilar) should be far:

$$\mathcal{L}_{\text{contrastive}}(i, j) = \begin{cases} \|f_i - f_j\|_2^2 & \text{if } y_{ij} = 1 \\ \max(0, m - \|f_i - f_j\|_2)^2 & \text{if } y_{ij} = 0 \end{cases}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Think of embedding space as a room where similar photos should stand close together and
    different photos should stand far apart. For a positive pair (same thing), the loss is just
    the squared distance — pull them together. For a negative pair (different things), the loss
    is zero if they're already far apart (more than margin m away) and positive if they're too
    close — push them apart. The margin m is the minimum acceptable separation between dissimilar
    images. Training nudges embeddings so cats cluster near cats and cars cluster near cars.

where $f_i$ and $f_j$ are the L2-normalized embeddings, $y_{ij} = 1$ for positive pairs, and $m$ is the margin.

Read this as: positive pairs are pulled together (minimize their distance to 0). Negative pairs are pushed apart — if they're already farther than the margin $m$, no gradient; if they're within the margin, push them apart.

| Symbol | Meaning |
|---|---|
| $f_i$ | L2-normalized embedding of image $i$ |
| $y_{ij}$ | pair label (1 = similar, 0 = dissimilar) |
| $m$ | margin (minimum desired distance for negatives) |

**Mini-example:** Two cat photos from different angles: $f_i = [0.3, 0.8]$, $f_j = [0.4, 0.7]$. Distance = $\sqrt{0.01 + 0.01} \approx 0.14$. Positive pair: loss = 0.02. Cat photo and dog photo: $f_i = [0.3, 0.8]$, $f_k = [0.9, 0.1]$. Distance = $\sqrt{0.36 + 0.49} \approx 0.92$. With $m = 1.0$, loss = $\max(0, 1.0 - 0.92)^2 = 0.0064$ — small gradient since they're already decently separated.

???+ eli5 "🧸 Explain Like I'm 5"
    You have a big board (the embedding space) and two types of magnets: same-type magnets that attract, and different-type magnets that repel. Two photos of the same cat: their magnets attract, pulling them close together. A cat photo and a dog photo: their magnets repel, pushing them apart — but only until they're a "safe distance" away (the margin). Once they're far enough, the repelling turns off. This way, all the cats cluster in one corner, all the dogs in another, and the space stays organized without pushing everything to infinity.

### 2. Triplet Loss

Triplets consist of an anchor $a$, a positive $p$ (same class), and a negative $n$ (different class):

$$\mathcal{L}_{\text{triplet}}(a, p, n) = \max(0, \|f_a - f_p\|_2^2 - \|f_a - f_n\|_2^2 + m)$$

???+ eli5 "🧸 Explain Like I'm 5"
    You have three photos: an anchor (a dog), a positive (another dog), and a negative (a cat).
    The goal: anchor should be closer to the positive than to the negative, by at least a margin
    m. The loss is the gap (anchor-to-positive distance) minus (anchor-to-negative distance) plus
    m. If the positive is already m closer than the negative, the term is negative and clamped to
    zero — no loss, no learning needed. If not, gradient pushes the positive closer and the
    negative farther. Hard negatives (negatives that look similar to the anchor) give larger
    loss and drive the most learning.

Read this as: the distance between anchor and positive should be less than the distance between anchor and negative by at least a margin $m$. If the positive is already $m$ closer than the negative, no loss.

| Symbol | Meaning |
|---|---|
| $f_a$ | anchor embedding |
| $f_p$ | positive embedding (same class as anchor) |
| $f_n$ | negative embedding (different class) |

**Mini-example:** Anchor: Siamese cat. Positive: same Siamese cat, different angle. Negative: Persian cat. $d(a,p) = 0.3$, $d(a,n) = 0.8$, $m = 0.2$. Loss = max(0, 0.09 - 0.64 + 0.2) = max(0, -0.35) = 0. No loss — the triplet is already well-separated. If the negative were closer, $d(a,n) = 0.4$: loss = max(0, 0.09 - 0.16 + 0.2) = max(0, 0.13) = 0.13.

### 3. Inference: Cosine Similarity for Retrieval

At inference, retrieve database images with highest similarity to query embedding:

$$\text{sim}(q, d_i) = \frac{q \cdot d_i}{\|q\| \cdot \|d_i\|} = \cos(\theta)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine each image as a compass arrow pointing in some direction in a high-dimensional space.
    Cosine similarity measures how much two arrows point in the same direction — it's the cosine
    of the angle between them. Parallel arrows (same direction) → cos = 1 → identical. Opposite
    arrows → cos = −1 → maximally dissimilar. Perpendicular → cos = 0 → unrelated. When
    embeddings are pre-normalized (length = 1), the dot product q·d_i equals the cosine directly
    — no division needed — making retrieval just a matrix multiply: one query vector times a
    matrix of database vectors, find the top-k dot products.

For L2-normalized embeddings, cosine similarity equals the dot product and ranges from -1 (dissimilar) to 1 (identical). Retrieval finds the top-k database images with highest cosine similarity.

## How It Works

### Training Pipeline

1. **Backbone:** A CNN (ResNet-50, EfficientNet) pretrained on ImageNet, with the final classification layer replaced by an embedding layer (e.g., 128-D FC).
2. **Encoding:** Images are resized, normalized, and passed through the backbone. The last layer outputs an $L2$-normalized embedding vector.
3. **Loss:** Contrastive, triplet, or margin-based softmax (ArcFace, CosFace) defines the training signal.
4. **Mining:** Hard negative mining is critical. Easy triplets (where the negative is very different from the anchor) produce zero loss and waste computation. Hard negatives (where the negative looks similar to the anchor but is a different class) drive the learning. Strategies: batch-hard mining, online nearest-neighbor mining.

### Scalable Retrieval with ANN Indexing

With 100M+ database images, exhaustive nearest neighbor search (comparing query to every single embedding) is too slow. Approximate Nearest Neighbor (ANN) indexes trade a small amount of recall for massive speed gains:

- **HNSW (Hierarchical Navigable Small World):** Builds a multi-layer graph. Upper layers have long-range edges (fast approximate search); lower layers refine. Search is $O(\log N)$.
- **Product Quantization (PQ):** Compresses embeddings by splitting them into sub-vectors and quantizing each with a codebook. Reduces memory from 512 bytes per embedding (FP32) to 8–64 bytes, enabling billion-scale in-memory search.

**Two-stage retrieval:**
1. **Coarse search:** Use ANN index to find top-1000 candidates (milliseconds).
2. **Fine re-ranking:** Compute exact cosine similarity between query and the 1000 candidates (microseconds).

### Evaluation Metrics

- **Recall@k:** Fraction of queries where the ground-truth similar image appears in the top-k results.
- **Mean Average Precision (mAP):** Average precision across recall levels, averaged over all queries.
- **Precision@k:** Fraction of top-k results that are relevant.

```mermaid
graph LR
    A[Query Image] --> B[CNN Encoder]
    B --> C[Query Embedding]
    C --> D[ANN Search Index]
    D --> E[Top-K Candidates]
    E --> F[Re-Ranking<br/>(Exact Similarity)]
    F --> G[Final Results]

    H[Database Images] --> I[CNN Encoder]
    I --> J[Database Embeddings]
    J --> K[Build ANN Index]
    K --> D

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

```python
import torch
import torch.nn as nn
import torchvision.models as models

class ImageEncoder(nn.Module):
    """CNN backbone + embedding head for image retrieval."""
    def __init__(self, backbone_name='resnet50', embedding_dim=128,
                 pretrained=True):
        super().__init__()
        backbone = models.resnet50(pretrained=pretrained)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.fc = nn.Linear(backbone.fc.in_features, embedding_dim)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return nn.functional.normalize(x, p=2, dim=1)  # L2 normalize

class TripletLoss(nn.Module):
    """Batch-hard triplet loss with margin."""
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings, labels):
        # embeddings: (N, D), labels: (N,)
        pairwise_dist = torch.cdist(embeddings, embeddings, p=2)  # (N, N)

        # For each anchor, hardest positive = max distance to same class
        # hardest negative = min distance to different class
        mask_pos = labels.unsqueeze(0) == labels.unsqueeze(1)
        mask_neg = ~mask_pos
        # Remove self from positive mask
        mask_pos &= ~torch.eye(len(labels), dtype=torch.bool,
                               device=labels.device)

        # Hardest positive: max distance among same-class pairs
        hardest_pos = (pairwise_dist * mask_pos.float()).max(dim=1).values
        # Hardest negative: min distance among different-class pairs
        # Set positive positions to large value so they don't interfere
        neg_dist = pairwise_dist + (mask_pos.float() * 1e9)
        hardest_neg = neg_dist.min(dim=1).values

        loss = torch.clamp(hardest_pos - hardest_neg + self.margin, min=0)
        return loss.mean()

# Training loop
encoder = ImageEncoder(embedding_dim=128)
optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-4)
criterion = TripletLoss(margin=0.2)

for batch in dataloader:
    images, labels = batch
    embeddings = encoder(images)
    loss = criterion(embeddings, labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### Indexing for Retrieval

```python
import faiss
import numpy as np

# Build index
dimension = 128
database_embeddings = encoder(database_images).cpu().numpy()

# L2-normalized → use inner product (cosine similarity)
index = faiss.IndexFlatIP(dimension)
index.add(database_embeddings)
print(f"Index size: {index.ntotal}")

# Search
query_embedding = encoder(query_image).cpu().numpy()
k = 10
scores, indices = index.search(query_embedding, k)
```

## Interview Angle

**What interviewers ask:**

- "How would you build an image search system that finds visually similar products?"
- "Explain triplet loss and why hard negative mining matters."
- "What is the difference between contrastive loss and triplet loss?"
- "How do you handle large-scale retrieval with billions of images?"
- "What is the trade-off between HNSW and product quantization?"
- "How do you evaluate image retrieval quality?"
- "What happens if your training data has only a few examples per class?"

**What they look for:**
- Understanding that metric learning defines the similarity space — the loss function encodes what "similar" means for your task
- Knowledge of the retrieval stack: embedding → ANN index → re-ranking
- Awareness of failure modes: domain shift, ambiguous similarity, imbalanced training classes

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Using classification accuracy to evaluate retrieval systems. Classification accuracy measures class prediction, not retrieval ranking quality. Use Recall@k or mAP.
    - **Mistake:** Not normalizing embeddings. L2 normalization ensures cosine similarity equals dot product and prevents some dimensions from dominating. Always normalize.
    - **Mistake:** Using easy negatives during training. The model learns nothing from triplets where the anchor and negative are already very different. Hard negative mining is essential.
    - **Mistake:** Ignoring the index updating problem. Adding new images to a deployed system requires either rebuilding the index or supporting incremental updates — HNSW supports this; flat indexes do not.

## Connections

- **Prerequisite:** [Convolutional Neural Networks](../architectures/cnns.md) — Embeddings are extracted by CNN backbones
- **Related:** [Image Fundamentals](image-fundamentals.md) — Color histograms as early retrieval features
- **Related:** [Keypoint and Pose Estimation](keypoint-pose-estimation.md) — Local features and keypoint matching for geometric retrieval
- **System Design:** [Image Search and Similarity](../../ml-system-design/computer-vision/image-search-and-similarity.md) — Production-scale visual search systems

## References

- [FaceNet: A Unified Embedding for Face Recognition and Clustering](https://arxiv.org/abs/1503.03832) — Schroff et al., 2015
- [ArcFace: Additive Angular Margin Loss for Deep Face Recognition](https://arxiv.org/abs/1801.07698) — Deng et al., 2018
- [Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs](https://arxiv.org/abs/1603.09320) — Malkov & Yashunin, 2016
- [Sampling Matters in Deep Embedding Learning](https://arxiv.org/abs/1706.07567) — Wu et al., 2017

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental idea behind metric learning for image retrieval?", "options": ["It classifies each image into predefined categories", "It learns an embedding space where distance between vectors reflects visual similarity — similar images are close, dissimilar images are far apart", "It detects objects in images and uses object labels for search", "It compresses images for efficient storage"], "correct": 1, "explanation": "Metric learning trains a CNN to map images to an embedding space with a carefully designed loss (contrastive, triplet, or margin-based softmax). After training, Euclidean or cosine distance in this embedding space corresponds to visual similarity, and retrieval reduces to nearest neighbor search."}, {"question": "Why is hard negative mining important for triplet loss training?", "options": ["It reduces memory usage", "Easy negatives produce zero loss and no gradient — they waste computation. Hard negatives (dissimilar images that look similar to the anchor) provide the informative gradient that actually improves the embedding space", "It speeds up the forward pass", "It reduces the number of parameters"], "correct": 1, "explanation": "With triplet loss, if the negative is already far from the anchor (easy negative), the loss is 0 and no learning occurs. Only hard negatives — those closer to the anchor than the positive — produce non-zero loss. Without explicit mining, most triplets in a batch are easy negatives and training stagnates."}, {"question": "How does Approximate Nearest Neighbor (ANN) search enable billion-scale image retrieval?", "options": ["By sharding the database across multiple machines", "By trading a small amount of recall for orders-of-magnitude speedup using graph-based (HNSW) or quantization-based (PQ) indexes that avoid exhaustive comparison", "By using a smaller embedding dimension", "By caching popular queries"], "correct": 1, "explanation": "Exhaustive search (comparing the query to every database embedding) is O(N) and takes seconds for 100M+ images. ANN indexes (HNSW: multi-layer graph, product quantization: compressed codes) reduce this to O(log N) or O(1) with minimal recall loss, enabling 10ms search at billion scales."}, {"question": "What does Recall@k measure in image retrieval evaluation?", "options": ["The precision of the top-k results", "The fraction of queries for which the ground-truth relevant image appears in the top-k retrieved results", "The total number of relevant images in the database", "The time taken to retrieve k results"], "correct": 1, "explanation": "Recall@k = (number of queries where the relevant image is in top-k results) / (total queries). Unlike Precision@k (which measures result quality), Recall@k measures whether the system successfully retrieved the correct item, regardless of what else was retrieved."}, {"question": "What is the role of L2 normalization on embeddings in image retrieval?", "options": ["It makes embeddings have unit length, so cosine similarity equals dot product, preventing some dimensions from dominating the distance calculation", "It reduces the embedding dimension", "It speeds up training", "It improves classification accuracy"], "correct": 0, "explanation": "L2 normalization projects all embeddings onto the unit hypersphere. This ensures that cosine similarity (which measures angle, not magnitude) is the distance metric. Without normalization, embeddings with larger magnitudes would dominate nearest neighbor search, and the dot product would reflect magnitude as much as direction."}]'></div>

