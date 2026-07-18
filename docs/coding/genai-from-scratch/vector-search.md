---
title: "Vector Search from Scratch"
tags:
  - genai
  - retrieval
  - "difficulty: medium"
last_reviewed: 2026-07
---

# Vector Search from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Vector Databases](../../genai/rag/vector-databases.md)

## TL;DR

Vector search finds the nearest neighbors to a query vector in high-dimensional space. We implement brute-force search (exact), Locality-Sensitive Hashing with random hyperplanes (approximate), and a simplified HNSW graph, then compare their accuracy-speed tradeoffs. This is the core engine behind RAG, semantic search, and every vector database.

## Intuition

Vector search is just "find me the most similar items." Given a query embedding, we want the $k$ database vectors closest to it by cosine similarity or L2 distance. Brute force checks every vector (exact but slow). LSH hashes similar vectors to the same bucket (fast but approximate). HNSW builds a navigable graph (fast and accurate).

!!! tip "Why This Matters for GenAI"
    RAG (Retrieval-Augmented Generation) embeds documents into vectors, stores them, and retrieves the most relevant ones at query time. Vector search is the retrieval step — it's what makes RAG fast enough for production.

## Architecture

```mermaid
flowchart LR
    Query["Query Vector"] --> Method{"Search Method"}
    Method -->|Brute Force| BF["Exact NN<br>O(nd)"]
    Method -->|LSH| LSH["Hash to Buckets<br>Approximate"]
    Method -->|HNSW| HNSW["Navigable Graph<br>Fast & Accurate"]
    BF --> Results["Top-k Results"]
    LSH --> Results
    HNSW --> Results

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Brute-Force Search

Compute the distance from the query to every database vector. Return the $k$ smallest. Simple, exact, $O(N \cdot d)$ per query.

### Locality-Sensitive Hashing (LSH)

Project vectors onto random hyperplanes. Vectors on the same side of a hyperplane get a 1; the other side gets 0. Multiple hyperplanes create a hash code. Vectors with similar hash codes are likely near each other.

### HNSW (Hierarchical Navigable Small World)

Build a multi-layer graph where each node connects to nearby nodes. Search starts at the top layer (long-range links) and descends, refining the neighborhood at each level. Upper layers provide long-range connections (like highways); lower layers provide short-range ones (like local streets).

## Key Equations

**Cosine similarity:**

Cosine similarity measures the angle between two vectors, ignoring their magnitude.

$$\text{cosine}(a, b) = \frac{a \cdot b}{\|a\| \cdot \|b\|}$$

<!-- eli5-skip: explained in prose above -->

A value of 1 means identical direction; 0 means orthogonal; -1 means opposite.

???+ eli5 "🧸 Explain Like I'm 5"
    Cosine similarity cares about direction, not length. Imagine two arrows fired from the same point: it ignores how long each arrow is and only asks whether they point the same way. If they fly parallel the score is **1**; if perpendicular, **0**; if opposite, **−1**. You get it by taking the dot product **a · b** — how much they overlap — and dividing by the product of their lengths **‖a‖ · ‖b‖**, which cancels out magnitude. That is why it suits text embeddings: a short sentence about cats and a long paragraph about cats both point in the same "cat direction," so cosine calls them similar despite very different lengths.

**L2 distance:**

L2 distance measures the straight-line distance between two points in vector space.

$$\text{L2}(a, b) = \sqrt{\sum_i (a_i - b_i)^2}$$

<!-- eli5-skip: explained in prose above -->

This is the Euclidean distance from geometry, generalized to d dimensions.

???+ eli5 "🧸 Explain Like I'm 5"
    L2 distance is the straight-line gap between two points. Drop two pins on a map and pull a tape measure between them — that is the **L2 distance**. Subtract each coordinate, square the difference, sum them all, and take the square root: **√Σ_i (a_i − b_i)²**. Unlike cosine, L2 cares about where the points physically sit, not only which way they face. Two embeddings far apart in space but pointing the same direction can have high L2 distance yet high cosine similarity, so the choice depends on whether your task cares about direction (meaning) or absolute position (clustering in space).

**LSH hash function:**

The hash function projects a vector onto a random hyperplane and records which side it lands on.

$$h(v) = \text{sign}(r \cdot v)$$

<!-- eli5-skip: explained in prose above -->

where $r$ is a random hyperplane normal. Positive means one side of the hyperplane; negative means the other.

???+ eli5 "🧸 Explain Like I'm 5"
    LSH labels nearby vectors with the same code so you can skip comparing distant ones. Picture shining a flashlight straight down on a sheet of paper dotted with your vectors; the beam's edge is a **random hyperplane** **r**. Dots in the light get a **1**, dots in shadow get a **0**. Repeat with many flashlights at different angles and each dot earns a binary code — its **hash h(v) = sign(r · v)**. Close dots land on the same side of most beams, so they share a hash. At search time you only compare against dots in the matching bucket, slashing the work.

**HNSW search:** Greedy beam search through layers, expanding neighbors at each layer.

=== "Full Implementation"

    ```python
    import numpy as np
    from collections import defaultdict
    from typing import List, Tuple, Optional
    
    
    def cosine_similarity(a, b):
        """
        Compute cosine similarity between two vectors.
    
        Args:
            a: (d,) vector
            b: (d,) vector or (N, d) matrix
    
        Returns:
            scalar or (N,) array of similarities
        """
        if b.ndim == 1:
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        # Batch: a is (d,), b is (N, d)
        a_norm = np.linalg.norm(a)
        b_norms = np.linalg.norm(b, axis=1)
        return (b @ a) / (a_norm * b_norms + 1e-8)
    
    
    def l2_distance(a, b):
        """
        Compute L2 distance between two vectors.
    
        Args:
            a: (d,) vector
            b: (d,) vector or (N, d) matrix
    
        Returns:
            scalar or (N,) array of distances
        """
        if b.ndim == 1:
            return np.linalg.norm(a - b)
        return np.linalg.norm(b - a[np.newaxis, :], axis=1)
    
    
    # ============================================================
    # Brute-Force Nearest Neighbor (Exact)
    # ============================================================
    
    class BruteForceNN:
        """
        Exact nearest neighbor search by brute force.
        Supports cosine similarity and L2 distance.
        """
    
        def __init__(self, metric='cosine'):
            self.metric = metric
            self.vectors = None
    
        def fit(self, vectors):
            """
            Index a set of vectors.
    
            Args:
                vectors: (N, d) array of database vectors
            """
            self.vectors = np.array(vectors, dtype=np.float32)
            # Pre-normalize for cosine
            if self.metric == 'cosine':
                norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
                self.vectors_normed = self.vectors / (norms + 1e-8)
            return self
    
        def search(self, query, k=5):
            """
            Find k nearest neighbors.
    
            Args:
                query: (d,) query vector
                k: number of neighbors
    
            Returns:
                (indices, distances) -- (k,) arrays
            """
            if self.metric == 'cosine':
                # Cosine similarity via dot product on normalized vectors
                query_normed = query / (np.linalg.norm(query) + 1e-8)
                scores = self.vectors_normed @ query_normed
                # Top-k by score (highest = most similar)
                top_k = np.argsort(scores)[-k:][::-1]
                return top_k, scores[top_k]
            else:
                distances = l2_distance(query, self.vectors)
                # Top-k by distance (lowest = nearest)
                top_k = np.argsort(distances)[:k]
                return top_k, distances[top_k]
    
    
    # ============================================================
    # LSH with Random Hyperplanes
    # ============================================================
    
    class LSHIndex:
        """
        Locality-Sensitive Hashing using random hyperplanes.
    
        Each hyperplane divides the space in half. Vectors on the same
        side get a 1-bit, the other side gets 0-bit. Multiple hyperplanes
        create a hash code. Only vectors with matching hash codes are
        compared exactly.
        """
    
        def __init__(self, n_hyperplanes=16, metric='cosine'):
            """
            Args:
                n_hyperplanes: number of random hyperplanes (hash bits)
                metric: 'cosine' or 'l2'
            """
            self.n_bits = n_hyperplanes
            self.metric = metric
            self.hyperplanes = None
            self.hash_tables = defaultdict(list)
            self.vectors = None
    
        def _hash(self, vectors):
            """
            Hash vectors using random hyperplanes.
    
            Args:
                vectors: (N, d) or (d,)
    
            Returns:
                list of hash codes (tuples of 0/1)
            """
            # Project onto hyperplanes: (N, n_bits)
            projections = vectors @ self.hyperplanes.T
            # Convert to binary: 1 if positive, 0 if negative
            bits = (projections > 0).astype(int)
    
            if bits.ndim == 1:
                return tuple(bits)
            return [tuple(b) for b in bits]
    
        def fit(self, vectors):
            """
            Index vectors with random hyperplane hashing.
    
            Args:
                vectors: (N, d) array
            """
            self.vectors = np.array(vectors, dtype=np.float32)
            d = self.vectors.shape[1]
    
            # Generate random hyperplanes
            self.hyperplanes = np.random.randn(self.n_bits, d).astype(np.float32)
            self.hyperplanes /= np.linalg.norm(
                self.hyperplanes, axis=1, keepdims=True
            )
    
            # Hash all vectors and build the index
            self.hash_tables = defaultdict(list)
            hashes = self._hash(self.vectors)
            for idx, h in enumerate(hashes):
                self.hash_tables[h].append(idx)
    
            return self
    
        def search(self, query, k=5, n_probe=1):
            """
            Search for k nearest neighbors.
    
            Args:
                query: (d,) query vector
                k: number of neighbors
                n_probe: number of hash buckets to probe
    
            Returns:
                (indices, distances)
            """
            query = query.astype(np.float32)
    
            # Hash the query
            query_hash = self._hash(query)
    
            # Collect candidates from the same bucket (and nearby buckets)
            candidates = set()
            candidates.update(self.hash_tables.get(query_hash, []))
    
            # Probe nearby buckets by flipping bits
            if n_probe > 1:
                hash_arr = np.array(query_hash)
                for i in range(self.n_bits):
                    if len(candidates) >= k * 10:
                        break
                    flipped = hash_arr.copy()
                    flipped[i] = 1 - flipped[i]
                    candidates.update(
                        self.hash_tables.get(tuple(flipped), [])
                    )
    
            if not candidates:
                # Fallback: search everything
                candidates = set(range(len(self.vectors)))
    
            candidates = list(candidates)
    
            # Exact comparison on candidates
            candidate_vectors = self.vectors[candidates]
            if self.metric == 'cosine':
                scores = cosine_similarity(query, candidate_vectors)
                top_local = np.argsort(scores)[-k:][::-1]
                return (
                    np.array(candidates)[top_local],
                    scores[top_local],
                )
            else:
                distances = l2_distance(query, candidate_vectors)
                top_local = np.argsort(distances)[:k]
                return (
                    np.array(candidates)[top_local],
                    distances[top_local],
                )
    
    
    # ============================================================
    # Simplified HNSW
    # ============================================================
    
    class SimpleHNSW:
        """
        Simplified Hierarchical Navigable Small World graph.
    
        This is a minimal implementation for understanding the core idea:
        - Build a graph where each node connects to its nearest neighbors
        - Search by greedy traversal from an entry point
        - Multi-layer structure: upper layers have long-range links
        """
    
        def __init__(self, max_neighbors=16, ef_construction=50, max_layers=4):
            """
            Args:
                max_neighbors: max connections per node (M in the paper)
                ef_construction: beam width during construction
                max_layers: number of layers in the hierarchy
            """
            self.M = max_neighbors
            self.ef = ef_construction
            self.max_layers = max_layers
            self.vectors = None
            self.graph = defaultdict(list)  # node_id -> list of neighbor_ids
            self.entry_point = 0
            self.layers = {}  # node_id -> layer assignment
    
        def _select_neighbors(self, node_id, candidates, M):
            """Select M nearest neighbors from candidates."""
            if len(candidates) <= M:
                return candidates
    
            distances = l2_distance(
                self.vectors[node_id],
                self.vectors[np.array(candidates)]
            )
            sorted_indices = np.argsort(distances)[:M]
            return [candidates[i] for i in sorted_indices]
    
        def _search_layer(self, query, entry_points, ef, layer):
            """
            Beam search in a single layer.
    
            Args:
                query: (d,) query vector
                entry_points: list of starting node IDs
                ef: beam width
                layer: layer number
    
            Returns:
                list of nearest node IDs
            """
            visited = set(entry_points)
            candidates = list(entry_points)
            results = list(entry_points)
    
            # Compute distances to entry points
            distances = {
                ep: l2_distance(query, self.vectors[ep])
                for ep in entry_points
            }
    
            while candidates:
                # Pick closest candidate
                candidates.sort(key=lambda x: distances[x])
                closest = candidates.pop(0)
    
                # Check if we should stop
                if results and len(results) >= ef:
                    worst_result = max(results, key=lambda x: distances.get(x, 0))
                    if distances.get(closest, float('inf')) > distances.get(
                        worst_result, float('inf')
                    ):
                        break
    
                # Explore neighbors
                for neighbor in self.graph.get((closest, layer), []):
                    if neighbor in visited:
                        continue
                    visited.add(neighbor)
    
                    dist = l2_distance(query, self.vectors[neighbor])
                    distances[neighbor] = dist
    
                    candidates.append(neighbor)
    
                    if len(results) < ef:
                        results.append(neighbor)
                    else:
                        worst = max(results, key=lambda x: distances.get(x, 0))
                        if dist < distances.get(worst, float('inf')):
                            results.remove(worst)
                            results.append(neighbor)
    
            # Sort results by distance
            results.sort(key=lambda x: distances.get(x, float('inf')))
            return results
    
        def fit(self, vectors):
            """
            Build the HNSW graph.
    
            Args:
                vectors: (N, d) array
            """
            self.vectors = np.array(vectors, dtype=np.float32)
            N = len(self.vectors)
    
            for i in range(N):
                # Assign layer (exponential distribution)
                layer = 0
                while np.random.random() < 0.5 and layer < self.max_layers - 1:
                    layer += 1
                self.layers[i] = layer
    
                if i == 0:
                    self.entry_point = 0
                    continue
    
                # Search from top layer down to layer+1
                curr_entry = [self.entry_point]
                for l in range(self.max_layers - 1, layer, -1):
                    curr_entry = self._search_layer(
                        self.vectors[i], curr_entry, 1, l
                    )
    
                # Search and connect at each layer
                for l in range(min(layer, self.max_layers - 1), -1, -1):
                    neighbors = self._search_layer(
                        self.vectors[i], curr_entry, self.ef, l
                    )
    
                    # Connect to nearest M neighbors
                    selected = self._select_neighbors(i, neighbors, self.M)
                    self.graph[(i, l)] = selected
    
                    # Add reverse edges
                    for nb in selected:
                        if (nb, l) not in self.graph:
                            self.graph[(nb, l)] = []
                        if i not in self.graph[(nb, l)]:
                            self.graph[(nb, l)].append(i)
                            # Prune if too many neighbors
                            if len(self.graph[(nb, l)]) > self.M * 2:
                                self.graph[(nb, l)] = self._select_neighbors(
                                    nb, self.graph[(nb, l)], self.M
                                )
    
                    curr_entry = neighbors
    
                # Update entry point if this node is at a higher layer
                if layer > self.layers.get(self.entry_point, 0):
                    self.entry_point = i
    
            return self
    
        def search(self, query, k=5):
            """
            Search for k nearest neighbors.
    
            Args:
                query: (d,) query vector
                k: number of neighbors
    
            Returns:
                (indices, distances)
            """
            query = query.astype(np.float32)
    
            # Search from top layer to layer 1
            curr_entry = [self.entry_point]
            for l in range(self.max_layers - 1, 0, -1):
                curr_entry = self._search_layer(query, curr_entry, 1, l)
    
            # Search layer 0 with larger beam
            results = self._search_layer(query, curr_entry, max(self.ef, k * 2), 0)
    
            # Return top-k
            results = results[:k]
            distances = [l2_distance(query, self.vectors[r]) for r in results]
            return np.array(results), np.array(distances)
    
    
    # ============================================================
    # Demo and Comparison
    # ============================================================
    
    if __name__ == "__main__":
        np.random.seed(42)
    
        # Generate random database and query vectors
        N, d = 5000, 128
        vectors = np.random.randn(N, d).astype(np.float32)
        query = np.random.randn(d).astype(np.float32)
        k = 10
    
        # 1. Brute Force (ground truth)
        print("=== Brute Force (Exact) ===")
        bf = BruteForceNN(metric='cosine').fit(vectors)
        bf_indices, bf_scores = bf.search(query, k)
        print(f"  Top-{k} indices: {bf_indices[:5]}...")
        print(f"  Top-{k} scores: {bf_scores[:5]}")
    
        # 2. LSH
        print("\n=== LSH (16 hyperplanes) ===")
        lsh = LSHIndex(n_hyperplanes=16, metric='cosine').fit(vectors)
        lsh_indices, lsh_scores = lsh.search(query, k, n_probe=4)
    
        # Compute recall
        recall = len(set(bf_indices) & set(lsh_indices)) / k
        print(f"  Recall@{k}: {recall:.2%}")
        print(f"  Top-{k} indices: {lsh_indices[:5]}...")
    
        # 3. HNSW
        print("\n=== Simplified HNSW ===")
        hnsw = SimpleHNSW(max_neighbors=16, ef_construction=50, max_layers=3)
        hnsw.fit(vectors[:1000])  # Smaller dataset for HNSW demo
        hnsw_indices, hnsw_distances = hnsw.search(query, k)
    
        # Compare against brute force on the same subset
        bf_sub = BruteForceNN(metric='l2').fit(vectors[:1000])
        bf_sub_indices, _ = bf_sub.search(query, k)
    
        recall_hnsw = len(set(bf_sub_indices) & set(hnsw_indices)) / k
        print(f"  Recall@{k}: {recall_hnsw:.2%}")
        print(f"  Top-{k} indices: {hnsw_indices[:5]}...")
    
        # 4. Speed comparison
        import time
    
        print("\n=== Speed Comparison (N={}, d={}) ===".format(N, d))
    
        # Brute force
        start = time.time()
        for _ in range(100):
            bf.search(query, k)
        bf_time = (time.time() - start) / 100 * 1000
        print(f"  Brute Force: {bf_time:.2f} ms/query")
    
        # LSH
        start = time.time()
        for _ in range(100):
            lsh.search(query, k, n_probe=4)
        lsh_time = (time.time() - start) / 100 * 1000
        print(f"  LSH:         {lsh_time:.2f} ms/query")
    
        # HNSW (on subset)
        start = time.time()
        for _ in range(100):
            hnsw.search(query, k)
        hnsw_time = (time.time() - start) / 100 * 1000
        print(f"  HNSW:        {hnsw_time:.2f} ms/query (N=1000)")
    
        print("\n=== Product Quantization Concept ===")
        print("PQ divides d-dimensional vectors into m subspaces,")
        print("quantizes each subspace independently with k-means (256 centroids).")
        print("Each vector becomes m bytes instead of d*4 floats.")
        print("Distance is approximated via lookup tables.")
    
    ```

=== "Step-by-Step"

    ### 1. Brute Force

    The simplest approach: compute the distance from the query to every vector, sort, return the top $k$. This is exact and serves as our ground truth. With numpy, the batch distance computation is fast but still $O(Nd)$ per query.

    ### 2. LSH

    Random hyperplanes partition the space. Vectors on the same side of all hyperplanes get the same hash code and land in the same bucket. During search, we hash the query, look up the matching bucket, and only compare against those vectors. We also probe nearby buckets (flipping one bit at a time) to improve recall.

    **Accuracy vs. Speed**: More hyperplanes produce smaller buckets — faster search but lower recall. Fewer hyperplanes create larger buckets — slower search but higher recall. Tune this to your latency budget.

    ### 3. HNSW

    HNSW builds a multi-layer graph. Upper layers have long-range connections (like highways), lower layers have short-range connections (like local streets). Search starts at the top, greedily finding the nearest node, then descends to refine. At layer 0, it does a local beam search to find the true nearest neighbors.

    ### 4. Product Quantization (PQ)

    PQ compresses vectors by splitting each $d$-dimensional vector into $m$ sub-vectors, running k-means on each sub-space, and storing just the cluster assignment (1 byte each). A 128-dimensional float32 vector (512 bytes) becomes 128 bytes with $m = 128$. Distances are approximated via precomputed lookup tables.



## Comparison Table

| Method | Build Time | Query Time | Accuracy | Memory |
|--------|-----------|------------|----------|--------|
| Brute Force | $O(1)$ | $O(Nd)$ | 100% | $O(Nd)$ |
| LSH | $O(Nd \cdot B)$ | $O(Nd / 2^B)$ | 70-95% | $O(Nd + N)$ |
| HNSW | $O(N \cdot M \cdot \log N)$ | $O(\log N)$ | 95-99% | $O(N \cdot M)$ |
| PQ | $O(N \cdot m \cdot K)$ | $O(N \cdot m)$ | 85-95% | $O(N \cdot m)$ |

where $N$ = dataset size, $d$ = dimension, $B$ = number of hash bits, $M$ = max neighbors, $K$ = PQ codebook size (typically 256).

!!! warning "Recall vs. Speed"
    There's no free lunch. LSH is fast but recall drops with high-dimensional data. HNSW is the best all-around but uses more memory. PQ compresses aggressively but sacrifices some accuracy. Production systems (Pinecone, Weaviate, Milvus) often combine HNSW + PQ.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Brute force is exact but $O(N)$ — doesn't scale to millions of vectors
    - LSH uses random projections to bucket similar vectors; recall depends on the number of hyperplanes
    - HNSW is the gold standard for approximate NN: $O(\log N)$ query time, >95% recall
    - PQ compresses vectors from 4 bytes/dimension to 1 byte/dimension with acceptable accuracy loss
    - Real vector databases (Pinecone, Milvus) combine HNSW for graph structure with PQ for compression

**Common question phrasings:**

- "How would you implement vector search for a RAG system?"
- "Explain LSH and its tradeoffs."
- "How does HNSW work?"

## Common Follow-Up Questions

- **Q: Why not just use brute force with numpy?**
  A: For 1M vectors at 768 dimensions, brute force takes ~10ms per query. HNSW takes ~0.1ms. At 1000 queries per second (QPS), that's the difference between 10 servers and 1 server.

- **Q: How does this relate to FAISS?**
  A: FAISS (Facebook AI Similarity Search) implements brute force, IVF (inverted file index), HNSW, and PQ in optimized C++/CUDA. It's the gold standard for vector search. Our numpy implementations capture the same ideas.

- **Q: What about IVF (Inverted File Index)?**
  A: IVF partitions the space with k-means clusters. During search, you only check the nearest clusters. It's simpler than HNSW but less accurate. Often combined with PQ: IVF-PQ.

## Common Mistakes & Bugs

!!! warning "Watch Out"
    - **Not normalizing for cosine similarity**: If you use cosine similarity, vectors MUST be normalized before indexing. Otherwise the dot product doesn't equal cosine similarity.
    - **LSH with too few hyperplanes**: 8 hyperplanes = 256 buckets. For 1M vectors, that's ~4K vectors per bucket — barely better than brute force. Use 16-20 hyperplanes.
    - **HNSW with too few neighbors**: $M = 4$ gives a sparse graph with poor recall. $M = 16$ is a good default. $M = 64$ uses too much memory.
    - **Forgetting to probe nearby buckets in LSH**: Only checking the exact hash bucket gives poor recall. Always probe at least the 1-bit-flip neighbors.
    - **Off-by-one in top-k**: `np.argsort(distances)[:k]` returns the indices of the k smallest distances. Don't forget `[:k]` — without it you get all indices sorted.
    - **Using L2 when you should use cosine**: For normalized embeddings (common in NLP), L2 and cosine give the same ranking. But for unnormalized embeddings, the choice matters.

## Connections

- **Prerequisite:** [LoRA Layer](lora-layer.md) — fine-tuned models produce the embeddings searched over
- **Related:** [BPE Tokenizer](bpe-tokenizer.md) — tokenization converts text to tokens before embedding
- **Next:** [Attention Mechanism](../../coding/implement-from-scratch/attention-mechanism.md) — cross-attention in RAG uses retrieved vectors

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does Locality-Sensitive Hashing (LSH) with random hyperplanes work for approximate nearest neighbor search?", "options": ["It clusters vectors using k-means and searches only the nearest cluster", "It projects vectors onto random hyperplanes, assigns binary hash codes based on which side they fall on, and only compares vectors in the same bucket", "It builds a tree structure where each node splits on the highest-variance dimension", "It quantizes each vector dimension to a single bit using threshold values"], "correct": 1, "explanation": "LSH generates random hyperplane normals, computes the dot product of each vector with each hyperplane, and assigns a 1-bit if positive or 0-bit if negative. Vectors with the same hash code land in the same bucket and are likely nearby, so only those are compared exactly during search."}, {"question": "Why must vectors be normalized before using cosine similarity in a brute-force search index?", "options": ["Normalization reduces the dimensionality of the vectors", "Without normalization, the dot product does not equal cosine similarity, since cosine divides by the product of norms", "Normalized vectors use less memory in the index", "Normalization is only required for L2 distance, not cosine similarity"], "correct": 1, "explanation": "Cosine similarity is defined as (a · b) / (||a|| × ||b||). If vectors are pre-normalized to unit length, the denominator becomes 1 and the dot product directly equals cosine similarity. Without normalization, the raw dot product would be incorrect."}, {"question": "What is the key structural advantage of HNSW over LSH for vector search?", "options": ["HNSW uses random projections while LSH uses graphs", "HNSW builds a multi-layer graph with long-range links on top layers and short-range links on lower layers, enabling O(log N) greedy search", "HNSW always achieves 100% recall while LSH is approximate", "HNSW requires no build time while LSH requires indexing"], "correct": 1, "explanation": "HNSW creates a hierarchical graph where upper layers have long-range connections (like highways) for coarse navigation, and lower layers have short-range connections for fine-grained local search. This structure enables greedy search that converges in O(log N) steps with 95-99% recall."}, {"question": "How does Product Quantization (PQ) compress vectors?", "options": ["It removes dimensions with the lowest variance using PCA", "It splits each vector into m sub-vectors, runs k-means on each sub-space, and stores only the cluster assignment (1 byte each)", "It stores only the top-k largest values in each vector", "It converts floating-point vectors to integer representations"], "correct": 1, "explanation": "PQ divides a d-dimensional vector into m sub-vectors, independently clusters each sub-space into 256 centroids (k-means), and replaces each sub-vector with its 1-byte cluster ID. A 128-dim float32 vector (512 bytes) becomes 128 bytes, with distances approximated via precomputed lookup tables."}, {"question": "What is the query time complexity of HNSW compared to brute-force search?", "options": ["HNSW is O(N·d), same as brute force", "HNSW is O(log N), dramatically faster than brute force O(N·d) for large datasets", "HNSW is O(1) constant time regardless of dataset size", "HNSW is O(N·M) where M is the number of neighbors, always slower than brute force"], "correct": 1, "explanation": "HNSW achieves O(log N) query time by greedily navigating a hierarchical graph from long-range to short-range connections. For 1M vectors, this means ~20 steps instead of 1M comparisons, making it roughly 100x faster than brute force in practice."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np
from collections import defaultdict

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def brute_force_search(query, database, k=5):
    \"\"\"Brute force nearest neighbor search.\"\"\"
    similarities = [cosine_similarity(query, vec) for vec in database]
    top_k_indices = np.argsort(similarities)[-k:][::-1]
    return top_k_indices, [similarities[i] for i in top_k_indices]

def lsh_search(query, database, hyperplanes, k=5):
    \"\"\"LSH with random hyperplanes.\"\"\"
    def hash_vector(v, planes):
        return tuple((v @ planes.T > 0).astype(int))
    
    # Hash query
    query_hash = hash_vector(query, hyperplanes)
    
    # Find similar vectors (same hash or 1-bit flip)
    candidates = []
    for i, vec in enumerate(database):
        vec_hash = hash_vector(vec, hyperplanes)
        # Check Hamming distance
        hamming = sum(a != b for a, b in zip(query_hash, vec_hash))
        if hamming <= 1:  # same or 1-bit flip
            candidates.append(i)
    
    if not candidates:
        candidates = list(range(len(database)))
    
    # Score candidates
    similarities = [(cosine_similarity(query, database[i]), i) for i in candidates]
    similarities.sort(reverse=True)
    return [i for _, i in similarities[:k]], [s for s, _ in similarities[:k]]

# Example
np.random.seed(42)
n_vectors = 100
d = 16

# Generate random database
database = np.random.randn(n_vectors, d)

# Generate query
query = np.random.randn(d)

# Brute force
bf_indices, bf_sims = brute_force_search(query, database, k=3)
print('Brute Force Search:')
for i, (idx, sim) in enumerate(zip(bf_indices, bf_sims)):
    print(f'  {i+1}. Index {idx}, similarity: {sim:.3f}')

print()

# LSH
n_hyperplanes = 8
hyperplanes = np.random.randn(n_hyperplanes, d)
lsh_indices, lsh_sims = lsh_search(query, database, hyperplanes, k=3)
print('LSH Search (8 hyperplanes):')
for i, (idx, sim) in enumerate(zip(lsh_indices, lsh_sims)):
    print(f'  {i+1}. Index {idx}, similarity: {sim:.3f}')

print()
print(f'Brute force found: {bf_indices}')
print(f'LSH found: {lsh_indices}')
print(f'Overlap: {len(set(bf_indices) & set(lsh_indices))}/3')
"></div>

<div class="flashcard-deck" data-deck-id="vector-search" data-cards='[{"front": "How does Locality-Sensitive Hashing (LSH) with random hyperplanes work?", "back": "It projects vectors onto random hyperplanes and assigns binary hash codes based on which side they fall on. Only vectors in the same bucket are compared exactly."}, {"front": "Why must vectors be normalized before using cosine similarity in a search index?", "back": "Without normalization, the dot product does not equal cosine similarity. Cosine similarity divides by the product of norms; pre-normalization makes dot product sufficient."}, {"front": "What is the key structural advantage of HNSW over LSH for vector search?", "back": "HNSW builds a multi-layer graph with long-range links on top layers and short-range links on lower layers, enabling O(log N) greedy search with >95% recall."}, {"front": "What is Product Quantization (PQ) and what does it compress?", "back": "PQ splits d-dimensional vectors into m sub-vectors, runs k-means on each subspace, and stores just the cluster assignment (1 byte each). A 128-dim float32 vector becomes 128 bytes."}, {"front": "What is the time complexity of brute-force nearest neighbor search?", "back": "O(N * d) per query: compute distance from query to each of N database vectors, each distance computation being O(d)."}, {"front": "Why is HNSW considered the gold standard for approximate nearest neighbor search?", "back": "It achieves O(log N) query time with >95% recall, making it the best accuracy-speed tradeoff. Used by Pinecone, Weaviate, and Milvus."}, {"front": "What is IVF (Inverted File Index) and how does it work?", "back": "IVF partitions the vector space with k-means clusters. During search, only the nearest clusters are checked. Simpler than HNSW but less accurate."}]'></div>

