---
title: "Graph Theory Foundations"
tags:
  - information-theory
  - graphs
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Graph Theory Foundations

## TL;DR

A graph is just dots (called nodes) connected by lines (called edges). Think of a social network: people are dots, friendships are lines. Graph theory is the toolkit for reasoning about these connection structures — which groups of people are tightly connected, who is the most influential, what is the shortest path between two people. For ML, graphs appear everywhere: recommendation systems (users connected to products they like), knowledge bases (facts connected to related facts), and molecules (atoms connected by bonds). **Graph Neural Networks (GNNs)** work by letting each node gather information from its neighbors, like each person in a network updating their opinion based on what their friends think.

## Intuition

A graph is a social network: people (nodes) connected by friendships (edges). Some friends are close (weighted edges). Some relationships go one way (directed edges). The graph's structure — who's connected to whom — determines how information flows.

Graph theory gives you tools to answer: Which people form tight-knit clusters (community detection)? How many handshakes to connect any two people (shortest path)? Who is the most influential person (centrality)? And for GNNs: how do you aggregate a person's friend group to update their representation (message passing)?

```mermaid
graph TD
    subgraph "Graph Representations"
        A["Adjacency Matrix A<br/>A_ij = 1 if edge i→j"]
        B["Laplacian L = D - A<br/>D = degree matrix"]
        C["Normalized Laplacian<br/>L_norm = D^(-1/2) L D^(-1/2)"]
    end
    subgraph "GNN Operations"
        D["Message Passing:<br/>h_v^(k+1) = σ(W · AGG(h_u^k for u in N(v)))"]
        E["Graph Convolution:<br/>H' = σ(D̃^(-1/2) Ã D̃^(-1/2) H W)"]
    end
    subgraph "Applications"
        F["Community detection<br/>via spectral clustering"]
        G["Node classification<br/>via GNN"]
        H["Link prediction<br/>via embeddings"]
    end
    A --> D
    B --> E
    C --> E
    D --> F
    D --> G
    E --> G
    E --> H

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Graph Definitions

A **graph** $G = (V, E)$ consists of $n = |V|$ nodes (vertices) and $m = |E|$ edges. Edges can be:
- **Undirected** ($(i, j) \in E \iff (j, i) \in E$) — symmetric relationships
- **Directed** ($(i, j) \in E$ does not imply $(j, i) \in E$)
- **Weighted** ($w_{ij} \in \mathbb{R}$) — strength of connection
- **Unweighted** ($w_{ij} \in \{0, 1\}$) — binary connection

### Adjacency Matrix

The adjacency matrix $\mathbf{A} \in \{0, 1\}^{n \times n}$ encodes edge existence:

$$A_{ij} = \begin{cases} 1 & \text{if } (i, j) \in E \\ 0 & \text{otherwise} \end{cases}$$

For undirected graphs, $\mathbf{A}$ is symmetric. For weighted graphs, $A_{ij} = w_{ij}$.

**Mini-example:** A triangle (3 nodes, all connected):

$$\mathbf{A} = \begin{bmatrix} 0 & 1 & 1 \\ 1 & 0 & 1 \\ 1 & 1 & 0 \end{bmatrix}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Draw a seating plan on grid paper: rows are people, columns are people. Every cell
    where two people are friends gets a tick; all others get a cross. That grid is the
    adjacency matrix. The case definition is just the rule for filling it in: "is there
    an edge between i and j? Yes → put a 1, no → put a 0." The triangle example shows
    three friends where everyone knows everyone else — every off-diagonal cell is 1,
    every diagonal is 0 (you can't be your own friend in this model). For weighted
    graphs, replace the 1 with the friendship strength (how often they text, say). For
    undirected graphs the grid is a mirror image across the diagonal, because if Alice
    is friends with Bob, Bob is friends with Alice. This single matrix is the starting
    point for every graph algorithm — BFS, PageRank, GNNs, all read from this grid.

| Symbol | Meaning |
|---|---|
| $\mathbf{A}$ | adjacency matrix (n × n) |
| $A_{ij}$ | edge weight from node i to j |
| $\mathbf{D}$ | degree matrix (diagonal, $D_{ii} = \sum_j A_{ij}$) |

### Degree and Degree Matrix

The **degree** $d_i = \sum_j A_{ij}$ counts connections. For directed graphs: out-degree $d_i^+ = \sum_j A_{ij}$ and in-degree $d_i^- = \sum_j A_{ji}$.

The **degree matrix** $\mathbf{D}$ is diagonal: $D_{ii} = d_i$.

### Graph Laplacian

The **unnormalized Laplacian** is the fundamental operator for spectral graph theory:

$$\mathbf{L} = \mathbf{D} - \mathbf{A}$$

Properties:
- $\mathbf{L}$ is symmetric positive semi-definite
- Eigenvalues $0 = \lambda_1 \leq \lambda_2 \leq \dots \leq \lambda_n$
- The constant vector $\mathbf{1}$ is the eigenvector for $\lambda_1 = 0$
- $\lambda_2$ (the **algebraic connectivity**) > 0 iff the graph is connected
- $\mathbf{x}^T \mathbf{L} \mathbf{x} = \sum_{(i,j) \in E} A_{ij} (x_i - x_j)^2$ — measures smoothness of $\mathbf{x}$ over edges

**Mini-example:** Triangle graph degree matrix $\mathbf{D} = \text{diag}(2, 2, 2)$.

$$\mathbf{L} = \begin{bmatrix} 2 & -1 & -1 \\ -1 & 2 & -1 \\ -1 & -1 & 2 \end{bmatrix}$$

Eigenvalues: $[0, 3, 3]$. $\lambda_2 = 3 > 0$, confirming the graph is connected.

???+ eli5 "🧸 Explain Like I'm 5"
    The Laplacian measures how "bumpy" values are across a graph. If every node has the same number, the bumpiness is zero. If neighbors are very different, the bumpiness is high. The eigenvalues of this bumpiness-measurer tell you about the graph's shape — the smallest non-zero eigenvalue (λ₂) tells you how hard it is to cut the graph into two pieces.

### Normalized Laplacian


This equation gives the formal version of the idea in Normalized Laplacian.

$$\mathbf{L}_{\text{norm}} = \mathbf{D}^{-1/2} \mathbf{L} \mathbf{D}^{-1/2} = \mathbf{I} - \mathbf{D}^{-1/2} \mathbf{A} \mathbf{D}^{-1/2}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The regular Laplacian has a fairness problem: a node with 100 friends dominates the
    computation compared to a node with 2 friends, just because it shows up in more
    equations. The normalized Laplacian levels the playing field by dividing both sides
    by the square root of each node's degree — like grading students on a curve based on
    how many classes they attend. After normalization, the popular nodes no longer
    overwhelm the lonely ones. The result is that all eigenvalues land neatly between
    0 and 2 (instead of potentially being huge for very dense graphs). Most GNN papers
    use a version of this normalization when computing the adjacency propagation —
    specifically the formula I minus D^{-1/2} A D^{-1/2} — which is just saying: take
    the normalized adjacency and subtract it from the identity.

Eigenvalues range between 0 and 2 (for undirected graphs). Most GNNs use a variant of this normalization.

### Spectral Clustering

Cluster nodes using the eigenvectors of $\mathbf{L}$:

1. Compute the first $k$ eigenvectors of $\mathbf{L}$ (for $\lambda_2, \dots, \lambda_{k+1}$).
2. Form a matrix $\mathbf{U} \in \mathbb{R}^{n \times k}$ from these eigenvectors.
3. Cluster rows of $\mathbf{U}$ with k-means.

Why this works: the eigenvectors of $\mathbf{L}$ that correspond to small eigenvalues encode the "ideal" cluster assignment — they're smooth over edges within clusters and change sharply at cluster boundaries.

### Message Passing (GNN Foundation)

Graph Neural Networks update node representations by aggregating neighbor information:

$$\mathbf{h}_v^{(k+1)} = \sigma\left(\mathbf{W}^{(k)} \cdot \text{AGGREGATE}\left(\{\mathbf{h}_u^{(k)} : u \in \mathcal{N}(v)\} \cup \{\mathbf{h}_v^{(k)}\}\right)\right)$$

where:
- $\mathbf{h}_v^{(k)}$ is the hidden representation of node $v$ at layer $k$
- $\mathcal{N}(v)$ is the neighborhood of $v$
- AGGREGATE can be sum, mean, max, or attention-weighted
- $\sigma$ is a non-linearity (ReLU, etc.)

The simplest aggregation (Graph Convolutional Network):

$$\mathbf{H}^{(k+1)} = \sigma\left(\tilde{\mathbf{D}}^{-1/2} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-1/2} \mathbf{H}^{(k)} \mathbf{W}^{(k)}\right)$$

???+ eli5 "🧸 Explain Like I'm 5"
    In a GNN, every node in the network sends a "status update" to its neighbors each
    round. The message passing formula says: to update your own status for round k+1,
    collect all your neighbours' current statuses, combine them (AGGREGATE — could be
    average, sum, or attention-weighted), mix in your own status, multiply by a shared
    weight matrix W, and squash through a non-linearity. After one round you know what
    your immediate friends think; after two rounds you know what your friends' friends
    think. The GCN line just spells out the specific aggregation rule: multiply the
    feature matrix H by the symmetrically normalized adjacency (each entry shrunk by
    the square roots of both nodes' degrees). Adding self-loops with the identity means
    your own current status is always included in the mix. This single matrix multiply
    handles the whole graph simultaneously, which is why it's efficient on GPUs.

where $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}$ (adding self-loops) and $\tilde{\mathbf{D}}$ is the degree of $\tilde{\mathbf{A}}$.

This is a spectral convolution — the normalized adjacency acts as a low-pass filter, smoothing node features over the graph.

### Key Graph Algorithms

| Algorithm | Use | Complexity |
|---|---|---|
| BFS | Shortest path (unweighted), connectivity | $O(n + m)$ |
| DFS | Topological sort, cycle detection | $O(n + m)$ |
| Dijkstra | Shortest path (weighted, non-negative) | $O(m + n \log n)$ |
| PageRank | Node importance (random walk) | $O(m \cdot T)$ for $T$ iterations |
| Louvain | Community detection | $O(n \log n)$ |
| Node2Vec | Node embeddings | $O(m \cdot T \cdot w)$ for walks |

### Random Walks and PageRank

A random walk on a graph: from node $i$, move to neighbor $j$ with probability $A_{ij} / d_i$. The random walk transition matrix:

$$\mathbf{P} = \mathbf{D}^{-1} \mathbf{A}$$

PageRank modifies this with a restart probability $\alpha$:

$$\mathbf{r} = (1 - \alpha) \mathbf{P} \mathbf{r} + \alpha \mathbf{v}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a bored librarian who wanders between bookshelves by randomly picking a door
    to walk through. The transition matrix P says "if you're on shelf i, you move to each
    neighboring shelf with equal probability." The random walk is just repeatedly applying
    P — you move one step, then another, then another. PageRank adds a twist: with small
    probability α, the librarian gets bored, teleports to a completely random shelf (that's
    the v term), and starts wandering again. This prevents them from getting stuck in a
    section with no exits. The importance score r of each shelf is the fraction of time
    the librarian spends there in the long run — popular shelves that many other shelves
    link to get visited more often. Google used this exact idea for web pages: pages with
    many important inbound links (other popular pages) get higher PageRank scores.

where $\mathbf{v}$ is the teleportation distribution (often uniform). The stationary distribution $\mathbf{r}$ is the PageRank vector.

### Graph Isomorphism and WL Test

The **Weisfeiler-Lehman (WL) test** checks if two graphs are isomorphic: iteratively hash the multiset of neighbor labels. If two graphs produce different label multisets at any iteration, they're non-isomorphic.

GNNs are at most as powerful as the WL test in distinguishing graph structures. To match WL, GNNs need injective aggregation (sum, not mean/max). This insight led to GIN (Graph Isomorphism Network).

## Key Equations

1. **Graph Laplacian** — the difference between degree and adjacency:

$$\mathbf{L} = \mathbf{D} - \mathbf{A}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.

   Quadratic form: $\mathbf{x}^T \mathbf{L} \mathbf{x} = \sum_{i,j} A_{ij} (x_i - x_j)^2$. This measures the smoothness of $\mathbf{x}$ over the graph.

2. **GCN Propagation Rule** — the standard message-passing update:

$$\mathbf{H}^{(k+1)} = \sigma\left(\tilde{\mathbf{D}}^{-1/2} \tilde{\mathbf{A}} \tilde{\mathbf{D}}^{-1/2} \mathbf{H}^{(k)} \mathbf{W}^{(k)}\right)$$

   Each layer: symmetrically normalize the adjacency (including self-loops), multiply by features and weights, apply non-linearity. This acts as a low-pass filter.

3. **PageRank Equation** — the importance of a node depends on the importance of its neighbors:

$$\mathbf{r} = (1 - \alpha) \mathbf{D}^{-1} \mathbf{A} \mathbf{r} + \alpha \mathbf{v}$$

   The PageRank of a node is a weighted combination of its neighbors' PageRank scores, plus a teleportation term for convergence.

4. **Graph Laplacian Eigenvalue Properties** — spectral graph theory's key results:

$$0 = \lambda_1 \leq \lambda_2 \leq \dots \leq \lambda_n$$

???+ eli5 "🧸 Explain Like I'm 5"
    Think of the graph's Laplacian eigenvalues as a report card on the graph's structure.
    The number of zero eigenvalues tells you how many isolated islands the graph has —
    three zeros means three disconnected clusters, because each cluster contributes its
    own flat "do nothing" direction. The second-smallest non-zero eigenvalue (λ₂, the
    Fiedler value) measures the weakest link in the graph — a small λ₂ means the graph
    is almost falling apart into two pieces; a large λ₂ means it's robustly connected.
    This is why spectral clustering uses the eigenvectors corresponding to the smallest
    eigenvalues: they naturally pull apart the near-disconnected communities. You're
    reading the graph's social structure from its mathematical X-ray.

   $\lambda_2$ (Fiedler value) > 0 iff the graph is connected. Multiplicity of $\lambda=0$ = number of connected components.

## Code Implementation

```python
import numpy as np
import networkx as nx
from scipy.sparse.linalg import eigsh
from scipy.cluster.vq import kmeans2

# --- Build a Graph with NetworkX ---
G = nx.karate_club_graph()  # Zachary's karate club (34 nodes)
n_nodes = G.number_of_nodes()
print(f"Graph: {n_nodes} nodes, {G.number_of_edges()} edges")

# --- Adjacency and Laplacian ---
A = nx.adjacency_matrix(G).toarray()
D = np.diag(A.sum(axis=1))
L = D - A

# Verify Laplacian properties
print(f"L is PSD: {np.all(np.linalg.eigvalsh(L) >= -1e-10)}")
print(f"Smallest eigenvalue: {np.linalg.eigvalsh(L)[0]:.6f} (should be ~0)")

# --- Spectral Clustering ---
# Compute first 8 eigenvectors of Laplacian
eigvals, eigvecs = eigsh(L, k=8, which='SM')
print(f"First eigenvalues: {eigvals}")

# Cluster using eigenvectors 1-5 (skip the constant eigenvector 0)
U = eigvecs[:, 1:6]  # Skip first eigenvector (constant)
centroids, labels = kmeans2(U, 2, minit='points')
print(f"Spectral clusters: {labels}")

# --- GCN Propagation (Forward Pass) ---
def gcn_layer(H, A, W, activation=lambda x: x):
    """
    Single GCN layer: H' = σ(D̃^{-1/2} Ã D̃^{-1/2} H W)
    H: node features (n, d_in)
    A: adjacency (n, n)
    W: weight matrix (d_in, d_out)
    """
    # Add self-loops
    A_tilde = A + np.eye(A.shape[0])
    D_tilde = np.diag(A_tilde.sum(axis=1))
    # Symmetric normalization
    D_inv_sqrt = np.linalg.inv(np.sqrt(D_tilde))
    A_norm = D_inv_sqrt @ A_tilde @ D_inv_sqrt
    # Propagation
    return activation(A_norm @ H @ W)

# Example: random features on karate club
np.random.seed(42)
H = np.random.randn(n_nodes, 16)
W_1 = np.random.randn(16, 8)
W_2 = np.random.randn(8, 2)

H_1 = gcn_layer(H, A, W_1, activation=np.tanh)
H_2 = gcn_layer(H_1, A, W_2, activation=np.tanh)
print(f"GCN output shape: {H_2.shape}")  # (34, 2)

# --- PageRank via Power Iteration ---
def pagerank(A, alpha=0.15, max_iter=100, tol=1e-8):
    n = A.shape[0]
    D_inv = np.diag(1 / (A.sum(axis=1) + 1e-10))
    P = D_inv @ A  # Transition matrix
    r = np.ones(n) / n  # Uniform initial distribution

    for _ in range(max_iter):
        r_new = (1 - alpha) * P @ r + alpha * np.ones(n) / n
        if np.linalg.norm(r_new - r) < tol:
            break
        r = r_new
    return r

pr = pagerank(A, alpha=0.15)
print(f"Top-5 PageRank nodes: {np.argsort(pr)[-5:][::-1]}")

# --- Message Passing from Scratch ---
def simple_message_passing(adj, features, n_layers=2):
    """Aggregate neighbor features by summing."""
    n = adj.shape[0]
    current = features.copy()
    for _ in range(n_layers):
        neighbor_sum = adj @ current  # Each node gets sum of neighbor features
        current = np.tanh(0.1 * neighbor_sum + 0.1 * current)  # Self + neighbor
    return current

mp_result = simple_message_passing(A, np.eye(n_nodes))
print(f"Message passing output shape: {mp_result.shape}")  # (34, 34)

# --- BFS and Shortest Path ---
def bfs(adj, start):
    """Breadth-first search from `start`, returns distances."""
    n = adj.shape[0]
    visited = np.zeros(n, dtype=bool)
    dist = np.full(n, -1)
    queue = [start]
    visited[start] = True
    dist[start] = 0

    while queue:
        node = queue.pop(0)
        neighbors = np.where(adj[node] > 0)[0]
        for nb in neighbors:
            if not visited[nb]:
                visited[nb] = True
                dist[nb] = dist[node] + 1
                queue.append(nb)
    return dist

# Shortest paths from node 0 in karate club
dists = bfs(A, 0)
print(f"Max distance from node 0: {np.max(dists[dists >= 0])}")

# --- Graph Isomorphism Feature (WL-inspired) ---
def wl_label(adj, features, iterations=2):
    """Simplified WL: hash neighbor label multisets."""
    current = features.copy()
    for _ in range(iterations):
        # Each node's new label = hash of (old label, sorted multiset of neighbor labels)
        neighbor_sum = adj @ current
        current = neighbor_sum / (adj.sum(axis=1, keepdims=True) + 1e-10)
    return current

wl_feats = wl_label(A, np.eye(n_nodes), iterations=3)
# Nodes with identical WL features are structurally indistinguishable
from collections import Counter
equiv_classes = Counter([tuple(np.round(f, 6)) for f in wl_feats])
print(f"Number of WL equivalence classes: {len(equiv_classes)}")
```

## Interview Angle

!!! info "What Interviewers Want"
    - **GCN derivation:** "Derive the GCN propagation rule from spectral graph theory." Start with the normalized Laplacian, apply Chebyshev or first-order approximation, simplify to $I + D^{-1/2} A D^{-1/2}$, add self-loops for numerical stability → GCN forward rule.
    - **Spectral clustering:** "How does spectral clustering work? Why use the Laplacian's eigenvectors?" The Laplacian quadratic form penalizes differences between connected nodes. Its smallest eigenvectors give a relaxed solution to normalized cut (Ncut).
    - **Message passing variants:** "Compare GCN, GAT, and GraphSAGE aggregation." GCN uses normalized neighbor mean; GAT uses attention-weighted; GraphSAGE samples a fixed number of neighbors and can use LSTM pooling.

**Common question phrasings:**

- "Explain how a graph convolutional network aggregates neighbor information."
- "How would you detect communities in a social network graph?"
- "What is the Weisfeiler-Lehman test and why does it matter for GNN expressiveness?"

## Common Follow-Up Questions

- **Q: Why do GNNs often add self-loops to the adjacency matrix?**
  A: Without self-loops, the GCN update doesn't use the node's own features from the previous layer — only neighbor features. Self-loops let the node's own information propagate forward. It's equivalent to $\tilde{A} = A + I$.

- **Q: What is oversmoothing in GNNs?**
  A: After many GCN layers, node representations converge to similar values (the graph's dominant eigenvector). This is because repeated application of the normalized adjacency is a low-pass filter. Solutions: skip connections, PairNorm, or choose depth carefully.

- **Q: How do you handle large graphs that don't fit in GPU memory?**
  A: Neighborhood sampling (GraphSAGE), cluster GCN (partition then batch), or using simpler aggregators. Full-batch GCN on a million-node graph requires the full adjacency matrix in memory — costly but often feasible with sparse representations.

- **Q: What is the difference between transductive and inductive learning in GNNs?**
  A: Transductive: all nodes are known during training (GCN). Inductive: the model must generalize to unseen nodes or graphs (GraphSAGE, GIN). GCN cannot handle unseen nodes without re-training; GraphSAGE samples neighborhoods so it can.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Forgetting that the adjacency matrix must be symmetric for undirected graphs (by definition). Asymmetric adjacency implies directed edges. Many spectral methods assume symmetry.
    - **Mistake:** Using mean aggregation when sum is needed for expressive power. GCN's mean aggregation cannot distinguish certain graph structures that the WL test can. GIN uses sum + MLP for maximum expressiveness.
    - **Mistake:** Ignoring graph sparsity. A full n × n adjacency matrix is $O(n^2)$ memory. Always use sparse representations (scipy.sparse, PyTorch Geometric's SparseTensor) for real graphs.
    - **Mistake:** Applying GCN to graphs with no features (only structure). Use one-hot degree encoding or learnable embeddings per node as fallback.
    - **Mistake:** Normalizing the Laplacian incorrectly. $L_{\text{sym}} = D^{-1/2} L D^{-1/2}$ has eigenvalues in [0, 2]. $L_{\text{rw}} = D^{-1} L$ has eigenvalues in [0, 2] but eigenvectors are not orthogonal. Choose based on your use case.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"graph-theory-foundations","label":"Graph Theory Foundations","url":"./"},"next":[{"id":"entropy-kl-divergence","label":"Entropy &amp; KL Divergence","url":"./entropy-kl-divergence.md"}],"prereqs":[{"id":"eigendecomposition","label":"Eigendecomposition","url":"../linear-algebra/eigendecomposition.md","desc":"Spectral theorem and eigenvalues"},{"id":"vectors-matrices","label":"Vectors &amp; Matrices","url":"../linear-algebra/vectors-matrices.md","desc":"Matrix operations"}],"related":[{"id":"gnn","label":"Graph Neural Networks","url":"../../deep-learning/architectures/gnn.md","desc":"GCN, GAT, GraphSAGE"},{"id":"pagerank","label":"PageRank","url":"../../ml-system-design/information-retrieval/pagerank.md","desc":"Random walk on graphs"},{"id":"recommender-systems","label":"Recommender Systems","url":"../../ml-system-design/recsys/index.md","desc":"Collaborative filtering as graph"}]}'></div>

## References

- Chung, F. R. K. (1997). *Spectral Graph Theory.* (The canonical reference.)
- Kipf, T. & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks.* (The GCN paper.)
- Hamilton, W., Ying, Z., & Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs.* (GraphSAGE.)
- Veličković, P. et al. (2018). *Graph Attention Networks.* (GAT.)
- Xu, K. et al. (2019). *How Powerful are Graph Neural Networks?* (GIN and WL test.)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What does the second smallest eigenvalue of the graph Laplacian (Fiedler value) indicate?", "options": ["The total number of edges in the graph", "Whether the graph is connected — λ₂ > 0 if and only if the graph is connected", "The maximum degree of the graph", "The diameter of the graph"], "correct": 1, "explanation": "The Laplacian eigenvalue λ₂ (Fiedler value) is zero only if the graph is disconnected. A positive λ₂ means the graph is connected. Larger λ₂ indicates stronger connectivity (more edges or better connected components)."}, {"question": "Why do GCNs add self-loops to the adjacency matrix before propagation?", "options": ["To increase the rank of the adjacency matrix", "So that each node includes its own features from the previous layer in the aggregation, not just neighbor features", "To make the adjacency matrix symmetric", "To reduce memory usage"], "correct": 1, "explanation": "Without self-loops (Ã = A + I), the GCN update ÃH aggregates only neighbor features — the nodes own features from the previous layer are ignored. Adding self-loops lets the update include the node itself as a neighbor with weight 1, which is essential for many graph learning tasks."}, {"question": "The quadratic form x^T L x = sum A_ij (x_i - x_j)^2 measures what property of x over the graph?", "options": ["The mean of x", "The smoothness of x — how similar connected nodes are", "The variance of x", "The entropy of x"], "correct": 1, "explanation": "x^T L x = sum_{(i,j) in E} A_ij (x_i - x_j)^2. If connected nodes have similar values, the differences are small and the quadratic form is small. If connected nodes differ sharply, the quadratic form is large. This is the graph Dirichlet energy — it measures the smoothness of the signal over the graph topology."}, {"question": "What is the key insight for building GNNs as powerful as the Weisfeiler-Lehman (WL) graph isomorphism test?", "options": ["Use mean aggregation instead of sum aggregation", "Use injective aggregation functions (like sum) combined with MLPs on each node, so distinct neighbor multisets are always mapped to distinct representations", "Use more layers than the diameter of the graph", "Use attention mechanisms"], "correct": 1, "explanation": "The WL test works by hashing multisets of neighbor labels. Mean and max aggregation are not injective (different multisets can produce the same aggregated value). Sum aggregation is injective for distinct multisets of features from a countable space. GIN (Graph Isomorphism Network) uses sum + MLP to match WL expressiveness."}, {"question": "In a GCN, what is the effect of applying multiple layers?", "options": ["Node representations become more local (focus on immediate neighbors)", "Node representations become more global and tend to converge to similar values due to repeated low-pass filtering (oversmoothing)", "The model becomes less expressive", "The adjacency matrix is learned"], "correct": 1, "explanation": "Each GCN layer propagates information one hop. After k layers, each node aggregates information from its k-hop neighborhood. However, many GCN layers cause oversmoothing — repeated application of the normalized adjacency acts as a low-pass filter, driving all node representations toward the dominant eigenvector of the graph (essentially uniform). This limits GCN depth to 2-4 layers typically."}]'></div>

<div class="flashcard-deck" data-deck-id="graph-theory-foundations" data-cards='[
  {"front": "What does the graph Laplacian L = D - A measure?", "back": "The quadratic form x^T L x = sum A_ij (x_i - x_j)^2 measures the smoothness of x over the graph. Small values = smooth; large values = sharp changes at edges."},
  {"front": "What does λ₂ of the Laplacian indicate?", "back": "λ₂ (Fiedler value) > 0 iff the graph is connected. Multiplicity of zero eigenvalues = number of connected components."},
  {"front": "What is the GCN propagation rule?", "back": "H^(k+1) = σ(D̃^(-1/2) Ã D̃^(-1/2) H^(k) W^(k)), where Ã = A + I. Symmetrically normalized adjacency with self-loops."},
  {"front": "What is oversmoothing in GNNs?", "back": "After many layers, node features converge to the dominant Laplacian eigenvector — all nodes look the same. Limits practical GCN depth to 2-4 layers."},
  {"front": "How does GIN match WL test expressiveness?", "back": "GIN uses sum aggregation (injective) + MLPs. Mean and max aggregation are not injective and cannot distinguish all non-isomorphic graphs."},
  {"front": "What is spectral clustering?", "back": "Use first k eigenvectors of the Laplacian. Form matrix U. Cluster rows with k-means. Eigenvectors encode relaxed cluster membership."},
  {"front": "What is the difference between transductive and inductive GNNs?", "back": "Transductive (GCN): all nodes known at train time. Inductive (GraphSAGE, GIN): can generalize to unseen nodes via neighborhood sampling."}
]'></div>

