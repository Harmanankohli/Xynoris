---
title: Graph Neural Networks
tags:
  - deep-learning
  - architectures
  - graph-neural-networks
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Graph Neural Networks

GNNs generalize neural networks to graph-structured data by iteratively aggregating information from each node's neighborhood, enabling learning over molecules, social networks, knowledge graphs, and recommendation systems.

## TL;DR

**Graph Neural Networks (GNNs)** are for data that is naturally structured as a network — not a grid of pixels or a sequence of words. Think: a molecule (atoms connected by bonds), a social network (people connected by friendships), a map (cities connected by roads). A GNN learns about each node by looking at its neighbors: each node "asks" its neighbors to share their information, combines what it hears with its own information, and updates its understanding. Repeat this a few times and information can travel across the whole graph. This is called **message passing** and is the core idea in almost every GNN architecture.

## Intuition

Imagine you're trying to predict whether a person will default on a loan. You could look at their individual features (income, credit history), but you'd also want to know about their social circle — are their friends reliable borrowers? A GNN does exactly this: it passes "messages" between connected nodes, so each person's representation gradually incorporates information from their neighbors, and their neighbors' neighbors, and so on.

The key insight is that many real-world systems are naturally represented as graphs: molecules (atoms as nodes, bonds as edges), social networks (users, friendships), the web (pages, hyperlinks), and knowledge graphs (entities, relations). GNNs exploit the graph structure directly, unlike traditional neural networks that require fixed-size inputs.

## How It Works

### Graph Representation

A graph $G = (V, E)$ consists of:
- **Nodes** $V$: $|V| = N$ nodes, each with a feature vector $x_i \in \mathbb{R}^{d}$
- **Edges** $E$: pairs $(i, j)$ indicating connections, optionally with edge features $e_{ij}$
- **Adjacency** $A \in \mathbb{R}^{N \times N}$: $A_{ij} = 1$ if edge $(i, j)$ exists

### Message Passing Framework

All GNN variants follow a common message-passing paradigm. At layer $l$:

**1. Message**: Each node computes messages from its neighbors:

$$m_{j \to i}^{(l)} = \text{MSG}^{(l)}(h_i^{(l)}, h_j^{(l)}, e_{ij})$$

<!-- eli5-skip: notation restatement -->

**2. Aggregate**: Combine messages from all neighbors:

$$\bar{m}_i^{(l)} = \text{AGG}^{(l)}(\{m_{j \to i}^{(l)} : j \in \mathcal{N}(i)\})$$

<!-- eli5-skip: notation restatement -->

**3. Update**: Combine aggregated messages with current representation:

$$h_i^{(l+1)} = \text{UPD}^{(l)}(h_i^{(l)}, \bar{m}_i^{(l)})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Social network where people update their profiles based on friends. Node i (you) with 3 friends j₁, j₂, j₃. Layer 0: Everyone starts with initial features hⱼ⁰. Layer 1: (1) **MSG**: Each friend j sends you a message m_{j→i} = f(hⱼ⁰, hᵢ⁰). (2) **AGG**: You collect all 3 messages, sum them → m̄ᵢ. (3) **UPD**: Blend your old profile with aggregate: hᵢ¹ = g(hᵢ₀, m̄ᵢ). Layer 2: Repeat with h¹ values. After 2 layers, your profile incorporates info from friends-of-friends. After k layers: k-hop neighborhood.
where $\mathcal{N}(i)$ is the set of neighbors of node $i$, and $h_i^{(0)} = x_i$.

### Graph Convolutional Network (GCN)

The simplest and most widely used GNN. The message function is a simple linear transformation, and aggregation is a normalized sum:

$$H^{(l+1)} = \sigma(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A GCN layer is a two-step recipe: transform, then mix with neighbors. First, multiply the node features **H^(l)** by a weight matrix **W^(l)**, which reshapes each node's own description. Then multiply by the normalized adjacency **D̃^{−½} Ã D̃^{−½}**, which blends every node's transformed features with those of its neighbors. The normalization **D̃^{−½}** stops popular, highly-connected nodes from drowning out quieter ones by scaling each link by the inverse square root of both degrees. The activation **σ** adds nonlinearity so the model can learn complex patterns, and stacking layers carries information further across the graph.
**Variables:**
- $H^{(l)} \in \mathbb{R}^{N \times d_l}$: Node features at layer $l$
- $\tilde{A} = A + I_N$: Adjacency matrix with self-loops added
- $\tilde{D}$: Degree matrix of $\tilde{A}$, where $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$
- $W^{(l)} \in \mathbb{R}^{d_l \times d_{l+1}}$: Learnable weight matrix
- $\sigma$: Activation function (e.g., ReLU)

**Per-node computation:**

$$h_i^{(l+1)} = \sigma\left(W^{(l)} \sum_{j \in \mathcal{N}(i) \cup \{i\}} \frac{1}{\sqrt{\tilde{D}_{ii} \tilde{D}_{jj}}} h_j^{(l)}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    This is the per-node view of a GCN update. Node **i** collects features **hⱼ^(l)** from each neighbor **j ∈ N(i)** — including itself (the self-loop). Before adding, each neighbor's contribution is scaled by **1 / √(D̃ᵢᵢ · D̃ⱼⱼ)** — divide by the square root of both endpoints' degrees. If node **j** has 100 friends and node **i** has 4, that neighbor's message is dampened so it doesn't swamp **i**'s representation. Sum everything, apply the weight matrix **W^(l)** to project to the new feature size, and pass through **σ** for nonlinearity.

The normalization $\frac{1}{\sqrt{\tilde{D}_{ii} \tilde{D}_{jj}}}$ prevents nodes with many neighbors from having larger feature magnitudes.

### Graph Attention Network (GAT)

Instead of fixed normalization, GAT learns attention weights between neighbors:

$$h_i^{(l+1)} = \sigma\left(\sum_{j \in \mathcal{N}(i)} \alpha_{ij} W^{(l)} h_j^{(l)}\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of treating all neighbors equally, a GAT lets each node play favorites. The update sums over neighbors **j ∈ N(i)**, but each neighbor's contribution is scaled by an attention weight **αᵢⱼ** between 0 and 1. That weight comes from comparing the transformed features **Whᵢ** and **Whⱼ** through a learned vector **a**, with **LeakyReLU** allowing a little negativity so the model can say 'I actively dislike this neighbor.' A **softmax** across all neighbors forces those percentages to add to 1, yielding a weighted blend that focuses on the most relevant connections.
where attention coefficients are computed as:

$$\alpha_{ij} = \frac{\exp(\text{LeakyReLU}(a^T [Wh_i \| Wh_j]))}{\sum_{k \in \mathcal{N}(i)} \exp(\text{LeakyReLU}(a^T [Wh_i \| Wh_k]))}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Computing attention scores step by step. Whᵢ = [0.2, 0.5, 0.7], Whⱼ₁ = [0.8, 0.3, 0.1]. Concatenate: [0.2, 0.5, 0.7, 0.8, 0.3, 0.1] (length 6). Learned attention vector a (length 6): [0.4, -0.2, 0.3, 0.5, 0.1, -0.3]. Dot product: aᵀ[Whᵢ ‖ Whⱼ₁] = 0.2*0.4 + 0.5*(-0.2) + ... = 0.35. LeakyReLU(0.35) = 0.35. Repeat for all neighbors: eᵢⱼ₁=0.35, eᵢⱼ₂=-0.1 → LeakyReLU(-0.1)=-0.01, eᵢⱼ₃=0.25. Softmax: αᵢⱼ₁=exp(0.35)/[exp(0.35)+exp(-0.01)+exp(0.25)] ≈ 0.39, αᵢⱼ₂≈0.28, αᵢⱼ₃≈0.33.

**Variables:**
- $a \in \mathbb{R}^{2d'}$: Learnable attention vector
- $\|$: Concatenation
- $\alpha_{ij}$: Attention weight from node $j$ to node $i$

GAT extends multi-head attention to graphs — each attention head computes independent attention coefficients, and the results are concatenated or averaged.

### GraphSAGE

GraphSAGE (Sample and Aggregate) uses neighborhood sampling and aggregation functions designed for inductive learning (generalizing to unseen nodes):

$$h_{\mathcal{N}(i)}^{(l)} = \text{AGG}(\{h_j^{(l)} : j \in \mathcal{S}(i)\})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    GraphSAGE polls a random sample instead of chatting with everyone. Rather than message all neighbors, it samples a set **S(i)** — like surveying a few friends instead of the whole school. The **AGG** function bundles those sampled replies into one summary **h_{N(i)}**, by averaging, maxing, or even running an **LSTM** over them. The node then concatenates that summary with its own features and passes the mix through a neural network. This sampling trick is what lets the model scale to huge graphs and generalize to nodes it never saw during training.
Then it concatenates the aggregated neighbor representation with the node's own features and applies a linear transformation and nonlinearity:

$$h_i^{(l+1)} = \sigma(W^{(l)} [h_i^{(l)} \| h_{\mathcal{N}(i)}^{(l)}])$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    After aggregating sampled neighbors into the summary **h_{N(i)}**, GraphSAGE says: "don't forget who you were." It concatenates **‖** node **i**'s own current features **hᵢ^(l)** with the neighbor summary **h_{N(i)}^(l)** — combining self-knowledge with community knowledge. The joint vector then goes through weight matrix **W^(l)** (which projects and blends the two halves) and activation **σ**, producing the new node embedding **hᵢ^(l+1)**. This concatenation (rather than pure aggregation) is why GraphSAGE keeps a node's own identity distinct from its neighbors'.

where $\mathcal{S}(i)$ is a fixed-size random sample of neighbors. Aggregation options:
- **Mean**: Average of neighbor features
- **Max**: Element-wise maximum
- **LSTM**: Apply an LSTM to a random permutation of neighbors

### Message Passing Neural Networks (MPNNs)

A general framework that subsumes GCN, GAT, and GraphSAGE. The Gilmer et al. (2017) formulation:

**Message**: $m_{ij} = \phi(h_i, h_j, e_{ij})$

**Aggregate**: $\bar{m}_i = \bigoplus_{j \in \mathcal{N}(i)} m_{ij}$ (sum, mean, or max)

**Update**: $h_i' = \psi(h_i, \bar{m}_i)$

where $\phi$ and $\psi$ are learnable functions (MLPs).

### Graph-Level Readout

For graph-level tasks (e.g., molecular property prediction), we need to aggregate all node representations into a single graph representation:

$$h_G = \text{READOUT}(\{h_i^{(L)} : i \in V\})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    After **L** layers of message passing every node **i** in vertex set **V** has a final embedding **hᵢ^(L)** that encodes its own features plus its neighborhood context. But for graph-level tasks — "is this molecule toxic?" — you need one single vector for the whole graph, not N separate ones. **READOUT** collapses that set of node vectors into **h_G**: sum them (to count how many atoms have a property), average them (size-invariant fingerprint), or max them (which node screams loudest). **h_G** then feeds into a classifier or regressor for the graph-level prediction.

Common readout functions:
- **Sum**: $h_G = \sum_i h_i$ (preserves graph size information)
- **Mean**: $h_G = \frac{1}{N} \sum_i h_i$ (size-invariant)
- **Max**: $h_G = \max_i h_i$ (captures most prominent features)
- **Set2Set**: Attention-based readout using an LSTM

### Over-Smoothing Problem

A critical issue with deep GNNs: as the number of layers increases, all node representations converge to the same value. This happens because each aggregation step averages neighbors, and after $k$ layers, each node's representation incorporates information from its $k$-hop neighborhood. With enough layers, every node's neighborhood covers the entire graph, making all representations identical.

**Solutions:**
- **Skip connections**: Add the node's original features at each layer
- **Jumping Knowledge**: Concatenate representations from all layers
- **Residual connections**: $h_i^{(l+1)} = h_i^{(l)} + \text{GNN}^{(l)}(h_i^{(l)})$

## Key Equations

### GCN Layer

The GCN layer applies a normalized adjacency to propagate and transform node features:

$$H^{(l+1)} = \sigma(\hat{A} H^{(l)} W^{(l)})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    This is the matrix-batch version of a GCN layer for all N nodes at once. **H^(l)** is an N×d_l table of node features. **W^(l)** transforms each row from d_l to d_{l+1} dimensions. **Â** (the normalized adjacency with self-loops) then mixes each node's transformed features with its neighbors' — one matrix multiply that updates every node simultaneously. **σ** adds nonlinearity. Reading right to left: transform → mix → activate. The two multiplications can be done in either order; the cheap order depends on graph size vs. feature size.

where $\hat{A} = \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$ is the normalized adjacency with self-loops.

???+ eli5 "🧸 Explain Like I'm 5"
    Here's the GCN recipe in one line: transform, mix, activate. The weight matrix **W^(l)** remixes each node's features from the input dimension to the output. The normalized adjacency **Â** spreads each node's new features to its neighbors — but carefully, scaling by the inverse square root of both endpoints' degrees so well-connected nodes don't dominate. The activation **σ** supplies the nonlinear juice. Stack a few of these layers and every node's representation gradually absorbs context from wider and wider neighborhoods.
**Variables:**
- $\hat{A} \in \mathbb{R}^{N \times N}$: Normalized adjacency matrix
- $H^{(l)} \in \mathbb{R}^{N \times d_l}$: Node feature matrix at layer $l$
- $W^{(l)} \in \mathbb{R}^{d_l \times d_{l+1}}$: Learnable weights
- $\sigma$: Non-linear activation

### GAT Attention Coefficient

GAT computes a normalized attention weight for each neighbor using a learned attention vector:

$$\alpha_{ij} = \frac{\exp(\text{LeakyReLU}(\vec{a}^T [W h_i \| W h_j]))}{\sum_{k \in \mathcal{N}(i)} \exp(\text{LeakyReLU}(\vec{a}^T [W h_i \| W h_k]))}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Why learn attention instead of fixed normalization? GCN treats all edges equally (after degree normalization). GAT asks: "Which neighbors are actually relevant for this task?" In a citation network predicting paper topics: Maybe papers citing you from the same field matter more than random citations. GAT learns this: If paper i is about ML and neighbor j₁ is also ML (high similarity), αᵢⱼ₁ might be 0.6. If j₂ is physics (low similarity), αᵢⱼ₂ might be 0.1. Task-specific attention > fixed normalization.
This self-attention over neighbors lets each node focus on the most relevant connections:

### Weisfeiler-Leman (WL) Test

The 1-WL test iteratively refines node labels by aggregating neighbor labels. A GNN is at most as powerful as the 1-WL test — it cannot distinguish graphs that 1-WL cannot. This is a fundamental limitation of message-passing GNNs.

### Parameters per GNN Layer

Each GNN variant has a distinct parameter count based on its architecture:

$$\text{GCN: } d_l \times d_{l+1}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A GCN layer is lean because it does one cheap transform. It needs just one weight matrix with **d_l × d_{l+1}** parameters — the cost of mapping each node's features from the input dimension to the output dimension. The neighbor mixing costs nothing extra because the adjacency matrix is precomputed once. That's why GCNs scale well to large graphs. GAT pays a bit more for its learned attention vector **a**, but the core transform is still the same compact **d_l × d_{l+1}**.
GAT adds extra parameters for the learned attention mechanism:

$$\text{GAT: } d_l \times d_{l+1} + 2d_{l+1} \text{ (per head)}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A GAT layer pays **d_l × d_{l+1}** for the same transform as a GCN, plus an extra **2d_{l+1}** for the attention vector **a**. That vector is length **2d'** (d' = d_{l+1}), but split into two halves — one dot-producted against the source node's features, one against the target's — which is equivalent to **2d_{l+1}** extra scalars. Per attention head that's the full cost; with **K** heads you scale by **K**. Still cheap compared to the quadratic self-attention in Transformers, because each node only attends to its local neighborhood, not all N nodes.

MPNN parameter count depends on the chosen message and update functions:

$$\text{MPNN: depends on } \phi \text{ and } \psi$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    MPNN is a framework, not a fixed architecture — so its cost is "it depends." **φ** is the message function (an MLP from (hᵢ, hⱼ, eᵢⱼ) to a message vector) and **ψ** is the update function (an MLP or GRU from (hᵢ, m̄ᵢ) to the new hᵢ). Each of those MLPs has its own parameters. If **φ** is a 2-layer MLP of width 128, that's 2 × 128² parameters. The framework deliberately leaves this open so you can trade off capacity and speed — simple φ and ψ give a GCN-like model; expressive ones can match any neighborhood function.

Now let us implement these architectures in code:

## Code Implementation

### PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x, adj_norm):
        """
        x: (N, in_features) — node features
        adj_norm: (N, N) — normalized adjacency with self-loops
        """
        support = self.linear(x)         # (N, out_features)
        out = adj_norm @ support          # (N, out_features)
        return F.relu(out)


class GATLayer(nn.Module):
    def __init__(self, in_features, out_features, num_heads=4, dropout=0.6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_features // num_heads

        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Parameter(torch.randn(num_heads, 2 * self.head_dim))
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x, adj):
        """
        x: (N, in_features)
        adj: (N, N) — binary adjacency (1 where edge exists)
        """
        N = x.size(0)
        h = self.W(x).view(N, self.num_heads, self.head_dim)  # (N, heads, d_head)

        # Compute attention scores for all pairs
        h_i = h.unsqueeze(1).expand(-1, N, -1, -1)  # (N, N, heads, d_head)
        h_j = h.unsqueeze(0).expand(N, -1, -1, -1)  # (N, N, heads, d_head)

        # Concatenate and compute attention
        e = torch.cat([h_i, h_j], dim=-1)  # (N, N, heads, 2*d_head)
        e = (e * self.a).sum(dim=-1)        # (N, N, heads)
        e = self.leaky_relu(e)

        # Mask non-edges
        mask = (adj == 0).unsqueeze(-1).expand_as(e)
        e = e.masked_fill(mask, float('-inf'))

        alpha = F.softmax(e, dim=1)  # (N, N, heads)
        alpha = self.dropout(alpha)

        # Aggregate
        out = (alpha.unsqueeze(-1) * h_j).sum(dim=1)  # (N, heads, d_head)
        return out.view(N, -1)  # (N, out_features)


class SimpleGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(GCNLayer(in_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.layers.append(GCNLayer(hidden_dim, hidden_dim))
        self.layers.append(GCNLayer(hidden_dim, out_dim))

    def forward(self, x, adj_norm):
        for layer in self.layers:
            x = layer(x, adj_norm)
        return x
```

### From Scratch (NumPy)

```python
import numpy as np

def normalize_adjacency(A):
    """Compute D^{-1/2} (A + I) D^{-1/2}."""
    A_hat = A + np.eye(A.shape[0])  # Add self-loops
    D_hat = np.diag(np.sum(A_hat, axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D_hat)))
    return D_inv_sqrt @ A_hat @ D_inv_sqrt

def gcn_layer(A_norm, H, W, activation='relu'):
    """Single GCN layer: H' = sigma(A_norm @ H @ W)."""
    out = A_norm @ H @ W
    if activation == 'relu':
        return np.maximum(0, out)
    return out

def gat_attention_scores(H, a, W):
    """Compute GAT attention coefficients for all edges."""
    N = H.shape[0]
    Wh = H @ W  # (N, d)
    # For each pair (i, j): score = LeakyReLU(a^T [Wh_i || Wh_j])
    scores = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            concat = np.concatenate([Wh[i], Wh[j]])
            scores[i, j] = np.maximum(0.2 * (a @ concat), a @ concat)
    return scores

def gat_layer(H, A, W, a, num_heads=4):
    """Simple single-head GAT layer."""
    N, d_in = H.shape
    d_out = W.shape[1]

    Wh = H @ W  # (N, d_out)

    # Compute attention scores
    scores = gat_attention_scores(H, a, W)

    # Mask non-edges
    scores = np.where(A > 0, scores, -1e9)

    # Softmax per row (over neighbors)
    exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    alpha = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    # Aggregate
    out = alpha @ Wh  # (N, d_out)
    return np.maximum(0, out)  # ReLU
```

## Interview Angle

**What interviewers ask:**
- "Explain message passing in GNNs." — Each node aggregates information from neighbors, combines with its own features, and updates. This is the universal framework for GNNs.
- "What is over-smoothing and how do you prevent it?" — Deep GNNs make all node representations converge to the same value. Fix with skip connections, residual connections, or limiting depth.
- "How does a GCN layer work mathematically?" — $H' = \sigma(\hat{A} H W)$ where $\hat{A}$ is the normalized adjacency with self-loops. The matrix multiply $\hat{A} H$ aggregates neighbor features; $H W$ transforms them.
- "What can't GNNs do? What are their limitations?" — They're bounded by the Weisfeiler-Leman test. They can't count substructures, distinguish certain graph isomorphisms, or capture long-range dependencies well.

**What they look for:**
- Clear understanding of the message-passing framework and how specific GNNs instantiate it
- Knowledge of the over-smoothing problem and its solutions
- Understanding of when to use graph-level vs node-level vs edge-level outputs
- Awareness of practical issues: mini-batching, neighbor sampling, heterogeneous graphs

## Common Follow-Up Questions

1. **How do you batch graphs of different sizes?**

   Stack all node features and use a batch indicator to separate graphs. `torch_geometric` handles this automatically with `Batch` objects.
2. **How do GNNs handle directed or weighted edges?**

   Use asymmetric adjacency matrices for directed edges. Weighted edges can be incorporated into the message function or as edge features.
3. **What's the difference between spatial and spectral GNNs?**

   Spectral methods (early GCNs) operate on the graph Laplacian's eigenvectors. Spatial methods (modern GNNs) operate directly on neighborhoods. Spatial methods scale better.
4. **How do you handle graphs with node features vs without?**

   Without features, use one-hot node degrees, random features, or structural features (clustering coefficient, centrality) as initial node representations.

## Common Mistakes & Misconceptions

- **Forgetting self-loops**: Without adding self-loops to the adjacency matrix, a node doesn't include its own features in the aggregation. Most GNN implementations add self-loops by default.
- **Using the wrong normalization**: Raw adjacency aggregation causes features to scale with node degree. Always normalize (e.g., $\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$ in GCN).
- **Assuming deeper is better**: Unlike CNNs where depth helps, GNNs typically work best with 2-3 layers due to over-smoothing. Deeper models need skip connections.
- **Not understanding the difference between transductive and inductive**: Transductive: train and test on the same graph. Inductive: generalize to new graphs. GCN is transductive by default; GraphSAGE is designed for inductive settings.
- **Confusing graph classification with node classification**: Node classification uses node-level representations. Graph classification requires a readout function to aggregate all node representations into a single graph vector.

## Connections

- **[Attention Mechanisms](attention-mechanisms.md)**: GAT applies attention to graph neighborhoods, learning which neighbors are most important.
- **[Transformers](transformers.md)**: Graph Transformers replace message passing with full self-attention over all nodes, removing the locality constraint.
- **[CNNs](cnns.md)**: GCN is the graph analog of convolution — instead of a fixed grid neighborhood, it uses the graph's adjacency structure.
- **[Autoencoders & VAEs](autoencoders-vaes.md)**: Graph autoencoders and graph VAEs learn graph embeddings for link prediction and generation.

## Where to go next

- Continue your journey with [Attention Mechanisms](attention-mechanisms.md)
- Explore [Transformers for Graphs](transformers.md)
- See [Graph Neural Network Applications](../../ml-system-design/recommendation-systems/collaborative-filtering-at-scale.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is over-smoothing in GNNs, and why does it occur?", "options": ["Nodes lose their feature information due to insufficient activation functions", "As layers increase, repeated neighborhood averaging causes all node representations to converge to the same value", "The adjacency matrix becomes singular after many layers, causing numerical instability", "Gradient norms shrink exponentially across layers, preventing learning in deeper layers"], "correct": 1, "explanation": "Each GNN layer aggregates features from a node&#39;s neighborhood. After k layers, each node incorporates information from its k-hop neighborhood. With enough layers, every node&#39;s receptive field covers the entire graph, making all representations identical. This is fundamentally different from vanishing gradients."}, {"question": "Why does the GCN use the normalization D^{-1/2} A D^{-1/2} instead of raw adjacency aggregation?", "options": ["It makes the adjacency matrix symmetric for undirected graphs", "It prevents nodes with high degree from having disproportionately large feature magnitudes after aggregation", "It ensures the graph Laplacian has only positive eigenvalues", "It converts directed edges into undirected edges for computational efficiency"], "correct": 1, "explanation": "Without normalization, a node with many neighbors would accumulate a much larger aggregated feature vector than a node with few neighbors, regardless of the actual content. The symmetric normalization scales each neighbor&#39;s contribution by the inverse square root of both degrees, preventing degree-dependent magnitude scaling."}, {"question": "What fundamental limitation bounds the expressiveness of message-passing GNNs?", "options": ["They cannot process graphs with more than a fixed number of nodes", "They are limited by the Weisfeiler-Leman test and cannot distinguish graphs that 1-WL cannot", "They can only learn linear transformations of node features", "They require the graph to be connected for any useful computation"], "correct": 1, "explanation": "The 1-WL test iteratively refines node labels by hashing aggregated neighbor labels. Xu et al. (2019) proved that standard message-passing GNNs are at most as powerful as 1-WL. This means they cannot distinguish certain non-isomorphic graphs that differ in higher-order structural patterns like cycles or cliques."}, {"question": "How does a Graph Attention Network (GAT) differ from a GCN in its neighborhood aggregation?", "options": ["GAT uses a larger receptive field by sampling multi-hop neighbors", "GAT learns per-edge attention weights instead of using fixed degree-based normalization", "GAT applies convolution in the spectral domain rather than the spatial domain", "GAT replaces ReLU activations with softmax activations throughout the network"], "correct": 1, "explanation": "GCN uses fixed normalization based on node degrees to weight neighbor contributions. GAT instead computes attention coefficients by concatenating neighbor features, projecting through a learnable vector, and applying softmax. This allows the model to learn which neighbors are most relevant for each node&#39;s update."}, {"question": "Why do GNNs typically perform best with only 2-3 layers, unlike CNNs which benefit from depth?", "options": ["GNNs use larger hidden dimensions per layer, so fewer layers are sufficient", "Each GNN layer expands the receptive field to the full k-hop neighborhood, so depth leads to over-smoothing rather than hierarchical feature extraction", "GNNs are trained with smaller learning rates, making deeper networks harder to optimize", "The message-passing framework cannot support more than 3 layers without custom implementations"], "correct": 1, "explanation": "In CNNs, deeper layers capture increasingly abstract hierarchical features. In GNNs, each layer aggregates from one additional hop of neighbors. Because graph neighborhoods grow exponentially, just a few layers can cover the entire connected component. More layers cause all node representations to converge, destroying discriminative information."}]'></div>

<div class="flashcard-deck" data-deck-id="graph-neural-networks" data-cards='[
  {"front": "What is message passing in GNNs?", "back": "Each node aggregates feature messages from its neighbors, combines them with its own features, and updates its representation. This is the universal framework underlying GCN, GAT, GraphSAGE, and MPNNs."},
  {"front": "What causes over-smoothing in deep GNNs?", "back": "Repeated neighborhood averaging causes all node representations to converge to the same value as each node\u2019s receptive field covers the entire graph. Solutions include skip connections, residual connections, and limiting depth to 2-3 layers."},
  {"front": "How does GCN normalize the adjacency matrix?", "back": "GCN uses symmetric normalization D^{-1/2} A D^{-1/2} to prevent high-degree nodes from dominating the aggregation. Without it, feature magnitudes would scale with node degree."},
  {"front": "How does GAT differ from GCN?", "back": "GAT learns attention weights between neighbors instead of using fixed degree-based normalization. Each node computes learned attention coefficients alpha_ij that weight neighbor contributions."},
  {"front": "What makes GraphSAGE suitable for inductive learning?", "back": "GraphSAGE samples a fixed-size random set of neighbors and uses aggregation functions (mean, max, LSTM). It concatenates the aggregated neighbor representation with the node\u2019s own features, enabling generalization to unseen nodes."},
  {"front": "What is the Weisfeiler-Leman (WL) test limitation for GNNs?", "back": "Message-passing GNNs are at most as powerful as the 1-WL test for distinguishing graph structures. They cannot distinguish graphs that 1-WL cannot, limiting their expressiveness for certain isomorphism tasks."},
  {"front": "What is the difference between transductive and inductive GNN settings?", "back": "Transductive (GCN) trains and tests on the same graph. Inductive (GraphSAGE) generalizes to unseen graphs or nodes. This distinction affects batching, neighbor sampling, and model architecture choices."}
]'></div>

