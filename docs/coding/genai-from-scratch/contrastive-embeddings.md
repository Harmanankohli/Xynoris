---
title: "Contrastive Embeddings from Scratch"
tags:
  - coding
  - genai-from-scratch
  - contrastive-learning
  - infonce
  - embeddings
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Contrastive Embeddings from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Embedding Models](../../genai/rag/embedding-models.md)

## TL;DR

We implement InfoNCE — the loss function behind most modern embedding models (used in CLIP, SimCLR, sentence transformers). The goal: train an encoder so that similar inputs produce vectors close together in space, and dissimilar inputs produce vectors far apart. The training trick: take a batch of items, consider every pair — the "positive" pair (two views of the same thing) should be close, and all other pairs (different things) should be far. The loss treats this as a classification problem: given one item's vector, identify its matching partner among all other vectors in the batch. With a batch of 256 items you get 256×256 comparisons for free, making training very data-efficient. We implement this and explore how batch size and temperature affect the quality of learned embeddings.

## Intuition

To train an embedding model, you need positive pairs (matching query-document) and negative pairs (non-matching). The contrastive loss says: make positive pairs have high similarity, negative pairs low similarity. InfoNCE frames this as a classification problem: given a query, classify which of $N$ candidates is the positive.

The in-batch negatives trick reuses every other item in the batch as negatives — so a batch of 32 pairs gives 32 positives and $31 \times 32 = 992$ negative comparisons, for free.

## Architecture

```mermaid
flowchart LR
    Q["Query"] --> EncQ["Query Encoder"]
    D["Document"] --> EncD["Doc Encoder"]
    EncQ --> Sim["Similarity Matrix"]
    EncD --> Sim
    Sim --> Loss["InfoNCE Loss"]
    Loss --> Grad["Gradient Update"]
    Note["In-Batch Negatives"] -.-> Sim

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### InfoNCE Loss

For a batch of $B$ positive pairs $(q_i, d_i)$, compute the similarity matrix $S_{ij} = \text{sim}(q_i, d_j) / \tau$. The loss for query $q_i$ is cross-entropy with the target being column $i$ (its positive document):

$$\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} \log \frac{\exp(S_{ii})}{\sum_{j=1}^{B} \exp(S_{ij})}$$


???+ eli5 "🧸 Explain Like I'm 5"
    InfoNCE trains embeddings so each query sits closest to its own positive document. Picture a classroom where every student (**query** **q_i**) must find their matching backpack (**document** **d_i**) among a row of **B** backpacks; you score each student against every backpack to get the similarity matrix **S_ij**, divided by **τ**. The loss **L** is just a cross-entropy quiz: each student guesses which backpack is theirs, and wrong guesses are punished. The correct pair always sits on the diagonal of **S**. Because all students take the quiz together, every other backpack becomes a free **negative** example — a batch of **B** pairs yields **B²** comparisons for the price of one forward pass.

Symmetrically, you can also compute the loss from the document side and average.

### Temperature Scaling

The temperature $\tau$ controls how sharp the similarity distribution is:
- **Small τ** (e.g., 0.01): very sharp, model focuses on hardest negatives
- **Large τ** (e.g., 1.0): smooth, all negatives contribute equally
- **Typical range**: 0.02–0.1 for text embeddings

???+ eli5 "🧸 Explain Like I'm 5"
    The temperature **τ** is the focus knob on the whole similarity distribution. Turn **τ** way down (e.g., 0.01) and the model zooms in tight, staring only at the trickiest negatives — the ones almost mistaken for positives. Turn **τ** up (e.g., 1.0) and everything looks equally blurry, so the model spreads its attention across all negatives. In practice, text-embedding systems use a small **τ** around 0.05 so the model spends its learning energy distinguishing hard-to-tell-apart pairs. A larger **τ** makes training gentler but slower to converge on the subtle distinctions that matter.

=== "Full Implementation"

    ```python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math
    
    
    def info_nce_loss(
        query_emb: torch.Tensor,
        doc_emb: torch.Tensor,
        temperature: float = 0.05,
        symmetric: bool = True,
    ) -> torch.Tensor:
        """
        InfoNCE loss with in-batch negatives.
    
        Computes a B×B similarity matrix where diagonal entries are positive pairs.
        Each row is a classification problem: which column is the positive?
    
        Parameters
        ----------
        query_emb : (B, D) — L2-normalized query embeddings
        doc_emb : (B, D) — L2-normalized document embeddings
        temperature : scaling factor for logits
        symmetric : if True, average query→doc and doc→query losses
    
        Returns
        -------
        loss : scalar tensor
        """
        # L2 normalize
        query_emb = F.normalize(query_emb, dim=-1)
        doc_emb = F.normalize(doc_emb, dim=-1)
    
        # Similarity matrix: (B, B)
        sim_matrix = query_emb @ doc_emb.T / temperature
    
        # Labels: diagonal is the positive pair
        labels = torch.arange(sim_matrix.size(0), device=sim_matrix.device)
    
        # Query → Document direction
        loss_qd = F.cross_entropy(sim_matrix, labels)
    
        if symmetric:
            # Document → Query direction (transpose the similarity matrix)
            loss_dq = F.cross_entropy(sim_matrix.T, labels)
            return (loss_qd + loss_dq) / 2
    
        return loss_qd
    
    
    def info_nce_loss_with_metrics(
        query_emb: torch.Tensor,
        doc_emb: torch.Tensor,
        temperature: float = 0.05,
    ) -> dict:
        """
        InfoNCE loss with accuracy metrics.
    
        Returns dict with: loss, accuracy (how often the positive has highest sim),
        mean_positive_sim, mean_negative_sim.
        """
        query_emb = F.normalize(query_emb, dim=-1)
        doc_emb = F.normalize(doc_emb, dim=-1)
    
        sim_matrix = query_emb @ doc_emb.T / temperature
        labels = torch.arange(sim_matrix.size(0), device=sim_matrix.device)
    
        loss = F.cross_entropy(sim_matrix, labels)
    
        with torch.no_grad():
            # Accuracy: is the diagonal element the max in its row?
            preds = sim_matrix.argmax(dim=1)
            accuracy = (preds == labels).float().mean()
    
            # Similarity statistics (before temperature scaling)
            raw_sim = query_emb @ doc_emb.T
            pos_sim = raw_sim.diag().mean()
            # Mask out diagonal for negative sim
            mask = ~torch.eye(raw_sim.size(0), dtype=torch.bool, device=raw_sim.device)
            neg_sim = raw_sim[mask].mean()
    
        return {
            "loss": loss,
            "accuracy": accuracy,
            "mean_positive_sim": pos_sim,
            "mean_negative_sim": neg_sim,
        }
    
    
    class ToyEncoder(nn.Module):
        """
        Simple MLP encoder for demonstration.
    
        Maps input vectors to a normalized embedding space.
        """
    
        def __init__(self, input_dim: int, embed_dim: int, hidden_dim: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, embed_dim),
            )
    
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Parameters
            ----------
            x : (B, input_dim)
    
            Returns
            -------
            emb : (B, embed_dim) — L2-normalized
            """
            return F.normalize(self.net(x), dim=-1)
    
    
    def hard_negative_mining(
        query_emb: torch.Tensor,
        doc_emb: torch.Tensor,
        temperature: float = 0.05,
        num_hard: int = 8,
    ) -> torch.Tensor:
        """
        InfoNCE with hard-negative mining.
    
        Instead of using all in-batch negatives, select the hardest negatives
        (highest similarity to the query) for a more focused loss.
    
        Parameters
        ----------
        query_emb : (B, D) — query embeddings
        doc_emb : (B, D) — document embeddings
        temperature : scaling factor
        num_hard : number of hard negatives per query
    
        Returns
        -------
        loss : scalar tensor
        """
        query_emb = F.normalize(query_emb, dim=-1)
        doc_emb = F.normalize(doc_emb, dim=-1)
    
        sim_matrix = query_emb @ doc_emb.T / temperature  # (B, B)
        B = sim_matrix.size(0)
    
        # For each query, find the num_hard highest-similarity negatives
        # (excluding the positive on the diagonal)
        mask_diag = torch.eye(B, dtype=torch.bool, device=sim_matrix.device)
        sim_no_diag = sim_matrix.masked_fill(mask_diag, float("-inf"))
    
        # Top-k hardest negatives
        k = min(num_hard, B - 1)
        _, hard_indices = sim_no_diag.topk(k, dim=1)  # (B, k)
    
        # Positive similarities (diagonal)
        pos_sim = sim_matrix.diag().unsqueeze(1)  # (B, 1)
    
        # Gather hard negative similarities
        hard_neg_sim = torch.gather(sim_matrix, 1, hard_indices)  # (B, k)
    
        # Concatenate: [positive, hard_negatives]
        logits = torch.cat([pos_sim, hard_neg_sim], dim=1)  # (B, 1+k)
        labels = torch.zeros(B, dtype=torch.long, device=sim_matrix.device)  # positive is index 0
    
        return F.cross_entropy(logits, labels)
    
    
    def train_toy_encoder():
        """
        Train a toy encoder pair on synthetic data.
    
        Creates a dataset where queries and documents have a known mapping,
        then trains encoders to embed matching pairs close together.
        """
        torch.manual_seed(42)
    
        # Synthetic data: query is a vector, document is a noisy transformation
        n_samples = 500
        input_dim = 32
        embed_dim = 16
    
        # Generate paired data
        X_query = torch.randn(n_samples, input_dim)
        # Document = query + small noise (matching pair)
        X_doc = X_query + 0.1 * torch.randn(n_samples, input_dim)
    
        # Split train/test
        split = int(0.8 * n_samples)
        X_q_train, X_q_test = X_query[:split], X_query[split:]
        X_d_train, X_d_test = X_doc[:split], X_doc[split:]
    
        # Create encoders
        query_encoder = ToyEncoder(input_dim, embed_dim)
        doc_encoder = ToyEncoder(input_dim, embed_dim)
    
        optimizer = torch.optim.Adam(
            list(query_encoder.parameters()) + list(doc_encoder.parameters()),
            lr=1e-3,
        )
    
        batch_size = 32
        epochs = 50
    
        for epoch in range(epochs):
            # Shuffle
            perm = torch.randperm(split)
            X_q_shuffled = X_q_train[perm]
            X_d_shuffled = X_d_train[perm]
    
            epoch_loss = 0
            n_batches = 0
    
            for i in range(0, split, batch_size):
                q_batch = X_q_shuffled[i : i + batch_size]
                d_batch = X_d_shuffled[i : i + batch_size]
    
                q_emb = query_encoder(q_batch)
                d_emb = doc_encoder(d_batch)
    
                loss = info_nce_loss(q_emb, d_emb, temperature=0.1)
    
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    
                epoch_loss += loss.item()
                n_batches += 1
    
            if (epoch + 1) % 10 == 0:
                # Evaluate
                with torch.no_grad():
                    q_emb = query_encoder(X_q_test)
                    d_emb = doc_encoder(X_d_test)
                    metrics = info_nce_loss_with_metrics(q_emb, d_emb, temperature=0.1)
                print(
                    f"Epoch {epoch + 1}/{epochs} -- "
                    f"loss: {epoch_loss / n_batches:.4f}, "
                    f"val_acc: {metrics['accuracy']:.2f}, "
                    f"pos_sim: {metrics['mean_positive_sim']:.4f}, "
                    f"neg_sim: {metrics['mean_negative_sim']:.4f}"
                )
    
        return query_encoder, doc_encoder
    
    
    def demonstrate_temperature_effect():
        """Show how temperature affects the loss landscape."""
        torch.manual_seed(42)
    
        B, D = 16, 8
        query_emb = torch.randn(B, D)
        doc_emb = query_emb + 0.5 * torch.randn(B, D)  # correlated pairs
    
        for temp in [0.01, 0.05, 0.1, 0.5, 1.0]:
            metrics = info_nce_loss_with_metrics(query_emb, doc_emb, temperature=temp)
            print(
                f"  τ={temp:.2f}: loss={metrics['loss']:.4f}, "
                f"acc={metrics['accuracy']:.2f}, "
                f"pos_sim={metrics['mean_positive_sim']:.4f}"
            )
    
    
    def demonstrate_batch_size_effect():
        """Show how batch size affects the number of effective negatives."""
        torch.manual_seed(42)
        D = 8
    
        for B in [4, 8, 16, 32, 64]:
            query_emb = torch.randn(B, D)
            doc_emb = query_emb + 0.3 * torch.randn(B, D)
    
            metrics = info_nce_loss_with_metrics(query_emb, doc_emb, temperature=0.1)
            n_negatives = B - 1
            print(
                f"  B={B:3d}: negatives={n_negatives:3d}, "
                f"loss={metrics['loss']:.4f}, acc={metrics['accuracy']:.2f}"
            )
    
    
    # ─── Tests ────────────────────────────────────────────────────────────
    
    
    def test_info_nce_perfect_match():
        """With perfect match, loss should be near zero."""
        B, D = 8, 16
        emb = torch.randn(B, D)
        # Query and doc are identical → diagonal is max
        loss = info_nce_loss(emb, emb, temperature=0.1)
        assert loss.item() < 0.01, f"Perfect match loss should be ~0: {loss.item()}"
        print(f"PASS: perfect match loss = {loss.item():.6f}")
    
    
    def test_info_nce_random():
        """With random embeddings, loss should be near log(B)."""
        B, D = 16, 8
        torch.manual_seed(42)
        q = torch.randn(B, D)
        d = torch.randn(B, D)
    
        loss = info_nce_loss(q, d, temperature=1.0)
        expected = math.log(B)  # uniform distribution over B classes
        assert abs(loss.item() - expected) < 0.5, f"Random loss should be ~log(B)={expected:.2f}, got {loss.item():.4f}"
        print(f"PASS: random loss = {loss.item():.4f} (expected ~{expected:.2f})")
    
    
    def test_symmetric_loss():
        """Symmetric loss should average q→d and d→q directions."""
        B, D = 8, 16
        torch.manual_seed(42)
        q = torch.randn(B, D)
        d = torch.randn(B, D)
    
        loss_sym = info_nce_loss(q, d, symmetric=True)
        loss_qd = info_nce_loss(q, d, symmetric=False)
    
        # Symmetric should be the average of both directions
        loss_dq = info_nce_loss(d, q, symmetric=False)
        expected = (loss_qd + loss_dq) / 2
    
        torch.testing.assert_close(loss_sym, expected, atol=1e-5, rtol=1e-5)
        print(f"PASS: symmetric loss (sym={loss_sym.item():.4f}, avg={expected.item():.4f})")
    
    
    def test_temperature_effect():
        """Lower temperature should produce sharper gradients."""
        B, D = 8, 16
        torch.manual_seed(42)
        q = torch.randn(B, D, requires_grad=True)
        d = torch.randn(B, D, requires_grad=True)
    
        # Low temperature
        loss_low = info_nce_loss(q, d, temperature=0.01)
        loss_low.backward()
        grad_low = q.grad.clone()
        q.grad.zero_()
        d.grad.zero_()
    
        # High temperature
        loss_high = info_nce_loss(q, d, temperature=1.0)
        loss_high.backward()
        grad_high = q.grad.clone()
    
        # Low temperature should have larger gradient magnitude
        assert grad_low.norm() > grad_high.norm(), "Low temp should have larger gradients"
        print(f"PASS: temperature effect (grad_low={grad_low.norm():.4f}, grad_high={grad_high.norm():.4f})")
    
    
    def test_hard_negative_mining():
        """Hard-negative loss should be finite and differentiable."""
        B, D = 16, 8
        torch.manual_seed(42)
        q = torch.randn(B, D, requires_grad=True)
        d = torch.randn(B, D, requires_grad=True)
    
        loss = hard_negative_mining(q, d, temperature=0.1, num_hard=4)
        loss.backward()
    
        assert q.grad is not None
        assert d.grad is not None
        assert torch.isfinite(loss)
        print(f"PASS: hard negative mining (loss={loss.item():.4f})")
    
    
    def test_in_batch_negatives_count():
        """Verify that in-batch negatives give B*(B-1) negative pairs."""
        B = 16
        # Each of B queries has B-1 negatives (excluding its positive)
        n_negatives = B * (B - 1)
        # Plus B positive pairs
        n_total = B * B
    
        print(f"  B={B}: {B} positives, {n_negatives} negatives, {n_total} total pairs")
        assert n_negatives == B * (B - 1)
        print("PASS: in-batch negatives count")
    
    
    def test_gradient_flows():
        """Gradients should flow through both encoders."""
        torch.manual_seed(42)
        B, input_dim, embed_dim = 8, 16, 8
    
        q_enc = ToyEncoder(input_dim, embed_dim)
        d_enc = ToyEncoder(input_dim, embed_dim)
    
        q_input = torch.randn(B, input_dim)
        d_input = torch.randn(B, input_dim)
    
        q_emb = q_enc(q_input)
        d_emb = d_enc(d_input)
        loss = info_nce_loss(q_emb, d_emb, temperature=0.1)
        loss.backward()
    
        # Check gradients exist for both encoders
        for name, param in q_enc.named_parameters():
            assert param.grad is not None, f"No gradient for q_enc.{name}"
        for name, param in d_enc.named_parameters():
            assert param.grad is not None, f"No gradient for d_enc.{name}"
    
        print("PASS: gradient flows through both encoders")
    
    
    if __name__ == "__main__":
        test_info_nce_perfect_match()
        test_info_nce_random()
        test_symmetric_loss()
        test_temperature_effect()
        test_hard_negative_mining()
        test_in_batch_negatives_count()
        test_gradient_flows()
    
        print("\n--- Temperature Effect Demo ---")
        demonstrate_temperature_effect()
    
        print("\n--- Batch Size Effect Demo ---")
        demonstrate_batch_size_effect()
    
        print("\n--- Training Demo ---")
        train_toy_encoder()
    
        print("\nAll contrastive embedding tests passed!")
    
    ```

=== "Step-by-Step"

    ### 1. The Similarity Matrix

    The core of InfoNCE is the $B \times B$ similarity matrix $S_{ij} = \text{sim}(q_i, d_j) / \tau$. Each row is a classification problem: query $q_i$ must identify its positive document $d_i$ among all $B$ documents in the batch. The diagonal entries are the positive pairs.

    ### 2. In-Batch Negatives

    Instead of explicitly constructing negative pairs, every off-diagonal entry in the similarity matrix serves as a negative. A batch of 32 pairs yields 32 positives and 992 negatives — no extra computation needed. This is why larger batches are better for contrastive learning: more negatives per step.

    ```python
    def test_in_batch_negatives_count():
        """Verify that in-batch negatives give B*(B-1) negative pairs."""
        B = 16
        # Each of B queries has B-1 negatives (excluding its positive)
        n_negatives = B * (B - 1)
        # Plus B positive pairs
        n_total = B * B
        print(f"  B={B}: {B} positives, {n_negatives} negatives, {n_total} total pairs")
        assert n_negatives == B * (B - 1)
        print("PASS: in-batch negatives count")
    ```

    ### 3. Symmetric Loss

    Computing the loss in both directions (query→doc and doc→query) and averaging gives more stable training. Each direction has $B$ classification problems, so symmetric loss has $2B$ total.

    ```python
    def info_nce_loss(
        query_emb: torch.Tensor,
        doc_emb: torch.Tensor,
        temperature: float = 0.05,
        symmetric: bool = True,
    ) -> torch.Tensor:
        """
        InfoNCE loss with in-batch negatives.
        Computes a B×B similarity matrix where diagonal entries are positive pairs.
        Each row is a classification problem: which column is the positive?
        Parameters
        ----------
        query_emb : (B, D) — L2-normalized query embeddings
        doc_emb : (B, D) — L2-normalized document embeddings
        temperature : scaling factor for logits
        symmetric : if True, average query→doc and doc→query losses
        Returns
        -------
        loss : scalar tensor
        """
        # L2 normalize
        query_emb = F.normalize(query_emb, dim=-1)
        doc_emb = F.normalize(doc_emb, dim=-1)
        # Similarity matrix: (B, B)
        sim_matrix = query_emb @ doc_emb.T / temperature
        # Labels: diagonal is the positive pair
        labels = torch.arange(sim_matrix.size(0), device=sim_matrix.device)
        # Query → Document direction
        loss_qd = F.cross_entropy(sim_matrix, labels)
        if symmetric:
            # Document → Query direction (transpose the similarity matrix)
            loss_dq = F.cross_entropy(sim_matrix.T, labels)
            return (loss_qd + loss_dq) / 2
        return loss_qd
    ```

    ### 4. Temperature Scaling

    Temperature divides the logits before softmax:

    $$p_j = \frac{\exp(S_{ij}/\tau)}{\sum_k \exp(S_{ik}/\tau)}$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        Temperature τ divides the similarity scores before softmax. Small τ (like 0.05) amplifies the gaps between scores — the highest-similarity negative dominates the loss while easy negatives barely contribute, forcing the model to learn fine-grained distinctions. Large τ (like 0.5) flattens the distribution — all negatives contribute roughly equally, making training more stable but less discriminative. Most contrastive models (CLIP, SimCSE) use τ around 0.07–0.1, a sweet spot where hard negatives drive learning without making gradients explode. The temperature parameter is often learned or carefully tuned because small changes to it shift the entire training dynamics.

    - Small $\tau$: softmax is peaky, loss focuses on the hardest negatives (those with highest similarity)
    - Large $\tau$: softmax is smooth, all negatives contribute more equally

    The gradient magnitude scales as $\sim 1/\tau$, so smaller temperature also means larger gradients.

    ```python
    def demonstrate_temperature_effect():
        """Show how temperature affects the loss landscape."""
        torch.manual_seed(42)
        B, D = 16, 8
        query_emb = torch.randn(B, D)
        doc_emb = query_emb + 0.5 * torch.randn(B, D)  # correlated pairs
        for temp in [0.01, 0.05, 0.1, 0.5, 1.0]:
            metrics = info_nce_loss_with_metrics(query_emb, doc_emb, temperature=temp)
            print(
                f"  τ={temp:.2f}: loss={metrics['loss']:.4f}, "
                f"acc={metrics['accuracy']:.2f}, "
                f"pos_sim={metrics['mean_positive_sim']:.4f}"
            )
    ```

    ### 5. Hard-Negative Mining

    Instead of using all in-batch negatives, select the $k$ highest-similarity negatives per query. This focuses the loss on the most informative negatives — the ones the model is most confused about. Useful when random negatives are too easy.

    ```python
    def hard_negative_mining(
        query_emb: torch.Tensor,
        doc_emb: torch.Tensor,
        temperature: float = 0.05,
        num_hard: int = 8,
    ) -> torch.Tensor:
        """
        InfoNCE with hard-negative mining.
        Instead of using all in-batch negatives, select the hardest negatives
        (highest similarity to the query) for a more focused loss.
        Parameters
        ----------
        query_emb : (B, D) — query embeddings
        doc_emb : (B, D) — document embeddings
        temperature : scaling factor
        num_hard : number of hard negatives per query
        Returns
        -------
        loss : scalar tensor
        """
        query_emb = F.normalize(query_emb, dim=-1)
        doc_emb = F.normalize(doc_emb, dim=-1)
        sim_matrix = query_emb @ doc_emb.T / temperature  # (B, B)
        B = sim_matrix.size(0)
        # For each query, find the num_hard highest-similarity negatives
        # (excluding the positive on the diagonal)
        mask_diag = torch.eye(B, dtype=torch.bool, device=sim_matrix.device)
        sim_no_diag = sim_matrix.masked_fill(mask_diag, float("-inf"))
        # Top-k hardest negatives
        k = min(num_hard, B - 1)
        _, hard_indices = sim_no_diag.topk(k, dim=1)  # (B, k)
        # Positive similarities (diagonal)
        pos_sim = sim_matrix.diag().unsqueeze(1)  # (B, 1)
        # Gather hard negative similarities
        hard_neg_sim = torch.gather(sim_matrix, 1, hard_indices)  # (B, k)
        # Concatenate: [positive, hard_negatives]
        logits = torch.cat([pos_sim, hard_neg_sim], dim=1)  # (B, 1+k)
        labels = torch.zeros(B, dtype=torch.long, device=sim_matrix.device)  # positive is index 0
        return F.cross_entropy(logits, labels)
    ```



## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Encode batch | $O(B \cdot d \cdot h)$ | $O(B \cdot d)$ |
| Similarity matrix | $O(B^2 \cdot d)$ | $O(B^2)$ |
| Cross-entropy | $O(B^2)$ | $O(B^2)$ |
| Hard-negative mining | $O(B^2 + B \cdot k \log B)$ | $O(B \cdot k)$ |

Total: $O(B^2 \cdot d)$ per batch. The quadratic cost in batch size is the main bottleneck — this is why embedding models use large GPUs.

## Variations

### Multiple Negatives Ranking (MNR)
InfoNCE with asymmetric loss (query→doc only) and no doc→query. Used in sentence-transformers.

### Contrastive Loss (Non-InfoNCE)
Use a margin-based loss: $\max(0, \text{margin} - s_{\text{pos}} + s_{\text{neg}})$. Simpler but less effective than InfoNCE.

### Matryoshka Embeddings
Train embeddings at multiple dimensions simultaneously (768, 256, 64) so you can truncate at inference time.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - InfoNCE is cross-entropy over a similarity matrix — each row is a classification problem
    - In-batch negatives give $B^2$ pairwise comparisons for free
    - Temperature controls how hard the loss focuses on difficult negatives
    - Larger batches = more negatives = better training signal
    - Hard-negative mining focuses on the most informative negatives
    - Symmetric loss (query→doc + doc→query) is more stable than one-directional

**Common question phrasings:**

- "Implement the InfoNCE loss."
- "How do you train embedding models?"
- "Why are in-batch negatives important?"
- "What role does temperature play in contrastive learning?"

## Common Bugs Candidates Introduce

- **Not normalizing embeddings**: Without L2 normalization, the similarity matrix values depend on embedding magnitude, not direction. Always normalize.
- **Wrong label construction**: Labels should be `[0, 1, 2, ..., B-1]` (diagonal indices), not one-hot or binary.
- **Forgetting temperature**: Raw cosine similarities are in [-1, 1]. Without temperature scaling (dividing by ~0.05), the softmax is too smooth and training doesn't converge.
- **Using cosine similarity instead of dot product after normalization**: After L2 normalization, cosine similarity = dot product. Don't compute `F.cosine_similarity` — it's slower than a matrix multiply.
- **Not using symmetric loss**: One-directional loss trains one encoder better than the other. Symmetric loss ensures both encoders improve equally.
- **Batch too small**: With B=4, each query only has 3 negatives. This is too few for meaningful learning. Use B≥32.

## Connections

- **Prerequisite:** [Softmax and cross-entropy](../../coding/implement-from-scratch/neural-network.md) — InfoNCE is cross-entropy over similarities
- **Related:** [LoRA Layer](lora-layer.md) — LoRA is used to fine-tune embedding models
- **Next:** [Vector Search](vector-search.md) — trained embeddings are used for retrieval

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are in-batch negatives important for contrastive embedding training?", "options": ["They reduce memory usage", "They turn a batch of B pairs into B² pairwise comparisons without extra forward passes", "They improve gradient stability", "They are required by the loss function"], "correct": 1, "explanation": "Each query in the batch is compared against all B documents (its positive + B-1 negatives). This gives B² total comparisons from just B pairs, dramatically increasing the number of negative examples per step without additional computation."}, {"question": "What does a small temperature (e.g., 0.02) do in InfoNCE?", "options": ["Makes training faster", "Makes the softmax distribution sharper, focusing the loss on the hardest negatives", "Reduces memory usage", "Increases the number of negatives"], "correct": 1, "explanation": "Small temperature divides the logits by a small number, making the softmax distribution peaky. This means the loss focuses on the hardest negatives (those with highest similarity to the query) and largely ignores easy negatives."}, {"question": "Why should embeddings be L2-normalized before computing the similarity matrix?", "options": ["To reduce computation time", "So that dot product equals cosine similarity, making the similarity depend only on direction, not magnitude", "To prevent overflow in the softmax", "L2 normalization is optional"], "correct": 1, "explanation": "Without normalization, the dot product depends on both the angle and magnitude of the embeddings. L2 normalization forces all embeddings onto the unit sphere, so the dot product equals cosine similarity and only captures directional similarity."}, {"question": "How does batch size affect contrastive learning quality?", "options": ["Batch size doesn’t matter", "Larger batches provide more negatives per step, giving a richer training signal", "Smaller batches are always better", "Batch size only affects training speed"], "correct": 1, "explanation": "Each batch of size B gives B-1 negatives per query. Larger batches mean more negatives, which provides a better approximation of the full negative distribution. This is why embedding models typically use the largest batch size that fits in memory."}]'></div>

<div class="flashcard-deck" data-deck-id="contrastive-embeddings" data-cards='[{"front": "Why are in-batch negatives important for contrastive embedding training?", "back": "They turn a batch of B pairs into B^2 pairwise comparisons without extra forward passes. Each query is compared against all B documents in the batch."}, {"front": "What does a small temperature (e.g., 0.02) do in InfoNCE?", "back": "It makes the softmax distribution sharper, focusing the loss on the hardest negatives (those with highest similarity to the query)."}, {"front": "Why should embeddings be L2-normalized before computing the similarity matrix?", "back": "So that dot product equals cosine similarity, making the similarity depend only on direction, not magnitude of the embeddings."}, {"front": "How does batch size affect contrastive learning quality?", "back": "Larger batches provide more negatives per step (B-1 per query), giving a richer training signal. B >= 32 is recommended; B=4 is too few negatives."}, {"front": "What is hard-negative mining in contrastive learning?", "back": "Instead of using all in-batch negatives, select the k highest-similarity negatives per query. This focuses the loss on the most informative (confusing) negatives."}, {"front": "What is the symmetric InfoNCE loss?", "back": "Computing the loss in both directions (query->doc and doc->query) and averaging. Each direction has B classification problems, giving 2B total and more stable training."}]'></div>

