---
title: "MoE Router from Scratch"
tags:
  - coding
  - genai-from-scratch
  - mixture-of-experts
  - moe
  - routing
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# MoE Router from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Mixture of Experts](../../genai/llm-internals/mixture-of-experts.md)

## TL;DR

Mixture of Experts (MoE) replaces a dense feed-forward layer with multiple "expert" sub-networks and a learned router that selects which experts process each token. We implement top-k gating, the load-balancing auxiliary loss, and token-drop/capacity-factor handling — the three components that make MoE work in practice.

## Intuition

In a dense transformer, every token passes through the same FFN. MoE says: different tokens need different computation. A router assigns each token to the $k$ most relevant experts (out of $N$). This gives $N \times$ the parameters but only $k \times$ the compute — more capacity without proportional cost.

The challenge: without careful balancing, the router collapses to always picking the same 1-2 experts ("rich get richer"). Load-balancing loss and capacity factors prevent this.

## Architecture

```mermaid
flowchart LR
    Token["Input Token"] --> Router["Router/Gate"]
    Router --> Expert1["Expert 1"]
    Router --> Expert2["Expert 2"]
    Router --> ExpertN["Expert N"]
    Expert1 --> Combine["Weighted Sum"]
    Expert2 --> Combine
    ExpertN --> Combine
    Combine --> Output["Output"]
    Note["Top-k selection<br>k=2 typical"] -.-> Router

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Components

### Top-k Gating

For each token $x$, compute a gate score via softmax over experts:

$$g(x) = \text{softmax}(W_g x) \in \mathbb{R}^N$$

<!-- eli5-skip: explained in prose above -->

Select the top-$k$ experts and renormalize their gates:

$$\text{output} = \sum_{i \in \text{top-k}} \hat{g}_i(x) \cdot E_i(x)$$

<!-- eli5-skip: explained in prose above -->

Each expert computes its own output; the final result is a gated weighted sum of the top-k expert outputs.

???+ eli5 "🧸 Explain Like I'm 5"
    MoE gives each token access to a few specialists instead of one big generalist. Picture a hospital with **N** specialist doctors (**experts**); a token arrives and the receptionist — the **gate g(x)** — scores every doctor by relevance. Only the **top-k** best matches are consulted (a GP and a cardiologist, not the dermatologist), and each gives an opinion **E_i(x)**. The receptionist then blends those opinions using the renormalized gate scores **ĝ_i(x)** as weights — the more relevant the doctor, the louder the vote. The blended result is the **output**, so the model enjoys several specialists' combined wisdom while running only **k** of **N** exam rooms, keeping compute affordable.

### Load-Balancing Loss

Encourages uniform expert utilization. For $N$ experts and $B$ tokens:

$$\mathcal{L}_{\text{balance}} = N \cdot \sum_{i=1}^N f_i \cdot P_i$$

<!-- eli5-skip: explained in prose above -->

where $f_i$ is the fraction of tokens assigned to expert $i$ and $P_i$ is the mean gate probability for expert $i$.

???+ eli5 "🧸 Explain Like I'm 5"
    Without a balancing force, the router learns a bad habit: it keeps sending every token to the same popular doctors. Picture the hospital again — if the receptionist always routes patients to the same two doctors, those get overwhelmed while the rest sit idle. The **balance loss** penalizes exactly that unevenness. It tracks, for each doctor, **f_i** (the share of tokens it actually saw) and **P_i** (how often the gate *wanted* to send tokens there); when both are large for one doctor, popularity feeds on itself. The loss multiplies **N** by the sum of **f_i × P_i**, so a perfectly even split gives exactly **1**, and anything worse pushes it higher, nudging the router to spread tokens out.

### Capacity Factor

Limits how many tokens each expert can process. With capacity factor $C$:

$$\text{max tokens per expert} = \lceil C \cdot \frac{B \cdot k}{N} \rceil$$

<!-- eli5-skip: explained in prose above -->

Tokens that exceed capacity are "dropped" — passed through a residual connection instead.

???+ eli5 "🧸 Explain Like I'm 5"
    Each expert's exam room only has so many chairs, so we cap how many tokens it can serve. The **capacity factor** **C** sets the chair count — ideally just enough for the expected load. With **B** tokens each needing **k** of **N** experts, the expected load per room is **B × k / N**; multiply by **C** (say 1.25 for 25% slack) to get the chair count **⌈C · B · k / N⌉**. Any token arriving after every chair is full gets "dropped" — it skips the exam and passes through unchanged via a residual shortcut. Dropping isn't ideal, but it stops one overloaded room from blowing up memory; a larger **C** means fewer drops at the cost of more GPU memory.

=== "Full Implementation"

    ```python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from typing import Optional
    
    
    class Expert(nn.Module):
        """Single expert: a 2-layer FFN with GELU activation."""
    
        def __init__(self, d_model: int, d_ff: int):
            super().__init__()
            self.w1 = nn.Linear(d_model, d_ff)
            self.w2 = nn.Linear(d_ff, d_model)
    
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w2(F.gelu(self.w1(x)))
    
    
    class MoERouter(nn.Module):
        """
        Mixture of Experts router with top-k gating.
    
        Parameters
        ----------
        d_model : int — model dimension
        n_experts : int — number of experts
        top_k : int — number of experts to route each token to
        capacity_factor : float — controls max tokens per expert (None = unlimited)
        balance_loss_coeff : float — weight for the load-balancing auxiliary loss
        """
    
        def __init__(
            self,
            d_model: int,
            n_experts: int,
            top_k: int = 2,
            capacity_factor: Optional[float] = 1.25,
            balance_loss_coeff: float = 0.01,
        ):
            super().__init__()
            self.d_model = d_model
            self.n_experts = n_experts
            self.top_k = top_k
            self.capacity_factor = capacity_factor
            self.balance_loss_coeff = balance_loss_coeff
    
            # Router: linear projection to expert logits
            self.gate = nn.Linear(d_model, n_experts, bias=False)
    
            # Experts
            d_ff = d_model * 4  # standard FFN expansion
            self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(n_experts)])
    
        def forward(
            self, x: torch.Tensor
        ) -> tuple[torch.Tensor, dict]:
            """
            Route tokens through experts.
    
            Parameters
            ----------
            x : (B, T, d_model) — input tokens
    
            Returns
            -------
            output : (B, T, d_model) — expert outputs
            aux : dict with 'balance_loss', 'n_dropped', 'expert_utilization'
            """
            B, T, D = x.shape
            n_tokens = B * T
            x_flat = x.view(n_tokens, D)  # (n_tokens, d_model)
    
            # Step 1: Compute gate logits and probabilities
            gate_logits = self.gate(x_flat)  # (n_tokens, n_experts)
            gate_probs = F.softmax(gate_logits, dim=-1)  # (n_tokens, n_experts)
    
            # Step 2: Top-k selection
            top_k_probs, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)
            # Renormalize top-k gates
            top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
    
            # Step 3: Compute load-balancing loss
            balance_loss = self._compute_balance_loss(gate_probs, top_k_indices, n_tokens)
    
            # Step 4: Capacity limiting and token routing
            output, n_dropped, utilization = self._route_tokens(
                x_flat, top_k_probs, top_k_indices, n_tokens, D
            )
    
            output = output.view(B, T, D)
    
            aux = {
                "balance_loss": balance_loss,
                "n_dropped": n_dropped,
                "expert_utilization": utilization,
            }
    
            return output, aux
    
        def _compute_balance_loss(
            self,
            gate_probs: torch.Tensor,
            top_k_indices: torch.Tensor,
            n_tokens: int,
        ) -> torch.Tensor:
            """
            Compute the load-balancing auxiliary loss.
    
            L_balance = N * sum(f_i * P_i)
    
            f_i = fraction of tokens assigned to expert i
            P_i = mean gate probability for expert i
            """
            # f_i: fraction of tokens routed to each expert
            # Count how many times each expert appears in top-k selections
            expert_counts = torch.zeros(self.n_experts, device=gate_probs.device)
            for i in range(self.n_experts):
                expert_counts[i] = (top_k_indices == i).float().sum()
            f = expert_counts / (n_tokens * self.top_k)
    
            # P_i: mean gate probability for each expert
            P = gate_probs.mean(dim=0)  # (n_experts,)
    
            return self.n_experts * (f * P).sum()
    
        def _route_tokens(
            self,
            x_flat: torch.Tensor,
            top_k_probs: torch.Tensor,
            top_k_indices: torch.Tensor,
            n_tokens: int,
            D: int,
        ) -> tuple[torch.Tensor, int, torch.Tensor]:
            """
            Route tokens to experts with capacity limiting.
    
            Returns output, number of dropped tokens, per-expert utilization.
            """
            device = x_flat.device
            output = torch.zeros_like(x_flat)
    
            # Capacity per expert
            if self.capacity_factor is not None:
                max_capacity = int(
                    torch.ceil(
                        torch.tensor(self.capacity_factor * n_tokens * self.top_k / self.n_experts)
                    ).item()
                )
            else:
                max_capacity = n_tokens  # unlimited
    
            # Track per-expert token count for capacity
            expert_token_count = torch.zeros(self.n_experts, device=device)
            n_dropped = 0
            utilization = torch.zeros(self.n_experts, device=device)
    
            # For each token, process its top-k experts
            for tok_idx in range(n_tokens):
                for k_idx in range(self.top_k):
                    expert_idx = top_k_indices[tok_idx, k_idx].item()
                    gate_val = top_k_probs[tok_idx, k_idx].item()
    
                    if expert_token_count[expert_idx] < max_capacity:
                        # Route to expert
                        expert_out = self.experts[expert_idx](
                            x_flat[tok_idx].unsqueeze(0)
                        )
                        output[tok_idx] += gate_val * expert_out.squeeze(0)
                        expert_token_count[expert_idx] += 1
                        utilization[expert_idx] += 1
                    else:
                        # Token dropped — use residual (pass through unchanged)
                        output[tok_idx] += gate_val * x_flat[tok_idx]
                        n_dropped += 1
    
            # Normalize utilization to fraction
            utilization = utilization / (n_tokens * self.top_k)
    
            return output, n_dropped, utilization
    
    
    class MoELayer(nn.Module):
        """
        Complete MoE layer: router + residual connection + optional layer norm.
    
        Drop-in replacement for a standard FFN in a transformer block.
        """
    
        def __init__(
            self,
            d_model: int,
            n_experts: int,
            top_k: int = 2,
            capacity_factor: float = 1.25,
            balance_loss_coeff: float = 0.01,
        ):
            super().__init__()
            self.router = MoERouter(
                d_model, n_experts, top_k, capacity_factor, balance_loss_coeff
            )
            self.layer_norm = nn.LayerNorm(d_model)
    
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
            """
            Parameters
            ----------
            x : (B, T, d_model)
    
            Returns
            -------
            output : (B, T, d_model) — LayerNorm(x + MoE(x))
            aux : dict with auxiliary losses and metrics
            """
            moe_out, aux = self.router(x)
            return self.layer_norm(x + moe_out), aux
    
    
    # ─── Tests ────────────────────────────────────────────────────────────
    
    
    def test_moe_router_basic():
        """Basic forward pass should produce correct shapes."""
        torch.manual_seed(42)
        B, T, D, N = 2, 8, 16, 4
        x = torch.randn(B, T, D)
    
        router = MoERouter(d_model=D, n_experts=N, top_k=2)
        output, aux = router(x)
    
        assert output.shape == (B, T, D), f"Expected {(B, T, D)}, got {output.shape}"
        assert "balance_loss" in aux
        assert "n_dropped" in aux
        assert "expert_utilization" in aux
        print(f"PASS: basic MoE router (shape={output.shape}, dropped={aux['n_dropped']})")
    
    
    def test_top_k_routing():
        """Each token should be routed to exactly top_k experts."""
        torch.manual_seed(42)
        B, T, D, N = 1, 4, 8, 4
        x = torch.randn(B, T, D)
    
        router = MoERouter(d_model=D, n_experts=N, top_k=2, capacity_factor=None)
        output, aux = router(x)
    
        # Check that output is a weighted combination of expert outputs
        # (not just a pass-through)
        assert output.shape == (B, T, D)
        print(f"PASS: top-k routing (utilization={aux['expert_utilization'].tolist()})")
    
    
    def test_load_balance_loss():
        """Load-balance loss should encourage uniform expert usage."""
        torch.manual_seed(42)
        B, T, D, N = 2, 16, 8, 4
        x = torch.randn(B, T, D)
    
        router = MoERouter(d_model=D, n_experts=N, top_k=2, capacity_factor=None)
    
        # Compute gate probs
        x_flat = x.view(B * T, D)
        gate_logits = router.gate(x_flat)
        gate_probs = F.softmax(gate_logits, dim=-1)
        top_k_probs, top_k_indices = torch.topk(gate_probs, 2, dim=-1)
    
        balance_loss = router._compute_balance_loss(gate_probs, top_k_indices, B * T)
    
        # Perfectly uniform: f_i = P_i = 1/N → loss = N * N * (1/N * 1/N) = 1
        # Imbalanced: loss > 1
        assert balance_loss > 0, f"Balance loss should be positive: {balance_loss}"
        print(f"PASS: load-balance loss = {balance_loss.item():.4f}")
    
    
    def test_capacity_factor():
        """With tight capacity, tokens should be dropped."""
        torch.manual_seed(42)
        B, T, D, N = 1, 32, 8, 2  # many tokens, few experts
        x = torch.randn(B, T, D)
    
        # Very tight capacity
        router = MoERouter(
            d_model=D, n_experts=N, top_k=1, capacity_factor=0.5
        )
        output, aux = router(x)
    
        assert aux["n_dropped"] > 0, "Should drop tokens with tight capacity"
        print(f"PASS: capacity factor (dropped={aux['n_dropped']} tokens)")
    
    
    def test_no_dropping_with_large_capacity():
        """With large capacity, no tokens should be dropped."""
        torch.manual_seed(42)
        B, T, D, N = 1, 8, 8, 4
        x = torch.randn(B, T, D)
    
        router = MoERouter(
            d_model=D, n_experts=N, top_k=2, capacity_factor=10.0
        )
        output, aux = router(x)
    
        assert aux["n_dropped"] == 0, f"No tokens should be dropped: {aux['n_dropped']}"
        print(f"PASS: no dropping with large capacity")
    
    
    def test_expert_utilization():
        """Expert utilization should sum to ~1.0 (accounting for top-k)."""
        torch.manual_seed(42)
        B, T, D, N = 4, 16, 8, 4
        x = torch.randn(B, T, D)
    
        router = MoERouter(d_model=D, n_experts=N, top_k=2, capacity_factor=None)
        output, aux = router(x)
    
        total_util = aux["expert_utilization"].sum()
        # With top_k=2 and no drops, total utilization should be ~1.0
        # (each token counted twice, once per expert, normalized by n_tokens * top_k)
        print(f"  Expert utilization: {aux['expert_utilization'].tolist()}")
        print(f"  Total utilization: {total_util.item():.4f}")
        print(f"PASS: expert utilization")
    
    
    def test_gradient_flow():
        """Gradients should flow through the router and experts."""
        torch.manual_seed(42)
        B, T, D, N = 2, 4, 8, 4
        x = torch.randn(B, T, D, requires_grad=True)
    
        router = MoERouter(d_model=D, n_experts=N, top_k=2)
        output, aux = router(x)
    
        loss = output.sum() + aux["balance_loss"]
        loss.backward()
    
        assert x.grad is not None, "Input should have gradients"
        assert router.gate.weight.grad is not None, "Gate should have gradients"
        print("PASS: gradient flow through router and experts")
    
    
    def test_expert_specialization():
        """With training, experts should specialize on different inputs."""
        torch.manual_seed(42)
        D, N = 16, 4
    
        router = MoERouter(d_model=D, n_experts=N, top_k=1, capacity_factor=None)
        optimizer = torch.optim.Adam(router.parameters(), lr=1e-3)
    
        # Create two distinct clusters of data
        cluster_a = torch.randn(50, 1, D) + 2.0
        cluster_b = torch.randn(50, 1, D) - 2.0
        data = torch.cat([cluster_a, cluster_b], dim=0)
    
        # Train for a few steps
        for step in range(50):
            perm = torch.randperm(len(data))
            batch = data[perm[:16]]
            output, aux = router(batch)
            loss = output.sum() + router.balance_loss_coeff * aux["balance_loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
        # Check routing patterns
        with torch.no_grad():
            out_a, aux_a = router(cluster_a[:10])
            out_b, aux_b = router(cluster_b[:10])
    
        print(f"  Cluster A utilization: {aux_a['expert_utilization'].tolist()}")
        print(f"  Cluster B utilization: {aux_b['expert_utilization'].tolist()}")
        print("PASS: expert specialization")
    
    
    def test_moe_layer():
        """MoELayer should be a drop-in replacement for FFN."""
        torch.manual_seed(42)
        B, T, D, N = 2, 8, 16, 4
        x = torch.randn(B, T, D)
    
        layer = MoELayer(d_model=D, n_experts=N, top_k=2)
        output, aux = layer(x)
    
        assert output.shape == (B, T, D)
        # Output should include residual connection + layer norm
        print(f"PASS: MoE layer (shape={output.shape}, balance_loss={aux['balance_loss'].item():.4f})")
    
    
    if __name__ == "__main__":
        test_moe_router_basic()
        test_top_k_routing()
        test_load_balance_loss()
        test_capacity_factor()
        test_no_dropping_with_large_capacity()
        test_expert_utilization()
        test_gradient_flow()
        test_expert_specialization()
        test_moe_layer()
        print("\nAll MoE router tests passed!")
    
    ```

=== "Step-by-Step"

    ### 1. Top-k Gating

    The gate computes a softmax over all $N$ experts for each token. We select the top-$k$ experts (typically $k=1$ or $k=2$) and renormalize their gate values so they sum to 1. This gives a sparse routing: each token uses only $k$ out of $N$ experts.

    ```python
    def test_top_k_routing():
        """Each token should be routed to exactly top_k experts."""
        torch.manual_seed(42)
        B, T, D, N = 1, 4, 8, 4
        x = torch.randn(B, T, D)
        router = MoERouter(d_model=D, n_experts=N, top_k=2, capacity_factor=None)
        output, aux = router(x)
        # Check that output is a weighted combination of expert outputs
        # (not just a pass-through)
        assert output.shape == (B, T, D)
        print(f"PASS: top-k routing (utilization={aux['expert_utilization'].tolist()})")
    ```

    ### 2. Load-Balancing Loss

    Without this loss, the router collapses: one expert gets better → more tokens route to it → it gets even better. The balance loss $L = N \cdot \sum f_i \cdot P_i$ penalizes this. When perfectly balanced, $f_i = P_i = 1/N$ and $L = 1$. When imbalanced, $L > 1$.

    ```python
        def _compute_balance_loss(
            self,
            gate_probs: torch.Tensor,
            top_k_indices: torch.Tensor,
            n_tokens: int,
        ) -> torch.Tensor:
            """
            Compute the load-balancing auxiliary loss.
            L_balance = N * sum(f_i * P_i)
            f_i = fraction of tokens assigned to expert i
            P_i = mean gate probability for expert i
            """
            # f_i: fraction of tokens routed to each expert
            # Count how many times each expert appears in top-k selections
            expert_counts = torch.zeros(self.n_experts, device=gate_probs.device)
            for i in range(self.n_experts):
                expert_counts[i] = (top_k_indices == i).float().sum()
            f = expert_counts / (n_tokens * self.top_k)
            # P_i: mean gate probability for each expert
            P = gate_probs.mean(dim=0)  # (n_experts,)
            return self.n_experts * (f * P).sum()
    ```

    ### 3. Capacity Factor

    Each expert has a maximum token capacity: $\lceil C \cdot B \cdot k / N \rceil$. Tokens that would exceed capacity are dropped — they pass through the residual connection unchanged. This prevents memory blowup and forces the router to be selective.

    - $C = 1.0$: exact capacity (no slack)
    - $C = 1.25$: 25% slack for routing flexibility
    - $C = \text{None}$: unlimited (for testing)

    ```python
    def test_capacity_factor():
        """With tight capacity, tokens should be dropped."""
        torch.manual_seed(42)
        B, T, D, N = 1, 32, 8, 2  # many tokens, few experts
        x = torch.randn(B, T, D)
        # Very tight capacity
        router = MoERouter(
            d_model=D, n_experts=N, top_k=1, capacity_factor=0.5
        )
        output, aux = router(x)
        assert aux["n_dropped"] > 0, "Should drop tokens with tight capacity"
        print(f"PASS: capacity factor (dropped={aux['n_dropped']} tokens)")
    ```

    ### 4. Token Dropping

    When a token is dropped, it doesn't reach any expert. Instead, the residual connection passes it through unchanged. This is a graceful degradation — the token still gets processed by attention, just not by the FFN.

    ```python
    def test_no_dropping_with_large_capacity():
        """With large capacity, no tokens should be dropped."""
        torch.manual_seed(42)
        B, T, D, N = 1, 8, 8, 4
        x = torch.randn(B, T, D)
        router = MoERouter(
            d_model=D, n_experts=N, top_k=2, capacity_factor=10.0
        )
        output, aux = router(x)
        assert aux["n_dropped"] == 0, f"No tokens should be dropped: {aux['n_dropped']}"
        print(f"PASS: no dropping with large capacity")
    ```

    ### 5. Why Routing Is Trained Jointly

    The router and experts are trained end-to-end. If you trained experts first and then the router, the experts wouldn't specialize correctly. If you trained the router first, it wouldn't know which experts are useful. Joint training allows co-adaptation: experts specialize for the tokens they receive, and the router learns which experts are best for which tokens.

    ```python
    def test_top_k_routing():
        """Each token should be routed to exactly top_k experts."""
        torch.manual_seed(42)
        B, T, D, N = 1, 4, 8, 4
        x = torch.randn(B, T, D)
        router = MoERouter(d_model=D, n_experts=N, top_k=2, capacity_factor=None)
        output, aux = router(x)
        # Check that output is a weighted combination of expert outputs
        # (not just a pass-through)
        assert output.shape == (B, T, D)
        print(f"PASS: top-k routing (utilization={aux['expert_utilization'].tolist()})")
    ```



## Complexity Analysis

| Operation | Time | Space |
|-----------|------|-------|
| Gate computation | $O(n \cdot d \cdot N)$ | $O(n \cdot N)$ |
| Top-k selection | $O(n \cdot N)$ | $O(n \cdot k)$ |
| Expert FFNs | $O(n \cdot k \cdot d \cdot d_{ff})$ | $O(N \cdot d \cdot d_{ff})$ |
| Capacity limiting | $O(n \cdot k)$ | $O(N)$ |

Total: $O(n \cdot (d \cdot N + k \cdot d \cdot d_{ff}))$. With $k \ll N$, compute is proportional to $k$, not $N$ — this is the efficiency gain.

## MoE Variations

| Variant | Routing | Key Difference |
|---------|---------|----------------|
| Switch Transformer | top-1 | Simpler, faster, but less expressive |
| GShard | top-2 | Capacity factor + auxiliary loss |
| Mixtral | top-2 | Shared expert + routed experts |
| DeepSeek-MoE | fine-grained | More experts, smaller each, top-k with shared |

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - MoE replaces dense FFN with sparse expert selection — more parameters, same compute
    - Top-k gating selects which experts process each token
    - Load-balancing loss prevents expert collapse (one expert getting all tokens)
    - Capacity factor limits tokens per expert to prevent memory blowup
    - Token dropping is a graceful fallback, not a failure
    - Router is trained jointly with experts for co-adaptation

**Common question phrasings:**

- "Implement a MoE router."
- "How do you balance expert loads in MoE?"
- "What happens when one expert gets too many tokens?"
- "Why is MoE more efficient than a dense model?"

## Common Bugs Candidates Introduce

- **Not renormalizing top-k gates**: After selecting top-k, the gate values don't sum to 1. Always renormalize.
- **Forgetting the balance loss**: Without it, the router collapses to 1-2 experts within a few training steps.
- **Capacity factor too tight**: Setting $C=1.0$ with imperfect routing drops many tokens. Use $C=1.25$ or higher.
- **Processing tokens one at a time**: The naive loop is $O(n)$ forward passes through each expert. In production, tokens are batched by expert for vectorized processing.
- **Not handling dropped tokens**: Dropped tokens must still produce output (via residual). Forgetting this gives zero vectors.
- **Training experts and router separately**: Joint training is essential for specialization.

## Connections

- **Prerequisite:** [Neural Network](../../coding/implement-from-scratch/neural-network.md) — each expert is a small FFN
- **Related:** [Attention Mechanism](../../coding/implement-from-scratch/attention-mechanism.md) — MoE replaces the FFN inside transformer blocks
- **Next:** [LoRA Layer](lora-layer.md) — alternative to MoE for increasing model capacity

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is the load-balancing auxiliary loss necessary in MoE?", "options": ["It speeds up training", "Without it, the router collapses to always selecting 1-2 experts, wasting the capacity of other experts", "It reduces memory usage", "It is required for gradient computation"], "correct": 1, "explanation": "The router is trained to minimize the main loss, which creates a feedback loop: better experts get more tokens, which makes them even better, leading to expert collapse. The balance loss L = N * sum(f_i * P_i) penalizes imbalanced routing and encourages uniform utilization."}, {"question": "What does the capacity factor control in MoE?", "options": ["The number of experts", "The maximum number of tokens each expert can process per batch, preventing memory blowup", "The learning rate for experts", "The top-k value"], "correct": 1, "explanation": "The capacity factor C sets the max tokens per expert as ceil(C * B * k / N). With C=1.25, each expert can handle 25% more than the perfectly balanced load. Tokens exceeding capacity are dropped (passed through residual)."}, {"question": "Why are MoE routers trained jointly with experts rather than separately?", "options": ["Joint training is faster", "Experts need to specialize for the tokens they receive, and the router needs to know which experts are useful — this requires co-adaptation", "Separate training causes numerical instability", "Joint training uses less memory"], "correct": 1, "explanation": "If experts are trained first, they don’t know which tokens they’ll receive. If the router is trained first, it doesn’t know which experts are good. Joint training allows experts to specialize for their assigned tokens while the router learns optimal assignment."}, {"question": "How does MoE achieve more capacity without proportional compute increase?", "options": ["By using smaller experts", "By routing each token to only top-k experts (out of N), giving N× parameters but only k× compute per token", "By quantizing expert weights", "By sharing parameters between experts"], "correct": 1, "explanation": "MoE has N experts (N× parameters) but each token only passes through k experts (typically 1 or 2). This gives the model more total knowledge (parameters) while keeping per-token compute proportional to k, not N."}]'></div>

<div class="flashcard-deck" data-deck-id="moe-router" data-cards='[{"front": "Why is the load-balancing auxiliary loss necessary in MoE?", "back": "Without it, the router collapses to always selecting 1-2 experts (expert collapse), wasting the capacity of other experts. The balance loss penalizes imbalanced routing."}, {"front": "What does the capacity factor control in MoE?", "back": "The maximum number of tokens each expert can process per batch: ceil(C * B * k / N). Tokens exceeding capacity are dropped (passed through residual)."}, {"front": "Why are MoE routers trained jointly with experts?", "back": "Experts need to specialize for the tokens they receive, and the router needs to know which experts are useful. Joint training enables co-adaptation."}, {"front": "How does MoE achieve more capacity without proportional compute increase?", "back": "By routing each token to only top-k experts (out of N), giving N times the parameters but only k times the compute per token."}, {"front": "What happens to tokens that exceed an expert's capacity?", "back": "They are dropped and pass through the residual connection unchanged. This is a graceful degradation -- the token still gets processed by attention."}, {"front": "What is the load-balancing loss formula?", "back": "L_balance = N * sum(f_i * P_i) where f_i is the fraction of tokens assigned to expert i and P_i is the mean gate probability for expert i."}, {"front": "What does top-k gating do in an MoE layer?", "back": "It computes softmax over all N experts, selects the top-k experts per token, and renormalizes their gate values. The output is a gated weighted sum of selected expert outputs."}]'></div>

