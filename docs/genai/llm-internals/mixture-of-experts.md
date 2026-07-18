---
title: "Mixture of Experts (MoE)"
tags:
  - genai
  - llm-internals
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Mixture of Experts (MoE)

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Transformers](../../deep-learning/architectures/transformers.md)
    - [Attention Variants](attention-variants.md)

## TL;DR

Mixture of Experts replaces the dense feed-forward network (FFN) in each Transformer layer with multiple "expert" FFNs and a **router** that selects which experts process each token. The key advantage: **total parameters grow but active parameters stay fixed** — a 56B MoE model might only activate 12B parameters per token, giving dense-model quality at a fraction of the compute cost. Key challenges: **load balancing** (ensuring experts are used equally), **training instability** (router collapse), and **serving complexity** (all experts must be in memory despite sparse use). Landmark models: Switch Transformer, Mixtral 8x7B, DBRX, DeepSeek-V2/V3.

## Intuition

Imagine a hospital with specialized doctors. A general practitioner (dense FFN) handles everything but isn't an expert in anything. A hospital with specialists (MoE) routes each patient to the right doctor — a cardiologist for heart issues, a neurologist for brain issues. Each specialist is world-class in their domain, but you only pay for the specialist you consult. The "router" is the triage nurse who decides which specialist to send you to. The challenge: if all patients go to the same specialist, the system collapses (load balancing), and you still need all specialists on staff even if some are idle (memory cost).

!!! tip "Key Insight"
    MoE is a **compute efficiency** technique, not a model quality technique. It doesn't make the model smarter — it lets you train a much larger model (more total parameters = more knowledge capacity) while keeping per-token compute constant. The quality gain comes from scale, not from the routing itself.

## How It Works

### Architecture

A standard Transformer layer has:

```text
Attention → LayerNorm → FFN → LayerNorm
```

An MoE layer replaces the FFN:

```text
Attention → LayerNorm → MoE(FFN_1, FFN_2, ..., FFN_n) → LayerNorm
```

Each token is routed to $k$ out of $n$ experts (typically $k = 1$ or $k = 2$):

$$y = \sum_{i=1}^{n} g_i(x) \cdot E_i(x)$$

where $g(x)$ is the router's gating function and $E_i$ is expert $i$.

### Router Design

**Token-choice routing** (most common): Each token picks its top-$k$ experts.

$$g(x) = \text{TopK}(\text{softmax}(W_r \cdot x))$$

???+ eli5 "🧸 Explain Like I'm 5"
    MoE replaces a single big feed-forward network with n smaller ones (experts). For each token,
    the router multiplies the token embedding x by a weight matrix W_r to get n scores — one per
    expert. Softmax turns those scores into a probability distribution, and TopK keeps only the
    k highest-probability experts (setting the rest to zero). The token is then processed by those
    k experts, and their outputs are averaged with weights g_i(x). The full MoE output
    y = Σ g_i(x)·E_i(x) is that weighted sum. The key benefit: total parameters can be huge
    (all experts), but each token only runs through k of them — so compute per token stays small.

where $W_r$ is the router weight matrix ($n$ experts × $d$ model dimension). Top-$k$ keeps the $k$ highest-scoring experts and zeros out the rest.

**Expert-choice routing** (alternative): Each expert picks its top-$k$ tokens. This guarantees perfect load balancing but requires knowing the full sequence, making it harder to use in autoregressive generation.

### Total vs Active Parameters

| Model | Total Params | Active Params per Token | Experts | Top-k |
|-------|-------------|------------------------|---------|-------|
| Switch Base | 3.8B | 0.25B | 128 | 1 |
| Mixtral 8x7B | 46.7B | 12.9B | 8 | 2 |
| DBRX | 132B | 36B | 16 | 4 |
| DeepSeek-V2 | 236B | 21B | 160 | 6 |
| DeepSeek-V3 | 671B | 37B | 256 | 8 |

**Memory**: All experts must be in memory (total parameters). Compute per token depends on active parameters only.

### Load Balancing

Without constraints, the router collapses: it routes most tokens to a few "popular" experts, starving the others. This wastes capacity and hurts training.

**Auxiliary loss** (Switch Transformer): Add a load-balancing loss:

$$\mathcal{L}_{\text{aux}} = \alpha \cdot n \sum_{i=1}^{n} f_i \cdot P_i$$

where $f_i$ is the fraction of tokens routed to expert $i$ and $P_i$ is the average router probability for expert $i$. This loss is minimized when all experts receive equal load ($f_i = 1/n$).

**DeepSeek's approach**: Use a bias term in the router that's updated based on expert load. No auxiliary loss needed — simpler and more stable.

$$g(x) = \text{TopK}(\text{softmax}(W_r \cdot x + b))$$

???+ eli5 "🧸 Explain Like I'm 5"
    Without load balancing, the router plays favorites: a few popular experts get all the tokens
    while others sit idle. The auxiliary loss fixes this: L_aux = α·n·Σ f_i·P_i is minimized when
    all f_i = 1/n (every expert gets an equal share). f_i·P_i is large when an expert is both
    frequently used (f_i high) AND the router confidently routes to it (P_i high) — both together
    signal a monopoly. DeepSeek's alternative is simpler: add a learned bias b per expert to the
    routing scores. If expert i is overloaded, reduce b_i (making it less likely to be picked next
    batch). No extra loss term — the bias just adaptively steers tokens away from busy experts.

where $b$ is adjusted based on expert utilization.

### Expert Parallelism

Each expert can be on a different GPU (expert parallelism):

```mermaid
graph TD
    A[Token] --> B[Router]
    B -->|Expert 2| C["GPU 0: Expert 1, 2"]
    B -->|Expert 5| D["GPU 1: Expert 3, 4, 5"]
    B -->|Expert 7| E["GPU 2: Expert 6, 7, 8"]
    C --> F[All-Reduce]
    D --> F
    E --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Challenge**: All-to-all communication — tokens must be sent to the GPU holding their selected expert, then results sent back. Communication overhead can dominate at small batch sizes.

### Training Challenges

1. **Router collapse**: All tokens route to one expert. Fix: auxiliary loss, expert dropout, or load-balancing regularization.
2. **Training instability**: MoE models are more sensitive to learning rate and initialization. Often need lower learning rates and careful warmup.
3. **Expert utilization**: Some experts may never get enough training signal. Fix: ensure minimum tokens per expert.
4. **Communication overhead**: Expert parallelism requires all-to-all communication, which can be a bottleneck.

### Serving Challenges

1. **Memory**: All experts must be in GPU memory even if only $k/n$ are active per token. For Mixtral 8x7B (46.7B params), you need ~93 GB (FP16) even though only ~26 GB is used per token.
2. **Batching**: Small batches underutilize experts. Larger batches improve expert utilization and amortize routing overhead.
3. **Expert offloading**: For very large MoE models, offload inactive experts to CPU/disk and load on demand. Significant latency hit but enables serving on fewer GPUs.
4. **Quantization**: MoE models are more sensitive to quantization than dense models, especially the router and expert FFN weights.

### Key Models

**Switch Transformer** (Google, 2021):
- First large-scale MoE for Transformers.
- 128 experts, top-1 routing.
- 1.6T parameters, but only ~0.25B active per token.
- Showed MoE can scale to trillions of parameters.

**Mixtral 8x7B** (Mistral, 2023):
- 8 experts, top-2 routing.
- 46.7B total, 12.9B active.
- Matches or beats LLaMA 2 70B at 6x faster inference.
- Open-weight, widely adopted.

**DBRX** (Databricks, 2024):
- 16 experts, top-4 routing.
- 132B total, 36B active.
- Fine-grained experts (smaller but more numerous).
- Outperforms Mixtral on most benchmarks.

**DeepSeek-V2/V3** (DeepSeek, 2024-2025):
- V2: 160 experts, top-6 routing, 236B total, 21B active.
- V3: 256 experts, top-8 routing, 671B total, 37B active.
- Shared expert (always active) + routed experts.
- Auxiliary-loss-free load balancing via bias terms.
- Multi-head Latent Attention (MLA) for KV-cache compression.

## Key Equations

**MoE layer output**:

$$y = \sum_{i=1}^{n} g_i(x) \cdot E_i(x)$$


???+ eli5 "🧸 Explain Like I'm 5"
    Imagine a restaurant with many specialist chefs — one for Italian, one for Japanese, one for pastry, etc. Each incoming order (one token) goes to a router that selects the 1 or 2 most relevant chefs. Each selected chef prepares their version of the dish, and the final plate is a weighted blend of their contributions — the router's confidence scores determine the blend ratio. Most chefs are idle for any given order, which is exactly the efficiency gain: all their expertise is available when needed, but you only pay to run the ones that are relevant.

**Router gating (top-k)**:

$$g(x) = \text{TopK}(\text{softmax}(W_r \cdot x + b), k)$$


???+ eli5 "🧸 Explain Like I'm 5"
    The router is a reception desk that gives each expert a relevance score for the incoming token. A learned weight matrix (the router's parameters) computes one score per expert. Softmax converts those scores into a probability distribution — a "confidence percentage" per expert. Top-K then zeroes out everything except the highest-scoring few. The winning experts process the token and their outputs are blended by those confidence percentages. Some systems add a small learned bias per expert to nudge underused specialists into getting more traffic, preventing the system from funneling everything to a handful of popular experts.

**Load-balancing loss**:

$$\mathcal{L}_{\text{aux}} = \alpha \cdot n \sum_{i=1}^{n} f_i \cdot P_i$$


???+ eli5 "🧸 Explain Like I'm 5"
    Without intervention, routers tend to collapse: a few popular experts get most of the traffic while others starve. The load-balancing loss penalizes this by measuring, for each expert, the product of how many tokens it actually received and how much the router wanted to send to it. When both are high for the same expert — high traffic and high router preference — the penalty spikes. The ideal is every expert receiving exactly its fair share of tokens, which minimizes this loss. A small weight on this loss (alongside the main training loss) keeps experts from atrophying due to under-use.

**FLOPs per token** (MoE layer):

$$\text{FLOPs}_{\text{MoE}} = k \times \text{FLOPs}_{\text{FFN}} + \text{FLOPs}_{\text{router}}$$


???+ eli5 "🧸 Explain Like I'm 5"
    In a dense model, every token runs through the entire feed-forward network every layer. In an MoE model, each token only activates a few experts — say 2 out of 8. The compute per token is therefore roughly 2× one expert's cost, plus a tiny routing step. Compare that to running all 8 experts: an 8-expert top-2 layer uses only 25% of a dense model's compute per token. Yet the model has 8 experts' worth of knowledge in its parameters — it just accesses the right subset for each token. Same or better quality at a fraction of the per-token compute cost.

**Efficiency ratio**:

$$\text{Efficiency} = \frac{\text{Quality}_{\text{MoE}}}{\text{Quality}_{\text{dense}}} \quad \text{at same FLOPs per token}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The efficiency ratio answers: for the same compute budget, which model scores better? If an MoE model hits 70 on a benchmark and a dense model hits 60 at the same compute cost, the ratio is 1.17 — anything above 1.0 means MoE wins. Why? The MoE model stores far more total knowledge in its parameters even though each token only uses a few of them. It's like comparing a library of 8 specialized sections to one general-purpose shelf — same time to read, but the specialist library has much more depth to draw from for any given topic.

## Code Implementation

### MoE Layer

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    """Standard FFN expert."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)  # SwiGLU

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class MoELayer(nn.Module):
    """Mixture of Experts with top-k routing."""
    def __init__(self, d_model: int, d_ff: int, n_experts: int = 8, top_k: int = 2, alpha: float = 0.01):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.alpha = alpha

        self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(n_experts)])
        self.router = nn.Linear(d_model, n_experts, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (batch, seq_len, d_model). Returns (output, aux_loss)."""
        B, N, D = x.shape
        x_flat = x.view(-1, D)  # (B*N, D)

        # Router scores
        router_logits = self.router(x_flat)  # (B*N, n_experts)
        router_probs = F.softmax(router_logits, dim=-1)

        # Top-k selection
        top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)  # Normalize

        # Compute expert outputs (only for selected experts)
        output = torch.zeros_like(x_flat)
        for i in range(self.top_k):
            expert_idx = top_k_indices[:, i]  # (B*N,)
            expert_weight = top_k_probs[:, i]  # (B*N,)

            for e in range(self.n_experts):
                mask = expert_idx == e
                if mask.any():
                    expert_input = x_flat[mask]
                    expert_out = self.experts[e](expert_input)
                    output[mask] += expert_weight[mask].unsqueeze(-1) * expert_out

        # Auxiliary load-balancing loss
        # f_i: fraction of tokens routed to each expert
        # P_i: average router probability for each expert
        expert_mask = F.one_hot(top_k_indices[:, 0], self.n_experts).float()
        f = expert_mask.mean(dim=0)  # (n_experts,)
        P = router_probs.mean(dim=0)  # (n_experts,)
        aux_loss = self.alpha * self.n_experts * (f * P).sum()

        return output.view(B, N, D), aux_loss
```

### Router with Bias (DeepSeek-style)

```python
class DeepSeekRouter(nn.Module):
    """Router with learnable bias for load balancing (no auxiliary loss)."""
    def __init__(self, d_model: int, n_experts: int, top_k: int):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.bias = nn.Parameter(torch.zeros(n_experts))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (expert_indices, expert_weights)."""
        scores = self.gate(x) + self.bias
        probs = F.softmax(scores, dim=-1)
        top_k_probs, top_k_indices = torch.topk(probs, self.top_k, dim=-1)
        # Renormalize
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        return top_k_indices, top_k_probs

    @torch.no_grad()
    def update_bias(self, expert_counts: torch.Tensor, target_count: float):
        """Adjust bias to balance expert utilization."""
        # If expert i is overloaded, decrease its bias; if underloaded, increase
        self.bias += 0.001 * (target_count - expert_counts)
```

### Mixed Attention + MoE Architecture

```python
import torch.nn as nn

class TransformerBlock(nn.Module):
    """Transformer block with optional MoE FFN."""
    def __init__(self, d_model, n_heads, d_ff, use_moe=False, n_experts=8, top_k=2):
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)

        if use_moe:
            self.ffn = MoELayer(d_model, d_ff, n_experts, top_k)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.SiLU(),
                nn.Linear(d_ff, d_model),
            )
        self.norm2 = nn.LayerNorm(d_model)
        self.use_moe = use_moe

    def forward(self, x, aux_loss=0):
        # Attention
        residual = x
        x = self.norm1(x)
        x, _ = self.attention(x, x, x)
        x = x + residual

        # FFN or MoE
        residual = x
        x = self.norm2(x)
        if self.use_moe:
            x, layer_aux = self.ffn(x)
            aux_loss = aux_loss + layer_aux
        else:
            x = self.ffn(x)
        x = x + residual

        return x, aux_loss

# Mixtral-style: every layer uses MoE
# DeepSeek-style: some layers use MoE, others use dense FFN
```

## Interview Angle

- **"What is MoE and why use it?"** — MoE replaces the FFN with multiple expert FFNs and a router. Each token activates only $k$ experts, so you get the knowledge capacity of a large model (many experts) at the compute cost of a small model (few active experts). Mixtral 8x7B has 46.7B total params but only activates 12.9B per token.
- **"What's the difference between total and active parameters?"** — Total parameters determine model capacity and memory requirements. Active parameters determine per-token compute and inference speed. MoE lets you increase total without increasing active.
- **"How do you prevent router collapse?"** — Auxiliary load-balancing loss that penalizes uneven expert utilization. DeepSeek uses a simpler bias-based approach. Without balancing, the router sends all tokens to 1-2 experts, wasting the rest.

## Common Follow-Up Questions

- **Q: Why not use MoE for the attention layer too?**
  A: Attention is already "sparse" via GQA (shared KV heads). The FFN is the compute-dominant component (~2/3 of FLOPs in a Transformer layer), so MoE there gives the biggest bang. Some research explores MoE attention (MoA), but it's not yet mainstream.

- **Q: How does MoE affect fine-tuning?**
  A: You can fine-tune all experts (expensive) or use LoRA on the router + selected experts (cheaper). Expert specialization means domain-specific fine-tuning may benefit from routing-relevant experts.

- **Q: Can you prune MoE models?**
  A: Yes — remove underused experts or merge similar experts. This is more effective than pruning dense models because expert utilization is often very uneven. A 8-expert model might perform nearly as well with 4 experts after pruning.

- **Q: Why does DeepSeek use 256 experts with top-8 instead of 8 experts with top-2?**
  A: Fine-grained experts (more, smaller experts) allow more flexible specialization. Top-8 out of 256 gives more combinatorial routing options than top-2 out of 8. The quality-per-FLOP is better with fine-grained experts.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Confusing total and active parameters. When someone says "Mixtral is a 46.7B model," that's total params. Per-token compute is like a 12.9B model. Always clarify which one is relevant for your use case.
    - **Mistake:** Assuming MoE inference is cheap. Active params determine compute, but ALL experts must be in memory. Mixtral 8x7B needs ~93 GB (FP16) even though only ~26 GB is active per token.
    - **Mistake:** Ignoring load balancing during training. Without auxiliary loss or bias-based balancing, training diverges or produces a degenerate model that only uses 1-2 experts.
    - **Mistake:** Applying dense-model quantization recipes to MoE. MoE models are more sensitive to quantization, especially the router. INT8 quantization of experts often works, but INT4 can cause significant quality loss.

## Connections

- **→ [Attention Variants](attention-variants.md)**: MoE replaces the FFN, not attention. Combined with GQA, you get a model that's memory-efficient in attention (GQA) and compute-efficient in FFN (MoE).
- **→ [KV-Cache](kv-cache.md)**: MoE doesn't reduce KV-cache (that's GQA's job). But MoE models tend to have more layers/parameters, so KV-cache management is still critical.
- **→ [Context Windows](context-windows.md)**: MoE and long context are complementary — MoE increases knowledge capacity while long context increases information access per query.
- **→ [Tokenization Deep Dive](tokenization-deep-dive.md)**: MoE routing operates on token representations. Tokenization quality affects router decisions indirectly.
- **[MoE Router from Scratch](../../coding/genai-from-scratch/moe-router.md)** — Implement the top-k routing mechanism and load-balancing loss from scratch.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental advantage of Mixture of Experts over a dense model of the same total parameter count?", "options": ["MoE models train faster because each expert trains independently", "MoE activates only k experts per token, giving the knowledge capacity of a large model at the compute cost of a small model", "MoE eliminates the need for attention mechanisms", "MoE models are inherently more robust to quantization"], "correct": 1, "explanation": "MoE&#39;s key insight is decoupling total parameters from active parameters. A 46.7B MoE model (Mixtral) only activates 12.9B per token, so per-token compute is like a 12.9B model while knowledge capacity spans all 46.7B parameters."}, {"question": "What is router collapse and how is it prevented?", "options": ["When the router sends all tokens to 1-2 experts, wasting remaining capacity; prevented via auxiliary load-balancing loss or bias-based balancing", "When the router becomes too computationally expensive; prevented by using a simpler gating function", "When experts become too similar during training; prevented by adding noise to expert weights", "When the router fails to converge; prevented by increasing the learning rate"], "correct": 0, "explanation": "Without constraints, the router learns to favor a few experts that initially perform slightly better, creating a feedback loop where those experts get more training signal. Auxiliary loss penalizes uneven utilization, and DeepSeek&#39;s bias-based approach adjusts routing probabilities based on expert load."}, {"question": "Why must all MoE experts be loaded into GPU memory even though only k/n are active per token?", "options": ["The router needs to compute over all expert weights to make routing decisions", "The active experts are not known until runtime, and any expert could be selected for any token in the batch", "GPU memory allocation requires contiguous blocks for all parameters", "The model architecture physically connects all experts in every forward pass"], "correct": 1, "explanation": "The router dynamically selects which experts to activate per token, so any expert might be needed. For Mixtral 8x7B, you need ~93 GB in FP16 for all 46.7B parameters even though only ~26 GB is actively used per token. This is the key serving challenge of MoE models."}, {"question": "How does DeepSeek&#39;s load-balancing approach differ from the Switch Transformer&#39;s auxiliary loss?", "options": ["DeepSeek uses expert dropout while Switch uses gradient clipping", "DeepSeek uses a learnable bias term in the router that is updated based on expert utilization, eliminating the need for an auxiliary loss", "DeepSeek uses top-1 routing while Switch uses top-2 routing", "DeepSeek shuffles token assignments randomly while Switch uses deterministic routing"], "correct": 1, "explanation": "DeepSeek adds a bias term to router scores that is adjusted based on expert load—overloaded experts get lower bias, underloaded ones get higher bias. This is simpler and more stable than the Switch Transformer&#39;s auxiliary loss, which requires tuning the loss coefficient alpha."}, {"question": "What is the relationship between total and active parameters in Mixtral 8x7B?", "options": ["Total: 12.9B, Active: 46.7B", "Total: 46.7B, Active: 12.9B with top-2 routing across 8 experts", "Total: 56B, Active: 8B with top-1 routing", "Total: 8B, Active: 46.7B when all experts are activated"], "correct": 1, "explanation": "Mixtral 8x7B has 8 experts where each expert is roughly a 7B model, totaling 46.7B parameters. With top-2 routing, each token activates 2 experts, giving approximately 12.9B active parameters per token. Memory must hold all 46.7B but compute per token is like a 12.9B model."}]'></div>

<div class="flashcard-deck" data-deck-id="mixture-of-experts" data-cards='[
  {"front": "What is the key advantage of MoE over a dense model?", "back": "MoE activates only k experts per token, giving the knowledge capacity of a large model at the compute cost of a small one. Total params grow but active params stay fixed."},
  {"front": "What is router collapse and how is it prevented?", "back": "The router sends all tokens to 1-2 experts, wasting the rest. Prevented via auxiliary load-balancing loss (Switch Transformer) or bias-based balancing (DeepSeek)."},
  {"front": "Why must all MoE experts be in GPU memory during inference?", "back": "The router selects experts dynamically per token, so any expert might be needed. Mixtral 8x7B needs ~93 GB for all 46.7B params even though only ~26 GB is active per token."},
  {"front": "What is the difference between total and active parameters in MoE?", "back": "Total params determine model capacity and memory requirements. Active params determine per-token compute. MoE lets you increase total without increasing active."},
  {"front": "How does DeepSeek&#39;s load balancing differ from auxiliary loss?", "back": "DeepSeek uses a learnable bias term in the router adjusted by expert utilization. This is simpler and more stable than tuning an auxiliary loss coefficient."},
  {"front": "Why does fine-grained MoE (256 experts) outperform coarse MoE (8 experts)?", "back": "More, smaller experts allow more flexible specialization and combinatorial routing options, improving quality per FLOP compared to fewer large experts."}
]'></div>

