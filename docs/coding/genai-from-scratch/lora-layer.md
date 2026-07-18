---
title: "LoRA Layer from Scratch"
tags:
  - genai
  - fine-tuning
  - "difficulty: medium"
last_reviewed: 2026-07
---

# LoRA Layer from Scratch

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Post-Training Pipeline](../../genai/post-training/post-training-pipeline.md)

## TL;DR

We implement LoRA (Low-Rank Adaptation) from scratch in PyTorch. The idea: instead of updating all of a large model's weights during fine-tuning (billions of numbers), freeze the original weights and train only two small "correction" matrices that sit alongside each layer. The corrections are much thinner than the full weight matrices — e.g., a 4096×4096 matrix is replaced by a 4096×8 matrix times an 8×4096 matrix. Training only those small matrices reduces the number of trainable parameters by 100–1000x, while the final adapted model behaves very similarly to one that was fully fine-tuned.

## Intuition

When fine-tuning a pre-trained model, the weight updates tend to lie in a low-dimensional subspace — you don't need to change all parameters. LoRA exploits this by learning the update as a product of two small matrices instead of a full-rank matrix. It's like learning a "summary" of the weight change.

!!! tip "Analogy"
    Imagine you want to adjust a 1000x1000 matrix (1M parameters). LoRA says: instead of changing all 1M entries, learn two thin matrices — a 1000x4 and a 4x1000 — whose product approximates the change. That's only 8K parameters, a 125x reduction.

## Architecture

```mermaid
flowchart LR
    Input["Input x"] --> Base["Base Weight W₀<br>(Frozen)"]
    Input --> LoRA["LoRA ΔW = BA<br>(Trainable)"]
    Base --> Sum["h = W₀x + BAx"]
    LoRA --> Sum
    Sum --> Output["Output h"]
    Note["r ≪ min(d, k)<br>100-1000x fewer params"] -.-> LoRA

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### The LoRA Decomposition

For a frozen pre-trained weight $W_0$ (a $d \times k$ matrix), the forward pass becomes:

$$h = W_0 x + \frac{\alpha}{r} \cdot BAx$$


where:

- $A \in \mathbb{R}^{r \times k}$ projects input to a low-rank space
- $B \in \mathbb{R}^{d \times r}$ projects back to the output space
- $\alpha$ is a scaling hyperparameter
- $r$ is the rank (typically 4-64)

???+ eli5 "🧸 Explain Like I'm 5"
    Fine-tuning normally means adjusting a gigantic weight matrix **W_0**, but LoRA leaves it frozen and adds a tiny trainable side path instead. The input first flows through **A**, which compresses it down to only **r** channels — like funneling water through a narrow pipe — and then **B** expands it back to the full output size. The side path's contribution is the product **BA**, scaled by **α / r** to keep its influence proportional. Because **B** starts at zero, the side path initially does nothing and the system behaves exactly like the original **W_0**. As training proceeds, the knobs turn and the side path gradually reshapes the output for the new task — all while storing just **r × (d + k)** parameters instead of a million.

### Initialization

- $A$: initialized with Kaiming uniform (or Gaussian)
- $B$: initialized to zero

This ensures the LoRA contribution starts at zero, so the model begins with the pre-trained behavior.

### Scaling

The factor $\alpha / r$ controls the magnitude of the LoRA update. Common practice: set $\alpha = r$ (so scaling = 1) or $\alpha = 2r$ (scaling = 2).

## Key Equations

**Forward pass:**

$$h = (W_0 + \frac{\alpha}{r} BA) x$$


**Parameter count:**

- Full fine-tuning: $d \times k$ parameters
- LoRA: $r \times (d + k)$ parameters
- Ratio: $\frac{r(d + k)}{dk} \approx \frac{2r}{\min(d, k)}$ when $d \approx k$

**Merge for inference:**

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA$$


???+ eli5 "🧸 Explain Like I'm 5"
    The forward pass **h = (W_0 + α/r · BA) x** means: take the original weight **W_0**, glue the tiny LoRA patch **α/r · BA** onto it, then multiply by the input **x**. During training the patch stays separate, so only the small **A** and **B** matrices update while **W_0** stays frozen. After training you can fold the patch permanently into **W_0** — the merged weight **W_merged** is one matrix as large as the original, so inference runs at full speed with no extra cost. The parameter count shows why this pays off: a full **d × k** matrix might hold 16 million parameters, but LoRA stores only **r × (d + k)** — about 65 thousand for rank 8, a 256× reduction — while most of the model stays frozen.

This adds zero inference latency — the LoRA matrices are folded into the base weights.

=== "Full Implementation"

    ```python
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math
    
    
    class LoRALinear(nn.Module):
        """
        LoRA wrapper around a frozen nn.Linear layer.
    
        Replaces the weight update ΔW with a low-rank decomposition BA,
        where B ∈ R^{out_features × r} and A ∈ R^{r × in_features}.
    
        During training: only A and B are updated.
        During inference: BA can be merged into the base weight (zero overhead).
        """
    
        def __init__(
            self,
            base_linear: nn.Linear,
            r: int = 8,
            alpha: float = 16.0,
            dropout: float = 0.0,
        ):
            """
            Args:
                base_linear: the frozen pre-trained linear layer
                r: rank of the LoRA decomposition
                alpha: scaling factor (alpha / r)
                dropout: dropout probability on LoRA input
            """
            super().__init__()
    
            self.base = base_linear
            self.r = r
            self.alpha = alpha
            self.scaling = alpha / r
    
            in_features = base_linear.in_features
            out_features = base_linear.out_features
    
            # Freeze base parameters
            self.base.weight.requires_grad = False
            if self.base.bias is not None:
                self.base.bias.requires_grad = False
    
            # LoRA matrices
            self.lora_A = nn.Parameter(torch.empty(r, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, r))
    
            # Initialize A with Kaiming uniform, B with zeros
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
    
            self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.merged = False
    
        def forward(self, x):
            """
            Forward pass: base output + scaled LoRA output.
    
            Args:
                x: (..., in_features)
    
            Returns:
                (..., out_features)
            """
            # Base forward pass (frozen weights)
            base_out = F.linear(x, self.base.weight, self.base.bias)
    
            if self.merged:
                # If merged, LoRA is already in base weights
                return base_out
    
            # LoRA forward: x -> dropout -> A -> B -> scale
            lora_out = self.dropout(x)
            lora_out = F.linear(lora_out, self.lora_A)  # (..., r)
            lora_out = F.linear(lora_out, self.lora_B)  # (..., out_features)
            lora_out = lora_out * self.scaling
    
            return base_out + lora_out
    
        def merge(self):
            """Merge LoRA weights into the base weight for zero-overhead inference."""
            if not self.merged:
                # W_merged = W_0 + (alpha/r) * B @ A
                delta_w = (self.lora_B @ self.lora_A) * self.scaling
                self.base.weight.data += delta_w
                self.merged = True
    
        def unmerge(self):
            """Unmerge LoRA weights from base (for continued training)."""
            if self.merged:
                delta_w = (self.lora_B @ self.lora_A) * self.scaling
                self.base.weight.data -= delta_w
                self.merged = False
    
    
    def apply_lora_to_model(
        model: nn.Module,
        target_modules: list = None,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> nn.Module:
        """
        Replace target linear layers with LoRA-wrapped versions.
    
        Args:
            model: the model to wrap
            target_modules: list of module names to wrap (e.g., ['q_proj', 'v_proj'])
            r: LoRA rank
            alpha: scaling factor
            dropout: dropout probability
    
        Returns:
            model with LoRA layers (modifies in-place)
        """
        if target_modules is None:
            target_modules = ['q_proj', 'v_proj']
    
        lora_layers = []
    
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                # Check if this module's name matches any target
                for target in target_modules:
                    if target in name:
                        # Replace with LoRA wrapper
                        parent_name = '.'.join(name.split('.')[:-1])
                        child_name = name.split('.')[-1]
                        parent = dict(model.named_modules())[parent_name] \
                            if parent_name else model
    
                        lora_layer = LoRALinear(
                            module, r=r, alpha=alpha, dropout=dropout
                        )
                        setattr(parent, child_name, lora_layer)
                        lora_layers.append(name)
                        break
    
        print(f"Applied LoRA to {len(lora_layers)} layers: {lora_layers}")
        return model
    
    
    def count_parameters(model: nn.Module) -> dict:
        """Count total, trainable, and frozen parameters."""
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = total - trainable
        return {
            'total': total,
            'trainable': trainable,
            'frozen': frozen,
            'trainable_pct': 100 * trainable / total if total > 0 else 0,
        }
    
    
    # --- Demo ---
    if __name__ == "__main__":
        # Create a simple model to demonstrate LoRA
        class SimpleTransformer(nn.Module):
            def __init__(self, d_model=256, n_heads=4, vocab_size=1000):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, d_model)
                self.q_proj = nn.Linear(d_model, d_model)
                self.k_proj = nn.Linear(d_model, d_model)
                self.v_proj = nn.Linear(d_model, d_model)
                self.out_proj = nn.Linear(d_model, d_model)
                self.ffn = nn.Sequential(
                    nn.Linear(d_model, d_model * 4),
                    nn.GELU(),
                    nn.Linear(d_model * 4, d_model),
                )
                self.head = nn.Linear(d_model, vocab_size)
    
            def forward(self, x):
                h = self.embedding(x)
                q = self.q_proj(h)
                k = self.k_proj(h)
                v = self.v_proj(h)
                # Simplified attention (just for demo)
                h = self.out_proj(v)
                h = self.ffn(h) + h
                return self.head(h)
    
        model = SimpleTransformer()
    
        print("=== Before LoRA ===")
        params_before = count_parameters(model)
        print(f"Total:     {params_before['total']:,}")
        print(f"Trainable: {params_before['trainable']:,}")
    
        # Apply LoRA to Q and V projections
        model = apply_lora_to_model(
            model,
            target_modules=['q_proj', 'v_proj'],
            r=8,
            alpha=16.0,
            dropout=0.1,
        )
    
        print("\n=== After LoRA ===")
        params_after = count_parameters(model)
        print(f"Total:     {params_after['total']:,}")
        print(f"Trainable: {params_after['trainable']:,}")
        print(f"Frozen:    {params_after['frozen']:,}")
        print(f"Trainable: {params_after['trainable_pct']:.2f}%")
    
        # Verify LoRA starts at zero
        print("\n=== LoRA Initialization Check ===")
        for name, module in model.named_modules():
            if isinstance(module, LoRALinear):
                delta_w = module.lora_B @ module.lora_A
                print(f"  {name}: ||BA|| = {delta_w.norm():.6f} (should be ~0)")
    
        # Test forward pass
        x = torch.randint(0, 1000, (2, 16))
        out = model(x)
        print(f"\nForward pass output shape: {out.shape}")
    
        # Test merge/unmerge
        print("\n=== Merge/Unmerge Test ===")
        out_before_merge = model(x).detach()
    
        for name, module in model.named_modules():
            if isinstance(module, LoRALinear):
                module.merge()
    
        out_after_merge = model(x).detach()
        merge_diff = (out_before_merge - out_after_merge).abs().max().item()
        print(f"Max diff after merge: {merge_diff:.2e} (should be ~0)")
    
        for name, module in model.named_modules():
            if isinstance(module, LoRALinear):
                module.unmerge()
    
        out_after_unmerge = model(x).detach()
        unmerge_diff = (out_before_merge - out_after_unmerge).abs().max().item()
        print(f"Max diff after unmerge: {unmerge_diff:.2e} (should be ~0)")
    
        # Training simulation
        print("\n=== Training Simulation (3 steps) ===")
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=1e-3,
        )
    
        for step in range(3):
            x = torch.randint(0, 1000, (4, 16))
            target = torch.randint(0, 1000, (4, 16))
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, 1000), target.view(-1))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            print(f"  Step {step + 1}: loss = {loss.item():.4f}")
    
    ```

=== "Step-by-Step"

    ### 1. Freezing Base Weights

    The base linear layer's weights are frozen (`requires_grad = False`). This means the optimizer only sees the LoRA parameters during training. The pre-trained knowledge is preserved exactly.

    ### 2. Low-Rank Decomposition

    Instead of learning $\Delta W \in \mathbb{R}^{d \times k}$, we learn $A \in \mathbb{R}^{r \times k}$ and $B \in \mathbb{R}^{d \times r}$. The product $BA$ has the same shape as $\Delta W$ but only $r(d + k)$ free parameters.

    ### 3. Zero Initialization

    $B$ is initialized to zero, so $BA = 0$ at the start. The model begins with exactly the pre-trained behavior. This is critical — random initialization of both A and B would disrupt the pre-trained weights.

    ```python
        def __init__(
            self,
            base_linear: nn.Linear,
            r: int = 8,
            alpha: float = 16.0,
            dropout: float = 0.0,
        ):
            """
            Args:
                base_linear: the frozen pre-trained linear layer
                r: rank of the LoRA decomposition
                alpha: scaling factor (alpha / r)
                dropout: dropout probability on LoRA input
            """
            super().__init__()
            self.base = base_linear
            self.r = r
            self.alpha = alpha
            self.scaling = alpha / r
            in_features = base_linear.in_features
            out_features = base_linear.out_features
            # Freeze base parameters
            self.base.weight.requires_grad = False
            if self.base.bias is not None:
                self.base.bias.requires_grad = False
            # LoRA matrices
            self.lora_A = nn.Parameter(torch.empty(r, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, r))
            # Initialize A with Kaiming uniform, B with zeros
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            self.merged = False
    ```

    ### 4. Scaling Factor

    The $\alpha / r$ scaling controls how large the LoRA update can be. With $\alpha = r$, the scaling is 1. With $\alpha = 2r$, the update is amplified by 2x. Higher $\alpha$ means the LoRA has more influence.

    ### 5. Merge for Inference

    After training, $BA$ can be added directly to $W_0$:

    $$W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA$$

    ???+ eli5 "🧸 Explain Like I'm 5"
        After training, the LoRA update BA is permanently folded into the frozen weight W_0, scaled by α/r. Once merged, inference is identical to the original model — no extra matrix multiplications, no extra memory for A and B, zero overhead. The merge is irreversible but trivially cheap (one matrix addition). This is why LoRA dominates fine-tuning for deployment: you train with tiny adapters that add almost no compute, then merge once, and serve the merged model at full speed as if you had fine-tuned the whole thing.

    This eliminates any extra computation during inference — the model runs at the same speed as the original.

    ```python
        def merge(self):
            """Merge LoRA weights into the base weight for zero-overhead inference."""
            if not self.merged:
                # W_merged = W_0 + (alpha/r) * B @ A
                delta_w = (self.lora_B @ self.lora_A) * self.scaling
                self.base.weight.data += delta_w
                self.merged = True
    ```



## Parameter Efficiency

| Setting | Rank $r$ | Parameters per layer | vs. Full |
|---------|----------|---------------------|----------|
| Full FT | — | $d \times k$ | 100% |
| LoRA-4 | 4 | $4(d + k)$ | ~0.3% |
| LoRA-8 | 8 | $8(d + k)$ | ~0.6% |
| LoRA-16 | 16 | $16(d + k)$ | ~1.2% |
| LoRA-64 | 64 | $64(d + k)$ | ~5% |

For $d = k = 4096$: Full = 16.8M, LoRA-8 = 65K (256x reduction).

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - LoRA assumes weight updates during fine-tuning are low-rank
    - B is zero-initialized so the model starts at pre-trained behavior
    - Merge for zero inference overhead — this is a key advantage over adapters
    - Usually applied to Q and V projections (sometimes all linear layers)
    - Rank 8-16 is often sufficient; higher ranks give diminishing returns
    - QLoRA combines LoRA with 4-bit quantization for even more efficiency

**Common question phrasings:**

- "Explain LoRA and why it works."
- "How does LoRA differ from full fine-tuning?"
- "Where in the model would you apply LoRA and why?"

## Common Follow-Up Questions

- **Q: Why Q and V projections specifically?**
  A: The original paper found that applying LoRA to both Q and V gave the best results. Q controls "what to attend to" and V controls "what information is retrieved" — adapting both captures most task-specific behavior. Some practitioners now apply it to all linear layers.

- **Q: What rank should I use?**
  A: Start with r=8. For simple tasks (classification), r=4 may suffice. For complex tasks (instruction following), r=16-64. Going beyond 64 rarely helps and approaches full fine-tuning cost.

- **Q: What about QLoRA?**
  A: QLoRA quantizes the base model to 4-bit (NF4) and applies LoRA on top. This reduces memory by ~4x while maintaining quality. The base weights are frozen anyway, so quantization doesn't hurt training.

## Common Mistakes & Bugs

!!! warning "Watch Out"
    - **Not freezing base weights**: If the base weights are trainable, LoRA has no efficiency benefit — you're just adding parameters. Always verify `requires_grad = False` on the base.
    - **Random init of both A and B**: If both A and B are random, the initial output is $W_0 x + \text{random noise}$. B must be zero so the LoRA contribution starts at zero.
    - **Wrong scaling**: Forgetting $\alpha / r$ or setting it incorrectly can cause training instability. Common: $\alpha = 1$ with $r = 16$ gives scaling 0.0625, making updates too small.
    - **Merging during training**: Merging is for inference only. If you merge mid-training and continue training, the base weights are permanently altered and you can't unmerge cleanly.
    - **Applying to the wrong layers**: LoRA on the output projection or FFN alone is less effective than on Q and V. The original paper's ablations show Q+V is the sweet spot.
    - **Not handling bias correctly**: The base bias is also frozen. If you need task-specific bias, add a separate learnable bias term.

## Connections

- **Prerequisite:** [Attention Mechanism](../../coding/implement-from-scratch/attention-mechanism.md) — LoRA wraps the linear projections inside attention
- **Related:** [RoPE Encoding](rope-encoding.md) — RoPE-aware LoRA must not interfere with position encoding
- **Next:** [Vector Search](vector-search.md) — LoRA adapters can be stored and retrieved efficiently

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is matrix B initialized to zeros in LoRA, while matrix A uses Kaiming uniform initialization?", "options": ["To reduce memory usage during initialization", "To ensure the LoRA contribution starts at zero so the model begins with pre-trained behavior", "To make the gradient computation simpler during backpropagation", "To ensure both matrices have the same norm at the start"], "correct": 1, "explanation": "If both A and B were randomly initialized, the initial output would be W₀x + random noise, disrupting pre-trained weights. Zero-initializing B ensures BA = 0 at the start, so the model behaves exactly like the original pre-trained model."}, {"question": "What is the parameter count reduction ratio of LoRA compared to full fine-tuning for a layer with dimensions d × k?", "options": ["LoRA uses r × d parameters, saving a factor of k/r", "LoRA uses r × (d + k) parameters, giving approximately 2r/min(d,k) ratio", "LoRA uses d × k / r parameters, saving a factor of r", "LoRA uses r² parameters regardless of d and k"], "correct": 1, "explanation": "Full fine-tuning requires d × k parameters. LoRA decomposes the update into A (r × k) and B (d × r), totaling r(d + k) parameters. The ratio r(d + k)/(dk) ≈ 2r/min(d, k) when d ≈ k, yielding 100-1000x reduction for typical ranks."}, {"question": "Why can LoRA adapters be merged into base weights for inference with zero overhead?", "options": ["The LoRA matrices are deleted after training", "The merged weight W₀ + (α/r)BA is a single matrix multiplication, identical in cost to the original model", "The base weights are quantized after merging", "The LoRA rank is automatically set to 0 during inference"], "correct": 1, "explanation": "After merging, W_merged = W₀ + (α/r)BA is a single weight matrix of the same shape as the original. The forward pass uses this merged weight directly, so there is no additional computation compared to the base model."}, {"question": "Which linear layers in a transformer does the original LoRA paper recommend applying LoRA to for best results?", "options": ["Only the output projection and FFN layers", "Both Q and V projections in the attention mechanism", "All linear layers in the model equally", "Only the embedding layer and final classification head"], "correct": 1, "explanation": "The original paper&#39;s ablations show that applying LoRA to both Q and V projections gives the best results. Q controls what to attend to and V controls what information is retrieved — adapting both captures most task-specific behavior."}, {"question": "What does the scaling factor α/r control in LoRA, and what happens when α = r?", "options": ["It controls the learning rate of matrix A; when α = r, learning rate is doubled", "It controls the magnitude of the LoRA update; when α = r, the scaling is 1 so the update is used as-is", "It controls the rank of the decomposition; when α = r, the rank doubles", "It controls dropout probability; when α = r, dropout is disabled"], "correct": 1, "explanation": "The scaling factor α/r multiplies the LoRA output BAx to control how much influence the adaptation has. When α = r, the scaling equals 1, meaning the LoRA update is applied at its natural magnitude. Setting α = 2r amplifies the update by 2x."}]'></div>

## Try It Yourself

<div class="playground" data-code="import numpy as np

class LoRALayer:
    def __init__(self, d_in, d_out, rank=4, alpha=1.0):
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # Initialize A with Kaiming uniform
        self.A = np.random.randn(rank, d_in) * np.sqrt(2.0 / d_in)
        
        # Initialize B to zero (so LoRA contribution starts at zero)
        self.B = np.zeros((d_out, rank))
    
    def forward(self, x):
        # LoRA path: x -> A -> B -> output
        # x shape: (batch, d_in)
        # A shape: (rank, d_in)
        # B shape: (d_out, rank)
        
        h = x @ self.A.T  # (batch, rank)
        delta = h @ self.B.T  # (batch, d_out)
        
        return delta * self.scaling
    
    def merge_weight(self, W_base):
        \"\"\"Merge LoRA into base weight for inference.\"\"\"
        delta_W = self.B @ self.A * self.scaling
        return W_base + delta_W

# Example
np.random.seed(42)
batch_size = 4
d_in = 16
d_out = 16
rank = 4

# Create LoRA layer
lora = LoRALayer(d_in, d_out, rank=rank, alpha=2.0)

# Random input
x = np.random.randn(batch_size, d_in)

# Forward pass
delta = lora.forward(x)

print('LoRA Layer Example')
print(f'  Input shape: {x.shape}')
print(f'  Output shape: {delta.shape}')
print(f'  Rank: {rank}')
print(f'  Scaling (alpha/r): {lora.scaling:.2f}')
print(f'  A shape: {lora.A.shape}')
print(f'  B shape: {lora.B.shape}')
print(f'  LoRA params: {lora.A.size + lora.B.size}')
print(f'  Full matrix params: {d_in * d_out}')
print(f'  Reduction: {d_in * d_out / (lora.A.size + lora.B.size):.1f}x')
print()
print(f'  Output sample (first 2): {np.round(delta[:2, :4], 3)}')
print()
print('Key insight: B starts at zero, so LoRA contribution starts at zero.')
print('During training, B learns non-zero values to adapt the model.')
"></div>

<div class="flashcard-deck" data-deck-id="lora-layer" data-cards='[{"front": "Why is matrix B initialized to zeros while A uses Kaiming uniform in LoRA?", "back": "To ensure the LoRA contribution starts at zero (BA = 0), so the model begins with exactly the pre-trained behavior without disruption."}, {"front": "What is the parameter count reduction ratio of LoRA compared to full fine-tuning?", "back": "LoRA uses r * (d + k) parameters vs d * k for full fine-tuning. The ratio is approximately 2r/min(d,k), yielding 100-1000x reduction for typical ranks."}, {"front": "Why can LoRA adapters be merged into base weights for zero inference overhead?", "back": "The merged weight W_merged = W_0 + (alpha/r)*BA is a single matrix of the same shape. Forward pass uses this directly with no extra computation."}, {"front": "Which linear projections are LoRA typically applied to in transformers?", "back": "The Q and V projections. Q controls what to attend to, V controls what information is retrieved. Adapting both captures most task-specific behavior."}, {"front": "What rank r is typically sufficient for LoRA?", "back": "Start with r=8. For simple tasks r=4 may suffice. For complex tasks r=16-64. Going beyond 64 rarely helps and approaches full fine-tuning cost."}, {"front": "What is QLoRA?", "back": "QLoRA quantizes the base model to 4-bit (NF4) and applies LoRA on top. This reduces memory by ~4x while maintaining quality."}, {"front": "What happens if you forget the scaling factor alpha/r in LoRA?", "back": "Training can become unstable. Too small scaling (e.g., alpha=1, r=16 gives 0.0625) makes updates too small. Too large can overshoot."}]'></div>

