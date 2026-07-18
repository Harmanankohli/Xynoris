---
title: LoRA & PEFT Methods
tags:
  - fine-tuning
  - peft
  - "difficulty: advanced"
  - "company: microsoft"
  - "company: meta"
  - "company: google"
last_reviewed: 2026-07
---

# LoRA & PEFT Methods

Parameter-efficient fine-tuning techniques that adapt large models by updating a tiny fraction of their weights, making it practical to fine-tune billion-parameter models on consumer GPUs.

## PEFT Methods

```mermaid
flowchart LR
    FT["Full Fine-Tune"] --> Cost["Expensive<br/>All params"]
    PEFT["Parameter Efficient"] --> LoRA["LoRA<br/>Low-rank adapters"]
    PEFT --> Prompt["Prompt Tuning<br/>Soft prompts"]
    PEFT --> Adapter["Adapter Layers<br/>Bottleneck"]
    LoRA --> Efficient["10,000x fewer params"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

**LoRA (Low-Rank Adaptation)** is the most popular technique for cheaply fine-tuning large language models. The idea: instead of updating all billions of weights in the model (expensive), freeze the original model and add tiny "correction" matrices alongside each layer. The correction matrices are much smaller than the original weights — say, two small matrices that together represent a thin slice of the possible adjustments. Training only updates these small additions, which reduces the number of trainable parameters by 100–1000x. The trained corrections can then be saved and swapped in/out for different tasks without needing to store multiple full model copies. **QLoRA** is the memory-efficient version: compress the base model to 4-bit and run LoRA on top, enabling fine-tuning of 70B+ models on a single consumer GPU.

## Intuition

Imagine a 7-billion parameter model as a massive orchestra. Full fine-tuning asks every musician to relearn their part for a new symphony. LoRA says: the orchestra already plays well; just add a small correction overlay. Instead of rewriting the full sheet music, you write a thin layer of annotations on top — "play this note a bit louder here, slow down slightly there." Those annotations are the low-rank matrices.

The mathematical intuition: when fine-tuning a pre-trained model, the weight updates $\Delta W$ tend to have low intrinsic rank. The model doesn't need to change everything — it needs to make a small, structured adjustment. LoRA explicitly encodes this assumption by constraining $\Delta W$ to be rank $r$, which is a bottleneck that forces the update to be compact and efficient.

## How It Works

### LoRA Core Mechanism

For a pre-trained weight matrix $W_0$ (d rows × k columns), LoRA modifies the forward pass:

$$h = W_0 x + \frac{\alpha}{r} BAx$$

???+ eli5 "🧸 Explain Like I'm 5"
    Think of W₀ as a road that was already perfectly built — you're not allowed to repave it.
    Instead you build a tiny side road: A squeezes the input from d dimensions down to r (a very
    small number like 8), then B expands it back to d. That side road only has r×(d+k) bricks
    instead of d×k, so it's much cheaper to build. The scaling factor α/r controls the volume
    knob on the side road — it whispers a small correction on top of the main road's output.
    Because B starts as all zeros, the side road contributes nothing at first, so training starts
    exactly where the pre-trained model left off.

where:
- $W_0$ is frozen (pre-trained weights)
- $B$ ($d \times r$) and $A$ ($r \times k$) are trainable
- $r$ is the rank (hyperparameter, typically 4–64)
- $\alpha$ is a scaling factor (often set to $r$ or $2r$)
- $\frac{\alpha}{r}$ controls the magnitude of the adaptation

**Initialization:** $A$ is initialized with a random Gaussian, $B$ is initialized to zero. This ensures $\Delta W = BA = 0$ at the start, so the model begins with the pre-trained behavior exactly.

### Parameter Count Calculation

This is a critical interview topic. For a single weight matrix $W$ with $d$ rows and $k$ columns (so $d \times k$ parameters total):

**Full fine-tuning parameters:** $d \times k$

**LoRA parameters:** $d \times r + r \times k = r(d + k)$

**Compression ratio:**

$$\text{ratio} = \frac{r(d + k)}{d \times k} = \frac{r}{d} + \frac{r}{k}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The compression ratio answers: what fraction of the original parameters does LoRA use?
    The full matrix has d×k numbers. LoRA uses r×(d+k): r rows for the A matrix plus r rows
    for the B matrix. Dividing gives r/d + r/k — when d and k are both 4096 and r is 16,
    that's 16/4096 + 16/4096 = 0.78%, meaning LoRA stores less than 1% of the original weights.
    The table below shows how dramatically savings scale with rank choice.

**Concrete example — LLaMA-7B attention ($d = k = 4096$):**

| Rank $r$ | LoRA Params | Full Params | Savings |
|---|---|---|---|
| 4 | $4 \times (4096 + 4096) = 32{,}768$ | $16{,}777{,}216$ | $512\times$ |
| 8 | $65{,}536$ | $16{,}777{,}216$ | $256\times$ |
| 16 | $131{,}072$ | $16{,}777{,}216$ | $128\times$ |
| 64 | $524{,}288$ | $16{,}777{,}216$ | $32\times$ |

**Full model LoRA for LLaMA-7B (rank 16, applied to Q, K, V, O projections in all 32 layers):**

- Per-layer: $4 \times 16 \times (4096 + 4096) = 524{,}288$ parameters
- Total: $32 \times 524{,}288 = 16{,}777{,}216$ parameters
- Percentage of 7B: $\approx 0.24\%$
- Storage: $\approx 32\text{MB}$ in FP16 vs. $14\text{GB}$ for full model

### Where to Apply LoRA

Typically applied to the attention projection matrices ($W_Q, W_K, W_V, W_O$) and sometimes the FFN layers ($W_{\text{up}}, W_{\text{down}}, W_{\text{gate}}$). Research shows that applying LoRA to all linear layers (not just attention) often yields the best results.

### Rank Selection Guidance

**Low rank ($r = 4$–$8$):** Best for simple tasks (sentiment analysis, classification) or when data is limited ($< 5\text{K}$ examples). Minimal storage overhead.

**Medium rank ($r = 16$–$32$):** Good default for most tasks. Balances capacity and efficiency. Works well with $5\text{K}$–$50\text{K}$ training examples.

**High rank ($r = 64$–$256$):** For complex tasks (instruction tuning, code generation) with abundant data ($> 50\text{K}$ examples). Approaches full fine-tuning performance but with diminishing returns.

**Empirical rule of thumb:** Start with $r = 16$. If validation performance plateaus well below full fine-tuning, increase $r$. If performance is close to full fine-tuning, you can try decreasing $r$ to save resources.

**The $\alpha / r$ ratio matters:** Setting $\alpha = r$ means the LoRA update is unscaled. Setting $\alpha = 2r$ doubles the effective learning rate for the LoRA parameters. Common practice: fix $\alpha$ (e.g., $\alpha = 16$) and vary $r$, which automatically controls the learning rate scaling.

### QLoRA — Quantized LoRA

QLoRA combines 4-bit quantization of the base model with LoRA adapters, enabling fine-tuning of 65B models on a single 48GB GPU:

1. Quantize the pre-trained model to 4-bit NormalFloat (NF4)
2. Apply LoRA adapters in higher precision (BF16/FP16)
3. Use double quantization (quantize the quantization constants) for additional savings
4. Use paged optimizers to handle memory spikes

**Memory comparison for LLaMA-65B:**

| Method | GPU Memory | Performance |
|---|---|---|
| Full fine-tuning (FP16) | $\approx 780\text{GB}$ | Baseline |
| LoRA (FP16 base) | $\approx 130\text{GB}$ | $97\%$ |
| QLoRA (4-bit base) | $\approx 48\text{GB}$ | $96\%$ |

### Other PEFT Methods

**Prefix Tuning:** Prepend learnable continuous vectors to the key and value sequences at each layer. Adds no parameters to the model itself — the "prefix" is the learned representation.

$$\text{head}_i = \text{Attention}([P_K; K], [P_V; V], Q)$$


where $P_K, P_V$ are learned prefix matrices with $l$ rows and $d$ columns — one row per prefix token, one column per model dimension.

**Prompt Tuning:** Learn a small set of continuous prompt embeddings prepended to the input. Even simpler than prefix tuning — only affects the input layer.

$$\text{input} = [P_1, P_2, \dots, P_m, x_1, x_2, \dots, x_n]$$


where each $P_i$ is a learned soft prompt vector of dimension $d$ (same width as the model's token embeddings).

**Adapters:** Insert small bottleneck layers between transformer layers:

$$\text{Adapter}(x) = x + f(xW_{\text{down}})W_{\text{up}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    All three methods add a tiny learnable piece without touching the original weights.
    Prefix tuning prepends extra "virtual tokens" [P_K; K] and [P_V; V] to the key and value
    streams inside attention — the model can attend to these learned positions as if they were
    extra context. Prompt tuning is even simpler: it glues a few learnable word-shaped vectors
    [P₁…Pₘ] in front of the real input tokens x₁…xₙ at the very first layer only.
    Adapters are small hourglass layers squeezed between transformer layers: W_down compresses x
    from d dimensions down to tiny r, f applies a nonlinearity, W_up expands back to d, and the
    result is added back to x (the +x is a residual so nothing is lost). All three approaches
    are orders of magnitude cheaper than full fine-tuning.

where $W_{\text{down}}$ ($d \times r$) compresses to the bottleneck, $W_{\text{up}}$ ($r \times d$) expands back, and $f$ is a nonlinearity.

## Key Equations

### LoRA Forward Pass

This modified forward pass adds a low-rank adaptation term to the frozen pre-trained weights, enabling fine-tuning with minimal parameters.

$$h = W_0 x + \frac{\alpha}{r} BAx$$


The training only updates $A$ and $B$, not $W_0$ — at inference, the matrices can be merged back into $W_0$ for zero additional compute overhead.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that the output **h** comes from two paths added together: a frozen highway and a tiny detour. The frozen path **W₀x** is the original pre-trained computation — **W₀** is never touched during training, and it handles the input **x** just as it always did. The adaptation path **(α/r)BAx** is the new learnable detour: matrix **A** first squeezes **x** from its original dimension down to a tiny bottleneck of size **r**, then matrix **B** expands it back out. Multiplying by the scaling factor **α/r** controls how loud the detour's voice is — a small **α/r** means the detour whispers corrections rather than shouting them. **B** starts as all zeros, so at the beginning the detour contributes nothing and the model behaves identically to the pre-trained version. At deployment, you can fold **(α/r)BA** directly into **W₀**, so inference costs nothing extra.

- $W_0$ ($d \times k$): frozen pre-trained weights — never updated during fine-tuning
- $B$ ($d \times r$), $A$ ($r \times k$): the two small trainable LoRA matrices — together they represent the update
- $\alpha$: scaling hyperparameter
- $r$: rank (bottleneck dimension)

### LoRA Parameter Count

For a target module with a $d \times k$ weight matrix, LoRA adds only the parameters of the two small matrices $A$ and $B$:

$$P_{\text{LoRA}} = r \cdot (d + k)$$


For a full model with $L$ layers, each having $n_{\text{target}}$ target modules of dimension $d$:

$$P_{\text{total LoRA}} = L \cdot n_{\text{target}} \cdot r \cdot 2d$$


The savings are dramatic — for a $4096 \times 4096$ matrix with rank 16, LoRA uses only $131,072$ parameters versus the original $16.8$ million, a $128$x reduction.

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that you can rebuild a huge table cheaply from a short list of shared building blocks. A full weight matrix would need every combination of **d** inputs and **k** outputs — that's **d × k** numbers. LoRA instead uses only **r** "themes" (with **r** tiny, like 16): matrix **A** maps each input to those themes and **B** maps each theme back to an output, so the total count is **r × (d + k)**. With **d = k = 4096** and **r = 16** that drops from 16.8 million numbers to 131 thousand — a 128× squeeze. The bigger the model, the bigger this saving, which is exactly why LoRA makes billion-parameter fine-tuning practical.

### Rank Selection Heuristic

This formula suggests that the minimum viable rank depends on task complexity, model dimensionality, and available compute.

$$r_{\text{min}} = \frac{\text{task complexity} \times d}{\text{available compute}}$$


In practice, this is rarely computed analytically — practitioners sweep $r \in \{4, 8, 16, 32, 64\}$ and pick the smallest rank where validation loss is within 1% of full fine-tuning. Use the empirical approach: sweep $r \in \{4, 8, 16, 32, 64\}$ and pick the smallest $r$ where validation loss is within 1% of full fine-tuning.

### QLoRA Memory Formula

This formula estimates the GPU memory required for QLoRA, combining the quantized base model with the higher-precision LoRA adapters.

For a $\Phi$-parameter model:

$$\text{Memory}_{\text{QLoRA}} \approx \frac{\Phi}{2} + P_{\text{LoRA}} \times 2 + \text{optimizer states}$$


The $\frac{\Phi}{2}$ term is the 4-bit quantized base (4 bits per parameter $\approx 0.5$ bytes), which is what enables fine-tuning a 65B model on a single 48GB GPU. The $P_{\text{LoRA}} \times 2$ term is the LoRA weights in FP16. Optimizer states (Adam) require $\approx 8$ bytes per trainable parameter.

???+ eli5 "🧸 Explain Like I'm 5"
    The core goal is simple: shrink a 65B model until it fits on a single 48 GB GPU. The base model is the heavy item — in full precision it would need about 130 GB — but QLoRA shrinks it to 4-bit, which costs only about **Φ/2** bytes, roughly 32 GB. On top of that sit the LoRA stickers in higher precision (**P_LoRA × 2** bytes), and the optimizer keeps a small notebook of gradients (**≈ 8 bytes per trainable parameter**). Add those three pieces together and the whole kit lands inside 48 GB — the very card that couldn't even hold the uncompressed model. That is why QLoRA opens billion-parameter fine-tuning to consumer hardware.

## Code Implementation

### LoRA from Scratch (PyTorch)

```python
import torch
import torch.nn as nn
import math

class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear with LoRA adaptation."""

    def __init__(self, in_features, out_features, r=16, alpha=16):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.linear.weight.requires_grad = False  # Freeze pre-trained weights

        self.lora_A = nn.Parameter(torch.randn(r, in_features) * (1 / math.sqrt(r)))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.scaling = alpha / r

    def forward(self, x):
        # Pre-trained output + LoRA adaptation
        base_out = self.linear(x)
        lora_out = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return base_out + lora_out

    def merge_weights(self):
        """Merge LoRA weights into base for inference (no overhead)."""
        self.linear.weight.data += (self.lora_B @ self.lora_A) * self.scaling


def apply_lora_to_model(model, r=16, alpha=16, target_modules=["q_proj", "v_proj"]):
    """Replace target linear layers with LoRA layers."""
    for name, module in model.named_modules():
        if any(t in name for t in target_modules):
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent = dict(model.named_modules())[parent_name]

            lora_layer = LoRALinear(
                module.in_features, module.out_features, r=r, alpha=alpha
            )
            lora_layer.linear.weight = module.weight  # Share pre-trained weights
            setattr(parent, child_name, lora_layer)
    return model
```

### Parameter Count Calculator

```python
def count_lora_params(model):
    """Count LoRA vs total parameters."""
    lora_params = 0
    frozen_params = 0
    total_params = 0

    for name, param in model.named_parameters():
        total_params += param.numel()
        if "lora_" in name:
            lora_params += param.numel()
        elif not param.requires_grad:
            frozen_params += param.numel()

    print(f"LoRA trainable:   {lora_params:>12,} ({100*lora_params/total_params:.4f}%)")
    print(f"Frozen:           {frozen_params:>12,} ({100*frozen_params/total_params:.2f}%)")
    print(f"Total:            {total_params:>12,}")
    return lora_params

# Example: LLaMA-7B with r=16 on Q, K, V, O
# 32 layers × 4 modules × 16 × (4096 + 4096) = 16,777,216
# 16,777,216 / 6,738,415,616 ≈ 0.25%
```

### Using HuggingFace PEFT Library

```python
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                          # Rank
    lora_alpha=32,                 # Scaling factor (alpha/r = 2x)
    lora_dropout=0.05,             # Dropout on LoRA layers
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],  # All linear layers
    bias="none",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Output: trainable params: 41,943,040 || all params: 6,779,559,936 || trainable%: 0.6187
```

## Interview Angle

**What interviewers ask:**
- "Explain how LoRA works and why it's effective." — They want to hear about the low-rank hypothesis, the $BA$ decomposition, and the zero-initialization of $B$.
- "How many parameters does LoRA add for a given model?" — Walk through the calculation: $r(d+k)$ per module, multiplied by the number of target modules and layers.
- "How do you choose the rank $r$?" — Start with 16, sweep if needed. Smaller $r$ for simpler tasks, larger $r$ for complex tasks. The $\alpha/r$ ratio acts as an effective learning rate multiplier.
- "What is QLoRA and why does it matter?" — 4-bit quantized base + LoRA adapters. Enables fine-tuning 65B models on a single GPU. Key innovations: NF4 quantization, double quantization, paged optimizers.
- "Can you merge LoRA weights back into the base model?" — Yes. $W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA$. This adds zero inference overhead — the merged model has the same architecture and parameter count as the original.

**What they look for:**
- Understanding that LoRA exploits low intrinsic dimensionality of weight updates
- Ability to do parameter count calculations on the whiteboard
- Practical knowledge of rank selection and which modules to target
- Awareness of the inference-time advantage (merge and deploy)

## Common Follow-Up Questions

1. **Why does LoRA work as well as full fine-tuning?**

   The weight updates during fine-tuning have low intrinsic rank. The model doesn't need to change everything; it needs a structured, low-dimensional adjustment. LoRA makes this explicit.
2. **What is the difference between LoRA and adapters?**

   Adapters insert new sequential bottleneck layers, adding inference latency. LoRA modifies existing layers in parallel, adding no latency after weight merging.
3. **Can you use multiple LoRA adapters?**

   Yes. You can train separate LoRA adapters for different tasks and hot-swap them at inference time, keeping one base model. This is LoRA's key advantage over full fine-tuning for multi-task serving.
4. **What happens if you set the rank too low?**

   The model lacks capacity to learn the task. You'll see training loss plateau above the full fine-tuning baseline. Increase $r$ until performance matches full fine-tuning.
5. **How does LoRA interact with quantization?**

   QLoRA quantizes the base model to 4-bit while keeping LoRA weights in higher precision. The quantized base is dequantized for the forward pass, gradients only flow through LoRA.
6. **Should you apply LoRA to the embedding layer?**

   Generally no. Embedding layers are large but have a different structure. Some practitioners add a separate trainable embedding for new tokens instead.

## Common Mistakes & Misconceptions

- **Forgetting to freeze the base model.** If `requires_grad` is not set to `False` on the pre-trained weights, you're doing full fine-tuning with extra parameters — completely defeating the purpose.
- **Not merging weights before inference.** Running inference with separate LoRA branches adds unnecessary computation. Always merge ($W_0 + \frac{\alpha}{r}BA$) for production deployment.
- **Using the same rank for all tasks.** Simple tasks (binary classification) need lower rank than complex tasks (instruction following). Tuning $r$ is a key hyperparameter, not a fixed constant.
- **Confusing $\alpha$ and $r$.** $\alpha$ is a scaling factor, not the rank. The effective scaling is $\alpha/r$. Setting $\alpha = 16, r = 8$ is different from $\alpha = 8, r = 8$.
- **Applying LoRA only to Q and V projections.** Early papers suggested Q and V only, but recent results show applying to all linear layers (including FFN) is consistently better.
- **Thinking LoRA eliminates the need for a good base model.** LoRA adapts the model; it cannot fix fundamental deficiencies in the pre-trained representations. Garbage in, garbage out.

## Connections

- **[Full Fine-Tuning](full-fine-tuning.md)** — The baseline that LoRA aims to match. Understand full fine-tuning first.
- **[Instruction Tuning](instruction-tuning.md)** — A primary use case for LoRA, adapting models to follow instructions.
- **[RLHF & DPO](rlhf-dpo.md)** — LoRA is commonly used for the RLHF/DPO alignment stage.
- **[Transformers](../../deep-learning/architectures/transformers.md)** — LoRA targets the linear projections inside transformer attention and FFN blocks.
- **[Mixed Precision Training](../../deep-learning/training-practices/mixed-precision.md)** — QLoRA extends mixed precision ideas to extreme quantization.

## References

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Hu et al., 2021
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) — Dettmers et al., 2023
- [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691) — Lester et al., 2021
- [Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.15647) — Lialin et al., 2023

## Knowledge Check

<div class="quiz" data-questions='[{"question": "In LoRA, why is matrix B initialized to zero while matrix A is initialized randomly?", "options": ["To reduce memory usage during initialization", "To ensure the LoRA adaptation starts at zero (BA=0), so the model begins with exact pre-trained behavior", "To make the training converge faster by starting with a sparse update", "To prevent gradient vanishing in the low-rank matrices"], "correct": 1, "explanation": "Initializing B to zero ensures that the LoRA update BA equals zero at the start of training. This means the model&#39;s initial behavior is exactly the pre-trained model, and training gradually learns the adaptation. This zero-initialization is critical for stable fine-tuning."}, {"question": "For a weight matrix W of size d x k with LoRA rank r, how many trainable parameters does LoRA add?", "options": ["d x k", "r x (d + k)", "2 x r x d x k", "r x d x k"], "correct": 1, "explanation": "LoRA decomposes the weight update into two matrices: A of size r x k and B of size d x r. The total trainable parameters are r*k + d*r = r*(d + k). For d=k=4096 and r=16, this gives 131,072 parameters vs 16,777,216 for the full matrix — a 128x reduction."}, {"question": "What is the key advantage of QLoRA over standard LoRA?", "options": ["QLoRA achieves higher accuracy than LoRA by using better initialization", "QLoRA quantizes the base model to 4-bit, enabling fine-tuning of 65B models on a single 48GB GPU while keeping LoRA weights in higher precision", "QLoRA eliminates the need for gradient computation during training", "QLoRA applies LoRA to all layers simultaneously rather than selected layers"], "correct": 1, "explanation": "QLoRA combines 4-bit NormalFloat (NF4) quantization of the frozen base model with LoRA adapters in BF16/FP16. This dramatically reduces memory: a 65B model that requires ~780GB for full fine-tuning can be fine-tuned in ~48GB. Key innovations include NF4 quantization, double quantization, and paged optimizers."}, {"question": "Why is it important to merge LoRA weights into the base model before production inference?", "options": ["Merging is required to enable gradient computation during inference", "Running inference with separate LoRA branches adds unnecessary computation; merging W_merged = W_0 + (alpha/r)BA eliminates this overhead with zero additional latency", "Merging improves model accuracy by averaging the weights", "The base model cannot run without merged LoRA weights"], "correct": 1, "explanation": "After training, LoRA weights can be merged into the base weights: W_merged = W_0 + (alpha/r)*B*A. This produces a single weight matrix identical in structure to the original model, adding zero inference overhead. Running with separate LoRA branches would require computing both paths and summing, which is wasteful."}, {"question": "How does the alpha/r ratio in LoRA affect training?", "options": ["It controls the dropout rate on LoRA layers", "It acts as an effective learning rate multiplier for the LoRA parameters — setting alpha=2r doubles the effective learning rate", "It determines the number of target modules to apply LoRA to", "It sets the batch size for LoRA-specific training steps"], "correct": 1, "explanation": "The LoRA forward pass includes a scaling factor alpha/r multiplied with the BA output. Setting alpha=r means no additional scaling; alpha=2r doubles the LoRA contribution. Common practice is to fix alpha (e.g., 16) and vary r, which automatically controls the learning rate scaling for different rank choices."}]'></div>

<div class="flashcard-deck" data-deck-id="lora-peft" data-cards='[
  {"front": "In LoRA, why is matrix B initialized to zero while A is initialized randomly?", "back": "Initializing B to zero ensures the LoRA update BA = 0 at the start, so the model begins with exact pre-trained behavior. Training gradually learns the adaptation, and zero-initialization is critical for stable fine-tuning."},
  {"front": "For a weight matrix d x k with LoRA rank r, how many trainable parameters does LoRA add?", "back": "LoRA adds r * (d + k) parameters. For d=k=4096 and r=16, this gives 131,072 parameters vs 16,777,216 for the full matrix - a 128x reduction."},
  {"front": "What is the key advantage of QLoRA over standard LoRA?", "back": "QLoRA quantizes the base model to 4-bit NF4 while keeping LoRA weights in higher precision. This enables fine-tuning 65B models on a single 48GB GPU. Key innovations: NF4 quantization, double quantization, paged optimizers."},
  {"front": "What is the difference between LoRA and adapters?", "back": "Adapters insert new sequential bottleneck layers, adding inference latency. LoRA modifies existing layers in parallel, adding no latency after weight merging since weights can be folded into the base."},
  {"front": "How do you choose the rank r for LoRA?", "back": "Start with r=16. Lower ranks (4-8) for simple tasks with limited data. Higher ranks (64-256) for complex tasks with abundant data. The alpha/r ratio acts as an effective learning rate multiplier."},
  {"front": "Can you merge LoRA weights back into the base model?", "back": "Yes: W_merged = W_0 + (alpha/r) * BA. This adds zero inference overhead - the merged model has the same architecture and parameter count as the original."},
  {"front": "What happens if you forget to freeze the base model when using LoRA?", "back": "If requires_grad is not set to False on pre-trained weights, you are doing full fine-tuning with extra parameters - completely defeating the purpose of parameter-efficient fine-tuning."}
]'></div>
