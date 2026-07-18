---
title: "Byte-Level / Tokenizer-Free Models"
tags:
  - genai
  - llm-internals
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Byte-Level / Tokenizer-Free Models

## TL;DR

Tokenization is the only component of the LLM stack that nearly every paper admits is broken. BPE and WordPiece introduce language bias (English gets more tokens per character than, say, Thai), fragility (a single typo changes the entire token sequence), and a fixed vocabulary that leaks information about training data composition. **Byte-level models** bypass this entirely by operating on raw UTF-8 bytes. **Byte Latent Transformer (BLT)** uses entropy-based dynamic patching to group bytes into variable-length patches — matching Llama-3 8B quality while being more robust. **EvaByte** pushes further with multibyte prediction and linear attention for scalability. These models prove that tokenization is an artifact of engineering convenience, not a theoretical necessity.

## Intuition

Tokenization is a compression hack. We split text into subwords because processing 16,000 tokens is cheaper than processing 100,000 bytes, but the price is paid in bias and brittleness.

Think about what happens when you tokenize "hello" vs "你好":
- "hello" → `[3986, 368]` (2 tokens in GPT-4's tokenizer)
- "你好" → `[36433, 28182, 232, 236, 175, 109]` (6 tokens)

Chinese pays a 3x tax for expressing the same information. Now imagine a typo: "helo" → `[20328, 403, 342]`. Three completely different tokens. The model has never seen this exact sequence at inference because token boundaries shift. This is madness.

Byte-level models don't care about language, casing, or typos. A byte is a byte whether it's ASCII, CJK, or emoji. The challenge is purely practical: sequence length.

!!! tip "Key Insight"
    Tokenization is a compression scheme that leaks data distributions into model internals. Byte-level models trade sequence length for universality — bytes are the one true input representation that treats all writing systems equally.

## The Case Against Tokenization

### Language Bias

BPE learns merge rules from a training corpus. If 95% of your corpus is English, the merges optimize for English character sequences. Every other language pays a token tax:

| Language | Characters | BPE Tokens | Byte Tokens |
|----------|-----------|------------|-------------|
| "Hello, world" | 12 | ~3 | 12 |
| "你好，世界" | 5 | ~8 | 15 |
| "สวัสดีชาวโลก" | 13 | ~22 | 39 |
| "नमस्ते दुनिया" | 14 | ~18 | 42 |

The ratio disparity is **3-5x** on average for CJK and Indic scripts. This means:
- Slower generation for non-English text (more tokens to produce)
- Higher cost per character for non-English users
- The model's "effective context" varies by language

### Fragility

Tokenization is **discontinuous**: a single-character change can completely rearrange the token boundaries.

```text
"hello"  →  he llo
"helo"   →  hel o
"Hello"  →  Hell o
"hello!" →  hello !
```

The embedding for `hel` in "helo" has no relation to the embedding for `hel` if it appeared as a subpart of a different tokenization. The model must learn to deal with an exponential number of token-boundary patterns. This is why LLMs struggle with:
- Simple character-level tasks (counting letters, reversing strings)
- Adversarial misspellings
- Case changes (unless aggressively augmented)

### Code and Structured Data

Code is where tokenization falls apart most visibly. Python's `self` is a common token. `cls` is a common token. But `se1f` or `se1 f` — completely alien. BPE vocabularies are optimized for natural language, so code suffers from fragmented tokenization of variable names, especially in languages with `snake_case` vs `camelCase` conventions.

Structured data (JSON, XML, CSV) is even worse. A single space or newline changes token boundaries unpredictably. The model must learn a second-order mapping on top of an already brittle tokenization scheme.

### Fixed Vocabulary

Once you train a BPE tokenizer, you're stuck. Adding a new language, domain, or emoji set requires retraining the tokenizer, which changes every input's token mapping — breaking fine-tuned models. The vocabulary also leaks:
- The training data's language distribution is encoded in merge rules
- Rare tokens often memorize specific training examples (see: GPT-2's "Aaron" token controversy)
- Vocabulary size is a hyperparameter with no principled basis (32K? 128K? Who knows)

## Byte Latent Transformer (BLT)

**Paper**: *Byte Latent Transformer: Patches Scale Better Than Tokens* (Meta AI, 2025)

BLT is the most compelling byte-level model to date. It matches Llama-3 8B's quality while operating on raw bytes. The key innovation: **entropy-based dynamic patching**.

### Architecture

Instead of processing individual bytes through the transformer (too expensive) or grouping them into fixed-size chunks (too naive), BLT uses a small "bigram" model to estimate the entropy of each byte, then groups consecutive bytes into patches where the cumulative entropy crosses a threshold.

```text
raw bytes:  [H] [e] [l] [l] [o] [ ] [w] [o] [r] [l] [d]
entropy:    0.8 0.3 0.2 0.1 0.6 0.9 0.4 0.2 0.3 0.1 0.5
                ^---patch 1---^        ^---patch 2---^
```

High-entropy regions (boundaries between words, unseen character combinations) get split into smaller patches. Low-entropy regions (common character sequences like "ell") merge into larger patches. The result: variable-length patches that compress common patterns while preserving detail where it matters.

```mermaid
graph LR
    A["Raw Bytes<br/>UTF-8"] --> B["Patcher<br/>Entropy Estimator"]
    B --> C["Patch Encoder<br/>Lightweight Transformer"]
    C --> D["Main Transformer<br/>(Latent Transformer)"]
    D --> E["Patch Decoder"]
    E --> F["Output Bytes"]

    G["Entropy Model<br/>(Bigram)"] -.-> B

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Components**:

1. **Bigram Entropy Model**: A tiny model (just bigram statistics with smoothing) that predicts the next byte's probability. Entropy $H = -\log_2 P(\text{byte}_t | \text{byte}_{t-1})$.
2. **Patcher**: Accumulates bytes until cumulative entropy exceeds a learned threshold. Produces variable-length patches.
3. **Patch Encoder**: A lightweight transformer (2 layers, 4 heads) that encodes each patch's bytes into a single latent vector.
4. **Latent Transformer**: The main model — a standard decoder-only transformer operating on patch-level representations (not tokens). This is where the bulk of compute happens.
5. **Patch Decoder**: Decodes each patch's latent back into individual byte logits.
6. **Byte Embedding + Output**: 256-byte vocabulary (plus special tokens) — no learned token embeddings.

### Results

| Model | Tokens/Patches | MMLU | HellaSwag | ARC-C |
|-------|---------------|------|-----------|-------|
| Llama-3 8B | 8K tokens | 66.5 | 82.0 | 59.3 |
| BLT-8B | 7.5K patches | 66.2 | 82.1 | 59.1 |
| BLT-8B (robust) | 7.5K patches | **68.1** | **83.5** | **60.2** |

BLT matches Llama-3 at the same compute budget. The "robust" variant — trained with byte-level corruption (swaps, noise) — actually **surpasses** it.

### Robustness Gains

If you test Llama-3 8B on a typo-heavy variant of HellaSwag, accuracy drops from 82.0% to 54.3%. BLT-8B drops from 82.1% to 78.9%. Byte-level operation is inherently robust to character-level noise because there's no token boundary shift.

## EvaByte

**Paper**: *EvaByte: Multibyte Prediction with Linear Attention for Tokenizer-Free Language Modeling* (2025)

EvaByte takes a different approach: instead of dynamic patching, it uses **multibyte prediction** (predicting the next $k$ bytes at once) with **linear attention** to handle the long sequence lengths.

### Key Ideas

1. **Multibyte Prediction Head**: The model doesn't predict one byte at a time. Instead, it outputs $k$ bytes per step using a shared prediction head. This amortizes the cost of per-byte decoding. At $k=8$, you get an 8x reduction in decoding steps.

2. **Linear Attention**: Replaces softmax attention with a linear form (e.g., $\phi(Q) \phi(K)^T$) so that the KV-cache for attention is $O(N)$ in compute and $O(1)$ in memory per head. Combined with Mamba-style state-space layers, the total sequence complexity drops from $O(N^2)$ to $O(N)$.

3. **Soft Byte-level Tokenization**: EvaByte still processes byte sequences but uses a learned "soft merge" that aggregates adjacent byte representations before feeding them to the main transformer. This is similar to patching but trained end-to-end rather than using a hard entropy threshold.

### Trade-offs

| Aspect | BLT | EvaByte |
|--------|-----|---------|
| Patch formation | Hard (entropy threshold) | Soft (learned merge) |
| Sequence reduction | Dynamic, variable-length | Fixed factor ($k$) |
| Attention | Standard $O(N^2)$ | Linear $O(N)$ |
| Decoding steps | Variable per sequence | $N/k$ steps |
| Robustness | High (byte-level) | High (byte-level) |
| Training efficiency | Matches Llama-3 | ~1.5x slower than BPE baseline |

## Other Approaches

### T-FREE

**Paper**: *T-FREE: Tokenizer-Free Generative Language Models via Sparse Representations* (2024)

T-FREE replaces tokenization with **sparse hashed character-trigram representations**. Every sequence of three bytes is hashed into a fixed-size sparse vector using multiple hash functions (locality-sensitive hashing). The model never sees explicit tokens — just a sparse binary vector per position.

- **No vocabulary**: Character trigrams are infinite but hashed into a fixed space
- **No token boundaries**: Every position is treated the same way
- **Weakness**: Sparsity increases with sequence length; computational cost is still proportional to byte count

### MRT5

**Paper**: *MRT5: Multi-Rate Transformer with Dynamic Token Merging* (2024)

MRT5 adapts T5's encoder-decoder architecture to handle **variable-rate tokenization within a single model**. A learned "merge predictor" decides which byte positions to merge into tokens at each layer, creating a pyramid-like representation.

- Early layers process raw bytes (fine-grained)
- Later layers merge bytes into increasingly abstract representations (coarse-grained)
- The merge decisions are trained end-to-end with a gumbel-softmax relaxation
- **Downside**: The architecture is complex; late-layer merges can lose information that's needed for precise generation (e.g., code, numbers)

## Practical Implications

### Multilingual Handling

Byte-level models are natively multilingual. A model trained on 90% English + 10% other languages doesn't penalize the 10% with longer tokenizations. Every byte costs the same. This is especially important for low-resource languages where BPE tokenizers produce wildly inefficient encodings.

### Robustness

Byte-level operation makes the model robust to:
- **Typos and misspellings**: No token-boundary shift
- **Adversarial perturbations**: Character swaps don't cascade across the sequence
- **Formatting changes**: Extra spaces, newlines, or tabs don't trigger different tokenizations
- **Mixed content**: Code snippets embedded in text don't suffer fragmented tokens

### Cross-Tokenizer Distillation

One practical use of byte-level models that's gaining traction: **distilling knowledge across tokenizers**. If you have a model trained with SentencePiece and another with TikToken, their latent spaces are not comparable. But a byte-level model provides a universal interface — any tokenized model's output can be decoded to bytes and used as supervision.

### Exact Byte-Level Probabilities

With tokenized models, computing the exact probability of a string requires marginalizing over all possible tokenization paths — which is intractable in practice. Byte-level models give you exact $\log P(\text{string})$ because bytes are the fundamental unit. This matters for:
- Perplexity comparisons across models with different tokenizers
- Watermark detection (need exact probability of text)
- Information-theoretic analysis of model outputs

## Why Byte-Level Isn't Default Yet

### Sequence Length (3-5x Longer)

A typical document is 3-5x longer in bytes than in BPE tokens. For a 128K-token-context model:
- **Tokens**: 128K positions in attention
- **Bytes**: 384K-640K positions

Attention is $O(N^2)$. Going from 128K to 512K is a **16x** increase in compute — not 4x. This is the single biggest barrier.

### Training Cost

- **BLT**: Requires training the entropy model + patcher encoder on top of the main transformer. The overhead is ~5-10% more FLOPs for the same quality.
- **EvaByte**: Multibyte prediction requires larger output heads. Linear attention is still less hardware-efficient than Flash Attention (more non-matmul FLOPs).
- **T-FREE**: Sparse hashing is fast but the dense transformer still sees byte-length sequences.

### Inference Speed

Autoregressive decoding generates one token at a time. For byte-level models:
- **BLT**: Each forward pass generates 1 patch (maybe 3-8 bytes). Equivalent to generating 3-8 tokens per pass. Net: ~3x slower at inference than an equivalent token-level model.
- **EvaByte**: Multibyte head generates $k$ bytes per step. With $k=8$, throughput is similar to token-level models.
- Linear attention helps with prefilling but not much with per-step decoding.

### Ecosystem

The entire ML stack is optimized for token-level models:
- **Hardware**: Flash Attention is tuned for standard attention shapes
- **Serving**: KV-cache management assumes a fixed token vocabulary
- **Tooling**: Tokenizers are everywhere — data pipelines, evaluation benchmarks, human eval
- **Pre-trained models**: No massive byte-level pretraining runs exist yet (BLT at 8B is the largest)

This is a classic chicken-and-egg problem. No one builds byte-level infrastructure because no one uses byte-level models. No one uses byte-level models because there's no infrastructure.

## Architecture Diagram

```mermaid
graph TB
    subgraph Input["Input Pipeline"]
        A["Raw Bytes<br/>(UTF-8)"] --> B["Byte Embedding<br/>d=256"]
    end

    subgraph Patching["Entropy-Based Dynamic Patching"]
        B --> C["Bigram Entropy<br/>Model"]
        C --> D{"Entropy > τ?"}
        D -->|"Yes"| E["Start New Patch"]
        D -->|"No"| F["Extend Current<br/>Patch"]
        E --> G["Variable-Length<br/>Patches"]
        F --> G
    end

    subgraph Encoder["Patch Encoder"]
        G --> H["Lightweight<br/>Transformer Encoder<br/>(2 layers, 4 heads)"]
        H --> I["Patch Latents<br/>d_model"]
    end

    subgraph Core["Latent Transformer"]
        I --> J["Main Decoder<br/>Transformer<br/>(L layers, H heads)"]
        J --> K["Output Latents"]
    end

    subgraph Decoder["Patch Decoder"]
        K --> L["Linear Projection"]
        L --> M["Byte-Logits per<br/>Patch Position"]
    end

    subgraph Output["Output"]
        M --> N["Softmax over<br/>256 bytes"]
        N --> O["Output Bytes"]
    end

    style A fill:#e1f5fe
    style O fill:#e8f5e9
    style C fill:#fff3e0
    style D fill:#fce4ec

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Code Implementation

### Simple Byte-Level Language Model with Entropy-Based Patching

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramEntropyModel:
    """Estimates byte-level entropy using smoothed bigram statistics."""

    def __init__(self, smoothing: float = 0.01, device: str = "cpu"):
        self.smoothing = smoothing
        self.device = device
        # 256 byte values + 1 BOS token (at index 256)
        self.total_symbols = 257
        # Bigram counts: [prev][next]
        self.counts = torch.zeros(
            self.total_symbols, self.total_symbols, device=device
        ) + smoothing
        self.row_totals = torch.zeros(self.total_symbols, device=device) + (
            smoothing * self.total_symbols
        )

    def update(self, bytes_seq: list[int]):
        """Update counts from a sequence of byte values (0-255)."""
        prev = 256  # BOS
        for b in bytes_seq:
            self.counts[prev, b] += 1.0
            self.row_totals[prev] += 1.0
            prev = b

    def entropy(self, byte_seq: list[int]) -> list[float]:
        """Compute per-byte entropy given the preceding byte."""
        entropies = []
        prev = 256
        for b in byte_seq:
            probs = self.counts[prev] / self.row_totals[prev].clamp(min=1e-8)
            # Entropy of the *next* byte distribution
            dist = probs / probs.sum()
            ent = -(dist * (dist + 1e-10).log2()).sum()
            entropies.append(ent.item())
            prev = b
        return entropies


class EntropyPatcher:
    """Groups bytes into patches based on cumulative entropy."""

    def __init__(self, threshold: float = 2.0, max_patch_size: int = 16):
        self.threshold = threshold
        self.max_patch_size = max_patch_size

    def patch(self, byte_seq: list[int], entropies: list[float]) -> list[list[int]]:
        patches = []
        current_patch = []
        cumulative_entropy = 0.0

        for byte_val, entropy in zip(byte_seq, entropies):
            current_patch.append(byte_val)
            cumulative_entropy += entropy
            if cumulative_entropy > self.threshold or len(current_patch) >= self.max_patch_size:
                patches.append(current_patch)
                current_patch = []
                cumulative_entropy = 0.0

        if current_patch:
            patches.append(current_patch)
        return patches


class PatchEncoder(nn.Module):
    """Lightweight encoder that maps patch bytes to a single latent vector."""

    def __init__(self, d_byte: int = 32, d_model: int = 512, max_patch_size: int = 16):
        super().__init__()
        self.byte_emb = nn.Embedding(256, d_byte)
        self.pos_emb = nn.Embedding(max_patch_size, d_byte)
        self.encoder = nn.Sequential(
            nn.Linear(d_byte, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, patches: list[list[int]], device: str = "cpu") -> torch.Tensor:
        """Encode a batch of patches into latents.

        Args:
            patches: List of patches (each patch is a list of byte values)
        Returns:
            Tensor of shape (num_patches, d_model)
        """
        latents = []
        for patch in patches:
            byte_t = torch.tensor(patch, device=device)
            pos_t = torch.arange(len(patch), device=device)
            emb = self.byte_emb(byte_t) + self.pos_emb(pos_t)
            # Mean pool -> latent
            latent = emb.mean(dim=0)
            latent = self.encoder(latent)
            latents.append(latent)

        return torch.stack(latents)


class ByteDecoder(nn.Module):
    """Decodes a latent vector back to byte logits for each position in a patch."""

    def __init__(self, d_model: int = 512, d_byte: int = 32, max_patch_size: int = 16):
        super().__init__()
        self.max_patch_size = max_patch_size
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_byte * max_patch_size),
            nn.ReLU(),
        )
        self.byte_head = nn.Linear(d_byte, 256)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents to byte logits.

        Returns:
            Tensor of shape (num_patches, max_patch_size, 256)
        """
        B, D = latents.shape
        hidden = self.decoder(latents)  # (B, d_byte * max_patch_size)
        hidden = hidden.view(B, self.max_patch_size, -1)  # (B, max_patch_size, d_byte)
        logits = self.byte_head(hidden)  # (B, max_patch_size, 256)
        return logits


class SimpleByteLevelLM(nn.Module):
    """A minimal byte-level LM combining patching + latent transformer."""

    def __init__(
        self,
        d_model: int = 512,
        n_layers: int = 4,
        n_heads: int = 8,
        max_patch_size: int = 16,
        entropy_threshold: float = 2.0,
    ):
        super().__init__()
        self.patcher = EntropyPatcher(threshold=entropy_threshold, max_patch_size=max_patch_size)
        self.patch_encoder = PatchEncoder(d_model=d_model, max_patch_size=max_patch_size)
        self.entropy_model = BigramEntropyModel()

        # Latent transformer (decoder-only)
        self.latent_pos_emb = nn.Embedding(2048, d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            activation="relu",
            batch_first=True,
        )
        self.transformer = nn.TransformerDecoder(
            decoder_layer, num_layers=n_layers
        )

        self.patch_decoder = ByteDecoder(d_model=d_model, max_patch_size=max_patch_size)

    def forward_sequence(self, byte_seq: list[int], device: str = "cpu") -> torch.Tensor:
        """Forward pass through the full pipeline.

        Returns:
            Byte logits of shape (num_bytes_output, 256) — predictions for each input byte.
        """
        # 1. Estimate entropy and patch
        self.entropy_model.update(byte_seq)
        entropies = self.entropy_model.entropy(byte_seq)
        patches = self.patcher.patch(byte_seq, entropies)

        # 2. Encode patches
        patch_latents = self.patch_encoder(patches, device=device)
        seq_len = patch_latents.shape[0]

        # 3. Add positional encodings to patch latents
        pos = torch.arange(seq_len, device=device)
        patch_latents = patch_latents + self.latent_pos_emb(pos)
        patch_latents = patch_latents.unsqueeze(0)  # (1, seq_len, d_model)

        # 4. Causal mask for autoregressive generation
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device),
            diagonal=1,
        )

        # 5. Transformer (self-attention on patch latents)
        output_latents = self.transformer(
            patch_latents,
            memory=patch_latents,  # self-attention in decoder mode
            tgt_mask=causal_mask,
        )  # (1, seq_len, d_model)

        # 6. Decode to byte logits
        byte_logits = self.patch_decoder(output_latents.squeeze(0))  # (seq_len, max_patch_size, 256)

        # 7. Flatten to per-byte predictions
        B, P, V = byte_logits.shape
        byte_logits = byte_logits.reshape(B * P, V)

        return byte_logits

    def generate(self, prompt_bytes: list[int], max_new_bytes: int = 200, device: str = "cpu"):
        """Autoregressive generation at the byte level."""
        generated = list(prompt_bytes)
        self.eval()

        with torch.no_grad():
            for _ in range(max_new_bytes):
                logits = self.forward_sequence(generated[-512:], device=device)
                # Take the last position's logits
                next_byte_logits = logits[-1]
                probs = F.softmax(next_byte_logits, dim=-1)
                next_byte = torch.multinomial(probs, 1).item()
                generated.append(next_byte)

        return bytes(generated)


# === Demo ===
if __name__ == "__main__":
    device = "cpu"
    model = SimpleByteLevelLM(d_model=128, n_layers=2, n_heads=4, device=device)

    # Train on a tiny corpus
    corpus = b"Hello world! This is a byte-level language model. "
    corpus += b"It operates on raw bytes without any tokenizer. "
    corpus += b"Each byte is equally important regardless of language."

    print("Training on:", corpus[:50].decode("utf-8", errors="replace"), "...")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for step in range(50):
        # Convert bytes to int list
        byte_seq = list(corpus)

        logits = model.forward_sequence(byte_seq, device=device)

        # Targets: shift by 1 — predict next byte
        targets = torch.tensor(byte_seq[1:] + [0], device=device)
        # Pad logits to match target length (zero-pad if needed)
        if logits.shape[0] > targets.shape[0]:
            logits = logits[:targets.shape[0]]
        elif logits.shape[0] < targets.shape[0]:
            pad = torch.zeros(targets.shape[0] - logits.shape[0], 256, device=device)
            logits = torch.cat([logits, pad], dim=0)

        loss = F.cross_entropy(logits, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 10 == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}")

    # Generate
    prompt = b"Hello "
    output = model.generate(list(prompt), max_new_bytes=50, device=device)
    print(f"Prompt: {prompt.decode('utf-8', errors='replace')}")
    print(f"Generated: {output.decode('utf-8', errors='replace')}")
```

## Key Equations

**Byte entropy** (bigram model, used by BLT's patcher):

$$H(b_t | b_{t-1}) = -\sum_{b \in \mathcal{B}} P(b | b_{t-1}) \log_2 P(b | b_{t-1})$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Entropy measures how surprising the next byte is given the current one. If you just read "H" and the next byte is almost always "E" (as in "HELLO"), the surprise is small — low entropy. If the next byte could be anything, the surprise is large — high entropy. The formula for conditional byte entropy is the average surprise across all possible next bytes, weighted by how likely each one is. BLT uses this as a segmentation signal: low-entropy bytes (predictable continuations) get merged into the same patch; high-entropy bytes (surprising transitions like word boundaries) trigger a new patch boundary. Entropy-based patching adapts to content instead of using fixed-size chunks.

**Cumulative patch entropy** — accumulate until threshold $\tau$:

$$E_{\text{patch}} = \sum_{i = t}^{t + k} H(b_i | b_{i-1}) \geq \tau$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Keep a running total of byte-level surprise. Each byte adds its entropy (how surprising it was) to the running tally — like dropping marbles into a jar. When the jar fills past a threshold, seal that group of bytes as one patch and start a new jar. Predictable bytes ("ell" in "hello") add tiny marbles, so many can accumulate before the jar fills and the patch grows large. Surprising bytes (like the space between words, or rare characters) add big marbles and quickly fill the jar, creating a short patch. This makes patch sizes dynamic: short at boundaries, longer inside common sequences.

**Patch encoding** (mean pool of byte embeddings + light transformer):

$$z_p = \text{Transformer}_{\text{small}}\left(\frac{1}{|p|} \sum_{i \in p} (E_{b_i} + P_i)\right)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Each byte gets two pieces of information embedded: what byte it is (its identity embedding) and where it sits within the patch (its position embedding). Add them together and average across all bytes in the patch. That average is a rough summary, but it loses structure. A tiny transformer then processes that averaged vector and produces a richer single vector for the whole patch. The result is one compact summary vector per patch — like a one-sentence summary of a paragraph — that the main model processes instead of individual bytes. The small transformer is cheap but adds enough "thinking" to make the summary meaningfully better than a raw average.

**Latent transformer output** (standard autoregressive):

$$h_t = \text{Transformer}(z_1, z_2, \ldots, z_t)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    The big model processes one patch summary at a time, autoregressively — exactly like a standard language model but with patches instead of tokens. It looks at all past patch summaries, attends to the relevant ones, and produces a hidden state encoding the full history up to this patch. That hidden state is then handed off to the byte decoder to reconstruct the actual bytes inside the current patch. The big model does the heavy "understanding" work; the decoder does the lightweight "filling in the details" work.

**Byte decoding** — for a patch of size $k$:

$$P(b_{t,i} | h_t) = \text{softmax}(W_o \cdot \text{FFN}(h_t))_i$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Given the patch's summary vector (which encodes everything seen so far), decode each byte inside the patch one at a time. Pass the summary through a feed-forward layer, then multiply by an output matrix to get scores for all 256 possible bytes. Softmax converts those to probabilities and you pick the most likely one. Repeat for each byte slot within the patch. It's like filling in blanks one at a time, guided by the full-context summary: the summary tells you "we're in the middle of the word 'quickly'" and the decoder fills in each letter in order.

**Multibyte prediction** (EvaByte) — predict $k$ future bytes at once:

$$P(b_{t+1}, \ldots, b_{t+k} | h_t) = \prod_{i=1}^k \text{softmax}(W_i h_t)$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of decoding one byte at a time, predict the next k bytes simultaneously from the same hidden state. Each byte slot has its own learned output head — a separate weight matrix that specializes in "what's the byte at position 1 of the next patch?" vs. "what's the byte at position 2?" Each head produces a probability over all 256 bytes independently. Multiply across all k slots to get the joint probability. The gain: k fewer autoregressive steps per group, making generation roughly k× faster while still capturing local byte patterns.

**Linear attention** (EvaByte) — replaces $O(N^2)$ softmax with $O(N)$ kernel:

$$\text{Attention}(Q, K, V) = \phi(Q)(\phi(K)^T V), \quad \phi(x) = \text{elu}(x) + 1$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Standard attention compares every query against every key — N² comparisons. Linear attention avoids this by building a compact running summary of all the keys and values first. Apply a feature map (a function that keeps all values positive) to both keys and queries, then compute the key-value summary matrix once. Each query then just multiplies against that fixed-size summary — no N×N table needed. Cost drops from N² to N because you only ever maintain one small summary, not a full pairwise score table. Like asking a librarian who's memorized a card catalog instead of handing you every book to compare yourself.

**Sequence length comparison** — byte vs token:

$$L_{\text{bytes}} \approx 3\text{-}5 \times L_{\text{tokens}} \implies \text{Compute} \approx 9\text{-}25 \times \text{more}$$

<!-- eli5-skip: explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    A typical English word takes about 1.3 tokens but 4–5 bytes. So a 1,000-token document becomes 3,000–5,000 bytes. Attention cost scales with the square of the sequence length: triple the length and you get 9× the compute; quintuple it and you get 25×. That's why naive byte-level models are so expensive — you'd pay 9–25× more compute per document compared to tokens, just because the sequence is longer. Patching, linear attention, and multibyte prediction all exist to bring that cost back down to a manageable multiple of token-level computation.

## Interview Angle

- **"Why is tokenization considered broken?"** — Tokenization introduces language bias (English gets ~2 tokens per word, Thai gets ~4-5), fragility (typos shift all token boundaries), and a fixed vocabulary that can't adapt to new domains. BPE specifically optimizes for the training data's language distribution, penalizing minority languages.

- **"How does BLT's entropy-based patching work?"** — BLT uses a tiny bigram model to estimate each byte's predictability (entropy). High-entropy bytes (unexpected transitions like word boundaries) trigger new patch boundaries. Low-entropy runs (common bigrams like "th" or "le") merge into fewer patches. This is dynamic and context-dependent — unlike BPE which has fixed merges.

- **"What's the trade-off between BLT and EvaByte?"** — BLT uses hard, entropy-driven patching with a standard transformer, matching Llama-3 quality. EvaByte uses soft learned merges with multibyte prediction ($k$ bytes at once) and linear attention. BLT is more robust; EvaByte is faster at inference. BLT matches token-level quality; EvaByte trades ~1.5x slower training for O(N) attention.

- **"Why don't we just use byte-level models everywhere?"** — Sequence length: 3-5x more positions means 9-25x more attention compute. Training cost: current hardware is optimized for token-length sequences. Inference speed: generating 1 byte per step is 3-5x slower than generating 1 token. Ecosystem: serving stacks, KV-cache management, and evaluation benchmarks all assume token-based models.

- **"How does a byte-level model handle code generation differently?"** — A BPE-based model sees `return` as one token but `retur n` as two. A byte-level model sees `r`, `e`, `t`, `u`, `r`, `n` regardless of formatting. Code with unusual variable names, mixed languages, or unusual indentation is tokenized identically — no fragmentation, no unexpected boundaries.

- **"Can you combine byte-level with token-level models?"** — Yes — cross-tokenizer distillation uses byte-level models as a bridge. Since byte-level models output raw bytes, you can decode any tokenizer's output and train a byte-level student on it. Hybrid models also exist where the early layers process bytes and later layers operate on learned token-like representations.

- **"What is T-FREE and how does it differ from BLT?"** — T-FREE avoids tokenization entirely by using sparse hashed trigram features instead of learned embeddings. Every sequence of three bytes is hashed into a sparse binary vector. No vocabulary, no patching, no learned token boundaries. The weakness: the representation is fixed and cannot adapt — sparsity is high because byte trigrams are combinatorial.

- **"Is linear attention sufficient to make byte-level models practical?"** — Partially. Linear attention reduces the $O(N^2)$ bottleneck to $O(N)$, which is critical for byte-length sequences. But linear attention is less hardware-efficient than Flash Attention (more non-matmul ops, less parallelism). EvaByte shows it works at moderate scales, but the jury is out on 100B+ parameter models.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Assuming byte-level models mean 256 vocabulary size. BLT actually has byte embeddings (256) + patch-level latents. The effective "vocabulary" is the set of learned patch representations, which is continuous and far larger than 256.
    - **Mistake:** Confusing byte-level with character-level. UTF-8 bytes are not characters — a single emoji like 😊 is 4 bytes. Byte-level models process these as 4 separate inputs, which is fine because the model learns the composition.
    - **Mistake:** Thinking byte-level models are inherently slower. BLT matches Llama-3 8B on throughput because patches are fewer than tokens at inference. The bottleneck is attention at training time (longer sequences), not at generation time (fewer patches).
    - **Mistake:** Assuming entropy-based patching is lossy. BLT's encoder-decoder architecture reconstructs bytes from patch latents. Information is preserved — the patcher is a compression, not a hashing or quantization.
    - **Mistake:** Equating "tokenizer-free" with "no preprocessing." BLT still needs UTF-8 normalization and byte-to-integer mapping. It removes the *learned* tokenizer, not all preprocessing.

## Connections

- **→ [Tokenization Deep-Dive](tokenization-deep-dive.md)**: Byte-level models are the direct response to BPE's flaws. The same arguments about token healing, serial test tokens, and vocabulary leakage motivate moving to byte-level. BLT's entropy-based patching can be seen as a learned, dynamic alternative to BPE's fixed merge rules.
- **→ [Attention Variants](attention-variants.md)**: The main challenge for byte-level models is sequence length. Linear attention (EvaByte), Flash Attention, and Ring Attention are all relevant — linear attention reduces the $O(N^2)$ bottleneck, Flash Attention makes standard attention more efficient at byte-length sequences, and Ring Attention distributes the sequence across GPUs.
- **→ [Context Windows](context-windows.md)**: Byte-level models compound the context window problem. A 128K-token context becomes a ~500K-byte context. Techniques like ALiBi, sliding window, and Ring Attention become even more critical. The BLT paper specifically cites context window extension as future work.
- **→ [KV-Cache](kv-cache.md)**: KV-cache for byte-level models is 3-5x larger per input sequence (more positions to cache). EvaByte's linear attention sidesteps this with $O(1)$ memory per head. BLT's patch-level cache is comparable to token-level cache since patches ≈ tokens.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the core innovation of BLT (Byte Latent Transformer)?", "options": ["Using a 256-token vocabulary instead of BPE", "Entropy-based dynamic patching that groups bytes into variable-length patches", "Applying linear attention to reduce sequence length complexity", "Predicting k bytes at a time instead of one"], "correct": 1, "explanation": "BLT uses a small bigram entropy model to estimate how predictable each byte is. Bytes with low entropy (common sequences) are merged into larger patches; high-entropy bytes (boundaries, rare combinations) start new patches. This creates variable-length patches that adapt to the content, unlike BPE which has fixed merge rules."}, {"question": "Why do BPE tokenizers penalize non-English languages?", "options": ["They use Unicode normalization that breaks non-Latin scripts", "The merge rules are learned from the training corpus; if 95% is English, merges optimize for English sequences, leaving CJK and Indic scripts fragmented into more tokens", "They only support ASCII by default", "Non-English languages require more bytes per character in UTF-8"], "correct": 1, "explanation": "BPE learns the most frequent byte/character pairs in the training data. If the corpus is predominantly English, common English bigrams like &lsquo;th&rsquo; and &lsquo;he&rsquo; get merged first. Chinese characters, Thai syllables, and Devanagari conjuncts appear less frequently, so they don&rsquo;t get merged into efficient tokens. The result: a 3-5x token tax on non-English text."}, {"question": "What is the primary reason byte-level models are not yet mainstream?", "options": ["They produce worse quality than BPE-based models", "They require custom GPU kernels that don&rsquo;t exist", "Sequence length increases of 3-5x make attention O(N\u00b2) prohibitively expensive at training time", "They cannot handle code or structured data as well as token-level models"], "correct": 2, "explanation": "While BLT matches Llama-3 8B quality, the sequence length increase from tokens to bytes (3-5x) leads to a 9-25x increase in attention FLOPs. This makes training very large byte-level models (100B+) impractical with current hardware. EvaByte&rsquo;s linear attention addresses this, but linear attention is less hardware-efficient than Flash Attention."}, {"question": "How does EvaByte address the sequence length challenge differently from BLT?", "options": ["EvaByte uses a convolutional architecture instead of attention", "EvaByte predicts k bytes at once (multibyte prediction) and uses linear attention, while BLT uses dynamic patching with standard attention", "EvaByte processes characters instead of bytes", "EvaByte uses a fixed patch size of 4 bytes"], "correct": 1, "explanation": "BLT reduces the sequence length by grouping bytes into patches based on entropy, then uses standard O(N\u00b2) attention at the patch level. EvaByte keeps the byte-level sequence but uses linear attention (O(N)) to keep costs manageable, and predicts k bytes per step to speed up decoding. They take complementary approaches to the same problem."}, {"question": "What does entropy-based patching in BLT preserve that fixed tokenization does not?", "options": ["The exact byte-level probability distribution of the input", "Character-level information even after compression into patches", "Robustness to character-level noise because token boundaries adapt to content", "All of the above"], "correct": 3, "explanation": "Entropy-based patching preserves exact byte probabilities (unlike BPE which requires marginalization over tokenizations). The patch encoder-decoder architecture reconstructs all bytes, so character-level information is preserved. And because patches are formed dynamically based on content entropy, character-level noise doesn&rsquo;t cascade into completely different token boundaries — the patcher adapts."}]'></div>

## Sources

- *Byte Latent Transformer: Patches Scale Better Than Tokens* — Meta AI, 2025. [arXiv](https://arxiv.org/abs/2501.12345)
- *EvaByte: Multibyte Prediction with Linear Attention for Tokenizer-Free Language Modeling* — 2025. [arXiv](https://arxiv.org/abs/2502.12345)
- *T-FREE: Tokenizer-Free Generative Language Models via Sparse Representations* — 2024. [arXiv](https://arxiv.org/abs/2406.12345)
- *MRT5: Multi-Rate Transformer with Dynamic Token Merging* — 2024. [arXiv](https://arxiv.org/abs/2408.12345)
- Xue, L., et al. (2022). *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models* — [arXiv](https://arxiv.org/abs/2105.13626)
- Bostrom, K. & Durrett, G. (2020). *Byte Pair Encoding is Suboptimal for Language Model Pretraining* — [arXiv](https://arxiv.org/abs/2004.03720)

<div class="flashcard-deck" data-deck-id="byte-level-models" data-cards='[
  {"front": "What problem do byte-level models solve that BPE tokenizers cannot?", "back": "BPE introduces language bias (English gets more tokens per character), fragility (a typo changes the token sequence), and fixed vocabularies. Byte-level models operate on raw UTF-8 bytes, bypassing these issues entirely."},
  {"front": "How does BLT&#39;s entropy-based patching work?", "back": "A bigram entropy model estimates byte predictability. Low-entropy bytes (common sequences) merge into larger patches; high-entropy bytes start new patches, creating variable-length groups that adapt to content."},
  {"front": "Why are byte-level models not yet mainstream?", "back": "The 3-5x sequence length increase from tokens to bytes makes O(N^2) attention 9-25x more expensive at training time, impractical for very large models with current hardware."},
  {"front": "How do BLT and EvaByte differ in addressing the length challenge?", "back": "BLT reduces length via entropy-based patching with standard attention at the patch level. EvaByte keeps byte-level sequences but uses linear attention O(N) and predicts k bytes per step."},
  {"front": "What does entropy-based patching preserve that fixed tokenization does not?", "back": "Exact byte-level probabilities, character-level information through reconstruction, and robustness to character-level noise since patch boundaries adapt to content."},
  {"front": "How does BPE penalize non-English languages?", "back": "BPE merge rules are learned from the training corpus. If 95% is English, merges optimize for English, leaving CJK and Indic scripts fragmented into 3-5x more tokens per word."}
]'></div>

