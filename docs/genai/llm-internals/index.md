---
title: "LLM Internals"
tags:
  - genai
  - llm
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# LLM Internals

## TL;DR

Every LLM call triggers a pipeline from tokenization through attention to decoding — all in milliseconds. Understanding what happens under the hood is now table stakes for frontier lab and L5+ interviews. This section covers tokenization, positional encodings, attention variants, KV-cache, mixture of experts, decoding strategies, context windows, and mechanistic interpretability.

## End-to-End Inference Pipeline

```mermaid
graph LR
    A[Text Input] --> B[Tokenize]
    B --> C[Token Embeddings]
    C --> D[Add Positional Encoding]
    D --> E[Transformer Layers]
    E --> F[Next-Token Logits]
    F --> G[Sampling / Decoding]
    G --> H[Detokenize]
    H --> I[Text Output]

    style A fill:#e1f5fe
    style I fill:#e8f5e9
```

### The Journey of a Token

1. **Tokenization**: BPE, WordPiece, or SentencePiece split raw text into subword tokens. Each token maps to an integer ID. This determines the vocabulary, affects cost (tokens ≈ billing unit), and creates artifacts (e.g., GPT struggling with character-level tasks).

2. **Embedding**: An embedding table maps token IDs to dense vectors of dimension $d_{\text{model}}$ (e.g., 4096 for Llama 2 7B).

3. **Positional Encoding**: Because attention is permutation-invariant, transformers inject position information. Modern LLMs use RoPE (Rotary Position Embedding) or ALiBi.

4. **Transformer Layers**: The core computation. Each layer applies:
   - Multi-head attention (with KV-cache during generation)
   - Feed-forward network (or Mixture of Experts)
   - Layer normalization and residual connections

5. **Logits**: The final layer projects to vocabulary size, producing a logit for each possible next token.

6. **Sampling**: A decoding strategy (greedy, top-k, top-p, temperature) selects the next token from the logit distribution.

7. **Detokenization**: Detokenization converts token IDs back to text.

## Prerequisite Self-Assessment

Before diving in, test yourself:

1. Can you explain why KV-cache exists and how much memory it consumes?
2. What's the difference between MHA, MQA, and GQA?
3. How does RoPE encode position, and why is it better than learned embeddings?
4. What is Flash Attention and why is it faster?
5. How does speculative decoding work, and when does it help?

If you can't answer 3+ of these confidently, start from the beginning and read in order.

## Recommended Reading Order

| Order | Page | Why This Order |
|-------|------|----------------|
| 1 | [Tokenization Deep Dive](tokenization-deep-dive.md) | Foundation — everything starts with tokens |
| 2 | [Positional Encodings](positional-encodings.md) | Required before understanding attention variants |
| 3 | [Attention Variants](attention-variants.md) | Core computation of every transformer layer |
| 4 | [KV-Cache](kv-cache.md) | Builds on attention understanding |
| 5 | [Decoding Strategies](decoding-strategies.md) | How output tokens are selected |
| 6 | [Context Windows](context-windows.md) | Synthesizes attention + positional encoding knowledge |
| 7 | [Mixture of Experts](mixture-of-experts.md) | Advanced — alternative to dense FFN layers |

## Pages in This Section

- [Tokenization Deep Dive](tokenization-deep-dive.md) — BPE, WordPiece, SentencePiece internals
- [Positional Encodings](positional-encodings.md) — Sinusoidal, RoPE, ALiBi, extrapolation
- [Attention Variants](attention-variants.md) — MHA, MQA, GQA, Flash Attention
- [KV-Cache](kv-cache.md) — Memory math, paged attention, compression
- [Decoding Strategies](decoding-strategies.md) — Greedy, beam search, top-k/p, speculative decoding
- [Context Windows](context-windows.md) — Sliding window, sparse attention, long-context architectures
- [Mixture of Experts](mixture-of-experts.md) — MoE architecture, routing, load balancing
- [State Space Models](state-space-models.md) — Mamba, S4, selective SSM, hardware-aware parallel scan
- [Efficient Transformers](efficient-transformers.md) — Sparse attention, FMMHA, Reformer, Longformer
- [Diffusion Language Models](diffusion-language-models.md) — Masked diffusion, MDM, D3PM, SSD-LM, autoregressive equivalence
- [Hybrid Architectures](hybrid-architectures.md) — MoE routing, grouped GEMM, expert parallelism, load balancing
