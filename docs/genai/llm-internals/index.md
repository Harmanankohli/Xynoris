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

```mermaid
flowchart LR
    LLM["LLM Internals"]

    subgraph Foundations
        T[Tokenization]
        PE[Positional Encodings]
    end

    subgraph Core["Core Mechanisms"]
        AV[Attention Variants]
        KV[KV-Cache]
        DS[Decoding Strategies]
    end

    subgraph Scale["Scale & Efficiency"]
        CW[Context Windows]
        MoE[Mixture of Experts]
    end

    subgraph Advanced["Advanced Topics"]
        SSM[State Space Models]
        ET[Efficient Transformers]
        DLM[Diffusion Language Models]
    end

    LLM --> Foundations
    LLM --> Core
    LLM --> Scale
    LLM --> Advanced

linkStyle default stroke:#888,stroke-width:1.5px;
```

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

linkStyle default stroke:#888,stroke-width:1.5px;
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

<div class="topic-nav" data-graph='{"current":{"id":"llm-internals","label":"LLM Internals","url":"./"},"related":[{"id":"genai-index","label":"GenAI Overview","url":"../index.md","desc":"Full GenAI section map"},{"id":"transformers","label":"Transformers","url":"../../deep-learning/architectures/transformers.md","desc":"Architecture deep dive"},{"id":"attention-mechanisms","label":"Attention Mechanisms","url":"../../deep-learning/architectures/attention-mechanisms.md","desc":"MHA, MQA, GQA, Flash Attention"},{"id":"inference-optimization","label":"Inference Optimization","url":"../inference-optimization/index.md","desc":"vLLM, speculative decoding, quantization"},{"id":"rag","label":"RAG","url":"../rag/rag-fundamentals.md","desc":"Retrieval-Augmented Generation"},{"id":"positional-encodings","label":"Positional Encodings","url":"positional-encodings.md","desc":"RoPE, ALiBi, sinusoidal"},{"id":"kv-cache","label":"KV-Cache","url":"kv-cache.md","desc":"Memory math, paged attention, compression"}]}'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the purpose of the KV-cache in transformer inference?", "options": ["To store training gradients", "To cache previously computed key and value matrices during autoregressive generation, avoiding redundant computation", "To compress model weights during inference", "To store the embedding table"], "correct": 1, "explanation": "During autoregressive generation, each token attends to all previous tokens. Without KV-cache, the model would recompute keys and values for all past tokens at each step. KV-cache stores these previously computed K and V matrices, trading memory for speed. This is why long-context inference is memory-bound: the KV-cache grows linearly with sequence length."}, {"question": "Why is understanding tokenization critical for production LLM applications?", "options": ["It only affects model training, not inference", "Tokenization determines vocabulary, affects billing costs (tokens are the billing unit), and creates artifacts that impact task performance", "It&#39;s only relevant for multilingual models", "Tokenization has been solved and requires no further consideration"], "correct": 1, "explanation": "Tokenization is foundational: it determines the vocabulary size (affecting model capacity and speed), it&#39;s the billing unit for API costs (GPT-4 charges per token), and it creates artifacts that affect performance (e.g., GPT models struggle with character-level tasks because BPE tokenization merges characters into subwords). Understanding how your model tokenizes inputs is essential for cost optimization and debugging unexpected behavior."}, {"question": "What distinguishes RoPE (Rotary Position Embedding) from learned positional embeddings?", "options": ["RoPE is simpler and faster to compute", "RoPE encodes relative positions through rotation in the complex plane, enabling better length extrapolation", "RoPE only works with MHA, not MQA or GQA", "RoPE is only used in small models"], "correct": 1, "explanation": "RoPE encodes position by rotating query and key vectors in the complex plane before computing attention. This creates a mathematical relationship where relative positions are preserved through dot products. Unlike learned embeddings (which struggle to generalize beyond training lengths), RoPE naturally handles longer sequences through its geometric properties. Most modern LLMs (Llama, PaLM) use RoPE for its superior extrapolation capabilities."}]'></div>
