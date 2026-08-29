---
title: "GenAI from Scratch"
tags:
  - coding
  - genai
  - "difficulty: advanced"
last_reviewed: 2026-08
---

# GenAI from Scratch

## Why Implement GenAI Components?

From-scratch work turns model vocabulary into mechanisms you can inspect. Build the shortest path from text to tokens, logits, loss, gradients, and samples before tackling inference kernels, post-training, retrieval, or agent protocols. These implementations prepare you to debug, benchmark, modify papers, and explain the trade-offs—not only to pass coding rounds.

!!! tip "Use the ladder, not the catalog"
    If you are learning, complete the Core Language-Model Path in order. The remaining groups are specializations; choose one when a project or research question needs it.

## What Interviewers Are Testing

| Skill | What They're Looking For |
|-------|------------------------|
| **Algorithm design** | Can you implement a well-known algorithm correctly? |
| **Math fluency** | Do you understand the math behind the implementation? |
| **Edge cases** | Can you handle numerical instability, boundary conditions? |
| **Complexity analysis** | Do you know the time/space trade-offs? |
| **Practical awareness** | Can you connect the implementation to real-world systems? |

## Core Language-Model Path

| Page | What You'll Implement | Key Skills |
|------|----------------------|------------|
| [BPE Tokenizer](bpe-tokenizer.md) | Byte-Pair Encoding from scratch | String manipulation, algorithms |
| [Sampling Strategies](sampling-strategies.md) | Top-k, top-p, temperature | Probability distributions, sorting |
| [Mini-GPT](mini-gpt.md) | A small decoder-only language model and training loop | End-to-end tensor shapes, loss, optimization, generation |
| [KV-Cache](kv-cache.md) | Cached key-value attention | Matrix operations, autoregressive memory |
| [RoPE Encoding](rope-encoding.md) | Rotary Position Embedding | Linear algebra, relative position behavior |

Complete [attention](../implement-from-scratch/attention-mechanism.md) and a [transformer block](../implement-from-scratch/transformer-block.md) before Mini-GPT. If gradients still feel magical, build the [autograd engine](../implement-from-scratch/autograd-engine.md) first.

## Specialization Projects

### Decoding and Inference Systems

| Page | What You'll Implement | Primary question |
|---|---|---|
| [Beam Search](beam-search.md) | Beam search with length normalization | Search algorithms, dynamic programming |
| [Speculative Decoding](speculative-decoding.md) | Draft-and-verify generation | When does extra model work reduce latency? |
| [Paged Attention](paged-attention.md) | Block-managed KV memory | How does serving avoid cache fragmentation? |
| [Flash Attention](flash-attention.md) | IO-aware exact attention | Why can fewer memory transfers beat fewer operations? |
| [Triton Softmax Kernel](triton-softmax-kernel.md) | Fused GPU softmax | How do tiling, fusion, and benchmarking interact? |
| [MoE Router](moe-router.md) | Sparse expert routing | How do capacity and load balancing affect sparse compute? |

### Post-Training and Representation Learning

| Page | What You'll Implement | Primary question |
|---|---|---|
| [LoRA Layer](lora-layer.md) | Low-Rank Adaptation adapter | PyTorch, parameter efficiency |
| [DPO and GRPO Loss](dpo-grpo-loss.md) | Preference and group-relative objectives | How does the objective shape updates? |
| [Reward Model](reward-model.md) | Pairwise preference scorer | What signal does preference data identify? |
| [Process Reward Model](process-reward-model.md) | Step-level verification | When does process supervision beat outcome-only feedback? |
| [Contrastive Embeddings](contrastive-embeddings.md) | Contrastive representation training | How do negatives and temperature shape geometry? |
| [Vector Search](vector-search.md) | LSH and HNSW approximate NN | Data structures, approximation algorithms |
| [RAG Pipeline](rag-pipeline.md) | Retrieval, ranking, generation, and evaluation | Where does grounded generation fail? |

### Other Generative Models

| Page | What You'll Implement | Primary question |
|---|---|---|
| [Diffusion Sampler](diffusion-sampler.md) | Iterative denoising sampler | How do schedule and solver affect samples? |
| [Flow-Matching Sampler](flow-matching-sampler.md) | ODE-style transport sampling | How does path geometry affect integration? |
| [Byte-Level Encoder](byte-level-encoder.md) | Variable-length byte representation | What do token-free models trade away? |

### Interoperability

| Page | What You'll Implement | Primary question |
|---|---|---|
| [MCP Server](mcp-server.md) | MCP server with JSON-RPC over stdio | Protocol design, JSON-RPC, capability negotiation |
| [A2A Server](a2a-server.md) | A2A agent server with SSE streaming | HTTP servers, state machines, SSE protocol |

## Recommended Implementation Order

1. **Autograd -> attention -> transformer block** — prerequisites that expose gradient and tensor mechanics
2. **BPE tokenizer -> sampling -> Mini-GPT** — the complete path from text to a trained generator
3. **KV-cache -> RoPE -> beam or speculative decoding** — autoregressive inference behavior
4. **One specialization** — systems, post-training, retrieval, other generative models, or interoperability
5. **One measured extension** — parity tests, a baseline, controlled comparison, failure analysis, and a short report

Use the [Zero-to-Frontier Builder Track](../../study-plans/zero-to-frontier.md) when you want project gates and the research loop around these implementations.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why implement GenAI components from scratch when production systems use libraries?", "options": ["It is required for all ML jobs", "Implementing from scratch (attention, transformers, tokenization) deepens understanding of how these components work, helps you debug issues in production, and demonstrates strong fundamentals in interviews", "Libraries are not reliable", "From-scratch coding is faster"], "correct": 1, "explanation": "From-scratch implementation serves multiple purposes: (1) deep understanding - you only truly understand attention after implementing it yourself, (2) interview signal - being able to code a transformer from scratch demonstrates you understand the architecture deeply, not just API calls, (3) debugging ability - when a production model fails, understanding the internals helps you diagnose (is this a tokenization issue? attention masking bug?), and (4) research enablement - modifying architectures requires understanding implementation details. Companies like Google, Meta, and OpenAI often ask candidates to implement transformer components from scratch in coding rounds."}]'></div>
