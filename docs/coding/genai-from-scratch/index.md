---
title: "GenAI from Scratch"
tags:
  - coding
  - genai
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# GenAI from Scratch: Implement from Scratch

## Why Implement GenAI Components?

Coding rounds now ask candidates to implement BPE tokenizers, KV-cache, sampling strategies, LoRA layers, and approximate nearest neighbor search — distinct from the traditional ML implementations (linear regression, decision trees, neural networks) in the existing section. Implementing these from scratch demonstrates deep understanding of how LLMs actually work under the hood.

## What Interviewers Are Testing

| Skill | What They're Looking For |
|-------|------------------------|
| **Algorithm design** | Can you implement a well-known algorithm correctly? |
| **Math fluency** | Do you understand the math behind the implementation? |
| **Edge cases** | Can you handle numerical instability, boundary conditions? |
| **Complexity analysis** | Do you know the time/space trade-offs? |
| **Practical awareness** | Can you connect the implementation to real-world systems? |

## Pages in This Section

| Page | What You'll Implement | Key Skills |
|------|----------------------|------------|
| [BPE Tokenizer](bpe-tokenizer.md) | Byte-Pair Encoding from scratch | String manipulation, algorithms |
| [KV-Cache](kv-cache.md) | Cached key-value attention | Matrix operations, memory management |
| [Sampling Strategies](sampling-strategies.md) | Top-k, top-p, temperature | Probability distributions, sorting |
| [Beam Search](beam-search.md) | Beam search with length normalization | Search algorithms, dynamic programming |
| [RoPE Encoding](rope-encoding.md) | Rotary Position Embedding | Linear algebra, rotation matrices |
| [LoRA Layer](lora-layer.md) | Low-Rank Adaptation adapter | PyTorch, parameter efficiency |
| [Vector Search](vector-search.md) | LSH and HNSW approximate NN | Data structures, approximation algorithms |
| [MCP Server](mcp-server.md) | MCP server with JSON-RPC over stdio | Protocol design, JSON-RPC, capability negotiation |
| [A2A Server](a2a-server.md) | A2A agent server with SSE streaming | HTTP servers, state machines, SSE protocol |
| [Flash Attention & Triton Kernel](triton-softmax-kernel.md) | Flash Attention forward pass in Triton | GPU programming, tiling, online softmax |

## Recommended Implementation Order

1. **BPE Tokenizer** — standalone, no ML dependencies
2. **Sampling Strategies** — pure math, numpy only
3. **Beam Search** — builds on sampling understanding
4. **KV-Cache** — requires attention mechanism understanding
5. **RoPE Encoding** — requires linear algebra
6. **LoRA Layer** — requires PyTorch, builds on transformer knowledge
7. **Vector Search** — independent, data structures focus
8. **MCP Server** — protocol design, JSON-RPC, stdio transport
9. **A2A Server** — HTTP servers, state machines, SSE streaming
