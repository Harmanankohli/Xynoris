---
title: "Efficient Transformers"
tags:
  - genai
  - llm-internals
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Efficient Transformers

Standard Transformer attention scales as $O(n^2)$ in both compute and memory with respect to sequence length $n$, making long sequences prohibitively expensive. Efficient Transformers address this through sparse attention patterns, low-rank approximations, and memory-efficient kernels. Reformer uses locality-sensitive hashing (LSH) to group queries and keys into buckets, computing attention only within buckets. Longformer employs a combination of sliding window attention (local context) and global attention (selected positions) to achieve linear complexity. BigBird extends this with random attention edges to ensure theoretical universality. Sparse attention patterns maintain a fixed sparsity budget, typically $O(n \sqrt{n})$ or $O(n \log n)$. FMMHA (Fixed Multi-head Memory-attention) uses a learned memory matrix as a fixed-size context. These techniques enabled early long-context models before FlashAttention and SSMs became dominant. Modern efficient attention is increasingly handled by IO-aware kernels (FlashAttention) rather than sparsity patterns.

<!-- Placeholder: Full content to be written covering Reformer, Longformer, BigBird, LSH attention, sparse patterns, and FMMHA. -->
