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

???+ eli5 "🧸 Explain Like I'm 5"
    Normal Transformer attention compares every word to every other word — so doubling the sentence length quadruples the work. Efficient transformers cheat cleverly: instead of checking everyone against everyone, they only compare nearby words, or group similar words into buckets first. It's like a city where instead of every person calling every other person, each neighborhood calls its neighbors and a few city-wide broadcasters relay the big news. You get most of the information at a fraction of the cost.

<!-- Placeholder: Full content to be written covering Reformer, Longformer, BigBird, LSH attention, sparse patterns, and FMMHA. -->

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the computational complexity of standard Transformer attention with respect to sequence length?", "options": ["O(n)", "O(n log n)", "O(n²) in both compute and memory", "O(n³)"], "correct": 2, "explanation": "Standard Transformer attention scales as O(n²) in both compute and memory with respect to sequence length n. Every token attends to every other token, creating an n×n attention matrix. This quadratic scaling makes long sequences (10k+ tokens) prohibitively expensive. Efficient Transformers aim to reduce this to O(n log n) or O(n) through sparse attention patterns or approximations."}, {"question": "How does Reformer achieve efficient attention?", "options": ["By using smaller model dimensions", "By using locality-sensitive hashing (LSH) to group queries and keys into buckets, computing attention only within buckets", "By removing the attention mechanism entirely", "By quantizing all attention weights"], "correct": 1, "explanation": "Reformer uses locality-sensitive hashing (LSH) to group similar queries and keys into buckets. Attention is then computed only within each bucket, not across all tokens. This reduces the quadratic complexity to approximately O(n log n). The insight is that most attention weights are near-zero anyway; LSH identifies which tokens are likely to attend to each other without computing the full attention matrix."}, {"question": "Why have IO-aware kernels like FlashAttention become more important than sparse attention patterns for efficient Transformers?", "options": ["FlashAttention is easier to implement", "Modern efficient attention is increasingly handled by IO-aware kernels that optimize memory access patterns rather than sparsity patterns", "Sparse attention patterns don&#39;t work on modern GPUs", "FlashAttention only works for short sequences"], "correct": 1, "explanation": "Modern efficient attention is increasingly handled by IO-aware kernels (like FlashAttention) rather than sparsity patterns. FlashAttention achieves efficiency by optimizing GPU memory access — fusing operations, tiling computation, and minimizing HBM (high-bandwidth memory) reads/writes. This approach scales better to modern GPUs than sparse patterns, which introduce control flow complexity and irregular memory access. For production long-context models, FlashAttention + hardware optimization has largely superseded early sparse attention approaches."}]'></div>

<div class="flashcard-deck" data-deck-id="efficient-transformers" data-cards='[
  {"front": "What is the computational complexity of standard Transformer attention?", "back": "O(n^2) in both compute and memory with respect to sequence length n. Every token attends to every other token, creating an n x n attention matrix."},
  {"front": "How does Reformer achieve efficient attention?", "back": "It uses locality-sensitive hashing (LSH) to group similar queries and keys into buckets, computing attention only within buckets, reducing complexity to ~O(n log n)."},
  {"front": "What efficient attention methods does Longformer use?", "back": "A combination of sliding window attention (local context) and global attention (selected positions) to achieve linear complexity."},
  {"front": "Why have IO-aware kernels like FlashAttention superseded sparse patterns?", "back": "FlashAttention optimizes GPU memory access by fusing operations and tiling computation to minimize HBM reads/writes, scaling better than sparse patterns with irregular memory access."},
  {"front": "How does BigBird ensure theoretical universality with sparse attention?", "back": "It combines sliding window, global, and random attention edges to maintain the theoretical expressiveness of full attention while keeping a fixed sparsity budget."},
  {"front": "What is the key insight behind LSH attention in Reformer?", "back": "Most attention weights are near-zero. LSH identifies which tokens are likely to attend to each other without computing the full attention matrix, enabling efficient bucketing."}
]'></div>
