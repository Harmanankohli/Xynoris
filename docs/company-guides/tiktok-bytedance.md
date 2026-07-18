---
title: "TikTok / ByteDance ML Interview Guide"
tags:
  - company-guides
  - tiktok-bytedance
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# TikTok / ByteDance ML Interview Guide

ByteDance — the parent company of TikTok — is one of the highest-volume ML hirers in the world. Their recommendation system powers the famously addictive TikTok "For You" feed, and the company has invested heavily in ML infrastructure, large language models, and advertising technology. The interview process is rigorous, coding-heavy, and deeply focused on recommendation systems and large-scale ML.

???+ eli5 "🧸 Explain Like I'm 5"
    TikTok's "For You" feed is arguably the most powerful recommendation system ever built — it learns what keeps you watching after just a few videos, with no account history needed. Their interviews are coding-heavy and demand deep knowledge of recommendation systems: retrieval, ranking, feature engineering, and online learning. Expect to explain how you'd build a feed that serves a billion people while staying personalized to each one.

```mermaid
flowchart LR
  A[Application] --> B[Recruiter Screen]
  B --> C[Technical Phone]
  C --> D[Onsite]
  D --> E[Team Match]
  E --> F[Offer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "Phone Screen"
    ## Interview Process
    
    | Stage | Format | Duration | Focus |
    |-------|--------|----------|-------|
    | Recruiter Screen | Phone/Video | 30 min | Background, team fit, visa/location logistics |
    | Technical Phone Screen | Video + shared editor | 45–60 min | Coding (1–2 problems) + ML fundamentals |
    | Onsite (Virtual) | 4–6 interviews | 45–60 min each | Coding (2 rounds), ML depth, system design, hiring manager |
    | Team Match | Conversational | 30 min | Alignment with specific org (TikTok, ByteDance Research, Lemon8, etc.) |
    
    ByteDance moves fast — the process from first call to offer can be as short as 2–3 weeks. Coding rounds carry significant weight; candidates who underperform on coding are unlikely to advance regardless of ML depth.
    
    ### Technical Phone Screen
    
    A 45–60 minute interview with 1–2 coding problems and brief ML questions. The coding problems are typically LeetCode medium to medium-hard. ML questions focus on recommendation systems basics: "How does collaborative filtering work?" or "Explain the cold-start problem and how you would address it." The bar here is high — you need to solve both problems optimally with clean code.
    
    ### Hiring Manager Round
    
    A conversation about your experience, projects, and fit. ByteDance values speed, pragmatism, and impact. Expect questions about shipping ML systems under time pressure, handling ambiguous requirements, and working in a fast-moving environment.

=== "Onsite Technical"
    ### Coding Rounds (2 rounds)
    
    ByteDance's coding bar is among the highest in the industry. Each round has 2 problems (sometimes 3), and you are expected to solve both efficiently. The problems are medium to hard on LeetCode, with heavy emphasis on:
    
    - **Data structures**: Hash maps, trees, heaps, tries
    - **Algorithms**: BFS/DFS, dynamic programming, binary search, graph algorithms
    - **Code quality**: Clean, readable code with proper variable names and edge case handling
    - **Optimization**: Starting with a working solution and optimizing to the expected time/space complexity
    
    Some coding rounds may include ML-flavored problems: implementing a mini gradient descent, writing a simplified attention computation, or building a basic recommendation ranking function.
    
    ### ML Depth Round
    
    This round goes deep on recommendation systems and ML fundamentals:
    
    - **Recommendation systems**: Two-tower models, collaborative filtering, content-based filtering, multi-stage ranking (retrieval → ranking → re-ranking), feature engineering for recommendations
    - **Embedding models**: How to train user/item embeddings, negative sampling strategies, handling implicit feedback
    - **Online learning**: How models are updated in real-time as new user interactions arrive — this is critical at ByteDance's scale where the data distribution shifts rapidly
    - **Feature engineering**: Real-time features (last N interactions), cross features, contextual features (time, device, location)
    - **Evaluation**: Offline metrics (AUC, NDCG, CTR) vs online metrics (engagement, retention), A/B testing at scale
    
    ## Key Technical Topics
    
    ### Monolith and Online Learning
    
    ByteDance's internal recommendation system (often referenced as "Monolith" in their published papers) pioneered online learning at scale. Key concepts:
    
    - **Real-time model updates**: The model is updated continuously as new interactions arrive, not retrained from scratch daily. This allows the system to adapt to trending content within minutes.
    - **Collision-less embeddings**: Using a hash-based embedding table that avoids hash collisions for high-cardinality features (user IDs, video IDs). This is critical when you have billions of unique entities.
    - **Incremental updates**: Only the embeddings and parameters that received gradient updates are synced to serving, reducing the cost of model updates.
    - **Entire space exploration**: Online learning enables the system to explore new content quickly — a video uploaded minutes ago can start receiving distribution if early engagement signals are positive.
    
    ### Recommendation System Architecture
    
    ByteDance's recommendation stack is multi-stage:
    
    1. **Candidate generation**: Retrieve thousands of candidates from a corpus of millions using lightweight models (two-tower, item-based collaborative filtering).
    2. **Pre-ranking**: A lightweight model to filter candidates to a few hundred, using features like user-item embedding similarity.
    3. **Ranking**: A heavy model (often a large transformer-based architecture) that scores the remaining candidates using rich features.
    4. **Re-ranking**: Business logic layer — diversity, freshness, deduplication, creator-level fairness.
    5. **Mixing**: Interleaving organic content with ads, balancing engagement with monetization.
    
    ### Scale Considerations
    
    ByteDance operates at extraordinary scale:
    
    - Hundreds of millions of daily active users on TikTok alone
    - Billions of items in the candidate pool
    - Millions of new items uploaded daily
    - Sub-100ms latency requirements for feed loading
    - Thousands of concurrent A/B experiments
    
    This means you should think about: distributed training on massive datasets, real-time feature serving, model serving latency optimization, and experiment infrastructure.
    
    ### Coding Preparation Strategy
    
    Given the high coding bar, your preparation should include:
    
    - 200+ LeetCode problems with focus on medium/hard
    - Practice solving 2 medium problems in 30 minutes (speed matters)
    - Graph algorithms: BFS, DFS, topological sort, union-find
    - Dynamic programming: 1D and 2D DP, interval DP
    - Binary search: standard and on answer space
    - Hash map patterns: two-sum variants, grouping, counting
    
    ### LLM Architecture & Inference
    
    Transformer internals (self-attention, positional encoding, layer normalization), FlashAttention, KV cache mechanics, tokenization methods (BPE vs WordPiece), and why decoder-only architectures dominate modern LLMs. See [KV Cache](../genai/llm-internals/kv-cache.md) and [Continuous Batching](../genai/inference-optimization/continuous-batching.md).
    
    ### LLM-Augmented Recommendations
    
    Using LLM embeddings as features in the recommendation pipeline, content understanding with LLMs (video summarization, tagging), and hybrid architectures that combine traditional recsys with LLM reasoning. See [Embedding Models](../genai/rag/embedding-models.md).
    
    ### GenAI System Design
    
    Handling traffic spikes for LLM serving, quantization for inference cost reduction, model routing and distillation, and cost vs quality tradeoffs. See [Quantization](../genai/inference-optimization/quantization.md) and [Model Routing](../genai/production-patterns/model-routing.md).
    
    ## Preparation Checklist
    
    - [ ] Complete 200+ LeetCode problems (medium/hard, focus on speed)
    - [ ] Practice solving 2 medium problems in 30 minutes consistently
    - [ ] Study recommendation systems: collaborative filtering, two-tower models, multi-stage ranking
    - [ ] Read the Monolith paper: "Monolith: Real Time Recommendation System With Collisionless Embedding Table"
    - [ ] Understand online learning and real-time model updates
    - [ ] Study feature engineering for recommendations: real-time features, cross features, embeddings
    - [ ] Practice ML system design focused on recommendation systems at scale
    - [ ] Review A/B testing methodology and metric design
    - [ ] Prepare to discuss large-scale data processing and model serving
    - [ ] Study LLM architecture: FlashAttention, KV cache, tokenization methods, decoder-only dominance
    - [ ] Understand how LLM embeddings can augment recommendation systems
    - [ ] Review GenAI system design: traffic spike handling, quantization, model routing
    - [ ] Practice implementing attention mechanisms and tokenizer logic from scratch
    
    ## Resources
    
    - [Monolith: Real Time Recommendation System With Collisionless Embedding Table (ByteDance)](https://arxiv.org/abs/2209.07663)
    - [Deep Neural Networks for YouTube Recommendations (Covington et al.)](https://research.google.com/pubs/archive/45530)
    - [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations (Yi et al.)](https://research.google/pubs/pub48840/)
    - [TikTok Engineering Blog](https://engineering.tiktok.com/)
    - [ByteDance Research](https://research.bytedance.com/)
    - [FlashAttention: Fast and Memory-Efficient Exact Attention (Dao et al.)](https://arxiv.org/abs/2205.14135)

=== "System Design"
    ### System Design Round
    
    ByteDance's system design rounds focus on recommendation and feed ranking at massive scale:
    
    - Design the TikTok For You feed ranking system
    - Design a real-time recommendation system that handles billions of items and hundreds of millions of users
    - Design an ad targeting system that optimizes for both relevance and revenue
    - Design a content understanding pipeline that processes millions of new videos daily
    
    You should be comfortable discussing: multi-stage ranking architectures, real-time feature computation, A/B testing infrastructure, and the tradeoffs between model complexity and serving latency.

=== "Behavioral"
    ### GenAI / LLM-Specific Roles
    
    ByteDance Research and Doubao (ByteDance's ChatGPT competitor in China) teams have dedicated LLM-focused interview rounds. TikTok product roles increasingly blend recommendation systems with LLM features — for example, LLM-augmented recommendations where language model embeddings and reasoning enhance the traditional recsys pipeline.
    
    LLM-focused questions are now regularly reported in interviews:
    
    - **Architecture**: FlashAttention, KV cache mechanics, encoder-only vs decoder-only vs encoder-decoder (and why decoder-only dominates at scale)
    - **Tokenization**: BPE vs WordPiece vs character-level tradeoffs
    - **Coding**: Implementing attention mechanisms from scratch, building a simplified tokenizer, writing KV cache update logic
    
    If you are targeting a GenAI-adjacent role, prepare for these topics at the same depth you would prepare recommendation system fundamentals.
    
    ## What They Value
    
    - **Coding speed and quality**: ByteDance puts more weight on coding than most companies. You need to solve problems quickly and correctly.
    - **Practical ML depth**: Understanding of recommendation systems, online learning, and feature engineering — not just theory.
    - **Scale thinking**: Experience with systems that serve millions of users or process billions of data points.
    - **Pragmatism**: ByteDance moves fast and values candidates who can ship working systems quickly, not just design perfect ones.
    
    ## Frequently Asked Questions
    
    **What is the difference between TikTok and ByteDance interviews?**
    TikTok (the product org) focuses more on recommendation systems, feed ranking, and content understanding. ByteDance Research focuses more on foundational ML, LLMs, and computer vision. The coding bar is the same across both.
    
    **How important is recommendation system experience?**
    Very important for TikTok roles. If you do not have direct recsys experience, study the fundamentals thoroughly: collaborative filtering, embedding models, multi-stage ranking, and evaluation metrics.
    
    **Does ByteDance sponsor visas?**
    Yes, ByteDance sponsors H-1B and other work visas for US-based roles. They also have significant engineering presence in Singapore, London, and other international offices.
    
    **What is the compensation like?**
    ByteDance offers competitive base salaries plus annual bonuses and RSUs (in ByteDance, not publicly traded). Total compensation is competitive with FAANG, though RSU liquidity is limited since ByteDance is private.
    
    **How does the work culture compare to other tech companies?**
    ByteDance is known for a fast-paced, results-oriented culture. The pace is faster than most FAANG companies, with shorter project cycles and quicker shipping cadence. This can be energizing or exhausting depending on your preferences.
    
    ## Knowledge Check
    
    <div class="quiz" data-questions='[{"question": "What is the key innovation of ByteDance’s Monolith recommendation system?", "options": ["Using only collaborative filtering without neural networks", "Collisionless embedding tables with real-time online learning, allowing the model to adapt to new content within minutes", "Offline batch retraining on a daily schedule", "Using a single-stage ranking model instead of multi-stage"], "correct": 1, "explanation": "Monolith introduced collisionless embedding tables (using hash-based lookup that avoids collisions for high-cardinality features) combined with real-time online learning. This allows the system to continuously update model parameters as new interactions arrive, adapting to trending content within minutes rather than waiting for a daily retrain cycle."}, {"question": "Why does ByteDance use a multi-stage ranking architecture (retrieval → pre-ranking → ranking → re-ranking)?", "options": ["It is simpler to implement than a single-stage model", "It allows progressively more expensive models to score a progressively smaller set of candidates, balancing quality with latency", "It was copied from Google and has no specific advantage", "A single model could not handle the data volume"], "correct": 1, "explanation": "With millions of items in the corpus, scoring every item with a heavy model is computationally infeasible within latency constraints. The multi-stage architecture uses cheap models to filter millions to thousands (retrieval), then to hundreds (pre-ranking), then applies expensive models to the remaining candidates (ranking). Each stage is a trade-off between model complexity and candidate volume."}, {"question": "What makes ByteDance’s coding bar different from other FAANG companies?", "options": ["They only ask easy problems", "They expect higher speed — solving 2 medium problems in 30 minutes with clean code, plus occasional ML-flavored coding problems", "They do not ask coding questions", "They focus exclusively on system design"], "correct": 1, "explanation": "ByteDance is known for having one of the highest coding bars in the industry. Each coding round typically has 2 problems (sometimes 3), and you are expected to solve both efficiently. The emphasis is on speed, correctness, and code quality. Some rounds include ML-flavored problems like implementing gradient descent or a simplified attention mechanism."},{"question": "What problem does FlashAttention solve in transformer inference?", "options": ["It reduces the number of attention heads in the model", "It computes exact attention without materializing the full N-by-N attention matrix in GPU memory, reducing memory usage from O(N^2) to O(N)", "It replaces attention with a simpler linear operation", "It only works for encoder-only models"], "correct": 1, "explanation": "FlashAttention computes exact attention by tiling the computation and avoiding materialization of the full attention matrix in HBM. This reduces memory usage from O(N^2) to O(N) and improves throughput by leveraging GPU memory hierarchy (SRAM vs HBM) more efficiently."},{"question": "Why does the decoder-only architecture dominate modern LLM design even for tasks that are not pure generation?", "options": ["Decoder-only models are smaller and cheaper to train", "The causal attention mask enables efficient autoregressive generation, and with enough scale, decoder-only models match or exceed encoder-only models on understanding tasks while supporting both input processing and generation", "Encoder-decoder models cannot handle long contexts", "Decoder-only is the only architecture that supports multi-modal inputs"], "correct": 1, "explanation": "Decoder-only models have become dominant because the causal attention mask enables efficient autoregressive generation while scaling laws show that with sufficient model size, they match encoder-only models on understanding tasks. This dual capability (understanding + generation) with a single architecture simplifies deployment and training."}]'></div>

### Technical Phone Screen

A 45–60 minute interview with 1–2 coding problems and brief ML questions. The coding problems are typically LeetCode medium to medium-hard. ML questions focus on recommendation systems basics: "How does collaborative filtering work?" or "Explain the cold-start problem and how you would address it." The bar here is high — you need to solve both problems optimally with clean code.

### Coding Rounds (2 rounds)

ByteDance's coding bar is among the highest in the industry. Each round has 2 problems (sometimes 3), and you are expected to solve both efficiently. The problems are medium to hard on LeetCode, with heavy emphasis on:

- **Data structures**: Hash maps, trees, heaps, tries
- **Algorithms**: BFS/DFS, dynamic programming, binary search, graph algorithms
- **Code quality**: Clean, readable code with proper variable names and edge case handling
- **Optimization**: Starting with a working solution and optimizing to the expected time/space complexity

Some coding rounds may include ML-flavored problems: implementing a mini gradient descent, writing a simplified attention computation, or building a basic recommendation ranking function.

### ML Depth Round

This round goes deep on recommendation systems and ML fundamentals:

- **Recommendation systems**: Two-tower models, collaborative filtering, content-based filtering, multi-stage ranking (retrieval → ranking → re-ranking), feature engineering for recommendations
- **Embedding models**: How to train user/item embeddings, negative sampling strategies, handling implicit feedback
- **Online learning**: How models are updated in real-time as new user interactions arrive — this is critical at ByteDance's scale where the data distribution shifts rapidly
- **Feature engineering**: Real-time features (last N interactions), cross features, contextual features (time, device, location)
- **Evaluation**: Offline metrics (AUC, NDCG, CTR) vs online metrics (engagement, retention), A/B testing at scale

### System Design Round

ByteDance's system design rounds focus on recommendation and feed ranking at massive scale:

- Design the TikTok For You feed ranking system
- Design a real-time recommendation system that handles billions of items and hundreds of millions of users
- Design an ad targeting system that optimizes for both relevance and revenue
- Design a content understanding pipeline that processes millions of new videos daily

You should be comfortable discussing: multi-stage ranking architectures, real-time feature computation, A/B testing infrastructure, and the tradeoffs between model complexity and serving latency.

### Hiring Manager Round

A conversation about your experience, projects, and fit. ByteDance values speed, pragmatism, and impact. Expect questions about shipping ML systems under time pressure, handling ambiguous requirements, and working in a fast-moving environment.

### GenAI / LLM-Specific Roles

ByteDance Research and Doubao (ByteDance's ChatGPT competitor in China) teams have dedicated LLM-focused interview rounds. TikTok product roles increasingly blend recommendation systems with LLM features — for example, LLM-augmented recommendations where language model embeddings and reasoning enhance the traditional recsys pipeline.

LLM-focused questions are now regularly reported in interviews:

- **Architecture**: FlashAttention, KV cache mechanics, encoder-only vs decoder-only vs encoder-decoder (and why decoder-only dominates at scale)
- **Tokenization**: BPE vs WordPiece vs character-level tradeoffs
- **Coding**: Implementing attention mechanisms from scratch, building a simplified tokenizer, writing KV cache update logic

If you are targeting a GenAI-adjacent role, prepare for these topics at the same depth you would prepare recommendation system fundamentals.

## Key Technical Topics

### Monolith and Online Learning

ByteDance's internal recommendation system (often referenced as "Monolith" in their published papers) pioneered online learning at scale. Key concepts:

- **Real-time model updates**: The model is updated continuously as new interactions arrive, not retrained from scratch daily. This allows the system to adapt to trending content within minutes.
- **Collision-less embeddings**: Using a hash-based embedding table that avoids hash collisions for high-cardinality features (user IDs, video IDs). This is critical when you have billions of unique entities.
- **Incremental updates**: Only the embeddings and parameters that received gradient updates are synced to serving, reducing the cost of model updates.
- **Entire space exploration**: Online learning enables the system to explore new content quickly — a video uploaded minutes ago can start receiving distribution if early engagement signals are positive.

### Recommendation System Architecture

ByteDance's recommendation stack is multi-stage:

1. **Candidate generation**: Retrieve thousands of candidates from a corpus of millions using lightweight models (two-tower, item-based collaborative filtering).
2. **Pre-ranking**: A lightweight model to filter candidates to a few hundred, using features like user-item embedding similarity.
3. **Ranking**: A heavy model (often a large transformer-based architecture) that scores the remaining candidates using rich features.
4. **Re-ranking**: Business logic layer — diversity, freshness, deduplication, creator-level fairness.
5. **Mixing**: Interleaving organic content with ads, balancing engagement with monetization.

### Scale Considerations

ByteDance operates at extraordinary scale:

- Hundreds of millions of daily active users on TikTok alone
- Billions of items in the candidate pool
- Millions of new items uploaded daily
- Sub-100ms latency requirements for feed loading
- Thousands of concurrent A/B experiments

This means you should think about: distributed training on massive datasets, real-time feature serving, model serving latency optimization, and experiment infrastructure.

### Coding Preparation Strategy

Given the high coding bar, your preparation should include:

- 200+ LeetCode problems with focus on medium/hard
- Practice solving 2 medium problems in 30 minutes (speed matters)
- Graph algorithms: BFS, DFS, topological sort, union-find
- Dynamic programming: 1D and 2D DP, interval DP
- Binary search: standard and on answer space
- Hash map patterns: two-sum variants, grouping, counting

### LLM Architecture & Inference

Transformer internals (self-attention, positional encoding, layer normalization), FlashAttention, KV cache mechanics, tokenization methods (BPE vs WordPiece), and why decoder-only architectures dominate modern LLMs. See [KV Cache](../genai/llm-internals/kv-cache.md) and [Continuous Batching](../genai/inference-optimization/continuous-batching.md).

### LLM-Augmented Recommendations

Using LLM embeddings as features in the recommendation pipeline, content understanding with LLMs (video summarization, tagging), and hybrid architectures that combine traditional recsys with LLM reasoning. See [Embedding Models](../genai/rag/embedding-models.md).

### GenAI System Design

Handling traffic spikes for LLM serving, quantization for inference cost reduction, model routing and distillation, and cost vs quality tradeoffs. See [Quantization](../genai/inference-optimization/quantization.md) and [Model Routing](../genai/production-patterns/model-routing.md).

## What They Value

- **Coding speed and quality**: ByteDance puts more weight on coding than most companies. You need to solve problems quickly and correctly.
- **Practical ML depth**: Understanding of recommendation systems, online learning, and feature engineering — not just theory.
- **Scale thinking**: Experience with systems that serve millions of users or process billions of data points.
- **Pragmatism**: ByteDance moves fast and values candidates who can ship working systems quickly, not just design perfect ones.

## Frequently Asked Questions

**What is the difference between TikTok and ByteDance interviews?**
TikTok (the product org) focuses more on recommendation systems, feed ranking, and content understanding. ByteDance Research focuses more on foundational ML, LLMs, and computer vision. The coding bar is the same across both.

**How important is recommendation system experience?**
Very important for TikTok roles. If you do not have direct recsys experience, study the fundamentals thoroughly: collaborative filtering, embedding models, multi-stage ranking, and evaluation metrics.

**Does ByteDance sponsor visas?**
Yes, ByteDance sponsors H-1B and other work visas for US-based roles. They also have significant engineering presence in Singapore, London, and other international offices.

**What is the compensation like?**
ByteDance offers competitive base salaries plus annual bonuses and RSUs (in ByteDance, not publicly traded). Total compensation is competitive with FAANG, though RSU liquidity is limited since ByteDance is private.

**How does the work culture compare to other tech companies?**
ByteDance is known for a fast-paced, results-oriented culture. The pace is faster than most FAANG companies, with shorter project cycles and quicker shipping cadence. This can be energizing or exhausting depending on your preferences.

## Preparation Checklist

- [ ] Complete 200+ LeetCode problems (medium/hard, focus on speed)
- [ ] Practice solving 2 medium problems in 30 minutes consistently
- [ ] Study recommendation systems: collaborative filtering, two-tower models, multi-stage ranking
- [ ] Read the Monolith paper: "Monolith: Real Time Recommendation System With Collisionless Embedding Table"
- [ ] Understand online learning and real-time model updates
- [ ] Study feature engineering for recommendations: real-time features, cross features, embeddings
- [ ] Practice ML system design focused on recommendation systems at scale
- [ ] Review A/B testing methodology and metric design
- [ ] Prepare to discuss large-scale data processing and model serving
- [ ] Study LLM architecture: FlashAttention, KV cache, tokenization methods, decoder-only dominance
- [ ] Understand how LLM embeddings can augment recommendation systems
- [ ] Review GenAI system design: traffic spike handling, quantization, model routing
- [ ] Practice implementing attention mechanisms and tokenizer logic from scratch

## Resources

- [Monolith: Real Time Recommendation System With Collisionless Embedding Table (ByteDance)](https://arxiv.org/abs/2209.07663)
- [Deep Neural Networks for YouTube Recommendations (Covington et al.)](https://research.google.com/pubs/archive/45530)
- [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations (Yi et al.)](https://research.google/pubs/pub48840/)
- [TikTok Engineering Blog](https://engineering.tiktok.com/)
- [ByteDance Research](https://research.bytedance.com/)
- [FlashAttention: Fast and Memory-Efficient Exact Attention (Dao et al.)](https://arxiv.org/abs/2205.14135)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key innovation of ByteDance’s Monolith recommendation system?", "options": ["Using only collaborative filtering without neural networks", "Collisionless embedding tables with real-time online learning, allowing the model to adapt to new content within minutes", "Offline batch retraining on a daily schedule", "Using a single-stage ranking model instead of multi-stage"], "correct": 1, "explanation": "Monolith introduced collisionless embedding tables (using hash-based lookup that avoids collisions for high-cardinality features) combined with real-time online learning. This allows the system to continuously update model parameters as new interactions arrive, adapting to trending content within minutes rather than waiting for a daily retrain cycle."}, {"question": "Why does ByteDance use a multi-stage ranking architecture (retrieval → pre-ranking → ranking → re-ranking)?", "options": ["It is simpler to implement than a single-stage model", "It allows progressively more expensive models to score a progressively smaller set of candidates, balancing quality with latency", "It was copied from Google and has no specific advantage", "A single model could not handle the data volume"], "correct": 1, "explanation": "With millions of items in the corpus, scoring every item with a heavy model is computationally infeasible within latency constraints. The multi-stage architecture uses cheap models to filter millions to thousands (retrieval), then to hundreds (pre-ranking), then applies expensive models to the remaining candidates (ranking). Each stage is a trade-off between model complexity and candidate volume."}, {"question": "What makes ByteDance’s coding bar different from other FAANG companies?", "options": ["They only ask easy problems", "They expect higher speed — solving 2 medium problems in 30 minutes with clean code, plus occasional ML-flavored coding problems", "They do not ask coding questions", "They focus exclusively on system design"], "correct": 1, "explanation": "ByteDance is known for having one of the highest coding bars in the industry. Each coding round typically has 2 problems (sometimes 3), and you are expected to solve both efficiently. The emphasis is on speed, correctness, and code quality. Some rounds include ML-flavored problems like implementing gradient descent or a simplified attention mechanism."},{"question": "What problem does FlashAttention solve in transformer inference?", "options": ["It reduces the number of attention heads in the model", "It computes exact attention without materializing the full N-by-N attention matrix in GPU memory, reducing memory usage from O(N^2) to O(N)", "It replaces attention with a simpler linear operation", "It only works for encoder-only models"], "correct": 1, "explanation": "FlashAttention computes exact attention by tiling the computation and avoiding materialization of the full attention matrix in HBM. This reduces memory usage from O(N^2) to O(N) and improves throughput by leveraging GPU memory hierarchy (SRAM vs HBM) more efficiently."},{"question": "Why does the decoder-only architecture dominate modern LLM design even for tasks that are not pure generation?", "options": ["Decoder-only models are smaller and cheaper to train", "The causal attention mask enables efficient autoregressive generation, and with enough scale, decoder-only models match or exceed encoder-only models on understanding tasks while supporting both input processing and generation", "Encoder-decoder models cannot handle long contexts", "Decoder-only is the only architecture that supports multi-modal inputs"], "correct": 1, "explanation": "Decoder-only models have become dominant because the causal attention mask enables efficient autoregressive generation while scaling laws show that with sufficient model size, they match encoder-only models on understanding tasks. This dual capability (understanding + generation) with a single architecture simplifies deployment and training."}]'></div>

<div class="flashcard-deck" data-deck-id="tiktok-bytedance" data-cards='[
  {"front": "What is the key innovation of ByteDance's Monolith recommendation system?", "back": "Collisionless embedding tables with real-time online learning, allowing the model to adapt to new content within minutes rather than waiting for daily retraining."},
  {"front": "Why does ByteDance use a multi-stage ranking architecture?", "back": "It allows progressively more expensive models to score a progressively smaller set of candidates — from millions to thousands to hundreds — balancing quality with latency."},
  {"front": "What makes ByteDance's coding bar different from other FAANG companies?", "back": "Higher speed expected — solving 2 medium problems in 30 minutes with clean code, plus occasional ML-flavored coding problems."},
  {"front": "What is ByteDance's approach to online learning in recommendations?", "back": "Models are updated continuously as new interactions arrive using incremental updates, collisionless embeddings, and entire space exploration for new content."},
  {"front": "What LLM topics are tested for GenAI-adjacent roles at ByteDance?", "back": "FlashAttention, KV cache mechanics, decoder-only dominance, tokenization (BPE vs WordPiece), and implementing attention mechanisms from scratch."},
  {"front": "What are the stages of ByteDance's recommendation pipeline?", "back": "Candidate generation, pre-ranking, ranking, re-ranking (diversity/freshness), and mixing (organic and ads)."},
  {"front": "How does ByteDance compensate compared to FAANG?", "back": "Competitive base salary plus annual bonuses and RSUs. RSU liquidity is limited since ByteDance is private."}
]'></div>
