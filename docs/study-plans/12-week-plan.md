---
title: "12-Week Relaxed Study Plan"
tags:
  - study-plans
  - relaxed-plan
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# 12-Week Relaxed Study Plan

For candidates who want to build from fundamentals, have limited daily study time, or prefer a deeper learning pace. Week-by-week structure with extra time for reading papers, building projects, and reinforcing concepts.

**Time commitment:** 2-3 hours/day, 5-6 days/week

    ???+ eli5 "🧸 Explain Like I'm 5"
        The 12-week plan is for candidates who are starting earlier or prefer a sustainable, lower-intensity pace. The extra time allows you to actually build things — implement algorithms from scratch, read foundational papers, work through projects — which creates deeper understanding than cramming. This is the plan to use if you're earlier in your career or interviewing for research-heavy roles that test conceptual depth.

```mermaid
graph TD
    Math[Math Foundations] --> ML[ML Fundamentals<br/>Weeks 1-3]
    ML --> DL[Deep Learning<br/>Weeks 4-5]
    DL --> NLP[NLP & GenAI<br/>Weeks 6-8]
    ML --> SD[System Design<br/>Weeks 9-10]
    DL --> SD
    SD --> Final[Coding & Mock<br/>Weeks 11-12]
    NLP --> Final

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "Week-by-Week"
    ## Weeks 1-3: ML Fundamentals
    
    ### Week 1 — Supervised Learning Core
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 1** | Linear Regression | [Linear Regression](../ml-fundamentals/supervised-learning/linear-regression.md), [NumPy Essentials](../coding/python-for-ml/numpy-essentials.md) |
    | **Day 2** | Logistic Regression | [Logistic Regression](../ml-fundamentals/supervised-learning/logistic-regression.md), implement linear regression from scratch ([guide](../coding/implement-from-scratch/linear-regression.md)) |
    | **Day 3** | Evaluation | [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md), [Regression Metrics](../ml-fundamentals/evaluation-metrics/regression-metrics.md) |
    | **Day 4** | Decision Trees | [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md) |
    | **Day 5** | Ensemble Methods | [Gradient Boosting](../ml-fundamentals/supervised-learning/gradient-boosting.md), implement decision tree from scratch ([guide](../coding/implement-from-scratch/decision-tree.md)) |
    | **Day 6** | Practice & Review | 3 LeetCode easy problems, review the week's material from memory |
    
    **Week 1 Checkpoint:** Can you explain linear vs logistic regression and when to use each? Can you implement gradient descent for linear regression?
    
    ### Week 2 — More Supervised + Feature Engineering
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 7** | SVMs | [SVMs](../ml-fundamentals/supervised-learning/svms.md), practice explaining the kernel trick |
    | **Day 8** | Naive Bayes | [Naive Bayes](../ml-fundamentals/supervised-learning/naive-bayes.md), [Probabilistic Foundations](../ml-fundamentals/probabilistic-foundations.md) |
    | **Day 9** | Feature Engineering I | [Feature Selection](../ml-fundamentals/feature-engineering/feature-selection.md), [Feature Transformation](../ml-fundamentals/feature-engineering/feature-transformation.md) |
    | **Day 10** | Feature Engineering II | [Handling Missing Data](../ml-fundamentals/feature-engineering/handling-missing-data.md), [Encoding Categorical](../ml-fundamentals/feature-engineering/encoding-categorical.md) |
    | **Day 11** | Model Selection | [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md), [Regularization](../ml-fundamentals/regularization.md), [Causal Inference](../ml-fundamentals/causal-inference/causal-inference-fundamentals.md) |
    | **Day 12** | Cross-Validation | [Cross-Validation](../ml-fundamentals/cross-validation.md), [Hyperparameter Tuning](../ml-fundamentals/hyperparameter-tuning.md) |
    
    **Practice this week:** 2 LeetCode easy problems per day, focus on arrays and strings.
    
    **Week 2 Checkpoint:** Can you explain the bias-variance tradeoff and how regularization addresses it? Can you list 3 ways to handle missing data and when each is appropriate?
    
    ### Week 3 — Unsupervised + Python for ML
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 13** | Clustering | [Clustering](../ml-fundamentals/unsupervised-learning/clustering.md), implement k-means from scratch ([guide](../coding/implement-from-scratch/kmeans.md)) |
    | **Day 14** | Dimensionality Reduction | [Dimensionality Reduction](../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md), [Anomaly Detection](../ml-fundamentals/unsupervised-learning/anomaly-detection.md) |
    | **Day 15** | Python for ML | [Pandas Essentials](../coding/python-for-ml/pandas-essentials.md), [Scikit-learn Patterns](../coding/python-for-ml/scikit-learn-patterns.md) |
    | **Day 16** | Ranking & Calibration | [Ranking Metrics](../ml-fundamentals/evaluation-metrics/ranking-metrics.md), [Calibration](../ml-fundamentals/evaluation-metrics/calibration.md) |
    | **Day 17** | DSA Basics | [Arrays & Hashing](../coding/dsa-patterns/arrays-and-hashing/index.md), [Binary Search](../coding/dsa-patterns/binary-search/index.md) |
    | **Day 18** | Review & Practice | 3 LeetCode easy/medium problems, review all ML fundamentals from memory |
    
    **Week 3 Checkpoint:** Can you explain k-means, PCA, and when to use clustering vs dimensionality reduction? Are you comfortable with pandas and scikit-learn basics?
    
    ---
    
    ## Weeks 4-5: Deep Learning
    
    ### Week 4 — Neural Network Fundamentals
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 19** | NN Basics | [Perceptrons & MLPs](../deep-learning/neural-network-basics/perceptrons-mlps.md), [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md) |
    | **Day 20** | Backpropagation | [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md), implement a neural network from scratch ([guide](../coding/implement-from-scratch/neural-network.md)) |
    | **Day 21** | Loss & Initialization | [Loss Functions](../deep-learning/neural-network-basics/loss-functions.md), [Weight Initialization](../deep-learning/neural-network-basics/weight-initialization.md) |
    | **Day 22** | Optimization | [SGD Variants](../deep-learning/optimization/sgd-variants.md), [Adam and Beyond](../deep-learning/optimization/adam-and-beyond.md) |
    | **Day 23** | LR Schedules & BN | [Learning Rate Schedules](../deep-learning/optimization/learning-rate-schedules.md), [Batch Normalization](../deep-learning/optimization/batch-normalization.md) |
    | **Day 24** | Training Loop | Implement training loop from scratch ([guide](../coding/implement-from-scratch/training-loop.md)), [PyTorch Essentials](../coding/python-for-ml/pytorch-essentials.md) |
    
    **Practice this week:** 2 LeetCode easy/medium problems per day.
    
    **Week 4 Checkpoint:** Can you derive backpropagation for a 2-layer network? Can you implement a basic training loop in PyTorch?
    
    ### Week 5 — Architectures & Training Practices
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 25** | Regularization | [Dropout & Regularization](../deep-learning/training-practices/dropout-regularization.md), [Data Augmentation](../deep-learning/training-practices/data-augmentation.md) |
    | **Day 26** | CNNs | [CNNs](../deep-learning/architectures/cnns.md), [Modern Vision Backbones](../deep-learning/architectures/modern-vision-backbones.md), sketch a CNN architecture for image classification |
    | **Day 27** | RNNs | [RNNs, LSTMs, GRUs](../deep-learning/architectures/rnns-lstms-grus.md), practice explaining vanishing gradients |
    | **Day 28** | Attention & Transformers | [Attention Mechanisms](../deep-learning/architectures/attention-mechanisms.md), [Transformers](../deep-learning/architectures/transformers.md) |
    | **Day 29** | Advanced Architectures | [Graph Neural Networks](../deep-learning/architectures/graph-neural-networks.md), [Autoencoders & VAEs](../deep-learning/architectures/autoencoders-vaes.md), [GANs](../deep-learning/architectures/gans.md), [State Space Models](../deep-learning/architectures/state-space-models.md) |
    | **Day 30** | Transfer Learning & Debugging | [Transfer Learning](../deep-learning/training-practices/transfer-learning.md), [Debugging DL Models](../deep-learning/debugging-dl-models.md), implement attention from scratch ([guide](../coding/implement-from-scratch/attention-mechanism.md)) |
    
    **Week 5 Checkpoint:** Can you draw the transformer architecture from memory? Can you explain when to use CNNs vs RNNs vs transformers? Can you list 3 ways to debug a failing neural network?
    
    ---
    
    ## Weeks 6-8: NLP & GenAI
    
    ### Week 6 — NLP Foundations & Language Models
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 31** | Tokenization & Embeddings | [Tokenization](../nlp/text-preprocessing/tokenization.md), [Embeddings](../nlp/text-preprocessing/embeddings.md) |
    | **Day 32** | Subword Methods & Classical NLP | [Subword Methods](../nlp/text-preprocessing/subword-methods.md), [TF-IDF & BoW](../nlp/classical-nlp/tfidf-bow.md) |
    | **Day 33** | NLP Applications | [Named Entity Recognition](../nlp/classical-nlp/named-entity-recognition.md), [Text Classification](../nlp/classical-nlp/text-classification.md), [Speech & Audio Overview](../deep-learning/speech-audio/index.md) |
    | **Day 34** | BERT | [BERT Family](../nlp/language-models/bert-family.md), practice explaining masked language modeling |
    | **Day 35** | GPT & T5 | [GPT Family](../nlp/language-models/gpt-family.md), [T5 & Encoder-Decoder](../nlp/language-models/t5-encoder-decoder.md) |
    | **Day 36** | Scaling & Review | [Scaling Laws](../nlp/language-models/scaling-laws.md), compare BERT vs GPT vs T5 on paper |
    
    **Practice this week:** 2 LeetCode medium problems per day.
    
    **Week 6 Checkpoint:** Can you explain the difference between BERT, GPT, and T5 architectures and their training objectives?
    
    ### Week 7 — Fine-Tuning & GenAI Core
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 37** | Fine-Tuning Methods | [Full Fine-Tuning](../nlp/fine-tuning/full-fine-tuning.md), [LoRA & PEFT](../nlp/fine-tuning/lora-peft.md) |
    | **Day 38** | Instruction Tuning & RLHF | [RL Fundamentals](../deep-learning/reinforcement-learning/rl-fundamentals.md), [Policy Gradient Methods](../deep-learning/reinforcement-learning/policy-gradient-methods.md), [PPO](../deep-learning/reinforcement-learning/ppo.md), [Instruction Tuning](../nlp/fine-tuning/instruction-tuning.md), [RLHF & DPO](../nlp/fine-tuning/rlhf-dpo.md), [Advanced Preference Optimization](../genai/post-training/preference-optimization-advanced.md) |
    | **Day 39** | NLP Evaluation | [Perplexity](../nlp/evaluation/perplexity.md), [BLEU & ROUGE](../nlp/evaluation/bleu-rouge.md), [LLM as Judge](../nlp/evaluation/llm-as-judge.md) |
    | **Day 40** | RAG Fundamentals | [RAG Fundamentals](../genai/rag/rag-fundamentals.md), [Chunking Strategies](../genai/rag/chunking-strategies.md), [Embedding Models](../genai/rag/embedding-models.md) |
    | **Day 41** | RAG Advanced | [Vector Databases](../genai/rag/vector-databases.md), [Retrieval Strategies](../genai/rag/retrieval-strategies.md), [Reranking](../genai/rag/reranking.md), [Advanced RAG](../genai/rag/advanced-rag.md) |
    | **Day 42** | Prompt & Context Engineering | [Prompting Techniques](../genai/prompt-engineering/prompting-techniques.md), [Chain of Thought](../genai/prompt-engineering/chain-of-thought.md), [Few-Shot Prompting](../genai/prompt-engineering/few-shot-prompting.md), [Prompt Security](../genai/prompt-engineering/prompt-security.md), [Context Engineering](../genai/context-engineering/index.md) |
    
    **Week 7 Checkpoint:** Can you explain when to use RAG vs fine-tuning vs prompt engineering? Can you design a basic RAG pipeline?
    
    ### Week 8 — Agentic Systems, Safety & GenAI Evaluation
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 43** | Agentic Systems | [Agent Architectures](../genai/agentic-systems/agent-architectures.md), [Tool Use](../genai/agentic-systems/tool-use.md), [MCP & A2A Protocols](../genai/agentic-systems/mcp-a2a-protocols.md), [Plan-and-Execute](../genai/agentic-systems/plan-and-execute.md), [Agent Benchmarks](../genai/agentic-systems/agent-benchmarks.md), [Agent Failure Modes](../genai/agentic-systems/agent-failure-modes.md) |
    | **Day 44** | Multi-Agent & Memory | [Multi-Agent Orchestration](../genai/agentic-systems/multi-agent-orchestration.md), [Memory & State](../genai/agentic-systems/memory-and-state.md), [Reasoning & RL](../genai/reasoning/index.md), [Multi-Armed Bandits](../deep-learning/reinforcement-learning/multi-armed-bandits.md) |
    | **Day 45** | Safety, Guardrails & SLMs | [Hallucination Detection](../genai/guardrails-safety/hallucination-detection.md), [Content Filtering](../genai/guardrails-safety/content-filtering.md), [Alignment Techniques](../genai/guardrails-safety/alignment-techniques.md), [Deceptive Alignment](../genai/alignment/deceptive-alignment.md), [Frontier Safety Frameworks](../genai/alignment/frontier-safety-frameworks.md), [Small Language Models](../genai/inference-optimization/small-language-models.md), [Knowledge Distillation](../deep-learning/training-practices/knowledge-distillation.md), [Mechanistic Interpretability](../genai/llm-internals/mechanistic-interpretability.md) |
    | **Day 46** | GenAI Evaluation & Benchmarks | [LLM Evaluation Frameworks](../genai/evaluation/llm-evaluation-frameworks.md), [Human Evaluation](../genai/evaluation/human-evaluation.md), [Benchmarks](../genai/evaluation/benchmarks.md), [Agent Evaluation](../genai/evaluation/agent-evaluation.md), [Video Generation & World Models](../genai/multimodal/video-generation-world-models.md) |
    | **Day 47** | DSA Trees & Graphs | [Trees](../coding/dsa-patterns/trees/index.md), [Graphs](../coding/dsa-patterns/graphs/index.md), 2 LeetCode medium problems |
    | **Day 48** | DSA DP & Patterns | [1-D DP](../coding/dsa-patterns/dynamic-programming-1d/index.md), [Pattern Cheat Sheet](../coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md), 2 LeetCode medium problems |
    
    **Week 8 Checkpoint:** Can you explain the RLHF training pipeline end-to-end? Can you design an agentic system with tool use? Can you solve a medium LeetCode tree problem in under 25 minutes?
    
    ---
    
    ## Weeks 9-10: ML System Design
    
    ### Week 9 — System Design Framework & Case Studies
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 49** | Framework | [Design Framework](../ml-system-design/design-framework.md), practice the framework structure aloud |
    | **Day 50** | Data Engineering | [Data Pipelines](../ml-system-design/data-engineering/data-pipelines.md), [Feature Stores](../ml-system-design/data-engineering/feature-stores.md), [Data Quality](../ml-system-design/data-engineering/data-quality.md) |
    | **Day 51** | Case Study: Recommendation | [Recommendation System](../ml-system-design/case-studies/recommendation-system.md), walk through the design aloud (40 min) |
    | **Day 52** | Case Study: Search | [Search Ranking](../ml-system-design/case-studies/search-ranking.md), walk through the design aloud (40 min) |
    | **Day 53** | Case Study: Fraud | [Fraud Detection](../ml-system-design/case-studies/fraud-detection.md), walk through the design aloud (40 min) |
    | **Day 54** | Review | Review all 3 case studies from memory, identify gaps |
    
    **Practice this week:** 2 LeetCode medium problems per day.
    
    **Week 9 Checkpoint:** Can you walk through the design framework from memory? Can you design a recommendation system in 40 minutes with minimal notes?
    
    ### Week 10 — More Case Studies & Serving Infrastructure
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 55** | Case Study: Content Moderation | [Content Moderation](../ml-system-design/case-studies/content-moderation.md), practice aloud |
    | **Day 56** | Case Study: Ad Click | [Ad Click Prediction](../ml-system-design/case-studies/ad-click-prediction.md), practice aloud |
    | **Day 57** | Case Study: Document Intelligence | [Document Intelligence](../ml-system-design/case-studies/document-intelligence.md), practice aloud |
    | **Day 58** | Case Study: Chatbot | [Chatbot System](../ml-system-design/case-studies/chatbot-system.md), practice aloud |
    | **Day 59** | Model Serving | [Serving Architectures](../ml-system-design/model-serving/serving-architectures.md), [vLLM Internals](../genai/inference-optimization/vllm-internals.md), [SGLang Internals](../genai/inference-optimization/sglang-internals.md), [Latency Optimization](../ml-system-design/model-serving/latency-optimization.md), [A/B Testing](../ml-system-design/model-serving/ab-testing.md), [Advanced Experimentation](../ml-system-design/framework/advanced-experimentation.md), [Model Monitoring](../ml-system-design/model-serving/model-monitoring.md) |
    | **Day 60** | MLOps | [Experiment Tracking](../ml-system-design/mlops/experiment-tracking.md), [CI/CD for ML](../ml-system-design/mlops/ci-cd-for-ml.md), [Model Registry](../ml-system-design/mlops/model-registry.md), [Observability](../ml-system-design/mlops/observability.md) |
    
    **Week 10 Checkpoint:** Can you design any of the 7 case studies in under 40 minutes? Can you explain the difference between online and offline evaluation, and when to use each?
    
    ---
    
    ### Week 10 (Extended) — Content Gaps: Advanced Topics
    
    In addition to the core case studies above, spend extra time this week on content-gaps advanced topics that differentiate strong candidates:
    
    - [Research Papers](../resources/papers-to-read.md) — read 2-3 papers deeply and write a summary for each
    - [Causal Inference](../ml-fundamentals/causal-inference/causal-inference-fundamentals.md) — DAGs, confounders, do-calculus, uplift modeling
    - [Active Learning & Weak Supervision](../ml-fundamentals/active-learning-weak-supervision.md) — Label efficiency when data is scarce
    - [Privacy-Preserving ML](../ml-fundamentals/privacy-preserving-ml.md) — Differential privacy, federated learning
    - [Model Explainability](../ml-fundamentals/model-explainability.md) — SHAP, LIME, feature attribution methods
    
    ---
    
    ## Weeks 11-12: Coding, Behavioral & Mock Interviews
    
    ### Week 11 — Coding Polish & Behavioral Prep
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 61** | SQL | [Window Functions](../coding/sql-for-ml/window-functions.md), [Aggregation Patterns](../coding/sql-for-ml/aggregation-patterns.md), [Data Manipulation](../coding/sql-for-ml/data-manipulation.md), 3 SQL practice problems |
    | **Day 62** | Coding — Mixed | [Pattern Cheat Sheet](../coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md), 3 LeetCode medium problems (timed, 25 min each) |
    | **Day 63** | Coding — Hard | 2 LeetCode medium-hard problems (timed), focus on weakest topic |
    | **Day 64** | Behavioral — STAR | [STAR Method](../behavioral/star-method.md), [Common Behavioral Questions](../behavioral/common-questions.md), write out 6 STAR stories |
    | **Day 65** | Behavioral — ML & Company | [ML-Specific Behavioral](../behavioral/ml-specific-behavioral.md), [Leadership Principles](../behavioral/leadership-principles.md), read your target [Company Guide](../company-guides/index.md), [AI Startups Guide](../company-guides/ai-startups.md) |
    | **Day 66** | Behavioral — Company Specific | Read [company-specific behavioral page](../behavioral/company-specific/google.md) (replace with your target), adapt your STAR stories to the company's values |
    
    **Week 11 Checkpoint:** Can you solve a medium LeetCode problem in under 25 minutes? Do you have 6 polished STAR stories that cover different competencies?
    
    ### Week 12 (Extended) — Content Gaps: Agentic Systems & Advanced GenAI
    
    In addition to the mock schedule below, weave in these advanced GenAI topics during the rest of your study time this week:
    
    **Advanced RAG variants:**
    - [Agentic / Adaptive RAG](../genai/rag/agentic-rag.md) — Agent dynamically decides retrieval strategy per query
    - [Corrective RAG / Self-RAG](../genai/rag/corrective-rag.md) — Verification layers that grade retrieval and generation quality
    - [Conversational RAG](../genai/rag/conversational-rag.md) — Query rewriting and session memory for multi-turn dialogue
    - [Cache-Augmented Generation (CAG)](../genai/rag/cache-augmented-generation.md) — Skip retrieval entirely by preloading corpus into context
    - [Streaming / Real-Time RAG](../genai/rag/streaming-real-time-rag.md) — Incremental indexing and time-weighted retrieval for dynamic data
    - [Federated / Privacy-Preserving RAG](../genai/rag/federated-privacy-rag.md) — Distributed retrieval across data silos with privacy guarantees
    - [Domain-Specific RAG](../genai/rag/domain-specific-rag.md) — Custom embeddings and chunking for specialized corpora
    - [RAG Evaluation & Diagnostics](../genai/rag/rag-evaluation.md) — Metrics and frameworks for RAG quality end-to-end
    
    **Agentic design patterns:**
    - [Reflection & Self-Critique](../genai/agentic-systems/reflection-patterns.md) — Agent evaluates and revises its own output before finalizing
    - [Human-in-the-Loop](../genai/agentic-systems/human-in-the-loop.md) — Tiered autonomy with human approval for high-risk actions
    - [Deterministic Workflows](../genai/agentic-systems/deterministic-workflows.md) — Prompt chaining, DAG workflows, state machines, hybrid flows
    - [Agent Safety & Guardrails](../genai/agentic-systems/agent-safety-guardrails.md) — Token budgets, tool permissions, sandboxed execution
    
    **Production patterns:**
    - [Agentic RAG Production](../genai/production-patterns/agentic-rag-production.md) — Productionizing agent-orchestrated RAG with caching, routing, evaluation, and cost control
    - [MCP & A2A Protocols](../genai/agentic-systems/mcp-a2a-protocols.md) — Model Context Protocol and Agent-to-Agent protocol deep dives
    - [Computer Use Agents](../genai/agentic-systems/computer-use-agents.md) — Agents that interact with GUI environments
    - [Coding Agents](../genai/agentic-systems/coding-agents.md) — AI-assisted software development patterns
    - [Reasoning & RL](../genai/reasoning/index.md) — Chain-of-thought, test-time compute, RL for reasoning
    - [Post-Training Pipeline](../genai/post-training/post-training-pipeline.md) — Full alignment pipeline from SFT to preference optimization
    
    **Research Frontiers (advanced optional):**
    +
    +If you're targeting frontier labs (Anthropic, DeepMind, OpenAI) or research-heavy roles, study these advanced topics:
    +- [Test-Time Training](../genai/llm-internals/test-time-training.md) — Weight updates at inference time for 35× speedup at 2M tokens
    +- [Flow Matching & Rectified Flow](../genai/multimodal/flow-matching.md) — The generative paradigm that replaced DDPM (SD3, Flux, Sora 2)
    +- [Native Multimodal / Omni Models](../genai/multimodal/native-multimodal-models.md) — Unified any-to-any models replacing modular VLM pipelines
    +- [Advanced Reward Modeling](../genai/reasoning/reward-modeling-deep-dive.md) — PRMs vs ORMs, ThinkPRM, and the reward model lifecycle
    +- [AI for Science](../deep-learning/ai-for-science/index.md) — AlphaFold, GNoME, and AI-driven drug discovery
    +- [Long Context Engineering](../genai/inference-optimization/long-context-engineering.md) — Million-token inference with Ring Attention, FlashAttention-3, prefix caching
    +- [Byte-Level Models](../genai/llm-internals/byte-level-models.md) — Tokenizer-free models challenging BPE dominance
    +- [Continual Learning](../deep-learning/training-practices/continual-learning.md) — Fine-tuning without catastrophic forgetting
    +- [Benchmark Contamination & Dynamic Evaluation](../genai/evaluation/benchmark-contamination.md) — How to evaluate fairly in 2026
    +- [Inference Hardware Landscape](../genai/inference-optimization/inference-hardware-landscape.md) — GPU vs TPU vs LPU for inference
    +- [KV Cache Optimization](../genai/inference-optimization/kv-cache-optimization.md) — PagedAttention, prefix caching, and 85-95% cost savings
    +
    +### Week 12 — Mock Interviews & Final Review
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Day 67** | Mock — System Design #1 | Pick a case study at random, set a 35-min timer, design on paper. Review [Design Framework](../ml-system-design/design-framework.md) after |
    | **Day 68** | Mock — Coding #1 | 2 medium LeetCode problems back-to-back (45 min total, no hints). Review [Pattern Cheat Sheet](../coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md) after |
    | **Day 69** | Mock — Behavioral #1 | Practice 5 behavioral questions aloud (record yourself or use a friend). Review [STAR Method](../behavioral/star-method.md) for improvements |
    | **Day 70** | Mock — System Design #2 | Different case study than Day 67. Time yourself. Compare your design to the reference on the site |
    | **Day 71** | Mock — Coding & Behavioral #2 | 2 medium-hard LeetCode problems (45 min). Then practice 3 more behavioral questions |
    | **Day 72** | Final Review | Review all self-assessment areas. Revisit your weakest 2 topics. Skim [Cheat Sheets](../resources/cheat-sheets.md). Read 2-3 key papers from [Papers to Read](../resources/papers-to-read.md). Rest well |
    
    **Week 12 Checkpoint:** Can you design a system in 35 minutes? Can you solve medium coding problems in 20 minutes? Can you deliver STAR stories fluently without notes?

=== "By Topic"
    ## Before You Start: Self-Assessment
    
    Rate yourself (1-5) on each area. This plan assumes lower starting familiarity — if you rate 4+ in most areas, consider the [8-week plan](8-week-plan.md).
    
    | Area | Topics to Check | Your Rating (1-5) |
    |---|---|---|
    | ML Basics | Have you taken an ML course or worked with scikit-learn? | ___ |
    | Deep Learning | Have you trained a neural network? Do you understand backprop? | ___ |
    | NLP/GenAI | Have you used transformers, embeddings, or LLM APIs? | ___ |
    | System Design | Have you designed any production ML system? | ___ |
    | Coding | Can you solve easy LeetCode problems? Comfortable with Python? | ___ |
    | Behavioral | Have you done a technical behavioral interview before? | ___ |
    | **Math** | Can you derive gradients, explain eigendecomposition, apply Bayes' theorem? | ___ |
    
    !!! tip "Math Foundations"
        This plan has room for a proper math review. If you rate yourself 3 or below on Math, spend the first 3-5 days working through the [Math Foundations](../math-foundations/index.md) section in order: [Linear Algebra](../math-foundations/linear-algebra/vectors-matrices.md) → [Calculus](../math-foundations/calculus/derivatives-gradients.md) → [Probability](../math-foundations/probability-statistics/probability-fundamentals.md). This investment pays off across every subsequent week.

=== "Key Milestones"
    ## Final Self-Assessment
    
    Rate yourself after completing the 12 weeks.
    
    | Area | Week 1 (1-5) | Week 12 (1-5) |
    |---|---|---|
    | ML Fundamentals | ___ | ___ |
    | Deep Learning | ___ | ___ |
    | NLP/GenAI | ___ | ___ |
    | System Design | ___ | ___ |
    | Coding | ___ | ___ |
    | Behavioral | ___ | ___ |
    
    **Target:** All areas rated 4+ before your interview.
    
    ## Papers to Read Alongside This Plan
    
    Spread these across your study weeks. Aim for 1-2 papers per week.
    
    | When | Paper | Topic |
    |---|---|---|
    | Week 1 | "A Few Useful Things to Know About Machine Learning" (Domingos) | ML fundamentals overview |
    | Week 2 | "Random Forests" (Breiman) | Ensemble methods |
    | Week 3 | "Batch Normalization" (Ioffe & Szegedy) | Training practices |
    | Week 4 | "Attention Is All You Need" (Vaswani et al.) | Transformers |
    | Week 5 | "BERT" (Devlin et al.) | Language models |
    | Week 6 | "GPT-3: Language Models are Few-Shot Learners" (Brown et al.) | In-context learning |
    | Week 7 | "LoRA" (Hu et al.) | Parameter-efficient fine-tuning |
    | Week 7 | "Retrieval-Augmented Generation" (Lewis et al.) | RAG |
    | Week 8 | "Training language models to follow instructions with human feedback" (Ouyang et al.) | RLHF |
    | Week 9 | "Hidden Technical Debt in Machine Learning Systems" (Sculley et al.) | System design |
    | Week 10 | "System Design for ML" (Huyen) | ML systems |
    | Week 11 | "Constitutional AI" (Bai et al.) | Safety & alignment |
    | Week 12 | Review 2-3 papers you found most relevant | Any |
    
    See the full [Papers to Read](../resources/papers-to-read.md) list for more.
    
    ## Tips for the 12-Week Plan
    
    - **Consistency beats intensity.** 2 hours every day is better than 8 hours on weekends.
    - **Read papers actively.** Don't just highlight — write a 3-sentence summary of each paper's key contribution.
    - **Build something.** If you have extra time, build a small project (RAG chatbot, fine-tuned classifier) to solidify your understanding.
    - **Join a study group.** 12 weeks is long — having accountability partners helps maintain momentum.
    - **Use the extra time for depth.** This plan gives you room to truly understand concepts, not just memorize them. Take advantage of that.
    - **Don't over-study on rest days.** Your brain needs downtime to consolidate. Take your rest days seriously.
    
    ## Knowledge Check
    
    <div class="quiz" data-questions='[{"question": "What is the recommended daily time commitment for the 12-week relaxed study plan?", "options": ["1 hour per day, 3 days per week", "2-3 hours per day, 5-6 days per week with a consistent schedule", "8 hours per day on weekends only", "No fixed schedule, study whenever possible"], "correct": 1, "explanation": "The 12-week plan is designed for candidates with limited daily time or who prefer a deeper learning pace. 2-3 hours daily with 5-6 days per week provides sufficient coverage while allowing time for reading papers, building projects, and reinforcing concepts without burnout."}, {"question": "What is the key difference between the 12-week plan and the 4-week plan in terms of coverage?", "options": ["The 12-week plan covers fewer topics", "The 12-week plan has extra time for reading papers, building projects, deeper concept reinforcement, and math foundations review, while the 4-week plan moves at a faster pace assuming prior ML exposure", "They cover identical material in different orders", "The 12-week plan skips deep learning entirely"], "correct": 1, "explanation": "The 12-week plan allocates time for math foundations review, paper reading, end-to-end project building, and spaced repetition of earlier material. The 4-week plan assumes prior ML exposure and compresses the same material into an intensive schedule without the extra reinforcement time."}, {"question": "Why does the plan recommend spending Week 1 on ML fundamentals before deep learning?", "options": ["Deep learning is not covered in the plan", "Building a solid foundation in supervised learning, evaluation metrics, and feature engineering provides the conceptual framework that deep learning builds upon, and classical ML remains the default for many interview questions", "Deep learning is easier than classical ML", "Week 1 is reserved for coding practice only"], "correct": 1, "explanation": "Classical ML concepts (bias-variance tradeoff, regularization, evaluation metrics, feature engineering) are prerequisites for understanding deep learning. Interviewers expect candidates to explain why deep learning is needed before using it, and many ML interview questions focus on classical methods."}, {"question": "How should you use the self-assessment at the beginning of the 12-week plan?", "options": ["Skip the self-assessment and follow the plan exactly", "Rate yourself honestly on each area and allocate extra time to anything rated 3 or below, potentially spending 3-5 days on math foundations if needed", "Rate yourself as high as possible to feel confident", "The self-assessment is only for the instructor"], "correct": 1, "explanation": "The self-assessment identifies gaps that need extra attention. If math foundations are weak (3 or below), spending the first 3-5 days on linear algebra, calculus, and probability accelerates every subsequent week. The plan assumes lower starting familiarity, so honest assessment prevents wasted time on already-known material."}, {"question": "What is the purpose of including a papers-to-read schedule alongside the 12-week plan?", "options": ["Papers are optional background reading", "Reading 1-2 papers per week builds research literacy, provides historical context for techniques, and prepares you for research-oriented discussion in interviews; each paper is matched to the relevant week topic", "Papers replace the need for textbook reading", "Papers should only be read after completing the full plan"], "correct": 1, "explanation": "Papers are scheduled to complement weekly topics: reading the Transformer paper during the attention week, the BERT paper during NLP week, etc. This builds research literacy and provides interview-ready knowledge of key contributions. Aim for 1-2 papers per week, focusing on abstract, introduction, and conclusion."}]'></div>

## Before You Start: Self-Assessment

Rate yourself (1-5) on each area. This plan assumes lower starting familiarity — if you rate 4+ in most areas, consider the [8-week plan](8-week-plan.md).

| Area | Topics to Check | Your Rating (1-5) |
|---|---|---|
| ML Basics | Have you taken an ML course or worked with scikit-learn? | ___ |
| Deep Learning | Have you trained a neural network? Do you understand backprop? | ___ |
| NLP/GenAI | Have you used transformers, embeddings, or LLM APIs? | ___ |
| System Design | Have you designed any production ML system? | ___ |
| Coding | Can you solve easy LeetCode problems? Comfortable with Python? | ___ |
| Behavioral | Have you done a technical behavioral interview before? | ___ |
| **Math** | Can you derive gradients, explain eigendecomposition, apply Bayes' theorem? | ___ |

!!! tip "Math Foundations"
    This plan has room for a proper math review. If you rate yourself 3 or below on Math, spend the first 3-5 days working through the [Math Foundations](../math-foundations/index.md) section in order: [Linear Algebra](../math-foundations/linear-algebra/vectors-matrices.md) → [Calculus](../math-foundations/calculus/derivatives-gradients.md) → [Probability](../math-foundations/probability-statistics/probability-fundamentals.md). This investment pays off across every subsequent week.

---

```mermaid
timeline
    title 12-Week Relaxed Plan
    Weeks 1-3 : ML Fundamentals
    Weeks 4-5 : Deep Learning
    Weeks 6-8 : NLP & GenAI
    Weeks 9-10 : System Design
    Weeks 11-12 : Coding & Mock Interviews
```

## Weeks 1-3: ML Fundamentals

### Week 1 — Supervised Learning Core

| Day | Focus | Activities |
|---|---|---|
| **Day 1** | Linear Regression | [Linear Regression](../ml-fundamentals/supervised-learning/linear-regression.md), [NumPy Essentials](../coding/python-for-ml/numpy-essentials.md) |
| **Day 2** | Logistic Regression | [Logistic Regression](../ml-fundamentals/supervised-learning/logistic-regression.md), implement linear regression from scratch ([guide](../coding/implement-from-scratch/linear-regression.md)) |
| **Day 3** | Evaluation | [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md), [Regression Metrics](../ml-fundamentals/evaluation-metrics/regression-metrics.md) |
| **Day 4** | Decision Trees | [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md) |
| **Day 5** | Ensemble Methods | [Gradient Boosting](../ml-fundamentals/supervised-learning/gradient-boosting.md), implement decision tree from scratch ([guide](../coding/implement-from-scratch/decision-tree.md)) |
| **Day 6** | Practice & Review | 3 LeetCode easy problems, review the week's material from memory |

**Week 1 Checkpoint:** Can you explain linear vs logistic regression and when to use each? Can you implement gradient descent for linear regression?

### Week 2 — More Supervised + Feature Engineering

| Day | Focus | Activities |
|---|---|---|
| **Day 7** | SVMs | [SVMs](../ml-fundamentals/supervised-learning/svms.md), practice explaining the kernel trick |
| **Day 8** | Naive Bayes | [Naive Bayes](../ml-fundamentals/supervised-learning/naive-bayes.md), [Probabilistic Foundations](../ml-fundamentals/probabilistic-foundations.md) |
| **Day 9** | Feature Engineering I | [Feature Selection](../ml-fundamentals/feature-engineering/feature-selection.md), [Feature Transformation](../ml-fundamentals/feature-engineering/feature-transformation.md) |
| **Day 10** | Feature Engineering II | [Handling Missing Data](../ml-fundamentals/feature-engineering/handling-missing-data.md), [Encoding Categorical](../ml-fundamentals/feature-engineering/encoding-categorical.md) |
| **Day 11** | Model Selection | [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md), [Regularization](../ml-fundamentals/regularization.md), [Causal Inference](../ml-fundamentals/causal-inference/causal-inference-fundamentals.md) |
| **Day 12** | Cross-Validation | [Cross-Validation](../ml-fundamentals/cross-validation.md), [Hyperparameter Tuning](../ml-fundamentals/hyperparameter-tuning.md) |

**Practice this week:** 2 LeetCode easy problems per day, focus on arrays and strings.

**Week 2 Checkpoint:** Can you explain the bias-variance tradeoff and how regularization addresses it? Can you list 3 ways to handle missing data and when each is appropriate?

### Week 3 — Unsupervised + Python for ML

| Day | Focus | Activities |
|---|---|---|
| **Day 13** | Clustering | [Clustering](../ml-fundamentals/unsupervised-learning/clustering.md), implement k-means from scratch ([guide](../coding/implement-from-scratch/kmeans.md)) |
| **Day 14** | Dimensionality Reduction | [Dimensionality Reduction](../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md), [Anomaly Detection](../ml-fundamentals/unsupervised-learning/anomaly-detection.md) |
| **Day 15** | Python for ML | [Pandas Essentials](../coding/python-for-ml/pandas-essentials.md), [Scikit-learn Patterns](../coding/python-for-ml/scikit-learn-patterns.md) |
| **Day 16** | Ranking & Calibration | [Ranking Metrics](../ml-fundamentals/evaluation-metrics/ranking-metrics.md), [Calibration](../ml-fundamentals/evaluation-metrics/calibration.md) |
| **Day 17** | DSA Basics | [Arrays & Hashing](../coding/dsa-patterns/arrays-and-hashing/index.md), [Binary Search](../coding/dsa-patterns/binary-search/index.md) |
| **Day 18** | Review & Practice | 3 LeetCode easy/medium problems, review all ML fundamentals from memory |

**Week 3 Checkpoint:** Can you explain k-means, PCA, and when to use clustering vs dimensionality reduction? Are you comfortable with pandas and scikit-learn basics?

---

## Weeks 4-5: Deep Learning

### Week 4 — Neural Network Fundamentals

| Day | Focus | Activities |
|---|---|---|
| **Day 19** | NN Basics | [Perceptrons & MLPs](../deep-learning/neural-network-basics/perceptrons-mlps.md), [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md) |
| **Day 20** | Backpropagation | [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md), implement a neural network from scratch ([guide](../coding/implement-from-scratch/neural-network.md)) |
| **Day 21** | Loss & Initialization | [Loss Functions](../deep-learning/neural-network-basics/loss-functions.md), [Weight Initialization](../deep-learning/neural-network-basics/weight-initialization.md) |
| **Day 22** | Optimization | [SGD Variants](../deep-learning/optimization/sgd-variants.md), [Adam and Beyond](../deep-learning/optimization/adam-and-beyond.md) |
| **Day 23** | LR Schedules & BN | [Learning Rate Schedules](../deep-learning/optimization/learning-rate-schedules.md), [Batch Normalization](../deep-learning/optimization/batch-normalization.md) |
| **Day 24** | Training Loop | Implement training loop from scratch ([guide](../coding/implement-from-scratch/training-loop.md)), [PyTorch Essentials](../coding/python-for-ml/pytorch-essentials.md) |

**Practice this week:** 2 LeetCode easy/medium problems per day.

**Week 4 Checkpoint:** Can you derive backpropagation for a 2-layer network? Can you implement a basic training loop in PyTorch?

### Week 5 — Architectures & Training Practices

| Day | Focus | Activities |
|---|---|---|
| **Day 25** | Regularization | [Dropout & Regularization](../deep-learning/training-practices/dropout-regularization.md), [Data Augmentation](../deep-learning/training-practices/data-augmentation.md) |
| **Day 26** | CNNs | [CNNs](../deep-learning/architectures/cnns.md), [Modern Vision Backbones](../deep-learning/architectures/modern-vision-backbones.md), sketch a CNN architecture for image classification |
| **Day 27** | RNNs | [RNNs, LSTMs, GRUs](../deep-learning/architectures/rnns-lstms-grus.md), practice explaining vanishing gradients |
| **Day 28** | Attention & Transformers | [Attention Mechanisms](../deep-learning/architectures/attention-mechanisms.md), [Transformers](../deep-learning/architectures/transformers.md) |
| **Day 29** | Advanced Architectures | [Graph Neural Networks](../deep-learning/architectures/graph-neural-networks.md), [Autoencoders & VAEs](../deep-learning/architectures/autoencoders-vaes.md), [GANs](../deep-learning/architectures/gans.md), [State Space Models](../deep-learning/architectures/state-space-models.md) |
| **Day 30** | Transfer Learning & Debugging | [Transfer Learning](../deep-learning/training-practices/transfer-learning.md), [Debugging DL Models](../deep-learning/debugging-dl-models.md), implement attention from scratch ([guide](../coding/implement-from-scratch/attention-mechanism.md)) |

**Week 5 Checkpoint:** Can you draw the transformer architecture from memory? Can you explain when to use CNNs vs RNNs vs transformers? Can you list 3 ways to debug a failing neural network?

---

## Weeks 6-8: NLP & GenAI

### Week 6 — NLP Foundations & Language Models

| Day | Focus | Activities |
|---|---|---|
| **Day 31** | Tokenization & Embeddings | [Tokenization](../nlp/text-preprocessing/tokenization.md), [Embeddings](../nlp/text-preprocessing/embeddings.md) |
| **Day 32** | Subword Methods & Classical NLP | [Subword Methods](../nlp/text-preprocessing/subword-methods.md), [TF-IDF & BoW](../nlp/classical-nlp/tfidf-bow.md) |
| **Day 33** | NLP Applications | [Named Entity Recognition](../nlp/classical-nlp/named-entity-recognition.md), [Text Classification](../nlp/classical-nlp/text-classification.md), [Speech & Audio Overview](../deep-learning/speech-audio/index.md) |
| **Day 34** | BERT | [BERT Family](../nlp/language-models/bert-family.md), practice explaining masked language modeling |
| **Day 35** | GPT & T5 | [GPT Family](../nlp/language-models/gpt-family.md), [T5 & Encoder-Decoder](../nlp/language-models/t5-encoder-decoder.md) |
| **Day 36** | Scaling & Review | [Scaling Laws](../nlp/language-models/scaling-laws.md), compare BERT vs GPT vs T5 on paper |

**Practice this week:** 2 LeetCode medium problems per day.

**Week 6 Checkpoint:** Can you explain the difference between BERT, GPT, and T5 architectures and their training objectives?

### Week 7 — Fine-Tuning & GenAI Core

| Day | Focus | Activities |
|---|---|---|
| **Day 37** | Fine-Tuning Methods | [Full Fine-Tuning](../nlp/fine-tuning/full-fine-tuning.md), [LoRA & PEFT](../nlp/fine-tuning/lora-peft.md) |
| **Day 38** | Instruction Tuning & RLHF | [RL Fundamentals](../deep-learning/reinforcement-learning/rl-fundamentals.md), [Policy Gradient Methods](../deep-learning/reinforcement-learning/policy-gradient-methods.md), [PPO](../deep-learning/reinforcement-learning/ppo.md), [Instruction Tuning](../nlp/fine-tuning/instruction-tuning.md), [RLHF & DPO](../nlp/fine-tuning/rlhf-dpo.md), [Advanced Preference Optimization](../genai/post-training/preference-optimization-advanced.md) |
| **Day 39** | NLP Evaluation | [Perplexity](../nlp/evaluation/perplexity.md), [BLEU & ROUGE](../nlp/evaluation/bleu-rouge.md), [LLM as Judge](../nlp/evaluation/llm-as-judge.md) |
| **Day 40** | RAG Fundamentals | [RAG Fundamentals](../genai/rag/rag-fundamentals.md), [Chunking Strategies](../genai/rag/chunking-strategies.md), [Embedding Models](../genai/rag/embedding-models.md) |
| **Day 41** | RAG Advanced | [Vector Databases](../genai/rag/vector-databases.md), [Retrieval Strategies](../genai/rag/retrieval-strategies.md), [Reranking](../genai/rag/reranking.md), [Advanced RAG](../genai/rag/advanced-rag.md) |
| **Day 42** | Prompt & Context Engineering | [Prompting Techniques](../genai/prompt-engineering/prompting-techniques.md), [Chain of Thought](../genai/prompt-engineering/chain-of-thought.md), [Few-Shot Prompting](../genai/prompt-engineering/few-shot-prompting.md), [Prompt Security](../genai/prompt-engineering/prompt-security.md), [Context Engineering](../genai/context-engineering/index.md) |

**Week 7 Checkpoint:** Can you explain when to use RAG vs fine-tuning vs prompt engineering? Can you design a basic RAG pipeline?

### Week 8 — Agentic Systems, Safety & GenAI Evaluation

| Day | Focus | Activities |
|---|---|---|
| **Day 43** | Agentic Systems | [Agent Architectures](../genai/agentic-systems/agent-architectures.md), [Tool Use](../genai/agentic-systems/tool-use.md), [MCP & A2A Protocols](../genai/agentic-systems/mcp-a2a-protocols.md), [Plan-and-Execute](../genai/agentic-systems/plan-and-execute.md), [Agent Benchmarks](../genai/agentic-systems/agent-benchmarks.md), [Agent Failure Modes](../genai/agentic-systems/agent-failure-modes.md) |
| **Day 44** | Multi-Agent & Memory | [Multi-Agent Orchestration](../genai/agentic-systems/multi-agent-orchestration.md), [Memory & State](../genai/agentic-systems/memory-and-state.md), [Reasoning & RL](../genai/reasoning/index.md), [Multi-Armed Bandits](../deep-learning/reinforcement-learning/multi-armed-bandits.md) |
| **Day 45** | Safety, Guardrails & SLMs | [Hallucination Detection](../genai/guardrails-safety/hallucination-detection.md), [Content Filtering](../genai/guardrails-safety/content-filtering.md), [Alignment Techniques](../genai/guardrails-safety/alignment-techniques.md), [Deceptive Alignment](../genai/alignment/deceptive-alignment.md), [Frontier Safety Frameworks](../genai/alignment/frontier-safety-frameworks.md), [Small Language Models](../genai/inference-optimization/small-language-models.md), [Knowledge Distillation](../deep-learning/training-practices/knowledge-distillation.md), [Mechanistic Interpretability](../genai/llm-internals/mechanistic-interpretability.md) |
| **Day 46** | GenAI Evaluation & Benchmarks | [LLM Evaluation Frameworks](../genai/evaluation/llm-evaluation-frameworks.md), [Human Evaluation](../genai/evaluation/human-evaluation.md), [Benchmarks](../genai/evaluation/benchmarks.md), [Agent Evaluation](../genai/evaluation/agent-evaluation.md), [Video Generation & World Models](../genai/multimodal/video-generation-world-models.md) |
| **Day 47** | DSA Trees & Graphs | [Trees](../coding/dsa-patterns/trees/index.md), [Graphs](../coding/dsa-patterns/graphs/index.md), 2 LeetCode medium problems |
| **Day 48** | DSA DP & Patterns | [1-D DP](../coding/dsa-patterns/dynamic-programming-1d/index.md), [Pattern Cheat Sheet](../coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md), 2 LeetCode medium problems |

**Week 8 Checkpoint:** Can you explain the RLHF training pipeline end-to-end? Can you design an agentic system with tool use? Can you solve a medium LeetCode tree problem in under 25 minutes?

---

## Weeks 9-10: ML System Design

### Week 9 — System Design Framework & Case Studies

| Day | Focus | Activities |
|---|---|---|
| **Day 49** | Framework | [Design Framework](../ml-system-design/design-framework.md), practice the framework structure aloud |
| **Day 50** | Data Engineering | [Data Pipelines](../ml-system-design/data-engineering/data-pipelines.md), [Feature Stores](../ml-system-design/data-engineering/feature-stores.md), [Data Quality](../ml-system-design/data-engineering/data-quality.md) |
| **Day 51** | Case Study: Recommendation | [Recommendation System](../ml-system-design/case-studies/recommendation-system.md), walk through the design aloud (40 min) |
| **Day 52** | Case Study: Search | [Search Ranking](../ml-system-design/case-studies/search-ranking.md), walk through the design aloud (40 min) |
| **Day 53** | Case Study: Fraud | [Fraud Detection](../ml-system-design/case-studies/fraud-detection.md), walk through the design aloud (40 min) |
| **Day 54** | Review | Review all 3 case studies from memory, identify gaps |

**Practice this week:** 2 LeetCode medium problems per day.

**Week 9 Checkpoint:** Can you walk through the design framework from memory? Can you design a recommendation system in 40 minutes with minimal notes?

### Week 10 — More Case Studies & Serving Infrastructure

| Day | Focus | Activities |
|---|---|---|
| **Day 55** | Case Study: Content Moderation | [Content Moderation](../ml-system-design/case-studies/content-moderation.md), practice aloud |
| **Day 56** | Case Study: Ad Click | [Ad Click Prediction](../ml-system-design/case-studies/ad-click-prediction.md), practice aloud |
| **Day 57** | Case Study: Document Intelligence | [Document Intelligence](../ml-system-design/case-studies/document-intelligence.md), practice aloud |
| **Day 58** | Case Study: Chatbot | [Chatbot System](../ml-system-design/case-studies/chatbot-system.md), practice aloud |
| **Day 59** | Model Serving | [Serving Architectures](../ml-system-design/model-serving/serving-architectures.md), [vLLM Internals](../genai/inference-optimization/vllm-internals.md), [SGLang Internals](../genai/inference-optimization/sglang-internals.md), [Latency Optimization](../ml-system-design/model-serving/latency-optimization.md), [A/B Testing](../ml-system-design/model-serving/ab-testing.md), [Advanced Experimentation](../ml-system-design/framework/advanced-experimentation.md), [Model Monitoring](../ml-system-design/model-serving/model-monitoring.md) |
| **Day 60** | MLOps | [Experiment Tracking](../ml-system-design/mlops/experiment-tracking.md), [CI/CD for ML](../ml-system-design/mlops/ci-cd-for-ml.md), [Model Registry](../ml-system-design/mlops/model-registry.md), [Observability](../ml-system-design/mlops/observability.md) |

**Week 10 Checkpoint:** Can you design any of the 7 case studies in under 40 minutes? Can you explain the difference between online and offline evaluation, and when to use each?

---

### Week 10 (Extended) — Content Gaps: Advanced Topics

In addition to the core case studies above, spend extra time this week on content-gaps advanced topics that differentiate strong candidates:

- [Research Papers](../resources/papers-to-read.md) — read 2-3 papers deeply and write a summary for each
- [Causal Inference](../ml-fundamentals/causal-inference/causal-inference-fundamentals.md) — DAGs, confounders, do-calculus, uplift modeling
- [Active Learning & Weak Supervision](../ml-fundamentals/active-learning-weak-supervision.md) — Label efficiency when data is scarce
- [Privacy-Preserving ML](../ml-fundamentals/privacy-preserving-ml.md) — Differential privacy, federated learning
- [Model Explainability](../ml-fundamentals/model-explainability.md) — SHAP, LIME, feature attribution methods

---

## Weeks 11-12: Coding, Behavioral & Mock Interviews

### Week 11 — Coding Polish & Behavioral Prep

| Day | Focus | Activities |
|---|---|---|
| **Day 61** | SQL | [Window Functions](../coding/sql-for-ml/window-functions.md), [Aggregation Patterns](../coding/sql-for-ml/aggregation-patterns.md), [Data Manipulation](../coding/sql-for-ml/data-manipulation.md), 3 SQL practice problems |
| **Day 62** | Coding — Mixed | [Pattern Cheat Sheet](../coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md), 3 LeetCode medium problems (timed, 25 min each) |
| **Day 63** | Coding — Hard | 2 LeetCode medium-hard problems (timed), focus on weakest topic |
| **Day 64** | Behavioral — STAR | [STAR Method](../behavioral/star-method.md), [Common Behavioral Questions](../behavioral/common-questions.md), write out 6 STAR stories |
| **Day 65** | Behavioral — ML & Company | [ML-Specific Behavioral](../behavioral/ml-specific-behavioral.md), [Leadership Principles](../behavioral/leadership-principles.md), read your target [Company Guide](../company-guides/index.md), [AI Startups Guide](../company-guides/ai-startups.md) |
| **Day 66** | Behavioral — Company Specific | Read [company-specific behavioral page](../behavioral/company-specific/google.md) (replace with your target), adapt your STAR stories to the company's values |

**Week 11 Checkpoint:** Can you solve a medium LeetCode problem in under 25 minutes? Do you have 6 polished STAR stories that cover different competencies?

### Week 12 (Extended) — Content Gaps: Agentic Systems & Advanced GenAI

In addition to the mock schedule below, weave in these advanced GenAI topics during the rest of your study time this week:

**Advanced RAG variants:**
- [Agentic / Adaptive RAG](../genai/rag/agentic-rag.md) — Agent dynamically decides retrieval strategy per query
- [Corrective RAG / Self-RAG](../genai/rag/corrective-rag.md) — Verification layers that grade retrieval and generation quality
- [Conversational RAG](../genai/rag/conversational-rag.md) — Query rewriting and session memory for multi-turn dialogue
- [Cache-Augmented Generation (CAG)](../genai/rag/cache-augmented-generation.md) — Skip retrieval entirely by preloading corpus into context
- [Streaming / Real-Time RAG](../genai/rag/streaming-real-time-rag.md) — Incremental indexing and time-weighted retrieval for dynamic data
- [Federated / Privacy-Preserving RAG](../genai/rag/federated-privacy-rag.md) — Distributed retrieval across data silos with privacy guarantees
- [Domain-Specific RAG](../genai/rag/domain-specific-rag.md) — Custom embeddings and chunking for specialized corpora
- [RAG Evaluation & Diagnostics](../genai/rag/rag-evaluation.md) — Metrics and frameworks for RAG quality end-to-end

**Agentic design patterns:**
- [Reflection & Self-Critique](../genai/agentic-systems/reflection-patterns.md) — Agent evaluates and revises its own output before finalizing
- [Human-in-the-Loop](../genai/agentic-systems/human-in-the-loop.md) — Tiered autonomy with human approval for high-risk actions
- [Deterministic Workflows](../genai/agentic-systems/deterministic-workflows.md) — Prompt chaining, DAG workflows, state machines, hybrid flows
- [Agent Safety & Guardrails](../genai/agentic-systems/agent-safety-guardrails.md) — Token budgets, tool permissions, sandboxed execution

**Production patterns:**
- [Agentic RAG Production](../genai/production-patterns/agentic-rag-production.md) — Productionizing agent-orchestrated RAG with caching, routing, evaluation, and cost control
- [MCP & A2A Protocols](../genai/agentic-systems/mcp-a2a-protocols.md) — Model Context Protocol and Agent-to-Agent protocol deep dives
- [Computer Use Agents](../genai/agentic-systems/computer-use-agents.md) — Agents that interact with GUI environments
- [Coding Agents](../genai/agentic-systems/coding-agents.md) — AI-assisted software development patterns
- [Reasoning & RL](../genai/reasoning/index.md) — Chain-of-thought, test-time compute, RL for reasoning
- [Post-Training Pipeline](../genai/post-training/post-training-pipeline.md) — Full alignment pipeline from SFT to preference optimization

**Research Frontiers (advanced optional):**
+
+If you're targeting frontier labs (Anthropic, DeepMind, OpenAI) or research-heavy roles, study these advanced topics:
+- [Test-Time Training](../genai/llm-internals/test-time-training.md) — Weight updates at inference time for 35× speedup at 2M tokens
+- [Flow Matching & Rectified Flow](../genai/multimodal/flow-matching.md) — The generative paradigm that replaced DDPM (SD3, Flux, Sora 2)
+- [Native Multimodal / Omni Models](../genai/multimodal/native-multimodal-models.md) — Unified any-to-any models replacing modular VLM pipelines
+- [Advanced Reward Modeling](../genai/reasoning/reward-modeling-deep-dive.md) — PRMs vs ORMs, ThinkPRM, and the reward model lifecycle
+- [AI for Science](../deep-learning/ai-for-science/index.md) — AlphaFold, GNoME, and AI-driven drug discovery
+- [Long Context Engineering](../genai/inference-optimization/long-context-engineering.md) — Million-token inference with Ring Attention, FlashAttention-3, prefix caching
+- [Byte-Level Models](../genai/llm-internals/byte-level-models.md) — Tokenizer-free models challenging BPE dominance
+- [Continual Learning](../deep-learning/training-practices/continual-learning.md) — Fine-tuning without catastrophic forgetting
+- [Benchmark Contamination & Dynamic Evaluation](../genai/evaluation/benchmark-contamination.md) — How to evaluate fairly in 2026
+- [Inference Hardware Landscape](../genai/inference-optimization/inference-hardware-landscape.md) — GPU vs TPU vs LPU for inference
+- [KV Cache Optimization](../genai/inference-optimization/kv-cache-optimization.md) — PagedAttention, prefix caching, and 85-95% cost savings
+
+### Week 12 — Mock Interviews & Final Review

| Day | Focus | Activities |
|---|---|---|
| **Day 67** | Mock — System Design #1 | Pick a case study at random, set a 35-min timer, design on paper. Review [Design Framework](../ml-system-design/design-framework.md) after |
| **Day 68** | Mock — Coding #1 | 2 medium LeetCode problems back-to-back (45 min total, no hints). Review [Pattern Cheat Sheet](../coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md) after |
| **Day 69** | Mock — Behavioral #1 | Practice 5 behavioral questions aloud (record yourself or use a friend). Review [STAR Method](../behavioral/star-method.md) for improvements |
| **Day 70** | Mock — System Design #2 | Different case study than Day 67. Time yourself. Compare your design to the reference on the site |
| **Day 71** | Mock — Coding & Behavioral #2 | 2 medium-hard LeetCode problems (45 min). Then practice 3 more behavioral questions |
| **Day 72** | Final Review | Review all self-assessment areas. Revisit your weakest 2 topics. Skim [Cheat Sheets](../resources/cheat-sheets.md). Read 2-3 key papers from [Papers to Read](../resources/papers-to-read.md). Rest well |

**Week 12 Checkpoint:** Can you design a system in 35 minutes? Can you solve medium coding problems in 20 minutes? Can you deliver STAR stories fluently without notes?

---

## Final Self-Assessment

Rate yourself after completing the 12 weeks.

| Area | Week 1 (1-5) | Week 12 (1-5) |
|---|---|---|
| ML Fundamentals | ___ | ___ |
| Deep Learning | ___ | ___ |
| NLP/GenAI | ___ | ___ |
| System Design | ___ | ___ |
| Coding | ___ | ___ |
| Behavioral | ___ | ___ |

**Target:** All areas rated 4+ before your interview.

## Papers to Read Alongside This Plan

Spread these across your study weeks. Aim for 1-2 papers per week.

| When | Paper | Topic |
|---|---|---|
| Week 1 | "A Few Useful Things to Know About Machine Learning" (Domingos) | ML fundamentals overview |
| Week 2 | "Random Forests" (Breiman) | Ensemble methods |
| Week 3 | "Batch Normalization" (Ioffe & Szegedy) | Training practices |
| Week 4 | "Attention Is All You Need" (Vaswani et al.) | Transformers |
| Week 5 | "BERT" (Devlin et al.) | Language models |
| Week 6 | "GPT-3: Language Models are Few-Shot Learners" (Brown et al.) | In-context learning |
| Week 7 | "LoRA" (Hu et al.) | Parameter-efficient fine-tuning |
| Week 7 | "Retrieval-Augmented Generation" (Lewis et al.) | RAG |
| Week 8 | "Training language models to follow instructions with human feedback" (Ouyang et al.) | RLHF |
| Week 9 | "Hidden Technical Debt in Machine Learning Systems" (Sculley et al.) | System design |
| Week 10 | "System Design for ML" (Huyen) | ML systems |
| Week 11 | "Constitutional AI" (Bai et al.) | Safety & alignment |
| Week 12 | Review 2-3 papers you found most relevant | Any |

See the full [Papers to Read](../resources/papers-to-read.md) list for more.

## Tips for the 12-Week Plan

- **Consistency beats intensity.** 2 hours every day is better than 8 hours on weekends.
- **Read papers actively.** Don't just highlight — write a 3-sentence summary of each paper's key contribution.
- **Build something.** If you have extra time, build a small project (RAG chatbot, fine-tuned classifier) to solidify your understanding.
- **Join a study group.** 12 weeks is long — having accountability partners helps maintain momentum.
- **Use the extra time for depth.** This plan gives you room to truly understand concepts, not just memorize them. Take advantage of that.
- **Don't over-study on rest days.** Your brain needs downtime to consolidate. Take your rest days seriously.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the recommended daily time commitment for the 12-week relaxed study plan?", "options": ["1 hour per day, 3 days per week", "2-3 hours per day, 5-6 days per week with a consistent schedule", "8 hours per day on weekends only", "No fixed schedule, study whenever possible"], "correct": 1, "explanation": "The 12-week plan is designed for candidates with limited daily time or who prefer a deeper learning pace. 2-3 hours daily with 5-6 days per week provides sufficient coverage while allowing time for reading papers, building projects, and reinforcing concepts without burnout."}, {"question": "What is the key difference between the 12-week plan and the 4-week plan in terms of coverage?", "options": ["The 12-week plan covers fewer topics", "The 12-week plan has extra time for reading papers, building projects, deeper concept reinforcement, and math foundations review, while the 4-week plan moves at a faster pace assuming prior ML exposure", "They cover identical material in different orders", "The 12-week plan skips deep learning entirely"], "correct": 1, "explanation": "The 12-week plan allocates time for math foundations review, paper reading, end-to-end project building, and spaced repetition of earlier material. The 4-week plan assumes prior ML exposure and compresses the same material into an intensive schedule without the extra reinforcement time."}, {"question": "Why does the plan recommend spending Week 1 on ML fundamentals before deep learning?", "options": ["Deep learning is not covered in the plan", "Building a solid foundation in supervised learning, evaluation metrics, and feature engineering provides the conceptual framework that deep learning builds upon, and classical ML remains the default for many interview questions", "Deep learning is easier than classical ML", "Week 1 is reserved for coding practice only"], "correct": 1, "explanation": "Classical ML concepts (bias-variance tradeoff, regularization, evaluation metrics, feature engineering) are prerequisites for understanding deep learning. Interviewers expect candidates to explain why deep learning is needed before using it, and many ML interview questions focus on classical methods."}, {"question": "How should you use the self-assessment at the beginning of the 12-week plan?", "options": ["Skip the self-assessment and follow the plan exactly", "Rate yourself honestly on each area and allocate extra time to anything rated 3 or below, potentially spending 3-5 days on math foundations if needed", "Rate yourself as high as possible to feel confident", "The self-assessment is only for the instructor"], "correct": 1, "explanation": "The self-assessment identifies gaps that need extra attention. If math foundations are weak (3 or below), spending the first 3-5 days on linear algebra, calculus, and probability accelerates every subsequent week. The plan assumes lower starting familiarity, so honest assessment prevents wasted time on already-known material."}, {"question": "What is the purpose of including a papers-to-read schedule alongside the 12-week plan?", "options": ["Papers are optional background reading", "Reading 1-2 papers per week builds research literacy, provides historical context for techniques, and prepares you for research-oriented discussion in interviews; each paper is matched to the relevant week topic", "Papers replace the need for textbook reading", "Papers should only be read after completing the full plan"], "correct": 1, "explanation": "Papers are scheduled to complement weekly topics: reading the Transformer paper during the attention week, the BERT paper during NLP week, etc. This builds research literacy and provides interview-ready knowledge of key contributions. Aim for 1-2 papers per week, focusing on abstract, introduction, and conclusion."}]'></div>

<div class="flashcard-deck" data-deck-id="12-week-plan" data-cards='[{"front": "What is the recommended daily time commitment for the 12-week plan?", "back": "2-3 hours per day, 5-6 days per week with a consistent schedule. Designed for candidates with limited daily time or who prefer deeper learning."}, {"front": "What is the key difference between the 12-week and 4-week plans?", "back": "The 12-week plan has extra time for reading papers, building projects, deeper concept reinforcement, and math foundations review. The 4-week plan compresses the same material."}, {"front": "Why does the plan start with ML fundamentals before deep learning?", "back": "Classical ML concepts (bias-variance, regularization, evaluation metrics, feature engineering) are prerequisites for DL and remain the default for many interview questions."}, {"front": "How should you use the self-assessment before starting?", "back": "Rate yourself honestly on each area. Allocate extra time to anything rated 3 or below. Spend 3-5 days on math foundations if needed."}, {"front": "What is the purpose of the papers-to-read schedule?", "back": "Build research literacy and provide interview-ready knowledge of key contributions. Read 1-2 papers per week matched to the relevant week topic."}, {"front": "Who is the 12-week plan designed for?", "back": "Candidates with limited daily time, those starting from scratch, or those who prefer a deeper learning pace with reinforcement activities."}]'></div>

<div class="topic-nav" data-graph='{"current":{"id":"12-week-plan","label":"12-Week Relaxed Plan","url":"./"},"related":[{"id":"8-week-plan","label":"8-Week Standard Plan","url":"8-week-plan.md","desc":"3-4 hrs/day — more condensed but still thorough"},{"id":"4-week-plan","label":"4-Week Intensive Plan","url":"4-week-plan.md","desc":"5-6 hrs/day — for candidates with time pressure"},{"id":"role-based-tracks","label":"Role-Based Tracks","url":"role-based-tracks.md","desc":"Customize coverage by target role"},{"id":"math-foundations","label":"Math Foundations","url":"../math-foundations/index.md","desc":"Linear algebra, calculus, probability — start here if weak"},{"id":"papers-to-read","label":"Papers to Read","url":"../resources/papers-to-read.md","desc":"Curated reading list to complement the 12-week plan"},{"id":"ml-fundamentals","label":"ML Fundamentals","url":"../ml-fundamentals/index.md","desc":"Supervised, unsupervised, evaluation — Week 1 focus"}]}'></div>
