---
title: "8-Week Standard Study Plan"
tags:
  - study-plans
  - standard-plan
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# 8-Week Standard Study Plan

The recommended plan for most candidates. Week-by-week structure with daily breakdowns, allowing time for deeper study, more practice problems, and spaced repetition.

**Time commitment:** 3-4 hours/day, 6 days/week (1 rest day)

    ???+ eli5 "🧸 Explain Like I'm 5"
        The 8-week plan is the recommended default for most candidates: enough time to cover all major interview areas deeply while still practicing enough to build real fluency. The first four weeks build foundations; the last four weeks focus on practice and company-specific preparation. One rest day per week is not optional — spaced repetition requires sleep to consolidate memory.

```mermaid
graph TD
    ML[ML Fundamentals] --> US[Unsupervised & Coding]
    US --> DL[Deep Learning Fundamentals]
    DL --> DLArc[DL Architectures]
    DLArc --> NLP[NLP & Language Models]
    NLP --> GenAI[Fine-Tuning & GenAI]
    ML --> SD[System Design]
    GenAI --> SD
    SD --> Beh[Behavioral & Mock]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "Week-by-Week"
    ## Week 1: ML Fundamentals — Supervised Learning
    
    **Goal:** Build a solid foundation in classical ML algorithms.
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Mon** | Linear Models | [Linear Regression](../ml-fundamentals/supervised-learning/linear-regression.md), [Logistic Regression](../ml-fundamentals/supervised-learning/logistic-regression.md), implement linear regression from scratch ([guide](../coding/implement-from-scratch/linear-regression.md)) |
    | **Tue** | Tree Methods | [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md), [Gradient Boosting](../ml-fundamentals/supervised-learning/gradient-boosting.md), implement decision tree from scratch ([guide](../coding/implement-from-scratch/decision-tree.md)) |
    | **Wed** | SVMs & Probabilistic | [SVMs](../ml-fundamentals/supervised-learning/svms.md), [Naive Bayes](../ml-fundamentals/supervised-learning/naive-bayes.md), [Probabilistic Foundations](../ml-fundamentals/probabilistic-foundations.md) |
    | **Thu** | Evaluation | [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md), [Regression Metrics](../ml-fundamentals/evaluation-metrics/regression-metrics.md), [Ranking Metrics](../ml-fundamentals/evaluation-metrics/ranking-metrics.md), [Calibration](../ml-fundamentals/evaluation-metrics/calibration.md) |
    | **Fri** | Feature Engineering | [Feature Selection](../ml-fundamentals/feature-engineering/feature-selection.md), [Feature Transformation](../ml-fundamentals/feature-engineering/feature-transformation.md), [Handling Missing Data](../ml-fundamentals/feature-engineering/handling-missing-data.md), [Encoding Categorical](../ml-fundamentals/feature-engineering/encoding-categorical.md) |
    | **Sat** | Model Selection & Review | [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md), [Regularization](../ml-fundamentals/regularization.md), [Cross-Validation](../ml-fundamentals/cross-validation.md), [Hyperparameter Tuning](../ml-fundamentals/hyperparameter-tuning.md), [Causal Inference](../ml-fundamentals/causal-inference/causal-inference-fundamentals.md) |
    
    **Daily coding practice:** 2 LeetCode easy/medium problems per day (arrays, trees, sorting).
    
    **Week 1 Checkpoint:** Without notes, explain the bias-variance tradeoff, derive the gradient for logistic regression, and list 5 evaluation metrics with when to use each. If you cannot, revisit the relevant pages.
    
    ---
    
    ## Week 2: Unsupervised Learning + Python for ML + Coding Foundations
    
    **Goal:** Complete ML fundamentals and build coding fluency.
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Mon** | Unsupervised | [Clustering](../ml-fundamentals/unsupervised-learning/clustering.md), [Dimensionality Reduction](../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md), [Anomaly Detection](../ml-fundamentals/unsupervised-learning/anomaly-detection.md), implement k-means from scratch ([guide](../coding/implement-from-scratch/kmeans.md)) |
    | **Tue** | Python for ML | [NumPy Essentials](../coding/python-for-ml/numpy-essentials.md), [Pandas Essentials](../coding/python-for-ml/pandas-essentials.md), [Scikit-learn Patterns](../coding/python-for-ml/scikit-learn-patterns.md) |
    | **Wed** | DSA — Arrays & Trees | [Arrays & Hashing](../coding/dsa-patterns/arrays-and-hashing/index.md), [Trees](../coding/dsa-patterns/trees/index.md), 3 LeetCode medium problems |
    | **Thu** | DSA — DP & Binary Search | [1-D DP](../coding/dsa-patterns/dynamic-programming-1d/index.md), [Binary Search](../coding/dsa-patterns/binary-search/index.md), 3 LeetCode medium problems |
    | **Fri** | DSA — Patterns | [Pattern Cheat Sheet](../coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md), 4 LeetCode medium problems (mixed topics) |
    | **Sat** | SQL & Review | [Window Functions](../coding/sql-for-ml/window-functions.md), [Aggregation Patterns](../coding/sql-for-ml/aggregation-patterns.md), [Data Manipulation](../coding/sql-for-ml/data-manipulation.md), 2 SQL problems |
    
    **Week 2 Checkpoint:** Can you implement k-means from scratch? Can you solve a medium LeetCode tree problem in under 25 minutes? Can you write a SQL window function query from memory?
    
    ---
    
    ## Week 3: Deep Learning — Fundamentals
    
    **Goal:** Master neural network basics, backpropagation, and optimization.
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Mon** | Neural Network Basics | [Perceptrons & MLPs](../deep-learning/neural-network-basics/perceptrons-mlps.md), [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md), implement a neural network from scratch ([guide](../coding/implement-from-scratch/neural-network.md)) |
    | **Tue** | Backprop & Loss | [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md), [Loss Functions](../deep-learning/neural-network-basics/loss-functions.md), [Weight Initialization](../deep-learning/neural-network-basics/weight-initialization.md) |
    | **Wed** | Optimization | [SGD Variants](../deep-learning/optimization/sgd-variants.md), [Adam and Beyond](../deep-learning/optimization/adam-and-beyond.md), [Learning Rate Schedules](../deep-learning/optimization/learning-rate-schedules.md), implement training loop from scratch ([guide](../coding/implement-from-scratch/training-loop.md)) |
    | **Thu** | Regularization & Training | [Batch Normalization](../deep-learning/optimization/batch-normalization.md), [Dropout & Regularization](../deep-learning/training-practices/dropout-regularization.md), [Data Augmentation](../deep-learning/training-practices/data-augmentation.md) |
    | **Fri** | Advanced Training | [Transfer Learning](../deep-learning/training-practices/transfer-learning.md), [Mixed Precision](../deep-learning/training-practices/mixed-precision.md), [Distributed Training](../deep-learning/training-practices/distributed-training.md) |
    | **Sat** | Debugging & PyTorch | [Debugging DL Models](../deep-learning/debugging-dl-models.md), [PyTorch Essentials](../coding/python-for-ml/pytorch-essentials.md), 2 LeetCode medium problems |
    
    **Daily coding practice:** 2 LeetCode medium problems per day.
    
    **Week 3 Checkpoint:** Can you derive backpropagation for a 2-layer network on a whiteboard? Can you explain the difference between Adam and SGD with momentum? Can you list 5 common reasons a neural network fails to converge and how to diagnose each?
    
    ---
    
    ## Week 4: Deep Learning — Architectures
    
    **Goal:** Understand CNNs, RNNs, transformers, and advanced architectures.
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Mon** | CNNs & Modern Vision | [CNNs](../deep-learning/architectures/cnns.md), [Modern Vision Backbones](../deep-learning/architectures/modern-vision-backbones.md), practice designing a CNN architecture for image classification |
    | **Tue** | Sequence Models | [RNNs, LSTMs, GRUs](../deep-learning/architectures/rnns-lstms-grus.md), practice explaining vanishing gradients and how LSTMs solve them |
    | **Wed** | Attention & Transformers | [Attention Mechanisms](../deep-learning/architectures/attention-mechanisms.md), [Transformers](../deep-learning/architectures/transformers.md), implement attention from scratch ([guide](../coding/implement-from-scratch/attention-mechanism.md)) |
    | **Thu** | Transformer Implementation | Implement a transformer block from scratch ([guide](../coding/implement-from-scratch/transformer-block.md)), [Graph Neural Networks](../deep-learning/architectures/graph-neural-networks.md) |
    | **Fri** | Generative Models | [Autoencoders & VAEs](../deep-learning/architectures/autoencoders-vaes.md), [Modern Vision Backbones](../deep-learning/architectures/modern-vision-backbones.md), practice explaining the difference between autoencoders and VAEs |
    | **Sat** | Review & Practice | Review all deep learning topics, 4 LeetCode medium problems |
    
    **Week 4 Checkpoint:** Can you draw the transformer architecture from memory with all components labeled? Can you explain multi-head self-attention step by step? Can you compare CNNs, RNNs, and transformers for different input types?
    
    ---
    
    ## Week 5: NLP — Foundations & Language Models
    
    **Goal:** Master NLP fundamentals and modern language model architectures.
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Mon** | Text Preprocessing | [Tokenization](../nlp/text-preprocessing/tokenization.md), [Embeddings](../nlp/text-preprocessing/embeddings.md), [Subword Methods](../nlp/text-preprocessing/subword-methods.md) |
    | **Tue** | Classical NLP | [TF-IDF & BoW](../nlp/classical-nlp/tfidf-bow.md), [Named Entity Recognition](../nlp/classical-nlp/named-entity-recognition.md), [Text Classification](../nlp/classical-nlp/text-classification.md) |
    | **Wed** | BERT | [BERT Family](../nlp/language-models/bert-family.md), practice explaining masked language modeling and next sentence prediction |
    | **Thu** | GPT | [GPT Family](../nlp/language-models/gpt-family.md), practice explaining autoregressive language modeling and in-context learning |
    | **Fri** | T5 & Scaling | [T5 & Encoder-Decoder](../nlp/language-models/t5-encoder-decoder.md), [Scaling Laws](../nlp/language-models/scaling-laws.md) |
    | **Sat** | Review | Compare BERT vs GPT vs T5 on a whiteboard — architecture, training objective, use cases. 2 LeetCode medium problems |
    
    **Daily coding practice:** 2 LeetCode medium problems per day.
    
    **Week 5 Checkpoint:** Can you explain the difference between BERT (encoder-only), GPT (decoder-only), and T5 (encoder-decoder) with their training objectives? Can you explain why scaling laws matter for model performance?
    
    ---
    
    ## Week 6: NLP Fine-Tuning + GenAI
    
    **Goal:** Master modern fine-tuning techniques and GenAI concepts.
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Mon** | Fine-Tuning | [Full Fine-Tuning](../nlp/fine-tuning/full-fine-tuning.md), [LoRA & PEFT](../nlp/fine-tuning/lora-peft.md), [Instruction Tuning](../nlp/fine-tuning/instruction-tuning.md) |
    | **Tue** | RLHF & Evaluation | [RL Fundamentals](../deep-learning/reinforcement-learning/rl-fundamentals.md), [Policy Gradient Methods](../deep-learning/reinforcement-learning/policy-gradient-methods.md), [RLHF & DPO](../nlp/fine-tuning/rlhf-dpo.md), [Reasoning & RL](../genai/reasoning/index.md), [Perplexity](../nlp/evaluation/perplexity.md), [BLEU & ROUGE](../nlp/evaluation/bleu-rouge.md), [LLM as Judge](../nlp/evaluation/llm-as-judge.md) |
    | **Wed** | RAG — Fundamentals | [RAG Fundamentals](../genai/rag/rag-fundamentals.md), [Chunking Strategies](../genai/rag/chunking-strategies.md), [Embedding Models](../genai/rag/embedding-models.md) |
    | **Thu** | RAG — Advanced | [Vector Databases](../genai/rag/vector-databases.md), [Retrieval Strategies](../genai/rag/retrieval-strategies.md), [Reranking](../genai/rag/reranking.md), [Advanced RAG](../genai/rag/advanced-rag.md) |
    | **Fri** | Prompt & Context Engineering | [Prompting Techniques](../genai/prompt-engineering/prompting-techniques.md), [Chain of Thought](../genai/prompt-engineering/chain-of-thought.md), [Few-Shot Prompting](../genai/prompt-engineering/few-shot-prompting.md), [Prompt Security](../genai/prompt-engineering/prompt-security.md), [Context Engineering](../genai/context-engineering/index.md), [AI Engineering Overview](../genai/ai-engineering/index.md), [Data-Centric AI Overview](../ml-fundamentals/data-centric-ai/index.md) |
    | **Sat** | Agentic Systems, SLMs & Safety | [Agent Architectures](../genai/agentic-systems/agent-architectures.md), [Tool Use](../genai/agentic-systems/tool-use.md), [Multi-Agent Orchestration](../genai/agentic-systems/multi-agent-orchestration.md), [Small Language Models](../genai/inference-optimization/small-language-models.md), [Hallucination Detection](../genai/guardrails-safety/hallucination-detection.md), [Content Filtering](../genai/guardrails-safety/content-filtering.md), [LLM Security Overview](../genai/security/index.md), [Knowledge Distillation](../deep-learning/training-practices/knowledge-distillation.md), [Mechanistic Interpretability](../genai/llm-internals/mechanistic-interpretability.md) |
    
    **Week 6 Checkpoint:** Can you explain when to use RAG vs fine-tuning vs prompt engineering? Can you design a RAG pipeline end-to-end? Can you describe the RLHF training process? When does a small language model make sense over a frontier API?
    
    ---
    
    ## Week 7: ML System Design + GenAI Production Systems
    
    **Goal:** Learn to design ML systems end-to-end under interview conditions, with a focus on GenAI production architectures.
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Mon** | Framework | [Design Framework](../ml-system-design/design-framework.md), [Data Pipelines](../ml-system-design/data-engineering/data-pipelines.md), [Feature Stores](../ml-system-design/data-engineering/feature-stores.md) |
    | **Tue** | Case Study 1 | [Recommendation System](../ml-system-design/case-studies/recommendation-system.md) — study the full design, then practice explaining it aloud (35 min timer) |
    | **Wed** | Case Study 2 | [Search Ranking](../ml-system-design/case-studies/search-ranking.md), [Fraud Detection](../ml-system-design/case-studies/fraud-detection.md) — practice one aloud |
    | **Thu** | GenAI Case Studies | [RAG Enterprise Search](../ml-system-design/genai-case-studies/rag-enterprise-search.md), [Code Generation System](../ml-system-design/genai-case-studies/code-generation-system.md), [AI Agent Platform](../ml-system-design/genai-case-studies/ai-agent-platform.md) — practice one aloud |
    | **Fri** | GenAI Production Systems | [Conversational AI Platform](../ml-system-design/genai-production-systems/conversational-ai-platform.md), [Personalized AI Assistant](../ml-system-design/genai-production-systems/personalized-ai-assistant.md), [Guardrail System](../ml-system-design/genai-production-systems/guardrail-system.md) |
    | **Sat** | Serving & MLOps | [Serving Architectures](../ml-system-design/model-serving/serving-architectures.md), [vLLM Internals](../genai/inference-optimization/vllm-internals.md), [SGLang Internals](../genai/inference-optimization/sglang-internals.md), [Experiment Tracking](../ml-system-design/mlops/experiment-tracking.md), [CI/CD for ML](../ml-system-design/mlops/ci-cd-for-ml.md), [Model Registry](../ml-system-design/mlops/model-registry.md) |
    
    **Daily coding practice:** 1-2 LeetCode medium problems per day to stay sharp.
    
    **Week 7 Checkpoint:** Can you walk through the design framework from memory (problem → metrics → data → model → serving → monitoring)? Can you design a recommendation system and a GenAI production system in 35 minutes without notes?
    
    ---
    
    ## Week 8: Behavioral + Company Prep + Mock Interviews + GenAI Production Deep Dive
    
    **Goal:** Prepare behavioral stories, study target company, simulate interviews, and complete GenAI production system coverage.
    
    | Day | Focus | Activities |
    |---|---|---|
    | **Mon** | Behavioral — STAR | [STAR Method](../behavioral/star-method.md), [Common Behavioral Questions](../behavioral/common-questions.md), write out 6 STAR stories covering: technical challenge, conflict, leadership, failure, ambiguity, cross-team collaboration |
    | **Tue** | Behavioral — ML Specific | [ML-Specific Behavioral](../behavioral/ml-specific-behavioral.md), [Leadership Principles](../behavioral/leadership-principles.md), adapt stories to your target company's values |
    | **Wed** | Company Prep | Read your target [Company Guide](../company-guides/index.md), read [company-specific behavioral page](../behavioral/company-specific/google.md) (replace with your target), review [Practice Platforms](../resources/practice-platforms.md) |
    | **Thu** | GenAI Production & Mock — System Design | Study [Multi-Agent Orchestration System](../ml-system-design/genai-production-systems/multi-agent-orchestration-system.md), [Fine-Tuning Platform](../ml-system-design/genai-production-systems/fine-tuning-platform.md), [LLM Evaluation Pipeline](../ml-system-design/genai-production-systems/llm-evaluation-pipeline.md), [Plan-and-Execute](../genai/agentic-systems/plan-and-execute.md), [Agent Failure Modes](../genai/agentic-systems/agent-failure-modes.md). Then pick 1 case study at random, set a 35-min timer, design on paper |
    | **Fri** | Mock Interview — Coding & Behavioral | 2 medium LeetCode problems (45 min total, no hints). Then practice 3 behavioral questions aloud with a friend or on camera |
    | **Sat** | Final Review | Review all self-assessment areas. Revisit weak spots. Skim [Papers to Read](../resources/papers-to-read.md) for 2-3 key papers. Review [Cheat Sheets](../resources/cheat-sheets.md) for last-minute refresh. Rest well |
    
    **Week 8 Checkpoint:** Can you deliver 6 STAR stories fluently without notes? Can you design any traditional or GenAI system design case study in 35 minutes? Can you solve medium LeetCode problems in under 20 minutes each?

=== "By Topic"
    ## Before You Start: Self-Assessment
    
    Rate yourself (1-5) on each area before you begin. This helps you allocate extra time to weak areas.
    
    | Area | Topics to Check | Your Rating (1-5) |
    |---|---|---|
    | ML Basics | Can you explain bias-variance tradeoff, regularization, cross-validation? | ___ |
    | Deep Learning | Can you derive backprop for a 2-layer network? Explain attention? | ___ |
    | NLP/GenAI | Do you know BERT vs GPT? What is RAG? When to fine-tune vs prompt? | ___ |
    | System Design | Can you sketch a recommendation system end-to-end in 35 minutes? | ___ |
    | Coding | Can you implement gradient descent, a decision tree, k-means from scratch? | ___ |
    | Behavioral | Do you have 5+ STAR stories ready? | ___ |
    | **Math** | Can you derive gradients, explain eigendecomposition, apply Bayes' theorem? | ___ |
    
    !!! tip "Math Foundations"
        If you rate yourself 3 or below on Math, start with the [Math Foundations](../math-foundations/index.md) section before diving into ML. Focus on [Vectors & Matrices](../math-foundations/linear-algebra/vectors-matrices.md), [Derivatives & Gradients](../math-foundations/calculus/derivatives-gradients.md), and [Probability Fundamentals](../math-foundations/probability-statistics/probability-fundamentals.md). Budget 2-3 days for this — it will accelerate everything that follows.

=== "Key Milestones"
    ## Final Self-Assessment
    
    Rate yourself after completing the plan. Compare with your starting assessment.
    
    | Area | Week 1 (1-5) | Week 8 (1-5) |
    |---|---|---|
    | ML Fundamentals | ___ | ___ |
    | Deep Learning | ___ | ___ |
    | NLP/GenAI | ___ | ___ |
    | System Design | ___ | ___ |
    | Coding | ___ | ___ |
    | Behavioral | ___ | ___ |
    
    **Target:** All areas rated 4+ before your interview.
    
    ## Tips for the 8-Week Plan
    
    - **Use your rest day.** Burnout is real. Take one full day off per week — your brain consolidates learning during rest.
    - **Spaced repetition works.** Revisit Week 1 material briefly in Week 4, and Week 3 material in Week 6.
    - **Practice system design aloud.** Thinking through a design silently is very different from explaining it to an interviewer.
    - **Time your coding practice.** LeetCode problems have no value if you spend 2 hours on a medium — aim for 20-25 minutes.
    - **Write your STAR stories down first**, then practice saying them. The written version is your backup; the spoken version is what matters.
    - **Track your progress.** Use the checkpoints honestly. If you are not hitting 4+ by Week 6, shift Week 7-8 time to your weakest area.
    
    ## Knowledge Check
    
    <div class="quiz" data-questions='[{"question": "What daily time commitment does the 8-week standard study plan require?", "options": ["1-2 hours per day, 3 days per week", "3-4 hours per day, 6 days per week with one rest day", "8 hours per day, 7 days per week", "No fixed schedule, study at your own pace"], "correct": 1, "explanation": "The 8-week plan balances thorough coverage with sustainability. 3-4 hours daily with 6 days per week allows one rest day for brain consolidation while maintaining consistent progress. This is more intensive than the 12-week plan but less aggressive than the 4-week plan."}, {"question": "Why does the 8-week plan include a rest day each week?", "options": ["The plan is too short to need rest", "Burnout is real and the brain consolidates learning during rest; taking one full day off per week improves long-term retention and prevents diminishing returns from exhaustion", "Rest days are only for physical exercise", "The rest day is for catching up on missed material"], "correct": 1, "explanation": "Neuroscience research shows that sleep and rest periods are when the brain consolidates new learning into long-term memory. Studying every day without breaks leads to diminishing returns, reduced retention, and eventual burnout. The rest day is a strategic investment in learning effectiveness."}, {"question": "What is the purpose of spaced repetition mentioned in the 8-week plan tips?", "options": ["It means studying the same material every day", "Revisiting Week 1 material briefly in Week 4 and Week 3 material in Week 6 combats the forgetting curve, ensuring foundational concepts remain fresh throughout the study period", "Spaced repetition is only for vocabulary learning", "It means spacing out your study sessions randomly"], "correct": 1, "explanation": "The Ebbinghaus forgetting curve shows that without reinforcement, most learning is lost within days. Spaced repetition at increasing intervals (review after 1 week, then 3 weeks) moves knowledge into long-term memory. The plan schedules brief reviews of earlier material during later weeks."}, {"question": "What is the Week 7 system design checkpoint asking you to verify?", "options": ["That you can implement a recommendation system in code", "That you can walk through the design framework from memory (problem, metrics, data, model, serving, monitoring) and design a recommendation system in 35 minutes without notes", "That you have read all system design papers", "That you can solve coding problems in system design context"], "correct": 1, "explanation": "The checkpoint tests two critical skills: memorized framework recall (the 6-step structure that organizes your response) and time-bounded execution (35 minutes is typical for a real interview). Being able to design without notes proves genuine understanding rather than pattern matching to reference materials."}, {"question": "How should you prepare for the behavioral interview round according to the 8-week plan?", "options": ["Wing it with general impressions", "Write out 6 STAR stories covering technical challenge, conflict, leadership, failure, ambiguity, and cross-team collaboration, then practice saying them aloud without notes until fluent", "Only prepare technical stories", "Memorize answers word-for-word"], "correct": 1, "explanation": "Written stories serve as backup; spoken fluency is what matters in interviews. The STAR method (Situation, Task, Action, Result) provides structure. Six stories covering different competencies ensure you have relevant examples for any behavioral question. Practicing aloud without notes builds the natural delivery that interviewers expect."}]'></div>

| Area | Topics to Check | Your Rating (1-5) |
|---|---|---|
| ML Basics | Can you explain bias-variance tradeoff, regularization, cross-validation? | ___ |
| Deep Learning | Can you derive backprop for a 2-layer network? Explain attention? | ___ |
| NLP/GenAI | Do you know BERT vs GPT? What is RAG? When to fine-tune vs prompt? | ___ |
| System Design | Can you sketch a recommendation system end-to-end in 35 minutes? | ___ |
| Coding | Can you implement gradient descent, a decision tree, k-means from scratch? | ___ |
| Behavioral | Do you have 5+ STAR stories ready? | ___ |
| **Math** | Can you derive gradients, explain eigendecomposition, apply Bayes' theorem? | ___ |

!!! tip "Math Foundations"
    If you rate yourself 3 or below on Math, start with the [Math Foundations](../math-foundations/index.md) section before diving into ML. Focus on [Vectors & Matrices](../math-foundations/linear-algebra/vectors-matrices.md), [Derivatives & Gradients](../math-foundations/calculus/derivatives-gradients.md), and [Probability Fundamentals](../math-foundations/probability-statistics/probability-fundamentals.md). Budget 2-3 days for this — it will accelerate everything that follows.

---

```mermaid
timeline
    title 8-Week Standard Plan
    Week 1 : ML Fundamentals
    Week 2 : Unsupervised & Coding
    Week 3 : Deep Learning Fundamentals
    Week 4 : DL Architectures
    Week 5 : NLP & Language Models
    Week 6 : Fine-Tuning & GenAI
    Week 7 : System Design
    Week 8 : Behavioral & Mock Interviews
```

## Week 1: ML Fundamentals — Supervised Learning

**Goal:** Build a solid foundation in classical ML algorithms.

| Day | Focus | Activities |
|---|---|---|
| **Mon** | Linear Models | [Linear Regression](../ml-fundamentals/supervised-learning/linear-regression.md), [Logistic Regression](../ml-fundamentals/supervised-learning/logistic-regression.md), implement linear regression from scratch ([guide](../coding/implement-from-scratch/linear-regression.md)) |
| **Tue** | Tree Methods | [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md), [Gradient Boosting](../ml-fundamentals/supervised-learning/gradient-boosting.md), implement decision tree from scratch ([guide](../coding/implement-from-scratch/decision-tree.md)) |
| **Wed** | SVMs & Probabilistic | [SVMs](../ml-fundamentals/supervised-learning/svms.md), [Naive Bayes](../ml-fundamentals/supervised-learning/naive-bayes.md), [Probabilistic Foundations](../ml-fundamentals/probabilistic-foundations.md) |
| **Thu** | Evaluation | [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md), [Regression Metrics](../ml-fundamentals/evaluation-metrics/regression-metrics.md), [Ranking Metrics](../ml-fundamentals/evaluation-metrics/ranking-metrics.md), [Calibration](../ml-fundamentals/evaluation-metrics/calibration.md) |
| **Fri** | Feature Engineering | [Feature Selection](../ml-fundamentals/feature-engineering/feature-selection.md), [Feature Transformation](../ml-fundamentals/feature-engineering/feature-transformation.md), [Handling Missing Data](../ml-fundamentals/feature-engineering/handling-missing-data.md), [Encoding Categorical](../ml-fundamentals/feature-engineering/encoding-categorical.md) |
| **Sat** | Model Selection & Review | [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md), [Regularization](../ml-fundamentals/regularization.md), [Cross-Validation](../ml-fundamentals/cross-validation.md), [Hyperparameter Tuning](../ml-fundamentals/hyperparameter-tuning.md), [Causal Inference](../ml-fundamentals/causal-inference/causal-inference-fundamentals.md) |

**Daily coding practice:** 2 LeetCode easy/medium problems per day (arrays, trees, sorting).

**Week 1 Checkpoint:** Without notes, explain the bias-variance tradeoff, derive the gradient for logistic regression, and list 5 evaluation metrics with when to use each. If you cannot, revisit the relevant pages.

---

## Week 2: Unsupervised Learning + Python for ML + Coding Foundations

**Goal:** Complete ML fundamentals and build coding fluency.

| Day | Focus | Activities |
|---|---|---|
| **Mon** | Unsupervised | [Clustering](../ml-fundamentals/unsupervised-learning/clustering.md), [Dimensionality Reduction](../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md), [Anomaly Detection](../ml-fundamentals/unsupervised-learning/anomaly-detection.md), implement k-means from scratch ([guide](../coding/implement-from-scratch/kmeans.md)) |
| **Tue** | Python for ML | [NumPy Essentials](../coding/python-for-ml/numpy-essentials.md), [Pandas Essentials](../coding/python-for-ml/pandas-essentials.md), [Scikit-learn Patterns](../coding/python-for-ml/scikit-learn-patterns.md) |
| **Wed** | DSA — Arrays & Trees | [Arrays & Hashing](../coding/dsa-patterns/arrays-and-hashing/index.md), [Trees](../coding/dsa-patterns/trees/index.md), 3 LeetCode medium problems |
| **Thu** | DSA — DP & Binary Search | [1-D DP](../coding/dsa-patterns/dynamic-programming-1d/index.md), [Binary Search](../coding/dsa-patterns/binary-search/index.md), 3 LeetCode medium problems |
| **Fri** | DSA — Patterns | [Pattern Cheat Sheet](../coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md), 4 LeetCode medium problems (mixed topics) |
| **Sat** | SQL & Review | [Window Functions](../coding/sql-for-ml/window-functions.md), [Aggregation Patterns](../coding/sql-for-ml/aggregation-patterns.md), [Data Manipulation](../coding/sql-for-ml/data-manipulation.md), 2 SQL problems |

**Week 2 Checkpoint:** Can you implement k-means from scratch? Can you solve a medium LeetCode tree problem in under 25 minutes? Can you write a SQL window function query from memory?

---

## Week 3: Deep Learning — Fundamentals

**Goal:** Master neural network basics, backpropagation, and optimization.

| Day | Focus | Activities |
|---|---|---|
| **Mon** | Neural Network Basics | [Perceptrons & MLPs](../deep-learning/neural-network-basics/perceptrons-mlps.md), [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md), implement a neural network from scratch ([guide](../coding/implement-from-scratch/neural-network.md)) |
| **Tue** | Backprop & Loss | [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md), [Loss Functions](../deep-learning/neural-network-basics/loss-functions.md), [Weight Initialization](../deep-learning/neural-network-basics/weight-initialization.md) |
| **Wed** | Optimization | [SGD Variants](../deep-learning/optimization/sgd-variants.md), [Adam and Beyond](../deep-learning/optimization/adam-and-beyond.md), [Learning Rate Schedules](../deep-learning/optimization/learning-rate-schedules.md), implement training loop from scratch ([guide](../coding/implement-from-scratch/training-loop.md)) |
| **Thu** | Regularization & Training | [Batch Normalization](../deep-learning/optimization/batch-normalization.md), [Dropout & Regularization](../deep-learning/training-practices/dropout-regularization.md), [Data Augmentation](../deep-learning/training-practices/data-augmentation.md) |
| **Fri** | Advanced Training | [Transfer Learning](../deep-learning/training-practices/transfer-learning.md), [Mixed Precision](../deep-learning/training-practices/mixed-precision.md), [Distributed Training](../deep-learning/training-practices/distributed-training.md) |
| **Sat** | Debugging & PyTorch | [Debugging DL Models](../deep-learning/debugging-dl-models.md), [PyTorch Essentials](../coding/python-for-ml/pytorch-essentials.md), 2 LeetCode medium problems |

**Daily coding practice:** 2 LeetCode medium problems per day.

**Week 3 Checkpoint:** Can you derive backpropagation for a 2-layer network on a whiteboard? Can you explain the difference between Adam and SGD with momentum? Can you list 5 common reasons a neural network fails to converge and how to diagnose each?

---

## Week 4: Deep Learning — Architectures

**Goal:** Understand CNNs, RNNs, transformers, and advanced architectures.

| Day | Focus | Activities |
|---|---|---|
| **Mon** | CNNs & Modern Vision | [CNNs](../deep-learning/architectures/cnns.md), [Modern Vision Backbones](../deep-learning/architectures/modern-vision-backbones.md), practice designing a CNN architecture for image classification |
| **Tue** | Sequence Models | [RNNs, LSTMs, GRUs](../deep-learning/architectures/rnns-lstms-grus.md), practice explaining vanishing gradients and how LSTMs solve them |
| **Wed** | Attention & Transformers | [Attention Mechanisms](../deep-learning/architectures/attention-mechanisms.md), [Transformers](../deep-learning/architectures/transformers.md), implement attention from scratch ([guide](../coding/implement-from-scratch/attention-mechanism.md)) |
| **Thu** | Transformer Implementation | Implement a transformer block from scratch ([guide](../coding/implement-from-scratch/transformer-block.md)), [Graph Neural Networks](../deep-learning/architectures/graph-neural-networks.md) |
| **Fri** | Generative Models | [Autoencoders & VAEs](../deep-learning/architectures/autoencoders-vaes.md), [Modern Vision Backbones](../deep-learning/architectures/modern-vision-backbones.md), practice explaining the difference between autoencoders and VAEs |
| **Sat** | Review & Practice | Review all deep learning topics, 4 LeetCode medium problems |

**Week 4 Checkpoint:** Can you draw the transformer architecture from memory with all components labeled? Can you explain multi-head self-attention step by step? Can you compare CNNs, RNNs, and transformers for different input types?

---

## Week 5: NLP — Foundations & Language Models

**Goal:** Master NLP fundamentals and modern language model architectures.

| Day | Focus | Activities |
|---|---|---|
| **Mon** | Text Preprocessing | [Tokenization](../nlp/text-preprocessing/tokenization.md), [Embeddings](../nlp/text-preprocessing/embeddings.md), [Subword Methods](../nlp/text-preprocessing/subword-methods.md) |
| **Tue** | Classical NLP | [TF-IDF & BoW](../nlp/classical-nlp/tfidf-bow.md), [Named Entity Recognition](../nlp/classical-nlp/named-entity-recognition.md), [Text Classification](../nlp/classical-nlp/text-classification.md) |
| **Wed** | BERT | [BERT Family](../nlp/language-models/bert-family.md), practice explaining masked language modeling and next sentence prediction |
| **Thu** | GPT | [GPT Family](../nlp/language-models/gpt-family.md), practice explaining autoregressive language modeling and in-context learning |
| **Fri** | T5 & Scaling | [T5 & Encoder-Decoder](../nlp/language-models/t5-encoder-decoder.md), [Scaling Laws](../nlp/language-models/scaling-laws.md) |
| **Sat** | Review | Compare BERT vs GPT vs T5 on a whiteboard — architecture, training objective, use cases. 2 LeetCode medium problems |

**Daily coding practice:** 2 LeetCode medium problems per day.

**Week 5 Checkpoint:** Can you explain the difference between BERT (encoder-only), GPT (decoder-only), and T5 (encoder-decoder) with their training objectives? Can you explain why scaling laws matter for model performance?

---

## Week 6: NLP Fine-Tuning + GenAI

**Goal:** Master modern fine-tuning techniques and GenAI concepts.

| Day | Focus | Activities |
|---|---|---|
| **Mon** | Fine-Tuning | [Full Fine-Tuning](../nlp/fine-tuning/full-fine-tuning.md), [LoRA & PEFT](../nlp/fine-tuning/lora-peft.md), [Instruction Tuning](../nlp/fine-tuning/instruction-tuning.md) |
| **Tue** | RLHF & Evaluation | [RL Fundamentals](../deep-learning/reinforcement-learning/rl-fundamentals.md), [Policy Gradient Methods](../deep-learning/reinforcement-learning/policy-gradient-methods.md), [RLHF & DPO](../nlp/fine-tuning/rlhf-dpo.md), [Reasoning & RL](../genai/reasoning/index.md), [Perplexity](../nlp/evaluation/perplexity.md), [BLEU & ROUGE](../nlp/evaluation/bleu-rouge.md), [LLM as Judge](../nlp/evaluation/llm-as-judge.md) |
| **Wed** | RAG — Fundamentals | [RAG Fundamentals](../genai/rag/rag-fundamentals.md), [Chunking Strategies](../genai/rag/chunking-strategies.md), [Embedding Models](../genai/rag/embedding-models.md) |
| **Thu** | RAG — Advanced | [Vector Databases](../genai/rag/vector-databases.md), [Retrieval Strategies](../genai/rag/retrieval-strategies.md), [Reranking](../genai/rag/reranking.md), [Advanced RAG](../genai/rag/advanced-rag.md) |
| **Fri** | Prompt & Context Engineering | [Prompting Techniques](../genai/prompt-engineering/prompting-techniques.md), [Chain of Thought](../genai/prompt-engineering/chain-of-thought.md), [Few-Shot Prompting](../genai/prompt-engineering/few-shot-prompting.md), [Prompt Security](../genai/prompt-engineering/prompt-security.md), [Context Engineering](../genai/context-engineering/index.md), [AI Engineering Overview](../genai/ai-engineering/index.md), [Data-Centric AI Overview](../ml-fundamentals/data-centric-ai/index.md) |
| **Sat** | Agentic Systems, SLMs & Safety | [Agent Architectures](../genai/agentic-systems/agent-architectures.md), [Tool Use](../genai/agentic-systems/tool-use.md), [Multi-Agent Orchestration](../genai/agentic-systems/multi-agent-orchestration.md), [Small Language Models](../genai/inference-optimization/small-language-models.md), [Hallucination Detection](../genai/guardrails-safety/hallucination-detection.md), [Content Filtering](../genai/guardrails-safety/content-filtering.md), [LLM Security Overview](../genai/security/index.md), [Knowledge Distillation](../deep-learning/training-practices/knowledge-distillation.md), [Mechanistic Interpretability](../genai/llm-internals/mechanistic-interpretability.md) |

**Week 6 Checkpoint:** Can you explain when to use RAG vs fine-tuning vs prompt engineering? Can you design a RAG pipeline end-to-end? Can you describe the RLHF training process? When does a small language model make sense over a frontier API?

---

## Week 7: ML System Design + GenAI Production Systems

**Goal:** Learn to design ML systems end-to-end under interview conditions, with a focus on GenAI production architectures.

| Day | Focus | Activities |
|---|---|---|
| **Mon** | Framework | [Design Framework](../ml-system-design/design-framework.md), [Data Pipelines](../ml-system-design/data-engineering/data-pipelines.md), [Feature Stores](../ml-system-design/data-engineering/feature-stores.md) |
| **Tue** | Case Study 1 | [Recommendation System](../ml-system-design/case-studies/recommendation-system.md) — study the full design, then practice explaining it aloud (35 min timer) |
| **Wed** | Case Study 2 | [Search Ranking](../ml-system-design/case-studies/search-ranking.md), [Fraud Detection](../ml-system-design/case-studies/fraud-detection.md) — practice one aloud |
| **Thu** | GenAI Case Studies | [RAG Enterprise Search](../ml-system-design/genai-case-studies/rag-enterprise-search.md), [Code Generation System](../ml-system-design/genai-case-studies/code-generation-system.md), [AI Agent Platform](../ml-system-design/genai-case-studies/ai-agent-platform.md) — practice one aloud |
| **Fri** | GenAI Production Systems | [Conversational AI Platform](../ml-system-design/genai-production-systems/conversational-ai-platform.md), [Personalized AI Assistant](../ml-system-design/genai-production-systems/personalized-ai-assistant.md), [Guardrail System](../ml-system-design/genai-production-systems/guardrail-system.md) |
| **Sat** | Serving & MLOps | [Serving Architectures](../ml-system-design/model-serving/serving-architectures.md), [vLLM Internals](../genai/inference-optimization/vllm-internals.md), [SGLang Internals](../genai/inference-optimization/sglang-internals.md), [Experiment Tracking](../ml-system-design/mlops/experiment-tracking.md), [CI/CD for ML](../ml-system-design/mlops/ci-cd-for-ml.md), [Model Registry](../ml-system-design/mlops/model-registry.md) |

**Daily coding practice:** 1-2 LeetCode medium problems per day to stay sharp.

**Week 7 Checkpoint:** Can you walk through the design framework from memory (problem → metrics → data → model → serving → monitoring)? Can you design a recommendation system and a GenAI production system in 35 minutes without notes?

---

## Week 8: Behavioral + Company Prep + Mock Interviews + GenAI Production Deep Dive

**Goal:** Prepare behavioral stories, study target company, simulate interviews, and complete GenAI production system coverage.

| Day | Focus | Activities |
|---|---|---|
| **Mon** | Behavioral — STAR | [STAR Method](../behavioral/star-method.md), [Common Behavioral Questions](../behavioral/common-questions.md), write out 6 STAR stories covering: technical challenge, conflict, leadership, failure, ambiguity, cross-team collaboration |
| **Tue** | Behavioral — ML Specific | [ML-Specific Behavioral](../behavioral/ml-specific-behavioral.md), [Leadership Principles](../behavioral/leadership-principles.md), adapt stories to your target company's values |
| **Wed** | Company Prep | Read your target [Company Guide](../company-guides/index.md), read [company-specific behavioral page](../behavioral/company-specific/google.md) (replace with your target), review [Practice Platforms](../resources/practice-platforms.md) |
| **Thu** | GenAI Production & Mock — System Design | Study [Multi-Agent Orchestration System](../ml-system-design/genai-production-systems/multi-agent-orchestration-system.md), [Fine-Tuning Platform](../ml-system-design/genai-production-systems/fine-tuning-platform.md), [LLM Evaluation Pipeline](../ml-system-design/genai-production-systems/llm-evaluation-pipeline.md), [Plan-and-Execute](../genai/agentic-systems/plan-and-execute.md), [Agent Failure Modes](../genai/agentic-systems/agent-failure-modes.md). Then pick 1 case study at random, set a 35-min timer, design on paper |
| **Fri** | Mock Interview — Coding & Behavioral | 2 medium LeetCode problems (45 min total, no hints). Then practice 3 behavioral questions aloud with a friend or on camera |
| **Sat** | Final Review | Review all self-assessment areas. Revisit weak spots. Skim [Papers to Read](../resources/papers-to-read.md) for 2-3 key papers. Review [Cheat Sheets](../resources/cheat-sheets.md) for last-minute refresh. Rest well |

**Week 8 Checkpoint:** Can you deliver 6 STAR stories fluently without notes? Can you design any traditional or GenAI system design case study in 35 minutes? Can you solve medium LeetCode problems in under 20 minutes each?

---

## Final Self-Assessment

Rate yourself after completing the plan. Compare with your starting assessment.

| Area | Week 1 (1-5) | Week 8 (1-5) |
|---|---|---|
| ML Fundamentals | ___ | ___ |
| Deep Learning | ___ | ___ |
| NLP/GenAI | ___ | ___ |
| System Design | ___ | ___ |
| Coding | ___ | ___ |
| Behavioral | ___ | ___ |

**Target:** All areas rated 4+ before your interview.

## Tips for the 8-Week Plan

- **Use your rest day.** Burnout is real. Take one full day off per week — your brain consolidates learning during rest.
- **Spaced repetition works.** Revisit Week 1 material briefly in Week 4, and Week 3 material in Week 6.
- **Practice system design aloud.** Thinking through a design silently is very different from explaining it to an interviewer.
- **Time your coding practice.** LeetCode problems have no value if you spend 2 hours on a medium — aim for 20-25 minutes.
- **Write your STAR stories down first**, then practice saying them. The written version is your backup; the spoken version is what matters.
- **Track your progress.** Use the checkpoints honestly. If you are not hitting 4+ by Week 6, shift Week 7-8 time to your weakest area.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What daily time commitment does the 8-week standard study plan require?", "options": ["1-2 hours per day, 3 days per week", "3-4 hours per day, 6 days per week with one rest day", "8 hours per day, 7 days per week", "No fixed schedule, study at your own pace"], "correct": 1, "explanation": "The 8-week plan balances thorough coverage with sustainability. 3-4 hours daily with 6 days per week allows one rest day for brain consolidation while maintaining consistent progress. This is more intensive than the 12-week plan but less aggressive than the 4-week plan."}, {"question": "Why does the 8-week plan include a rest day each week?", "options": ["The plan is too short to need rest", "Burnout is real and the brain consolidates learning during rest; taking one full day off per week improves long-term retention and prevents diminishing returns from exhaustion", "Rest days are only for physical exercise", "The rest day is for catching up on missed material"], "correct": 1, "explanation": "Neuroscience research shows that sleep and rest periods are when the brain consolidates new learning into long-term memory. Studying every day without breaks leads to diminishing returns, reduced retention, and eventual burnout. The rest day is a strategic investment in learning effectiveness."}, {"question": "What is the purpose of spaced repetition mentioned in the 8-week plan tips?", "options": ["It means studying the same material every day", "Revisiting Week 1 material briefly in Week 4 and Week 3 material in Week 6 combats the forgetting curve, ensuring foundational concepts remain fresh throughout the study period", "Spaced repetition is only for vocabulary learning", "It means spacing out your study sessions randomly"], "correct": 1, "explanation": "The Ebbinghaus forgetting curve shows that without reinforcement, most learning is lost within days. Spaced repetition at increasing intervals (review after 1 week, then 3 weeks) moves knowledge into long-term memory. The plan schedules brief reviews of earlier material during later weeks."}, {"question": "What is the Week 7 system design checkpoint asking you to verify?", "options": ["That you can implement a recommendation system in code", "That you can walk through the design framework from memory (problem, metrics, data, model, serving, monitoring) and design a recommendation system in 35 minutes without notes", "That you have read all system design papers", "That you can solve coding problems in system design context"], "correct": 1, "explanation": "The checkpoint tests two critical skills: memorized framework recall (the 6-step structure that organizes your response) and time-bounded execution (35 minutes is typical for a real interview). Being able to design without notes proves genuine understanding rather than pattern matching to reference materials."}, {"question": "How should you prepare for the behavioral interview round according to the 8-week plan?", "options": ["Wing it with general impressions", "Write out 6 STAR stories covering technical challenge, conflict, leadership, failure, ambiguity, and cross-team collaboration, then practice saying them aloud without notes until fluent", "Only prepare technical stories", "Memorize answers word-for-word"], "correct": 1, "explanation": "Written stories serve as backup; spoken fluency is what matters in interviews. The STAR method (Situation, Task, Action, Result) provides structure. Six stories covering different competencies ensure you have relevant examples for any behavioral question. Practicing aloud without notes builds the natural delivery that interviewers expect."}]'></div>

<div class="flashcard-deck" data-deck-id="8-week-plan" data-cards='[{"front": "What daily time commitment does the 8-week study plan require?", "back": "3-4 hours per day, 6 days per week with one rest day. This balances thorough coverage with sustainability."}, {"front": "Why does the 8-week plan include a rest day each week?", "back": "Burnout is real and the brain consolidates learning during rest. Taking one full day off improves long-term retention and prevents diminishing returns."}, {"front": "What is the purpose of spaced repetition in the 8-week plan?", "back": "Revisiting Week 1 material briefly in Week 4 and Week 3 material in Week 6 combats the forgetting curve, keeping foundational concepts fresh."}, {"front": "What is the Week 7 system design checkpoint testing?", "back": "That you can walk through the design framework from memory (problem, metrics, data, model, serving, monitoring) and design in 35 minutes without notes."}, {"front": "How should you prepare behavioral stories for the 8-week plan?", "back": "Write 6 STAR stories covering technical challenge, conflict, leadership, failure, ambiguity, and cross-team collaboration. Practice aloud without notes."}, {"front": "What distinguishes the 8-week plan from the 4-week plan?", "back": "The 8-week plan is 3-4 hours/day, 6 days/week with one rest day. The 4-week plan is 5-6 hours/day, 7 days/week. The 8-week plan is more sustainable."}]'></div>

<div class="topic-nav" data-graph='{"current":{"id":"8-week-plan","label":"8-Week Standard Plan","url":"./"},"related":[{"id":"4-week-plan","label":"4-Week Intensive Plan","url":"4-week-plan.md","desc":"5-6 hrs/day — for candidates with time pressure"},{"id":"12-week-plan","label":"12-Week Relaxed Plan","url":"12-week-plan.md","desc":"2-3 hrs/day — deepest coverage with paper reading"},{"id":"role-based-tracks","label":"Role-Based Tracks","url":"role-based-tracks.md","desc":"Customize by MLE, AI Eng, Research, Applied Sci"},{"id":"company-specific","label":"Company-Specific Plans","url":"company-specific/index.md","desc":"Google, Meta, Anthropic, OpenAI and more"},{"id":"ml-system-design","label":"ML System Design","url":"../ml-system-design/design-framework.md","desc":"The 6-step framework for design interviews"},{"id":"dsa-patterns","label":"DSA Patterns","url":"../coding/dsa-patterns/index.md","desc":"Algorithm patterns for coding rounds"}]}'></div>
