---
title: "4-Week Intensive Study Plan"
tags:
  - study-plans
  - intensive-plan
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# 4-Week Intensive Study Plan

A day-by-day schedule for candidates with interviews in under a month. This plan assumes some prior ML exposure — if you are starting from scratch, consider the [8-week plan](8-week-plan.md) instead.

**Time commitment:** 5-6 hours/day, 7 days/week

    ???+ eli5 "🧸 Explain Like I'm 5"
        The 4-week plan is triage mode: you have 28 days and need to cover the most interview-critical material first, practicing under time pressure from day one. It cuts ruthlessly — some topics get one session instead of a week. If you have more time, use the 8- or 12-week plan for better retention. Use this plan when you have a scheduled interview and can't delay.

```mermaid
graph TD
    Math[Math Foundations] --> ML[ML Fundamentals]
    Code[Coding & DSA] --> ML
    ML --> DL[Deep Learning]
    DL --> NLP[NLP & GenAI]
    ML --> SD[ML System Design]
    DL --> SD
    SD --> Beh[Behavioral Prep]
    Beh --> Mock[Mock Interviews]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "Week-by-Week"
    ## Week 1: ML Fundamentals + Coding Foundations
    
    **Goal:** Lock down core ML concepts and build coding fluency.
    
    ### Day 1 — Linear Models & Evaluation
    
    - [ ] Theory: [Linear Regression](../ml-fundamentals/supervised-learning/linear-regression.md)
    - [ ] Theory: [Logistic Regression](../ml-fundamentals/supervised-learning/logistic-regression.md)
    - [ ] Theory: [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md)
    - [ ] Coding: Implement linear regression from scratch — [guide](../coding/implement-from-scratch/linear-regression.md)
    - [ ] Practice: 3 LeetCode easy problems (arrays/strings)
    
    ### Day 2 — Tree-Based Methods
    
    - [ ] Theory: [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md)
    - [ ] Theory: [Gradient Boosting](../ml-fundamentals/supervised-learning/gradient-boosting.md)
    - [ ] Coding: Implement a decision tree from scratch — [guide](../coding/implement-from-scratch/decision-tree.md)
    - [ ] Practice: 3 LeetCode medium problems (trees)
    
    ### Day 3 — SVMs, Naive Bayes & Unsupervised
    
    - [ ] Theory: [SVMs](../ml-fundamentals/supervised-learning/svms.md)
    - [ ] Theory: [Naive Bayes](../ml-fundamentals/supervised-learning/naive-bayes.md)
    - [ ] Theory: [Clustering](../ml-fundamentals/unsupervised-learning/clustering.md)
    - [ ] Coding: Implement k-means from scratch — [guide](../coding/implement-from-scratch/kmeans.md)
    - [ ] Practice: 3 LeetCode medium problems (sorting/searching)
    
    ### Day 4 — Feature Engineering & Model Selection
    
    - [ ] Theory: [Feature Selection](../ml-fundamentals/feature-engineering/feature-selection.md)
    - [ ] Theory: [Feature Transformation](../ml-fundamentals/feature-engineering/feature-transformation.md)
    - [ ] Theory: [Handling Missing Data](../ml-fundamentals/feature-engineering/handling-missing-data.md)
    - [ ] Theory: [Encoding Categorical Variables](../ml-fundamentals/feature-engineering/encoding-categorical.md)
    - [ ] Practice: 3 LeetCode medium problems (hash maps/sets)
    
    ### Day 5 — Regularization, Bias-Variance & Cross-Validation
    
    - [ ] Theory: [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md)
    - [ ] Theory: [Regularization](../ml-fundamentals/regularization.md)
    - [ ] Theory: [Cross-Validation](../ml-fundamentals/cross-validation.md)
    - [ ] Theory: [Hyperparameter Tuning](../ml-fundamentals/hyperparameter-tuning.md)
    - [ ] Practice: 3 LeetCode medium problems (dynamic programming)
    
    ### Day 6 — Probabilistic Foundations & Metrics Deep Dive
    
    - [ ] Theory: [Probabilistic Foundations](../ml-fundamentals/probabilistic-foundations.md)
    - [ ] Theory: [Regression Metrics](../ml-fundamentals/evaluation-metrics/regression-metrics.md)
    - [ ] Theory: [Ranking Metrics](../ml-fundamentals/evaluation-metrics/ranking-metrics.md)
    - [ ] Theory: [Calibration](../ml-fundamentals/evaluation-metrics/calibration.md)
    - [ ] Theory: [Data-Centric AI Overview](../ml-fundamentals/data-centric-ai/index.md) — paradigm shift and methodology
    - [ ] Practice: 3 LeetCode medium problems (graphs)
    
    ### Day 7 — Python for ML & Week 1 Self-Assessment
    
    - [ ] Review: [NumPy Essentials](../coding/python-for-ml/numpy-essentials.md)
    - [ ] Review: [Pandas Essentials](../coding/python-for-ml/pandas-essentials.md)
    - [ ] Review: [Scikit-learn Patterns](../coding/python-for-ml/scikit-learn-patterns.md)
    - [ ] Practice: 2 LeetCode medium problems (timed, 30 min each)
    
    **Week 1 Checkpoint:** Can you explain every ML fundamental from memory? Can you implement logistic regression, a decision tree, and k-means without looking at reference code? If not, spend an extra day reviewing weak areas before moving on.
    
    ---
    
    ## Week 2: Deep Learning + NLP
    
    **Goal:** Master neural network fundamentals and core NLP concepts.
    
    ### Day 8 — Neural Network Basics
    
    - [ ] Theory: [Perceptrons & MLPs](../deep-learning/neural-network-basics/perceptrons-mlps.md)
    - [ ] Theory: [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md)
    - [ ] Theory: [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md)
    - [ ] Coding: Implement a neural network from scratch — [guide](../coding/implement-from-scratch/neural-network.md)
    - [ ] Practice: 2 LeetCode medium problems
    
    ### Day 9 — Loss, Initialization & Optimization
    
    - [ ] Theory: [Loss Functions](../deep-learning/neural-network-basics/loss-functions.md)
    - [ ] Theory: [Weight Initialization](../deep-learning/neural-network-basics/weight-initialization.md)
    - [ ] Theory: [SGD Variants](../deep-learning/optimization/sgd-variants.md)
    - [ ] Theory: [Adam and Beyond](../deep-learning/optimization/adam-and-beyond.md)
    - [ ] Practice: Implement a training loop from scratch — [guide](../coding/implement-from-scratch/training-loop.md)
    
    ### Day 10 — Training Practices & CNNs
    
    - [ ] Theory: [Batch Normalization](../deep-learning/optimization/batch-normalization.md)
    - [ ] Theory: [Dropout & Regularization](../deep-learning/training-practices/dropout-regularization.md)
    - [ ] Theory: [Data Augmentation](../deep-learning/training-practices/data-augmentation.md)
    - [ ] Theory: [CNNs](../deep-learning/architectures/cnns.md)
    - [ ] Practice: 2 LeetCode medium problems
    
    ### Day 11 — RNNs, Transformers & Attention
    
    - [ ] Theory: [RNNs, LSTMs, GRUs](../deep-learning/architectures/rnns-lstms-grus.md)
    - [ ] Theory: [Attention Mechanisms](../deep-learning/architectures/attention-mechanisms.md)
    - [ ] Theory: [Transformers](../deep-learning/architectures/transformers.md)
    - [ ] Coding: Implement an attention mechanism from scratch — [guide](../coding/implement-from-scratch/attention-mechanism.md)
    - [ ] Practice: 2 LeetCode medium problems
    
    ### Day 12 — Advanced DL Topics
    
    - [ ] Theory: [Learning Rate Schedules](../deep-learning/optimization/learning-rate-schedules.md)
    - [ ] Theory: [Transfer Learning](../deep-learning/training-practices/transfer-learning.md)
    - [ ] Theory: [Mixed Precision Training](../deep-learning/training-practices/mixed-precision.md)
    - [ ] Theory: [Autoencoders & VAEs](../deep-learning/architectures/autoencoders-vaes.md)
    - [ ] Theory: [State Space Models](../genai/llm-internals/state-space-models.md) — Mamba, S4, selective SSM
    - [ ] Theory: [Modern Vision Backbones](../deep-learning/architectures/modern-vision-backbones.md) — ViT, ConvNeXt, hybrid vision models
    - [ ] Practice: Implement a transformer block — [guide](../coding/implement-from-scratch/transformer-block.md)
    
    ### Day 13 — NLP Foundations
    
    - [ ] Theory: [Tokenization](../nlp/text-preprocessing/tokenization.md)
    - [ ] Theory: [Embeddings](../nlp/text-preprocessing/embeddings.md)
    - [ ] Theory: [Subword Methods](../nlp/text-preprocessing/subword-methods.md)
    - [ ] Theory: [TF-IDF & BoW](../nlp/classical-nlp/tfidf-bow.md)
    - [ ] Practice: 2 LeetCode medium problems
    
    ### Day 14 — Language Models & NLP Applications
    
    - [ ] Theory: [BERT Family](../nlp/language-models/bert-family.md)
    - [ ] Theory: [GPT Family](../nlp/language-models/gpt-family.md)
    - [ ] Theory: [T5 & Encoder-Decoder](../nlp/language-models/t5-encoder-decoder.md)
    - [ ] Theory: [Scaling Laws](../nlp/language-models/scaling-laws.md)
    
    **Week 2 Checkpoint:** Can you draw the transformer architecture from memory and explain each component? Can you explain the difference between BERT (masked LM) and GPT (autoregressive LM)? Can you implement backpropagation for a simple network on a whiteboard?
    
    ---
    
    ## Week 3: GenAI + ML System Design
    
    **Goal:** Master modern GenAI concepts and learn to design ML systems end-to-end.
    
    ### Day 15 — RAG Fundamentals
    
    - [ ] Theory: [RAG Fundamentals](../genai/rag/rag-fundamentals.md)
    - [ ] Theory: [Chunking Strategies](../genai/rag/chunking-strategies.md)
    - [ ] Theory: [Embedding Models](../genai/rag/embedding-models.md)
    - [ ] Theory: [Vector Databases](../genai/rag/vector-databases.md)
    - [ ] Practice: Design a RAG pipeline for a document Q&A system (sketch on paper)
    
    ### Day 16 — Advanced RAG & Prompt Engineering
    
    - [ ] Theory: [Retrieval Strategies](../genai/rag/retrieval-strategies.md)
    - [ ] Theory: [Reranking](../genai/rag/reranking.md)
    - [ ] Theory: [Advanced RAG](../genai/rag/advanced-rag.md)
    - [ ] Theory: [Context Engineering](../genai/context-engineering/index.md) — context budgeting, compaction, agent harness
    - [ ] Theory: [Prompting Techniques](../genai/prompt-engineering/prompting-techniques.md)
    - [ ] Theory: [Chain of Thought](../genai/prompt-engineering/chain-of-thought.md)
    
    ### Day 17 — Prompt Engineering & Fine-Tuning
    
    - [ ] Theory: [Few-Shot Prompting](../genai/prompt-engineering/few-shot-prompting.md)
    - [ ] Theory: [Prompt Security](../genai/prompt-engineering/prompt-security.md)
    - [ ] Theory: [Full Fine-Tuning](../nlp/fine-tuning/full-fine-tuning.md)
    - [ ] Theory: [LoRA & PEFT](../nlp/fine-tuning/lora-peft.md)
    - [ ] Practice: Write 3 effective prompts for different use cases (classification, generation, reasoning)
    
    ### Day 18 — Agentic Systems & Safety
    
    - [ ] Theory: [Agent Architectures](../genai/agentic-systems/agent-architectures.md)
    - [ ] Theory: [Tool Use](../genai/agentic-systems/tool-use.md)
    - [ ] Theory: [Multi-Agent Orchestration](../genai/agentic-systems/multi-agent-orchestration.md)
    - [ ] Theory: [Hallucination Detection](../genai/guardrails-safety/hallucination-detection.md)
    - [ ] Theory: [Content Filtering](../genai/guardrails-safety/content-filtering.md)
    - [ ] Theory: [LLM Security Overview](../genai/security/index.md) — OWASP LLM Top 10 and attack surface
    - [ ] Theory: [Prompt Injection](../genai/security/prompt-injection-deep-dive.md) — direct, indirect, and defenses
    
    ### Day 19 — System Design Framework + Case Study 1
    
    - [ ] Theory: [Design Framework](../ml-system-design/design-framework.md)
    - [ ] Case Study: [Recommendation System](../ml-system-design/case-studies/recommendation-system.md)
    - [ ] Case Study: [Search Ranking](../ml-system-design/case-studies/search-ranking.md)
    - [ ] Practice: Walk through the recommendation system design out loud (35 min timer)
    
    ### Day 20 — System Design Case Studies 2 & 3
    
    - [ ] Case Study: [Fraud Detection](../ml-system-design/case-studies/fraud-detection.md)
    - [ ] Case Study: [Content Moderation](../ml-system-design/case-studies/content-moderation.md)
    - [ ] Case Study: [Ad Click Prediction](../ml-system-design/case-studies/ad-click-prediction.md)
    - [ ] Practice: Walk through fraud detection design out loud (35 min timer)
    
    ### Day 21 — System Design: Infrastructure & Serving
    
    - [ ] Theory: [Data Pipelines](../ml-system-design/data-engineering/data-pipelines.md)
    - [ ] Theory: [Feature Stores](../ml-system-design/data-engineering/feature-stores.md)
    - [ ] Theory: [Serving Architectures](../ml-system-design/model-serving/serving-architectures.md)
    - [ ] Theory: [Model Monitoring](../ml-system-design/model-serving/model-monitoring.md)
    - [ ] Theory: [A/B Testing](../ml-system-design/model-serving/ab-testing.md)
    
    **Week 3 Checkpoint:** Can you design a recommendation system end-to-end in 35 minutes? Can you explain RAG, prompt engineering tradeoffs, and when to use fine-tuning vs. prompting? If not, revisit the relevant case studies and practice explaining them aloud.
    
    ---
    
    ## Week 4: Behavioral, Coding Polish & Mock Interviews
    
    **Goal:** Polish weak areas, prepare behavioral stories, and simulate real interviews.
    
    ### Day 22 — Behavioral Prep: STAR Method & Core Questions
    
    - [ ] Review: [STAR Method](../behavioral/star-method.md)
    - [ ] Review: [Common Behavioral Questions](../behavioral/common-questions.md)
    - [ ] Review: [ML-Specific Behavioral](../behavioral/ml-specific-behavioral.md)
    - [ ] Practice: Write out 5 STAR stories covering: technical challenge, conflict resolution, leadership, failure, ambiguity
    - [ ] Practice: 2 LeetCode medium problems (timed)
    
    ### Day 23 — Behavioral Prep: Company-Specific
    
    - [ ] Review: [Leadership Principles](../behavioral/leadership-principles.md)
    - [ ] Target company guide: [Company Guides](../company-guides/index.md) — read your target company's page
    - [ ] Practice: Adapt your 5 STAR stories to the target company's values
    - [ ] Practice: 2 LeetCode medium problems (timed)
    
    ### Day 24 — NLP Evaluation & Advanced GenAI
    
    - [ ] Theory: [Perplexity](../nlp/evaluation/perplexity.md)
    - [ ] Theory: [BLEU & ROUGE](../nlp/evaluation/bleu-rouge.md)
    - [ ] Theory: [LLM as Judge](../nlp/evaluation/llm-as-judge.md)
    - [ ] Theory: [Instruction Tuning](../nlp/fine-tuning/instruction-tuning.md)
    - [ ] Theory: [RL Fundamentals](../deep-learning/reinforcement-learning/rl-fundamentals.md) — value functions and policy gradients (RLHF prerequisite)
    - [ ] Theory: [RLHF & DPO](../nlp/fine-tuning/rlhf-dpo.md)
    - [ ] Theory: [Reasoning & RL](../genai/reasoning/index.md) — overview of reasoning capabilities in LLMs
    - [ ] Coding: Implement [DPO/GRPO loss](../coding/genai-from-scratch/dpo-grpo-loss.md) from scratch
    - [ ] Coding: Implement [speculative decoding](../coding/genai-from-scratch/speculative-decoding.md)
    - [ ] Coding: Implement [Flash Attention / Triton kernel](../coding/genai-from-scratch/triton-softmax-kernel.md) — forward pass in Triton
    
    ### Day 25 — Remaining System Design Cases
    
    - [ ] Case Study: [Document Intelligence](../ml-system-design/case-studies/document-intelligence.md)
    - [ ] Case Study: [Chatbot System](../ml-system-design/case-studies/chatbot-system.md)
    - [ ] Case Study: [Real-Time Personalization](../ml-system-design/case-studies/real-time-personalization.md)
    - [ ] Theory: [Experiment Tracking](../ml-system-design/mlops/experiment-tracking.md)
    - [ ] Theory: [CI/CD for ML](../ml-system-design/mlops/ci-cd-for-ml.md)
    
    ### Day 26 — Coding Deep Dive, SQL & GenAI from Scratch
    
    - [ ] Review: [Pattern Cheat Sheet](../coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md)
    - [ ] Review: [Window Functions](../coding/sql-for-ml/window-functions.md)
    - [ ] Review: [Aggregation Patterns](../coding/sql-for-ml/aggregation-patterns.md)
    - [ ] Coding: Implement [MCP server](../coding/genai-from-scratch/mcp-server.md) and [A2A server](../coding/genai-from-scratch/a2a-server.md)
    - [ ] Coding: Implement [MoE router](../coding/genai-from-scratch/moe-router.md) from scratch
    - [ ] Coding: Implement [contrastive embeddings](../coding/genai-from-scratch/contrastive-embeddings.md)
    - [ ] Practice: 4 LeetCode medium/hard problems (mixed topics, timed)
    
    ### Day 27 — Mock Interview Day 1
    
    - [ ] Morning: Full system design mock (45 min) — pick a case study at random, set a timer, design on paper/whiteboard
    - [ ] Midday: Full coding mock (45 min) — 2 medium LeetCode problems back-to-back, no hints
    - [ ] Afternoon: Behavioral mock (30 min) — have a friend ask you 5 behavioral questions, answer using STAR
    - [ ] Evening: Review [Papers to Read](../resources/papers-to-read.md) — skim 2-3 key papers
    
    ### Day 28 — Final Review & Mock Interview Day 2
    
    - [ ] Morning: Review all self-assessment areas — revisit anything rated below 4
    - [ ] Midday: Full system design mock (45 min) — different case study than Day 27
    - [ ] Afternoon: Full coding mock (45 min) — 2 medium/hard problems, no hints
    - [ ] Evening: Behavioral polish — practice your 2 weakest STAR stories aloud
    - [ ] Review: [Cheat Sheets](../resources/cheat-sheets.md) for last-minute refresh
    - [ ] Review: [Rapid-Fire Questions](../resources/rapid-fire-questions.md) for quick concept recall

=== "By Topic"
    ## Before You Start: Self-Assessment
    
    Rate yourself (1-5) on each area. Focus extra time on anything rated 3 or below.
    
    | Area | Topics to Check | Your Rating (1-5) |
    |---|---|---|
    | ML Basics | Can you explain bias-variance tradeoff, regularization, cross-validation from memory? | ___ |
    | Deep Learning | Can you derive backprop for a 2-layer network? Explain attention? | ___ |
    | NLP/GenAI | Do you know the difference between BERT and GPT architectures? What is RAG? | ___ |
    | System Design | Can you sketch a recommendation system end-to-end in 35 minutes? | ___ |
    | Coding | Can you implement gradient descent, a decision tree, k-means from scratch? | ___ |
    | Behavioral | Do you have 5+ STAR stories ready covering different competencies? | ___ |
    | **Math** | Can you derive gradients, explain eigendecomposition, apply Bayes' theorem? | ___ |
    
    !!! tip "Math Foundations"
        If you rate yourself 3 or below on Math, spend Day 0 reviewing the [Math Foundations](../math-foundations/index.md) self-assessment questions. Focus on [Derivatives & Gradients](../math-foundations/calculus/derivatives-gradients.md), [Eigendecomposition](../math-foundations/linear-algebra/eigendecomposition.md), and [Probability Fundamentals](../math-foundations/probability-statistics/probability-fundamentals.md) — these cover 80% of math interview questions.

=== "Key Milestones"
    ## Final Self-Assessment
    
    Rate yourself again after completing the plan. You should see improvement in every area.
    
    | Area | Pre-Study (1-5) | Post-Study (1-5) |
    |---|---|---|
    | ML Fundamentals | ___ | ___ |
    | Deep Learning | ___ | ___ |
    | NLP/GenAI | ___ | ___ |
    | System Design | ___ | ___ |
    | Coding | ___ | ___ |
    | Behavioral | ___ | ___ |
    
    **Target:** All areas rated 4+ before your interview. If any area is below 4, prioritize it in your remaining time.
    
    ## Tips for the 4-Week Plan
    
    - **Protect your time.** 5-6 hours/day is a lot. Block it on your calendar and treat it like a job.
    - **Sleep matters.** Don't sacrifice sleep for study hours — tired brains don't retain information.
    - **Active recall > passive reading.** Close the notes and try to explain concepts from memory.
    - **Time yourself.** System design and coding questions have time limits — practice under pressure.
    - **Don't aim for perfection.** Cover the material at the plan's pace. You can always circle back to weak areas.
    
    ## Knowledge Check
    
    <div class="quiz" data-questions='[{"question": "What prior assumption does the 4-week intensive plan make about candidates?", "options": ["No prior ML experience is needed", "Candidates have some prior ML exposure; those starting from scratch should consider the 8-week or 12-week plans instead", "Candidates must have a PhD in ML", "Candidates should have 5+ years of industry experience"], "correct": 1, "explanation": "The 4-week plan moves at 5-6 hours per day, 7 days per week, which is unsustainable without foundational knowledge. It assumes candidates understand basic ML concepts and can implement simple algorithms. Starting from scratch at this pace leads to superficial understanding and burnout."}, {"question": "What is the recommended approach for the Day 27-28 mock interviews in the 4-week plan?", "options": ["Practice silently on paper", "Full system design mock (45 min timer, pick random case study), full coding mock (45 min, 2 medium problems, no hints), and behavioral mock (practice with a friend or on camera), then review cheat sheets", "Only practice coding problems", "Skip mocks and review theory instead"], "correct": 1, "explanation": "Mock interviews simulate real conditions: time pressure, no hints, and the need to articulate thinking aloud. Day 27-28 combine all three interview types. The system design mock tests your ability to structure a design in 45 minutes. The coding mock tests speed and pattern recognition. The behavioral mock tests STAR story fluency."}, {"question": "Why does the plan include a math foundations self-assessment before starting?", "options": ["Math is tested separately in interviews", "If you rate 3 or below on math, spending Day 0 on derivatives, gradients, eigendecomposition, and probability fundamentals provides the foundation that accelerates every subsequent topic", "Math is the most important topic in the plan", "The math review is optional"], "correct": 1, "explanation": "Math foundations (linear algebra, calculus, probability) underpin every ML concept in the plan. Weak math foundations cause cascading confusion in deep learning, optimization, and probabilistic ML topics. A focused Day 0 review of the most commonly tested math areas (gradients, eigendecomposition, Bayes theorem) prevents this."}, {"question": "How should you allocate time during the 4-week plan given the 5-6 hours daily commitment?", "options": ["Spend all 6 hours on coding practice", "Balance theory reading (2-3 hours), coding practice (1-2 hours), and system design practice (1 hour), adjusting based on self-assessment gaps", "Only study topics you already know well", "Alternate between full days of coding and full days of theory"], "correct": 1, "explanation": "The daily structure balances theory (reading and understanding concepts), coding (LeetCode problems and implementation exercises), and system design (case study practice). Adjusting based on self-assessment ensures time goes to areas of greatest need rather than comfortable review."}, {"question": "What should you do if you are not hitting 4+ on self-assessment areas by Week 3 of the 4-week plan?", "options": ["Continue at the same pace and hope for improvement", "Shift Week 4 time to your weakest area, prioritize targeted practice over breadth, and consider extending your study timeline if possible", "Give up on the interview", "Switch to the 12-week plan mid-way"], "correct": 1, "explanation": "By Week 3, you should know your weak spots clearly. Week 4 should prioritize these areas over completing every planned activity. If multiple areas are below 4, the 4-week timeline may be insufficient and extending the study period or focusing on the most heavily weighted interview areas is more effective."}]'></div>

## Before You Start: Self-Assessment

Rate yourself (1-5) on each area. Focus extra time on anything rated 3 or below.

| Area | Topics to Check | Your Rating (1-5) |
|---|---|---|
| ML Basics | Can you explain bias-variance tradeoff, regularization, cross-validation from memory? | ___ |
| Deep Learning | Can you derive backprop for a 2-layer network? Explain attention? | ___ |
| NLP/GenAI | Do you know the difference between BERT and GPT architectures? What is RAG? | ___ |
| System Design | Can you sketch a recommendation system end-to-end in 35 minutes? | ___ |
| Coding | Can you implement gradient descent, a decision tree, k-means from scratch? | ___ |
| Behavioral | Do you have 5+ STAR stories ready covering different competencies? | ___ |
| **Math** | Can you derive gradients, explain eigendecomposition, apply Bayes' theorem? | ___ |

!!! tip "Math Foundations"
    If you rate yourself 3 or below on Math, spend Day 0 reviewing the [Math Foundations](../math-foundations/index.md) self-assessment questions. Focus on [Derivatives & Gradients](../math-foundations/calculus/derivatives-gradients.md), [Eigendecomposition](../math-foundations/linear-algebra/eigendecomposition.md), and [Probability Fundamentals](../math-foundations/probability-statistics/probability-fundamentals.md) — these cover 80% of math interview questions.

---

```mermaid
timeline
    title 4-Week Intensive Plan
    Week 1 : ML Fundamentals & Coding
    Week 2 : Deep Learning & NLP
    Week 3 : GenAI & System Design
    Week 4 : Behavioral & Mock Interviews
```

## Week 1: ML Fundamentals + Coding Foundations

**Goal:** Lock down core ML concepts and build coding fluency.

### Day 1 — Linear Models & Evaluation

- [ ] Theory: [Linear Regression](../ml-fundamentals/supervised-learning/linear-regression.md)
- [ ] Theory: [Logistic Regression](../ml-fundamentals/supervised-learning/logistic-regression.md)
- [ ] Theory: [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md)
- [ ] Coding: Implement linear regression from scratch — [guide](../coding/implement-from-scratch/linear-regression.md)
- [ ] Practice: 3 LeetCode easy problems (arrays/strings)

### Day 2 — Tree-Based Methods

- [ ] Theory: [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md)
- [ ] Theory: [Gradient Boosting](../ml-fundamentals/supervised-learning/gradient-boosting.md)
- [ ] Coding: Implement a decision tree from scratch — [guide](../coding/implement-from-scratch/decision-tree.md)
- [ ] Practice: 3 LeetCode medium problems (trees)

### Day 3 — SVMs, Naive Bayes & Unsupervised

- [ ] Theory: [SVMs](../ml-fundamentals/supervised-learning/svms.md)
- [ ] Theory: [Naive Bayes](../ml-fundamentals/supervised-learning/naive-bayes.md)
- [ ] Theory: [Clustering](../ml-fundamentals/unsupervised-learning/clustering.md)
- [ ] Coding: Implement k-means from scratch — [guide](../coding/implement-from-scratch/kmeans.md)
- [ ] Practice: 3 LeetCode medium problems (sorting/searching)

### Day 4 — Feature Engineering & Model Selection

- [ ] Theory: [Feature Selection](../ml-fundamentals/feature-engineering/feature-selection.md)
- [ ] Theory: [Feature Transformation](../ml-fundamentals/feature-engineering/feature-transformation.md)
- [ ] Theory: [Handling Missing Data](../ml-fundamentals/feature-engineering/handling-missing-data.md)
- [ ] Theory: [Encoding Categorical Variables](../ml-fundamentals/feature-engineering/encoding-categorical.md)
- [ ] Practice: 3 LeetCode medium problems (hash maps/sets)

### Day 5 — Regularization, Bias-Variance & Cross-Validation

- [ ] Theory: [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md)
- [ ] Theory: [Regularization](../ml-fundamentals/regularization.md)
- [ ] Theory: [Cross-Validation](../ml-fundamentals/cross-validation.md)
- [ ] Theory: [Hyperparameter Tuning](../ml-fundamentals/hyperparameter-tuning.md)
- [ ] Practice: 3 LeetCode medium problems (dynamic programming)

### Day 6 — Probabilistic Foundations & Metrics Deep Dive

- [ ] Theory: [Probabilistic Foundations](../ml-fundamentals/probabilistic-foundations.md)
- [ ] Theory: [Regression Metrics](../ml-fundamentals/evaluation-metrics/regression-metrics.md)
- [ ] Theory: [Ranking Metrics](../ml-fundamentals/evaluation-metrics/ranking-metrics.md)
- [ ] Theory: [Calibration](../ml-fundamentals/evaluation-metrics/calibration.md)
- [ ] Theory: [Data-Centric AI Overview](../ml-fundamentals/data-centric-ai/index.md) — paradigm shift and methodology
- [ ] Practice: 3 LeetCode medium problems (graphs)

### Day 7 — Python for ML & Week 1 Self-Assessment

- [ ] Review: [NumPy Essentials](../coding/python-for-ml/numpy-essentials.md)
- [ ] Review: [Pandas Essentials](../coding/python-for-ml/pandas-essentials.md)
- [ ] Review: [Scikit-learn Patterns](../coding/python-for-ml/scikit-learn-patterns.md)
- [ ] Practice: 2 LeetCode medium problems (timed, 30 min each)

**Week 1 Checkpoint:** Can you explain every ML fundamental from memory? Can you implement logistic regression, a decision tree, and k-means without looking at reference code? If not, spend an extra day reviewing weak areas before moving on.

---

## Week 2: Deep Learning + NLP

**Goal:** Master neural network fundamentals and core NLP concepts.

### Day 8 — Neural Network Basics

- [ ] Theory: [Perceptrons & MLPs](../deep-learning/neural-network-basics/perceptrons-mlps.md)
- [ ] Theory: [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md)
- [ ] Theory: [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md)
- [ ] Coding: Implement a neural network from scratch — [guide](../coding/implement-from-scratch/neural-network.md)
- [ ] Practice: 2 LeetCode medium problems

### Day 9 — Loss, Initialization & Optimization

- [ ] Theory: [Loss Functions](../deep-learning/neural-network-basics/loss-functions.md)
- [ ] Theory: [Weight Initialization](../deep-learning/neural-network-basics/weight-initialization.md)
- [ ] Theory: [SGD Variants](../deep-learning/optimization/sgd-variants.md)
- [ ] Theory: [Adam and Beyond](../deep-learning/optimization/adam-and-beyond.md)
- [ ] Practice: Implement a training loop from scratch — [guide](../coding/implement-from-scratch/training-loop.md)

### Day 10 — Training Practices & CNNs

- [ ] Theory: [Batch Normalization](../deep-learning/optimization/batch-normalization.md)
- [ ] Theory: [Dropout & Regularization](../deep-learning/training-practices/dropout-regularization.md)
- [ ] Theory: [Data Augmentation](../deep-learning/training-practices/data-augmentation.md)
- [ ] Theory: [CNNs](../deep-learning/architectures/cnns.md)
- [ ] Practice: 2 LeetCode medium problems

### Day 11 — RNNs, Transformers & Attention

- [ ] Theory: [RNNs, LSTMs, GRUs](../deep-learning/architectures/rnns-lstms-grus.md)
- [ ] Theory: [Attention Mechanisms](../deep-learning/architectures/attention-mechanisms.md)
- [ ] Theory: [Transformers](../deep-learning/architectures/transformers.md)
- [ ] Coding: Implement an attention mechanism from scratch — [guide](../coding/implement-from-scratch/attention-mechanism.md)
- [ ] Practice: 2 LeetCode medium problems

### Day 12 — Advanced DL Topics

- [ ] Theory: [Learning Rate Schedules](../deep-learning/optimization/learning-rate-schedules.md)
- [ ] Theory: [Transfer Learning](../deep-learning/training-practices/transfer-learning.md)
- [ ] Theory: [Mixed Precision Training](../deep-learning/training-practices/mixed-precision.md)
- [ ] Theory: [Autoencoders & VAEs](../deep-learning/architectures/autoencoders-vaes.md)
- [ ] Theory: [State Space Models](../genai/llm-internals/state-space-models.md) — Mamba, S4, selective SSM
- [ ] Theory: [Modern Vision Backbones](../deep-learning/architectures/modern-vision-backbones.md) — ViT, ConvNeXt, hybrid vision models
- [ ] Practice: Implement a transformer block — [guide](../coding/implement-from-scratch/transformer-block.md)

### Day 13 — NLP Foundations

- [ ] Theory: [Tokenization](../nlp/text-preprocessing/tokenization.md)
- [ ] Theory: [Embeddings](../nlp/text-preprocessing/embeddings.md)
- [ ] Theory: [Subword Methods](../nlp/text-preprocessing/subword-methods.md)
- [ ] Theory: [TF-IDF & BoW](../nlp/classical-nlp/tfidf-bow.md)
- [ ] Practice: 2 LeetCode medium problems

### Day 14 — Language Models & NLP Applications

- [ ] Theory: [BERT Family](../nlp/language-models/bert-family.md)
- [ ] Theory: [GPT Family](../nlp/language-models/gpt-family.md)
- [ ] Theory: [T5 & Encoder-Decoder](../nlp/language-models/t5-encoder-decoder.md)
- [ ] Theory: [Scaling Laws](../nlp/language-models/scaling-laws.md)

**Week 2 Checkpoint:** Can you draw the transformer architecture from memory and explain each component? Can you explain the difference between BERT (masked LM) and GPT (autoregressive LM)? Can you implement backpropagation for a simple network on a whiteboard?

---

## Week 3: GenAI + ML System Design

**Goal:** Master modern GenAI concepts and learn to design ML systems end-to-end.

### Day 15 — RAG Fundamentals

- [ ] Theory: [RAG Fundamentals](../genai/rag/rag-fundamentals.md)
- [ ] Theory: [Chunking Strategies](../genai/rag/chunking-strategies.md)
- [ ] Theory: [Embedding Models](../genai/rag/embedding-models.md)
- [ ] Theory: [Vector Databases](../genai/rag/vector-databases.md)
- [ ] Practice: Design a RAG pipeline for a document Q&A system (sketch on paper)

### Day 16 — Advanced RAG & Prompt Engineering

- [ ] Theory: [Retrieval Strategies](../genai/rag/retrieval-strategies.md)
- [ ] Theory: [Reranking](../genai/rag/reranking.md)
- [ ] Theory: [Advanced RAG](../genai/rag/advanced-rag.md)
- [ ] Theory: [Context Engineering](../genai/context-engineering/index.md) — context budgeting, compaction, agent harness
- [ ] Theory: [Prompting Techniques](../genai/prompt-engineering/prompting-techniques.md)
- [ ] Theory: [Chain of Thought](../genai/prompt-engineering/chain-of-thought.md)

### Day 17 — Prompt Engineering & Fine-Tuning

- [ ] Theory: [Few-Shot Prompting](../genai/prompt-engineering/few-shot-prompting.md)
- [ ] Theory: [Prompt Security](../genai/prompt-engineering/prompt-security.md)
- [ ] Theory: [Full Fine-Tuning](../nlp/fine-tuning/full-fine-tuning.md)
- [ ] Theory: [LoRA & PEFT](../nlp/fine-tuning/lora-peft.md)
- [ ] Practice: Write 3 effective prompts for different use cases (classification, generation, reasoning)

### Day 18 — Agentic Systems & Safety

- [ ] Theory: [Agent Architectures](../genai/agentic-systems/agent-architectures.md)
- [ ] Theory: [Tool Use](../genai/agentic-systems/tool-use.md)
- [ ] Theory: [Multi-Agent Orchestration](../genai/agentic-systems/multi-agent-orchestration.md)
- [ ] Theory: [Hallucination Detection](../genai/guardrails-safety/hallucination-detection.md)
- [ ] Theory: [Content Filtering](../genai/guardrails-safety/content-filtering.md)
- [ ] Theory: [LLM Security Overview](../genai/security/index.md) — OWASP LLM Top 10 and attack surface
- [ ] Theory: [Prompt Injection](../genai/security/prompt-injection-deep-dive.md) — direct, indirect, and defenses

### Day 19 — System Design Framework + Case Study 1

- [ ] Theory: [Design Framework](../ml-system-design/design-framework.md)
- [ ] Case Study: [Recommendation System](../ml-system-design/case-studies/recommendation-system.md)
- [ ] Case Study: [Search Ranking](../ml-system-design/case-studies/search-ranking.md)
- [ ] Practice: Walk through the recommendation system design out loud (35 min timer)

### Day 20 — System Design Case Studies 2 & 3

- [ ] Case Study: [Fraud Detection](../ml-system-design/case-studies/fraud-detection.md)
- [ ] Case Study: [Content Moderation](../ml-system-design/case-studies/content-moderation.md)
- [ ] Case Study: [Ad Click Prediction](../ml-system-design/case-studies/ad-click-prediction.md)
- [ ] Practice: Walk through fraud detection design out loud (35 min timer)

### Day 21 — System Design: Infrastructure & Serving

- [ ] Theory: [Data Pipelines](../ml-system-design/data-engineering/data-pipelines.md)
- [ ] Theory: [Feature Stores](../ml-system-design/data-engineering/feature-stores.md)
- [ ] Theory: [Serving Architectures](../ml-system-design/model-serving/serving-architectures.md)
- [ ] Theory: [Model Monitoring](../ml-system-design/model-serving/model-monitoring.md)
- [ ] Theory: [A/B Testing](../ml-system-design/model-serving/ab-testing.md)

**Week 3 Checkpoint:** Can you design a recommendation system end-to-end in 35 minutes? Can you explain RAG, prompt engineering tradeoffs, and when to use fine-tuning vs. prompting? If not, revisit the relevant case studies and practice explaining them aloud.

---

## Week 4: Behavioral, Coding Polish & Mock Interviews

**Goal:** Polish weak areas, prepare behavioral stories, and simulate real interviews.

### Day 22 — Behavioral Prep: STAR Method & Core Questions

- [ ] Review: [STAR Method](../behavioral/star-method.md)
- [ ] Review: [Common Behavioral Questions](../behavioral/common-questions.md)
- [ ] Review: [ML-Specific Behavioral](../behavioral/ml-specific-behavioral.md)
- [ ] Practice: Write out 5 STAR stories covering: technical challenge, conflict resolution, leadership, failure, ambiguity
- [ ] Practice: 2 LeetCode medium problems (timed)

### Day 23 — Behavioral Prep: Company-Specific

- [ ] Review: [Leadership Principles](../behavioral/leadership-principles.md)
- [ ] Target company guide: [Company Guides](../company-guides/index.md) — read your target company's page
- [ ] Practice: Adapt your 5 STAR stories to the target company's values
- [ ] Practice: 2 LeetCode medium problems (timed)

### Day 24 — NLP Evaluation & Advanced GenAI

- [ ] Theory: [Perplexity](../nlp/evaluation/perplexity.md)
- [ ] Theory: [BLEU & ROUGE](../nlp/evaluation/bleu-rouge.md)
- [ ] Theory: [LLM as Judge](../nlp/evaluation/llm-as-judge.md)
- [ ] Theory: [Instruction Tuning](../nlp/fine-tuning/instruction-tuning.md)
- [ ] Theory: [RL Fundamentals](../deep-learning/reinforcement-learning/rl-fundamentals.md) — value functions and policy gradients (RLHF prerequisite)
- [ ] Theory: [RLHF & DPO](../nlp/fine-tuning/rlhf-dpo.md)
- [ ] Theory: [Reasoning & RL](../genai/reasoning/index.md) — overview of reasoning capabilities in LLMs
- [ ] Coding: Implement [DPO/GRPO loss](../coding/genai-from-scratch/dpo-grpo-loss.md) from scratch
- [ ] Coding: Implement [speculative decoding](../coding/genai-from-scratch/speculative-decoding.md)
- [ ] Coding: Implement [Flash Attention / Triton kernel](../coding/genai-from-scratch/triton-softmax-kernel.md) — forward pass in Triton

### Day 25 — Remaining System Design Cases

- [ ] Case Study: [Document Intelligence](../ml-system-design/case-studies/document-intelligence.md)
- [ ] Case Study: [Chatbot System](../ml-system-design/case-studies/chatbot-system.md)
- [ ] Case Study: [Real-Time Personalization](../ml-system-design/case-studies/real-time-personalization.md)
- [ ] Theory: [Experiment Tracking](../ml-system-design/mlops/experiment-tracking.md)
- [ ] Theory: [CI/CD for ML](../ml-system-design/mlops/ci-cd-for-ml.md)

### Day 26 — Coding Deep Dive, SQL & GenAI from Scratch

- [ ] Review: [Pattern Cheat Sheet](../coding/dsa-patterns/cheat-sheet/pattern-cheat-sheet.md)
- [ ] Review: [Window Functions](../coding/sql-for-ml/window-functions.md)
- [ ] Review: [Aggregation Patterns](../coding/sql-for-ml/aggregation-patterns.md)
- [ ] Coding: Implement [MCP server](../coding/genai-from-scratch/mcp-server.md) and [A2A server](../coding/genai-from-scratch/a2a-server.md)
- [ ] Coding: Implement [MoE router](../coding/genai-from-scratch/moe-router.md) from scratch
- [ ] Coding: Implement [contrastive embeddings](../coding/genai-from-scratch/contrastive-embeddings.md)
- [ ] Practice: 4 LeetCode medium/hard problems (mixed topics, timed)

### Day 27 — Mock Interview Day 1

- [ ] Morning: Full system design mock (45 min) — pick a case study at random, set a timer, design on paper/whiteboard
- [ ] Midday: Full coding mock (45 min) — 2 medium LeetCode problems back-to-back, no hints
- [ ] Afternoon: Behavioral mock (30 min) — have a friend ask you 5 behavioral questions, answer using STAR
- [ ] Evening: Review [Papers to Read](../resources/papers-to-read.md) — skim 2-3 key papers

### Day 28 — Final Review & Mock Interview Day 2

- [ ] Morning: Review all self-assessment areas — revisit anything rated below 4
- [ ] Midday: Full system design mock (45 min) — different case study than Day 27
- [ ] Afternoon: Full coding mock (45 min) — 2 medium/hard problems, no hints
- [ ] Evening: Behavioral polish — practice your 2 weakest STAR stories aloud
- [ ] Review: [Cheat Sheets](../resources/cheat-sheets.md) for last-minute refresh
- [ ] Review: [Rapid-Fire Questions](../resources/rapid-fire-questions.md) for quick concept recall

---

## Final Self-Assessment

Rate yourself again after completing the plan. You should see improvement in every area.

| Area | Pre-Study (1-5) | Post-Study (1-5) |
|---|---|---|
| ML Fundamentals | ___ | ___ |
| Deep Learning | ___ | ___ |
| NLP/GenAI | ___ | ___ |
| System Design | ___ | ___ |
| Coding | ___ | ___ |
| Behavioral | ___ | ___ |

**Target:** All areas rated 4+ before your interview. If any area is below 4, prioritize it in your remaining time.

## Tips for the 4-Week Plan

- **Protect your time.** 5-6 hours/day is a lot. Block it on your calendar and treat it like a job.
- **Sleep matters.** Don't sacrifice sleep for study hours — tired brains don't retain information.
- **Active recall > passive reading.** Close the notes and try to explain concepts from memory.
- **Time yourself.** System design and coding questions have time limits — practice under pressure.
- **Don't aim for perfection.** Cover the material at the plan's pace. You can always circle back to weak areas.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What prior assumption does the 4-week intensive plan make about candidates?", "options": ["No prior ML experience is needed", "Candidates have some prior ML exposure; those starting from scratch should consider the 8-week or 12-week plans instead", "Candidates must have a PhD in ML", "Candidates should have 5+ years of industry experience"], "correct": 1, "explanation": "The 4-week plan moves at 5-6 hours per day, 7 days per week, which is unsustainable without foundational knowledge. It assumes candidates understand basic ML concepts and can implement simple algorithms. Starting from scratch at this pace leads to superficial understanding and burnout."}, {"question": "What is the recommended approach for the Day 27-28 mock interviews in the 4-week plan?", "options": ["Practice silently on paper", "Full system design mock (45 min timer, pick random case study), full coding mock (45 min, 2 medium problems, no hints), and behavioral mock (practice with a friend or on camera), then review cheat sheets", "Only practice coding problems", "Skip mocks and review theory instead"], "correct": 1, "explanation": "Mock interviews simulate real conditions: time pressure, no hints, and the need to articulate thinking aloud. Day 27-28 combine all three interview types. The system design mock tests your ability to structure a design in 45 minutes. The coding mock tests speed and pattern recognition. The behavioral mock tests STAR story fluency."}, {"question": "Why does the plan include a math foundations self-assessment before starting?", "options": ["Math is tested separately in interviews", "If you rate 3 or below on math, spending Day 0 on derivatives, gradients, eigendecomposition, and probability fundamentals provides the foundation that accelerates every subsequent topic", "Math is the most important topic in the plan", "The math review is optional"], "correct": 1, "explanation": "Math foundations (linear algebra, calculus, probability) underpin every ML concept in the plan. Weak math foundations cause cascading confusion in deep learning, optimization, and probabilistic ML topics. A focused Day 0 review of the most commonly tested math areas (gradients, eigendecomposition, Bayes theorem) prevents this."}, {"question": "How should you allocate time during the 4-week plan given the 5-6 hours daily commitment?", "options": ["Spend all 6 hours on coding practice", "Balance theory reading (2-3 hours), coding practice (1-2 hours), and system design practice (1 hour), adjusting based on self-assessment gaps", "Only study topics you already know well", "Alternate between full days of coding and full days of theory"], "correct": 1, "explanation": "The daily structure balances theory (reading and understanding concepts), coding (LeetCode problems and implementation exercises), and system design (case study practice). Adjusting based on self-assessment ensures time goes to areas of greatest need rather than comfortable review."}, {"question": "What should you do if you are not hitting 4+ on self-assessment areas by Week 3 of the 4-week plan?", "options": ["Continue at the same pace and hope for improvement", "Shift Week 4 time to your weakest area, prioritize targeted practice over breadth, and consider extending your study timeline if possible", "Give up on the interview", "Switch to the 12-week plan mid-way"], "correct": 1, "explanation": "By Week 3, you should know your weak spots clearly. Week 4 should prioritize these areas over completing every planned activity. If multiple areas are below 4, the 4-week timeline may be insufficient and extending the study period or focusing on the most heavily weighted interview areas is more effective."}]'></div>

<div class="flashcard-deck" data-deck-id="4-week-plan" data-cards='[{"front": "What prior assumption does the 4-week intensive plan make about candidates?", "back": "Candidates have some prior ML exposure. Those starting from scratch should use the 8-week or 12-week plans instead."}, {"front": "What is the recommended approach for the Day 27-28 mock interviews?", "back": "Full system design mock (45 min timer), coding mock (45 min, 2 mediums, no hints), and behavioral mock (practice with friend or on camera)."}, {"front": "Why does the plan include a math foundations self-assessment before starting?", "back": "Weak math foundations cause cascading confusion in DL, optimization, and probabilistic ML. Day 0 review of gradients, eigendecomposition, and Bayes theorem prevents this."}, {"front": "How should you allocate daily time during the 4-week plan?", "back": "Balance theory reading (2-3 hours), coding practice (1-2 hours), and system design (1 hour), adjusting based on self-assessment gaps."}, {"front": "What should you do if not hitting 4+ on self-assessment by Week 3?", "back": "Shift Week 4 time to weakest areas. Prioritize targeted practice over breadth. Consider extending timeline if multiple areas are weak."}, {"front": "What is the daily hour commitment for the 4-week plan?", "back": "5-6 hours per day, 7 days per week. This is intensive and unsustainable without foundational knowledge. Adjust downward if needed."}]'></div>

<div class="topic-nav" data-graph='{"current":{"id":"4-week-plan","label":"4-Week Intensive Plan","url":"./"},"related":[{"id":"8-week-plan","label":"8-Week Standard Plan","url":"8-week-plan.md","desc":"3-4 hrs/day with rest days — more sustainable"},{"id":"12-week-plan","label":"12-Week Relaxed Plan","url":"12-week-plan.md","desc":"2-3 hrs/day — deepest coverage"},{"id":"role-based-tracks","label":"Role-Based Tracks","url":"role-based-tracks.md","desc":"Customize by MLE, AI Eng, Research, Applied Sci"},{"id":"company-specific","label":"Company-Specific Plans","url":"company-specific/index.md","desc":"Google, Meta, Anthropic, OpenAI and more"},{"id":"cheat-sheets","label":"Cheat Sheets","url":"../resources/cheat-sheets.md","desc":"Quick reference for high-priority topics"},{"id":"mock-interviews","label":"Mock Interviews","url":"../interview-prep/mock-interviews/ml-theory-rapid-fire.md","desc":"Timed practice sessions"}]}'></div>
