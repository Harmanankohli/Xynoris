---
title: "Papers to Read"
tags:
  - resources
  - papers
  - "difficulty: intermediate"
last_reviewed: 2026-08
---
# Papers to Read

Use this list to answer a question, not to collect completions. Before deep reading, apply the [three-pass paper workflow](../research-practice/reading-papers.md); when a claim matters, turn the smallest decisive result into a [reproducible project](../research-practice/research-project.md).

## Paper Categories

```mermaid
flowchart LR
    ROOT["Must-Read Papers"]

    subgraph SG0["Foundational ML"]
        N0_0["Domingos"]
        N0_1["ESL"]
        N0_2["Probabilistic ML"]
    end

    subgraph SG1["Deep Learning"]
        N1_0["Backprop"]
        N1_1["ImageNet"]
        N1_2["Attention"]
    end

    subgraph SG2["GenAI & LLM"]
        N2_0["Transformer"]
        N2_1["GPT"]
        N2_2["RLHF"]
        N2_3["BERT"]
    end

    subgraph SG3["Systems & Scaling"]
        N3_0["Scaling Laws"]
        N3_1["Sparse MoE"]
        N3_2["Distillation"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3

linkStyle default stroke:#888,stroke-width:1.5px;
```

Annotated list of 40+ ML/AI papers. Each entry includes what to focus on and why it matters. You do not need to read every paper cover-to-cover; use the notes to identify which claims deserve a deeper audit or reproduction.

**Reading strategy:** For most papers, read the abstract, introduction, and conclusion first. Skim the methodology. Focus on the "what" and "why" more than the implementation details unless you're implementing something similar.

???+ eli5 "🧸 Explain Like I'm 5"
    The annotations here tell you what to take away from each paper without reading it cover-to-cover. For most interview purposes, you need to know what problem the paper solved and why that mattered — not the mathematical derivations. Senior ML interviews often include "have you read [Attention Is All You Need]?" — knowing the key papers at a high level signals you follow the field.

---

## Foundational ML

### 1. A Few Useful Things to Know about Machine Learning (Pedro Domingos, 2012)
**Why read:** The single best overview of practical ML wisdom. Covers bias-variance tradeoff, overfitting, feature engineering, and more in accessible language.
**Focus on:** The 12 key lessons. Especially "more data beats a cleverer algorithm" and "representational power ≠ learning ability."
**Interview relevance:** High — builds intuition you'll use in every ML interview.

### 2. The Elements of Statistical Learning (Hastie, Tibshirani, Friedman — textbook, free PDF)
**Why read:** The reference for classical ML theory. Not a cover-to-cover read.
**Focus on:** Chapters 2 (overview), 7 (model assessment), 9 (tree-based methods), 15 (random forests).
**Interview relevance:** Medium — theory-heavy companies (Google Brain, DeepMind) expect this level of understanding.

### 3. Reconciling modern machine-learning practice and the classical bias–variance trade-off (Belkin et al., 2019)
**Why read:** Shows that modern neural networks violate the classical bias-variance tradeoff through "double descent" — overparameterized models can generalize well even after perfect training-set fit.
**Focus on:** The double descent phenomenon, why classical U-shaped test error curves break down, what interpolation means for generalization.
**Interview relevance:** High — connects classical ML theory to modern deep learning, and explains why "more capacity always overfits" is wrong.

---

## Deep Learning Foundations

### 4. ImageNet Classification with Deep Convolutional Neural Networks (AlexNet, Krizhevsky et al., 2012)
**Why read:** The paper that launched the deep learning revolution. Simple architecture, clear results.
**Focus on:** ReLU activation, dropout, data augmentation, GPU training.
**Interview relevance:** Medium — historical context, demonstrates why deep learning took off.

### 5. Deep Residual Learning for Image Recognition (ResNet, He et al., 2015)
**Why read:** Solved the vanishing gradient problem for very deep networks with skip connections.
**Focus on:** Skip connections concept, why deeper isn't always worse with residual learning.
**Interview relevance:** High — skip connections are used everywhere (Transformers, U-Net, etc.).

### 6. Batch Normalization (Ioffe & Szegedy, 2015)
**Why read:** One of the most impactful training techniques. Normalizes layer inputs to stabilize training.
**Focus on:** How it works (normalize, scale, shift), why it helps (reduces internal covariate shift), when to use it.
**Interview relevance:** High — "how does batch norm work?" is a common follow-up question.

### 7. Dropout: A Simple Way to Prevent Neural Networks from Overfitting (Srivastava et al., 2014)
**Why read:** Core regularization technique. Simple concept with deep implications.
**Focus on:** Training vs inference behavior, why it works as an ensemble, connection to L2 regularization.
**Interview relevance:** High — fundamental regularization technique.

---

## Natural Language Processing

### 8. Attention Is All You Need (Vaswani et al., 2017)
**Why read:** The Transformer paper. Arguably the most influential ML paper of the last decade.
**Focus on:** Self-attention mechanism, multi-head attention, positional encoding, why RNNs were abandoned.
**Interview relevance:** Very high — if you interview anywhere near NLP, you must understand this.

### 9. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (Devlin et al., 2018)
**Why read:** Established the pre-train + fine-tune paradigm for NLP.
**Focus on:** Masked language modeling, next sentence prediction, transfer learning for NLP.
**Interview relevance:** Very high — still widely used, and the paradigm is standard.

### 10. Language Models are Few-Shot Learners (GPT-3, Brown et al., 2020)
**Why read:** Demonstrated that scaling leads to emergent capabilities (in-context learning).
**Focus on:** Scaling laws, few-shot prompting, in-context learning without gradient updates.
**Interview relevance:** High — understanding of LLM capabilities and limitations.

### 11. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models (Wei et al., 2022)
**Why read:** Simple technique that dramatically improves LLM reasoning.
**Focus on:** How prompting strategy changes model behavior, emergent reasoning abilities.
**Interview relevance:** Medium-High — relevant for any LLM-adjacent role.

---

## Computer Vision

### 12. You Only Look Once: Unified, Real-Time Object Detection (YOLO, Redmon et al., 2016)
**Why read:** Reframed object detection as a single regression problem. Fast and practical.
**Focus on:** Single-shot detection vs two-stage, grid-based prediction, real-time inference.
**Interview relevance:** Medium — good example of problem reframing in ML.

### 13. U-Net: Convolutional Networks for Biomedical Image Segmentation (Ronneberger et al., 2015)
**Why read:** Elegant architecture for semantic segmentation with skip connections.
**Focus on:** Encoder-decoder structure, skip connections for spatial information, data augmentation for small datasets.
**Interview relevance:** Medium — skip connections concept applies broadly.

### 14. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT, Dosovitskiy et al., 2020)
**Why read:** Showed Transformers work for vision, not just NLP.
**Focus on:** Patch embedding, position embeddings, comparison with CNNs (data efficiency, inductive bias).
**Interview relevance:** Medium-High — demonstrates the trend of unified architectures.

---

## Generative Models

### 15. Generative Adversarial Networks (Goodfellow et al., 2014)
**Why read:** Introduced the GAN framework — generator vs discriminator adversarial training.
**Focus on:** Minimax game, Nash equilibrium intuition, mode collapse problem.
**Interview relevance:** High — fundamental generative model concept.

### 16. Denoising Diffusion Probabilistic Models (Ho et al., 2020)
**Why read:** The paper behind Stable Diffusion, DALL-E, and the current image generation wave.
**Focus on:** Forward noising process, reverse denoising process, connection to score matching.
**Interview relevance:** Medium-High — increasingly relevant as diffusion models dominate generation.

### 17. High-Resolution Image Synthesis with Latent Diffusion Models (Rombach et al., 2022)
**Why read:** The Stable Diffusion paper. Made diffusion models practical by working in latent space.
**Focus on:** Latent space vs pixel space, conditioning mechanisms (text, class, layout), computational efficiency.
**Interview relevance:** Medium — practical understanding of how modern image generation works.

---

## Recommendation Systems

### 18. Matrix Factorization Techniques for Recommender Systems (Koren et al., 2009)
**Why read:** The Netflix Prize approach. Clean, well-explained foundation for collaborative filtering.
**Focus on:** Latent factor models, implicit vs explicit feedback, cold start problem.
**Interview relevance:** High — recommendation systems are a common interview topic.

### 19. Wide & Deep Learning for Recommender Systems (Cheng et al., 2016)
**Why read:** Google's approach combining memorization (wide) and generalization (deep).
**Focus on:** Why both linear models and neural networks are useful, feature interaction.
**Interview relevance:** High — standard architecture for production recommendation systems.

---

## Optimization and Training

### 20. Adam: A Method for Stochastic Optimization (Kingma & Ba, 2014)
**Why read:** The default optimizer for most deep learning. Understand why it works.
**Focus on:** Adaptive learning rates, momentum, bias correction, comparison with SGD.
**Interview relevance:** High — "compare Adam and SGD" is a common question.

### 21. SGDR: Stochastic Gradient Descent with Warm Restarts (Loshchilov & Hutter, 2016)
**Why read:** Learning rate scheduling with cosine annealing. Practical training technique.
**Focus on:** Why learning rate schedules help, warm restarts for escaping local minima.
**Interview relevance:** Medium — practical training knowledge.

### 22. Mixup: Beyond Empirical Risk Minimization (Zhang et al., 2017)
**Why read:** Simple data augmentation technique that improves generalization.
**Focus on:** Virtual training examples, Vicinal Risk Minimization, regularization effect.
**Interview relevance:** Medium — good example of data augmentation innovation.

---

## ML Systems and Infrastructure

### 23. Hidden Technical Debt in Machine Learning Systems (Sculley et al., 2015 — Google)
**Why read:** Reveals that the ML model is a tiny part of a production ML system.
**Focus on:** Data dependencies, feedback loops, configuration debt, monitoring challenges.
**Interview relevance:** Very high — essential for ML system design interviews.

### 24. Machine Learning: The High Interest Credit Card of Technical Debt (Sculley et al., 2014)
**Why read:** The original "ML tech debt" paper. Same team, earlier version with more examples.
**Focus on:** Entanglement, data dependency risks, undeclared consumers.
**Interview relevance:** High — pairs well with #23.

### 25. System Design for Large Scale Machine Learning (Huyen, 2022 — Designing ML Systems book)
**Why read:** Modern, practical take on ML systems. Not a paper but a critical reference.
**Focus on:** Data pipelines, feature stores, model serving, monitoring, A/B testing.
**Interview relevance:** Very high — directly applicable to system design interviews.

---

## Fairness, Interpretability, and Safety

### 26. Model Cards for Model Reporting (Mitchell et al., 2019)
**Why read:** Framework for responsible model documentation. Google's standard practice.
**Focus on:** What to document (intended use, limitations, fairness evaluation), why it matters.
**Interview relevance:** Medium — shows you think about responsible ML.

### 27. "Why Should I Trust You?" Explaining the Predictions of Any Classifier (Ribeiro et al., 2016)
**Why read:** Introduced LIME — model-agnostic interpretability.
**Focus on:** Local vs global interpretability, surrogate models, practical applications.
**Interview relevance:** Medium — interpretability is increasingly expected.

### 28. Concrete Problems in AI Safety (Amodei et al., 2016)
**Why read:** Practical framing of AI safety concerns. Not theoretical doom — concrete problems.
**Focus on:** Avoiding negative side effects, reward hacking, safe exploration, robustness to distributional shift.
**Interview relevance:** Medium — relevant for safety-conscious companies.

---

## Representation Learning

### 29. Word2Vec: Efficient Estimation of Word Representations in Vector Space (Mikolov et al., 2013)
**Why read:** The paper that made word embeddings mainstream.
**Focus on:** Skip-gram vs CBOW, analogies in embedding space, efficient training.
**Interview relevance:** High — embeddings are everywhere.

### 30. GloVe: Global Vectors for Word Representation (Pennington et al., 2014)
**Why read:** Alternative to Word2Vec with global co-occurrence statistics.
**Focus on:** Co-occurrence matrix, comparison with Word2Vec, when each is better.
**Interview relevance:** Medium — good to know the landscape.

### 31. SimCLR: A Simple Framework for Contrastive Learning of Visual Representations (Chen et al., 2020)
**Why read:** Self-supervised learning for computer vision. No labels needed.
**Focus on:** Contrastive loss, augmentation strategies, projection head, fine-tuning from self-supervised representations.
**Interview relevance:** Medium-High — self-supervised learning is increasingly important.

---

## LLM-Specific

### 32. Training Compute-Optimal Large Language Models (Chinchilla, Hoffmann et al., 2022)
**Why read:** Challenged the "bigger is better" narrative. Showed optimal scaling means more data, not just more parameters.
**Focus on:** Scaling laws, compute-optimal training, data vs parameter tradeoff.
**Interview relevance:** High — understanding of LLM training economics.

### 33. LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021)
**Why read:** Made fine-tuning large models practical and cheap.
**Focus on:** Low-rank decomposition, parameter-efficient fine-tuning, when to use LoRA vs full fine-tuning.
**Interview relevance:** High — practical technique for anyone working with LLMs.

### 34. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)
**Why read:** The RAG paper. Combines retrieval with generation for factual accuracy.
**Focus on:** Why retrieval helps, document encoding, end-to-end training vs pipeline.
**Interview relevance:** Very high — RAG is the dominant pattern for production LLM applications.

### 35. Mamba: Linear-Time Sequence Modeling with Selective State Spaces (Gu & Dao, 2023)
**Why read:** Introduces selective SSMs that match or exceed Transformer quality with $O(n)$ inference.
**Focus on:** The selection mechanism (discretization with input-dependent step sizes), hardware-aware parallel scan, and how SSMs compare to attention.
**Interview relevance:** High — SSMs are a serious attention alternative in frontier models.

### 36. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al., 2022)
**Why read:** The algorithmic breakthrough that made long-context LLMs practical. Core IO optimization used in every inference framework.
**Focus on:** Tiling to SRAM, online softmax recomputation, HBM access reduction from $O(N^2 + Nd)$ to $O(N^2d^2/M)$.
**Interview relevance:** Very high — every ML engineer interviewing at frontier labs should understand FlashAttention.

### 37. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (DeepSeek, 2025)
**Why read:** The open reasoning model that matched OpenAI o1. Demonstrates how RL (GRPO) on verifiable rewards produces emergent reasoning behaviors.
**Focus on:** GRPO vs PPO, cold-start SFT phase, the aha-moment of emergent self-verification, and the distillation pipeline R1 → R1-distill.
**Interview relevance:** Very high — RL for reasoning is the most active research area in 2025-2026.

### 38. LLaDA: Large Language Diffusion with Masked Language Modeling (Nie et al., 2025)

**Why read:** The open-source diffusion language model that demonstrated non-autoregressive LLMs can match AR quality. Along with Mercury and DiffusionGemma, it represents the biggest architecture story of 2026.
**Focus on:** The masked diffusion training objective, how discrete denoising differs from continuous diffusion, parallel token generation, and the quality-throughput trade-off vs AR models.
**Interview relevance:** High — dLLMs are the most significant new architecture since MoE, and this paper is the canonical reference.

### 39. Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations (HSTU, Zhai et al., 2024)

**Why read:** Meta's paper showing that a single Transformer-based sequential model (HSTU) can replace the entire retrieval-ranking cascade in production. This is the paper behind generative recommenders.
**Focus on:** The HSTU architecture (simplified attention for RecSys), why sequential modeling beats DLRM-style approaches, and the scaling-law properties that make it production-viable.
**Interview relevance:** Medium-High — increasingly asked at Meta/Netflix/Pinterest for recommendation system design interviews.

### 40. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification (Angelopoulos & Bates, 2021)

**Why read:** The best tutorial on conformal prediction — clear, practical, and widely cited. Covers split-conformal, jackknife+, and conformalized quantile regression.
**Focus on:** The split-conformal recipe (score function → calibration quantile → prediction set), the coverage guarantee (distribution-free, finite-sample), and how it differs from Bayesian uncertainty.
**Interview relevance:** Medium — increasingly asked in health/finance/autonomy roles where guaranteed coverage matters more than probabilistic calibration.

### 41. Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks (MAML, Finn et al., 2017)

**Why read:** The canonical meta-learning paper. Introduces learning to learn via inner-loop/outer-loop optimization — the model learns initial weights that adapt quickly to new tasks.
**Focus on:** The bi-level optimization (inner loop for task adaptation, outer loop for meta-parameter update), why MAML needs second-order gradients, and the first-order approximation (FOMAML, Reptile).
**Interview relevance:** Medium — classic research question for research-leaning interviews, especially at DeepMind and robotics teams.

### 42. Segment Anything (SAM, Kirillov et al., 2023)

**Why read:** The foundation model for segmentation — promptable segmentation with zero-shot generalization. SAM-2 extended this to video. This replaced the need for task-specific segmentation models.
**Focus on:** The promptable segmentation paradigm (point, box, mask, text prompts), the SA-1B dataset (1B masks, 11M images), and the model architecture (image encoder + prompt encoder + mask decoder).
**Interview relevance:** High — SAM is now a household name in CV; every vision interview expects you to know what it is and how it works.

### 43. 3D Gaussian Splatting for Real-Time Radiance Field Rendering (Kerbl et al., 2023)

**Why read:** The paper that made 3D rendering from photos practical for real-time. Replaced NeRF's volume rendering with differentiable rasterization of anisotropic 3D Gaussians.
**Focus on:** Why 3D Gaussians (explicit representation, fast rasterization) beat NeRF's implicit MLP + ray marching for rendering speed, the differentiable tile rasterizer, and how optimization creates high-quality scenes from multi-view images.
**Interview relevance:** Medium — asked at Meta Reality Labs, autonomy teams, and world-model roles.

---

## Reading Order Recommendation

The sequence below gives broad coverage for interview preparation. For research growth, follow citation and disagreement chains around one question instead of reading the whole list linearly.

**Week 1:** Papers 1, 5, 6, 7, 20 (foundations)
**Week 2:** Papers 8, 9, 10 (Transformers and LLMs)
**Week 3:** Papers 23, 24, 25, 34 (ML systems)
**Week 4:** Pick based on your target role — CV focus (12-14), NLP focus (11, 32-33), RecSys focus (18-19), GenAI focus (15-17)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "According to the reading strategy recommended for ML papers, what sections should you read first before diving into methodology?", "options": ["Read the full paper from start to finish", "Read the abstract, introduction, and conclusion first to understand the what and why, then skim the methodology for implementation details only if needed", "Skip directly to the results section", "Read only the figures and tables"], "correct": 1, "explanation": "For most papers, the abstract summarizes the contribution, the introduction provides motivation and context, and the conclusion discusses implications and limitations. This top-down approach lets you quickly assess whether the paper is relevant and understand its key contributions before investing time in technical details."}, {"question": "Why is the paper &#39;Hidden Technical Debt in Machine Learning Systems&#39; considered very high interview relevance?", "options": ["It introduces a new ML algorithm", "It reveals that the ML model is a tiny part of a production system, covering data dependencies, feedback loops, configuration debt, and monitoring challenges that dominate ML system design interviews", "It is the most cited ML paper ever", "It introduces the concept of deep learning"], "correct": 1, "explanation": "This Google paper (Sculley et al., 2015) showed that the ML model code is a small fraction of a production ML system. The surrounding infrastructure for data collection, feature extraction, monitoring, and maintenance creates significant technical debt. This insight directly applies to ML system design interviews."}, {"question": "What does the Chinchilla paper (Hoffmann et al., 2022) challenge about LLM training?", "options": ["It proves bigger models are always better", "It showed optimal scaling means training with more data proportional to model size, not just increasing parameters, challenging the bigger-is-better narrative", "It introduces a new transformer architecture", "It proves LLMs cannot reason"], "correct": 1, "explanation": "Chinchilla demonstrated that for a fixed compute budget, models trained with 4x more data but 4x fewer parameters outperformed larger models trained on less data. This compute-optimal training insight shifted the field toward data quality and quantity rather than just scaling parameters."}, {"question": "What is the key contribution of the LoRA paper (Hu et al., 2021) for working with large language models?", "options": ["It introduces a new pre-training objective", "It makes fine-tuning large models practical by freezing pre-trained weights and injecting trainable low-rank decomposition matrices, reducing trainable parameters to less than 1% of the full model", "It eliminates the need for GPUs for training", "It introduces the concept of transfer learning"], "correct": 1, "explanation": "LoRA decomposes weight updates into low-rank matrices (A and B) where the rank r is much smaller than the original dimensions. This reduces trainable parameters from billions to millions, slashes memory requirements, and allows storing only small adapters per task instead of full model copies."}, {"question": "Why is the RAG paper (Lewis et al., 2020) rated as very high interview relevance?", "options": ["It introduces the transformer architecture", "RAG combines retrieval with generation for factual accuracy and is the dominant pattern for production LLM applications, making it essential knowledge for any LLM-adjacent role", "It is the most recent paper on the list", "It solves the hallucination problem completely"], "correct": 1, "explanation": "Retrieval-Augmented Generation addresses the key limitation of LLMs: they can hallucinate facts and have outdated knowledge. By retrieving relevant documents at inference time and conditioning generation on them, RAG improves factual accuracy. It is the most widely deployed pattern for production LLM applications."}]'></div>

<div class="flashcard-deck" data-deck-id="papers-to-read" data-cards='[{"front": "What sections should you read first in an ML paper?", "back": "Abstract, introduction, and conclusion first to understand the what and why, then skim methodology for implementation details only if needed."}, {"front": "Why is Hidden Technical Debt in ML Systems paper highly relevant for interviews?", "back": "It reveals that ML model code is a tiny part of production systems. Data dependencies, feedback loops, and monitoring dominate ML system design discussions."}, {"front": "What did the Chinchilla paper challenge about LLM training?", "back": "It showed compute-optimal scaling means training with more data proportional to model size, not just increasing parameters - challenging the bigger-is-better narrative."}, {"front": "What is the key contribution of the LoRA paper?", "back": "LoRA makes fine-tuning large models practical by freezing weights and injecting low-rank decomposition matrices, reducing trainable parameters to under 1%."}, {"front": "Why is the RAG paper rated very high interview relevance?", "back": "RAG combines retrieval with generation for factual accuracy and is the dominant production pattern for LLM applications."}, {"front": "What is the recommended reading strategy for ML papers?", "back": "Top-down approach: abstract, intro, conclusion first. Skim methodology. Read figures and tables. Only deep-read if the paper is directly relevant."}]'></div>
