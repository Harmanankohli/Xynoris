---
title: "Glossary"
tags:
  - reference
  - glossary
  - "difficulty: beginner"
last_reviewed: 2026-07
---

## Categories

```mermaid
flowchart LR
    ROOT["Glossary"]

    subgraph SG0["ML Basics"]
        N0_0["Algorithms"]
        N0_1["Metrics"]
        N0_2["Regularization"]
    end

    subgraph SG1["Deep Learning"]
        N1_0["Architectures"]
        N1_1["Optimizers"]
        N1_2["Regularization"]
    end

    subgraph SG2["GenAI"]
        N2_0["LLM"]
        N2_1["RAG"]
        N2_2["Agents"]
    end

    subgraph SG3["System Design"]
        N3_0["Serving"]
        N3_1["Data"]
        N3_2["Infrastructure"]
    end

    subgraph SG4["Math"]
        N4_0["Linear Algebra"]
        N4_1["Calculus"]
        N4_2["Probability"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4

linkStyle default stroke:#888,stroke-width:1.5px;
```

# Glossary

Alphabetically sorted glossary of key terms used across the Xynoris site, with links to the relevant pages for deeper reading.

???+ eli5 "🧸 Explain Like I'm 5"
    This glossary is your ML dictionary: when you hit an unfamiliar term anywhere on the site, look it up here for a quick one-sentence definition and a link to the full explanation. Use it as a reference, not a reading list — scan it before an interview to confirm you can define every term you've written on your resume.

## A

**Accuracy** — The fraction of correct predictions out of all predictions. Not always the best metric for imbalanced datasets. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Activation Function** — A non-linear function applied to a neuron's output (ReLU, sigmoid, tanh). Enables neural networks to learn non-linear patterns. See [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md).

**Adam Optimizer** — An adaptive learning rate optimizer that combines momentum with per-parameter learning rate adjustment. See [Adam and Beyond](../deep-learning/optimization/adam-and-beyond.md).

**Agentic RAG** — An approach where an LLM agent dynamically decides per query whether to retrieve, which retrieval method to use, and whether results are sufficient. See [Agentic RAG](../genai/rag/agentic-rag.md).

**Agentic RAG Production** — Production patterns for agent-orchestrated RAG: RAG-as-tool, multi-source RAG, iterative RAG, and RAG + action, with caching, model routing, and retrieval budgets. See [Agentic RAG Production](../genai/production-patterns/agentic-rag-production.md).

**Agent Safety Guardrails** — Safety constraints for LLM agents that act in the world: token budgets, tool-level permissions, action journaling, sandboxed execution, and human escalation for dangerous operations. See [Agent Safety & Guardrails](../genai/agentic-systems/agent-safety-guardrails.md).

**A/B Testing** — A statistical method for comparing two variants by randomly assigning users and measuring outcomes. See [A/B Testing](../ml-system-design/model-serving/ab-testing.md).

**ANN (Approximate Nearest Neighbor)** — Algorithms that find similar vectors in sub-linear time by trading exactness for speed. See [Vector Database Comparison](../ml-system-design/comparisons/vector-db-comparison.md).

**Anomaly Detection** — Identifying data points that deviate significantly from normal patterns. See [Anomaly Detection](../ml-fundamentals/unsupervised-learning/anomaly-detection.md).

**Attention Mechanism** — A mechanism that computes weighted sums of values based on query-key similarity, enabling models to focus on relevant parts of the input. See [Attention Mechanisms](../deep-learning/architectures/attention-mechanisms.md).

**Autoencoder** — A neural network trained to reconstruct its input through a bottleneck, learning compressed representations. See [Autoencoders & VAEs](../deep-learning/architectures/autoencoders-vaes.md).

## B

**Backpropagation** — The algorithm for computing gradients in neural networks by applying the chain rule from output to input. See [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md).

**Batch Normalization** — Normalizing layer inputs across the batch to stabilize training and allow higher learning rates. See [Batch Normalization](../deep-learning/optimization/batch-normalization.md).

**Batch Size** — The number of training examples processed before updating model weights. Larger batches give more stable gradients but require more memory. See [SGD Variants](../deep-learning/optimization/sgd-variants.md).

**Bayesian Inference** — Updating beliefs about parameters using Bayes' theorem: posterior ∝ likelihood × prior. See [Bayesian Inference](../math-foundations/probability-statistics/bayesian-inference.md).

**Beam Search** — A decoding strategy that keeps the top-k most probable sequences at each step. See [Beam Search](../coding/genai-from-scratch/beam-search.md).

**Bias-Variance Tradeoff** — The fundamental tension between model complexity (variance) and simplicity (bias). See [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md).

**BLEU Score** — A metric for evaluating machine translation quality by comparing n-gram overlap with reference translations. See [BLEU & ROUGE](../nlp/evaluation/bleu-rouge.md).

**BPE (Byte Pair Encoding)** — A subword tokenization method that iteratively merges the most frequent character pairs. See [BPE Tokenizer](../coding/genai-from-scratch/bpe-tokenizer.md).

## C

**Calibration** — When a model's predicted probabilities match actual outcomes. A well-calibrated model that predicts 70% confidence is correct 70% of the time. See [Calibration](../ml-fundamentals/evaluation-metrics/calibration.md).

**Categorical Cross-Entropy** — The loss function for multi-class classification: $L = -\sum y_i \log(\hat{y}_i)$. See [Loss Functions](../deep-learning/neural-network-basics/loss-functions.md).

**Causal Inference** — Determining cause-and-effect relationships from data, beyond mere correlation. See [Causal Inference Fundamentals](../ml-fundamentals/causal-inference/causal-inference-fundamentals.md).

**Cache-Augmented Generation (CAG)** — A RAG alternative that skips retrieval by preloading the entire corpus into the model's context window and caching its KV representation. Only works when the corpus fits the context window. See [Cache-Augmented Generation](../genai/rag/cache-augmented-generation.md).

**Chunking** — Splitting documents into smaller segments for retrieval in RAG systems. See [Chunking Strategies](../genai/rag/chunking-strategies.md).

**CNN (Convolutional Neural Network)** — A neural network using convolutional layers to detect spatial patterns in images and sequences. See [CNNs](../deep-learning/architectures/cnns.md).

**Confusion Matrix** — A table showing true/false positives/negatives, the basis for classification metrics. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Content Moderation** — Systems that detect and filter harmful, spam, or policy-violating content at scale. See [Content Moderation at Scale](../ml-system-design/trust-and-safety/content-moderation-at-scale.md).

**Continuous Batching** — An inference optimization that dynamically groups requests to maximize GPU utilization. See [Continuous Batching](../genai/inference-optimization/continuous-batching.md).

**Conversational RAG** — RAG that rewrites queries using conversation history and maintains session memory for multi-turn dialogue. See [Conversational RAG](../genai/rag/conversational-rag.md).

**Corrective RAG / Self-RAG** — RAG with verification layers: grade retrieval quality before generation, grade answers after generation, and fall back to corrective actions when quality is low. See [Corrective RAG](../genai/rag/corrective-rag.md).

**Contrastive Learning** — A self-supervised approach that learns representations by pulling similar pairs together and pushing dissimilar pairs apart. See [Self-Supervised Learning](../deep-learning/training-practices/self-supervised-learning.md).

**Cross-Validation** — A technique for estimating model performance by splitting data into k folds and rotating train/validation sets. See [Cross-Validation](../ml-fundamentals/cross-validation.md).

**CUPED** — A variance reduction technique using pre-experiment data as a covariate to detect smaller effects. See [ML Experimentation Deep Dive](../ml-system-design/framework/ml-experimentation-deep-dive.md).

**Context Rot** — The degradation of LLM output quality as context grows, caused by lost-in-the-middle effects, attention sink, and position bias. See [Context Rot](../genai/context-engineering/context-rot.md).

**Conformal Prediction** — A distribution-free framework for constructing prediction sets with finite-sample coverage guarantees. See [Uncertainty Quantification](../ml-fundamentals/uncertainty-quantification.md).

## D

**Data Augmentation** — Artificially increasing training data by applying transformations (rotation, cropping, synonym replacement). See [Data Augmentation](../deep-learning/training-practices/data-augmentation.md).

**Data Flywheel** — A self-reinforcing cycle where more users generate more data, which improves the model, which attracts more users. See [Data Flywheel Design](../ml-fundamentals/data-centric-ai/data-flywheel-design.md).

**Decision Tree** — A model that makes predictions by recursively splitting data on feature thresholds. See [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md).

**Demographic Parity** — A fairness metric requiring equal positive prediction rates across groups. See [ML Fairness and Bias](../ml-fundamentals/fairness-and-bias.md).

**Diffusion Language Model (dLLM)** — A language model that generates text by iteratively denoising masked or corrupted tokens in parallel, rather than left-to-right autoregressive prediction. See [Diffusion Language Models](../genai/llm-internals/diffusion-language-models.md).

**Diffusion Model** — A generative model that learns to reverse a gradual noise-addition process. See [Diffusion Models](../genai/multimodal/diffusion-models.md).

**DPO (Direct Preference Optimization)** — An alignment method that directly optimizes for human preferences without training a reward model. See [RLHF/DPO](../nlp/fine-tuning/rlhf-dpo.md).

**Deterministic Workflow** — A pattern on the spectrum between fully autonomous and fully deterministic: prompt chaining, DAG-based workflows, state machine agents, and hybrid flows with LLM flexibility at decision points. See [Deterministic Workflows](../genai/agentic-systems/deterministic-workflows.md).

**Domain-Specific RAG** — RAG tuned for specialized corpora (legal, medical, financial, code) with custom embeddings, structure-aware chunking, metadata filtering, and domain-tuned prompts. See [Domain-Specific RAG](../genai/rag/domain-specific-rag.md).

**Dropout** — A regularization technique that randomly zeros neurons during training to prevent co-adaptation. See [Dropout Regularization](../deep-learning/training-practices/dropout-regularization.md).

## E

**Embedding** — A dense vector representation of discrete data (words, users, items) in continuous space. See [Embeddings](../nlp/text-preprocessing/embeddings.md).

**Embedding Model** — A model that maps text or images to dense vector representations for similarity search. See [Embedding Models](../genai/rag/embedding-models.md).

**Epoch** — One complete pass through the entire training dataset.

**Equalized Odds** — A fairness metric requiring equal TPR and FPR across groups. See [ML Fairness and Bias](../ml-fundamentals/fairness-and-bias.md).

**Evaluation Metrics** — Measures of model performance (accuracy, precision, recall, F1, AUC). See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Experiment Platform** — Infrastructure for running A/B tests and tracking ML experiments at scale. See [Experiment Platforms](../ml-system-design/infrastructure/experiment-platforms.md).

## F

**F1 Score** — The harmonic mean of precision and recall: $F1 = 2 \cdot \frac{precision \cdot recall}{precision + recall}$. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Feature Engineering** — The process of creating informative features from raw data. See [Feature Selection](../ml-fundamentals/feature-engineering/feature-selection.md).

**Feature Platform** — End-to-end infrastructure for computing, storing, and serving features consistently. See [Feature Platforms](../ml-system-design/infrastructure/feature-platforms.md).

**Feature Store** — A system for storing, serving, and managing features consistently across training and serving. See [Feature Store Comparison](../ml-system-design/comparisons/feature-store-comparison.md).

**Fine-Tuning** — Adapting a pre-trained model to a specific task by continuing training on domain-specific data. See [Full Fine-Tuning](../nlp/fine-tuning/full-fine-tuning.md).

**Flash Attention** — An IO-aware attention algorithm that reduces memory from $O(N^2)$ to $O(N)$ by tiling. See [Attention Variants](../genai/llm-internals/attention-variants.md).

**Federated / Privacy-Preserving RAG** — RAG that fans out queries to multiple siloed retrieval systems and merges results without centralizing sensitive data, using differential privacy, PII redaction, and access control. See [Federated RAG](../genai/rag/federated-privacy-rag.md).

**FPR (False Positive Rate)** — The fraction of negative examples incorrectly classified as positive. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Fraud Detection** — ML systems that identify fraudulent transactions, accounts, or activities in real time. See [Fraud Detection](../ml-system-design/case-studies/fraud-detection.md).

## G

**GAN (Generative Adversarial Network)** — A framework with two networks (generator and discriminator) trained adversarially. See [GANs](../deep-learning/architectures/gans.md).

**Gaussian Splatting (3D)** — An explicit 3D scene representation using anisotropic Gaussians rendered via differentiable rasterization, enabling real-time novel-view synthesis. See [3D & Spatial AI](../genai/multimodal/3d-and-spatial-ai.md).

**GAT (Graph Attention Network)** — A GNN that uses attention coefficients over neighbors. See [Graph Neural Networks](../deep-learning/architectures/graph-neural-networks.md).

**GCN (Graph Convolutional Network)** — A GNN that aggregates neighbor features using the graph Laplacian. See [Graph Neural Networks](../deep-learning/architectures/graph-neural-networks.md).

**Gini Impurity** — A measure of node purity in decision trees: $G = 1 - \sum p_i^2$. See [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md).

**GNN (Graph Neural Network)** — A neural network that operates on graph-structured data through message passing. See [Graph Neural Networks](../deep-learning/architectures/graph-neural-networks.md).

**Gradient Boosting** — An ensemble method that sequentially adds weak learners to correct residual errors. See [Gradient Boosting](../ml-fundamentals/supervised-learning/gradient-boosting.md).

**Gradient Descent** — An optimization algorithm that iteratively moves parameters in the direction of steepest loss decrease. See [SGD Variants](../deep-learning/optimization/sgd-variants.md).

**GPT (Generative Pre-trained Transformer)** — An autoregressive language model architecture. See [GPT Family](../nlp/language-models/gpt-family.md).

**GRPO (Group Relative Policy Optimization)** — A reinforcement learning method that optimizes policies using group-relative advantage estimates. See [DPO/GRPO Loss](../coding/genai-from-scratch/dpo-grpo-loss.md).

**Guardrail Metric** — A metric that must not degrade during experiments. See [ML Experimentation Deep Dive](../ml-system-design/framework/ml-experimentation-deep-dive.md).

**Guardrails** — Safety mechanisms that constrain LLM outputs to prevent harmful, incorrect, or policy-violating responses. See [Content Filtering](../genai/guardrails-safety/content-filtering.md).

## H

**Hallucination** — When an LLM generates plausible-sounding but factually incorrect or fabricated information. See [Hallucination Detection](../genai/guardrails-safety/hallucination-detection.md).

**HNSW (Hierarchical Navigable Small World)** — An ANN algorithm using a hierarchical graph for fast similarity search. See [Vector Database Comparison](../ml-system-design/comparisons/vector-db-comparison.md).

**Human-in-the-Loop (HITL)** — A pattern that inserts a person at decision points where an agent could make expensive or irreversible mistakes, using tiered autonomy: low-risk auto-executes, medium-risk notifies, high-risk pauses for approval. See [Human-in-the-Loop](../genai/agentic-systems/human-in-the-loop.md).

**Hybrid Search** — Combining keyword (BM25) and semantic (vector) search for better retrieval. See [Hybrid Search](../ml-system-design/search-and-ranking/hybrid-search.md).

**HSTU (Hierarchical Sequential Transformation Unit)** — Meta's Transformer-based architecture that replaces the entire retrieval-ranking cascade with a single sequential model for generative recommendations. See [Generative Recommenders](../ml-system-design/recommendation-systems/generative-recommenders.md).

**Hypothesis Testing** — A statistical framework for deciding whether observed data supports or contradicts a hypothesis. See [Hypothesis Testing](../math-foundations/probability-statistics/hypothesis-testing.md).

## I

**Impossibility Theorem** — The proof that calibration, equal FPR, and equal FNR cannot be satisfied simultaneously when base rates differ. See [ML Fairness and Bias](../ml-fundamentals/fairness-and-bias.md).

**Inference** — Using a trained model to make predictions on new data.

**Inference Optimization** — Techniques to make LLM serving faster and cheaper (quantization, batching, parallelism). See [Inference Optimization](../genai/inference-optimization/index.md).

**Information Gain** — The reduction in entropy achieved by splitting on a feature. Used in decision tree construction. See [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md).

## K

**K-Means** — A clustering algorithm that partitions data into k clusters by iteratively assigning points to the nearest centroid. See [Clustering](../ml-fundamentals/unsupervised-learning/clustering.md).

**KV-Cache** — Stored key and value tensors from previous tokens in autoregressive generation, avoiding recomputation. See [KV-Cache](../genai/llm-internals/kv-cache.md).

**KL Divergence** — A measure of how one probability distribution differs from another: $D_{KL}(P||Q) = \sum P(x) \log \frac{P(x)}{Q(x)}$. See [Entropy & KL Divergence](../math-foundations/information-theory/entropy-kl-divergence.md).

**Knowledge Distillation** — Training a smaller student model to mimic a larger teacher model's behavior. See [Knowledge Distillation](../deep-learning/training-practices/knowledge-distillation.md).

**Knowledge Graph** — A structured representation of entities and their relationships, used for grounding LLM outputs. See [Knowledge Graph Grounding](../genai/structured-grounding/knowledge-graph-grounding.md).

## L

**L1 Regularization (Lasso)** — Adding $\lambda \sum |w_i|$ to the loss, encouraging sparsity. See [Regularization](../ml-fundamentals/regularization.md).

**L2 Regularization (Ridge)** — Adding $\lambda \sum w_i^2$ to the loss, encouraging small weights. See [Regularization](../ml-fundamentals/regularization.md).

**Label** — The target variable in supervised learning.

**Learning Rate** — The step size in gradient descent. Too high: overshooting. Too low: slow convergence. See [Learning Rate Schedules](../deep-learning/optimization/learning-rate-schedules.md).

**Linear Regression** — A model predicting continuous values as a linear combination of features. See [Linear Regression](../ml-fundamentals/supervised-learning/linear-regression.md).

**LLM (Large Language Model)** — A language model with billions of parameters trained on massive text corpora. See [GPT Family](../nlp/language-models/gpt-family.md).

**LLM Gateway** — A proxy layer that routes, manages, and monitors requests to multiple LLM providers. See [LLM Gateway](../ml-system-design/genai-case-studies/llm-gateway.md).

**LoRA (Low-Rank Adaptation)** — A parameter-efficient fine-tuning method that adds low-rank matrices to frozen weights. See [LoRA/PEFT](../nlp/fine-tuning/lora-peft.md).

**Logistic Regression** — A model predicting binary outcomes using the sigmoid function. See [Logistic Regression](../ml-fundamentals/supervised-learning/logistic-regression.md).

**Log Loss** — The loss function for binary classification: $L = -[y \log(\hat{y}) + (1-y) \log(1-\hat{y})]$. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**LSTM (Long Short-Term Memory)** — An RNN variant with gating mechanisms to capture long-range dependencies. See [RNNs/LSTMs/GRUs](../deep-learning/architectures/rnns-lstms-grus.md).

## M

**MAP (Maximum A Posteriori)** — Estimating parameters by maximizing the posterior distribution (likelihood × prior). See [Estimation Theory](../math-foundations/probability-statistics/estimation-theory.md).

**MCP (Model Context Protocol)** — A protocol for standardizing how LLMs interact with external tools and data sources. See [MCP Deep Dive](../genai/agentic-systems/mcp-deep-dive.md).

**Mechanistic Interpretability** — Techniques for understanding the internal computations of neural networks. See [Mechanistic Interpretability](../genai/llm-internals/mechanistic-interpretability.md).

**Mixture of Experts (MoE)** — An architecture where only a subset of parameters (experts) is activated for each input, enabling larger models with constant compute. See [Mixture of Experts](../genai/llm-internals/mixture-of-experts.md).

**MLE (Maximum Likelihood Estimation)** — Estimating parameters by maximizing the likelihood of observed data. See [Estimation Theory](../math-foundations/probability-statistics/estimation-theory.md).

**MLP (Multi-Layer Perceptron)** — A feedforward neural network with one or more hidden layers. See [Perceptrons & MLPs](../deep-learning/neural-network-basics/perceptrons-mlps.md).

**Model Merging** — Combining multiple fine-tuned model weights into a single model without additional training. See [Model Merging](../genai/post-training/model-merging.md).

**Model Monitoring** — Tracking model performance, data drift, and system health in production. See [Model Monitoring](../ml-system-design/model-serving/model-monitoring.md).

**Model Registry** — A centralized store for versioning, metadata, and lineage of trained models. See [Model Registry](../ml-system-design/mlops/model-registry.md).

**MSE (Mean Squared Error)** — The average squared difference between predictions and targets: $MSE = \frac{1}{n}\sum(y_i - \hat{y}_i)^2$. See [Regression Metrics](../ml-fundamentals/evaluation-metrics/regression-metrics.md).

**Multi-Armed Bandit** — An exploration-exploitation problem where you must choose between options with unknown rewards. See [ML Experimentation Deep Dive](../ml-system-design/framework/ml-experimentation-deep-dive.md).

**Multimodal Model** — A model that processes multiple input types (text, images, audio, video). See [Vision-Language Models](../genai/multimodal/vision-language-models.md).

## N

**NDCG (Normalized Discounted Cumulative Gain)** — A ranking metric that rewards relevant items appearing higher in the list. See [Ranking Metrics](../ml-fundamentals/evaluation-metrics/ranking-metrics.md).

**NLP (Natural Language Processing)** — The field of making computers understand and generate human language.

**Normal Distribution** — A continuous probability distribution defined by mean $\mu$ and variance $\sigma^2$: $f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$. See [Distributions](../math-foundations/probability-statistics/distributions.md).

**Nucleus Sampling (Top-p)** — A decoding strategy that samples from the smallest set of tokens whose cumulative probability exceeds p. See [Sampling Strategies](../coding/genai-from-scratch/sampling-strategies.md).

## O

**Overfitting** — When a model performs well on training data but poorly on unseen data. See [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md).

## P

**PagedAttention** — A memory management technique for LLM inference that allocates KV-cache in non-contiguous pages. See [Serving Frameworks Comparison](../ml-system-design/comparisons/serving-frameworks-comparison.md).

**Pass^k** — A reliability metric measuring the fraction of problems solved correctly in all $k$ attempts. Unlike pass@k (capability ceiling), pass^k measures consistency for production deployment. See [Agent Evaluation](../genai/evaluation/agent-evaluation.md).

**Parameters vs. Hyperparameters** — Parameters are learned from data (weights, biases). Hyperparameters are set before training (learning rate, depth). See [Hyperparameter Tuning](../ml-fundamentals/hyperparameter-tuning.md).

**PCA (Principal Component Analysis)** — A dimensionality reduction technique that finds directions of maximum variance. See [Dimensionality Reduction](../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md).

**PEFT (Parameter-Efficient Fine-Tuning)** — Methods that fine-tune only a small subset of model parameters. See [LoRA/PEFT](../nlp/fine-tuning/lora-peft.md).

**Positional Encoding** — A method for injecting sequence position information into transformer models. See [Positional Encodings](../genai/llm-internals/positional-encodings.md).

**Precision** — The fraction of positive predictions that are correct: $Precision = \frac{TP}{TP + FP}$. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Precision vs. Recall** — Precision measures correctness of positive predictions; recall measures coverage of actual positives. They trade off against each other. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Prompt Engineering** — The practice of designing inputs to LLMs to elicit desired outputs. See [Prompting Techniques](../genai/prompt-engineering/prompting-techniques.md).

**Prompt Injection** — An attack where malicious instructions are embedded in user input to override system prompts. See [Prompt Injection Deep Dive](../genai/security/prompt-injection-deep-dive.md).

**Pruning** — Removing unnecessary weights or neurons from a model to reduce size and latency. See [Pruning](../deep-learning/model-compression/pruning.md).

## Q

**Quantization** — Reducing model precision (FP32 → INT8/INT4) to decrease memory and increase speed. See [Quantization](../genai/inference-optimization/quantization.md).

**Query Understanding** — NLP systems that parse and interpret user search queries for better retrieval. See [Query Understanding](../ml-system-design/search-and-ranking/query-understanding.md).

## R

**RAG (Retrieval-Augmented Generation)** — A pattern where LLMs retrieve relevant documents before generating answers. See [RAG Fundamentals](../genai/rag/rag-fundamentals.md).

**RAG Evaluation** — Metrics and diagnostics for RAG systems: retrieval metrics (Recall@k, MRR, NDCG), generation metrics (faithfulness, answer relevance), and the RAGAS framework. See [RAG Evaluation](../genai/rag/rag-evaluation.md).

**Random Forest** — An ensemble of decision trees trained on random subsets of data and features. See [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md).

**Recall** — The fraction of actual positives correctly identified: $Recall = \frac{TP}{TP + FN}$. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Real-Time RAG / Streaming RAG** — RAG with incremental indexing pipeline (CDC, processing queue, embedding service) and time-weighted retrieval for near-real-time data. See [Streaming / Real-Time RAG](../genai/rag/streaming-real-time-rag.md).

**Recommendation System** — ML systems that suggest relevant items to users based on behavior and preferences. See [Recommendation System](../ml-system-design/case-studies/recommendation-system.md).

**Reflection / Self-Critique** — An agentic pattern where the agent generates output, evaluates it against criteria, and revises before finalizing, either through self-reflection or a separate critic LLM. See [Reflection Patterns](../genai/agentic-systems/reflection-patterns.md).

**Red Teaming** — Adversarial testing of LLMs to discover vulnerabilities, jailbreaks, and unsafe behaviors. See [Red Teaming](../genai/guardrails-safety/red-teaming.md).

**Regularization** — Techniques to prevent overfitting by constraining model complexity. See [Regularization](../ml-fundamentals/regularization.md).

**Reinforcement Learning** — Training agents to maximize cumulative reward through environment interaction. See [RL Fundamentals](../deep-learning/reinforcement-learning/rl-fundamentals.md).

**ReLU (Rectified Linear Unit)** — An activation function: $f(x) = \max(0, x)$. See [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md).

**Reranking** — Reordering retrieved documents using a more expensive model to improve relevance. See [Reranking](../genai/rag/reranking.md).

**RLHF (Reinforcement Learning from Human Feedback)** — Training LLMs using human preferences to align outputs with human values. See [RLHF/DPO](../nlp/fine-tuning/rlhf-dpo.md).

**RNN (Recurrent Neural Network)** — A neural network with recurrent connections for processing sequences. See [RNNs/LSTMs/GRUs](../deep-learning/architectures/rnns-lstms-grus.md).

**ROC-AUC** — The area under the ROC curve, measuring a model's ability to distinguish classes. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**RoPE (Rotary Position Embedding)** — A positional encoding that encodes position through rotation in the complex plane. See [RoPE Encoding](../coding/genai-from-scratch/rope-encoding.md).

## S

**Scaling Laws** — Empirical relationships between model size, data, compute, and performance. See [Scaling Laws](../nlp/language-models/scaling-laws.md).

**Semantic IDs** — Quantized item embeddings (via RQ-VAE) that serve as tokenized item identifiers, enabling generative retrieval with beam search instead of ANN lookup. See [Generative Recommenders](../ml-system-design/recommendation-systems/generative-recommenders.md).

**Semantic Search** — Search based on meaning rather than keyword matching, using dense vector representations. See [Semantic Search](../ml-system-design/search-and-ranking/semantic-search.md).

**SGD (Stochastic Gradient Descent)** — Gradient descent using random mini-batches for noisy but efficient updates. See [SGD Variants](../deep-learning/optimization/sgd-variants.md).

**SISA (Sharded, Isolated, Sliced, Aggregated)** — A training paradigm that shards data into independent slices, enabling efficient unlearning by retraining only the affected shard's checkpoint. See [Machine Unlearning](../genai/guardrails-safety/machine-unlearning.md).

**Sigmoid** — A function mapping values to (0,1): $\sigma(x) = \frac{1}{1+e^{-x}}$. Used in binary classification. See [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md).

**Skip Connection** — A shortcut connection that adds the input of a layer directly to its output, enabling deeper networks. See [Transformers](../deep-learning/architectures/transformers.md).

**Softmax** — A function converting logits to probabilities: $\text{softmax}(x_i) = \frac{e^{x_i}}{\sum e^{x_j}}$. See [Loss Functions](../deep-learning/neural-network-basics/loss-functions.md).

**Speculative Decoding** — An inference technique where a small draft model proposes tokens that a large model verifies in parallel. See [Speculative Decoding](../coding/genai-from-scratch/speculative-decoding.md).

**SVD (Singular Value Decomposition)** — A matrix factorization: $A = U\Sigma V^T$. Used in dimensionality reduction and recommendations. See [SVD](../math-foundations/linear-algebra/svd.md).

**SVM (Support Vector Machine)** — A model that finds the maximum-margin hyperplane separating classes. See [SVMs](../ml-fundamentals/supervised-learning/svms.md).

**STAR Method** — A structured approach for behavioral interviews: Situation, Task, Action, Result. See [STAR Method](../behavioral/star-method.md).

**Structured Output** — Constraining LLM outputs to follow a specific schema (JSON, SQL, etc.). See [Structured Output](../genai/production-patterns/structured-output.md).

## T

**Temperature** — A parameter controlling randomness in LLM sampling. Higher = more creative, lower = more deterministic. See [Sampling Strategies](../coding/genai-from-scratch/sampling-strategies.md).

**Tensor** — A multi-dimensional array. Scalars are 0D, vectors are 1D, matrices are 2D, and tensors are nD.

**Text-to-SQL** — Converting natural language queries into SQL statements using LLMs. See [Text-to-SQL](../genai/structured-grounding/text-to-sql.md).

**Tokenization** — Converting text into tokens (words, subwords, or characters) for model input. See [Tokenization](../nlp/text-preprocessing/tokenization.md).

**Top-k Sampling** — A decoding strategy that restricts sampling to the k most probable next tokens. See [Sampling Strategies](../coding/genai-from-scratch/sampling-strategies.md).

**TPR (True Positive Rate)** — Same as recall: $\frac{TP}{TP + FN}$. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Training-Serving Skew** — When features are computed differently in training vs. serving, causing model degradation. See [Data Engineering for ML](../ml-system-design/infrastructure/data-engineering-for-ml.md).

**Transfer Learning** — Using a model pre-trained on one task as a starting point for another task. See [Transfer Learning](../deep-learning/training-practices/transfer-learning.md).

**Transformer** — An architecture using self-attention to process sequences in parallel. See [Transformers](../deep-learning/architectures/transformers.md).

**Two-Tower Model** — An architecture with separate user and item encoders whose dot product predicts relevance. See [Two-Tower Models](../ml-system-design/recommendation-systems/two-tower-models.md).

## U

**Underfitting** — When a model is too simple to capture the underlying pattern. See [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md).

## V

**VAE (Variational Autoencoder)** — A generative model that learns a latent distribution, enabling sampling and interpolation. See [Autoencoders & VAEs](../deep-learning/architectures/autoencoders-vaes.md).

**Vanishing Gradient** — When gradients become very small in deep networks, preventing learning in early layers. See [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md).

**Vector Database** — A database optimized for storing and searching high-dimensional embeddings. See [Vector Database Comparison](../ml-system-design/comparisons/vector-db-comparison.md).

**Vision-Language Model (VLM)** — A model that understands both images and text jointly. See [Vision-Language Models](../genai/multimodal/vision-language-models.md).

## W

**Weight Initialization** — The starting values for model weights. Poor initialization can prevent training. See [Weight Initialization](../deep-learning/neural-network-basics/weight-initialization.md).

## X

**XGBoost** — An optimized gradient boosting library known for speed and accuracy. See [Gradient Boosting Internals](../ml-fundamentals/supervised-learning/gradient-boosting-internals.md).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why maintain an ML glossary when preparing for interviews?", "options": ["Glossaries are only for beginners", "A personal glossary helps you quickly review definitions before interviews, identify gaps in your knowledge, and ensure you can explain common terms clearly and accurately under pressure", "You can just look up terms during interviews", "Glossaries are not useful for senior roles"], "correct": 1, "explanation": "A personal glossary serves multiple purposes: (1) quick review - the night before an interview, review 50 definitions in 20 minutes rather than re-reading entire chapters, (2) gap identification - if you cannot write a clear 2-sentence definition of cross-entropy or you confuse precision and recall, you have found a gap, and (3) clarity under pressure - interviewers often start with Define [concept] - if you stumble on basic definitions, it signals weak fundamentals. Even senior engineers benefit from reviewing definitions to ensure they can explain concepts clearly without jargon."}]'></div>

<div class="flashcard-deck" data-deck-id="glossary" data-cards='[{"front": "Why maintain an ML glossary when preparing for interviews?", "back": "Quick review before interviews (50 definitions in 20 minutes), gap identification (if you cannot define a term clearly), and clarity under pressure for define-X questions."}, {"front": "What should a good glossary entry include?", "back": "A clear 1-2 sentence definition, the intuition behind it, when to use it (and when not to), and relationship to related concepts."}, {"front": "How can you use a glossary to find knowledge gaps?", "back": "Randomly pick entries and try to explain them aloud. If you cannot give a clear definition without looking, that concept needs more study."}, {"front": "What is the recommended format for a personal glossary?", "back": "Digital (Notion, Obsidian, Anki) for searchability and spaced repetition. Organize by topic: optimization, regularization, architectures, metrics."}, {"front": "How should you review your glossary before interviews?", "back": "Review 50 terms in 20 minutes, focusing on terms you frequently confuse. Practice explaining each without looking at the definition."}, {"front": "What is the difference between a glossary entry and deep-dive notes?", "back": "Glossary: 2-3 sentence definition for quick recall. Deep-dive: full explanation with math, code, trade-offs. Both are needed for different interview formats."}]'></div>
