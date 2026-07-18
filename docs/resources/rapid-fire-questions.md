---
title: "Rapid-Fire Questions"
tags:
  - resources
  - interview-prep
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

## Question Categories

```mermaid
flowchart LR
    ROOT["Rapid Fire"]

    subgraph SG0["ML Fundamentals"]
        N0_0["Bias-Variance"]
        N0_1["Regularization"]
        N0_2["Metrics"]
    end

    subgraph SG1["Deep Learning"]
        N1_0["Backprop"]
        N1_1["Transformers"]
        N1_2["Training"]
    end

    subgraph SG2["GenAI"]
        N2_0["LLM"]
        N2_1["RAG"]
        N2_2["Agents"]
    end

    subgraph SG3["System Design"]
        N3_0["Architecture"]
        N3_1["Serving"]
        N3_2["Monitoring"]
    end

    subgraph SG4["Coding"]
        N4_0["Python"]
        N4_1["NumPy"]
        N4_2["DSA"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4

linkStyle default stroke:#888,stroke-width:1.5px;
```

# Rapid-Fire Questions

Night-before review: ~168 one-liner Q&A pairs grouped by section. Each answer is 3 sentences or fewer. Use this page for quick recall testing — if any answer feels shaky, follow the "Go deeper" link to study the full page.

???+ eli5 "🧸 Explain Like I'm 5"
    Rapid-fire questions are flash cards in text form: a question, then a short answer you can verify in under 10 seconds. Use this page the evening before an interview to confirm your recall is sharp on the fundamentals. Cover the answers and try to answer each question yourself first — passive reading creates false confidence.

---

## ML Fundamentals (25 questions)

**Q1: What is the bias-variance tradeoff?**

High bias = underfitting (model too simple), high variance = overfitting (model too complex). The goal is to find the sweet spot that minimizes total error = bias² + variance + noise.

[Go deeper](../ml-fundamentals/bias-variance-tradeoff.md)

**Q2: What is the difference between L1 and L2 regularization?**

L1 (Lasso) adds absolute value of weights to the loss — promotes sparsity (some weights become exactly 0). L2 (Ridge) adds squared weights — shrinks all weights toward zero but does not produce exact zeros.

[Go deeper](../ml-fundamentals/regularization.md)

**Q3: What is cross-validation and when do you use it?**

K-fold cross-validation splits data into K folds, trains on K-1, validates on 1, and rotates. Use it when you have limited data and need a reliable estimate of model performance.

[Go deeper](../ml-fundamentals/cross-validation.md)

**Q4: What is the difference between precision and recall?**

Precision = TP/(TP+FP) — of all positive predictions, how many are correct. Recall = TP/(TP+FN) — of all actual positives, how many did you find.

[Go deeper](../ml-fundamentals/evaluation-metrics/classification-metrics.md)

**Q5: When would you use AUC-ROC vs precision-recall curves?**

AUC-ROC works well for balanced datasets. Precision-recall curves are better for imbalanced datasets where the negative class dominates.

[Go deeper](../ml-fundamentals/evaluation-metrics/classification-metrics.md)

**Q6: What is data leakage?**

Using information from the future or from the test set during training. Common causes: feature engineering before train/test split, using target-derived features, or temporal leakage in time-series data.

[Go deeper](../ml-fundamentals/feature-engineering/feature-selection.md)

**Q7: What is the difference between bagging and boosting?**

Bagging (Random Forest) trains models independently on bootstrap samples and averages — reduces variance. Boosting (XGBoost) trains models sequentially, each correcting the previous one's errors — reduces bias.

[Go deeper](../ml-fundamentals/supervised-learning/gradient-boosting.md)

**Q8: How do you handle missing data?**

Options: drop rows/columns, impute with mean/median/mode, use models that handle missingness (XGBoost), or treat "missing" as a feature. The choice depends on the mechanism of missingness (MCAR, MAR, MNAR).

[Go deeper](../ml-fundamentals/feature-engineering/handling-missing-data.md)

**Q9: What is the curse of dimensionality?**

As dimensions increase, data becomes sparse, distances become meaningless, and models need exponentially more data. Dimensionality reduction or feature selection is needed.

[Go deeper](../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md)

**Q10: What is the difference between parametric and non-parametric models?**

Parametric models (linear regression, logistic regression) have a fixed number of parameters. Non-parametric models (k-NN, decision trees) grow in complexity with data size.

[Go deeper](../ml-fundamentals/supervised-learning/linear-regression.md)

**Q11: What is an embedding?**

A dense, low-dimensional representation of a high-dimensional entity (word, user, item). Embeddings capture semantic relationships — similar entities have similar embeddings.

[Go deeper](../nlp/text-preprocessing/embeddings.md)

**Q12: What is the difference between online and batch learning?**

Batch learning trains on the entire dataset at once. Online learning updates the model incrementally as new data arrives — essential for systems with streaming data.

[Go deeper](../ml-fundamentals/supervised-learning/linear-regression.md)

**Q13: How do you detect and handle data drift?**

Monitor feature distributions over time using statistical tests (KS test, PSI). Retrain the model when drift exceeds a threshold, or use online learning to adapt continuously.

[Go deeper](../ml-system-design/framework/monitoring-and-iteration.md)

**Q14: What is feature importance and how do you compute it?**

Feature importance measures how much each feature contributes to predictions. Methods: permutation importance, tree-based importance (split/gain), SHAP values.

[Go deeper](../ml-fundamentals/model-explainability.md)

**Q15: What is the difference between a generative and discriminative model?**

Generative models (Naive Bayes, GANs) model the joint distribution P(X, Y). Discriminative models (logistic regression, SVMs) model the conditional distribution P(Y|X). Discriminative models typically perform better for classification.

[Go deeper](../ml-fundamentals/supervised-learning/naive-bayes.md)

**Q16: What is gradient descent?**

An optimization algorithm that iteratively updates parameters in the direction of steepest decrease of the loss function. Variants include SGD (stochastic), mini-batch, and momentum-based methods.

[Go deeper](../deep-learning/optimization/sgd-variants.md)

**Q17: What is a decision boundary?**

The surface that separates different classes in feature space. Linear models produce linear boundaries; tree models produce axis-aligned boundaries; neural networks can produce arbitrary boundaries.

[Go deeper](../ml-fundamentals/supervised-learning/logistic-regression.md)

**Q18: What is the ROC curve?**

A plot of true positive rate vs false positive rate at various classification thresholds. AUC (area under the curve) summarizes overall performance — 1.0 is perfect, 0.5 is random.

[Go deeper](../ml-fundamentals/evaluation-metrics/classification-metrics.md)

**Q19: What is stratified sampling?**

Sampling that preserves the class distribution in each subset. Essential for imbalanced datasets to ensure train/test splits maintain the original class ratios.

[Go deeper](../ml-fundamentals/cross-validation.md)

**Q20: What is the no free lunch theorem?**

No single model is universally best across all possible problems. The best model depends on the specific data distribution and problem structure.

[Go deeper](../ml-fundamentals/bias-variance-tradeoff.md)

**Q21: What is ensemble learning?**

Combining multiple models to produce better predictions than any single model. Methods: bagging, boosting, stacking, voting.

[Go deeper](../ml-fundamentals/supervised-learning/gradient-boosting.md)

**Q22: What is the difference between correlation and causation?**

Correlation measures statistical association; causation implies one variable directly affects another. Confounders can create correlation without causation — use causal inference methods to identify true causal effects.

[Go deeper](../ml-fundamentals/causal-inference/causal-inference-fundamentals.md)

**Q23: What is class imbalance and how do you handle it?**

When one class has far more examples than others. Handle with: resampling (over/undersampling), class weights, focal loss, or evaluation metrics suited for imbalance (F1, PR-AUC).

[Go deeper](../ml-fundamentals/evaluation-metrics/classification-metrics.md)

**Q24: What is a hyperparameter vs a parameter?**

Parameters are learned from data (weights, biases). Hyperparameters are set before training (learning rate, regularization strength, tree depth) and tuned via validation.

[Go deeper](../ml-fundamentals/hyperparameter-tuning.md)

**Q25: What is transfer learning?**

Using a model trained on one task as the starting point for a different but related task. Common in NLP (pre-trained language models fine-tuned for specific tasks) and computer vision (ImageNet pre-trained models).

[Go deeper](../deep-learning/training-practices/transfer-learning.md)

---

## Deep Learning (20 questions)

**Q26: What is backpropagation?**

An algorithm for computing gradients of the loss with respect to each parameter by applying the chain rule from the output layer backward. It enables gradient-based optimization of neural networks.

[Go deeper](../deep-learning/neural-network-basics/backpropagation.md)

**Q27: Why do we need activation functions?**

Without them, a multi-layer network collapses into a single linear transformation. Non-linear activations (ReLU, GELU, sigmoid) allow the network to learn complex, non-linear decision boundaries.

[Go deeper](../deep-learning/neural-network-basics/activation-functions.md)

**Q28: What is the vanishing gradient problem?**

In deep networks with sigmoid/tanh activations, gradients shrink exponentially toward zero as they propagate backward, preventing earlier layers from learning. ReLU and residual connections help mitigate this.

[Go deeper](../deep-learning/neural-network-basics/backpropagation.md)

**Q29: What is batch normalization?**

Normalizing layer inputs to zero mean and unit variance within each mini-batch during training. It stabilizes training, allows higher learning rates, and acts as a mild regularizer.

[Go deeper](../deep-learning/optimization/batch-normalization.md)

**Q30: What is dropout?**

Randomly zeroing out neurons during training with probability $p$. It prevents co-adaptation of neurons and acts as an ensemble method — at inference, weights are scaled by $(1-p)$.

[Go deeper](../deep-learning/training-practices/dropout-regularization.md)

**Q31: What is the attention mechanism?**

A mechanism that computes a weighted sum of values, where weights are determined by the compatibility between queries and keys. It allows the model to focus on relevant parts of the input.

[Go deeper](../deep-learning/architectures/attention-mechanisms.md)

**Q32: What is a transformer?**

An architecture based entirely on self-attention, replacing recurrence with parallel attention over the full sequence. It consists of encoder and/or decoder blocks with multi-head attention and feed-forward layers.

[Go deeper](../deep-learning/architectures/transformers.md)

**Q33: What is the difference between Adam and SGD?**

SGD uses a single learning rate for all parameters. Adam adapts learning rates per-parameter using first and second moment estimates of gradients — faster convergence but can generalize worse than well-tuned SGD.

[Go deeper](../deep-learning/optimization/adam-and-beyond.md)

**Q34: What is mixed-precision training?**

Using FP16 (or BF16) for most computations while keeping a FP32 master copy of weights. It reduces memory usage and speeds up training on modern GPUs with minimal accuracy loss.

[Go deeper](../deep-learning/training-practices/mixed-precision.md)

**Q35: What is gradient clipping?**

Limiting the magnitude of gradients to prevent exploding gradients. Common approach: clip by norm (rescale if gradient norm exceeds a threshold) or clip by value (cap each gradient component).

[Go deeper](../deep-learning/optimization/sgd-variants.md)

**Q36: What is a residual connection (skip connection)?**

Adding the input of a layer directly to its output: $y = F(x) + x$. It helps gradients flow through deep networks and enables training of very deep architectures (ResNets, transformers).

[Go deeper](../deep-learning/architectures/cnns.md)

**Q37: What is weight decay?**

A regularization technique that adds $\lambda \|w\|^2$ to the loss, penalizing large weights. In Adam, weight decay and L2 regularization are not equivalent — AdamW decouples weight decay from the gradient update.

[Go deeper](../deep-learning/optimization/adam-and-beyond.md)

**Q38: What is learning rate warmup?**

Starting with a small learning rate and gradually increasing it during the initial training phase. It stabilizes training when using large learning rates or large batch sizes.

[Go deeper](../deep-learning/optimization/learning-rate-schedules.md)

**Q39: What is knowledge distillation?**

Training a smaller "student" model to mimic the output distribution of a larger "teacher" model. The student learns from the teacher's soft probabilities, which carry more information than hard labels.

[Go deeper](../deep-learning/training-practices/knowledge-distillation.md)

**Q40: What is the difference between GANs and VAEs?**

GANs use a generator-discriminator adversarial game to produce realistic samples. VAEs learn a latent space by maximizing a variational lower bound — they produce smoother but blurrier outputs.

[Go deeper](../deep-learning/architectures/autoencoders-vaes.md)

**Q41: What is a convolutional neural network (CNN)?**

A neural network that uses convolution operations to detect local patterns (edges, textures, objects) in grid-structured data. Shared weights and pooling make them parameter-efficient for images.

[Go deeper](../deep-learning/architectures/cnns.md)

**Q42: What is the receptive field?**

The region of the input that influences a particular neuron's output. Deeper layers have larger receptive fields, allowing them to capture higher-level patterns.

[Go deeper](../deep-learning/architectures/cnns.md)

**Q43: What is Xavier/He initialization?**

Weight initialization strategies that set the initial scale of weights based on layer dimensions to maintain variance of activations across layers. He initialization (for ReLU) uses $\text{Var}(w) = 2/n_{in}$.

[Go deeper](../deep-learning/neural-network-basics/weight-initialization.md)

**Q44: What is a loss function?**

A function that measures the discrepancy between model predictions and true labels. Common choices: cross-entropy (classification), MSE (regression), contrastive loss (representation learning).

[Go deeper](../deep-learning/neural-network-basics/loss-functions.md)

**Q45: What is self-supervised learning?**

Training on automatically generated labels from the data itself (e.g., predicting masked words, next token prediction, contrastive learning). It eliminates the need for manual annotation.

[Go deeper](../deep-learning/training-practices/self-supervised-learning.md)

---

## GenAI / LLM (45 questions)

**Q46: What is a large language model (LLM)?**

A transformer-based model trained on massive text corpora to predict the next token. Scale (parameters, data, compute) leads to emergent capabilities like reasoning and instruction following.

[Go deeper](../nlp/language-models/gpt-family.md)

**Q47: What is the difference between an encoder-only, decoder-only, and encoder-decoder model?**

Encoder-only (BERT): bidirectional, good for understanding tasks. Decoder-only (GPT): autoregressive, good for generation. Encoder-decoder (T5): good for sequence-to-sequence tasks like translation.

[Go deeper](../nlp/language-models/t5-encoder-decoder.md)

**Q48: What is the KV cache?**

A cache of key and value tensors from previous tokens during autoregressive generation. It avoids recomputing attention for all previous tokens at each new token, reducing computation from $O(n^2)$ to $O(n)$ per token.

[Go deeper](../genai/llm-internals/kv-cache.md)

**Q49: What is quantization?**

Reducing the precision of model weights (e.g., FP16 → INT8 or INT4) to decrease memory usage and improve inference speed. Common methods: GPTQ, AWQ, and FP8 quantization.

[Go deeper](../genai/inference-optimization/quantization.md)

**Q50: What is RAG (Retrieval-Augmented Generation)?**

A system that retrieves relevant documents from a knowledge base and provides them as context to an LLM. It reduces hallucinations and keeps the model grounded in up-to-date information.

[Go deeper](../genai/rag/rag-fundamentals.md)

**Q51: What is fine-tuning?**

Continuing training of a pre-trained model on a smaller, task-specific dataset. Full fine-tuning updates all parameters; parameter-efficient methods (LoRA, QLoRA) update only a subset.

[Go deeper](../nlp/fine-tuning/full-fine-tuning.md)

**Q52: What is LoRA?**

Low-Rank Adaptation — a parameter-efficient fine-tuning method that adds small low-rank matrices to existing weight matrices. It trains far fewer parameters (often < 1% of total) while achieving comparable performance to full fine-tuning.

[Go deeper](../nlp/fine-tuning/lora-peft.md)

**Q53: What is RLHF?**

Reinforcement Learning from Human Feedback — training a reward model on human preferences, then using RL (typically PPO) to optimize the language model to produce outputs that humans prefer.

[Go deeper](../nlp/fine-tuning/rlhf-dpo.md)

**Q54: What is DPO?**

Direct Preference Optimization — a simpler alternative to RLHF that directly optimizes the policy on preference pairs (chosen vs rejected responses) without training a separate reward model.

[Go deeper](../nlp/fine-tuning/rlhf-dpo.md)

**Q55: What is prompt engineering?**

Designing input prompts to elicit desired behavior from an LLM without modifying model weights. Techniques include few-shot examples, chain-of-thought reasoning, and structured output formatting.

[Go deeper](../genai/prompt-engineering/prompting-techniques.md)

**Q56: What is chain-of-thought (CoT) prompting?**

Asking the model to "think step by step" before giving a final answer. It significantly improves performance on reasoning tasks by making the model show its work.

[Go deeper](../genai/prompt-engineering/chain-of-thought.md)

**Q57: What is few-shot prompting?**

Providing a small number of examples in the prompt to demonstrate the desired task. The model learns the pattern from examples without any parameter updates.

[Go deeper](../genai/prompt-engineering/few-shot-prompting.md)

**Q58: What is temperature in LLM sampling?**

A parameter that controls randomness in token generation. Temperature 0 = greedy (deterministic), temperature 1 = standard sampling, temperature > 1 = more random. It scales the logits before softmax.

[Go deeper](../genai/llm-internals/decoding-strategies.md)

**Q59: What is top-k and top-p (nucleus) sampling?**

Top-k: sample from the k most likely tokens. Top-p: sample from the smallest set of tokens whose cumulative probability exceeds p. Both reduce the chance of generating low-probability tokens.

[Go deeper](../genai/llm-internals/decoding-strategies.md)

**Q60: What is speculative decoding?**

Using a small, fast "draft" model to generate candidate tokens, then verifying them in parallel with the large model. It reduces latency because the large model can verify multiple tokens in a single forward pass.

[Go deeper](../genai/inference-optimization/speculative-decoding.md)

**Q61: What is continuous batching?**

A serving technique where the batch of requests changes dynamically — new requests join the batch as others complete. Unlike static batching, it does not wait for the longest sequence, improving GPU utilization.

[Go deeper](../genai/inference-optimization/continuous-batching.md)

**Q62: What is paged attention (vLLM)?**

A memory management technique for KV caches inspired by virtual memory. It partitions the cache into non-contiguous "pages," eliminating memory fragmentation and enabling higher throughput.

[Go deeper](../genai/inference-optimization/gpu-memory-management.md)

**Q63: What is a mixture of experts (MoE)?**

An architecture where only a subset of parameters (experts) is activated for each input token. A gating network routes each token to the top-k experts, enabling large model capacity with lower compute per token.

[Go deeper](../genai/llm-internals/mixture-of-experts.md)

**Q64: What is positional encoding?**

A mechanism to inject sequence order information into transformers, which are otherwise permutation-invariant. Methods: sinusoidal (original), learned, rotary (RoPE), and ALiBi.

[Go deeper](../genai/llm-internals/positional-encodings.md)

**Q65: What is rotary positional encoding (RoPE)?**

Encodes position by rotating query and key vectors in 2D subspaces. It naturally captures relative positions and extends to longer sequences than the model was trained on.

[Go deeper](../genai/llm-internals/positional-encodings.md)

**Q66: What is context window length?**

The maximum number of tokens the model can process in a single forward pass. Longer context requires more memory (KV cache grows linearly) and compute (attention is quadratic in naive implementations).

[Go deeper](../genai/llm-internals/context-windows.md)

**Q67: What is context rot?**

The gradual degradation of context quality as the model processes more tokens — early information becomes less accessible due to lost-in-the-middle effects and positional encoding attenuation. Combated by context compaction, memory systems, and attention-sink mitigation.

[Go deeper](../genai/context-engineering/context-rot.md)

**Q68: What is a hallucination in LLMs?**

When the model generates plausible-sounding but factually incorrect information. Causes: training on incorrect data, the model's tendency to generate fluent text regardless of factual accuracy, and lack of grounding.

[Go deeper](../genai/guardrails-safety/hallucination-detection.md)

**Q69: What is the difference between a base model and an instruction-tuned model?**

A base model is trained on raw text to predict the next token. An instruction-tuned model is further trained on (instruction, response) pairs to follow user instructions and behave as an assistant.

[Go deeper](../nlp/fine-tuning/instruction-tuning.md)

**Q70: What is an agent in the LLM context?**

An LLM that can take actions in an environment — calling tools, browsing the web, executing code, or interacting with APIs. The LLM serves as the reasoning engine, and tools extend its capabilities.

[Go deeper](../genai/agentic-systems/agent-architectures.md)

**Q71: What is tool use in LLMs?**

Giving the LLM access to external tools (calculators, APIs, databases) through special function-calling interfaces. The model generates structured tool calls, receives results, and incorporates them into its response.

[Go deeper](../genai/agentic-systems/tool-use.md)

**Q72: What is scaling laws in LLMs?**

Empirical relationships showing that model performance improves predictably with more parameters, data, and compute. The Chinchilla paper showed that data and parameters should scale roughly equally.

[Go deeper](../nlp/language-models/scaling-laws.md)

**Q73: What is perplexity?**

A measure of how well a language model predicts text. Lower perplexity = better prediction. Formally: $2^{H}$ where $H$ is the cross-entropy between the model and the true distribution.

[Go deeper](../nlp/evaluation/perplexity.md)

**Q74: What is BLEU score?**

A metric for evaluating generated text by measuring n-gram overlap with reference texts. Ranges from 0 to 1 (higher is better). Widely used for machine translation but has known limitations for open-ended generation.

[Go deeper](../nlp/evaluation/bleu-rouge.md)

**Q75: What is LLM-as-judge?**

Using a strong LLM (e.g., GPT-4) to evaluate the outputs of another LLM. It is cheaper and faster than human evaluation but has biases (position bias, verbosity bias, self-preference).

[Go deeper](../nlp/evaluation/llm-as-judge.md)

**Q76: What is prompt injection?**

A security attack where adversarial text in the input causes the LLM to ignore its instructions and follow the attacker's commands. Mitigations: input sanitization, output filtering, instruction hierarchy.

[Go deeper](../genai/prompt-engineering/prompt-security.md)

**Q77: What is a state space model (SSM)?**

A sequence model that maps input to output through a latent state using linear recurrence: $h_t = A h_{t-1} + B x_t$, $y_t = C h_t$. Modern SSMs like Mamba use selective state spaces for $O(n)$ scaling without attention.

[Go deeper](../genai/llm-internals/state-space-models.md)

**Q78: What is context engineering?**

The systematic practice of designing and managing the context window: budgeting tokens per source, detecting and mitigating context rot, compounding/memory strategies, and harness engineering for agents.

[Go deeper](../genai/context-engineering/index.md)

**Q79: What is a small language model (SLM)?**

A compact LLM (under 7B params) optimized for edge deployment, high throughput, or domain-specific tasks. Examples: Phi-3, Gemma 2, Llama 3.2 1B/3B. SLMs are trained via distillation, pruning, or data-efficient training.

[Go deeper](../genai/inference-optimization/small-language-models.md)

**Q80: What is a Process Reward Model (PRM)?**

A step-level verifier that scores each reasoning step rather than just the final answer. PRMs enable beam search and MCTS-guided reasoning by providing intermediate feedback during generation.

[Go deeper](../genai/reasoning/process-reward-models.md)

**Q81: What is a diffusion language model (dLLM)?**

A model that generates text by iteratively denoising a full block of tokens, unlike autoregressive models that predict one token at a time. LLaDA, Mercury, and DiffusionGemma are key examples. dLLMs offer parallel generation (~4x speedup) but can't use KV caches.

[Go deeper](../genai/llm-internals/diffusion-language-models.md)

**Q82: What is a hybrid SSM-attention architecture?**

An architecture that interleaves state-space model layers (efficient at long context) with attention layers (good at recall/copying). Jamba is the canonical example — attention every N layers with SSM in between. This reduces KV-cache memory at long context while preserving attention's copy capability.

[Go deeper](../genai/llm-internals/hybrid-architectures.md)

**Q83: What is agentic RL?**

Applying RL to agent trajectories (sequences of tool calls) rather than single-turn answers. The agent is framed as a POMDP policy: context = state, tool calls = actions, tool results = observations. Reward design spans outcome and process rewards across multi-turn episodes.

[Go deeper](../genai/reasoning/agentic-rl.md)

**Q84: What is latent (continuous) reasoning?**

Reasoning that happens in the model's hidden states rather than output tokens. Coconut-style continuous chain-of-thought feeds hidden states back as input instead of generating tokens. It trades interpretability for potential compute efficiency and breadth-first exploration.

[Go deeper](../genai/reasoning/latent-reasoning.md)

**Q85: What is conformal prediction?**

A framework that converts model predictions into prediction sets with a guaranteed coverage probability. Split-conformal: compute nonconformity scores on a calibration set, take the quantile, and produce prediction sets that contain the true label with probability 1-α. No distributional assumptions needed.

[Go deeper](../ml-fundamentals/uncertainty-quantification.md)

**Q86: What is a generative recommender?**

A recommender that replaces the retrieval-and-ranking cascade with sequence-to-sequence generation of item IDs. Uses semantic IDs (RQ-VAE quantized item embeddings) and decodes recommendations with beam search. Meta's HSTU is the canonical production example.

[Go deeper](../ml-system-design/recommendation-systems/generative-recommenders.md)

**Q87: What is a deep research agent?**

An agent that iteratively searches, reads, takes notes, refines queries, and synthesizes findings with citations. Unlike single-shot RAG, it maintains context across hundreds of sources and produces structured reports. Planner/searcher/synthesizer decomposition is the standard architecture.

[Go deeper](../genai/agentic-systems/deep-research-agents.md)

**Q88: What is 3D Gaussian splatting?**

A 3D representation that models scenes as collections of anisotropic 3D Gaussians. Rendered via differentiable rasterization, it produces high-quality novel views in real-time — much faster than NeRF's volumetric ray marching. The dominant approach for real-time 3D rendering since 2024.

[Go deeper](../genai/multimodal/3d-and-spatial-ai.md)

**Q89: What is MCTS (Monte Carlo Tree Search)?**

A search algorithm that balances exploration and exploitation via four steps: selection (UCT), expansion, simulation, and backup. Used in AlphaGo/AlphaZero for game playing and increasingly for verifier-guided LLM reasoning search at test time.

[Go deeper](../deep-learning/reinforcement-learning/mcts-and-search.md)

**Q90: What is machine unlearning?**

Removing the influence of specific training data from a model — required for GDPR right-to-be-forgotten and copyright takedowns. Exact methods retrain from checkpoints (SISA sharding); approximate methods use gradient ascent or influence functions. Verification remains the open challenge.

[Go deeper](../genai/guardrails-safety/machine-unlearning.md)

---

## RAG & Agentic Systems (8 questions)

**Q91: What is Agentic / Adaptive RAG?**

A RAG system where an LLM agent dynamically decides per query whether to retrieve, which retrieval method to use, how many hops to take, and when to stop. Unlike naive RAG (always retrieve), it adapts to each query — simple questions skip retrieval, complex ones do multi-step search.

[Go deeper](../genai/rag/agentic-rag.md)

**Q92: What is Corrective RAG / Self-RAG?**

RAG with verification layers: grade retrieval quality before generation, grade the answer after generation, and fall back to corrective actions (re-retrieve, web search, or refuse) when quality is low. Self-RAG embeds the grading directly into the LLM via special reflection tokens.

[Go deeper](../genai/rag/corrective-rag.md)

**Q93: What is Conversational / Memory-Augmented RAG?**

Standard RAG treats every query independently. Conversational RAG rewrites queries using conversation history and maintains session memory (short-term, medium-term, long-term) that feeds into retrieval. The extra LLM calls for contextualization are the main cost.

[Go deeper](../genai/rag/conversational-rag.md)

**Q94: What is Cache-Augmented Generation (CAG)?**

CAG skips retrieval by preloading the entire reference corpus into the model's context window and caching its KV representation. No vector DB, embedding pipeline, or chunking needed. Only works when the corpus fits in the context window (~1M tokens).

[Go deeper](../genai/rag/cache-augmented-generation.md)

**Q95: What is the Reflection / Self-Critique pattern in agentic systems?**

The agent generates output, evaluates it against criteria, and revises before finalizing. Self-reflection is cheap but prone to rubber-stamping; a separate critic LLM catches more errors. Use when quality matters more than speed.

[Go deeper](../genai/agentic-systems/reflection-patterns.md)

**Q96: What is Human-in-the-Loop (HITL) in agentic systems?**

Inserting a person at decision points where the agent could make expensive or irreversible mistakes. Production agents use tiered autonomy: low-risk actions auto-execute, medium-risk notify, high-risk pause for approval.

[Go deeper](../genai/agentic-systems/human-in-the-loop.md)

**Q97: What are Deterministic Workflows in agentic systems?**

A spectrum between fully autonomous and fully deterministic: prompt chaining (fixed sequential LLM calls), DAG-based workflows (directed acyclic graph of steps), state machine agents (explicit states with deterministic transitions), and hybrid flows (fixed structure with LLM decision points). More deterministic = easier to test and debug.

[Go deeper](../genai/agentic-systems/deterministic-workflows.md)

**Q98: What are Agent Safety Guardrails?**

Constraints on what an agent can do: token and cost budgets, tool-level permissions, action journaling, sandboxed execution, and human escalation for dangerous operations. Layered defense (multiple independent guardrails) beats any single safety measure.

[Go deeper](../genai/agentic-systems/agent-safety-guardrails.md)

---

## System Design (15 questions)

**Q99: What are the stages of a recommendation system?**

Candidate generation (retrieve thousands from millions) → pre-ranking (filter to hundreds) → ranking (score with heavy model) → re-ranking (diversity, business logic) → mixing (ads, organic).

[Go deeper](../ml-system-design/case-studies/recommendation-system.md)

**Q100: What is training-serving skew?**

When the features or data distribution seen during training differs from what the model sees in production. Causes: different preprocessing, data staleness, or feature computation timing.

[Go deeper](../ml-system-design/framework/data-strategy.md)

**Q101: What is a feature store?**

A centralized system for storing, managing, and serving features for ML models. It ensures consistency between training and serving features and enables feature reuse across teams.

[Go deeper](../ml-system-design/infrastructure/feature-platforms.md)

**Q102: What is A/B testing?**

An experiment where users are randomly split into control and treatment groups to measure the effect of a change. Requires sufficient sample size, proper randomization, and pre-defined success metrics.

[Go deeper](../ml-system-design/model-serving/ab-testing.md)

**Q103: What is a shadow deployment?**

Running a new model in parallel with the production model, logging its predictions without serving them to users. It allows you to validate the new model on production traffic before switching.

[Go deeper](../ml-system-design/model-serving/serving-architectures.md)

**Q104: What is model monitoring?**

Tracking model performance, data quality, and system health in production. Key signals: prediction distribution shifts, latency changes, error rate increases, and feature drift.

[Go deeper](../ml-system-design/model-serving/model-monitoring.md)

**Q105: What is the difference between batch, online, and near-real-time inference?**

Batch: process large datasets periodically (e.g., nightly recommendations). Online: serve predictions in real-time per request (< 100ms). Near-real-time: process data in small batches with low latency (minutes).

[Go deeper](../ml-system-design/model-serving/serving-architectures.md)

**Q106: What is model distillation in the serving context?**

Training a smaller, faster model to approximate the behavior of a larger, more accurate model. The smaller model is deployed for serving, reducing latency and cost while preserving most of the quality.

[Go deeper](../deep-learning/training-practices/knowledge-distillation.md)

**Q107: What is a two-tower model?**

An architecture for retrieval: one tower encodes the query, the other encodes the candidate. The similarity between tower outputs (dot product or cosine) determines relevance. Enables efficient ANN retrieval.

[Go deeper](../ml-system-design/recommendation-systems/two-tower-models.md)

**Q108: What is point-in-time correctness in feature engineering?**

When generating training data, features must be computed using only data available before the prediction timestamp. Without this, you introduce future information leakage.

[Go deeper](../ml-system-design/infrastructure/online-offline-consistency.md)

**Q109: What is a model registry?**

A centralized repository for storing trained models with versioning, metadata, and lifecycle management (staging → production → archived). Examples: MLflow Model Registry, Vertex AI Model Registry.

[Go deeper](../ml-system-design/mlops/model-registry.md)

**Q110: What is data parallelism in distributed training?**

Splitting the training data across multiple GPUs, each with a copy of the model. Gradients are synchronized after each step via all-reduce. It scales linearly with GPU count for most models.

[Go deeper](../deep-learning/training-practices/distributed-training.md)

**Q111: What is tensor parallelism?**

Splitting individual model layers across multiple GPUs — e.g., splitting attention heads or feed-forward dimensions. Requires fast interconnect (NVLink) due to frequent communication.

[Go deeper](../genai/inference-optimization/model-parallelism.md)

**Q112: What is pipeline parallelism?**

Splitting the model into sequential stages, each on a different GPU. Communication happens only at stage boundaries. Introduces pipeline bubbles but works with slower interconnects.

[Go deeper](../genai/inference-optimization/model-parallelism.md)

**Q113: What is experiment tracking?**

Logging parameters, metrics, artifacts, and code versions for each training run. It enables reproducibility, comparison across runs, and collaboration. Tools: MLflow, Weights & Biases, Neptune.

[Go deeper](../ml-system-design/mlops/experiment-tracking.md)

---

## NLP (10 questions)

**Q114: What is tokenization?**

Converting raw text into tokens (words, subwords, or characters) for model input. Subword tokenization (BPE, WordPiece) balances vocabulary size and the ability to handle rare words.

[Go deeper](../nlp/text-preprocessing/tokenization.md)

**Q115: What is the difference between Word2Vec and contextual embeddings?**

Word2Vec produces a fixed vector per word regardless of context. Contextual embeddings (BERT, GPT) produce different vectors for the same word depending on surrounding context.

[Go deeper](../nlp/text-preprocessing/embeddings.md)

**Q116: What is BERT?**

A bidirectional transformer encoder pre-trained with masked language modeling and next sentence prediction. It excels at understanding tasks: classification, NER, question answering.

[Go deeper](../nlp/language-models/bert-family.md)

**Q117: What is the difference between BERT and GPT?**

BERT is bidirectional (sees both left and right context) — good for understanding. GPT is autoregressive (sees only left context) — good for generation. BERT uses an encoder; GPT uses a decoder.

[Go deeper](../nlp/language-models/gpt-family.md)

**Q118: What is named entity recognition (NER)?**

Identifying and classifying named entities (people, organizations, locations, dates) in text. Typically framed as a sequence labeling task using BIO tags.

[Go deeper](../nlp/classical-nlp/named-entity-recognition.md)

**Q119: What is TF-IDF?**

Term Frequency-Inverse Document Frequency — a numerical statistic that reflects how important a word is to a document in a corpus. High TF-IDF = frequent in the document but rare across the corpus.

[Go deeper](../nlp/classical-nlp/tfidf-bow.md)

**Q120: What is the difference between full fine-tuning and PEFT?**

Full fine-tuning updates all model parameters. PEFT (Parameter-Efficient Fine-Tuning) methods like LoRA update only a small subset — faster, cheaper, and often comparable in quality.

[Go deeper](../nlp/fine-tuning/lora-peft.md)

**Q121: What is instruction tuning?**

Training an LLM on (instruction, response) pairs to follow user instructions. It transforms a base model that predicts next tokens into an assistant that follows commands.

[Go deeper](../nlp/fine-tuning/instruction-tuning.md)

**Q122: What is ROUGE score?**

A metric for evaluating text summarization by measuring n-gram overlap between generated and reference summaries. ROUGE-1 (unigrams), ROUGE-2 (bigrams), ROUGE-L (longest common subsequence).

[Go deeper](../nlp/evaluation/bleu-rouge.md)

**Q123: What is the difference between word-level, subword-level, and character-level tokenization?**

Word-level: simple but creates large vocabularies and can't handle OOV words. Subword-level (BPE): balances vocabulary size and coverage. Character-level: smallest vocabulary but produces long sequences.

[Go deeper](../nlp/text-preprocessing/tokenization.md)

---

## Statistics (10 questions)

**Q124: What is a p-value?**

The probability of observing a test statistic at least as extreme as the one observed, assuming the null hypothesis is true. It is NOT the probability that the null hypothesis is true.

[Go deeper](../math-foundations/probability-statistics/hypothesis-testing.md)

**Q125: What is the central limit theorem?**

The mean of a large number of independent random variables (with finite variance) is approximately normally distributed, regardless of the original distribution. This enables confidence intervals and hypothesis tests.

[Go deeper](../math-foundations/probability-statistics/distributions.md)

**Q126: What is the difference between Type I and Type II errors?**

Type I: rejecting a true null hypothesis (false positive). Type II: failing to reject a false null hypothesis (false negative). There is a tradeoff — reducing one increases the other.

[Go deeper](../math-foundations/probability-statistics/hypothesis-testing.md)

**Q127: What is a confidence interval?**

A range that, if the experiment were repeated many times, would contain the true parameter a specified percentage of the time (e.g., 95%). It is NOT the probability that the parameter lies in the interval.

[Go deeper](../math-foundations/probability-statistics/estimation-theory.md)

**Q128: What is Bayes' theorem?**

$P(A|B) = P(B|A) \cdot P(A) / P(B)$. It relates the posterior probability to the prior and likelihood. The foundation of Bayesian inference.

[Go deeper](../math-foundations/probability-statistics/bayesian-inference.md)

**Q129: What is MLE (maximum likelihood estimation)?**

Finding the parameter value that maximizes the probability of the observed data. $\hat{\theta}_{MLE} = \arg\max_\theta P(\text{data} | \theta)$. It is the workhorse of frequentist statistics.

[Go deeper](../math-foundations/probability-statistics/estimation-theory.md)

**Q130: What is the difference between frequentist and Bayesian statistics?**

Frequentist: parameters are fixed, data is random (confidence intervals, p-values). Bayesian: parameters have probability distributions (posterior distributions, credible intervals).

[Go deeper](../math-foundations/probability-statistics/bayesian-inference.md)

**Q131: What is Simpson's paradox?**

A trend that appears in subgroups reverses when the groups are combined. It occurs when a confounding variable is unevenly distributed across groups. Classic example: a treatment appears harmful overall but beneficial within each age group.

[Go deeper](../math-foundations/probability-statistics/probability-fundamentals.md)

**Q132: What is the law of large numbers?**

As sample size increases, the sample mean converges to the expected value. The strong law states convergence is almost sure; the weak law states convergence in probability.

[Go deeper](../math-foundations/probability-statistics/distributions.md)

**Q133: What is entropy?**

A measure of uncertainty in a distribution: $H(X) = -\sum p(x) \log p(x)$. Maximum entropy = uniform distribution. Used in decision trees (information gain), cross-entropy loss, and information theory.

[Go deeper](../math-foundations/information-theory/entropy-kl-divergence.md)

---

## Math Foundations (10 questions)

**Q134: What is a vector space?**

A set of vectors closed under addition and scalar multiplication. Key properties: associativity, commutativity, existence of zero vector and additive inverses. $\mathbb{R}^n$ is the most common vector space in ML.

[Go deeper](../math-foundations/linear-algebra/vectors-matrices.md)

**Q135: What is an eigenvalue and eigenvector?**

For matrix $A$, if $Av = \lambda v$, then $\lambda$ is an eigenvalue and $v$ is the corresponding eigenvector. Eigenvectors are directions that don't change under the transformation — fundamental to PCA, spectral methods, and stability analysis.

[Go deeper](../math-foundations/linear-algebra/eigendecomposition.md)

**Q136: What is SVD (Singular Value Decomposition)?**

Any matrix $A$ can be factored as $A = U\Sigma V^T$ where $U$ and $V$ are orthogonal and $\Sigma$ is diagonal. Used in dimensionality reduction, recommendation systems, and pseudoinverse computation.

[Go deeper](../math-foundations/linear-algebra/svd.md)

**Q137: What is the gradient?**

The vector of partial derivatives of a function with respect to each variable. It points in the direction of steepest ascent. Gradient descent moves in the opposite direction to minimize the function.

[Go deeper](../math-foundations/calculus/derivatives-gradients.md)

**Q138: What is the chain rule?**

The derivative of a composite function: $\frac{d}{dx}f(g(x)) = f'(g(x)) \cdot g'(x)$. It's the mathematical foundation of backpropagation — gradients flow backward through the chain of operations.

[Go deeper](../math-foundations/calculus/computational-graphs.md)

**Q139: What is the difference between probability and likelihood?**

Probability: given parameters, what's the chance of observing this data? Likelihood: given observed data, how plausible are these parameters? MLE finds parameters that maximize the likelihood.

[Go deeper](../math-foundations/probability-statistics/estimation-theory.md)

**Q140: What is KL divergence?**

A measure of how one probability distribution differs from another: $D_{KL}(P||Q) = \sum P(x) \log \frac{P(x)}{Q(x)}$. Always non-negative, zero iff P=Q. Used in VAEs, RLHF, and knowledge distillation.

[Go deeper](../math-foundations/information-theory/entropy-kl-divergence.md)

**Q141: What is a matrix inverse?**

For square matrix $A$, the inverse $A^{-1}$ satisfies $AA^{-1} = I$. Not all matrices are invertible (singular matrices have determinant 0). In ML, we often use pseudoinverse or solve linear systems directly.

[Go deeper](../math-foundations/linear-algebra/vectors-matrices.md)

**Q142: What is the dot product?**

The sum of element-wise products of two vectors: $a \cdot b = \sum a_i b_i$. It measures similarity — positive for vectors pointing in similar directions, zero for orthogonal vectors. Used in attention, embeddings, and classification.

[Go deeper](../math-foundations/linear-algebra/vectors-matrices.md)

**Q143: What is Jensen's inequality?**

For a convex function $f$: $f(\mathbb{E}[X]) \leq \mathbb{E}[f(X)]$. The function of the average is less than or equal to the average of the function. Foundation for variational inference and EM algorithm.

[Go deeper](../math-foundations/probability-statistics/bayesian-inference.md)

---

## Coding (15 questions)

**Q144: What is NumPy broadcasting?**

A mechanism that allows operations on arrays of different shapes without explicit loops. Smaller arrays are "broadcast" across larger ones — e.g., adding a scalar to a matrix or a vector to each row.

[Go deeper](../coding/python-for-ml/numpy-essentials.md)

**Q145: What is the difference between Pandas loc and iloc?**

`loc` is label-based (uses row/column names), `iloc` is integer-based (uses row/column positions). `df.loc[0:5]` includes row 5; `df.iloc[0:5]` excludes index 5.

[Go deeper](../coding/python-for-ml/pandas-essentials.md)

**Q146: What is autograd in PyTorch?**

PyTorch's automatic differentiation engine that records operations on tensors and computes gradients via backpropagation. Use `requires_grad=True` to track operations and `.backward()` to compute gradients.

[Go deeper](../coding/python-for-ml/pytorch-essentials.md)

**Q147: What is the difference between a dict and a defaultdict?**

A regular dict raises KeyError on missing keys. A defaultdict takes a factory function and returns a default value for missing keys — e.g., `defaultdict(list)` returns an empty list for new keys.

[Go deeper](../coding/python-for-ml/numpy-essentials.md)

**Q148: How do you implement gradient descent from scratch?**

Initialize weights, loop: compute predictions, calculate loss, compute gradients (partial derivatives of loss w.r.t. weights), update weights: $w = w - \alpha \cdot \nabla L$. Repeat until convergence.

[Go deeper](../coding/implement-from-scratch/linear-regression.md)

**Q149: How do you implement a decision tree from scratch?**

At each node, find the feature and threshold that maximizes information gain (or minimizes Gini impurity). Recursively split until stopping criteria (max depth, min samples, pure node).

[Go deeper](../coding/implement-from-scratch/decision-tree.md)

**Q150: How do you implement attention from scratch?**

Compute Q, K, V matrices via linear projections. Attention = softmax(QK^T / sqrt(d_k)) * V. Multi-head attention runs this in parallel with different projections and concatenates outputs.

[Go deeper](../coding/implement-from-scratch/attention-mechanism.md)

**Q151: What is a sliding window pattern in DSA?**

Maintain a window over an array/string that expands or contracts based on conditions. Used for substring problems, maximum/minimum in subarrays, and problems involving contiguous elements.

[Go deeper](../coding/dsa-patterns/sliding-window/index.md)

**Q152: What is dynamic programming?**

Solving complex problems by breaking them into overlapping subproblems and storing results. Two approaches: top-down (memoization) and bottom-up (tabulation). Key: identify the state and transition.

[Go deeper](../coding/dsa-patterns/dynamic-programming-1d/index.md)

**Q153: What is the two-pointer technique?**

Using two pointers that move toward each other (or in the same direction) to solve array/string problems in O(n) time instead of O(n²). Common in sorted array problems and palindrome checks.

[Go deeper](../coding/dsa-patterns/two-pointers/index.md)

**Q154: What is BFS vs DFS?**

BFS explores level by level using a queue — finds shortest path in unweighted graphs. DFS explores as deep as possible using a stack/recursion — useful for topological sort, cycle detection, and path finding.

[Go deeper](../coding/dsa-patterns/graphs/graph-bfs-dfs.md)

**Q155: What is a hash map and when do you use it?**

A data structure that maps keys to values with O(1) average lookup. Use it for counting, deduplication, two-sum type problems, and caching. Trade-off: uses more memory than arrays.

[Go deeper](../coding/dsa-patterns/arrays-and-hashing/hash-map-patterns.md)

**Q156: What is binary search?**

A search algorithm that repeatedly halves the search space by comparing the target to the middle element. O(log n) time. Works on sorted arrays and can be adapted to find boundaries or optimal values.

[Go deeper](../coding/dsa-patterns/binary-search/classic-binary-search.md)

**Q157: What is a window function in SQL?**

A function that performs calculations across a set of rows related to the current row without collapsing them. Examples: ROW_NUMBER, RANK, LAG, LEAD, running totals. Syntax: `OVER (PARTITION BY ... ORDER BY ...)`.

[Go deeper](../coding/sql-for-ml/window-functions.md)

**Q158: How do you implement a BPE tokenizer from scratch?**

Start with character-level tokens. Repeatedly: count all adjacent pairs, merge the most frequent pair into a new token, update the vocabulary. Stop when vocabulary reaches the target size.

[Go deeper](../coding/genai-from-scratch/bpe-tokenizer.md)

---

## Behavioral (10 questions)

**Q159: What is the STAR method?**

A structured approach for answering behavioral questions: Situation (set the context), Task (describe your responsibility), Action (explain what you did), Result (share the outcome with metrics).

[Go deeper](../behavioral/star-method.md)

**Q160: How do you answer "Tell me about a time you failed"?**

Use STAR: pick a real failure, own it without blaming others, explain what you learned, and describe how you applied that learning to succeed later. Show growth mindset and self-awareness.

[Go deeper](../behavioral/common-questions.md)

**Q161: How should ML engineers answer behavioral questions differently?**

Emphasize data-driven decisions, trade-offs between model complexity and business impact, cross-functional collaboration (with product, data eng, infra), and how you measured success beyond accuracy.

[Go deeper](../behavioral/ml-specific-behavioral.md)

**Q162: What are Amazon's Leadership Principles?**

16 principles including Customer Obsession, Ownership, Invent and Simplify, Learn and Be Curious, Hire and Develop the Best. Amazon interviews map each question to one or more principles.

[Go deeper](../behavioral/leadership-principles.md)

**Q163: How do you answer "Why this company?"**

Connect your skills to their mission/products, reference specific technical work they've done (papers, blog posts, products), and explain how your background makes you a strong fit for their challenges.

[Go deeper](../behavioral/common-questions.md)

**Q164: What is the difference between a behavioral and a technical question?**

Behavioral questions assess soft skills, leadership, and cultural fit through past experiences. Technical questions test domain knowledge and problem-solving. ML interviews often blend both — e.g., "Tell me about a time you debugged a model."

[Go deeper](../behavioral/index.md)

**Q165: How do you discuss a project you worked on?**

Structure: problem statement (why it mattered), your role and scope, technical approach and trade-offs, challenges faced, measurable impact (metrics, revenue, user impact), and what you'd do differently.

[Go deeper](../behavioral/common-questions.md)

**Q166: How do you handle disagreements with a teammate?**

Listen to understand their perspective, present data supporting your view, propose a way to test both approaches (A/B test, prototype), and commit fully to the decision once made regardless of outcome.

[Go deeper](../behavioral/common-questions.md)

**Q167: What questions should you ask the interviewer?**

Ask about team structure, current technical challenges, how ML models are deployed and monitored, what success looks like in 6 months, and the team's research-to-production ratio. Shows genuine interest.

[Go deeper](../behavioral/common-questions.md)

**Q168: How do you prepare for company-specific behavioral interviews?**

Research the company's values and recent work, prepare 5-8 stories that map to their core values, practice with the STAR method, and tailor your examples to their domain (e.g., search stories for Google, scale stories for Meta).

[Go deeper](../behavioral/company-specific/google.md)

---

## Connections

This page is a quick-reference index. For deep understanding of any topic, follow the "Go deeper" links to the full pages. Use the [Role-Based Tracks](../study-plans/role-based-tracks.md) to prioritize which sections to study most deeply for your target role.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the purpose of rapid-fire question banks in interview preparation?", "options": ["To memorize exact answers", "To practice giving crisp, accurate 30-60 second explanations across diverse topics, building both breadth and the ability to communicate complex concepts concisely", "Rapid-fire questions are not useful", "They replace deep understanding"], "correct": 1, "explanation": "Rapid-fire banks train two critical skills: (1) breadth - can you give solid answers across 50+ topics (optimization, regularization, architectures, metrics) rather than deep knowledge in just 3-4 areas, and (2) concise communication - can you explain bias-variance tradeoff clearly in 45 seconds, or do you ramble for 5 minutes? Both are tested in interviews. Some companies (Google, Meta) use explicit rapid-fire rounds; others test it implicitly when they ask What is dropout? and expect a 1-minute answer, not a 10-minute lecture. Practice with rapid-fire banks prevents over-explaining and reveals gaps."}, {"question": "How should rapid-fire preparation differ from deep-dive preparation?", "options": ["They are identical", "Rapid-fire focuses on breadth, clear definitions, and concise explanations (30-60 sec) across many topics, while deep-dive focuses on depth, implementations, and trade-offs (5-10 min) on fewer topics", "Only deep-dive matters", "Rapid-fire is only for junior roles"], "correct": 1, "explanation": "Rapid-fire and deep-dive preparation serve different interview formats: (1) rapid-fire preparation means you can define 50 concepts clearly in 30-60 seconds each (What is L1 vs L2 regularization? What is batch normalization? What is the vanishing gradient problem?), testing breadth and communication, (2) deep-dive preparation means you can spend 10 minutes on a topic, explaining theory, deriving equations, discussing trade-offs, and implementing from scratch, testing depth. Senior ML roles require both - you need breadth to handle rapid-fire rounds and depth to handle technical deep dives. Allocate 30% of study time to rapid-fire breadth, 70% to deep-dive depth."}]'></div>

<div class="flashcard-deck" data-deck-id="rapid-fire-questions" data-cards='[{"front": "What is the purpose of rapid-fire question banks in interview prep?", "back": "To practice giving crisp, accurate 30-60 second explanations across diverse topics, building both breadth and concise communication ability."}, {"front": "How should rapid-fire prep differ from deep-dive prep?", "back": "Rapid-fire: breadth, clear definitions, 30-60 sec across many topics. Deep-dive: depth, implementations, trade-offs, 5-10 min on fewer topics. Allocate 30% to rapid-fire, 70% to deep-dive."}, {"front": "Why is concise explanation practice important for interviews?", "back": "Interviewers often ask Define concept and expect a 1-minute answer. Rambling for 5 minutes signals weak understanding. Rapid-fire banks prevent over-explaining."}, {"front": "What is the goal of rapid-fire practice?", "back": "Build the ability to answer What is X? for 50+ topics in under 60 seconds each - covering optimization, regularization, architectures, and metrics."}, {"front": "How do rapid-fire questions reveal preparation gaps?", "back": "If you cannot write a clear 2-sentence definition or confuse related concepts (precision vs recall), you have found a gap needing deeper study."}, {"front": "What is the recommended rapid-fire study technique?", "back": "Use spaced repetition: review definitions daily, track which you stumble on, and focus extra time on weak concepts. Record yourself to check clarity and brevity."}]'></div>
