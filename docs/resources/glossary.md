---
title: "Glossary"
tags:
  - reference
  - glossary
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Glossary

Alphabetically sorted glossary of key terms used across the EpochZero site, with links to the relevant pages for deeper reading.

## A

**Accuracy** — The fraction of correct predictions out of all predictions. Not always the best metric for imbalanced datasets. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Activation Function** — A non-linear function applied to a neuron's output (ReLU, sigmoid, tanh). Enables neural networks to learn non-linear patterns. See [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md).

**Adam Optimizer** — An adaptive learning rate optimizer that combines momentum with per-parameter learning rate adjustment. See [Adam and Beyond](../deep-learning/optimization/adam-and-beyond.md).

**A/B Testing** — A statistical method for comparing two variants by randomly assigning users and measuring outcomes. See [A/B Testing](../ml-system-design/model-serving/ab-testing.md).

**ANN (Approximate Nearest Neighbor)** — Algorithms that find similar vectors in sub-linear time by trading exactness for speed. See [Vector Database Comparison](../ml-system-design/comparisons/vector-db-comparison.md).

**Attention Mechanism** — A mechanism that computes weighted sums of values based on query-key similarity, enabling models to focus on relevant parts of the input. See [Attention Mechanisms](../deep-learning/architectures/attention-mechanisms.md).

**Autoencoder** — A neural network trained to reconstruct its input through a bottleneck, learning compressed representations. See [Autoencoders & VAEs](../deep-learning/architectures/autoencoders-vaes.md).

## B

**Backpropagation** — The algorithm for computing gradients in neural networks by applying the chain rule from output to input. See [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md).

**Batch Normalization** — Normalizing layer inputs across the batch to stabilize training and allow higher learning rates. See [Batch Normalization](../deep-learning/optimization/batch-normalization.md).

**Batch Size** — The number of training examples processed before updating model weights. Larger batches give more stable gradients but require more memory. See [SGD Variants](../deep-learning/optimization/sgd-variants.md).

**Bayesian Inference** — Updating beliefs about parameters using Bayes' theorem: posterior ∝ likelihood × prior. See [Bayesian Inference](../math-foundations/probability-statistics/bayesian-inference.md).

**Bias-Variance Tradeoff** — The fundamental tension between model complexity (variance) and simplicity (bias). See [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md).

**BLEU Score** — A metric for evaluating machine translation quality by comparing n-gram overlap with reference translations. See [BLEU & ROUGE](../nlp/evaluation/bleu-rouge.md).

**BPE (Byte Pair Encoding)** — A subword tokenization method that iteratively merges the most frequent character pairs. See [BPE Tokenizer](../coding/genai-from-scratch/bpe-tokenizer.md).

## C

**Calibration** — When a model's predicted probabilities match actual outcomes. A well-calibrated model that predicts 70% confidence is correct70% of the time. See [Calibration](../ml-fundamentals/evaluation-metrics/calibration.md).

**Categorical Cross-Entropy** — The loss function for multi-class classification: $L = -\sum y_i \log(\hat{y}_i)$. See [Loss Functions](../deep-learning/neural-network-basics/loss-functions.md).

**CNN (Convolutional Neural Network)** — A neural network using convolutional layers to detect spatial patterns in images and sequences. See [CNNs](../deep-learning/architectures/cnns.md).

**Confusion Matrix** — A table showing true/false positives/negatives, the basis for classification metrics. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Contrastive Learning** — A self-supervised approach that learns representations by pulling similar pairs together and pushing dissimilar pairs apart. See [Self-Supervised Learning](../deep-learning/training-practices/self-supervised-learning.md).

**Cross-Validation** — A technique for estimating model performance by splitting data into k folds and rotating train/validation sets. See [Cross-Validation](../ml-fundamentals/cross-validation.md).

**CUPED** — A variance reduction technique using pre-experiment data as a covariate to detect smaller effects. See [ML Experimentation Deep Dive](../ml-system-design/framework/ml-experimentation-deep-dive.md).

## D

**Data Augmentation** — Artificially increasing training data by applying transformations (rotation, cropping, synonym replacement). See [Data Augmentation](../deep-learning/training-practices/data-augmentation.md).

**Decision Tree** — A model that makes predictions by recursively splitting data on feature thresholds. See [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md).

**Demographic Parity** — A fairness metric requiring equal positive prediction rates across groups. See [ML Fairness and Bias](../ml-fundamentals/fairness-and-bias.md).

**Diffusion Model** — A generative model that learns to reverse a gradual noise-addition process. See [Diffusion Models](../genai/multimodal/diffusion-models.md).

**DPO (Direct Preference Optimization)** — An alignment method that directly optimizes for human preferences without training a reward model. See [RLHF/DPO](../nlp/fine-tuning/rlhf-dpo.md).

**Dropout** — A regularization technique that randomly zeros neurons during training to prevent co-adaptation. See [Dropout Regularization](../deep-learning/training-practices/dropout-regularization.md).

## E

**Embedding** — A dense vector representation of discrete data (words, users, items) in continuous space. See [Embeddings](../nlp/text-preprocessing/embeddings.md).

**Epoch** — One complete pass through the entire training dataset.

**Equalized Odds** — A fairness metric requiring equal TPR and FPR across groups. See [ML Fairness and Bias](../ml-fundamentals/fairness-and-bias.md).

**Evaluation Metrics** — Measures of model performance (accuracy, precision, recall, F1, AUC). See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

## F

**F1 Score** — The harmonic mean of precision and recall: $F1 = 2 \cdot \frac{precision \cdot recall}{precision + recall}$. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Feature Engineering** — The process of creating informative features from raw data. See [Feature Selection](../ml-fundamentals/feature-engineering/feature-selection.md).

**Feature Store** — A system for storing, serving, and managing features consistently across training and serving. See [Feature Store Comparison](../ml-system-design/comparisons/feature-store-comparison.md).

**Fine-Tuning** — Adapting a pre-trained model to a specific task by continuing training on domain-specific data. See [Full Fine-Tuning](../nlp/fine-tuning/full-fine-tuning.md).

**FPR (False Positive Rate)** — The fraction of negative examples incorrectly classified as positive. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

## G

**GAN (Generative Adversarial Network)** — A framework with two networks (generator and discriminator) trained adversarially. See [GANs](../deep-learning/architectures/gans.md).

**GAT (Graph Attention Network)** — A GNN that uses attention coefficients over neighbors. See [Graph Neural Networks](../deep-learning/architectures/graph-neural-networks.md).

**GCN (Graph Convolutional Network)** — A GNN that aggregates neighbor features using the graph Laplacian. See [Graph Neural Networks](../deep-learning/architectures/graph-neural-networks.md).

**Gini Impurity** — A measure of node purity in decision trees: $G = 1 - \sum p_i^2$. See [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md).

**GNN (Graph Neural Network)** — A neural network that operates on graph-structured data through message passing. See [Graph Neural Networks](../deep-learning/architectures/graph-neural-networks.md).

**Gradient Boosting** — An ensemble method that sequentially adds weak learners to correct residual errors. See [Gradient Boosting](../ml-fundamentals/supervised-learning/gradient-boosting.md).

**Gradient Descent** — An optimization algorithm that iteratively moves parameters in the direction of steepest loss decrease. See [SGD Variants](../deep-learning/optimization/sgd-variants.md).

**GPT (Generative Pre-trained Transformer)** — An autoregressive language model architecture. See [GPT Family](../nlp/language-models/gpt-family.md).

**Guardrail Metric** — A metric that must not degrade during experiments. See [ML Experimentation Deep Dive](../ml-system-design/framework/ml-experimentation-deep-dive.md).

## H

**HNSW (Hierarchical Navigable Small World)** — An ANN algorithm using a hierarchical graph for fast similarity search. See [Vector Database Comparison](../ml-system-design/comparisons/vector-db-comparison.md).

**Hypothesis Testing** — A statistical framework for deciding whether observed data supports or contradicts a hypothesis. See [Hypothesis Testing](../math-foundations/probability-statistics/hypothesis-testing.md).

## I

**Impossibility Theorem** — The proof that calibration, equal FPR, and equal FNR cannot be satisfied simultaneously when base rates differ. See [ML Fairness and Bias](../ml-fundamentals/fairness-and-bias.md).

**Inference** — Using a trained model to make predictions on new data.

**Information Gain** — The reduction in entropy achieved by splitting on a feature. Used in decision tree construction. See [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md).

## K

**K-Means** — A clustering algorithm that partitions data into k clusters by iteratively assigning points to the nearest centroid. See [Clustering](../ml-fundamentals/unsupervised-learning/clustering.md).

**KV-Cache** — Stored key and value tensors from previous tokens in autoregressive generation, avoiding recomputation. See [KV-Cache](../genai/llm-internals/kv-cache.md).

**KL Divergence** — A measure of how one probability distribution differs from another: $D_{KL}(P||Q) = \sum P(x) \log \frac{P(x)}{Q(x)}$. See [Entropy & KL Divergence](../math-foundations/information-theory/entropy-kl-divergence.md).

## L

**L1 Regularization (Lasso)** — Adding $\lambda \sum |w_i|$ to the loss, encouraging sparsity. See [Regularization](../ml-fundamentals/regularization.md).

**L2 Regularization (Ridge)** — Adding $\lambda \sum w_i^2$ to the loss, encouraging small weights. See [Regularization](../ml-fundamentals/regularization.md).

**Label** — The target variable in supervised learning.

**Learning Rate** — The step size in gradient descent. Too high: overshooting. Too low: slow convergence. See [Learning Rate Schedules](../deep-learning/optimization/learning-rate-schedules.md).

**Linear Regression** — A model predicting continuous values as a linear combination of features. See [Linear Regression](../ml-fundamentals/supervised-learning/linear-regression.md).

**LoRA (Low-Rank Adaptation)** — A parameter-efficient fine-tuning method that adds low-rank matrices to frozen weights. See [LoRA/PEFT](../nlp/fine-tuning/lora-peft.md).

**Logistic Regression** — A model predicting binary outcomes using the sigmoid function. See [Logistic Regression](../ml-fundamentals/supervised-learning/logistic-regression.md).

**Log Loss** — The loss function for binary classification: $L = -[y \log(\hat{y}) + (1-y) \log(1-\hat{y})]$. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**LSTM (Long Short-Term Memory)** — An RNN variant with gating mechanisms to capture long-range dependencies. See [RNNs/LSTMs/GRUs](../deep-learning/architectures/rnns-lstms-grus.md).

## M

**MAP (Maximum A Posteriori)** — Estimating parameters by maximizing the posterior distribution (likelihood × prior). See [Estimation Theory](../math-foundations/probability-statistics/estimation-theory.md).

**MCP (Model Context Protocol)** — A protocol for standardizing how LLMs interact with external tools and data sources. See [MCP Deep Dive](../genai/agentic-systems/mcp-deep-dive.md).

**Mixture of Experts (MoE)** — An architecture where only a subset of parameters (experts) is activated for each input, enabling larger models with constant compute. See [Mixture of Experts](../genai/llm-internals/mixture-of-experts.md).

**MLE (Maximum Likelihood Estimation)** — Estimating parameters by maximizing the likelihood of observed data. See [Estimation Theory](../math-foundations/probability-statistics/estimation-theory.md).

**MLP (Multi-Layer Perceptron)** — A feedforward neural network with one or more hidden layers. See [Perceptrons & MLPs](../deep-learning/neural-network-basics/perceptrons-mlps.md).

**MSE (Mean Squared Error)** — The average squared difference between predictions and targets: $MSE = \frac{1}{n}\sum(y_i - \hat{y}_i)^2$. See [Regression Metrics](../ml-fundamentals/evaluation-metrics/regression-metrics.md).

**Multi-Armed Bandit** — An exploration-exploitation problem where you must choose between options with unknown rewards. See [ML Experimentation Deep Dive](../ml-system-design/framework/ml-experimentation-deep-dive.md).

## N

**NDCG (Normalized Discounted Cumulative Gain)** — A ranking metric that rewards relevant items appearing higher in the list. See [Ranking Metrics](../ml-fundamentals/evaluation-metrics/ranking-metrics.md).

**NLP (Natural Language Processing)** — The field of making computers understand and generate human language.

**Normal Distribution** — A continuous probability distribution defined by mean $\mu$ and variance $\sigma^2$: $f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}$. See [Distributions](../math-foundations/probability-statistics/distributions.md).

## O

**Overfitting** — When a model performs well on training data but poorly on unseen data. See [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md).

## P

**PagedAttention** — A memory management technique for LLM inference that allocates KV-cache in non-contiguous pages. See [Serving Frameworks Comparison](../ml-system-design/comparisons/serving-frameworks-comparison.md).

**Parameters vs. Hyperparameters** — Parameters are learned from data (weights, biases). Hyperparameters are set before training (learning rate, depth). See [Hyperparameter Tuning](../ml-fundamentals/hyperparameter-tuning.md).

**PCA (Principal Component Analysis)** — A dimensionality reduction technique that finds directions of maximum variance. See [Dimensionality Reduction](../ml-fundamentals/unsupervised-learning/dimensionality-reduction.md).

**Positional Encoding** — A method for injecting sequence position information into transformer models. See [Positional Encodings](../genai/llm-internals/positional-encodings.md).

**Precision** — The fraction of positive predictions that are correct: $Precision = \frac{TP}{TP + FP}$. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Precision vs. Recall** — Precision measures correctness of positive predictions; recall measures coverage of actual positives. They trade off against each other. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Prompt Engineering** — The practice of designing inputs to LLMs to elicit desired outputs. See [Prompting Techniques](../genai/prompt-engineering/prompting-techniques.md).

## Q

**Quantization** — Reducing model precision (FP32 → INT8/INT4) to decrease memory and increase speed. See [Quantization](../genai/inference-optimization/quantization.md).

## R

**RAG (Retrieval-Augmented Generation)** — A pattern where LLMs retrieve relevant documents before generating answers. See [RAG Fundamentals](../genai/rag/rag-fundamentals.md).

**Random Forest** — An ensemble of decision trees trained on random subsets of data and features. See [Decision Trees & Random Forests](../ml-fundamentals/supervised-learning/decision-trees-random-forests.md).

**Recall** — The fraction of actual positives correctly identified: $Recall = \frac{TP}{TP + FN}$. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Regularization** — Techniques to prevent overfitting by constraining model complexity. See [Regularization](../ml-fundamentals/regularization.md).

**Reinforcement Learning** — Training agents to maximize cumulative reward through environment interaction. See [RL Fundamentals](../deep-learning/reinforcement-learning/rl-fundamentals.md).

**ReLU (Rectified Linear Unit)** — An activation function: $f(x) = \max(0, x)$. See [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md).

**RLHF (Reinforcement Learning from Human Feedback)** — Training LLMs using human preferences to align outputs with human values. See [RLHF/DPO](../nlp/fine-tuning/rlhf-dpo.md).

**RNN (Recurrent Neural Network)** — A neural network with recurrent connections for processing sequences. See [RNNs/LSTMs/GRUs](../deep-learning/architectures/rnns-lstms-grus.md).

**ROC-AUC** — The area under the ROC curve, measuring a model's ability to distinguish classes. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

## S

**Scaling Laws** — Empirical relationships between model size, data, compute, and performance. See [Scaling Laws](../nlp/language-models/scaling-laws.md).

**SGD (Stochastic Gradient Descent)** — Gradient descent using random mini-batches for noisy but efficient updates. See [SGD Variants](../deep-learning/optimization/sgd-variants.md).

**Sigmoid** — A function mapping values to (0,1): $\sigma(x) = \frac{1}{1+e^{-x}}$. Used in binary classification. See [Activation Functions](../deep-learning/neural-network-basics/activation-functions.md).

**Skip Connection** — A shortcut connection that adds the input of a layer directly to its output, enabling deeper networks. See [Transformers](../deep-learning/architectures/transformers.md).

**Softmax** — A function converting logits to probabilities: $\text{softmax}(x_i) = \frac{e^{x_i}}{\sum e^{x_j}}$. See [Loss Functions](../deep-learning/neural-network-basics/loss-functions.md).

**SVD (Singular Value Decomposition)** — A matrix factorization: $A = U\Sigma V^T$. Used in dimensionality reduction and recommendations. See [SVD](../math-foundations/linear-algebra/svd.md).

**SVM (Support Vector Machine)** — A model that finds the maximum-margin hyperplane separating classes. See [SVMs](../ml-fundamentals/supervised-learning/svms.md).

**STAR Method** — A structured approach for behavioral interviews: Situation, Task, Action, Result. See [STAR Method](../behavioral/star-method.md).

## T

**Tensor** — A multi-dimensional array. Scalars are0D, vectors are1D, matrices are2D, and tensors are nD.

**Tokenization** — Converting text into tokens (words, subwords, or characters) for model input. See [Tokenization](../nlp/text-preprocessing/tokenization.md).

**TPR (True Positive Rate)** — Same as recall: $\frac{TP}{TP + FN}$. See [Classification Metrics](../ml-fundamentals/evaluation-metrics/classification-metrics.md).

**Training-Serving Skew** — When features are computed differently in training vs. serving, causing model degradation. See [Data Engineering for ML](../ml-system-design/infrastructure/data-engineering-for-ml.md).

**Transfer Learning** — Using a model pre-trained on one task as a starting point for another task. See [Transfer Learning](../deep-learning/training-practices/transfer-learning.md).

**Transformer** — An architecture using self-attention to process sequences in parallel. See [Transformers](../deep-learning/architectures/transformers.md).

## U

**Underfitting** — When a model is too simple to capture the underlying pattern. See [Bias-Variance Tradeoff](../ml-fundamentals/bias-variance-tradeoff.md).

## V

**VAE (Variational Autoencoder)** — A generative model that learns a latent distribution, enabling sampling and interpolation. See [Autoencoders & VAEs](../deep-learning/architectures/autoencoders-vaes.md).

**Vanishing Gradient** — When gradients become very small in deep networks, preventing learning in early layers. See [Backpropagation](../deep-learning/neural-network-basics/backpropagation.md).

**Vector Database** — A database optimized for storing and searching high-dimensional embeddings. See [Vector Database Comparison](../ml-system-design/comparisons/vector-db-comparison.md).

## W

**Weight Initialization** — The starting values for model weights. Poor initialization can prevent training. See [Weight Initialization](../deep-learning/neural-network-basics/weight-initialization.md).

## X

**XGBoost** — An optimized gradient boosting library known for speed and accuracy. See [Gradient Boosting Internals](../ml-fundamentals/supervised-learning/gradient-boosting-internals.md).
