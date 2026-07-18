---
title: Model Selection & Training
tags:
  - ml-system-design
  - framework
  - model-training
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Model Selection & Training

Step 5 of the ML system design framework. Choosing the right model architecture, training strategy, and baselines for your problem. The goal is not to pick the most powerful model — it's to pick the model that best fits your data regime, latency budget, interpretability needs, and team capacity.

???+ eli5 "🧸 Explain Like I'm 5"
    Picking a model is like picking a vehicle for a trip: a sports car isn't better than a truck if you're hauling gravel. A large neural network might give you the best accuracy but takes days to train and 50ms to run — too slow for a real-time feed. A simple gradient boosted tree runs in 1ms, is easy to debug, and often performs nearly as well. Start with the simplest model that meets the constraints and only go bigger if you need to.

---

## The Model Selection Spectrum

ML models exist on a continuum from simple and interpretable to complex and powerful. The right choice depends on your constraints.

```mermaid
flowchart LR
    A["Rules & Heuristics"] --> B["Linear Models\n(LR, SVM)"]
    B --> C["Tree Ensembles\n(XGBoost, LightGBM)"]
    C --> D["Deep Learning\n(MLP, CNN, Transformer)"]
    D --> E["LLMs\n(GPT, Llama, Gemini)"]

    style A fill:#6C757D,color:#fff
    style B fill:#4A90D9,color:#fff
    style C fill:#50B86C,color:#fff
    style D fill:#E8A838,color:#fff
    style E fill:#D9534F,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Tier | Models | Strengths | Weaknesses | When to Use |
|---|---|---|---|---|
| **Rules** | Business logic, regex, thresholds | Fully interpretable, zero latency, no data needed | Brittle, can't learn patterns | Cold start, safety filters, baseline |
| **Linear** | Logistic regression, linear SVM | Fast, interpretable, well-understood theory | Can't capture non-linear interactions | High-dimensional sparse data (text, clicks), regulatory constraints |
| **Tree Ensembles** | XGBoost, LightGBM, CatBoost | Strong on tabular data, handles missing values, feature importance | Limited to structured data, no representation learning | Tabular/structured data, Kaggle-style problems, strong baseline |
| **Deep Learning** | MLP, CNN, RNN, Transformer | Learns representations, handles unstructured data (text, image, audio) | Data hungry, harder to debug, GPU cost | Large-scale data, unstructured inputs, complex patterns |
| **LLMs** | GPT-4, Llama, Gemini, Claude | Few-shot capability, handles open-ended tasks, strong on language | Expensive inference, latency, hallucination risk | Generative tasks, NLU with limited labels, reasoning |

### The Progression in Practice

Most production systems evolve through these tiers over time:

1. **Start with rules.** A hand-tuned scoring function ships in days and gives you a baseline.
2. **Add a linear model.** Logistic regression on top of hand-crafted features often beats complex rules.
3. **Move to tree ensembles.** Gradient-boosted trees dominate tabular data and are the strongest baseline for structured problems.
4. **Graduate to deep learning.** When you have large-scale data and unstructured inputs (text, images, embeddings), neural models unlock new performance.
5. **Consider LLMs.** When the task requires reasoning, generation, or few-shot generalization, and you can tolerate the cost/latency.

**Key insight — Performance vs. Cost:** Always have a baseline. A tree ensemble that's 90% of the performance of a deep learning model at 10% of the cost might be the right engineering decision.

---

## Decision Tree: Picking the Right Model

```mermaid
flowchart TD
    START["What is your data type?"] --> TAB["Tabular / Structured"]
    START --> UN["Unstructured (text, image, audio)"]
    START --> SEQ["Sequential / Temporal"]

    TAB --> TABSIZE{"Data size?"}
    TABSIZE -->|"< 10K rows"| LR["Linear / Logistic Regression"]
    TABSIZE -->|"10K – 10M"| GBDT["Tree Ensemble\n(XGBoost / LightGBM)"]
    TABSIZE -->|"> 10M + rich features"| DL_TAB["Deep MLP or\nEmbedding + GBDT"]

    UN --> LAT{"Latency budget?"}
    LAT -->|"< 50ms"| SMALL["Distilled / Quantized\nsmall model"]
    LAT -->|"50ms – 500ms"| MED["Standard DL\n(CNN / Transformer)"]
    LAT -->|"> 500ms or batch"| LARGE["Large model / LLM"]

    SEQ --> ARCH{"Architecture fit?"}
    ARCH -->|"Short sequences"| TRF["Transformer (encoder)"]
    ARCH -->|"Long sequences"| LSTM["State-space models\n(Mamba) / Long-context TRF"]
    ARCH -->|"Real-time streaming"| RNN["RNN / Online model"]

    style START fill:#4A90D9,color:#fff
    style GBDT fill:#50B86C,color:#fff
    style MED fill:#E8A838,color:#fff
    style LARGE fill:#D9534F,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Key Decision Factors

| Factor | Favors Simpler Models | Favors Complex Models |
|---|---|---|
| **Data volume** | < 100K labels | > 1M labels |
| **Latency requirement** | < 10ms (real-time) | > 100ms (batch OK) |
| **Interpretability** | Regulatory, debugging | Black-box acceptable |
| **Data type** | Structured/tabular | Unstructured (text, image) |
| **Team maturity** | Small team, fast iteration | Dedicated ML infra team |
| **Compute budget** | CPU-only, limited GPU | GPU cluster available |

---

## Model Architecture by Domain

Different ML domains have converged on specific architectural patterns. Knowing these is essential for interviews.

### Recommendation & Search

**Two-Tower Model (Retrieval)**

```mermaid
flowchart LR
    subgraph User Tower
        U["User Features"] --> UE["User Embedding"]
    end
    subgraph Item Tower
        I["Item Features"] --> IE["Item Embedding"]
    end
    UE --> DOT["Dot Product / ANN\n(Cosine Similarity)"]
    IE --> DOT
    DOT --> TOPK["Top-K Candidates"]

    style U fill:#4A90D9,color:#fff
    style I fill:#4A90D9,color:#fff
    style DOT fill:#E8A838,color:#fff
    style TOPK fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

- User and item are encoded independently into embeddings.
- Dot product enables fast approximate nearest neighbor (ANN) retrieval.
- This approach fits the **retrieval** stage — it scales to millions of items.

**Cross-Network / Deep & Wide (Ranking)**

- Deep side: neural network for high-dimensional sparse features.
- Wide side: cross features for memorization of co-occurrences.
- This architecture powers the **ranking** stage, where you score hundreds of candidates with full feature interaction.

### NLP

| Task | Architecture | Notes |
|---|---|---|
| Text classification | Fine-tuned BERT / DistilBERT | Encoder-only, good for understanding tasks |
| Text generation | GPT / Llama (decoder-only) | Autoregressive, good for open-ended generation |
| Translation / Summarization | Encoder-decoder (T5, BART) | Sequence-to-sequence tasks |
| Embedding / Retrieval | Bi-encoder (Sentence-BERT) | Two-tower for semantic search |
| Reranking | Cross-encoder | Slower but more accurate than bi-encoder |

### Computer Vision

| Task | Architecture | Notes |
|---|---|---|
| Image classification | ResNet, EfficientNet, ViT | CNN for inductive bias, ViT for scale |
| Object detection | YOLO, DETR, Faster R-CNN | Real-time (YOLO) vs accuracy (DETR) |
| Segmentation | U-Net, Mask R-CNN | Pixel-level classification |
| Generative | Diffusion models, GANs | Image generation, inpainting |

---

## Multi-Stage Systems

Most production ML systems are not a single model — they're a **pipeline of stages**, each optimized for a different trade-off. Think of it like a hiring funnel: retrieval is the résumé screen (fast and broad), pre-ranking is the phone screen (light check), ranking is the on-site interview (thorough and expensive).

```mermaid
flowchart LR
    C["Candidate Pool\n(millions)"] --> R["Retrieval\n(~1000)\nTwo-Tower / ANN"]
    R --> P["Pre-Ranking\n(~500)\nLight model"]
    P --> RK["Ranking\n(~100)\nFull model"]
    RK --> RR["Re-Ranking\n(~50)\nDiversity / Business rules"]
    RR --> PP["Post-Processing\n(Filters, dedup, safety)"]
    PP --> OUT["Final Results\n(~10)"]

    style C fill:#6C757D,color:#fff
    style R fill:#4A90D9,color:#fff
    style P fill:#4A90D9,color:#fff
    style RK fill:#E8A838,color:#fff
    style RR fill:#D9534F,color:#fff
    style PP fill:#D9534F,color:#fff
    style OUT fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Stage | Model | Latency Budget | Purpose |
|---|---|---|---|
| **Retrieval** | Two-tower, ANN, collaborative filtering | < 10ms | Narrow millions to ~1000 |
| **Pre-Ranking** | Lightweight MLP or distilled model | < 5ms | Further narrow to ~500 (optional) |
| **Ranking** | Full deep model (DeepFM, DCN, Transformer) | < 50ms | Score with full features |
| **Re-Ranking** | Business logic, diversity, fairness | < 10ms | Inject business objectives |
| **Post-Processing** | Rules, safety filters, dedup | < 5ms | Final quality checks |

**Interview tip:** Always discuss the full pipeline, not just the ranking model. Showing awareness of system-level design is what separates strong candidates.

---

## Training at Scale

### Distributed Training Strategies

| Strategy | How It Works | Best For |
|---|---|---|
| **Data parallelism** | Each GPU has full model, different data shard | Large datasets, most common approach |
| **Model parallelism** | Model split across GPUs | Models too large for one GPU |
| **Pipeline parallelism** | Layers distributed across GPUs with micro-batches | Very deep models |
| **Hybrid** | Combination of above | LLM training (FSDP, DeepSpeed) |

### Loss Functions by Problem Type

| Problem Type | Loss Function | Why |
|---|---|---|
| Binary classification | Binary cross-entropy | Standard for probability outputs |
| Multi-class | Categorical cross-entropy | Softmax over classes |
| Ranking | Pairwise (BPR, margin) or Listwise (LambdaRank) | Optimizes relative ordering |
| Regression | MSE, Huber loss | MSE sensitive to outliers, Huber robust |
| Imbalanced data | Focal loss, weighted cross-entropy | Down-weights easy examples |

### Baseline Importance

**Always start with a baseline.** This is non-negotiable in interviews.

| Baseline | Complexity | Typical Performance |
|---|---|---|
| Random / popularity | Trivial | Floor — any model should beat this |
| Logistic regression | Low | Strong for sparse, high-dimensional data |
| XGBoost / LightGBM | Medium | Dominates tabular data, hard to beat |
| Fine-tuned BERT / ResNet | High | Strong for NLP / CV respectively |
| Large foundation model | Very high | Best zero/few-shot, but expensive |

The baseline tells you how much room there is to improve. **Trade-off — Accuracy vs. Infrastructure Cost:** If XGBoost is at 0.85 AUC (Area Under the Curve) and your deep model is at 0.86, the 0.01 gain may not justify 10x the infrastructure cost.

---

## Transfer Learning & Pre-trained Models

Transfer learning lets you leverage models trained on large datasets and adapt them to your task.

### When to Use Transfer Learning

| Scenario | Approach | Example |
|---|---|---|
| Limited labeled data | Freeze pre-trained layers, fine-tune head | Image classification with 1K labels |
| Domain shift | Fine-tune all layers with small learning rate | Medical imaging from ImageNet |
| NLP tasks | Fine-tune BERT / RoBERTa | Sentiment analysis, NER |
| Generative tasks | Prompt engineering or LoRA / QLoRA | Chatbots, summarization |

### Fine-Tuning vs Prompting vs Pre-training

| Approach | Data Needed | Cost | Customization | When |
|---|---|---|---|---|
| **Prompt engineering** | None (few-shot) | Low | Low | Prototyping, simple tasks |
| **Fine-tuning (LoRA/QLoRA)** | 1K–100K examples | Medium | Medium | Task-specific performance |
| **Full fine-tuning** | 100K+ examples | High | High | Domain-specific models |
| **Pre-training from scratch** | Billions of tokens | Very high | Very high | Unique domain (medical, legal) |

---

## Multi-Task Learning

Multi-task learning (MTL) trains a single model on multiple related tasks simultaneously, sharing representations.

```mermaid
flowchart TD
    INPUT["Shared Input Features"] --> SHARED["Shared Layers\n(Bottom Tower)"]
    SHARED --> T1["Task 1 Head\n(e.g., CTR Prediction)"]
    SHARED --> T2["Task 2 Head\n(e.g., Conversion)"]
    SHARED --> T3["Task 3 Head\n(e.g., Engagement Duration)"]

    style INPUT fill:#4A90D9,color:#fff
    style SHARED fill:#E8A838,color:#fff
    style T1 fill:#50B86C,color:#fff
    style T2 fill:#50B86C,color:#fff
    style T3 fill:#50B86C,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Benefits:** Shared representations improve data efficiency, reduce model count, and enable knowledge transfer between tasks.

**Challenges:** Task conflicts (gradient interference), negative transfer, balancing loss weights.

**Common architectures:** Shared-bottom, MMoE (Multi-gate Mixture of Experts), PLE (Progressive Layered Extraction).

---

## GenAI Model Selection

The rise of LLMs and generative AI introduces a new decision axis: **when to use a foundation model vs a custom model.**

### The GenAI Decision Matrix

| Decision | Use Foundation Model | Custom Model |
|---|---|---|
| **Data** | Limited labels, broad capability needed | Large labeled dataset for specific task |
| **Latency** | Batch or seconds OK | Sub-100ms required |
| **Cost** | Budget for API calls / large GPU | Cost-constrained, need efficiency |
| **Accuracy** | "Good enough" acceptable | State-of-the-art needed on specific metric |
| **Customization** | Prompt engineering sufficient | Need domain-specific behavior |

### Prompt vs Fine-tune vs Pre-train

```mermaid
flowchart TD
    START["Need custom model behavior?"] --> Q1{"How much labeled data?"}
    Q1 -->|"None"| PROMPT["Prompt Engineering\n+ Few-shot examples"]
    Q1 -->|"1K – 100K"| Q2{"Latency constraint?"}
    Q2 -->|"Flexible"| FULL_FT["Full Fine-tuning"]
    Q2 -->|"Tight"| LORA["LoRA / QLoRA\n(Parameter-efficient)"]
    Q1 -->|"> 100M tokens + unique domain"| PRETRAIN["Pre-train\nfrom Scratch"]

    style START fill:#4A90D9,color:#fff
    style PROMPT fill:#50B86C,color:#fff
    style LORA fill:#E8A838,color:#fff
    style FULL_FT fill:#E8A838,color:#fff
    style PRETRAIN fill:#D9534F,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Model Routing

In production GenAI systems, **model routing** sends queries to different models based on complexity:

- Simple queries → small, fast, cheap model (e.g., Llama 8B)
- Complex queries → large, capable model (e.g., GPT-4, Claude Opus)
- Routing logic: rule-based (keyword, length), classifier-based (trained router), cascading (try small, escalate if uncertain)

This optimizes cost and latency while maintaining quality.

---

## Interview Angle

### What Interviewers Look For

1. **Baseline instinct.** Do you start simple and justify complexity? "I'd begin with XGBoost as a baseline, then explore a two-tower model if we need embedding-based retrieval."

2. **Architecture justification.** Can you explain *why* a particular model fits, not just *what* it is? "Two-tower is appropriate here because we need sub-10ms retrieval over millions of items, and dot-product similarity enables ANN indexing."

3. **Trade-off awareness.** Do you discuss the cost of your choice? "A Transformer encoder would give us the best accuracy, but at 200ms p99 latency, it may exceed our budget. A distilled model or feature-cross approach might be more practical."

4. **System-level thinking.** Do you see the model as one piece of a larger system? "The ranking model is important, but the retrieval stage determines what candidates it even sees — garbage in, garbage out."

5. **GenAI judgment.** Do you know when LLMs are appropriate vs overkill? "We could use GPT-4 for this classification task, but with 500K labeled examples, a fine-tuned DistilBERT would be faster, cheaper, and likely more accurate."

### Common Questions

- "How would you choose between a tree ensemble and a neural model for this problem?"
- "Walk me through the model architecture for a recommendation system."
- "How would you handle the cold-start problem for new users?"
- "When would you fine-tune an LLM vs train a custom model from scratch?"
- "How do you decide the number of stages in a retrieval pipeline?"

### Red Flags to Avoid

- Jumping straight to deep learning without discussing simpler alternatives.
- Naming an architecture without explaining why it fits the problem.
- Ignoring the retrieval/ranking distinction in recommendation or search.
- Treating the model as the entire system — it's one component.
- Not knowing the trade-offs of your chosen model (latency, cost, data needs).

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is it important to always start with a baseline model before proposing complex architectures?", "options": ["Interviewers expect you to mention logistic regression in every answer", "Simple models always outperform complex models in production", "The baseline reveals how much room for improvement exists and whether complexity is justified", "Baselines are required by ML frameworks before training deep learning models"], "correct": 2, "explanation": "A baseline tells you how much room there is to improve. If XGBoost achieves 0.85 AUC and your deep model achieves 0.86, the 0.01 gain may not justify 10x the infrastructure cost. Starting simple and justifying complexity demonstrates engineering maturity."}, {"question": "In a multi-stage recommendation system, what is the primary purpose of the retrieval stage?", "options": ["To rank all candidate items by predicted relevance score", "To narrow millions of items down to approximately 1000 candidates using fast approximate methods", "To apply business rules and diversity constraints to the final results", "To compute deep feature interactions between users and items"], "correct": 1, "explanation": "The retrieval stage uses fast methods like two-tower models with dot-product similarity and approximate nearest neighbor (ANN) indexing to narrow millions of items to roughly 1000 candidates. It operates under a strict latency budget of less than 10ms and prioritizes recall over precision."}, {"question": "What is the key advantage of the two-tower model architecture for the retrieval stage?", "options": ["It captures deep feature interactions between every user-item pair", "It eliminates the need for any ranking model downstream", "It requires no training data and works with zero-shot inference", "It enables fast approximate nearest neighbor retrieval via dot-product similarity"], "correct": 3, "explanation": "The two-tower model encodes users and items independently into embeddings. Because the score is a dot product between these embeddings, you can use efficient approximate nearest neighbor (ANN) indexing to search millions of items in under 10ms, making it ideal for the retrieval stage."}, {"question": "When should you choose LoRA/QLoRA fine-tuning over full fine-tuning of an LLM?", "options": ["When you have no labeled data at all", "When you have 1K to 100K examples and face tight latency or compute constraints", "When you have over 100M tokens from a unique domain like medical or legal", "When prompt engineering already produces perfect results"], "correct": 1, "explanation": "LoRA and QLoRA are parameter-efficient fine-tuning methods that update only a small subset of model weights. They are appropriate when you have moderate labeled data (1K to 100K examples) and need task-specific performance improvement without the compute cost and latency of full fine-tuning."}, {"question": "In multi-task learning, what is the main challenge when training a single model on multiple related tasks?", "options": ["Task conflicts from gradient interference can cause negative transfer between tasks", "The model cannot share any layers between tasks", "Multi-task learning always requires more labeled data than training separate models", "Each task requires its own independent GPU cluster"], "correct": 0, "explanation": "The primary challenge in multi-task learning is task conflicts where gradients from different tasks interfere with each other, potentially causing negative transfer. Architectures like MMoE (Multi-gate Mixture of Experts) and PLE (Progressive Layered Extraction) address this by allowing task-specific routing through shared representations."}]'></div>

<div class="flashcard-deck" data-deck-id="model-selection-and-training" data-cards='[
  {"front": "Why is it important to always start with a baseline model?", "back": "The baseline reveals how much room for improvement exists and whether additional complexity is justified by the performance gain."},
  {"front": "What is the primary purpose of the retrieval stage in a multi-stage recommendation system?", "back": "To narrow millions of items down to approximately 1000 candidates using fast approximate methods under strict latency budgets."},
  {"front": "What is the key advantage of the two-tower model for retrieval?", "back": "It enables fast approximate nearest neighbor retrieval via dot-product similarity between independently encoded user and item embeddings."},
  {"front": "When should you choose LoRA/QLoRA over full fine-tuning of an LLM?", "back": "When you have 1K-100K examples and tight latency or compute constraints -- it updates only a small subset of weights."},
  {"front": "What is the main challenge in multi-task learning?", "back": "Task conflicts from gradient interference can cause negative transfer between tasks, addressed by MMoE and PLE architectures."},
  {"front": "What are the five tiers of model complexity in the selection spectrum?", "back": "Rules and heuristics, linear models, tree ensembles, deep learning, and LLMs -- progress through tiers over time."}
]'></div>
