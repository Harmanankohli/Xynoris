---
title: "NLP Systems"
tags:
  - ml-system-design
  - nlp-systems
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# NLP Systems

Production NLP goes far beyond calling an LLM API. These case studies cover the systems that power entity extraction, sentiment analysis, text classification, machine translation, and summarization at scale — where engineering decisions around latency, cost, accuracy, and reliability matter as much as model choice.

## Common Production Patterns

### The NLP Pipeline

```mermaid
flowchart LR
    A[Raw Text] --> B[Preprocessing<br/>language detect, clean, segment]
    B --> C[Feature Extraction<br/>tokenization, embeddings]
    C --> D[Model Inference<br/>classification, generation, extraction]
    D --> E[Post-Processing<br/>confidence filtering, normalization]
    E --> F[Serving<br/>API, webhook, database]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Every NLP system in production follows this pattern. The design decisions are in each stage:

| Stage | Key Decisions |
|-------|---------------|
| Preprocessing | Language detection, text cleaning, sentence segmentation, handling of special characters/emojis |
| Feature Extraction | Subword tokenization (BPE, SentencePiece), embedding model (static vs contextual) |
| Model Inference | Model size, batching strategy, GPU vs CPU, real-time vs batch |
| Post-Processing | Confidence thresholds, fallback strategies, output formatting |
| Serving | Latency SLAs, caching, rate limiting, A/B testing |

### Build vs Buy vs LLM

| Approach | When to Use | Cost Model | Customization |
|----------|-------------|------------|---------------|
| Fine-tuned model | High volume, stable task, latency-sensitive | High upfront, low marginal | Full control |
| LLM API | Low volume, exploratory, rapid iteration | Low upfront, high marginal | Prompt engineering |
| Hybrid | Production system with edge cases | Medium | Fast model for bulk, LLM for hard cases |
| Vendor API (GCP, AWS) | Commodity task, no ML team | Per-request | Limited |

### Production Checklist

Every NLP system needs:

- [ ] **Monitoring**: Track prediction distribution, confidence scores, latency
- [ ] **Drift detection**: Input distribution shift, concept drift, vocabulary drift
- [ ] **Feedback loop**: Human review, active learning, error analysis
- [ ] **Model versioning**: Rollback capability, A/B testing, shadow deployment
- [ ] **Multilingual support**: Language detection, per-language models or multilingual models
- [ ] **Cost tracking**: Per-request cost, GPU utilization, caching hit rate

## Which Case Study to Start With

| If You're Interviewing At... | Start With | Why |
|------------------------------|-----------|-----|
| E-commerce / Marketplace | Entity Extraction | Product catalog, search enrichment |
| Social Media / Consumer App | Sentiment Analysis | Brand monitoring, user feedback |
| Enterprise SaaS | Text Classification | Support routing, ticket triage |
| Global Platform | Machine Translation | Multilingual content, localization |
| Productivity / Collaboration | Summarization | Meeting notes, document digests |

## Case Studies

### [Entity Extraction at Scale](entity-extraction-at-scale.md)
Design NER systems for knowledge graph construction and product catalog enrichment. Covers BiLSTM-CRF, span-based models, LLM-powered extraction, entity linking, and scaling to billions of documents.

### [Sentiment Analysis Systems](sentiment-analysis-systems.md)
Analyze customer sentiment across reviews, social media, and support tickets. Covers aspect-based sentiment, multi-channel aggregation, real-time brand monitoring, and multilingual sentiment.

### [Text Classification Pipelines](text-classification-pipelines.md)
Categorize support tickets and documents with hierarchical taxonomy. Covers intent detection, multi-label classification, active learning, taxonomy versioning, and LLM-powered classification.

### [Machine Translation](machine-translation.md)
Build translation systems for 50+ language pairs. Covers encoder-decoder architecture, multilingual models (NLLB, mBART), quality estimation, domain adaptation, and low-resource languages.

### [Summarization Systems](summarization-systems.md)
Summarize meetings, documents, and articles. Covers extractive vs abstractive, meeting summarization (ASR, diarization), long-document processing, hallucination detection, and LLM-based summarization.

## Cross-Cutting Concerns

### Latency vs Accuracy Trade-offs

| System | Latency Requirement | Typical Model | Accuracy Target |
|--------|-------------------|---------------|-----------------|
| Entity Extraction | < 200ms | Distilled BERT | F1 > 0.92 |
| Sentiment Analysis | < 500ms | Fine-tuned RoBERTa | F1 > 0.88 |
| Text Classification | < 100ms | Distilled BERT | F1 > 0.90 |
| Machine Translation | < 200ms | Transformer (6-layer) | BLEU > 40 |
| Summarization | < 5s (short), < 30s (long) | BART / LLM | ROUGE-L > 0.35 |

### Cost at Scale (1M requests/day)

| System | Fine-Tuned Model | LLM API | Hybrid |
|--------|-----------------|---------|--------|
| Entity Extraction | ~$50/day | ~$5,000/day | ~$100/day |
| Sentiment Analysis | ~$30/day | ~$3,000/day | ~$60/day |
| Text Classification | ~$20/day | ~$2,000/day | ~$40/day |
| Machine Translation | ~$100/day | ~$10,000/day | ~$200/day |
| Summarization | ~$200/day | ~$15,000/day | ~$500/day |

The hybrid approach (fine-tuned for bulk, LLM for edge cases) consistently offers the best cost/quality trade-off.

## Interview Strategy

1. **Clarify the task first**: Is it classification, extraction, generation, or translation? Each has different architectures.
2. **Start with data**: Where does training data come from? How is it labeled? What's the feedback loop?
3. **Design the pipeline, not just the model**: Preprocessing, post-processing, monitoring, and retraining are where production complexity lives.
4. **Quantify trade-offs**: Latency vs accuracy, cost vs quality, human-in-the-loop vs full automation.
5. **Mention LLMs pragmatically**: They're powerful but expensive. Show you know when to use them and when not to.

## Common Follow-Up Questions

| Question | What Interviewers Are Testing | Strong Answer |
|----------|-------------------------------|---------------|
| "What if the model is wrong?" | Error handling, fallback strategies | Confidence thresholds, human review queue, graceful degradation |
| "How do you handle new categories?" | Taxonomy evolution, extensibility | Few-shot LLM, active learning, taxonomy versioning |
| "What about multilingual?" | Internationalization awareness | Multilingual models (XLM-R), per-language fine-tuning, language detection |
| "How do you monitor in production?" | Observability, drift detection | Prediction distribution tracking, confidence monitoring, alerting |
| "What's the retraining cadence?" | MLOps maturity | Weekly active learning cycle, triggered retraining on drift |
| "How do you handle adversarial inputs?" | Robustness, security | Input validation, adversarial training, rate limiting |
| "What's the cost per request?" | Business awareness | Fine-tuned ~$0.0001, LLM ~$0.01, hybrid for cost optimization |

## Model Selection Decision Tree

```mermaid
flowchart TD
    A[NLP Task] --> B{Data volume?}
    B -->|> 100K labeled examples| C[Fine-tuned transformer<br/>BERT, RoBERTa, DeBERTa]
    B -->|1K-100K examples| D[Fine-tune + data augmentation<br/>or few-shot LLM]
    B -->|< 1K examples| E[LLM few-shot<br/>or transfer learning]
    
    C --> F{Latency requirement?}
    F -->|< 50ms| G[Distilled model<br/>DistilBERT, TinyBERT]
    F -->|< 200ms| H[Standard model<br/>BERT-base]
    F -->|< 2s| I[Large model<br/>RoBERTa-large, LLM]
    
    D --> J{Task complexity?}
    J -->|Simple classification| K[Fine-tune small model]
    J -->|Complex extraction| L[LLM with structured output]
    
    E --> M{Budget?}
    M -->|Low cost needed| N[Few-shot with small LLM<br/>Llama, Mistral]
    M -->|Quality first| O[Few-shot with large LLM<br/>GPT-4, Claude]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## NLP Evaluation Cheat Sheet

| Task | Primary Metric | Secondary Metrics | Human Evaluation |
|------|---------------|-------------------|-----------------|
| Named Entity Recognition | Entity-level F1 | Per-type F1, boundary accuracy | Spot-check 500 samples |
| Sentiment Analysis | Macro-F1 | Per-class F1, MAE for fine-grained | Cohen's κ > 0.75 |
| Text Classification | Weighted-F1 | Per-class F1, confusion matrix | Inter-annotator agreement |
| Machine Translation | COMET | BLEU, chrF, TER | MQM annotation |
| Summarization | ROUGE-L | BERTScore, faithfulness (NLI) | Pyramid, Likert scales |

## Glossary

| Term | Definition |
|------|-----------|
| **NER** | Named Entity Recognition — identifying entities (people, places, organizations) in text |
| **ABSA** | Aspect-Based Sentiment Analysis — sentiment per product/service aspect |
| **QE** | Quality Estimation — predicting translation quality without a reference |
| **Active Learning** | Selecting the most informative samples for human annotation |
| **NLI** | Natural Language Inference — determining entailment between text pairs |
| **Tokenization** | Splitting text into subword units (BPE, SentencePiece, WordPiece) |
| **Few-shot** | Providing a small number of examples in the prompt for LLM tasks |
| **Distillation** | Training a smaller model to mimic a larger model's behavior |
| **Drift** | Change in input distribution or concept over time, degrading model performance |
| **Calibration** | Adjusting model confidence scores to match actual accuracy |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What distinguishes NLP system design from general ML system design?", "options": ["NLP uses different programming languages", "NLP systems must handle text-specific challenges like tokenization, language understanding, multilinguality, and often require large pre-trained models with unique serving patterns", "NLP is always simpler", "NLP does not need data pipelines"], "correct": 1, "explanation": "NLP system design has unique challenges: (1) text-specific preprocessing (tokenization, normalization, handling multiple languages and scripts), (2) language understanding requirements (intent detection, entity extraction, coreference resolution), (3) dependence on large pre-trained models (BERT, GPT) with unique serving considerations (model size, inference cost, prompt engineering), and (4) evaluation complexity (semantic similarity, human judgment). These text-specific concerns make NLP system design distinct from general ML."}]'></div>

<div class="flashcard-deck" data-deck-id="index" data-cards='[{"front": "What are the common production patterns in NLP systems?", "back": "The NLP pipeline: preprocessing (language detection, cleaning, segmentation) -> feature extraction (tokenization, embeddings) -> model inference -> post-processing (filtering, calibration) -> serving with latency/cost monitoring."}, {"front": "What distinguishes production NLP from calling an LLM API?", "back": "Production NLP goes beyond API calls with engineering decisions around latency, cost, accuracy, and reliability. It handles data preprocessing, model deployment, monitoring, and feedback loops at scale."}, {"front": "What NLP tasks are covered in production NLP systems?", "back": "Entity extraction, sentiment analysis, text classification, machine translation, and summarization. Each has unique engineering challenges around latency, cost, and domain adaptation."}, {"front": "How does the NLP pipeline handle preprocessing at scale?", "back": "Language detection runs first, followed by text cleaning (HTML stripping, Unicode normalization), sentence segmentation, and tokenization. Each step is optimized for throughput and run in distributed batch or streaming pipelines."}, {"front": "What are the trade-offs between model size and latency in production NLP?", "back": "Larger models (BERT-large, GPT) offer better accuracy but higher latency and cost. Distillation, quantization, and pruning reduce model size. A common pattern uses a small model for initial filtering and a large model for complex cases."}, {"front": "How are NLP models monitored in production?", "back": "Accuracy monitoring against held-out golden datasets, latency tracking (p50/p99), throughput monitoring, drift detection on input distributions, and feedback loops from user interactions (clicks, corrections)."}, {"front": "What is a common architecture for serving NLP models at scale?", "back": "Models are deployed behind a load balancer with GPU or CPU inference, batching for throughput optimization, response caching for repeated inputs, and circuit breakers for failover. ONNX Runtime or TensorRT optimize inference."}]'></div>
