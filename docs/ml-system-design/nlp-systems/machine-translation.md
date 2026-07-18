---
title: "Machine Translation System"
tags:
  - ml-system-design
  - nlp-systems
  - machine-translation
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Machine Translation System

> **Problem**: Design a machine translation system for a global platform supporting 50+ language pairs, handling real-time user content translation, document translation, and domain-specific adaptation.

???+ eli5 "🧸 Explain Like I'm 5"
    Machine translation turns text in one language into another — what Google Translate does, but at the scale of a platform with billions of posts in 50+ languages. The engineering challenge is that "good translation" means different things for different domains: a legal contract needs precision, a casual tweet needs tone preservation, and medical instructions need to be unambiguous. You can't use one generic model for all of these — domain-specific fine-tuning is required for high-stakes content.

## Requirements

### Functional
- Translate text between 50+ language pairs in real-time
- Support document translation (preserving formatting)
- Domain adaptation for specific verticals (legal, medical, e-commerce)
- Quality estimation (flag low-confidence translations for human review)
- Handle code-switching and informal text (social media, chat)

### Non-Functional
- **Scale**: 1B+ translation requests/day
- **Latency**: < 200ms for text < 500 tokens; < 5s for full documents
- **Quality**: BLEU > 40 for high-resource pairs; COMET > 0.85
- **Availability**: 99.99% uptime (translation is user-facing)
- **Cost**: < $0.0001 per 100 tokens (amortized)

## Architecture Overview

```mermaid
flowchart TB
    subgraph Client Layer
        A[Web App] --> B[Translation API Gateway]
        C[Mobile App] --> B
        D[Internal Services] --> B
    end

    subgraph Routing
        B --> E[Language Detection<br/>fastText / CLD3]
        E --> F[Translation Router]
        F --> G{Route Decision}
        G -->|High-resource pair| H[Dedicated NMT Model<br/>GPU cluster]
        G -->|Low-resource pair| I[Multilingual Model<br/>NLLB / mBART]
        G -->|Simple text| J[Distilled Model<br/>CPU inference]
    end

    subgraph Translation Engine
        H & I & J --> K[Quality Estimator<br/>COMET-QE / supervised]
        K --> L{Quality<br/>≥ threshold?}
        L -->|High| M[Return Translation]
        L -->|Low| N["Fallback: LLM Translation<br/>or human post-edit queue"]
    end

    subgraph Post-Processing
        M --> O[Detokenization]
        O --> P[Formatting Recovery<br/>preserve markup, numbers]
        P --> Q[Cache Layer<br/>Redis, keyed by hash]
        Q --> R[Response to Client]
    end

    subgraph "Feedback & Adaptation"
        N --> S[Human Post-Editing]
        S --> T[Parallel Corpus Extension]
        T --> U[Fine-tuning Pipeline]
        U --> H & I
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Encoder-Decoder Architecture

### Transformer-Based NMT

```text
Source: "The cat sat on the mat"
         ↓
┌──────────────────────────────┐
│ Encoder (Transformer layers) │
│ - Self-attention over source │
│ - Contextualized repr.       │
└──────────────────────────────┘
         ↓ cross-attention
┌──────────────────────────────┐
│ Decoder (Transformer layers) │
│ - Cross-attention to encoder │
│ - Causal self-attention      │
│ - Auto-regressive generation │
└──────────────────────────────┘
         ↓
Target: "Le chat s'assit sur le tapis"
```

### Model Variants

| Model | Architecture | Parameters | Best For |
|-------|-------------|------------|----------|
| MarianMT | Encoder-decoder Transformer | 60-75M | Dedicated language pairs, fast |
| mBART | Encoder-decoder, multilingual denoising | 610M | Many-to-many translation |
| NLLB-200 | Encoder-decoder, 200 languages | 3.3B (largest) | Low-resource languages |
| M2M-100 | Encoder-decoder, 100 languages | 1.2B | Direct translation (no pivot) |
| MADLAD-400 | T5-based, 400 languages | 1.3-11B | Massive language coverage |

## Multilingual Models

### The Pivot Language Problem

```text
Bad (pivot through English):
  Thai → English → Hindi  (double translation error)

Good (direct):
  Thai → Hindi  (single translation, preserves nuance)
```

Multilingual models like NLLB and M2M-100 enable direct translation between any pair, avoiding pivot language error accumulation.

### Language Grouping Strategy

| Group | Languages | Model Strategy |
|-------|-----------|----------------|
| High-resource | en, es, fr, de, zh, ja, ko | Dedicated per-pair models, highest quality |
| Medium-resource | pl, tr, vi, th, ar | Multilingual model with fine-tuning |
| Low-resource | am, my, ht, sn | NLLB with few-shot adaptation |
| Zero-resource | Rare dialects | Pivot through closest high-resource language |

### Language-Specific Tokenization

| Language | Tokenizer | Challenge |
|----------|-----------|-----------|
| Chinese, Japanese | No spaces between words | Subword tokenization (SentencePiece) |
| Arabic | Right-to-left, diacritics | Normalization, diacritic restoration |
| German | Compound words | Compound splitting |
| Thai | No spaces, no word boundaries | Dictionary-based segmentation |
| Finnish, Turkish | Agglutinative morphology | High OOV rate, need larger vocab |

## Quality Estimation

### Why Quality Estimation?

Not every translation can be human-evaluated. Quality estimation (QE) predicts translation quality without a reference translation.

### QE Approaches

| Approach | Input | Output | Speed |
|----------|-------|--------|-------|
| Reference-free COMET | Source + translation | Quality score 0-1 | ~50ms |
| Supervised QE | Source + translation | HTER score | ~30ms |
| LLM-as-judge | Source + translation | Quality assessment | ~500ms |
| Ensemble QE | Multiple signals | Calibrated confidence | ~80ms |

### Quality Routing

```mermaid
flowchart LR
    A[Translation Output] --> B[Quality Estimator]
    B --> C{QE Score}
    C -->|> 0.90| D[Auto-deliver]
    C -->|0.70-0.90| E[Flag for review<br/>but deliver]
    C -->|< 0.70| F[Human post-edit<br/>before delivery]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Domain Adaptation

### Why Domain Adaptation?

General-purpose models produce adequate translations but miss domain terminology:

```text
General model: "The patient presented with a cold" 
  → French: "Le patient s'est présenté avec un rhume" ✓

General model: "The margin call was triggered by the volatility spike"
  → French: "L'appel de marge a été déclenché par le pic de volatilité" 
  (financial terms may be inconsistent)
```

### Adaptation Strategies

| Strategy | Data Requirement | Quality Gain | Cost |
|----------|-----------------|--------------|------|
| Terminology injection | Glossary (1K-10K terms) | Moderate, targeted | Low |
| Few-shot fine-tuning | 1K-10K parallel sentences | Good | Medium |
| Full fine-tuning | 100K+ parallel sentences | Best | High |
| RAG + LLM | Domain glossary + examples | Good, flexible | Medium (inference cost) |

### Terminology-Aware Translation

```text
Glossary entry: "machine learning" → French: "apprentissage automatique" (not "apprentissage machine")

Constraint: Force-decode glossary terms during beam search
```

Production systems maintain a per-client glossary that overrides model defaults.

## Low-Resource Languages

### Challenges

| Challenge | Impact | Mitigation |
|-----------|--------|------------|
| Limited parallel data | Poor translation quality | Back-translation, multilingual transfer |
| No evaluation benchmarks | Can't measure quality | Human evaluation, quality estimation |
| Script/tokenization issues | Model can't handle input | Custom tokenizers, script normalization |
| Dialectal variation | Model trained on formal text | Dialect identification, separate models |

### Data Augmentation for Low-Resource

| Technique | How It Works | Quality Impact |
|-----------|-------------|----------------|
| Back-translation | Translate target→source monolingual data | +2-5 BLEU |
| Multilingual transfer | Train on related high-resource pair first | +3-8 BLEU |
| Pivot translation | Use English as bridge language | Decent, but error propagation |
| Few-shot prompting (LLM) | 5-10 examples in prompt | Surprisingly good for 1-shot tasks |

## Evaluation

### Automatic Metrics

| Metric | What It Measures | Range | Good Score |
|--------|-----------------|-------|------------|
| BLEU | N-gram overlap with reference | 0-100 | > 40 (high-resource) |
| COMET | Neural, learned from human judgments | 0-1 | > 0.85 |
| chrF | Character n-gram F-score | 0-100 | > 60 |
| TER | Edit distance (lower is better) | 0-∞ | < 0.40 |
| MQM | Professional annotation framework | Error counts | < 5 errors/1000 words |

### Human Evaluation

| Dimension | Scale | What It Captures |
|-----------|-------|-----------------|
| Adequacy | 1-5 | Does it convey the meaning? |
| Fluency | 1-5 | Does it read naturally? |
| Terminology | Correct/Incorrect | Domain terms translated properly? |
| Style | Appropriate/Inappropriate | Register, formality level? |

**Interview tip**: BLEU is the standard but has known limitations (doesn't capture meaning preservation, penalizes valid paraphrases). Mention COMET as the modern alternative — it correlates much better with human judgments.

## Post-Editing Workflow

```mermaid
flowchart LR
    A[Raw NMT Output] --> B[QE Score]
    B --> C{Quality Level}
    C -->|High| D[Auto-deliver]
    C -->|Medium| E[Light Post-Edit<br/>fix critical errors only]
    C -->|Low| F[Full Post-Edit<br/>human rewrite]
    E & F --> G[Edited Translation]
    G --> H[Parallel Corpus<br/>for retraining]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Post-editing types:
- **Light post-edit**: Fix critical errors (mistranslations, omissions), accept adequate phrasing
- **Full post-edit**: Rewrite to publication quality

## LLM vs Dedicated MT

| Dimension | Dedicated NMT (NLLB, Marian) | LLM (GPT-4, Claude) |
|-----------|------------------------------|---------------------|
| Quality (high-resource) | Excellent | Excellent |
| Quality (low-resource) | Good (with adaptation) | Often better (zero-shot) |
| Latency | 10-50ms | 500-2000ms |
| Cost | $0.0001/100 tokens | $0.01-0.05/100 tokens |
| Formatting preservation | Needs post-processing | Better at preserving structure |
| Terminology control | Glossary injection | Prompt-based, less reliable |
| Document-level context | Weak (sentence-level) | Strong (full document in context) |

**Interview tip**: Use dedicated NMT for high-volume, real-time translation. Use LLMs for: low-resource languages, document-level translation where context matters, and domain adaptation where few-shot examples in the prompt replace fine-tuning.

## Interview Tips

1. **Start with language pair selection**: Not all 50 pairs need the same model. Design a tiered system — dedicated models for top pairs, multilingual for the rest.

2. **Quality estimation is critical**: You can't human-evaluate billions of translations. Design the QE pipeline and routing system before discussing model architecture.

3. **Don't ignore the fallback**: When QE flags a bad translation, what happens? Human post-editing queue, LLM fallback, or pivot through English — have a strategy.

4. **Domain adaptation is a differentiator**: General MT is commodity. Show how you'd handle domain-specific terminology (medical, legal, e-commerce) via glossaries and fine-tuning.

5. **Mention latency constraints**: Translation is often in the critical path (chat, real-time content). Discuss model distillation, batching, and caching strategies.

6. **Caching is underrated**: Many translations are repeated phrases ("Terms of Service", "Add to Cart"). A Redis cache keyed by (source_hash, lang_pair) can reduce load by 30-50%.

7. **Low-resource languages show depth**: Back-translation, multilingual transfer, and pivot strategies are common follow-up questions.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is the pivot language problem (e.g., Thai → English → Hindi) worse than direct translation?", "options": ["Pivot translation is always faster", "Double translation accumulates errors — nuances are lost in each hop, and the intermediate English translation may not preserve Thai/Hindi-specific meanings", "Pivot translation costs more", "Direct translation isn&#39;t possible"], "correct": 1, "explanation": "Pivot through English compounds errors: Thai → English loses Thai-specific nuances, then English → Hindi may mistranslate ambiguous English. Direct translation (Thai → Hindi) via multilingual models like NLLB or M2M-100 preserves meaning in a single hop."}, {"question": "What is the recommended architecture for supporting 50+ language pairs?", "options": ["50 separate dedicated models", "Tiered system: dedicated per-pair models for high-resource pairs (en, es, fr, zh), multilingual model with fine-tuning for medium-resource, and NLLB for low-resource languages", "Single model for all pairs", "Only support the top 5 languages"], "correct": 1, "explanation": "A tiered system optimizes quality and cost: dedicated models for top pairs give highest quality, multilingual models with fine-tuning cover medium-resource languages, and NLLB handles low-resource languages with few-shot adaptation. This balances quality across the full language spectrum."}, {"question": "What is quality estimation (QE) in machine translation and why is it critical?", "options": ["QE measures translation speed", "QE predicts translation quality without a reference translation — critical because you can&#39;t human-evaluate billions of translations, so QE routes low-quality outputs for human post-editing", "QE measures model size", "QE is only used during training"], "correct": 1, "explanation": "QE predicts quality without reference translations, enabling automated routing: high-quality (> 0.90) is auto-delivered, medium (0.70-0.90) is flagged but delivered, low (< 0.70) goes to human post-editing. This makes quality management feasible at billions of translations per day."}, {"question": "When should you use LLMs vs dedicated NMT models for translation?", "options": ["Always use LLMs for best quality", "Use dedicated NMT for high-volume real-time translation (10-50ms, $0.0001/100 tokens); use LLMs for low-resource languages, document-level translation, and domain adaptation (500-2000ms, $0.01-0.05/100 tokens)", "Always use dedicated NMT for lowest cost", "Use whichever is newer"], "correct": 1, "explanation": "Dedicated NMT (NLLB, Marian) is 100x cheaper and 10x faster — essential for real-time, high-volume translation. LLMs excel at low-resource languages (better zero-shot), document-level context (full document in prompt), and domain adaptation (few-shot examples replace fine-tuning)."}, {"question": "What data augmentation technique adds 2-5 BLEU points for low-resource language pairs?", "options": ["Adding more training epochs", "Back-translation — translate target→source monolingual data to create synthetic parallel data for training", "Using a larger model", "Removing noisy training data"], "correct": 1, "explanation": "Back-translation uses the reverse translation model to create synthetic parallel data from monolingual target-language text. This is especially valuable for low-resource languages where parallel corpora are scarce, typically improving BLEU by 2-5 points."}]'></div>

<div class="flashcard-deck" data-deck-id="machine-translation" data-cards='[{"front": "What is the architecture of a production machine translation system?", "back": "Encoder-decoder transformer with attention, trained on parallel corpora. Input preprocessing (tokenization, BPE encoding) -> encoder -> decoder -> post-processing (detokenization, reordering). Domain-specific fine-tuning for high-stakes content."}, {"front": "How does domain adaptation work in machine translation?", "back": "A general base model is fine-tuned on domain-specific parallel data (legal, medical, technical). Multiple domain-specific adapters can be swapped at inference time based on detected content domain."}, {"front": "What is the latency and throughput challenge for real-time translation?", "back": "Real-time translation must complete in under 500ms for interactive use. Autoregressive decoding is sequential, making it hard to parallelize. Techniques include quantization, batching, and speculative decoding."}, {"front": "How does the system handle low-resource language pairs?", "back": "Transfer learning from high-resource languages, multilingual models that share representations across related languages, back-translation for synthetic data generation, and unsupervised pretraining on monolingual data."}, {"front": "What evaluation metrics are used for machine translation quality?", "back": "BLEU (n-gram overlap), TER (translation edit rate), COMET (neural-based quality estimation), and human evaluation for fluency and adequacy. Each metric has known biases and limitations."}, {"front": "How does the translation system handle named entities and terminology?", "back": "A terminology database enforces correct translations for brand names, technical terms, and proper nouns. Named entities are extracted before translation and reinserted after, preserving them across languages."}, {"front": "What is the challenge with gender bias in machine translation?", "back": "Models default to stereotypical gender associations (doctor = male, nurse = female). Mitigations include gender-balanced training data, explicit gender marking in input (the doctor [male]), and debiasing techniques."}]'></div>
