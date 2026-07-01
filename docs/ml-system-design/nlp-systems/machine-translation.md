# Machine Translation System

> **Problem**: Design a machine translation system for a global platform supporting 50+ language pairs, handling real-time user content translation, document translation, and domain-specific adaptation.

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
        L -->|Low| N[Fallback: LLM Translation<br/>or human post-edit queue]
    end

    subgraph Post-Processing
        M --> O[Detokenization]
        O --> P[Formatting Recovery<br/>preserve markup, numbers]
        P --> Q[Cache Layer<br/>Redis, keyed by hash]
        Q --> R[Response to Client]
    end

    subgraph Feedback & Adaptation
        N --> S[Human Post-Editing]
        S --> T[Parallel Corpus Extension]
        T --> U[Fine-tuning Pipeline]
        U --> H & I
    end
```

## Encoder-Decoder Architecture

### Transformer-Based NMT

```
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

```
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
```

## Domain Adaptation

### Why Domain Adaptation?

General-purpose models produce adequate translations but miss domain terminology:

```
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

```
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
