---
title: Natural Language Processing
tags:
  - nlp
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Natural Language Processing

NLP is the bridge between classic ML and modern GenAI. Strong candidates understand both sides: sparse baselines and sequence labeling still matter, but so do transformer architectures, tokenization, fine-tuning, and evaluation of open-ended outputs.

## Section Map

```mermaid
flowchart LR
    ROOT["NLP"]

    subgraph SG0["Text Preprocessing"]
        N0_0["Tokenization"]
        N0_1["Embeddings"]
        N0_2["Subword Methods"]
    end

    subgraph SG1["Classical NLP"]
        N1_0["TF-IDF / BoW"]
        N1_1["NER"]
        N1_2["Text Classification"]
    end

    subgraph SG2["Language Models"]
        N2_0["BERT Family"]
        N2_1["GPT Family"]
        N2_2["T5"]
        N2_3["Scaling Laws"]
    end

    subgraph SG3["Fine-Tuning"]
        N3_0["Full FT"]
        N3_1["LoRA / PEFT"]
        N3_2["Instruction Tuning"]
        N3_3["RLHF / DPO"]
    end

    subgraph SG4["Evaluation"]
        N4_0["Perplexity"]
        N4_1["BLEU / ROUGE"]
        N4_2["LLM as Judge"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

This section covers text preprocessing, classical NLP, language models, fine-tuning, and evaluation. It helps you reason from raw text to tokens, from tokens to representations, from representations to tasks, and from model outputs to reliable measurement.

## Why This Section Matters

NLP is the backbone of GenAI. Understanding tokenization, embeddings, sequence labeling, masked language modeling, causal language modeling, fine-tuning, and evaluation separates candidates who can use language models from candidates who can reason about them.

!!! tip "The Bridge to GenAI"
    This section covers the *modeling* side of language models. For LLM internals (KV-cache, decoding strategies, MoE), see [GenAI: LLM Internals](../genai/llm-internals/index.md). For RAG, agents, and production patterns, see [GenAI](../genai/index.md).

## What Interviewers Listen For

| Topic | Strong Signal |
|-------|---------------|
| Tokenization | You can explain vocabulary size, subwords, Unicode, numbers, sequence length, and cost implications |
| Classical baselines | You know when TF-IDF plus logistic regression is a better first model than a transformer |
| Language models | You can compare encoder-only, decoder-only, and encoder-decoder architectures by objective and use case |
| Fine-tuning | You can explain full fine-tuning, LoRA, instruction tuning, preference optimization, and data quality tradeoffs |
| Evaluation | You separate exact-match tasks from open-ended generation and choose metrics accordingly |

## Self-Assessment

1. **How does BPE tokenization work? Why does GPT struggle with simple arithmetic?**
   → [Tokenization](text-preprocessing/tokenization.md), [Subword Methods](text-preprocessing/subword-methods.md)

2. **What's the difference between BERT and GPT? When would you use each?**
   → [BERT Family](language-models/bert-family.md), [GPT Family](language-models/gpt-family.md)

3. **Explain LoRA — how does it reduce fine-tuning parameters by 10,000x?**
   → [LoRA & PEFT](fine-tuning/lora-peft.md)

4. **Walk through the full RLHF pipeline — SFT, reward model, PPO.**
   → [RLHF & DPO](fine-tuning/rlhf-dpo.md)

5. **How do you evaluate LLM outputs when there's no single correct answer?**
   → [LLM as Judge](evaluation/llm-as-judge.md)

## Subsections

### [:material-text-box: Text Preprocessing](text-preprocessing/tokenization.md)

The pipeline from raw text to model-ready inputs. Tokenization converts text to tokens. Embeddings convert tokens to vectors. Subword methods balance vocabulary size with sequence length.

**Key takeaway:** Tokenization is not just preprocessing — it fundamentally affects model behavior, cost (tokens = billing units), and capability (why models struggle with numbers and non-Latin scripts).

**Pages:**

- [Tokenization](text-preprocessing/tokenization.md) — Word, character, subword tokenization, impact on model behavior
- [Embeddings](text-preprocessing/embeddings.md) — Word2Vec, GloVe, FastText, contextual embeddings
- [Subword Methods](text-preprocessing/subword-methods.md) — BPE, WordPiece, SentencePiece, byte-level BPE

---

### [:material-book-open-variant: Classical NLP](classical-nlp/tfidf-bow.md)

The foundational NLP techniques that still matter. TF-IDF remains a strong baseline. NER is used in production everywhere. Text classification is the bread and butter of applied NLP.

**Key takeaway:** Always start with a simple baseline before reaching for a transformer. Sparse baselines are fast, interpretable, cheap to debug, and often strong enough for well-scoped classification or retrieval tasks.

**Pages:**

- [TF-IDF & Bag of Words](classical-nlp/tfidf-bow.md) — Term frequency, inverse document frequency, sparse representations
- [Named Entity Recognition](classical-nlp/named-entity-recognition.md) — Sequence labeling, BiLSTM-CRF, spaCy, production NER
- [Text Classification](classical-nlp/text-classification.md) — Intent detection, sentiment analysis, multi-label classification

---

### [:material-robot: Language Models](language-models/bert-family.md)

The transformer-based models that revolutionized NLP. BERT introduced bidirectional context. GPT scaled autoregressive generation. T5 unified tasks into text-to-text. Scaling laws predicted that bigger models would get smarter.

**Key takeaway:** BERT is encoder-only and bidirectional, GPT-style models are decoder-only and autoregressive, and T5-style models are encoder-decoder. Know the training objective, attention mask, and serving implications for each.

**Pages:**

- [BERT Family](language-models/bert-family.md) — BERT, RoBERTa, DeBERTa, ELECTRA, masked language modeling
- [GPT Family](language-models/gpt-family.md) — GPT-1 through GPT-4, architecture evolution, scaling
- [T5 & Encoder-Decoder Models](language-models/t5-encoder-decoder.md) — Text-to-text framework, span corruption
- [Scaling Laws](language-models/scaling-laws.md) — Chinchilla, Kaplan, compute-optimal training

---

### [:material-tune-vertical: Fine-Tuning](fine-tuning/full-fine-tuning.md)

Adapting pre-trained models to specific tasks. Full fine-tuning updates all parameters. LoRA and PEFT update a tiny fraction. Instruction tuning teaches models to follow instructions. RLHF and DPO align models with human preferences.

**Key takeaway:** Parameter-efficient fine-tuning matters because full fine-tuning is expensive and operationally heavy. LoRA works by learning low-rank updates instead of modifying every base-model weight.

**Pages:**

- [Full Fine-Tuning](fine-tuning/full-fine-tuning.md) — When and how to fine-tune all parameters
- [LoRA & PEFT](fine-tuning/lora-peft.md) — Low-rank adaptation, QLoRA, adapter methods, parameter-efficient fine-tuning
- [Instruction Tuning](fine-tuning/instruction-tuning.md) — FLAN, Alpaca, self-instruct, data quality
- [RLHF & DPO](fine-tuning/rlhf-dpo.md) — SFT → Reward Model → PPO pipeline, Direct Preference Optimization

---

### [:material-check-all: Evaluation](evaluation/perplexity.md)

Measuring NLP model quality. Perplexity for language models, BLEU/ROUGE for generation tasks, LLM-as-Judge for open-ended evaluation.

**Key takeaway:** BLEU and ROUGE measure overlap, not full semantic quality. Modern NLP evaluation often combines automatic metrics, model-graded rubrics, human review, and task-specific regression tests.

**Pages:**

- [Perplexity](evaluation/perplexity.md) — What it measures, why lower is better, limitations
- [BLEU & ROUGE](evaluation/bleu-rouge.md) — Machine translation and summarization metrics
- [LLM as Judge](evaluation/llm-as-judge.md) — Using LLMs for automated evaluation, rubric-based scoring

## Recommended Reading Order

1. **Text Preprocessing** — understand how text becomes tokens and vectors
2. **Classical NLP** — the baselines and building blocks
3. **Language Models** — BERT → GPT → T5 → scaling laws
4. **Fine-Tuning** — adapting models to your task
5. **Evaluation** — measuring what matters

## Practice Standard

You are ready for NLP interviews when you can:

- Explain how a tokenizer changes sequence length, model behavior, and serving cost.
- Build a TF-IDF baseline and explain why it is still useful.
- Compare BERT, GPT-style, and T5-style models without relying on brand names.
- Choose between prompting, retrieval, LoRA, full fine-tuning, and preference tuning for a task.
- Design an evaluation plan for both classification and open-ended generation.

## Connections to Other Sections

<div class="topic-nav" data-graph='{"current":{"id":"nlp","label":"NLP","url":"./"},"related":[{"id":"tokenization","label":"Tokenization","url":"../genai/llm-internals/tokenization-deep-dive.md","desc":"Tokenization Deep Dive"},{"id":"bert-gpt","label":"BERT/GPT Architecture","url":"../deep-learning/architectures/transformers.md","desc":"Transformers, LLM Internals"},{"id":"lora-peft","label":"LoRA &amp; PEFT","url":"../coding/genai-from-scratch/lora-layer.md","desc":"LoRA from Scratch"},{"id":"rlhf-dpo","label":"RLHF &amp; DPO","url":"../genai/guardrails-safety/alignment-techniques.md","desc":"Alignment Techniques, KL Divergence"},{"id":"scaling-laws","label":"Scaling Laws","url":"../genai/pretraining/training-dynamics.md","desc":"Pre-training Dynamics"},{"id":"fine-tuning","label":"Fine-Tuning","url":"../ml-system-design/genai-production-systems/fine-tuning-platform.md","desc":"Fine-Tuning Platform Design"}]}'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key architectural difference between BERT, GPT, and T5?", "options": ["They use different optimizers", "BERT is encoder-only (bidirectional), GPT is decoder-only (autoregressive), T5 is encoder-decoder (sequence-to-sequence)", "BERT is smaller than GPT which is smaller than T5", "They all have the same architecture but different training data"], "correct": 1, "explanation": "BERT = encoder-only (bidirectional, good for understanding tasks like classification). GPT = decoder-only (autoregressive, good for generation). T5 = encoder-decoder (good for sequence-to-sequence tasks like translation). Knowing these architecture differences and when to use each is fundamental for NLP interviews."}, {"question": "Why is tokenization described as fundamentally affecting model behavior and not just preprocessing?", "options": ["Because it determines the training time", "Because tokenization affects model behavior (how models struggle with numbers and non-Latin scripts), cost (tokens = billing units), and capability", "Because different tokenizers produce different embeddings", "Because tokenization determines model size"], "correct": 1, "explanation": "Tokenization is not just preprocessing — it fundamentally affects: (1) model behavior (why GPT struggles with arithmetic and non-Latin scripts depends on how BPE tokenizes numbers and Unicode), (2) cost (tokens are billing units in LLM APIs), and (3) capability (vocabulary determines what the model can natively represent). This makes tokenization a critical design choice, not just a preprocessing step."}, {"question": "Why is LoRA a high-leverage fine-tuning technique for large language models?", "options": ["LoRA is the fastest fine-tuning method", "LoRA reduces trainable parameters by 10,000x while matching full fine-tuning performance", "LoRA works on all models", "LoRA requires no GPU"], "correct": 1, "explanation": "LoRA (Low-Rank Adaptation) reduces trainable parameters by 10,000x (e.g., from 175B parameters to ~10M trainable parameters) while matching full fine-tuning performance. This dramatic reduction makes fine-tuning large models more practical. GenAI engineers should understand how low-rank matrix decomposition enables this efficiency."}, {"question": "Why are BLEU and ROUGE described as inadequate for modern LLM evaluation?", "options": ["They are too slow to compute", "They measure n-gram overlap, not semantic quality, so they need to be paired with rubric-based or human evaluation", "They cannot handle long texts", "They require reference translations"], "correct": 1, "explanation": "BLEU and ROUGE are correlation metrics — they measure n-gram overlap between generated and reference text, not semantic quality or correctness. Two responses with very different BLEU scores can be equally good semantically. For open-ended generation, rubric-based model grading and human review can assess semantic quality, instruction following, and nuanced criteria that n-gram metrics miss."}]'></div>
