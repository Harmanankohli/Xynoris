---
title: "Multilingual NLP"
tags:
  - nlp
  - classical-nlp
  - multilingual-nlp
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Multilingual NLP

Building NLP systems that work across hundreds of languages, from high-resource languages (English, Chinese) to low-resource languages with limited training data. The key challenge is cross-lingual transfer — learning representations that generalize across languages.

## TL;DR

Multilingual NLP aims to process text in any language using a single model. The main approaches are multilingual pre-trained language models (mBERT, XLM-R), cross-lingual word embeddings, and translation-based methods (translate input to English, process, translate back). XLM-RoBERTa, trained on 2.5TB of CommonCrawl data across 100 languages, is the current standard. Cross-lingual transfer enables zero-shot learning: fine-tune on English, infer on any language in the model's vocabulary. The key insight is that multilingual models learn a shared cross-lingual representation space where semantically similar sentences in different languages have similar representations. Performance gaps remain for low-resource languages and linguistically distant language pairs.

## Intuition

Think of a multilingual model as a simultaneous interpreter who has read Wikipedia in 100 languages. They don't have separate brains for each language — they have one unified understanding of concepts, with the ability to express those concepts in any language they know. When you fine-tune them on "positive movie review" in English, they can apply that concept to French, German, or Swahili movie reviews without seeing any examples in those languages.

```mermaid
graph TD
    A["100 languages text data"] --> B["Shared vocabulary
        (BPE + sentencepiece)"]
    B --> C["Multilingual LM training
        (MLM + TLM objectives)"]
    C --> D["Shared cross-lingual
        representation space"]
    D --> E["Fine-tune on English task"]
    E --> F["Zero-shot inference
        on all languages"]
    
    G["Translation-based
        pipeline"] -.-> H["Translate → English
        → Process → Translate back"]
    H -.-> I["Bottleneck: translation
        quality for low-resource"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Multilingual Pre-Training

Multilingual language models (mBERT, XLM, XLM-R) are pre-trained on concatenated text from 50-100 languages using two core objectives:

1. **Masked Language Modeling (MLM):** Predict masked tokens, across all languages jointly. The model learns language-agnostic representations because the same word in different contexts must be predicted from the same representation.

2. **Translation Language Modeling (TLM):** For parallel sentences (same content in two languages), concatenate the sentences. The model can use context from one language to predict masked tokens in the other. This explicitly aligns the representation spaces.

### XLM-RoBERTa (Current Standard)

XLM-R improves on mBERT by:
- **More data:** 2.5TB of CommonCrawl data (vs. Wikipedia-only for mBERT)
- **More languages:** 100 languages (vs. 104 for mBERT)
- **Larger vocabulary:** 250K subword units (vs. 110K for mBERT)
- **RoBERTa-style training:** No next-sentence prediction, dynamic masking, larger batches

XLM-R achieves within 5% of monolingual BERT performance on English while providing cross-lingual transfer to all 100 languages.

### Cross-Lingual Word Embeddings

Before multilingual transformers, cross-lingual transfer used aligned word embeddings:

- **MUSE:** Learn a linear mapping from one language's embedding space to another using a bilingual dictionary. Aligns fastText embeddings.
- **VecMap:** Extends MUSE with self-learning and unsupervised alignment (no parallel data needed).
- **CLWE:** Cross-lingual word embeddings that project multiple languages into a shared space.

### Translation-Based Methods

The simplest approach: translate all input to English, run a monolingual model, translate output back:

$$P(y \mid x_{\text{low}}) \approx P(y \mid \text{Translate}_{\text{EN} \to \text{low}}^{-1}(\text{Model}_{\text{EN}}(\text{Translate}_{\text{low} \to \text{EN}}(x_{\text{low}}))))$$

???+ eli5 "🧸 Explain Like I'm 5"
    This is the translate-then-apply pipeline: you translate the low-resource input x_low into
    English, run an English model on it, then translate the output back. Three steps chained
    together. The formula reads right-to-left: Translate_low→EN(x_low) converts Swahili to English;
    Model_EN(...) runs the English classifier/generator; Translate_EN→low⁻¹(...) converts the answer
    back to Swahili. Works when you have a good translator but no Swahili training data. Falls apart
    when translation errors cascade — a mistranslated medical term early on can make the whole
    output wrong.

This works well when translation quality is high but creates a bottleneck: errors in translation cascade to the downstream task. For low-resource languages with poor translation quality, this approach underperforms cross-lingual transfer.

## Key Equations

### Shared Cross-Lingual Representation Space

Multilingual language models learn a joint embedding space through shared parameters and vocabulary. For two languages $L_1$ and $L_2$, the model learns a single encoder $f_\theta$ such that:

$$f_\theta(x_{L_1}) \approx f_\theta(\text{Translate}_{L_2 \to L_1}(x_{L_2}))$$


Alignment happens via shared subword vocabulary and joint training — not explicit alignment loss.

### XLM-R MLM Objective

XLM-R is trained with masked language modeling on concatenated data from all languages. For a multilingual corpus $\mathcal{C} = \{C_1, C_2, \dots, C_n\}$ from $n$ languages:

$$\mathcal{L}_{\text{MLM}} = -\mathbb{E}_{x \in \mathcal{C}} \left[ \sum_{m \in \mathcal{M}(x)} \log P(x_m \mid x_{\setminus \mathcal{M}}) \right]$$


Where $\mathcal{M}(x)$ is the set of masked positions (15% of tokens).

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to play fill-in-the-blank across all languages simultaneously. Grab text from all 100 languages, randomly hide 15% of the words, and train the model to guess the missing word using surrounding words from any language. Since the same model must fill blanks in English, Chinese, Swahili, and French, it learns that "dog" in English, "chien" in French, and "mbwa" in Swahili all refer to the same concept. The shared subword vocabulary helps: "un" (English) and "un" (French, Spanish, Italian) are the same tokens — the model doesn't even know which language it's reading.

- $\mathcal{C}$: The multilingual corpus containing documents from all $n$ languages
- $\mathcal{M}(x)$: Randomly selected masked positions (15% of tokens)
- $x_{\setminus \mathcal{M}}$: The input with masked positions replaced by [MASK]

### Zero-Shot Cross-Lingual Transfer

Fine-tune on a labeled dataset of English (input, label) pairs. The goal is to find model parameters $\theta^*$ that maximize how likely the model assigns the correct label to each English training example:

$$\theta^* = \arg\max_\theta \mathbb{E}_{(x, y) \in \mathcal{D}_{\text{EN}}} \log P_\theta(y \mid x)$$


Then evaluate on a target language $L_t$ without any labeled data — accuracy is the fraction of test examples where the predicted label $\hat{y}$ matches the true label $y$:

$$\text{Accuracy}_{L_t} = \mathbb{E}_{x \in \mathcal{D}_{L_t}} \left[ \mathds{1}\{\hat{y} = y\} \right] \quad \text{where} \quad \hat{y} = \arg\max P_{\theta^*}(y \mid x)$$


The assumption: since $f_\theta$ was pre-trained on $L_t$, the fine-tuned representations for English transfer to $L_t$.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to learn a task on English and apply it to all other languages. First teach the model to find "positive movie reviews" in English by showing lots of English examples. Then, because the model learned a shared cross-lingual brain during pre-training, it can find positive movie reviews in French, German, and Swahili without ever seeing a review in those languages. The accuracy won't be as good as English (maybe 85% of English performance), but it's far better than training from scratch with no data.

- $\theta^*$: The fine-tuned model parameters
- $\mathcal{D}_{\text{EN}}$: English training data for the downstream task
- $\mathcal{D}_{L_t}$: Test data in the target language $L_t$ (zero labeled examples used during training)

## Code Implementation

### Zero-Shot Cross-Lingual Transfer with XLM-R (HuggingFace)

```python
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer
)
import torch

model_name = "xlm-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Step 1: Load XLM-R with a classification head
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=2
)

# Step 2: Tokenize English training data
def tokenize(batch):
    return tokenizer(
        batch["text"], padding=True, truncation=True, max_length=256
    )

# Step 3: Fine-tune on English sentiment data
# (Assume train_dataset is a Dataset object with 'text' and 'label')
train_dataset = train_dataset.map(tokenize, batched=True)

training_args = TrainingArguments(
    output_dir="./xlmr-sentiment",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    evaluation_strategy="epoch",
    save_strategy="epoch",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

trainer.train()

# Step 4: Zero-shot inference on any XLM-R language
def predict_multilingual(texts, tokenizer, model):
    inputs = tokenizer(
        texts, padding=True, truncation=True,
        max_length=256, return_tensors="pt"
    )
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1)
    return probs.argmax(dim=-1).tolist()

# Inference on French, German, Swahili — no training data needed
french_texts = ["Ce film est excellent", "Je déteste ce film"]
predictions = predict_multilingual(french_texts, tokenizer, model)
```

### Multilingual Sentence Embeddings (LASER)

```python
import torch
import torch.nn.functional as F

class LASEREncoder(torch.nn.Module):
    """Simplified LASER-style multilingual sentence encoder."""
    def __init__(self, vocab_size=100000, embedding_dim=512,
                 hidden_size=1024, num_langs=100):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, embedding_dim)
        self.encoder = torch.nn.LSTM(
            embedding_dim, hidden_size, num_layers=1,
            bidirectional=True, batch_first=True
        )
        self.lang_embedding = torch.nn.Embedding(num_langs, hidden_size)

    def forward(self, input_ids, lang_id):
        embeds = self.embedding(input_ids)
        outputs, (hidden, _) = self.encoder(embeds)

        # Mean pooling over sequence
        sentence_rep = outputs.mean(dim=1)

        # Add language-specific projection
        lang_emb = self.lang_embedding(lang_id)
        combined = sentence_rep + lang_emb

        # L2 normalize for cosine similarity comparison
        return F.normalize(combined, p=2, dim=1)

    def compute_alignment_loss(self, source_reps, target_reps, margin=0.5):
        """Margin-based ranking loss for bitext retrieval."""
        # source_reps and target_reps: (batch, hidden_size)
        similarities = torch.mm(source_reps, target_reps.t())
        positives = similarities.diag()

        # Hard negative mining within batch
        neg_mask = ~torch.eye(
            len(similarities), dtype=torch.bool, device=similarities.device
        )
        hardest_neg_source = similarities[neg_mask].view(
            len(similarities), -1
        ).max(dim=1)[0]
        hardest_neg_target = similarities.t()[neg_mask].view(
            len(similarities), -1
        ).max(dim=1)[0]

        loss_source = F.relu(margin - positives + hardest_neg_source)
        loss_target = F.relu(margin - positives + hardest_neg_target)
        return (loss_source + loss_target).mean()
```

### Translate-Train Pipeline

```python
import subprocess
from transformers import pipeline

class TranslateTrainPipeline:
    def __init__(self, translation_model="Helsinki-NLP/opus-mt-ROMANCE-en"):
        self.translator = pipeline(
            "translation", model=translation_model
        )
        self.classifier = pipeline(
            "sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english"
        )

    def predict(self, text, source_lang="fr"):
        # Translate to English
        if source_lang != "en":
            translated = self.translator(text, max_length=512)[0]["translation_text"]
        else:
            translated = text

        # Run English classifier
        result = self.classifier(translated)
        return result

    def batch_translate(self, texts, batch_size=32):
        """Translate a batch of texts from multiple languages to English."""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            # Detect language and translate accordingly
            for text in batch:
                # In production, use langdetect or fastText language ID
                translated = self.translator(text)[0]["translation_text"]
                results.append(translated)
        return results
```

## Interview Angle

- "How does mBERT achieve cross-lingual transfer without parallel data?" — mBERT is pre-trained on Wikipedia text from 104 languages with a shared BPE vocabulary and masked language modeling. The shared vocabulary creates overlap (common subwords across languages), and the model learns a shared representation space by predicting masked tokens in a language-agnostic way. No parallel sentences are needed.
- "What is the difference between mBERT and XLM-R?" — XLM-R uses more data (2.5TB CommonCrawl vs. Wikipedia only), more languages (100 vs. 104), a larger vocabulary (250K vs. 110K), and improved RoBERTa-style training (no NSP, dynamic masking). XLM-R significantly outperforms mBERT, especially on low-resource languages.
- "What is the curse of multilinguality?" — As you add more languages, the model's capacity is spread thinner, reducing per-language performance. XLM-R shows that English performance drops as more languages are added. Solutions include language-specific adapters, language-specific sub-networks, or capacity scaling proportional to language count.
- "How do you handle languages with different scripts?" — BPE tokenization operates on Unicode bytes, so different scripts (Latin, Cyrillic, Arabic, Devanagari, CJK) are handled naturally. Script-specific characters become distinct tokens. The model learns cross-script alignment through shared semantics during joint training.
- "What is the LASER approach to multilingual sentence embeddings?" — LASER (Language-Agnostic SEntence Representations) uses a shared BiLSTM encoder with a language-agnostic decoder. A language embedding controls the decoder, forcing the encoder to produce language-neutral representations. The model is trained on parallel data and evaluated on bitext retrieval and cross-lingual NLI.
- "What is the performance gap between zero-shot and supervised cross-lingual transfer?" — Zero-shot (fine-tune on English, test on target language) typically achieves 70-85% of English performance. The gap is smaller for high-resource languages (French, German, Spanish) and larger for low-resource and linguistically distant languages (Swahili, Burmese). Target-language fine-tuning (with even a few hundred examples) substantially narrows the gap.
- "How do you evaluate cross-lingual transfer?" — XTREME benchmark covers 9 tasks across 40 languages: sentence classification (XNLI), sentence-pair tasks (PAWS-X), structured prediction (POS tagging, NER), and retrieval (BUCC, Tatoeba). XTREME-R adds reading comprehension (XQuAD, MLQA, TyDiQA).
- "What are language-specific adapters and how do they help?" — Adapters are small task/language-specific modules inserted into a frozen multilingual model. Each language has its own adapter parameters, while the base model remains shared. This mitigates the curse of multilinguality by dedicating capacity per language without retraining the full model.

## Cross-Lingual Evaluation

| Benchmark | Tasks | Languages | Metric |
|---|---|---|---|
| XNLI | Natural language inference | 15 | Accuracy |
| PAWS-X | Paraphrase detection | 7 | Accuracy |
| XQuAD | Extractive QA | 10 | F1 / EM |
| MLQA | Extractive QA | 7 | F1 / EM |
| TyDiQA | Typologically diverse QA | 11 | F1 / EM |
| BUCC | Bitext retrieval | 5 | Precision@K |
| Tatoeba | Sentence retrieval | 122 | Accuracy |
| WikiANN | NER | 40 | F1 |
| UDPOS | POS tagging | 12 | Accuracy |

## Common Mistakes & Misconceptions

- **Mistake:** Assuming zero-shot transfer works equally well for all languages. Performance drops significantly for languages with different word order (SOV vs. SVO), scripts, or typological features not well-represented in the training data. Always validate on the target language.
- **Mistake:** Using the same tokenizer across languages without considering script differences. XLM-R's SentencePiece tokenizer handles all scripts, but some languages (especially with complex morphology) may have very different average tokenization lengths, affecting max-length truncation.
- **Mistake:** Training multilingual models with uniform data sampling. Languages with more data dominate the loss. Temperature-based sampling (smoothing the distribution) helps low-resource languages get sufficient training signal. XLM-R uses temperature = 5 to upweight low-resource languages.
- **Mistake:** Not differentiating between translation-based and cross-lingual transfer approaches. Translation-based methods are bottlenecked by translation quality; cross-lingual transfer is bottlenecked by representation alignment. The right choice depends on the languages and available translation resources.
- **Mistake:** Treating cross-lingual transfer as a zero-shot problem when small amounts of target-language data are available. Few-shot fine-tuning on 100-1000 target-language examples dramatically improves performance. Always collect some target-language data when possible.

## Connections

- **[BERT Family](../language-models/bert-family.md)**: mBERT is the multilingual extension of BERT, using the same architecture and masked language modeling objective but trained on 104 languages simultaneously.
- **[Machine Translation](machine-translation.md)**: Translation-based cross-lingual NLP pipelines machine translation into the NLP workflow. Multilingual models also improve machine translation through shared representations.
- **[Sequence-to-Sequence Models](sequence-to-sequence.md)**: Multilingual seq2seq models (M2M-100, NLLB) translate directly between 100+ languages without English as a pivot.
- **[Named Entity Recognition](named-entity-recognition.md)**: Cross-lingual NER is a testbed for multilingual transfer — WikiANN provides NER annotations for 40 languages, and zero-shot transfer from English NER to other languages is a standard evaluation.
- **[Subword Methods](../text-preprocessing/subword-methods.md)**: SentencePiece BPE tokenization enables multilingual models by learning a shared subword vocabulary across all languages.
- **[Question Answering](question-answering.md)**: Multilingual QA benchmarks (XQuAD, MLQA, TyDiQA) evaluate cross-lingual reading comprehension.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does mBERT achieve cross-lingual transfer without parallel data?", "options": ["It uses Google Translate during training", "mBERT is trained on 104 languages simultaneously with a shared BPE vocabulary and masked language modeling, learning a shared representation space where semantically similar sentences in different languages have similar representations", "It requires parallel sentences for training", "It uses a separate encoder for each language"], "correct": 1, "explanation": "mBERT has no explicit cross-lingual alignment objective. Cross-lingual transfer emerges from the shared BPE vocabulary (common subwords across languages) and joint MLM training — the model learns language-agnostic representations by predicting masked tokens in a multilingual context."}, {"question": "What is the curse of multilinguality in XLM-R?", "options": ["Adding more languages always improves performance", "As more languages are added, per-language performance drops because model capacity is spread thinner across languages", "The curse only affects high-resource languages", "XLM-R is immune to performance degradation with more languages"], "correct": 1, "explanation": "XLM-R shows a clear inverse relationship between number of languages and per-language performance. English F1 drops from ~93 (monolingual RoBERTa) to ~88 (XLM-R with 100 languages). Solutions include model scaling (larger models can handle more languages) and language-specific adapters."}, {"question": "How does XLM-R differ from mBERT in training data?", "options": ["They use identical training data", "XLM-R uses 2.5TB of CommonCrawl data (cleaned web crawl) across 100 languages, while mBERT uses Wikipedia text (~60GB) across 104 languages", "XLM-R uses less data than mBERT", "mBERT uses more languages than XLM-R"], "correct": 1, "explanation": "XLM-R&#39;s training data is ~40x larger than mBERT&#39;s (2.5TB vs. ~60GB) and drawn from CommonCrawl (web text, varied domains) instead of Wikipedia (encyclopedic, formal). This significantly improves cross-lingual transfer, especially for informal text and low-resource languages."}, {"question": "What is temperature-based sampling in multilingual model training?", "options": ["It controls the model generation temperature", "Temperature-based sampling smoothes the language distribution during training, upweighting low-resource languages so they receive sufficient training signal despite having less data", "It measures model temperature during training", "It is only used for inference, not training"], "correct": 1, "explanation": "Without temperature sampling, the model would spend nearly all training on the largest languages (English, Chinese, Russian). XLM-R uses temperature T=5 to flatten the language distribution: examples from low-resource languages are upsampled so each language gets meaningful training signal. T=0.3 does the opposite, upweighting high-resource languages."}, {"question": "What benchmark evaluates cross-lingual transfer across 9 tasks and 40 languages?", "options": ["GLUE", "SuperGLUE", "XTREME", "SQuAD"], "correct": 2, "explanation": "XTREME (Cross-lingual TRansfer Evaluation of Multilingual Encoders) covers sentence classification (XNLI), sentence-pair tasks (PAWS-X), structured prediction (POS, NER), and retrieval (BUCC, Tatoeba) across 40 languages. XTREME-R extends this with reading comprehension (XQuAD, MLQA, TyDiQA)."}]'></div>

<div class="flashcard-deck" data-deck-id="multilingual-nlp" data-cards='[
  {"front": "How does mBERT achieve cross-lingual transfer without parallel data?", "back": "Shared BPE vocabulary + joint MLM training on 104 languages. The shared representation space emerges from joint prediction."},
  {"front": "What is the curse of multilinguality?", "back": "Per-language performance drops as more languages are added because model capacity is spread thinner across languages."},
  {"front": "How does XLM-R differ from mBERT?", "back": "More data (2.5TB CommonCrawl vs. Wikipedia), more languages, larger vocabulary (250K vs. 110K), RoBERTa-style training."},
  {"front": "What is temperature-based sampling in multilingual training?", "back": "Flattens the language distribution to upweight low-resource languages during training (XLM-R uses T=5)."},
  {"front": "What is the XTREME benchmark?", "back": "Evaluates cross-lingual transfer on 9 tasks (classification, structured prediction, retrieval) across 40 languages."},
  {"front": "What are language-specific adapters?", "back": "Small language-specific modules inserted into a frozen multilingual model. Each language gets dedicated capacity without retraining the full model."}
]'></div>

