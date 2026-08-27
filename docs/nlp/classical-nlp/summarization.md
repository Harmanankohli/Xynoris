---
title: "Summarization"
tags:
  - nlp
  - classical-nlp
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Summarization

Extractive and abstractive text summarization, ROUGE evaluation, and modern transformer-based approaches for text summarization.

## TL;DR

Text summarization compresses a document into a shorter version preserving key information. Two paradigms dominate: extractive summarization (selects existing sentences from the source) and abstractive summarization (generates novel sentences, potentially using different words). Extractive methods use sentence scoring (TextRank, BERT-based sentence embeddings) and are factual by construction. Abstractive methods use sequence-to-sequence models (BART, T5, PEGASUS) and can produce more fluent summaries but risk hallucination. ROUGE (Recall-Oriented Understudy for Gisting Evaluation) measures n-gram overlap between system and reference summaries. For most applications, fine-tuned BART or T5 provide the best balance of fluency and faithfulness.

## Intuition

Think of extractive summarization as reading a textbook chapter and highlighting the most important sentences with a yellow marker. You don't add anything — you just select. Abstractive summarization is like telling a friend what the chapter was about in your own words — you synthesize, paraphrase, and condense. Extractive is safer (nothing hallucinated) but can be choppy. Abstractive reads more naturally but might get details wrong. ROUGE is like checking your summary against a teacher's official summary by counting how many key words and phrases overlap.

```mermaid
graph TD
    A["Source Document"] --> B{Summarization Type}
    B --> C["Extractive"]
    B --> D["Abstractive"]
    C --> E["Score sentences"]
    E --> F["Select top-k<br/>sentences"]
    F --> G["Extractive Summary"]
    D --> H["Encoder-Decoder<br/>Model (BART/T5)"]
    H --> I["Generate tokens<br/>autoregressively"]
    I --> J["Abstractive Summary"]
    G --> K["ROUGE Evaluation"]
    J --> K

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Extractive Summarization

**TextRank:** An unsupervised graph-based method. Sentences are nodes; edge weights represent lexical similarity (e.g., TF-IDF cosine similarity between sentence vectors). PageRank is applied to score sentences:

$$ \text{Score}(S_i) = (1 - d) + d \cdot \sum_{S_j \in \text{Neighbors}(S_i)} \frac{w_{ji}}{\sum_{S_k \in \text{Neighbors}(S_j)} w_{jk}} \text{Score}(S_j) $$

???+ eli5 "🧸 Explain Like I'm 5"
    TextRank treats sentences like web pages. Two sentences that share many words link to each other
    with weight w_ji. A sentence's importance Score(S_i) is the sum of votes from its neighbors,
    where each neighbor's vote is proportional to its own importance. The damping factor d (0.85)
    means 85% of a sentence's score comes from neighbors and 15% comes "for free" — preventing
    isolated sentences from scoring zero. After many rounds of this, the most central sentences
    (those connected to many other important sentences) rise to the top and get included in the
    summary.

where $d$ is the damping factor (typically 0.85) and $w_{ji}$ is the similarity between sentences $S_j$ and $S_i$.

**BERT-based Extractive:** Encode sentences using BERT (often Sentence-BERT), compute similarity with the document embedding, and select the top-$k$ most representative sentences. Some approaches formulate it as a binary classification (include/exclude) for each sentence using a classifier head.

### Abstractive Summarization

Abstractive summarization is typically framed as a sequence-to-sequence task. The model is trained to maximize:

$$ \mathcal{L} = -\sum_{t=1}^{T} \log P(y_t | y_{<t}, \mathbf{x}) $$


where $\mathbf{x}$ is the source document and $\mathbf{y}$ is the reference summary.

**BART** uses a denoising autoencoder: the encoder receives a corrupted version of the document (text infilling: spans are replaced with a [MASK] token), and the decoder reconstructs the original text. Fine-tuning for summarization replaces the reconstruction objective with the standard cross-entropy against reference summaries.

**PEGASUS** introduces a gap-sentence generation pre-training objective: entire sentences are masked in the encoder input, and the decoder must generate them. This is structurally similar to summarization.

### ROUGE Evaluation

ROUGE-N measures n-gram overlap:

$$ \text{ROUGE-N} = \frac{\sum_{S \in \text{RefSum}} \sum_{\text{gram}_n \in S} \text{Count}_{\text{match}}(\text{gram}_n)}{\sum_{S \in \text{RefSum}} \sum_{\text{gram}_n \in S} \text{Count}(\text{gram}_n)} $$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to count how many n-word chunks in your summary also appear in the reference summary, then divide by the total number of n-word chunks in the reference — a form of recall. **RefSum** is the human-written reference summary (the "answer key"). **Count_match(gram_n)** counts how many times a particular n-gram appears in both your summary and the reference. **Count(gram_n)** counts the total occurrences in the reference only. ROUGE-1 (unigrams) captures word overlap; ROUGE-2 (bigrams) captures phrasing overlap; ROUGE-L uses the longest common subsequence for sentence-level fluency.

ROUGE-L uses the longest common subsequence (LCS) between system and reference summaries:

$$ R_{\text{lcs}} = \frac{\text{LCS}(\text{sys}, \text{ref})}{|\text{ref}|}, \quad P_{\text{lcs}} = \frac{\text{LCS}(\text{sys}, \text{ref})}{|\text{sys}|}, \quad F_{\text{lcs}} = \frac{(1 + \beta^2) R_{\text{lcs}} P_{\text{lcs}}}{R_{\text{lcs}} + \beta^2 P_{\text{lcs}}} $$

In plain terms, this gives the quantity the next section builds on.



### Handling Hallucination

Abstractive models sometimes generate facts not present in the source. Mitigation strategies:

1. **Entity-level faithfulness metrics** — Check whether entities in the summary appear in the source.
2. **Factual consistency classifiers** — Train a model to classify whether a summary is faithful to the source.
3. **Constrained decoding** — Force the decoder to copy from the source using pointing mechanisms.
4. **Contrastive learning** — Train with positive (faithful) and negative (unfaithful) summary pairs.

## Key Equations

### Transformer Summarization Loss

Standard cross-entropy with label smoothing for better generalization:

$$ \mathcal{L} = -\sum_{t=1}^{T} \sum_{v=1}^{V} q_{t,v} \log P(y_t = v | y_{<t}, \mathbf{x}) $$

where $q_{t,v}$ is the smoothed target distribution: $q_{t,y_t} = 1 - \epsilon + \epsilon/V$ for the correct token and $q_{t,v} = \epsilon/V$ for all others.

### Compression Ratio

A practical metric: the ratio of summary length to source length. For news summarization, typical ratios are 5-15% of the source.

$$ \text{Compression} = 1 - \frac{|\text{summary}|}{|\text{source}|} $$

???+ eli5 "🧸 Explain Like I'm 5"
    The cross-entropy loss with label smoothing trains the summarizer to predict each next summary
    token. Instead of putting all probability mass on the correct word (which makes the model
    overconfident), label smoothing spreads a small fraction ε/V across all V vocabulary words.
    q_{t,y_t} = 1-ε+ε/V for the right word and ε/V for every other word. The model learns to be
    confident but not certain. Compression ratio just measures how much shorter the summary is:
    0.9 means the summary is 10% of the original length. Higher compression is more aggressive;
    news summaries aim for 5-15% of the source length.

## Code Implementation

### TextRank Extractive Summarization

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from networkx import Graph, pagerank

def textrank_extractive(text, top_k=3):
    sentences = text.split('. ')
    if len(sentences) <= top_k:
        return text

    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf = vectorizer.fit_transform(sentences)
    sim_matrix = cosine_similarity(tfidf)

    graph = Graph()
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            if sim_matrix[i][j] > 0:
                graph.add_edge(i, j, weight=sim_matrix[i][j])

    scores = pagerank(graph, weight='weight')
    ranked = sorted(scores, key=scores.get, reverse=True)
    selected = sorted(ranked[:top_k])

    return '. '.join(sentences[i] for i in selected)
```

### Abstractive Summarization with BART (HuggingFace)

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "facebook/bart-large-cnn"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

article = """The tower is 324 meters tall and was built in 1889.
It was originally intended as a temporary structure for the World's Fair.
Today, the Eiffel Tower is one of the most visited monuments in the world,
attracting nearly 7 million visitors annually."""

inputs = tokenizer(article, return_tensors="pt", max_length=1024, truncation=True)
summary_ids = model.generate(
    inputs.input_ids,
    num_beams=4,
    max_length=150,
    min_length=40,
    length_penalty=2.0,
    no_repeat_ngram_size=3,
    early_stopping=True,
)
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
# "The Eiffel Tower is 324 meters tall and was built in 1889. It was originally
# intended as a temporary structure for the World's Fair. It now attracts
# nearly 7 million visitors annually."
```

### ROUGE Evaluation

```python
from rouge_score import rouge_scorer

reference = "Paris is the capital of France and a major European city."
hypothesis = "France's capital Paris is a major European city."

scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
scores = scorer.score(reference, hypothesis)

print(f"ROUGE-1: {scores['rouge1'].fmeasure:.3f}")
print(f"ROUGE-2: {scores['rouge2'].fmeasure:.3f}")
print(f"ROUGE-L: {scores['rougeL'].fmeasure:.3f}")
```

### Fine-Tuning BART for Summarization

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
from datasets import Dataset

tokenizer = AutoTokenizer.from_pretrained("facebook/bart-base")
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-base")

documents = ["The Eiffel Tower is a famous landmark in Paris."]
summaries = ["The Eiffel Tower is a Paris landmark."]

dataset = Dataset.from_dict({
    "document": documents,
    "summary": summaries
})

def preprocess(batch):
    model_inputs = tokenizer(batch["document"], max_length=1024, truncation=True)
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(batch["summary"], max_length=128, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

dataset = dataset.map(preprocess, batched=True)

args = Seq2SeqTrainingArguments(
    output_dir="./bart-summarization",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    predict_with_generate=True,
    generation_num_beams=4,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
)
trainer.train()
```

## Interview Angle

- "Compare extractive and abstractive summarization. When would you use each?" — Extractive for high-stakes domains (medical, legal) where faithfulness is critical. Abstractive for general-purpose summarization where fluency matters more than exact reproduction.
- "What are the failure modes of abstractive summarization?" — Hallucination (generating facts not in source), factual inconsistency (entity errors), and omission of key information. Entity-level faithfulness checks help detect these.
- "How does ROUGE work and what are its limitations?" — ROUGE-N measures n-gram recall against reference summaries. Limitations: it doesn't capture factual correctness, synonyms are penalized, and summaries with different wording can have low ROUGE despite being good.
- "What pre-training objectives are used for summarization models?" — BART uses text infilling (span masking), PEGASUS uses gap-sentence generation (masking whole sentences), T5 uses span corruption — all adapted for summarization via fine-tuning.
- "How would you build a summarization system for a low-resource domain?" — Use unsupervised extractive methods (TextRank) for a baseline. Generate pseudo-summaries using an LLM for data augmentation. Fine-tune a small model (DistilBART) with the augmented data.
- "How do you evaluate summarization quality beyond ROUGE?" — Factual consistency (entity overlap, NLI-based faithfulness), fluency (grammaticality metrics), and human evaluation for overall quality.
- "What is the role of the length penalty in summarization generation?" — Length penalty (in beam search) controls summary length. A higher penalty encourages longer summaries. The optimal value depends on the desired compression ratio.

## Common Mistakes & Misconceptions

- **Mistake:** Equating ROUGE with quality. ROUGE measures n-gram overlap, not factual correctness. A summary can have high ROUGE and be completely wrong factually.
- **Mistake:** Using abstractive summarization for legal or medical documents where hallucination is unacceptable. Extractive methods guarantee that every word comes from the source.
- **Mistake:** Not tuning the length penalty. Without length normalization, the model produces very short summaries (fewer negative log-probabilities to accumulate).
- **Mistake:** Assuming longer summaries are better. The goal is compression with information preservation. A summary that matches the source length defeats the purpose.
- **Mistake:** Generating multiple summaries without diversity penalties. Without `no_repeat_ngram_size` or diversity penalties, beam search can produce highly repetitive summaries.

## Connections

- **[Sequence-to-Sequence Models](sequence-to-sequence.md)**: Abstractive summarization uses the encoder-decoder architecture with attention.
- **[Machine Translation](machine-translation.md)**: Early summarization models borrowed heavily from NMT architectures and evaluation methods.
- **[Evaluation Metrics](../evaluation/bleu-rouge.md)**: ROUGE is the standard evaluation metric for summarization, adapted from BLEU for machine translation.
- **[BERT Family](../language-models/bert-family.md)**: BERT embeddings are used for extractive summarization (sentence scoring) and as the backbone for BART.
- **[Named Entity Recognition](named-entity-recognition.md)**: NER is essential for entity-level faithfulness evaluation in abstractive summarization.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between extractive and abstractive summarization?", "options": ["Extractive is always better than abstractive", "Extractive selects existing sentences from the source; abstractive generates novel text that may rephrase or synthesize information", "Extractive requires deep learning; abstractive does not", "Abstractive produces shorter summaries"], "correct": 1, "explanation": "Extractive summarization picks existing sentences. Abstractive generates new sentences, allowing paraphrasing and synthesis but risking hallucination of information not in the source."}, {"question": "What does ROUGE measure?", "options": ["The fluency of generated text", "N-gram overlap between a system summary and reference summary, primarily measuring recall", "The compression ratio of the summary", "The factual accuracy of the summary"], "correct": 1, "explanation": "ROUGE (Recall-Oriented Understudy for Gisting Evaluation) counts matching n-grams between system and reference summaries. ROUGE-1 measures unigram overlap; ROUGE-2 measures bigram overlap; ROUGE-L uses longest common subsequence."}, {"question": "What is the main failure mode of abstractive summarization?", "options": ["Summaries are too long", "Hallucination — generating facts or entities not present in the source document", "Model training is too slow", "Extractive methods always outperform abstractive"], "correct": 1, "explanation": "Abstractive models can generate fluent-sounding text that includes information not supported by the source document. This makes them unsuitable for high-stakes domains without factual consistency verification."}, {"question": "What pre-training objective does BART use that makes it suitable for summarization?", "options": ["Masked language modeling like BERT", "Text infilling: corrupting the source by masking spans and training the model to reconstruct the original text", "Next sentence prediction", "Contrastive learning"], "correct": 1, "explanation": "BART combines a bidirectional encoder (like BERT) with an autoregressive decoder (like GPT). The denoising objective (text infilling) teaches the model to understand and reconstruct text, which transfers well to summarization."}, {"question": "What is the role of the length penalty in beam search for summarization?", "options": ["It limits the vocabulary size", "It controls summary length by biasing the search toward shorter or longer sequences, preventing very brief summaries that skip important content", "It penalizes using the same word twice", "It has no effect on the output"], "correct": 1, "explanation": "Without length normalization or a length penalty, beam search favors very short summaries because they accumulate fewer negative log-probability scores from the decoder."}]'></div>

<div class="flashcard-deck" data-deck-id="summarization" data-cards='[
  {"front": "What is the difference between extractive and abstractive summarization?", "back": "Extractive selects existing sentences from the source. Abstractive generates novel text, allowing synthesis but risking hallucination."},
  {"front": "What does ROUGE measure?", "back": "N-gram recall against reference summaries. ROUGE-1 (unigram), ROUGE-2 (bigram), ROUGE-L (longest common subsequence)."},
  {"front": "What is the main failure mode of abstractive summarization?", "back": "Hallucination — generating entities or facts not present in the source document. Entity-level faithfulness checks help detect this."},
  {"front": "What is TextRank for extractive summarization?", "back": "An unsupervised graph-based method. Sentences are nodes with similarity-weighted edges. PageRank scores determine which sentences to select."},
  {"front": "What pre-training objective does BART use?", "back": "Text infilling: spans of text are masked, and the decoder must reconstruct the original sequence. This denoising objective transfers well to summarization."},
  {"front": "Why is ROUGE insufficient for evaluating summarization quality?", "back": "ROUGE measures n-gram overlap, not factual correctness. A high-ROUGE summary can contain factual errors or hallucinations."}
]'></div>

