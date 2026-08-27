---
title: "Question Answering"
tags:
  - nlp
  - classical-nlp
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Question Answering

Extractive and abstractive QA approaches, SQuAD-style reading comprehension, and open-domain question answering systems.

## TL;DR

Question answering (QA) systems automatically answer questions posed in natural language. Two main paradigms exist: extractive QA (select a span from a given passage as the answer) and abstractive QA (generate a novel answer using a language model). The SQuAD dataset established the extractive QA benchmark, driving innovations in span prediction and span scoring. Open-domain QA combines a retriever (efficiently finding relevant passages from a large corpus) with a reader (extracting the answer from retrieved passages), following the retrieval-augmented generation (RAG) pattern. Modern LLMs have shifted the field toward generative QA, but extractive QA remains important for factuality-critical applications.

## Intuition

Think of extractive QA as an open-book exam — you're given a passage and a question, and you must highlight the exact sentence or phrase that answers it. The model reads the passage, reads the question, then predicts a start and end token in the passage. Abstractive QA is a closed-book exam — you must generate the answer from memory (what the model learned during training). Open-domain QA is like having a librarian (retriever) who quickly pulls relevant books from the shelves whenever you ask a question, and a reader who finds the exact answer in those books.

```mermaid
graph TD
    A["Question + Context"] --> B{QA Paradigm}
    B --> C["Extractive QA"]
    B --> D["Abstractive QA"]
    B --> E["Open-Domain QA"]
    C --> F["Predict start/end span<br/>in the passage"]
    D --> G["Generate answer text<br/>using language model"]
    E --> H["Retriever finds<br/>relevant passages"]
    H --> I["Reader extracts<br/>answer from passages"]
    F --> J["Final answer"]
    G --> J
    I --> J

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Extractive QA (SQuAD-Style)

Given a passage $P$ and a question $Q$, the model predicts a start token $s$ and an end token $e$ in the passage. The answer is the subsequence $P[s:e]$.

Using BERT, the passage and question are concatenated with special tokens:

$$ \text{Input} = [\text{CLS}] \; Q \; [\text{SEP}] \; P \; [\text{SEP}] $$


The final hidden states of the BERT encoder are projected through two linear layers to produce start and end logits for each token position:

$$ s_i = W_s \cdot h_i + b_s, \qquad e_i = W_e \cdot h_i + b_e $$


The probability that token $i$ is the start position is:

$$ P_{\text{start}}(i) = \frac{\exp(s_i)}{\sum_{j} \exp(s_j)} $$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is that each token in the passage gets two scores: one for "how likely is this the first word of the answer?" and one for "how likely is this the last word of the answer?" **h_i** is BERT's representation of token **i** — a vector of numbers encoding the token's meaning in context of both the question and passage. **W_s** is a learned linear layer that reads that vector and produces a single number: the start score. A high start score **s_i** means the model thinks token **i** is the beginning of the answer. The softmax turns the raw scores into probabilities that sum to 1 over all tokens. The highest-probability start and end positions define the answer span.

During training, the loss is the sum of cross-entropy for start and end positions:

$$ \mathcal{L} = -\log P_{\text{start}}(s^*) - \log P_{\text{end}}(e^*) $$

In plain terms, this gives the quantity the next section builds on.



### Abstractive QA

Abstractive QA generates answers token by token, conditioned on the question and optionally on retrieved context. Modern approaches use encoder-decoder (T5, BART) or decoder-only (GPT) models. The loss is standard cross-entropy:

$$ \mathcal{L} = -\sum_{t} \log P(y_t | y_{<t}, Q, C) $$


where $C$ is optional context (retrieved passages).

### Open-Domain QA

Open-domain QA decomposes into two stages:

1. **Retriever** — Given question $Q$, retrieve top-$k$ relevant passages $D_1, \dots, D_k$ from a large corpus. BM25 (sparse) and Dense Passage Retrieval (DPR, dense) are common approaches.

2. **Reader** — Given $Q$ and each retrieved $D_i$, extract or generate the answer. The reader must aggregate predictions across multiple passages, often via:

$$ P(a | Q) = \sum_{i=1}^{k} P(a | Q, D_i) \cdot P(D_i | Q) $$

???+ eli5 "🧸 Explain Like I'm 5"
    The retriever finds k relevant passages and scores each one P(D_i|Q) — how likely this passage
    answers the question. The reader then checks each passage and estimates P(a|Q, D_i) — how likely
    answer a is given this passage. Multiplying them together gives "how likely is a, if this passage
    is the source?" Summing over all k passages combines their evidence: if multiple passages all
    point to the same answer, that answer gets high cumulative probability. This is marginalization
    over which passage was actually the source.

where $P(D_i | Q)$ is the retriever's relevance score (e.g., DPR similarity).

### Dense Passage Retrieval (DPR)

DPR uses dual encoders: one BERT-based encoder for questions ($E_Q$) and another for passages ($E_P$). Passages are pre-indexed. At inference:

$$ \text{score}(Q, D_i) = \cos(E_Q(Q), E_P(D_i)) $$


Top-$k$ passages are retrieved via maximum inner product search (MIPS).

## Key Equations

### Span Selection Loss

The model jointly optimizes start and end position prediction:

$$ \mathcal{L} = -\log \frac{\exp(s_{s^*})}{\sum_j \exp(s_j)} - \log \frac{\exp(e_{e^*})}{\sum_j \exp(e_j)} $$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to make the model put high scores on the correct start and end tokens while pushing down scores on all other tokens — two separate competitions, one for the first word and one for the last word. Taking the sum of the two negative log-probabilities treats start prediction and end prediction as two equally important tasks. The model learns that a token with high start score but low end score (or vice versa) still gets penalized — both predictions must be correct.

### Exact Match (EM) and F1 (SQuAD Metrics)

**Exact Match (EM):** 1 if the predicted answer matches the ground truth exactly (after normalization), 0 otherwise.

**F1:** Token-level precision, recall, and F1 between predicted and ground truth answer tokens:

$$ P = \frac{|\text{pred} \cap \text{gold}|}{|\text{pred}|}, \quad R = \frac{|\text{pred} \cap \text{gold}|}{|\text{gold}|}, \quad F_1 = \frac{2PR}{P+R} $$

???+ eli5 "🧸 Explain Like I'm 5"
    For Exact Match EM and F1 SQuAD Metrics, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


SQuAD reports both EM and F1 scores, averaged across all questions.

### Retrieval Score (DPR)


This equation gives the formal version of the idea in Retrieval Score DPR.

$$ P(D_i | Q) = \frac{\exp(\cos(E_Q(Q), E_P(D_i)))}{\sum_{j=1}^{N} \exp(\cos(E_Q(Q), E_P(D_j)))} $$

???+ eli5 "🧸 Explain Like I'm 5"
    For Retrieval Score DPR, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


## Code Implementation

### Extractive QA with BERT (HuggingFace)

```python
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
import torch

model_name = "bert-large-uncased-whole-word-masking-finetuned-squad"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForQuestionAnswering.from_pretrained(model_name)

question = "What is the capital of France?"
passage = "France is a country in Western Europe. Its capital is Paris, which is known for the Eiffel Tower."

inputs = tokenizer(question, passage, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)

# Get start and end scores
start_logits = outputs.start_logits
end_logits = outputs.end_logits

# Get the most likely span
start_idx = torch.argmax(start_logits)
end_idx = torch.argmax(end_logits)

answer_tokens = inputs.input_ids[0][start_idx:end_idx+1]
answer = tokenizer.decode(answer_tokens)
# "Paris"
```

### Dense Passage Retrieval (DPR)

```python
from transformers import DPRQuestionEncoder, DPRContextEncoder
from transformers import AutoTokenizer
import torch
import faiss
import numpy as np

# Initialize DPR encoders
q_encoder = DPRQuestionEncoder.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
c_encoder = DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")
tokenizer = AutoTokenizer.from_pretrained("facebook/dpr-question_encoder-single-nq-base")

# Pre-encode passages (done once, offline)
passages = ["Paris is the capital of France.", "London is the capital of the UK."]
passage_embeddings = []
for p in passages:
    inputs = tokenizer(p, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        emb = c_encoder(**inputs).pooler_output
    passage_embeddings.append(emb.numpy())
index = faiss.IndexFlatIP(768)
index.add(np.vstack(passage_embeddings))

# Encode question and search
question = "What is the capital of France?"
q_inputs = tokenizer(question, return_tensors="pt")
with torch.no_grad():
    q_emb = q_encoder(**q_inputs).pooler_output.numpy()

D, I = index.search(q_emb, k=2)
# Returns indices of most relevant passages
```

### Open-Domain QA Pipeline

```python
from transformers import pipeline

# Using a pre-built RAG pipeline
qa_pipeline = pipeline("question-answering", model="deepset/roberta-base-squad2")

context = "France is a country in Western Europe. Its capital is Paris."
result = qa_pipeline(question="What is the capital of France?", context=context)
# {'score': 0.98, 'start': 47, 'end': 52, 'answer': 'Paris'}
```

## Interview Angle

- "Compare extractive and abstractive QA. When would you use each?" — Extractive for factuality-critical applications (legal, medical) where hallucination is unacceptable. Abstractive for conversational systems where the answer may not be a span in the source.
- "How does open-domain QA differ from reading comprehension?" — Reading comprehension assumes the passage is given. Open-domain QA must first retrieve relevant passages from a large corpus, making it a retrieval + reading pipeline.
- "What metrics are used for QA evaluation and why is EM useful?" — Exact Match (strict) and F1 (token overlap). EM is very strict — it punishes rephrasing. F1 is more lenient, measuring token-level overlap.
- "How does Dense Passage Retrieval work?" — Dual encoders (question encoder and passage encoder) trained on question-passage pairs. Similarity is measured via dot product or cosine similarity.
- "How do you handle questions where the answer spans multiple sentences or is not a contiguous span?" — Multi-span prediction, answer aggregation across passages, or switch to abstractive QA for non-contiguous answers.
- "What are the failure modes of extractive QA?" — No-answer questions (model extracts something anyway), multi-entity questions, questions requiring reasoning across multiple sentences.
- "How do you deal with unanswerable questions?" — SQuAD 2.0 adds unanswerable questions. Models predict a [CLS] span (empty answer) if the probability of any span is below a threshold. A separate no-answer classifier can also be used.

## Common Mistakes & Misconceptions

- **Mistake:** Treating QA as a solved problem. Even SQuAD 2.0 has significant headroom on adversarial examples and multi-hop questions.
- **Mistake:** Using extractive QA when the answer requires synthesis across multiple passages. Extractive QA cannot compose information from different sources.
- **Mistake:** Ignoring the retriever in open-domain QA. Many QA failures are retrieval failures, not reader failures. Improving retrieval often helps more than improving the reader.
- **Mistake:** Reporting only EM without F1. EM is extremely strict — a missing period or extra space counts as wrong. Report both.
- **Mistake:** Using a single passage for answer extraction when multiple passages may contain complementary information. Aggregate across passages with confidence weighting.

## Connections

- **[BERT Family](../language-models/bert-family.md)**: BERT's architecture with start/end logit heads is the standard approach for extractive QA.
- **[Sequence-to-Sequence Models](sequence-to-sequence.md)**: Abstractive QA uses the encoder-decoder paradigm to generate answers.
- **[Machine Translation](machine-translation.md)**: Early QA systems borrowed attention mechanisms from NMT.
- **[Named Entity Recognition](named-entity-recognition.md)**: NER helps identify candidate entities in passages, useful for entity-focused questions.
- **[Evaluation Metrics](../evaluation/bleu-rouge.md)**: BLEU and ROUGE for abstractive QA evaluation, alongside EM and F1 for extractive.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the difference between extractive and abstractive QA?", "options": ["They are the same thing", "Extractive selects a span from the passage as the answer; abstractive generates new text as the answer, allowing synthesis and rephrasing", "Extractive requires a retriever; abstractive does not", "Abstractive always uses BERT"], "correct": 1, "explanation": "Extractive QA identifies a contiguous span in the source text. Abstractive QA generates answer text, which may not appear verbatim in the passage. Extractive is more factual; abstractive is more flexible."}, {"question": "What does the SQuAD 2.0 dataset add compared to SQuAD 1.1?", "options": ["More languages", "Unanswerable questions, where no span in the passage correctly answers the question", "Image-based questions", "Multiple-choice questions"], "correct": 1, "explanation": "SQuAD 2.0 (~100K questions) adds unanswerable questions that look answerable but have no supporting span. Models must predict no answer or output an empty span when no valid answer exists."}, {"question": "What are the two components of an open-domain QA system?", "options": ["Question encoder and answer decoder", "Retriever (finds relevant passages from a large corpus) and Reader (extracts/generates the answer from retrieved passages)", "Tokenizer and model", "Trainer and evaluator"], "correct": 1, "explanation": "Open-domain QA decomposes into retriever (efficient corpus search) and reader (answer extraction from retrieved passages). The retriever typically uses BM25 or dense retrieval (DPR)."}, {"question": "Why is Exact Match (EM) a stricter metric than F1 in QA?", "options": ["EM is calculated on GPUs, F1 on CPUs", "EM requires the prediction to match the ground truth exactly (character for character), while F1 measures token overlap and is forgiving of rephrasing or partial matches", "EM is stricter because it uses a larger dataset", "EM is not used in practice"], "correct": 1, "explanation": "EM is binary: 1 if identical, 0 otherwise. F1 computes precision and recall of predicted tokens vs. ground truth tokens, allowing partial credit for overlapping but inexact answers."}, {"question": "What is Dense Passage Retrieval (DPR)?", "options": ["A passage clustering algorithm", "A dual-encoder approach using BERT-based encoders for questions and passages, trained to maximize dot-product similarity between relevant pairs", "A method for compressing passages", "A type of answer reader"], "correct": 1, "explanation": "DPR uses two BERT encoders: E_Q for questions and E_P for passages. Passage embeddings are pre-indexed. At inference, the question is encoded and the top-k most similar passages are retrieved via maximum inner product search."}]'></div>

<div class="flashcard-deck" data-deck-id="question-answering" data-cards='[
  {"front": "What is the difference between extractive and abstractive QA?", "back": "Extractive selects a span from the passage as the answer. Abstractive generates new text, allowing synthesis and rephrasing."},
  {"front": "What are the two components of open-domain QA?", "back": "Retriever (finds relevant passages from a large corpus) and Reader (extracts/generates the answer from retrieved passages)."},
  {"front": "How does BERT perform extractive QA?", "back": "Question and passage are concatenated with [CLS] and [SEP] tokens. Two linear layers predict start and end logits for each token in the passage."},
  {"front": "What is Dense Passage Retrieval (DPR)?", "back": "Dual BERT encoders for questions and passages trained on question-passage pairs. Similarity via dot product. Pre-embedded passages enable efficient retrieval."},
  {"front": "What does SQuAD 2.0 add over SQuAD 1.1?", "back": "Unanswerable questions where no valid span exists in the passage. Models must detect and abstain from unanswerable questions."},
  {"front": "What metrics are used for QA evaluation?", "back": "Exact Match (strict character-level match) and F1 (token-level precision/recall overlap between prediction and ground truth)."}
]'></div>

