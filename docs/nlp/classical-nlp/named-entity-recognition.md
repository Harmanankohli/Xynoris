---
title: "Named Entity Recognition"
tags:
  - nlp
  - classical-nlp
  - named-entity-recognition
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Named Entity Recognition

The task of identifying and classifying named entities in text — people, organizations, locations, dates, and other proper nouns. NER is a foundational building block for information extraction, question answering, and knowledge graph construction.

## TL;DR

NER is a sequence labeling task: given a sequence of tokens, assign each token a label indicating whether it's part of a named entity and what type of entity it is. Classical approaches use BIO tagging with CRFs or HMMs. Modern approaches use BiLSTM-CRF or fine-tuned transformers (BERT, SpaCy). The BIO scheme marks the Beginning, Inside, and Outside of entity spans. Evaluation uses entity-level F1 (exact match of span boundaries and type).

## Intuition

Think of NER as highlighting a document with different colored markers. You read the text and mark every person's name in blue, every company in green, every location in yellow. The challenge is knowing where an entity starts, where it ends, and what type it is — especially when entities are multi-word ("Barack Obama", "New York City") or ambiguous ("Apple" the company vs. "apple" the fruit).

```mermaid
graph LR
    A["Barack Obama visited New York"] --> B["B-PER I-PER O B-LOC I-LOC"]
    B --> C["Entity 1: Barack Obama (PER)"]
    B --> D["Entity 2: New York (LOC)"]
```

## How It Works

### BIO Tagging Scheme

The standard approach for converting entity spans into per-token labels:

- **B-XXX**: Beginning of an entity of type XXX
- **I-XXX**: Inside (continuation) of an entity of type XXX
- **O**: Outside any entity

```text
Token:   Barack  Obama  visited  New    York   City   on  Monday
BIO:     B-PER  I-PER  O        B-LOC  I-LOC  I-LOC  O   B-DATE
```

**Variants:**
- **BIO2** (same as BIO): Standard
- **BIOES/BMES**: Adds End (E) and Single (S) tags. "S-PER" for a single-token entity, "E-PER" for the last token. Often improves performance because the model gets explicit boundary signals.

### Classical Approaches

**Feature-based + CRF (Conditional Random Field):**

The pipeline:
1. For each token, extract features: word itself, prefix/suffix, POS tag, whether it's capitalized, surrounding words
2. Train a CRF that models the conditional probability of the label sequence given the feature sequence:

$$P(\mathbf{y} | \mathbf{x}) = \frac{1}{Z(\mathbf{x})} \exp\left(\sum_{t=1}^{T} \sum_k \lambda_k f_k(y_{t-1}, y_t, \mathbf{x}, t)\right)$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

- $f_k$: feature functions (e.g., "current word is capitalized AND label is B-PER")
- $\lambda_k$: learned weights
- $Z(\mathbf{x})$: normalization constant (partition function)

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a detective connecting clues on a corkboard. Each clue is a **feature function** **f_k** — like "this word starts with a capital letter, so it's probably a name." Each clue gets a **weight** **λ_k** that says how much you trust it. The CRF doesn't just look at one clue at a time; it looks at the whole chain of labels together. The **Z(x)** at the bottom is like a scoreboard that rescales everything so the probabilities add up to 1. The CRF picks the label chain that scores highest across the entire sentence, learning rules like "a person-name tag should not suddenly be followed by a location tag."

The CRF models label transitions explicitly — it can learn that B-PER should not be followed by I-LOC, which a per-token classifier cannot.

### Neural Approaches

**BiLSTM-CRF:**

1. **Embedding layer:** Map each token to a dense vector (pre-trained embeddings + character-level CNN/LSTM)
2. **BiLSTM encoder:** Process the sequence forward and backward, producing contextualized hidden states $h_t = [\overrightarrow{h_t}; \overleftarrow{h_t}]$
3. **CRF decoder:** Instead of independent per-token classification, add a CRF layer that models transition probabilities between labels

The emission score for token $t$ with label $y_t$:

$$E_{t, y_t} = W \cdot h_t + b_{y_t}$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Think of a security guard scanning a line of people and shouting out what they look like — "person," "location," "organization." That shout is the **emission score** **E_{t, y_t}**. It comes from multiplying the person's description vector **h_t** (what the neural network figured out about that word) by a weight matrix **W**, then adding a label-specific bias **b_{y_t}**. A high emission score means the network thinks this word really looks like that particular label. But the CRF layer doesn't rely on these shouts alone — it also checks whether the sequence of shouts makes sense together.

The CRF score for the entire sequence:

$$\text{score}(\mathbf{x}, \mathbf{y}) = \sum_{t=1}^{T} \left( E_{t, y_t} + A_{y_{t-1}, y_t} \right)$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

where $A_{y_{t-1}, y_t}$ is the transition score from label $y_{t-1}$ to $y_t$ (learned matrix).

**Training objective (negative log-likelihood):**

$$\mathcal{L} = -\log P(\mathbf{y} | \mathbf{x}) = -\text{score}(\mathbf{x}, \mathbf{y}) + \log \sum_{\mathbf{y}'} \exp(\text{score}(\mathbf{x}, \mathbf{y}'))$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Imagine scoring a relay race. Each runner gets points based on how well they run (**emission score** **E_{t, y_t}**) AND how smoothly they hand off the baton to the next runner (**transition score** **A_{y_{t-1}, y_t}**). The total **score** adds both up across the whole team. During training, the **loss** **L** pushes the correct label chain to score higher than every wrong chain. It's like saying "the real team should beat every possible lineup." The second term in the loss is a normalizer — it tallies up all the alternative lineups so the math stays balanced.

The partition function is computed efficiently with the forward algorithm (analogous to HMM).

### Transformer-Based NER

Fine-tune a pre-trained model (BERT, RoBERTa) with a token classification head:

1. Pass tokens through the transformer
2. Take the hidden state of the first subword token for each word
3. Add a linear layer + softmax to predict BIO tags

$$P(y_t | \mathbf{x}) = \text{softmax}(W \cdot h_t^{\text{BERT}} + b)$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Think of BERT as a reading comprehension expert. It reads the whole sentence and gives you a rich description of each word — that's **h_t^{BERT}**. To decide the label, you multiply that description by a weight matrix **W**, add a bias **b**, and run **softmax** to turn the raw scores into probabilities that add up to 1. If the word "Apple" in "Apple released a phone" gets high probability for ORG, that's the model saying "I'm pretty confident this is an organization." The trick is using BERT's deep understanding of context — the same word in a different sentence might get a completely different label.

**Key considerations:**
- Use the first subword token's representation when a word is split into multiple subwords
- Often still beneficial to add a CRF layer on top of BERT for enforcing valid label sequences
- Fine-tuning with a small learning rate (2e-5 to 5e-5) is critical to avoid catastrophic forgetting

## Key Equations

### CRF Sequence Score

This score combines how well each token matches its predicted label (emissions) with how likely the label sequence is (transitions), rewarding globally consistent label sequences.

$$\text{score}(\mathbf{x}, \mathbf{y}) = \sum_{t=1}^{T} E_{t, y_t} + \sum_{t=1}^{T} A_{y_{t-1}, y_t}$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

???+ eli5 "🧸 Explain Like I'm 5"
    Picture a board game where you earn points two ways. First, each word you label earns **emission** points based on how well that label fits the word. Second, each transition between consecutive labels earns **transition** points — smooth handoffs like "start of a person name" → "continuation of a person name" earn big bonuses, while weird jumps like "organization" → "inside a date" get penalized. The total **score** is just both pots of points added up. The CRF picks the path through the board that maximizes this combined score.

The emission term scores individual token-label matches, while the transition term enforces label sequence constraints — for example, I-PER should never follow B-LOC.
- $E_{t, y_t}$: emission score (how likely token $t$ has label $y_t$)
- $A_{y_{t-1}, y_t}$: transition score (how likely label $y_{t-1}$ is followed by $y_t$)

### CRF Log-Likelihood

This is the log-probability of the true label sequence, computed as the score of the true sequence minus the log of all possible sequences' scores (the partition function).

$$\log P(\mathbf{y} | \mathbf{x}) = \text{score}(\mathbf{x}, \mathbf{y}) - \log \sum_{\mathbf{y}'} \exp(\text{score}(\mathbf{x}, \mathbf{y}'))$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

Maximizing this objective during training pushes up the score of correct label sequences while suppressing all alternative sequences.

### Viterbi Decoding (Inference)

Viterbi decoding finds the single highest-scoring label sequence, using dynamic programming to avoid enumerating all exponential possibilities.

$$\mathbf{y}^* = \arg\max_{\mathbf{y}} \text{score}(\mathbf{x}, \mathbf{y})$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

Solved with dynamic programming in $O(T \cdot L^2)$ where $T$ is sequence length and $L$ is the number of labels — the algorithm efficiently prunes low-probability paths while constructing the optimal sequence.

### Entity-Level F1

Precision measures what fraction of predicted entities are correct, while recall measures what fraction of gold entities the model found.

$$\text{Precision} = \frac{|\text{predicted entities} \cap \text{gold entities}|}{|\text{predicted entities}|}$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

Recall measures the fraction of gold entities that the model found.

$$\text{Recall} = \frac{|\text{predicted entities} \cap \text{gold entities}|}{|\text{gold entities}|}$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

The F1 score is the harmonic mean of precision and recall.

$$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
<!-- eli5-skip: notation restatement; concept explained in prose above -->

An entity is correct only if both the span boundaries and the entity type match exactly — token-level accuracy is misleading because it gives partial credit for partially correct spans.

## Code Implementation

### SpaCy (Production-Ready)

```python
import spacy

nlp = spacy.load("en_core_web_trf")  # transformer-based
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")

for ent in doc.ents:
    print(f"{ent.text:20s} {ent.label_:10s} {ent.start_char}-{ent.end_char}")
# Apple                ORG        0-5
# U.K.                 GPE        27-31
# $1 billion           MONEY      44-55
```

### HuggingFace Transformers (Fine-Tuned BERT)

```python
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch

tokenizer = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
model = AutoModelForTokenClassification.from_pretrained("dslim/bert-base-NER")

text = "Elon Musk founded SpaceX in California."
inputs = tokenizer(text, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    predictions = torch.argmax(outputs.logits, dim=-1)

tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
labels = [model.config.id2label[p.item()] for p in predictions[0]]

for token, label in zip(tokens, labels):
    if label != "O":
        print(f"{token:15s} {label}")
```

### BiLSTM-CRF from Scratch (PyTorch)

```python
import torch
import torch.nn as nn

class BiLSTMCRF(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_tags):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim // 2,
                            bidirectional=True, batch_first=True)
        self.hidden2tag = nn.Linear(hidden_dim, num_tags)
        # CRF transition matrix: transitions[i][j] = score of j -> i
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        self.num_tags = num_tags

    def _emission_scores(self, x):
        embeds = self.embedding(x)
        lstm_out, _ = self.lstm(embeds)
        return self.hidden2tag(lstm_out)  # (batch, seq_len, num_tags)

    def _forward_alg(self, emissions):
        # Log-sum-exp for partition function
        batch_size, seq_len, num_tags = emissions.shape
        score = emissions[:, 0]  # (batch, num_tags)
        for t in range(1, seq_len):
            # score: (batch, num_tags, 1) + transitions + emissions
            score = torch.logsumexp(
                score.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, t].unsqueeze(1),
                dim=1
            )
        return torch.logsumexp(score, dim=1)  # (batch,)

    def _score_sentence(self, emissions, tags):
        batch_size, seq_len, _ = emissions.shape
        score = torch.gather(emissions[:, 0], 1, tags[:, 0:1]).squeeze(1)
        for t in range(1, seq_len):
            score += self.transitions[tags[:, t], tags[:, t-1]]
            score += torch.gather(emissions[:, t], 1, tags[:, t:t+1]).squeeze(1)
        return score

    def loss(self, x, tags):
        emissions = self._emission_scores(x)
        forward_score = self._forward_alg(emissions)
        gold_score = self._score_sentence(emissions, tags)
        return (forward_score - gold_score).mean()
```

## Interview Angle

**What interviewers ask:**
- "How does NER differ from text classification?" — NER is sequence labeling (each token gets a label), while text classification assigns one label to the entire document. NER requires handling multi-word entities and boundary detection.
- "Why use a CRF on top of a neural network?" — Independent per-token predictions can produce invalid sequences (I-PER after B-LOC). A CRF enforces valid transitions and often improves F1 by 1-2 points.
- "How do you handle nested entities?" — Standard BIO tagging can't represent overlapping entities (e.g., "Bank of America" is both an ORG and contains "America" as LOC). Solutions: span-based models, layered tagging, or hypergraph representations.

**What they look for:**
- Understanding of BIO tagging and why it's necessary
- Knowledge of the CRF's role in enforcing label consistency
- Awareness of real-world challenges: nested entities, domain shift, limited annotated data

## Common Follow-Up Questions

- **Q: How do you handle limited training data for NER?**
  A: Few-shot approaches (using prompt-based methods with LLMs), data augmentation (entity replacement, synonym substitution), transfer learning from a related domain, or active learning to select the most informative examples to annotate.

- **Q: What's the difference between entity-level and token-level evaluation?**
  A: Token-level measures per-token accuracy — a model that gets 9/10 tokens right in a span gets partial credit. Entity-level requires exact match of the full span and type. Entity-level F1 is the standard metric because partial matches are often useless in practice.

- **Q: How does NER work in languages without spaces?**
  A: Chinese and Japanese require word segmentation first (or use character-level models). Multilingual BERT handles this implicitly since it operates on subwords.

- **Q: Can LLMs do NER without fine-tuning?**
  A: Yes, via prompting ("Extract all person names from this text"). This works surprisingly well for standard entities but is less reliable for domain-specific entities and doesn't guarantee consistent span boundaries. Fine-tuned models remain more reliable for production systems.

## Common Mistakes & Misconceptions

- **Mistake:** Evaluating with token-level accuracy instead of entity-level F1. A model that tags every token as "O" in a dataset where 95% of tokens are outside entities gets 95% accuracy but 0% recall.
- **Mistake:** Ignoring the CRF transition layer. Without it, the model can produce invalid sequences (I-PER after O, B-LOC followed by I-PER). Even a simple CRF layer improves F1 by 1-3%.
- **Mistake:** Not handling subword tokenization properly. When a word is split into multiple subwords by BERT's tokenizer, you must use only the first subword's representation for the word-level label. Using all subwords introduces noise.
- **Mistake:** Confusing NER with NERD (Named Entity Recognition and Disambiguation). NER identifies and classifies spans; NERD additionally links them to a knowledge base (e.g., "Apple" → Q312 on Wikidata). These are different tasks with different evaluation metrics.

## Connections

- **[Text Classification](text-classification.md)**: NER can be viewed as a more granular form of classification — per-token instead of per-document. Both often use similar feature extraction and modeling approaches.
- **[TF-IDF & Bag of Words](tfidf-bow.md)**: Classical NER systems used TF-IDF-style features (word shape, POS tag, surrounding context) as input to CRF models.
- **[BERT Family](../language-models/bert-family.md)**: BERT-based models are the current standard for NER, providing contextualized embeddings that capture word sense disambiguation.
- **[Sequence Labeling](../../deep-learning/architectures/rnns-lstms-grus.md)**: BiLSTM-CRF is the classic neural architecture for NER, combining recurrent encoding with structured prediction.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is a CRF layer added on top of a neural network for NER instead of using independent per-token classification?", "options": ["CRFs reduce training time", "CRFs model label transition probabilities, preventing invalid sequences like I-PER following B-LOC that independent per-token predictions can produce, typically improving F1 by 1-3%", "CRFs are required by all NER systems", "CRFs handle subword tokenization automatically"], "correct": 1, "explanation": "Independent per-token classifiers can predict any label at each position, producing invalid sequences (I-PER after O, B-LOC followed by I-PER). A CRF layer learns a transition matrix that scores label sequence validity, ensuring only legal BIO transitions are predicted. This structural constraint consistently improves F1 by 1-3%."}, {"question": "What does entity-level F1 measure in NER evaluation, and why is it preferred over token-level accuracy?", "options": ["Entity-level F1 counts correct tokens within entities", "Entity-level F1 requires exact match of both span boundaries and entity type, making it a stricter and more meaningful metric than token-level accuracy which gives partial credit", "Entity-level F1 is simpler to compute", "Token-level accuracy is always preferred"], "correct": 1, "explanation": "Token-level accuracy can be misleading: a model tagging every token as O in a dataset where 95% of tokens are outside entities achieves 95% accuracy but 0% recall. Entity-level F1 requires exact match of the complete span and type, reflecting real-world utility where partial matches are often useless."}, {"question": "How should subword tokenization be handled when fine-tuning BERT for NER?", "options": ["Use all subword tokens for the word-level label", "Use only the first subword token representation for the word-level label, since using all subwords introduces noise from internal word pieces", "Ignore subword tokenization entirely", "Assign different labels to each subword of the same word"], "correct": 1, "explanation": "When BERT tokenizes running into run and ##ning, only the first subword (run) should be used for the word-level NER label. Using all subwords means the model also considers internal word pieces which have no independent entity meaning, introducing noise into the classification."}, {"question": "What is the BIOES/BMES tagging scheme advantage over standard BIO?", "options": ["BIOES uses fewer tags than BIO", "BIOES adds End (E) and Single (S) tags that provide explicit boundary signals, often improving performance because the model gets clearer information about where entities end", "BIOES is simpler to implement", "BIOES requires less training data"], "correct": 1, "explanation": "BIOES adds S-PER for single-token person entities and E-PER for the last token of multi-word entities. These explicit boundary signals help the model learn entity endings more accurately, since in BIO the last token of an entity is still labeled I-XXX, giving no explicit end signal."}, {"question": "Can LLMs perform NER effectively without fine-tuning?", "options": ["LLMs cannot do NER at all", "LLMs can extract entities via prompting and work well for standard entities, but are less reliable for domain-specific entities and cannot guarantee consistent span boundaries compared to fine-tuned models", "LLMs always outperform fine-tuned models for NER", "LLMs require the same amount of training data as fine-tuned models"], "correct": 1, "explanation": "Prompt-based NER with LLMs works surprisingly well for standard entities (person, location, organization) without any training data. However, for domain-specific entities (medical terms, legal clauses) and when consistent span boundaries are critical for downstream systems, fine-tuned models remain more reliable and predictable."}]'></div>
