---
title: "Coreference Resolution"
tags:
  - nlp
  - classical-nlp
  - coreference-resolution
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Coreference Resolution

Identifying all expressions in text that refer to the same real-world entity. Coreference resolution links pronouns ("he", "they"), definite descriptions ("the president"), and named entities ("Barack Obama") to their antecedents, enabling unified entity understanding.

## TL;DR

Coreference resolution finds all mentions (spans of text) that refer to the same entity and clusters them. The task breaks into mention detection (finding candidate spans), mention-pair scoring (predicting whether two mentions corefer), and clustering (grouping coreferent mentions). Classical approaches use hand-crafted features (distance, gender agreement, syntactic salience) with pairwise classifiers. Neural approaches use span-ranking — score each candidate antecedent for each mention and pick the highest-scoring one. The current standard is a BERT-based span-ranking model trained on OntoNotes 5.0. End-to-end neural models jointly perform mention detection and coreference resolution without requiring a separate mention proposal step.

## Intuition

Coreference resolution answers the question: "Who does 'he' refer to in this sentence?" It's the difference between "John went to the store. He bought milk" (John and He refer to the same person) and "John went to the store. It was closed" (John and It refer to different things). The model must track entities across document boundaries, resolving ambiguous pronouns using syntactic, semantic, and world knowledge.

```mermaid
graph TD
    A["Input document"] --> B["Mention detection"]
    B --> C["Candidate mentions"]
    C --> D["Pairwise scoring"]
    D --> E["Coreference clusters"]
    E --> F["Entity-aware document representation"]
    
    G["Features: distance, gender,
        number, syntax, semantics"] --> D
    
    H["Neural: span embeddings
        from BERT"] --> D

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Mention Detection

First, identify all spans that could refer to an entity. This includes:

- **Named entities:** "Barack Obama", "the White House"
- **Pronouns:** "he", "she", "it", "they"
- **Definite descriptions:** "the president", "the company"
- **Quantified expressions:** "three senators"

Traditional systems extract mentions using syntactic heuristics (noun phrases from a parser). End-to-end neural systems consider all possible spans up to a maximum width (e.g., 30 tokens), then prune low-scoring spans.

### Mention-Pair Model

Given two mentions $m_i$ and $m_j$, predict whether they corefer:

$$P(\text{corefer} \mid m_i, m_j) = \sigma(\mathbf{w} \cdot \phi(m_i, m_j))$$

???+ eli5 "🧸 Explain Like I'm 5"
    You hand the model two mentions (e.g., "Barack Obama" and "he") and it computes a feature vector
    φ(m_i, m_j) capturing things like: are they the same gender? Same number (both singular)? How
    far apart are they in the text? The dot product w·φ gives a raw score, and σ (sigmoid) squashes
    it to a probability between 0 and 1. If the probability is above 0.5, the model says "yes, these
    two mentions refer to the same entity." The weights w are learned from annotated data where humans
    marked which mentions corefer.

A binary classifier over hand-crafted feature vectors comparing the two mentions.

| Feature | Examples |
|---|---|
| Distance between mentions | Sentence gap, token gap |
| Gender agreement | Both masculine, both feminine |
| Number agreement | Both singular, both plural |
| Syntactic salience | Subject vs. object position |
| String match | Same head word |

### Entity-Mention Model

Instead of pairwise decisions, score each mention against the current cluster (entity):

$$s(m_i, \text{entity}_k) = \mathbf{w} \cdot \phi(m_i, \text{entity}_k)$$

???+ eli5 "🧸 Explain Like I'm 5"
    Instead of comparing every pair of mentions (O(n²) comparisons), this model compares each new
    mention to each entity cluster so far. The feature vector φ(m_i, entity_k) now describes the
    mention and the entire cluster (e.g., all the mention strings seen so far, their average
    embedding). The score s tells you which cluster is the best home for the new mention. This is
    more efficient and leverages the full cluster context rather than just one previous mention.

This is more efficient — you compare a mention against each existing cluster rather than against every other mention.

### Neural Span-Ranking Model (Current Standard)

The state-of-the-art (Lee et al., 2017; Joshi et al., 2019) scores each mention $i$ against every antecedent $j$ (prior mention within a window):

$$s(i, j) = s_m(i) + s_m(j) + s_a(i, j)$$

???+ eli5 "🧸 Explain Like I'm 5"
    The total score for linking spans i and j has three parts: how good a mention is span i on its
    own (s_m(i)), how good a mention is span j on its own (s_m(j)), and how likely they refer to
    the same entity (s_a(i,j)). Each span gets its own "is this even a mention worth considering?"
    score first — non-mentions (random phrases) get low s_m and are pruned early. For surviving
    spans, s_a measures pairwise compatibility using their BERT representations. This additive
    decomposition lets the model discard junk spans cheaply before evaluating all pairs.

Where:
- $s_m(i)$ is the mention score — how likely span $i$ is a valid mention
- $s_a(i, j)$ is the antecedent score — how likely $j$ and $i$ corefer

The antecedent score uses span representations from a bidirectional LSTM or BERT:

$$s_a(i, j) = \text{FFNN}([g_i, g_j, g_i \circ g_j, \phi(i, j)])$$


Where $g_i$ and $g_j$ are span representations, $\circ$ is element-wise multiplication, and $\phi(i, j)$ encodes distance features.

### Clustering

Coreference clusters can be built greedily: for each mention, assign it to the highest-scoring antecedent cluster, or start a new cluster if no antecedent scores above threshold. This is equivalent to agglomerative clustering with learned pairwise scores.

## Key Equations

### Span Representation

A mention span is represented by its boundary representations and a soft head word. Given token representations $x_i$ from BERT or BiLSTM:

$$g_i = [x_{\text{START}(i)}, x_{\text{END}(i)}, \hat{x}_i]$$


Where $\hat{x}_i$ is an attention-weighted sum of tokens in the span, and $x_{\text{START}(i)}$, $x_{\text{END}(i)}$ are the boundary token representations.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to capture what a mention looks like: start token (the first word), end token (the last word), and a weighted average of all the words in between — like describing a photo by saying "the first person, the last person, and the general crowd." The attention weights decide which middle words matter most. For "the big brown dog," START is "the," END is "dog," and the weighted average might focus on "brown" and "big." This gives the model three complementary views of the same span so it can tell whether two spans describe the same thing.

- $x_{\text{START}(i)}$, $x_{\text{END}(i)}$: BERT/BiLSTM representations of the span's first and last token
- $\hat{x}_i$: Attention-weighted sum of all tokens in the span

### Loss Function (Marginal Log-Likelihood)

The model is trained to maximize the probability of the correct antecedent for each gold mention. For each mention $i$ with gold antecedent $y_i$ (or gold cluster members), the loss is:

$$L(i) = -\log \frac{\exp(s(i, y_i))}{\sum_{j \in \mathcal{A}(i)} \exp(s(i, j))}$$


Where $\mathcal{A}(i)$ is the set of candidate antecedents for mention $i$ (including a dummy antecedent for starting a new cluster).

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to make the model confident about the right match. For each mention, there's a correct antecedent (a previous mention it should link to) plus many wrong options. The numerator is the score for the right match, exponentiated to make it positive. The denominator sums exponentiated scores for all possible matches including the dummy "start new cluster" option. The ratio is the probability the model assigns to the correct answer. **−log** turns that probability into a loss: if the model assigns high probability to the right answer, loss is near 0; if it's uncertain or wrong, loss is large. Minimizing this pushes the correct antecedent score much higher than all others.

- $s(i, y_i)$: Score for pairing mention $i$ with its gold antecedent $y_i$
- $\mathcal{A}(i)$: All candidate antecedents for mention $i$, including a dummy "new cluster" option
- The softmax denominator normalizes scores into a probability distribution

## Code Implementation

### Span-Ranking Coreference Model (PyTorch)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CoreferenceModel(nn.Module):
    def __init__(self, hidden_size, embedding_size=20,
                 max_span_width=10):
        super().__init__()
        self.max_span_width = max_span_width
        self.distance_embedding = nn.Embedding(20, embedding_size)
        self.mention_feedforward = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        self.antecedent_feedforward = nn.Sequential(
            nn.Linear(hidden_size * 3 + embedding_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def span_representation(self, token_reps, spans):
        # token_reps: (batch, seq_len, hidden_size)
        # spans: (num_spans, 2) — start and end indices
        start_reps = token_reps[:, spans[:, 0], :]
        end_reps = token_reps[:, spans[:, 1], :]

        # Attention-weighted span representations
        N, L, H = token_reps.shape
        S = spans.shape[0]

        # Compute attention for each span over its tokens
        span_attn_scores = torch.matmul(
            token_reps[:, None, :, :],
            self.span_attn_vector
        ).squeeze(-1)  # (N, S, L)

        head_reps = torch.bmm(
            F.softmax(span_attn_scores, dim=-1),
            token_reps
        )  # (N, S, H)

        return torch.cat([start_reps, end_reps, head_reps], dim=-1)

    def forward(self, token_reps, spans, mention_scores=None):
        span_reps = self.span_representation(token_reps, spans)

        # Mention scores
        mention_scores = self.mention_feedforward(span_reps).squeeze(-1)

        return span_reps, mention_scores
```

### Rule-Based Pronoun Resolution (Baseline)

```python
import re

class PronounResolver:
    def __init__(self):
        self.masculine = {"he", "him", "his", "himself"}
        self.feminine = {"she", "her", "hers", "herself"}
        self.neutral = {"it", "its", "itself", "they", "them", "their"}

    def resolve(self, sentences):
        # Simple left-to-right: find the nearest compatible NP
        entities = []
        resolved = []

        for sent in sentences:
            for token in sent.split():
                token_clean = token.lower().strip(".,!?")
                if token_clean in self.masculine | self.feminine | self.neutral:
                    antecedent = self._find_antecedent(
                        token_clean, entities
                    )
                    resolved.append((token, antecedent))
                elif token[0].isupper():
                    entities.append(token_clean)

        return resolved

    def _find_antecedent(self, pronoun, entities):
        gender = self._pronoun_gender(pronoun)
        for ent in reversed(entities):
            if gender == "neutral":
                return ent
            ent_gender = self._guess_entity_gender(ent)
            if ent_gender == gender:
                return ent
        return None

    def _pronoun_gender(self, pronoun):
        if pronoun in self.masculine:
            return "masculine"
        elif pronoun in self.feminine:
            return "feminine"
        return "neutral"

    def _guess_entity_gender(self, entity):
        masculine_names = {"john", "mike", "peter", "david", "james"}
        feminine_names = {"mary", "jane", "susan", "lisa", "anna"}
        if entity in masculine_names:
            return "masculine"
        elif entity in feminine_names:
            return "feminine"
        return "neutral"
```

### Inference with Greedy Clustering

```python
def greedy_clustering(mention_scores, antecedent_scores, threshold=0.0):
    num_mentions = len(mention_scores)
    clusters = []  # list of lists of mention indices

    for i in range(num_mentions):
        # Find best antecedent among previous mentions
        best_score = threshold
        best_antecedent = -1

        for j in range(i):
            score = mention_scores[i] + mention_scores[j] + antecedent_scores[i, j]
            if score > best_score:
                best_score = score
                best_antecedent = j

        if best_antecedent >= 0:
            # Assign to the cluster containing best_antecedent
            for cluster in clusters:
                if best_antecedent in cluster:
                    cluster.append(i)
                    break
        else:
            clusters.append([i])

    return clusters
```

## Interview Angle

- "What is the difference between coreference resolution and named entity recognition?" — NER identifies entities and classifies them (PERSON, ORG). Coreference resolution links mentions (including pronouns) that refer to the same entity, regardless of whether each mention is a named entity. NER is typically a component of a coreference system.
- "How do neural span-ranking models improve over mention-pair models?" — Mention-pair models make independent pairwise decisions, leading to transitivity violations (A corefers with B, B corefers with C, but A is not linked to C). Span-ranking scores each mention against all antecedents jointly via softmax, providing a globally normalized decision.
- "What are the main evaluation metrics for coreference?" — MUC (link-based F1), B3 (mention-based precision/recall), CEAF (entity-based F1), and the CoNLL score (average of MUC, B3, and CEAF). LEA (Link-based Entity-Aware) is a newer metric that addresses limitations of each.
- "How do you handle singleton mentions (mentions that belong to no cluster)?" — Traditional systems require mention detection to filter singletons. End-to-end models include a dummy "new cluster" antecedent and learn to predict it for singletons. Training data typically only includes entities with at least two mentions.
- "What is the OntoNotes dataset for coreference?" — OntoNotes 5.0 is the standard benchmark with ~1.7M words from news, telephone conversations, weblogs, and broadcast. It annotates entities (PERSON, ORG, etc.) and their coreference links across genres.
- "How do you handle nested mentions (e.g., 'the president of the United States')?" — Mentions can overlap or be nested. The end-to-end model considers all spans up to a max width, allowing overlapping mentions. The loss function handles the full set of gold mentions, including nested ones.
- "What is the impact of BERT on coreference resolution?" — BERT-based models (Joshi et al., 2019) improved CoNLL F1 from ~73 to ~83 on OntoNotes. Span representations from BERT capture richer semantics, reducing reliance on hand-crafted features. The current state-of-the-art uses SpanBERT, which is pre-trained with span-level objectives.
- "How does coreference resolution help downstream tasks?" — Coreference enables entity-level reasoning (e.g., tracking "Barack Obama" across a document), improves summarization (replacing pronouns with entity names), and enhances question answering (linking pronouns to referents).

## Common Mistakes & Misconceptions

- **Mistake:** Treating coreference as a pairwise classification problem. Pairwise decisions ignore global consistency — you can have A↔B and B↔C but not A↔C. Use clustering or joint scoring to ensure transitivity.
- **Mistake:** Using exact string match as a coreference signal. "The president" and "President Obama" corefer but have different strings. "Apple" the fruit and "Apple" the company do not corefer despite identical strings. String match is a feature, not a rule.
- **Mistake:** Ignoring mention boundaries. A coreference system must first identify mention spans. Errors in mention detection propagate to the clustering step. End-to-end models address this by jointly scoring spans and antecedents.
- **Mistake:** Evaluating with a single metric. MUC overweights short links, B3 overweights singleton mentions, CEAF is sensitive to cluster size. Report multiple metrics or use CoNLL average.
- **Mistake:** Assuming all pronouns require resolution. Pleonastic "it" ("It is raining," "It is important to note") does not refer to any entity. Systems must detect and exclude these, typically using syntactic patterns.

## Connections

- **[Named Entity Recognition](named-entity-recognition.md)**: NER identifies entity mentions that serve as inputs to coreference resolution. Most coreference systems use NER as a feature for mention detection.
- **[POS Tagging & Parsing](pos-tagging-parsing.md)**: Syntactic parse trees provide features for coreference — subject position, grammatical role, and binding constraints help resolve pronoun antecedents.
- **[Relation Extraction](relation-extraction.md)**: Coreference resolution enables cross-sentence relation extraction by linking entity mentions across sentence boundaries.
- **[Question Answering](question-answering.md)**: Coreference resolution helps QA systems track entities across passages, especially for multi-sentence reasoning questions.
- **[Machine Translation](machine-translation.md)**: Languages with grammatical gender require coreference resolution for accurate pronoun translation (e.g., English "it" → French "il"/"elle").
- **[BERT Family](../language-models/bert-family.md)**: BERT and SpanBERT provide contextualized span representations that are the backbone of modern coreference systems.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the difference between mention-pair models and span-ranking models for coreference resolution?", "options": ["They are identical", "Mention-pair models make independent pairwise decisions for each mention pair; span-ranking models score all candidate antecedents jointly via softmax, providing globally normalized decisions that respect transitivity", "Mention-pair models use BERT; span-ranking models use LSTMs", "Span-ranking models only work for pronouns"], "correct": 1, "explanation": "Mention-pair models classify each potential coreference link independently, which can produce intransitive clusters (A corefers with B, B with C, but not A with C). Span-ranking models compute a distribution over all antecedents for each mention using softmax, ensuring consistent scoring."}, {"question": "What is the CoNLL coreference score?", "options": ["A single metric for coreference evaluation", "The average of three metrics: MUC F1, B3 F1, and CEAF F1, providing a balanced view of system performance", "The number of clusters in a document", "A metric that only evaluates pronouns"], "correct": 1, "explanation": "The CoNLL score averages MUC (link-based), B3 (mention-based), and CEAF (entity-based) F1 scores. Each metric has different biases, so their average is the standard benchmark."}, {"question": "How do end-to-end neural coreference models handle the combinatorial explosion of possible mention spans?", "options": ["They only use pronouns", "They consider all possible spans up to a maximum width (e.g., 30 tokens), compute a mention score for each, and prune low-scoring spans before pairwise scoring", "They use a fixed set of hand-crafted mention candidates", "They use a separate mention detection model"], "correct": 1, "explanation": "For a document of L tokens, there are O(L^2) possible spans. The model scores each span as a mention and prunes spans scoring below a threshold, keeping only the top K (e.g., 0.4L) candidates. This avoids a separate mention detection component."}, {"question": "What makes pleonastic &#39;it&#39; challenging for coreference resolution?", "options": ["It always corefers with the subject", "Pleonastic &#39;it&#39; (e.g., &#39;It is raining&#39;) does not refer to any entity and should be excluded from coreference clusters, requiring the system to distinguish referential from non-referential uses", "It is always singular", "It is always the first word of a sentence"], "correct": 1, "explanation": "Pleonastic &#39;it&#39; serves as a syntactic placeholder with no semantic referent. Examples: &#39;It is raining,&#39; &#39;It is important to note,&#39; &#39;It seems that...&#39; Systems must detect these using syntactic patterns and exclude them from coreference decisions."}, {"question": "Why does coreference resolution help pronoun translation in multilingual NLP?", "options": ["Coreference resolution does not apply to translation", "Languages with grammatical gender (French, German, Spanish) need to select the correct gendered pronoun (il/elle, er/sie/es) when translating English &#39;it&#39;, requiring coreference resolution to determine the antecedent", "Translation systems always use gender-neutral pronouns", "Pronouns are removed during translation"], "correct": 1, "explanation": "Chinese and English do not mark gender on pronouns. When translating to French, Spanish, or German, the system must determine the antecedent&#39;s grammatical gender to select the correct pronoun. Coreference resolution provides the entity-level information needed."}]'></div>

<div class="flashcard-deck" data-deck-id="coreference-resolution" data-cards='[
  {"front": "What is the difference between mention-pair and span-ranking models?", "back": "Mention-pair makes independent pairwise decisions. Span-ranking scores all antecedents jointly via softmax, respecting transitivity."},
  {"front": "What is the CoNLL coreference score?", "back": "Average of MUC F1, B3 F1, and CEAF F1. Each metric has different biases; the average is the standard benchmark."},
  {"front": "How do end-to-end models handle many candidate spans?", "back": "Consider all spans up to max width, compute mention scores, prune low-scoring spans, keep top K candidates."},
  {"front": "What is pleonastic it?", "back": "Non-referential 'it' (It is raining, It is important). Must be detected and excluded from coreference clusters."},
  {"front": "What is SpanBERT and why is it good for coreference?", "back": "SpanBERT is pre-trained with span-level masking and boundary objectives, producing better span representations than BERT for coreference."},
  {"front": "How does coreference help machine translation?", "back": "Languages with grammatical gender need the antecedent to select the correct pronoun. Coreference provides entity-level information."}
]'></div>

