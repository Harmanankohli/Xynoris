---
title: "Relation Extraction"
tags:
  - nlp
  - classical-nlp
  - relation-extraction
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Relation Extraction

Identifying semantic relationships between entities in text, producing structured triples (subject, relation, object) for knowledge graph construction and information extraction.

## TL;DR

Relation extraction identifies typed relationships between named entities in text — "Barack Obama was born in Honolulu" produces (Barack Obama, born_in, Honolulu). Classical approaches use pattern matching (hand-crafted or bootstrapped), feature-based classifiers over dependency paths, or distant supervision (aligning text with a knowledge base). Neural approaches use BERT-based models with entity markers to classify the relation between entity pairs. Joint entity-relation extraction models perform named entity recognition and relation extraction simultaneously, preventing error propagation. The standard benchmarks are ACE 2005 (coarse relations) and TACRED (fine-grained, 41 relation types). State-of-the-art systems achieve ~75-80 F1 on TACRED.

## Intuition

Think of relation extraction as filling the blanks in a knowledge graph. You read a sentence, find the entities ("Barack Obama" and "Honolulu"), and determine the relationship between them ("born_in"). The challenge is that the same relationship can be expressed in many ways — "born in", "was born in", "native of", "hails from" — and the same sentence may contain multiple entity pairs, most of which have no meaningful relationship.

```mermaid
graph TD
    A["Input text"] --> B["NER identifies entities"]
    B --> C["Entity pairs considered"]
    C --> D{Approach}
    D --> E["Pattern-based: regex over dependency paths"]
    D --> F["Feature-based: SVM over syntactic features"]
    D --> G["Neural: BERT + entity markers"]
    E --> H["Structured triples"]
    F --> H
    G --> H
    H --> I["Knowledge graph"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Pipeline Approach

**Step 1 — Named Entity Recognition:** Identify and classify entities (PERSON, ORG, LOC, etc.).

**Step 2 — Relation Classification:** For each pair of entities in a sentence, predict the relation type (or "no relation").

The challenge: $O(n^2)$ entity pairs per sentence, most of which are unrelated. A model must distinguish the one meaningful relation from dozens of distractors.

### Pattern-Based Extraction

Hand-crafted or automatically learned patterns over dependency paths:

- Pattern: `[PERSON] was born in [LOCATION]` → relation `born_in`
- Pattern: `[ORG] headquartered in [LOCATION]` → relation `headquartered_in`
- Dependency path: `Obama <-nsubj(pass)- born -prep_in-> Honolulu`

AutoSuffix and Snowball use bootstrapping: seed patterns, extract instances, generalize patterns, repeat.

### Feature-Based Classification (Traditional ML)

Extract features for each entity pair and train a classifier:

| Feature Type | Examples |
|---|---|
| Words between entities | "was born in", "founded by" |
| Part-of-speech tags | VBZ VBN IN |
| Dependency path | nsubj(pass) → prep_in |
| Entity types and positions | PERSON, LOC, first entity position |
| Bag of words / n-grams | Context window around each entity |

$$P(r \mid e_1, e_2, s) = \frac{\exp(\mathbf{w}_r \cdot \phi(e_1, e_2, s))}{\sum_{r' \in \mathcal{R}} \exp(\mathbf{w}_{r'} \cdot \phi(e_1, e_2, s))}$$

???+ eli5 "🧸 Explain Like I'm 5"
    You've built a feature vector φ(e1, e2, s) describing the two entities and the sentence
    between them. For each relation type r, there's a weight vector w_r that captures what
    "born_in" sentences look like vs. "works_for" sentences. The dot product w_r · φ gives a raw
    score for relation r. Softmax turns these into probabilities: the relation with the highest
    score wins. Training pushes w_{born_in} to give high scores on "was born in" sentences while
    pushing all other relation vectors to give low scores on the same sentence.

Train a multiclass classifier (SVM or logistic regression) over these features for each relation type.

### Neural Relation Extraction (Current Standard)

The standard neural approach uses a pre-trained BERT encoder with entity markers:

Input: `[CLS] Barack [E1] Obama [/E1] was born in [E2] Honolulu [/E2]. [SEP]`

The `[E1]` and `[E2]` special tokens mark entity boundaries. The model uses the `[CLS]` representation plus entity span representations to predict the relation.

$$h_{\text{relation}} = [h_{\text{[CLS]}}; h_{e_1}; h_{e_2}]$$

This line isolates the intermediate quantity that the next equation solves or substitutes.


$$P(r) = \text{softmax}(W \cdot h_{\text{relation}} + b)$$

???+ eli5 "🧸 Explain Like I'm 5"
    BERT reads the whole sentence with entity markers and produces three key representations:
    h_[CLS] (overall sentence meaning), h_e1 (what BERT thinks about entity 1), and h_e2 (entity 2).
    Concatenating them gives h_relation — a rich description of "who are these entities and what
    sentence connects them?" Then a linear layer W + b followed by softmax predicts which relation
    type fits best. This is the standard approach because concatenating [CLS; e1; e2] lets the
    model jointly reason about the sentence context and the specific entity pair.

### Joint Entity-Relation Extraction

Instead of pipelining NER then relation extraction, joint models decode entities and relations simultaneously. The most common approach is table-filling: predict a table where cell $(i, j)$ indicates the relation between token $i$ and token $j$.

### Distant Supervision

Distant supervision (DS) automatically generates training data by aligning text with a knowledge base. If (Barack Obama, born_in, Honolulu) is in the knowledge base, then any sentence containing "Barack Obama" and "Honolulu" is treated as a positive example for `born_in`.

The assumption is noisy — sentences may not express the relation. Multi-instance learning mitigates this by grouping sentences by entity pair and predicting if at least one sentence expresses the relation.

## Key Equations

### Relation Classification with Softmax

Given sentence $s$ and entity pair $(e_1, e_2)$, predict the relation. The model computes a score for each relation type, then normalizes to a probability:

$$P(r \mid e_1, e_2, s) = \frac{\exp(s(r, e_1, e_2, s))}{\sum_{r' \in \mathcal{R}} \exp(s(r', e_1, e_2, s))}$$


The score $s(r, \dots)$ is computed by a neural network (BERT + FFNN) or a linear classifier over features.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to pick the relationship that best fits the sentence. Each possible relation gets a raw score based on the sentence content and the two entities. For "Barack Obama was born in Honolulu," the score for "born_in" should be highest, while "works_for" gets a low score. The softmax turns raw scores into probabilities: the chosen relation gets probability near 1, all others near 0. The denominator sum over all **R** relation types normalizes everything. Training pushes the right relation's score far higher than the wrong ones by minimizing **−log P(right relation)**.

- $r$: Target relation type from the set $\mathcal{R}$ of all possible relations
- $e_1$, $e_2$: The two entities (head and tail)
- $s$: The sentence containing both entities

### Distant Supervision with Multi-Instance Learning

For a knowledge base triple $(e_1, r, e_2)$, collect all sentences $S_{12} = \{s_1, s_2, \dots, s_n\}$ containing both entities. The model predicts the relation based on the bag of sentences:

$$P(r \mid e_1, e_2, S_{12}) = \max_{s \in S_{12}} P(r \mid e_1, e_2, s)$$


The max assumption: at least one sentence expresses the relation. Only backpropagate through the highest-scoring sentence.

???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to assume that if a knowledge base says "Obama was born in Honolulu," then at least one sentence mentioning both Obama and Honolulu actually says where he was born. You group all sentences containing both entities, score each for "born_in," and only learn from the most confident one. This way, if eight sentences say "Obama visited Honolulu" (no birth relation) but one says "Obama was born in Honolulu," the model still learns the correct relation from that one sentence. The **max** function selects the best sentence, ignoring noisy distractor sentences that mention both entities but don't express the relation.

- $S_{12}$: Set of all sentences containing both $e_1$ and $e_2$
- The `max` assumption is the key to handling noisy distant supervision labels

## Code Implementation

### BERT-Based Relation Extraction (PyTorch + HuggingFace)

```python
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

class RelationExtractor(nn.Module):
    def __init__(self, model_name="bert-base-uncased", num_relations=41):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Linear(hidden_size * 3, num_relations)

        # Add special entity marker tokens
        special_tokens = ["[E1]", "[/E1]", "[E2]", "[/E2]"]
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": special_tokens}
        )
        self.encoder.resize_token_embeddings(len(self.tokenizer))

    def forward(self, input_ids, attention_mask, e1_pos, e2_pos):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = outputs.last_hidden_state  # (batch, seq_len, hidden)

        # Get entity marker representations
        batch_size = hidden.shape[0]
        e1_reps = hidden[torch.arange(batch_size), :, e1_pos].squeeze(1)
        e2_reps = hidden[torch.arange(batch_size), :, e2_pos].squeeze(1)

        # CLS token representation
        cls_reps = hidden[:, 0, :]

        combined = torch.cat([cls_reps, e1_reps, e2_reps], dim=-1)
        logits = self.classifier(combined)
        return logits

    def predict_relation(self, sentence, e1, e2):
        # Insert entity markers
        marked = sentence.replace(e1, f"[E1] {e1} [/E1]", 1)
        marked = marked.replace(e2, f"[E2] {e2} [/E2]", 1)

        inputs = self.tokenizer(
            marked, return_tensors="pt", truncation=True, max_length=128
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        # Find entity marker positions
        e1_pos = (input_ids == self.tokenizer.convert_tokens_to_ids("[E1]")).nonzero()[0, 1].item()
        e2_pos = (input_ids == self.tokenizer.convert_tokens_to_ids("[E2]")).nonzero()[0, 1].item()

        with torch.no_grad():
            logits = self.forward(
                input_ids, attention_mask,
                torch.tensor([e1_pos]), torch.tensor([e2_pos])
            )
        pred_id = logits.argmax(dim=-1).item()
        return pred_id
```

### Dependency Path Feature Extraction (Classical)

```python
import spacy

def extract_dependency_path(sentence, e1_start, e1_end, e2_start, e2_end):
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(sentence)

    # Find the dependency path between two entities
    e1_tokens = list(doc)[e1_start:e1_end]
    e2_tokens = list(doc)[e2_start:e2_end]
    e1_head = e1_tokens[-1]  # Last token of entity is typically the head
    e2_head = e2_tokens[-1]

    # Find lowest common ancestor in dependency tree
    def ancestors(token):
        anc = []
        while token.head != token:
            anc.append(token)
            token = token.head
        anc.append(token)
        return anc

    e1_ancestors = ancestors(e1_head)
    e2_ancestors = ancestors(e2_head)

    # Find LCA
    lca = None
    for a in e1_ancestors:
        if a in e2_ancestors:
            lca = a
            break

    if lca is None:
        return ""

    # Build path: e1 -> LCA -> e2
    path_edges = []
    for t in e1_ancestors:
        if t == lca:
            break
        path_edges.append(f"{t.dep_}(up)")
    for t in reversed(e2_ancestors):
        if t == lca:
            continue
        path_edges.append(f"{t.dep_}(down)")

    return " <- ".join(path_edges) if path_edges else "self"
```

### Multi-Instance Learning for Distant Supervision

```python
import torch
import torch.nn.functional as F

def multi_instance_loss(model, entity_pairs, bag_indices, labels):
    # entity_pairs: dict mapping (e1, e2) -> list of sentence encodings
    # bag_indices: mapping from bag to list of sentence indices
    total_loss = 0.0

    for bag_idx, sent_indices in enumerate(bag_indices):
        label = labels[bag_idx]  # Relation label for this entity pair
        sent_scores = []

        for sent_idx in sent_indices:
            # Get sentence encoding
            encoding = model.encode(entity_pairs[sent_idx])
            # Compute relation scores
            logits = model.classifier(encoding)
            sent_scores.append(logits)

        # Stack scores for all sentences in the bag
        scores = torch.stack(sent_scores)  # (num_sentences, num_relations)

        # Select sentence with maximum score for the correct relation (at)
        # This is the multi-instance assumption
        at_scores = scores[:, label]  # (num_sentences,)
        best_sent_idx = at_scores.argmax()
        best_logits = scores[best_sent_idx]

        # Cross-entropy loss on the best sentence only
        loss = F.cross_entropy(best_logits.unsqueeze(0),
                               torch.tensor([label]))
        total_loss += loss

    return total_loss / len(bag_indices)
```

## Interview Angle

- "What is the difference between pipeline and joint entity-relation extraction?" — Pipeline does NER first, then classifies relations between extracted entities. Joint models perform both tasks simultaneously, preventing error propagation from NER to relation extraction and allowing entity representations to benefit from relation context.
- "How does distant supervision work and what are its limitations?" — Distant supervision aligns a knowledge base with text: if (e1, r, e2) is in the KB, all sentences containing e1 and e2 are labeled with relation r. The main limitation is label noise — a sentence may mention both entities without expressing the relation. Multi-instance learning and selective attention mitigate this.
- "What is the TACRED dataset and what makes it challenging?" — TACRED (Text Analysis Conference Relation Extraction Dataset) has 106K examples with 41 relation types (plus "no relation"). Challenges include class imbalance (most entity pairs are unrelated), long-tail relation types with few examples, and the need for contextual reasoning beyond lexical patterns.
- "How do entity markers improve BERT-based relation extraction?" — Entity markers ([E1], [/E1]) provide explicit boundary information for each entity, allowing BERT's self-attention to learn entity-specific representations. Without markers, the model must infer entity boundaries from token positions alone.
- "What is the difference between intra-sentence and cross-sentence relation extraction?" — Intra-sentence: both entities appear in the same sentence (most benchmark datasets). Cross-sentence: entities span sentence boundaries, requiring coreference resolution and document-level reasoning. Many real-world relations are cross-sentence.
- "How do you handle overlapping relations (same entity pair with multiple relations)?" — Use multi-label classification with sigmoid + binary cross-entropy per relation. The entity pair (Barack Obama, United States) may simultaneously have born_in, president_of, and citizen_of relations.
- "What evaluation metrics are used for relation extraction?" — Micro F1 (standard for TACRED), macro F1 (for imbalanced relation types), precision-recall curves. Strict evaluation requires exact entity boundary, entity type, and relation type matching. Partial scoring considers relation type correct if entities overlap.
- "How does relation extraction support knowledge graph construction?" — Extracted triples populate entities and relations in a knowledge graph. Deduplication (coreference) and entity linking (mapping surface forms to KB IDs) are essential for high-quality KG construction. Confidence scoring filters low-confidence triples.

## Common Mistakes & Misconceptions

- **Mistake:** Treating relation extraction as a single-label classification problem. The same entity pair can have multiple relations. Barack Obama has born_in, president_of, attended relations with different entities — but also multiple relations with the same entity (e.g., both president_of and influenced_by).
- **Mistake:** Ignoring entity types as features. The model should know that PERSON-LOCATION pairs are likely for born_in, while PERSON-ORGANIZATION pairs are likely for works_for. Entity type information is a strong prior.
- **Mistake:** Using distant supervision without addressing label noise. Most sentences containing two related entities do not express the relation. Without multi-instance learning or attention, the model learns from noisy negatives.
- **Mistake:** Evaluating relation extraction without entity boundary evaluation. A system that predicts the right relation but wrong entity span boundaries should be penalized. Strict F1 requires exact entity match.
- **Mistake:** Assuming relations are expressed at sentence level. Many relations are expressed across sentences ("Barack Obama was born in Hawaii. The state is known for its beaches." — the born_in relation between Obama and Hawaii spans two sentences).

## Connections

- **[Named Entity Recognition](named-entity-recognition.md)**: NER is the prerequisite for relation extraction — entities must be identified before relations between them can be classified. Pipeline approaches chain NER then relation extraction.
- **[Coreference Resolution](coreference-resolution.md)**: Coreference links entity mentions across sentences, enabling cross-sentence relation extraction. A relation expressed across two sentences requires coreference to connect the entity mentions.
- **[POS Tagging & Parsing](pos-tagging-parsing.md)**: Dependency parsing provides the syntactic path between entities, which is the primary feature for classical relation extraction. The shortest dependency path between entities captures their syntactic relationship.
- **[Text Classification](text-classification.md)**: Relation classification is a special case of text classification where the input includes entity boundary information. Many of the same architectures (CNNs, Transformers) apply.
- **[Knowledge Graphs](../../genai/structured-grounding/knowledge-graph-grounding.md)**: Relation extraction is the primary method for populating knowledge graphs from unstructured text. Extracted triples (e1, r, e2) become graph edges.
- **[Multilingual NLP](multilingual-nlp.md)**: Cross-lingual relation extraction transfers models trained on English to low-resource languages using multilingual BERT (mBERT) or XLM-R.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the difference between pipeline and joint entity-relation extraction?", "options": ["Pipeline always outperforms joint", "Pipeline performs NER then relation extraction as separate steps, allowing error propagation; joint models perform both tasks simultaneously, using shared representations to reduce cascade errors", "Joint models only work for English", "Pipeline models use BERT; joint models use LSTMs"], "correct": 1, "explanation": "Pipeline approaches first identify all entities, then classify relations for each entity pair. Errors in the NER step propagate to relation extraction (if an entity is missed, its relations cannot be extracted). Joint models share representations between the two tasks and can use relation information to improve entity identification."}, {"question": "What is the limitation of distant supervision for relation extraction?", "options": ["Distant supervision requires too much labeled data", "Distant supervision assumes that every sentence mentioning two related entities expresses their KB relation, but many such sentences are unrelated, creating label noise", "Distant supervision only works for English", "Distant supervision requires a neural network"], "correct": 1, "explanation": "If (Barack Obama, born_in, Honolulu) is in the KB, distant supervision labels every sentence containing both &#39;Barack Obama&#39; and &#39;Honolulu&#39; as &#39;born_in&#39;. But a sentence could be &#39;Barack Obama visited Honolulu in 2009&#39; which does not express the born_in relation. Multi-instance learning addresses this by assuming at least one sentence per entity pair is correct."}, {"question": "How do entity markers help BERT-based relation extraction?", "options": ["Entity markers are decorative and do not affect performance", "Entity markers ([E1], [/E1]) provide explicit boundary information, allowing BERT&#39;s self-attention to learn entity-specific span representations that improve relation classification", "Entity markers replace the [CLS] token", "Entity markers are only used for NER, not relation extraction"], "correct": 1, "explanation": "Without entity markers, the model must infer which token positions correspond to each entity. Markers provide explicit signals that the tokens between [E1] and [/E1] belong to entity 1, and the tokens between [E2] and [/E2] belong to entity 2. This significantly improves performance, especially when entities share tokens or have unusual boundaries."}, {"question": "What is the shortest dependency path and why is it useful for relation extraction?", "options": ["It is the number of words between two entities", "The shortest dependency path through the parse tree between two entity mentions captures their syntactic relationship; different relations have characteristic dependency path patterns", "It is only useful for traditional ML models", "It measures sentence difficulty"], "correct": 1, "explanation": "The dependency path between entities encodes their grammatical relationship. For &#39;born_in&#39;, the path might be entity1 → nsubj(pass) → &#39;born&#39; → prep_in → entity2. For &#39;works_for&#39;, the path might be entity1 → nsubj → &#39;works&#39; → prep_for → entity2. These patterns generalize across sentences with the same relation, making them powerful features."}, {"question": "Why does relation extraction require multi-label classification in practice?", "options": ["It does not; single-label is sufficient", "A single entity pair can have multiple valid relations simultaneously (e.g., Barack Obama and the United States have both &#39;president_of&#39; and &#39;born_in&#39; relations), requiring sigmoid + binary cross-entropy per relation type", "Multi-label is only needed for cross-sentence relations", "Multi-label applies to NER, not relation extraction"], "correct": 1, "explanation": "Most entity pairs have zero or one relation, but some pairs have multiple. Using softmax (single-label) forces the model to pick one relation even when multiple apply. Sigmoid with binary cross-entropy allows multiple relations to be active simultaneously, better matching real-world knowledge graphs."}]'></div>

<div class="flashcard-deck" data-deck-id="relation-extraction" data-cards='[
  {"front": "What is the difference between pipeline and joint entity-relation extraction?", "back": "Pipeline does NER then RE sequentially — error propagates. Joint models perform both simultaneously with shared representations."},
  {"front": "What is the limitation of distant supervision?", "back": "Labels every sentence containing both entities as expressing the KB relation, creating label noise when the sentence does not express the relation."},
  {"front": "How do entity markers improve BERT-based RE?", "back": "[E1]/[/E1] and [E2]/[/E2] provide explicit entity boundaries, enabling better span representations via self-attention."},
  {"front": "What is multi-instance learning for distant supervision?", "back": "Assume at least one sentence per entity pair is correct. Score all sentences, backpropagate only through the highest-scoring one."},
  {"front": "What is the difference between intra-sentence and cross-sentence RE?", "back": "Intra-sentence: entities in same sentence. Cross-sentence: entities span sentences, requiring coreference resolution."},
  {"front": "What evaluation metric is standard for TACRED?", "back": "Micro F1 (precision and recall across all relation types, dominated by frequent types). Macro F1 treats each relation equally."}
]'></div>

