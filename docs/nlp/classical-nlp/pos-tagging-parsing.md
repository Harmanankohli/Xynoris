---
title: "POS Tagging and Parsing"
tags:
  - nlp
  - classical-nlp
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# POS Tagging and Parsing

Part-of-speech tagging, dependency parsing, and constituency parsing for syntactic analysis of natural language.

## TL;DR

**POS (Part-of-Speech) tagging** labels each word in a sentence with its grammatical role: noun, verb, adjective, etc. "She ate a red apple" → "She" (pronoun), "ate" (verb), "a" (article), "red" (adjective), "apple" (noun). **Parsing** goes further — it identifies the grammatical relationships between words. Dependency parsing draws arrows: "ate" is the main verb, "She" is its subject, "apple" is its object, "red" modifies "apple." These structural representations are used as inputs to downstream NLP tasks like relation extraction (who did what to whom?) and coreference resolution (what does "she" refer to?). Classical methods used statistical sequence models; modern approaches use fine-tuned transformer models (BERT-based) and achieve near-human accuracy on standard test sets.

## Intuition

Think of POS tagging as labeling each word in a sentence with its part of speech — like sorting LEGO bricks by type (noun = 2x4 brick, verb = 1x2 brick, adjective = 1x1 brick). A parse tree shows how those bricks connect. Dependency parsing draws arrows from head words to their dependents — "ate" points to "she" (subject) and "apple" (object). Constituency parsing builds a tree showing phrase groupings — "[She] [ate [a red apple]]" — like showing which bricks form larger assemblies before they connect to the whole structure.

```mermaid
graph TD
    A["Input sentence"] --> B{POS Tagging}
    B --> C["Tagged tokens:<br/>She/PRP ate/VBD a/DT red/JJ apple/NN"]
    C --> D{Parsing}
    D --> E["Dependency Parse<br/>Head → dependent arrows"]
    D --> F["Constituency Parse<br/>Phrase structure tree"]
    E --> G["(root:ate, nsubj:She, obj:apple)"]
    F --> G

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### POS Tagging

**Hidden Markov Model (HMM):** The most likely tag sequence given the observed words:

$$ T^* = \arg\max_T P(W | T) P(T) = \arg\max_T \prod_{i=1}^{n} P(w_i | t_i) P(t_i | t_{i-1}) $$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to find the tag sequence that best explains the observed words by combining how likely each tag is to produce each word with how likely tags are to follow each other. **P(w_i | t_i)** is the emission probability — how often word **w_i** appears with tag **t_i** (e.g., "apple" with NN is common, "apple" with VB is rare). **P(t_i | t_{i-1})** is the transition probability — how often tag **t_i** follows **t_{i-1}** (e.g., ADJ → NOUN is common, DET → VERB is rare). The Viterbi algorithm efficiently finds the single best tag sequence without enumerating all possibilities.

**Transition-based tagging:** BiLSTM-CRF architectures replace HMMs. The BiLSTM encodes context, and the CRF layer jointly models tag transitions:

$$ P(T | W) = \frac{\exp(\sum_{i} s_i(t_i) + \sum_{i} T(t_{i-1}, t_i))}{\sum_{T'} \exp(\sum_{i} s_i(t'_i) + \sum_{i} T(t'_{i-1}, t'_i))} $$


where $s_i(t_i)$ is the BiLSTM score for tag $t_i$ at position $i$, and $T(t_{i-1}, t_i)$ is the transition score from tag $t_{i-1}$ to $t_i$.

### Dependency Parsing

**Arc-standard transition-based parsing:** A shift-reduce parser processes the sentence using a stack and a buffer with three actions:

- **SHIFT:** Move next word from buffer to stack
- **LEFT-ARC:** Add a left-dependent relation (head = stack top - 1, dependent = stack top)
- **RIGHT-ARC:** Add a right-dependent relation (head = stack top, dependent = stack top - 1)

A classifier (traditionally SVM, now neural) predicts the next action given features from the stack and buffer.

**Graph-based parsing:** Score all possible arcs independently and find the maximum spanning tree (MST):

$$ y^* = \arg\max_{y \in \mathcal{Y}(x)} \sum_{(i,j) \in y} \text{score}(x_i, x_j) $$

???+ eli5 "🧸 Explain Like I'm 5"
    Graph-based parsing scores every possible head→dependent arc (i,j) independently, then finds
    the valid dependency tree y that maximizes the total arc score. "Valid" means it must be a
    spanning tree (every word has exactly one head, no cycles). This is solved with the
    Chu-Liu/Edmonds MST algorithm. CKY (for constituency parsing) works similarly but bottom-up:
    score(A, i, k) asks "what's the best way to parse span [i,k] as phrase type A?" by trying
    every split point j and every grammar rule A→BC. Dynamic programming avoids re-computing
    sub-spans, making it O(n³) for sentence length n.

where $\mathcal{Y}(x)$ is the set of valid dependency trees for sentence $x$.

### Constituency Parsing

**CKY algorithm:** For a grammar in Chomsky Normal Form (CNF), dynamic programming finds the highest-scoring parse tree:

$$ \text{score}(A, i, k) = \max_{B, C, j} \text{score}(B, i, j) + \text{score}(C, j+1, k) + \text{rule}(A \rightarrow B C) $$

**Neural constituency parsing:** Use a chart-based parser with a neural scoring function, or a sequence-to-sequence model that linearizes the tree as a bracketed string.

## Key Equations

### Viterbi Decoding for POS Tagging


This equation gives the formal version of the idea in Viterbi Decoding for POS Tagging.

$$ v_t(j) = \max_{i} v_{t-1}(i) \cdot P(t_j | t_i) \cdot P(w_t | t_j) $$

???+ eli5 "🧸 Explain Like I'm 5"
    Viterbi fills a table: v_t(j) is "the best probability of reaching tag j at position t."
    You compute it by looking at all previous tags i, multiplying the best path to i by the
    transition probability P(t_j|t_i) and the word emission probability P(w_t|t_j). The CRF
    loss trains the model by pushing the true tag sequence to have higher score than all alternatives.
    The score = sum of per-token scores s_i(t_i) plus transition scores T(t_{i-1},t_i); the
    log Z(W) term (log partition function) normalizes by all possible sequences so the training
    gradient compares the right sequence against the full distribution.

The Viterbi algorithm finds the most probable tag sequence in $O(n K^2)$ time for $n$ words and $K$ tags.

### CRF Loss for POS Tagging


This equation gives the formal version of the idea in CRF Loss for POS Tagging.

$$ \mathcal{L} = -\log P(T | W) = -\left( \sum_{i} s_i(t_i) + \sum_{i} T(t_{i-1}, t_i) - \log Z(W) \right) $$

where $Z(W)$ is the partition function (sum over all possible tag sequences).

### Labeled Attachment Score (LAS)

The standard evaluation metric for dependency parsing:

$$ \text{LAS} = \frac{\text{\# tokens with correct head and label}}{\text{\# tokens (excluding punctuation)}} $$

???+ eli5 "🧸 Explain Like I'm 5"
    LAS grades a parsed sentence by counting how many words got both the right head and the right
    relation label. If "ate" should be the head of "pizza" with label "obj", that's only correct if
    the parser says exactly that — wrong head OR wrong label both count as wrong. UAS is the lenient
    version: it only checks the head, ignoring the label. LAS ≤ UAS always. For a sentence with 10
    content words, LAS = 0.9 means 9 got both right.

Unlabeled Attachment Score (UAS) ignores the relation label, just checking whether the head is correct.

## Code Implementation

### POS Tagging with NLTK (HMM)

```python
import nltk
from nltk import pos_tag, word_tokenize

nltk.download('averaged_perceptron_tagger')
nltk.download('punkt')

text = "She ate a red apple"
tokens = word_tokenize(text)
tagged = pos_tag(tokens)
# [('She', 'PRP'), ('ate', 'VBD'), ('a', 'DT'), ('red', 'JJ'), ('apple', 'NN')]
```

### POS Tagging with BERT + CRF (HuggingFace + TorchCRF)

```python
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from torchcrf import CRF

class BERTPOS(nn.Module):
    def __init__(self, bert_model, num_tags):
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_model)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_tags)
        self.crf = CRF(num_tags)

    def forward(self, input_ids, attention_mask, tags=None):
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        emissions = self.classifier(outputs.last_hidden_state)
        if tags is not None:
            loss = -self.crf(emissions, tags, mask=attention_mask.bool())
            return loss
        return self.crf.decode(emissions, mask=attention_mask.bool())


model = BERTPOS("bert-base-uncased", num_tags=17)  # Universal Dependencies tags
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

text = "She ate a red apple"
inputs = tokenizer(text, return_tensors="pt", padding=True)
preds = model(inputs.input_ids, inputs.attention_mask)
```

### Dependency Parsing with SpaCy

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("She ate a red apple")

for token in doc:
    print(f"{token.text:8} → {token.dep_:10} → {token.head.text}")
# She      → nsubj      → ate
# ate      → ROOT       → ate
# a        → det        → apple
# red      → amod       → apple
# apple    → obj        → ate
```

### Constituency Parsing with Benepar

```python
import benepar
import spacy

nlp = spacy.load("en_core_web_sm")
nlp.add_pipe("benepar", config={"model": "benepar_en3"})
doc = nlp("She ate a red apple")

sent = list(doc.sents)[0]
print(sent._.parse_string)
# (S (NP She) (VP ate (NP (DT a) (JJ red) (NN apple))))
```

### Transition-Based Dependency Parser (From Scratch)

```python
class ArcStandardParser:
    def __init__(self, classifier):
        self.classifier = classifier

    def parse(self, words):
        stack = []
        buffer = list(enumerate(words))  # [(idx, word), ...]
        arcs = []

        while buffer or len(stack) > 1:
            features = self._extract_features(stack, buffer)

            if not buffer:
                action = 'RIGHT_ARC'
            elif len(stack) < 2:
                action = 'SHIFT'
            else:
                action = self.classifier.predict(features)

            if action == 'SHIFT':
                stack.append(buffer.pop(0))
            elif action == 'LEFT_ARC':
                dependent = stack.pop(-2)  # second from top
                head = stack[-1]
                arcs.append((head[0], dependent[0], 'dep'))
            elif action == 'RIGHT_ARC':
                dependent = stack.pop()    # top
                head = stack[-1]
                arcs.append((head[0], dependent[0], 'dep'))

        return arcs

    def _extract_features(self, stack, buffer):
        # Feature extraction: POS tags, word forms, distance
        features = {}
        if len(stack) >= 2:
            features['s1_word'] = stack[-1][1]
            features['s2_word'] = stack[-2][1]
        if buffer:
            features['b1_word'] = buffer[0][1]
        return features
```

## Interview Angle

- "What is the difference between dependency and constituency parsing?" — Dependency parsing captures word-to-word relations (subject, object, modifier) as a directed graph. Constituency parsing captures phrase groupings (NP, VP) as a nested tree. Dependency is more flexible for free-word-order languages; constituency is better for understanding phrase boundaries.
- "How does the Viterbi algorithm work for POS tagging?" — Viterbi is a dynamic programming algorithm that finds the most probable tag sequence in O(nK²), where n is the sequence length and K is the number of tags. It maintains a trellis of best-path probabilities to each state at each position.
- "How do modern BERT-based POS taggers differ from HMM-based ones?" — BERT provides contextualized word representations that handle ambiguity (e.g., "bank" as noun vs. verb) without hand-crafted features. The CRF layer on top models tag dependencies jointly.
- "What is the arc-standard transition-based parsing algorithm?" — A shift-reduce algorithm with three actions: SHIFT (move word to stack), LEFT-ARC (create dependency with top-of-stack as dependent), RIGHT-ARC (create dependency with top as head).
- "How do you handle non-projective dependencies in parsing?" — Transition-based parsers assume projectivity (no crossing arcs). For non-projective trees (common in free-word-order languages), use graph-based parsers (MST decoding) or add SWAP actions to the transition system.
- "What is the Penn Treebank tagset and how does it differ from Universal Dependencies?" — Penn Treebank has ~45 tags (e.g., NN, NNS, NNP). Universal Dependencies has ~17 coarse tags (NOUN, PROPN) and is designed for cross-lingual consistency. UD also standardizes dependency relation labels.
- "How do you evaluate parsing quality?" — LAS (Labeled Attachment Score) checks whether each token has the correct head and relation label. UAS (Unlabeled Attachment Score) checks only the head. For constituency parsing, use PARSEVAL metrics (labeled precision, recall, F1).

## Common Mistakes & Misconceptions

- **Mistake:** Assuming POS tagging is a solved problem. While accuracy is high on news text (97%+), performance drops on social media, code-switched text, and domain-specific jargon.
- **Mistake:** Treating the Viterbi algorithm as the only option. CRF-based taggers can incorporate overlapping features and richer context. Viterbi on HMMs is a baseline, not a state-of-the-art solution.
- **Mistake:** Ignoring the distinction between coarse-grained and fine-grained tagsets. Universal Dependencies coarse tags are more robust for cross-lingual work; Penn Treebank fine tags are better for English-specific syntactic analysis.
- **Mistake:** Assuming dependency parses are always projective. Many languages (German, Dutch, Czech) have frequent non-projective constructions. Always check whether your parser handles them.
- **Mistake:** Using parsing before POS tagging without joint modeling. Errors in POS tagging propagate to parsing errors. Joint models that tag and parse simultaneously often outperform pipelined approaches.

## Connections

- **[Named Entity Recognition](named-entity-recognition.md)**: NER builds on POS tagging — identifying entities uses POS tags as features and follows syntactic patterns.
- **[Coreference Resolution](coreference-resolution.md)**: Coreference requires syntactic knowledge (subject-object relations, binding constraints) that parsing provides.
- **[Relation Extraction](relation-extraction.md)**: Relation extraction uses dependency paths between entities to identify semantic relationships — dependency parsing is a prerequisite.
- **[Text Classification](text-classification.md)**: POS tags and parse structures can serve as features for text classification, especially for genre detection and authorship attribution.
- **[RNNs and LSTMs](../../deep-learning/architectures/rnns-lstms-grus.md)**: BiLSTM-CRF architectures were the dominant approach for POS tagging before transformers.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the difference between dependency and constituency parsing?", "options": ["They are the same thing", "Dependency parsing produces directed word-to-word relations (subject, object); constituency parsing produces nested phrase structures (NP, VP)", "Dependency parsing is sentence-level; constituency is document-level", "Constituency parsing is only for English"], "correct": 1, "explanation": "Dependency parsing creates a graph where edges represent grammatical relations between words (head → dependent). Constituency parsing creates a hierarchical tree of phrase-level constituents (noun phrases, verb phrases)."}, {"question": "How does the Viterbi algorithm find the best tag sequence in an HMM?", "options": ["Viterbi enumerates all possible tag sequences", "Viterbi uses dynamic programming to find the most probable tag sequence in O(nK²) time by maintaining the best path to each state at each position", "Viterbi randomly samples tag sequences", "Viterbi only works for English"], "correct": 1, "explanation": "Viterbi computes the maximum probability of reaching each tag state at each position, storing backpointers. At the end, it traces back the highest-probability path through the trellis, avoiding enumerating all K^n sequences."}, {"question": "What is the Labeled Attachment Score (LAS)?", "options": ["The number of dependencies in a sentence", "The percentage of tokens for which both the head and the dependency relation label are correctly predicted", "A score for POS tagging accuracy", "The number of parse trees per sentence"], "correct": 1, "explanation": "LAS is the standard metric for dependency parsing evaluation. It measures the fraction of tokens where the predicted head word and dependency relation (e.g., nsubj, obj) both match the gold annotation."}, {"question": "What are the three actions in arc-standard transition-based parsing?", "options": ["START, END, PUSH", "SHIFT (move word to stack), LEFT-ARC (create left dependency), RIGHT-ARC (create right dependency)", "READ, WRITE, EXECUTE", "ADD, REMOVE, UPDATE"], "correct": 1, "explanation": "SHIFT moves the next word from the buffer to the stack. LEFT-ARC creates a dependency relation where the second-from-top stack item is the dependent of the top item. RIGHT-ARC creates a dependency where the top item is the dependent of the second-from-top."}, {"question": "Why does CRF-based POS tagging typically outperform HMM-based tagging?", "options": ["CRFs do not use transition probabilities", "CRFs can incorporate overlapping features and rich contextual information, and they directly model the conditional probability P(T|W) without requiring independence assumptions", "CRFs are faster to train", "CRFs use more training data"], "correct": 1, "explanation": "HMMs assume independence between observations and require emission and transition probabilities separately. CRFs directly model P(T|W) and can use arbitrary, overlapping features (word shape, prefix, suffix, context words, etc.) without independence assumptions."}]'></div>

<div class="flashcard-deck" data-deck-id="pos-tagging-parsing" data-cards='[
  {"front": "What is the difference between dependency and constituency parsing?", "back": "Dependency: word-to-word relations (head → dependent). Constituency: nested phrase structures (NP, VP, PP)."},
  {"front": "How does the Viterbi algorithm work for POS tagging?", "back": "Dynamic programming in O(nK²): maintain the best probability of reaching each tag state at each position, store backpointers, trace back the optimal path."},
  {"front": "What is LAS in dependency parsing?", "back": "Labeled Attachment Score: percentage of tokens with correct head and relation label. UAS ignores the relation label."},
  {"front": "What are the three actions in arc-standard parsing?", "back": "SHIFT (buffer → stack), LEFT-ARC (dependent = stack[-2]), RIGHT-ARC (dependent = stack[-1])."},
  {"front": "How do BERT-based POS taggers improve over HMMs?", "back": "Contextualized embeddings handle ambiguity without hand-crafted features. CRF layer jointly models tag transitions."},
  {"front": "What is the difference between Penn Treebank and Universal Dependencies tagsets?", "back": "PTB has ~45 fine-grained tags (NN, NNS, NNP). UD has ~17 coarse tags (NOUN, PROPN) designed for cross-lingual consistency."}
]'></div>

