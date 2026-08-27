---
title: "Text Classification"
tags:
  - nlp
  - classical-nlp
  - text-classification
  - "difficulty: beginner"
last_reviewed: 2026-07
---
# Text Classification

Assigning predefined categories to text documents. The most common NLP task, ranging from sentiment analysis and spam detection to topic labeling and intent classification. Approaches span from classical TF-IDF + classifiers to fine-tuned transformers.

## TL;DR

Text classification maps a variable-length text input to one or more discrete labels. Classical pipelines use TF-IDF features with Naive Bayes, Logistic Regression, or SVM. Deep learning approaches use CNNs, RNNs, or transformers to learn task-specific representations end-to-end. Multi-class classification uses softmax cross-entropy; multi-label uses sigmoid + binary cross-entropy per label. For small datasets, TF-IDF + Logistic Regression is a surprisingly strong baseline. For large datasets, fine-tuned BERT is the standard.

## Intuition

Think of text classification as teaching someone to sort mail. You show them examples: "Your invoice is attached" goes in the "Finance" bin, "Meeting at 3pm" goes in "Calendar", "Congratulations! You won!" goes in "Spam." Over time, they learn which words and patterns indicate each category. Classical methods count word frequencies; deep learning methods learn to read the full text and understand context.

```mermaid
graph TD
    A["Input text"] --> B{Approach}
    B --> C["Classical: TF-IDF + classifier"]
    B --> D["Deep: Embed → Encode → Classify"]
    C --> E["Interpretable, fast, works on small data"]
    D --> F["Contextual, handles nuance, needs more data"]
    E --> G["Predicted label"]
    F --> G

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Classical Pipeline

**Step 1 — Feature extraction:** Convert text to numerical features using TF-IDF or Bag of Words.

**Step 2 — Classification:** Feed features to a classifier:

- **Naive Bayes:** Assumes features are conditionally independent given the class. Fast, works surprisingly well with TF-IDF features.

$$P(c | \mathbf{x}) \propto P(c) \prod_{i=1}^{n} P(x_i | c)$$

- **Logistic Regression:** Models the probability of each class as a sigmoid/softmax of a linear combination of features.

$$P(y = c | \mathbf{x}) = \frac{\exp(\mathbf{w}_c \cdot \mathbf{x})}{\sum_{c'} \exp(\mathbf{w}_{c'} \cdot \mathbf{x})}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Naive Bayes: class c gets score P(c) × product of P(each feature | c). The prior P(c) says
    how common the class is, and each P(x_i|c) says "given this class, how likely is this word to
    appear?" All features multiply independently — hence the "naive" assumption. Logistic Regression
    is a linear scorer: w_c · x is a dot product (sum of weighted features) for class c, and
    softmax normalizes all class scores to probabilities. The class with the highest weighted sum
    wins. Both are linear classifiers over TF-IDF features but LR has no independence assumption.

- **SVM:** Finds the maximum-margin hyperplane separating classes in TF-IDF space. Often uses linear kernel for high-dimensional text features.

**Advantages:** Interpretable (feature weights reveal which words matter), fast to train, strong on small datasets.

### Deep Learning Pipeline

**Step 1 — Embedding:** Map tokens to dense vectors (pre-trained or learned).

**Step 2 — Encoding:** Produce a fixed-size representation of the entire sequence:

- **CNN (Kim 2015):** Apply 1D convolutions with different kernel sizes (3, 4, 5) to capture n-gram features, then max-pool over time.

$$c_i = \text{ReLU}(W \cdot x_{i:i+k-1} + b)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Deep Learning Pipeline, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.

Max-pooling over time selects the most salient feature from each filter.

$$\hat{c} = \max(c_1, c_2, \dots, c_{n-k+1})$$

Max-pooling captures the strongest signal from each convolutional filter.

- **BiLSTM:** Process the sequence in both directions, use the final hidden state (or attention-weighted sum) as the document representation.

$$h_t = [\overrightarrow{\text{LSTM}}(x_t); \overleftarrow{\text{LSTM}}(x_t)]$$

The document representation can be obtained via attention or the final hidden state.

$$\mathbf{d} = \text{Attention}(h_1, \dots, h_T) \quad \text{or} \quad \mathbf{d} = h_T$$

???+ eli5 "🧸 Explain Like I'm 5"
    CNN for text: each filter W slides a window of k words across the sequence, computing one
    feature c_i per position (ReLU activates it). Max-pooling picks the highest value across all
    positions — the strongest signal that filter detected anywhere in the text. Multiple filters
    with different k's detect different phrase lengths. BiLSTM reads the sequence forward and
    backward, giving each position a hidden state h_t that knows context from both directions.
    The document vector d can be the final h_T (what the LSTM remembered at the end) or an
    attention-weighted average (let the model decide which positions matter most).

- **Transformer (BERT):** Use the `[CLS]` token's final hidden state as the document representation.

$$\mathbf{d} = h_{\text{[CLS]}}^{(L)}$$

**Step 3 — Classification head:** Apply a linear layer + softmax to predict the class.

$$P(y = c | \mathbf{x}) = \text{softmax}(W \cdot \mathbf{d} + b)_c$$

???+ eli5 "🧸 Explain Like I'm 5"
    BERT adds a special [CLS] token at the start of every input. After L transformer layers, its
    hidden state h^{(L)}_{[CLS]} has "read" the whole sequence via self-attention — it's a summary
    vector for the entire document. The classification head is simple: multiply d by weights W, add
    bias b, apply softmax to get class probabilities. Training fine-tunes both the BERT weights and
    the classification head together, so BERT's representations adapt to the specific task.

The softmax ensures the output is a proper probability distribution over classes.

### Multi-Label vs. Multi-Class

**Multi-class:** Each document gets exactly one label from $C$ classes. Uses softmax + cross-entropy:

$$\mathcal{L} = -\sum_{c=1}^{C} y_c \log P(y=c | \mathbf{x})$$

**Multi-label:** Each document can have zero or more labels. Uses $C$ independent binary classifiers with sigmoid + binary cross-entropy:

$$\mathcal{L} = -\sum_{c=1}^{C} \left[ y_c \log \sigma(z_c) + (1 - y_c) \log(1 - \sigma(z_c)) \right]$$

???+ eli5 "🧸 Explain Like I'm 5"
    Multi-class cross-entropy: each document belongs to exactly one class. y_c = 1 for the right
    class, 0 otherwise. -log P(right class) is the loss — the more probability on the correct
    class, the lower the loss. Multi-label is different: now each class c is an independent yes/no
    question. σ(z_c) is the probability of label c being present. Binary cross-entropy sums the
    loss for each label: -y_c·log(σ) penalizes missing a present label, -(1-y_c)·log(1-σ) penalizes
    falsely asserting an absent label. All C labels are optimized simultaneously.

where $z_c = \mathbf{w}_c \cdot \mathbf{d} + b_c$ is the logit for class $c$.

### Handling Class Imbalance

Real-world datasets are often imbalanced (90% negative, 10% positive). Solutions:

- **Class weights:** Weight the loss for each class inversely proportional to its frequency
- **Oversampling:** Duplicate minority-class examples (or use SMOTE)
- **Focal loss:** Downweight easy (well-classified) examples, focusing training on hard examples:

$$\mathcal{L}_{\text{focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$


where $p_t$ is the model's predicted probability for the true class, and $\gamma > 0$ is the focusing parameter.

## Key Equations

### Softmax Cross-Entropy (Multi-Class)

This loss measures how far the predicted probability distribution is from the true class label, penalizing low confidence on the correct answer.

$$\mathcal{L} = -\log \frac{\exp(z_y)}{\sum_{c=1}^{C} \exp(z_c)}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to penalize the model for not being confident about the correct class. **z_y** is the logit (raw score) for the true class, and **Σ exp(z_c)** sums the exponentiated logits for all **C** classes. Their ratio **exp(z_y) / Σ exp(z_c)** is the softmax probability for the correct class — near 1 if the model is confident, near 0 if it is confused. Taking **−log** flips probability to loss: confident correct prediction → loss near 0; wrong and confused → large loss. Minimizing pushes the model to make **z_y** much larger than all other **z_c**.

Minimizing this loss pushes the model to assign high probability to the correct class while suppressing the logits for all other classes.
- $z_y$: logit for the true class
- $C$: number of classes

### Binary Cross-Entropy (Multi-Label)

This loss treats each class as an independent binary decision, penalizing the model separately for each incorrect prediction.

$$\mathcal{L} = -\frac{1}{C} \sum_{c=1}^{C} \left[ y_c \log \sigma(z_c) + (1 - y_c) \log(1 - \sigma(z_c)) \right]$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to score each label independently: is the document tagged with class **c** or not? **y_c** is 1 if the document truly has label **c**, 0 otherwise. **σ(z_c)** is the sigmoid probability for label **c** — how confident the model is that label **c** applies. When **y_c = 1** the term becomes **−log σ(z_c)**, punishing low confidence on a true label. When **y_c = 0** it becomes **−log(1 − σ(z_c))**, punishing high confidence on a false label. Averaging over all **C** classes gives an equal vote to every label regardless of how often it appears.

Unlike softmax, this formulation allows multiple classes to be active simultaneously since each class probability is computed independently.

### Macro vs. Micro F1

**Micro F1:** Compute TP, FP, FN globally across all classes, then calculate F1. Dominated by frequent classes.

$$F_1^{\text{micro}} = \frac{2 \cdot \sum_c \text{TP}_c}{2 \cdot \sum_c \text{TP}_c + \sum_c \text{FP}_c + \sum_c \text{FN}_c$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to pool all prediction outcomes first, then compute one F1. **TP_c** is the count of true positives for class **c** — examples correctly predicted as class **c**. **FP_c** is false positives (predicted **c** but wrong) and **FN_c** is false negatives (missed true **c** examples). Summing **Σ TP_c**, **Σ FP_c**, **Σ FN_c** across all classes merges everything into one big confusion tally before computing F1. This means a class with 1000 examples swamps a class with 10, so micro F1 is dominated by the most frequent classes.

Micro F1 is dominated by frequent classes. Macro F1 computes F1 per class and averages, treating all classes equally.

$$F_1^{\text{macro}} = \frac{1}{C} \sum_{c=1}^{C} F_{1,c}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to give every class an equal vote regardless of how often it appears. **F_{1,c}** is the ordinary F1 score computed separately for class **c** alone. The formula just averages those **C** per-class F1 scores. A rare class with 10 examples counts just as much as a common class with 10,000. That makes macro F1 more sensitive to how well the model handles tail classes — if it ignores a rare class entirely, **F_{1,c} = 0** drags the average down hard.

Macro F1 treats each class equally regardless of its frequency.

### Naive Bayes (Multinomial)

This classifier selects the class with the highest combined log-probability from the class prior and the word-count-weighted likelihood of each word.

$$\hat{c} = \arg\max_c \left[ \log P(c) + \sum_{i=1}^{V} x_i \log P(w_i | c) \right]$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to pick the class whose prior plus word evidence add up to the highest log-score. **log P(c)** is the log prior — how often class **c** appears in training data regardless of word content. For each word **i** in the vocabulary, **x_i** is its count in the current document and **log P(wᵢ | c)** is the log-probability that class **c** produces word **i**. Multiplying count by log-probability and summing is the log of the multinomial likelihood. Adding the prior makes it Bayes' rule in log space: class with highest combined score wins. Working in log space turns the product of many small probabilities into a sum, avoiding underflow.

where $x_i$ is the count of word $i$ in the document. The word probability given the class is estimated with Laplace smoothing:

$$P(w_i | c) = \frac{\text{count}(w_i, c) + \alpha}{\sum_j \text{count}(w_j, c) + \alpha V}$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to prevent any word from getting probability 0 by pretending to have seen every word **α** extra times. **count(wᵢ, c)** is how many times word **i** actually appeared in class **c** training documents. Adding **α** (usually 1) to the numerator ensures even unseen words get a small nonzero count. The denominator **Σⱼ count(wⱼ, c) + αV** rescales so all word probabilities still sum to 1, where **V** is the vocabulary size. Without this smoothing, a word missing from any class's training data would give **log P(wᵢ | c) = −∞**, making the whole class score −∞ — one unseen word kills the classifier.

The additive smoothing parameter $\alpha$ prevents zero probabilities for unseen words, ensuring the classifier never assigns zero probability to a new word-class combination.

with Laplace smoothing parameter $\alpha$ (typically $\alpha = 1$).

## Code Implementation

### TF-IDF + Logistic Regression (Scikit-Learn)

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(sublinear_tf=True, max_features=50000,
                               ngram_range=(1, 2))),
    ('clf', LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')),
])

pipeline.fit(train_texts, train_labels)
predictions = pipeline.predict(test_texts)
print(classification_report(test_labels, predictions))
```

### CNN Text Classifier (PyTorch)

```python
import torch
import torch.nn as nn

class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes, kernel_sizes=[3, 4, 5],
                 num_filters=100):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        embeds = self.embedding(x).transpose(1, 2)  # (batch, embed_dim, seq_len)
        conv_outs = [torch.relu(conv(embeds)).max(dim=2)[0] for conv in self.convs]
        # Each conv_out: (batch, num_filters)
        out = torch.cat(conv_outs, dim=1)  # (batch, num_filters * len(kernel_sizes))
        out = self.dropout(out)
        return self.fc(out)  # (batch, num_classes)
```

### Fine-Tuned BERT for Classification (HuggingFace)

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer
import torch

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=4
)

def tokenize(batch):
    return tokenizer(batch["text"], padding=True, truncation=True,
                     max_length=256)

# Tokenize dataset
train_dataset = train_dataset.map(tokenize, batched=True)

# Training
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    evaluation_strategy="epoch",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)
trainer.train()
```

### Naive Bayes from Scratch

```python
import numpy as np
from collections import Counter

class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_log_prior = {}
        self.feature_log_prob = {}
        self.classes = []

    def fit(self, X, y):
        # X: sparse or dense (n_docs, vocab_size), y: (n_docs,)
        self.classes = np.unique(y)
        n_docs = X.shape[0]

        for c in self.classes:
            X_c = X[y == c]
            self.class_log_prior[c] = np.log(X_c.shape[0] / n_docs)

            # Word counts for this class + Laplace smoothing
            word_counts = np.array(X_c.sum(axis=0)).flatten() + self.alpha
            total_counts = word_counts.sum()
            self.feature_log_prob[c] = np.log(word_counts / total_counts)

    def predict(self, X):
        predictions = []
        for x in X:
            scores = {}
            for c in self.classes:
                scores[c] = self.class_log_prior[c]
                scores[c] += np.dot(x, self.feature_log_prob[c])
            predictions.append(max(scores, key=scores.get))
        return np.array(predictions)
```

## Interview Angle

**What interviewers ask:**
- "How would you approach a text classification problem with limited labeled data?" — Start with TF-IDF + Logistic Regression as a baseline. If insufficient, use few-shot prompting with an LLM, data augmentation, or fine-tune a pre-trained model with gradual unfreezing.
- "When would you use a CNN vs. RNN vs. Transformer for text classification?" — CNN for local patterns (n-grams), RNN for sequential dependencies, Transformer for long-range context. In practice, fine-tuned BERT is the default unless latency or data constraints dictate otherwise.
- "How do you handle multi-label classification?" — Replace softmax with sigmoid per class, use binary cross-entropy, and set a threshold (typically 0.5) for each label independently.

**What they look for:**
- Practical knowledge of when to use simple vs. complex methods
- Understanding of evaluation metrics (macro F1 for imbalanced data, micro F1 for balanced)
- Awareness of real-world considerations: latency, interpretability, data labeling cost

## Common Follow-Up Questions

- **Q: How do you choose between macro and micro F1?**
  A: Use macro F1 when all classes are equally important (regardless of frequency). Use micro F1 when you care about overall accuracy across all examples. In imbalanced datasets, macro F1 reveals whether the model struggles on rare classes.

- **Q: What's the best baseline for text classification?**
  A: TF-IDF (uni+bigrams, sublinear TF) + Logistic Regression (with class_weight='balanced'). This baseline is fast to train, interpretable, and often within a few points of fine-tuned BERT on datasets with < 10K examples.

- **Q: How do you handle very long documents?**
  A: Truncate to the first 512 tokens (BERT limit), use hierarchical models (encode chunks separately then aggregate), or use Longformer/BigBird which handle longer contexts. For classical methods, TF-IDF has no length limit.

- **Q: How do you deal with domain-specific text (medical, legal)?**
  A: Domain-specific pre-trained models (BioBERT, LegalBERT) significantly outperform general models. If no pre-trained model exists, continue pre-training BERT on domain text before fine-tuning on the classification task.

## Common Mistakes & Misconceptions

- **Mistake:** Jumping to deep learning without establishing a baseline. Always start with TF-IDF + Logistic Regression. If it achieves 92% accuracy and you need 94%, deep learning might help. If it achieves 60%, the problem is likely data quality, not model complexity.
- **Mistake:** Using accuracy for imbalanced datasets. A model that always predicts the majority class achieves 90% accuracy on a 90/10 split. Use F1, precision-recall curves, or AUC instead.
- **Mistake:** Not using class weights with imbalanced data. Without `class_weight='balanced'`, the model optimizes for overall accuracy and ignores minority classes.
- **Mistake:** Applying BERT's tokenizer during inference but a different tokenizer during training. The tokenizer must be consistent — always use the same tokenizer that the model was trained with.
- **Mistake:** Fine-tuning BERT with too high a learning rate. BERT's pre-trained weights are valuable; a learning rate above 5e-5 often causes catastrophic forgetting, destroying the general language understanding the model already has.

## Connections

- **[TF-IDF & Bag of Words](tfidf-bow.md)**: TF-IDF features are the standard input for classical text classifiers. Understanding TF-IDF is a prerequisite for understanding the classical pipeline.
- **[Named Entity Recognition](named-entity-recognition.md)**: NER is per-token classification, while text classification is per-document. Both use similar modeling approaches but different output structures.
- **[BERT Family](../language-models/bert-family.md)**: BERT and its variants are the standard backbone for text classification. The `[CLS]` token's representation is designed specifically for this task.
- **[Logistic Regression](../../ml-fundamentals/supervised-learning/logistic-regression.md)**: Logistic regression is the workhorse classifier for TF-IDF features in text classification.
- **[Classification Metrics](../../ml-fundamentals/evaluation-metrics/classification-metrics.md)**: Precision, recall, F1, and confusion matrices are essential for evaluating text classifiers, especially with imbalanced data.
- **[Transfer Learning](../../deep-learning/training-practices/transfer-learning.md)**: Fine-tuning pre-trained language models for text classification is the canonical example of transfer learning in NLP.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the best baseline for text classification with limited labeled data?", "options": ["Fine-tuned BERT with no modifications", "TF-IDF (uni+bigrams, sublinear TF) + Logistic Regression with class_weight=&#39;balanced&#39;, which is fast, interpretable, and often within a few points of fine-tuned BERT on datasets under 10K examples", "A simple keyword matching system", "Training a large language model from scratch"], "correct": 1, "explanation": "TF-IDF + Logistic Regression is a surprisingly strong baseline that requires no GPU, trains in seconds, and provides interpretable feature weights. On small datasets (under 10K examples), it often matches or exceeds deep learning approaches because it does not need to learn language representations from scratch."}, {"question": "What is the difference between multi-class and multi-label classification in terms of model architecture?", "options": ["They use identical architectures", "Multi-class uses softmax + cross-entropy for exactly one label, while multi-label uses C independent sigmoid classifiers + binary cross-entropy allowing zero or more labels per document", "Multi-label requires more training data than multi-class", "Multi-class cannot handle more than 10 categories"], "correct": 1, "explanation": "Multi-class classification (one label from C classes) uses softmax normalization across all classes, ensuring probabilities sum to 1. Multi-label classification (any subset of C labels) uses C independent binary classifiers with sigmoid activation, each producing an independent probability that the label applies."}, {"question": "Why is focal loss useful for text classification with imbalanced data?", "options": ["Focal loss increases the learning rate", "Focal loss downweights easy well-classified examples and focuses training on hard misclassified examples, addressing class imbalance without requiring explicit oversampling", "Focal loss eliminates the need for class weights", "Focal loss only works with neural networks"], "correct": 1, "explanation": "Focal loss modulates the standard cross-entropy with (1-p_t)^gamma, where p_t is the model&#39;s predicted probability for the true class. Easy examples (high p_t) contribute less to the loss, while hard examples (low p_t) dominate. This naturally handles class imbalance by focusing learning on difficult cases."}, {"question": "When would you choose a CNN over a Transformer for text classification?", "options": ["CNNs are always preferred for text", "CNNs capture local n-gram patterns efficiently and are faster to train and infer, making them suitable when latency is critical and the classification depends on local keyword patterns rather than long-range context", "Transformers cannot handle text classification", "CNNs require more training data than Transformers"], "correct": 1, "explanation": "CNNs with different kernel sizes (3, 4, 5) capture n-gram features and max-pool to create document representations. They are significantly faster than Transformers for inference and work well when classification depends on local patterns (keyword detection, sentiment phrases). Transformers excel when long-range context matters."}, {"question": "What is the recommended learning rate range for fine-tuning BERT on text classification?", "options": ["Same as pre-training rate of 3e-4", "1e-5 to 5e-5, because BERT&#39;s pre-trained weights encode valuable language understanding that is destroyed by higher learning rates", "0.1 or higher for fast convergence", "Learning rate does not matter for fine-tuning"], "correct": 1, "explanation": "BERT&#39;s pre-trained weights encode syntax, semantics, and world knowledge. A learning rate above 5e-5 causes catastrophic forgetting, destroying this general language understanding. The sweet spot of 1e-5 to 5e-5 adapts the model to the target task while preserving pre-trained knowledge."}]'></div>

<div class="flashcard-deck" data-deck-id="text-classification" data-cards='[
  {"front": "What is the best baseline for text classification with limited labeled data?", "back": "TF-IDF (uni+bigrams, sublinear TF) + Logistic Regression with class_weight=balanced. It is fast, interpretable, and often within a few points of fine-tuned BERT on datasets under 10K examples."},
  {"front": "What is the difference between multi-class and multi-label classification architectures?", "back": "Multi-class uses softmax + cross-entropy for exactly one label from C classes. Multi-label uses C independent sigmoid classifiers + binary cross-entropy, allowing zero or more labels per document."},
  {"front": "Why is focal loss useful for imbalanced text classification?", "back": "Focal loss downweights easy well-classified examples and focuses training on hard misclassified examples, addressing class imbalance without requiring explicit oversampling."},
  {"front": "How do you choose between macro and micro F1?", "back": "Use macro F1 when all classes are equally important regardless of frequency. Use micro F1 when you care about overall accuracy across all examples. Macro F1 reveals struggles on rare classes."},
  {"front": "How do you handle very long documents for text classification?", "back": "Truncate to first 512 tokens (BERT limit), use hierarchical models (encode chunks separately then aggregate), or use Longformer/BigBird. For classical methods, TF-IDF has no length limit."},
  {"front": "What is the difference between fine-tuning BERT and training from scratch for text classification?", "back": "Pre-trained models converge faster and generalize better with limited labeled data. Training from scratch requires orders of magnitude more data. Fine-tuning with LR above 5e-5 causes catastrophic forgetting."},
  {"front": "How do you deal with domain-specific text like medical or legal?", "back": "Domain-specific pre-trained models (BioBERT, LegalBERT) significantly outperform general models. If none exists, continue pre-training BERT on domain text before fine-tuning on the classification task."}
]'></div>

