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
```

## How It Works

### Classical Pipeline

**Step 1 — Feature extraction:** Convert text to numerical features using TF-IDF or Bag of Words.

**Step 2 — Classification:** Feed features to a classifier:

- **Naive Bayes:** Assumes features are conditionally independent given the class. Fast, works surprisingly well with TF-IDF features.

$$P(c | \mathbf{x}) \propto P(c) \prod_{i=1}^{n} P(x_i | c)$$

- **Logistic Regression:** Models the probability of each class as a sigmoid/softmax of a linear combination of features.

$$P(y = c | \mathbf{x}) = \frac{\exp(\mathbf{w}_c \cdot \mathbf{x})}{\sum_{c'} \exp(\mathbf{w}_{c'} \cdot \mathbf{x})}$$

- **SVM:** Finds the maximum-margin hyperplane separating classes in TF-IDF space. Often uses linear kernel for high-dimensional text features.

**Advantages:** Interpretable (feature weights reveal which words matter), fast to train, strong on small datasets.

### Deep Learning Pipeline

**Step 1 — Embedding:** Map tokens to dense vectors (pre-trained or learned).

**Step 2 — Encoding:** Produce a fixed-size representation of the entire sequence:

- **CNN (Kim 2015):** Apply 1D convolutions with different kernel sizes (3, 4, 5) to capture n-gram features, then max-pool over time.

$$c_i = \text{ReLU}(W \cdot x_{i:i+k-1} + b)$$

$$\hat{c} = \max(c_1, c_2, \dots, c_{n-k+1})$$

- **BiLSTM:** Process the sequence in both directions, use the final hidden state (or attention-weighted sum) as the document representation.

$$h_t = [\overrightarrow{\text{LSTM}}(x_t); \overleftarrow{\text{LSTM}}(x_t)]$$

$$\mathbf{d} = \text{Attention}(h_1, \dots, h_T) \quad \text{or} \quad \mathbf{d} = h_T$$

- **Transformer (BERT):** Use the `[CLS]` token's final hidden state as the document representation.

$$\mathbf{d} = h_{\text{[CLS]}}^{(L)}$$

**Step 3 — Classification head:** Apply a linear layer + softmax to predict the class.

$$P(y = c | \mathbf{x}) = \text{softmax}(W \cdot \mathbf{d} + b)_c$$

### Multi-Label vs. Multi-Class

**Multi-class:** Each document gets exactly one label from $C$ classes. Uses softmax + cross-entropy:

$$\mathcal{L} = -\sum_{c=1}^{C} y_c \log P(y=c | \mathbf{x})$$

**Multi-label:** Each document can have zero or more labels. Uses $C$ independent binary classifiers with sigmoid + binary cross-entropy:

$$\mathcal{L} = -\sum_{c=1}^{C} \left[ y_c \log \sigma(z_c) + (1 - y_c) \log(1 - \sigma(z_c)) \right]$$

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

$$\mathcal{L} = -\log \frac{\exp(z_y)}{\sum_{c=1}^{C} \exp(z_c)}$$

- $z_y$: logit for the true class
- $C$: number of classes

### Binary Cross-Entropy (Multi-Label)

$$\mathcal{L} = -\frac{1}{C} \sum_{c=1}^{C} \left[ y_c \log \sigma(z_c) + (1 - y_c) \log(1 - \sigma(z_c)) \right]$$

### Macro vs. Micro F1

**Micro F1:** Compute TP, FP, FN globally across all classes, then calculate F1. Dominated by frequent classes.

$$F_1^{\text{micro}} = \frac{2 \cdot \sum_c \text{TP}_c}{2 \cdot \sum_c \text{TP}_c + \sum_c \text{FP}_c + \sum_c \text{FN}_c}$$

**Macro F1:** Compute F1 per class, then average. Treats all classes equally, important for imbalanced datasets.

$$F_1^{\text{macro}} = \frac{1}{C} \sum_{c=1}^{C} F_{1,c}$$

### Naive Bayes (Multinomial)

$$\hat{c} = \arg\max_c \left[ \log P(c) + \sum_{i=1}^{V} x_i \log P(w_i | c) \right]$$

where $x_i$ is the count of word $i$ in the document, and:

$$P(w_i | c) = \frac{\text{count}(w_i, c) + \alpha}{\sum_j \text{count}(w_j, c) + \alpha V}$$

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
- **[BERT Family](../../language-models/bert-family.md)**: BERT and its variants are the standard backbone for text classification. The `[CLS]` token's representation is designed specifically for this task.
- **[Logistic Regression](../../ml-fundamentals/supervised-learning/logistic-regression.md)**: Logistic regression is the workhorse classifier for TF-IDF features in text classification.
- **[Classification Metrics](../../ml-fundamentals/evaluation-metrics/classification-metrics.md)**: Precision, recall, F1, and confusion matrices are essential for evaluating text classifiers, especially with imbalanced data.
- **[Transfer Learning](../../deep-learning/training-practices/transfer-learning.md)**: Fine-tuning pre-trained language models for text classification is the canonical example of transfer learning in NLP.
