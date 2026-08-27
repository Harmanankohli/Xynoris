---
title: "Sentiment Analysis"
tags:
  - nlp
  - classical-nlp
  - "difficulty: beginner"
last_reviewed: 2026-07
---
# Sentiment Analysis

Lexicon-based, machine learning, and deep learning approaches for determining sentiment polarity from text.

## TL;DR

Sentiment analysis determines whether a piece of text expresses positive, negative, or neutral sentiment. Approaches span three eras: lexicon-based methods (count positive/negative words from a predefined dictionary), classical ML (TF-IDF + SVM/Logistic Regression on n-gram features), and deep learning (RNNs, CNNs, transformers fine-tuned on labeled data). For most production applications, fine-tuned BERT models are the standard, but lexicon-based methods remain useful for domains without labeled data. Aspect-based sentiment analysis adds another dimension — identifying sentiment toward specific entities or attributes.

## Intuition

Think of sentiment analysis as teaching a computer to read emotional tone. A lexicon-based approach is like giving the computer a dictionary of happy words ("great", "amazing") and sad words ("terrible", "awful"), then counting which type appears more. A machine learning approach shows the computer thousands of labeled examples ("This movie was fantastic" → positive) so it learns word patterns on its own. A deep learning approach reads the entire sentence in context — understanding that "not bad" is positive and "this movie is a disaster waiting to happen" conveys no actual disaster, just criticism.

```mermaid
graph TD
    A["Input text"] --> B{Approach}
    B --> C["Lexicon-based<br/>VADER, TextBlob"]
    B --> D["Classical ML<br/>TF-IDF + SVM/LR"]
    B --> E["Deep Learning<br/>BERT fine-tune"]
    C --> F["Count sentiment words<br/>from dictionary"]
    D --> G["Learn patterns from<br/>labeled examples"]
    E --> H["Contextual understanding<br/>via transformers"]
    F --> I["Predicted polarity"]
    G --> I
    H --> I

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How It Works

### Lexicon-Based Sentiment

Lexicon methods use a pre-built dictionary of words with sentiment scores. VADER (Valence Aware Dictionary and sEntiment Reasoner) is the most popular — it handles intensifiers ("very good"), negations ("not good"), and emoji.

The compound score normalizes the sum of word intensities to [-1, 1]:

$$ \text{compound} = \frac{\sum \text{valence}(w_i)}{\sqrt{\sum \text{valence}(w_i)^2 + \alpha}} $$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to add up all the happy and sad word scores, then squeeze the total into a number between -1 and 1 so different texts are comparable. **valence(w_i)** is the sentiment strength of word **i** (e.g., "horrible" = -1.9, "okay" = 0.4). Adding them up directly would make long reviews always score higher than short ones. The denominator **√(Σ valence² + α)** normalizes by the total intensity, so a 100-word review and a 10-word review end up in the same range. The **α** is a small constant (typically 15) that prevents division by zero and dampens very short texts.

Thresholds: compound > 0.05 → positive, < -0.05 → negative, else neutral.

### Classical ML Approach

Convert text to TF-IDF features (unigrams and bigrams) and train a classifier:

$$ P(y = c | \mathbf{x}) = \frac{\exp(\mathbf{w}_c \cdot \mathbf{x})}{\sum_{c'} \exp(\mathbf{w}_{c'} \cdot \mathbf{x})} $$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to give each sentiment class (positive, negative, neutral) a score based on the words in the text, then pick the highest-scoring class. **w_c** is a vector of learned weights for class **c** — each word in the vocabulary has a weight indicating how much it supports or opposes that class. Multiplying **w_c · x** adds up the weights of all words in the current text for class **c**. The softmax turns these raw scores into probabilities that sum to 1 across all classes. Whichever class gets the highest probability wins.

### Deep Learning Approach

Fine-tune a pre-trained transformer like BERT by adding a classification head on top of the `[CLS]` token:

$$\mathbf{d} = h_{\text{[CLS]}}^{(L)}$$

This line isolates the intermediate quantity that the next equation solves or substitutes.



$$P(y | \mathbf{x}) = \text{softmax}(W \cdot \mathbf{d} + b)$$

In plain terms, this gives the quantity the next section builds on.



### Aspect-Based Sentiment Analysis (ABSA)

Instead of predicting overall sentiment, ABSA identifies sentiment toward specific aspects of a product or service. For "The battery lasts long but the screen is dim", aspect-specific predictions are: {battery: positive, screen: negative}. Approaches use joint models that extract aspects and classify sentiment simultaneously using sequence labeling or span-based methods.

## Key Equations

### Cross-Entropy Loss for Sentiment

Minimize cross-entropy between predicted sentiment probabilities and true labels:

$$\mathcal{L} = -\sum_{c=1}^{C} y_c \log P(y=c | \mathbf{x})$$


???+ eli5 "🧸 Explain Like I'm 5"
    The plain idea is to punish the model more when it's confidently wrong and less when it's confidently right. **y_c** is 1 for the true class and 0 for all others — this is the one-hot encoding that says "the correct answer is class 2." **log P(y=c | x)** is the log-probability the model assigns to class **c**. If the model predicts 0.99 for the correct class, log(0.99) ≈ -0.01 → small loss. If it predicts 0.01 for the correct class, log(0.01) = -4.6 → large loss. The negative sign flips log-probabilities (which are always ≤ 0) to positive losses.

### F1 Score for Imbalanced Sentiment

When one sentiment class dominates (e.g., 80% positive reviews), accuracy is misleading. Macro F1 treats all classes equally:

$$F_1^{\text{macro}} = \frac{1}{C} \sum_{c=1}^{C} \frac{2 \cdot \text{TP}_c}{2 \cdot \text{TP}_c + \text{FP}_c + \text{FN}_c}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For F1 Score for Imbalanced Sentiment, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


## Code Implementation

### VADER Lexicon-Based Sentiment

```python
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()
text = "This product is absolutely amazing! I love it."
scores = analyzer.polarity_scores(text)
# {'neg': 0.0, 'neu': 0.275, 'pos': 0.725, 'compound': 0.886}

if scores['compound'] >= 0.05:
    sentiment = 'positive'
elif scores['compound'] <= -0.05:
    sentiment = 'negative'
else:
    sentiment = 'neutral'
```

### TF-IDF + Logistic Regression (Scikit-Learn)

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

texts = ["I loved this movie", "Terrible product, waste of money",
         "It was okay, nothing special", "Absolutely fantastic!"]
labels = ["positive", "negative", "neutral", "positive"]

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=42
)

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))),
    ('clf', LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')),
])
pipeline.fit(X_train, y_train)
preds = pipeline.predict(X_test)
print(classification_report(y_test, preds))
```

### Fine-Tuned BERT for Sentiment (HuggingFace)

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer
from datasets import Dataset

model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=3  # positive, negative, neutral
)

texts = ["I loved this movie", "Terrible product, waste of money",
         "It was okay, nothing special"]
labels = [0, 1, 2]  # 0=pos, 1=neg, 2=neu

dataset = Dataset.from_dict({"text": texts, "label": labels})

def tokenize(batch):
    return tokenizer(batch["text"], padding=True, truncation=True, max_length=128)

dataset = dataset.map(tokenize, batched=True)

args = TrainingArguments(
    output_dir="./sentiment_model",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
)

trainer = Trainer(model=model, args=args, train_dataset=dataset)
trainer.train()
```

## Interview Angle

- "Compare lexicon-based, ML, and deep learning approaches for sentiment analysis. When would you use each?" — Lexicon for zero-labeling scenarios or domain exploration; ML for structured, small datasets with interpretability needs; DL for large datasets where context matters.
- "How do you handle sarcasm and negation in sentiment analysis?" — Negation scope handling (treat "not good" as a feature), contextual embeddings from BERT capture negation patterns implicitly, but sarcasm remains an open problem.
- "What is aspect-based sentiment analysis and how does it differ from document-level?" — ABSA predicts sentiment toward specific entities or attributes, requiring joint entity extraction and sentiment classification.
- "How do you evaluate sentiment analysis on imbalanced data?" — Avoid accuracy. Use macro F1, precision-recall curves per class, and confusion matrices.
- "How would you build a sentiment analysis system for a domain with no labeled data?" — Start with VADER or TextBlob. Use the lexicon scores as weak labels. Optionally, use an LLM with few-shot prompting to generate pseudo-labels.
- "What is the difference between polarity detection and emotion detection?" — Polarity (positive/negative/neutral) is a coarse classification. Emotion detection uses finer-grained categories like anger, joy, sadness, fear.
- "How do you handle multilingual sentiment analysis?" — Use multilingual BERT (mBERT) or XLM-R, or translate all text to English first (though this loses cultural nuance).

## Common Mistakes & Misconceptions

- **Mistake:** Treating neutral as a catch-all. Neutral examples often contain both positive and negative signals — "The battery lasts long but the screen is dim" is not neutral, it's mixed. Consider aspect-based analysis or multi-label classification.
- **Mistake:** Assuming lexicon methods work across domains. VADER's dictionary was built for social media. A word like "sick" is positive in slang ("That trick was sick!") but negative in medical contexts. Domain adaptation is essential.
- **Mistake:** Using accuracy for evaluation. A 90% accuracy could mean the model just predicts "positive" for everything. Always check per-class metrics.
- **Mistake:** Ignoring negation scope. Simple bag-of-words models treat "not good" as two separate words, losing the reversal of sentiment. Use bigram features or dependency-aware methods.

## Connections

- **[Text Classification](text-classification.md)**: Sentiment analysis is the most common application of text classification, using the same TF-IDF and BERT-based approaches.
- **[TF-IDF & Bag of Words](tfidf-bow.md)**: Feature extraction for classical sentiment analysis uses TF-IDF vectors.
- **[BERT Family](../language-models/bert-family.md)**: Fine-tuned BERT is the standard for modern sentiment analysis, capturing contextual sentiment signals.
- **[Named Entity Recognition](named-entity-recognition.md)**: NER is a prerequisite for aspect-based sentiment analysis, which identifies sentiment toward specific entities.
- **[Logistic Regression](../../ml-fundamentals/supervised-learning/logistic-regression.md)**: The workhorse classifier for classical ML sentiment analysis.
- **[Classification Metrics](../../ml-fundamentals/evaluation-metrics/classification-metrics.md)**: Macro F1, precision, recall for evaluating imbalanced sentiment datasets.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What approach would you use for sentiment analysis in a domain with zero labeled data?", "options": ["Fine-tune BERT from scratch", "Use a lexicon-based method like VADER, which requires no training data and works out of the box", "Train a CNN on unlabeled data", "Use reinforcement learning"], "correct": 1, "explanation": "VADER and other lexicon-based methods require no labeled data. They use pre-built sentiment dictionaries with valence scores. While less accurate than supervised methods, they provide a zero-shot baseline."}, {"question": "Why is accuracy a poor metric for sentiment analysis?", "options": ["Accuracy is always the best metric", "Because a model that always predicts the majority class can achieve high accuracy on imbalanced data without learning anything about sentiment", "Accuracy only works for regression", "Accuracy requires normalized data"], "correct": 1, "explanation": "On a 90% positive, 5% negative, 5% neutral dataset, a model that always predicts positive achieves 90% accuracy despite never detecting negative or neutral sentiment. Macro F1 treats all classes equally."}, {"question": "What is aspect-based sentiment analysis?", "options": ["Analyzing sentiment of the entire document", "Identifying sentiment toward specific entities or attributes within the text, such as battery=positive and screen=negative in a product review", "Counting positive and negative words", "Translating sentiment across languages"], "correct": 1, "explanation": "ABSA goes beyond document-level polarity to assign sentiment to specific aspects. For &#39;The food was great but service was slow&#39;, document-level might predict neutral, but ABSA predicts food=positive and service=negative."}, {"question": "What is the biggest challenge for lexicon-based sentiment analysis across domains?", "options": ["Lexicon methods are too slow", "Words have different sentiment connotations across domains (e.g., sick is positive in slang but negative in medical contexts), requiring domain-specific lexicons", "Lexicon methods need GPUs", "No challenge exists"], "correct": 1, "explanation": "Lexicons are domain-dependent. A word like light might be positive for a backpack review but neutral for a physics textbook. Domain-specific lexicons or adaptation methods are needed."}, {"question": "How does negation affect sentiment analysis and how is it typically handled?", "options": ["Negation has no effect on sentiment", "Negation reverses sentiment polarity (not good = bad). Simple bag-of-words models miss this, but bigram features (not_good) or contextual embeddings capture the reversal", "Negation only matters for neutral texts", "Negation is handled automatically by all methods"], "correct": 1, "explanation": "Negation scoping is a well-known challenge. &#39;Not bad&#39; is positive, but a unigram model sees not (negative) and bad (negative) separately. Solutions include appending _NEG to words within a negation window or relying on contextual embeddings."}]'></div>

<div class="flashcard-deck" data-deck-id="sentiment-analysis" data-cards='[
  {"front": "What is the VADER compound score formula?", "back": "compound = Σ valence(w_i) / √(Σ valence(w_i)² + α), normalized to [-1, 1] with thresholds > 0.05 = positive, < -0.05 = negative."},
  {"front": "What approach should you use for sentiment analysis with zero labeled data?", "back": "Lexicon-based methods like VADER or TextBlob require no training data and provide a zero-shot baseline."},
  {"front": "Why is accuracy a poor metric for sentiment analysis?", "back": "On imbalanced data, a majority-class predictor can achieve high accuracy without learning. Use macro F1 to treat all classes equally."},
  {"front": "What is aspect-based sentiment analysis (ABSA)?", "back": "ABSA identifies sentiment toward specific entities or attributes within text, requiring joint entity extraction and sentiment classification."},
  {"front": "How do you handle negation in sentiment analysis?", "back": "Use bigram features (not_good), append _NEG to words within negation scope, or rely on contextual embeddings from transformers that capture negation patterns."},
  {"front": "What is the difference between polarity detection and emotion detection?", "back": "Polarity is coarse (positive/negative/neutral). Emotion detection uses finer categories like anger, joy, sadness, fear."}
]'></div>

