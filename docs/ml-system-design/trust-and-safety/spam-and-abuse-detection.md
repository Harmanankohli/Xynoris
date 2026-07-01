# Spam and Abuse Detection

## Problem Statement

Design a comprehensive spam and abuse detection system covering email spam, review fraud, comment spam, and messaging abuse (harassment, scams, phishing). The system must operate in real-time, adapt to evolving tactics, and balance detection with user experience.

---

## Requirements

### Functional

| Requirement | Description |
|---|---|
| Email spam detection | Classify inbound email as spam/ham |
| Review fraud detection | Detect fake reviews on marketplace platforms |
| Comment spam | Detect spam in comments, forums, Q&A |
| Messaging abuse | Detect harassment, scams, phishing in DMs |
| Feedback loop | Incorporate user reports and manual labels |
| Real-time + batch | Real-time filtering + batch analysis |

### Non-Functional

| Requirement | Target |
|---|---|
| Email latency | <100ms per email |
| Review latency | <1s for new reviews |
| Comment latency | <200ms for new comments |
| Scale | Billions of emails/day, millions of reviews/day |
| False positive rate | <0.01% (ham classified as spam) |
| Availability | 99.99% |

---

## Spam and Abuse Taxonomy

```mermaid
graph TB
    subgraph "Spam Types"
        EMAIL[Email Spam]
        REVIEW[Review Fraud]
        COMMENT[Comment Spam]
        MESSAGING[Messaging Abuse]
    end

    subgraph "Abuse Types"
        HARASSMENT[Harassment]
        SCAMS[Scams]
        PHISHING[Phishing]
        LINK_SPAM[Link Spam]
        SEO_SPAM[SEO Spam]
    end

    EMAIL --> PHISHING
    EMAIL --> SCAMS
    REVIEW --> FAKE_REVIEWS[Fake Positive/Negative]
    COMMENT --> LINK_SPAM
    MESSAGING --> HARASSMENT
    MESSAGING --> SCAMS
    MESSAGING --> PHISHING
```

---

## High-Level Architecture

```mermaid
graph TB
    subgraph "Content Sources"
        EMAIL_IN[Inbound Email]
        REVIEW_IN[New Review]
        COMMENT_IN[New Comment]
        MESSAGE_IN[New Message]
    end

    subgraph "Feature Engineering"
        CONTENT_FE[Content Features]
        BEHAVIOR_FE[Behavioral Features]
        NETWORK_FE[Network Features]
        TEMPORAL_FE[Temporal Features]
        REPUTATION[Reputation Score]
    end

    subgraph "Detection Models"
        RULES[Rule Engine]
        ML_MODEL[ML Classifier]
        ANOMALY[Anomaly Detection]
        GRAPH[Graph Analysis]
    end

    subgraph "Decision"
        SCORE[Spam Score]
        ACTION[Action Engine]
    end

    subgraph "Actions"
        BLOCK[Block/Reject]
        QUARANTINE[Quarantine]
        FOLDER[Spam Folder]
        LABEL[Label/Warning]
        ALLOW[Allow]
    end

    subgraph "Feedback"
        USER_REPORT[User Reports]
        HAM_CORRECTION[Not Spam Reports]
        MANUAL_LABEL[Manual Labels]
        MODEL_UPDATE[Model Update]
    end

    EMAIL_IN --> CONTENT_FE
    REVIEW_IN --> BEHAVIOR_FE
    COMMENT_IN --> CONTENT_FE
    MESSAGE_IN --> BEHAVIOR_FE

    CONTENT_FE --> RULES
    CONTENT_FE --> ML_MODEL
    BEHAVIOR_FE --> ML_MODEL
    NETWORK_FE --> GRAPH
    TEMPORAL_FE --> ANOMALY
    REPUTATION --> SCORE

    RULES --> SCORE
    ML_MODEL --> SCORE
    ANOMALY --> SCORE
    GRAPH --> SCORE

    SCORE --> ACTION
    ACTION --> BLOCK
    ACTION --> QUARANTINE
    ACTION --> FOLDER
    ACTION --> LABEL
    ACTION --> ALLOW

    USER_REPORT --> MODEL_UPDATE
    HAM_CORRECTION --> MODEL_UPDATE
    MANUAL_LABEL --> MODEL_UPDATE
```

---

## Email Spam Detection

### Feature Categories

| Category | Features | Signal Strength |
|---|---|---|
| Header analysis | SPF, DKIM, DMARC results, sender domain age | High |
| Content | Subject/body text, HTML structure, image-to-text ratio | Medium |
| Sender reputation | Historical spam rate, IP/domain reputation | High |
| Recipient patterns | Bulk recipients, recipient engagement | Medium |
| Attachments | File types, macros, sandboxing results | High |
| URLs | Domain reputation, URL shorteners, redirects | High |

### Header Analysis

```python
def analyze_headers(email):
    signals = {}

    # Authentication
    signals['spf_pass'] = email.spf_result == 'pass'
    signals['dkim_pass'] = email.dkim_result == 'pass'
    signals['dmarc_pass'] = email.dmarc_result == 'pass'

    # Sender analysis
    signals['sender_domain_age'] = whois_age(email.sender_domain)
    signals['sender_ip_reputation'] = ip_reputation(email.sender_ip)
    signals['reply_to_mismatch'] = email.reply_to != email.sender

    # Routing
    signals['hop_count'] = len(email.received_headers)
    signals['unusual_routing'] = detect_unusual_routing(email)

    return signals
```

### Deep Learning for Email

| Model | Input | Use Case |
|---|---|---|
| BERT | Email body text | Content classification |
| CNN | Email HTML structure | Template detection |
| LSTM | Email sequence (conversation) | Thread-level spam |
| URL encoder | Extracted URLs | Phishing detection |
| Ensemble | All features combined | Final classification |

---

## Review Fraud Detection

### Types of Review Fraud

| Type | Description | Detection |
|---|---|---|
| Fake positive | Paid reviews boosting ratings | Behavioral + network |
| Fake negative | Competitor attack reviews | Behavioral + content |
| Review hijacking | Reusing reviews from other products | Content matching |
| Incentivized | Reviews in exchange for free products | Disclosure detection |
| Review merging | Combining reviews from different products | Metadata analysis |

### Feature Engineering for Reviews

| Feature Category | Examples |
|---|---|
| Reviewer behavior | Review frequency, rating distribution, review timing |
| Review content | Text length, sentiment, specificity, language quality |
| Product context | Product category, price point, launch timing |
| Network | Reviewer-product graph, reviewer clusters |
| Temporal | Burst patterns, time-of-day distribution |

### Review Fraud Detection Model

```mermaid
graph TB
    subgraph "Review Signals"
        TEXT[Review Text]
        RATING[Star Rating]
        REVIEWER[Reviewer Profile]
        PRODUCT[Product Context]
        TIMING[Temporal Patterns]
    end

    subgraph "Feature Extraction"
        TEXT_EMB[BERT Embedding]
        BEHAVIOR[Behavioral Features]
        NETWORK[Network Features]
        TEMPORAL[Temporal Features]
    end

    subgraph "Detection"
        ML[ML Classifier]
        RULES[Rule Engine]
        GRAPH[Graph Analysis]
    end

    TEXT --> TEXT_EMB
    RATING --> BEHAVIOR
    REVIEWER --> BEHAVIOR
    PRODUCT --> BEHAVIOR
    TIMING --> TEMPORAL

    TEXT_EMB --> ML
    BEHAVIOR --> ML
    NETWORK --> GRAPH
    TEMPORAL --> ML

    ML --> SCORE[Fake Probability]
    RULES --> SCORE
    GRAPH --> SCORE
```

---

## Comment Spam Detection

### Signals

| Signal | Description |
|---|---|
| Content repetition | Same/similar comments across posts |
| Link density | High ratio of links to text |
| Account age | New accounts posting immediately |
| Posting velocity | Unusually high posting rate |
| Engagement pattern | Comments but never receives replies |
| Language quality | Gibberish, machine-translated text |

### Real-Time Pipeline

```python
class CommentSpamDetector:
    def __init__(self):
        self.text_model = load_model('comment_classifier')
        self.reputation_cache = RedisCache('reputation')
        self.duplicate_detector = SimHashIndex()

    def score_comment(self, comment):
        # Content features
        text_score = self.text_model.predict(comment.text)

        # Duplicate detection
        is_near_duplicate = self.duplicate_detector.query(
            simhash(comment.text), threshold=0.9
        )

        # User reputation
        reputation = self.reputation_cache.get(comment.user_id)

        # Behavioral features
        velocity = self.get_posting_velocity(comment.user_id)

        # Combine signals
        spam_score = combine_scores(
            text_score=text_score,
            is_duplicate=is_near_duplicate,
            reputation=reputation,
            velocity=velocity
        )

        return spam_score
```

---

## Messaging Abuse Detection

### Abuse Categories

| Category | Examples | Detection Approach |
|---|---|---|
| Harassment | Threats, bullying, hate | Content classification |
| Scams | Romance scams, investment scams | Pattern + content |
| Phishing | Fake login pages, credential theft | URL + content analysis |
| Unsolicited messaging | Spam DMs, mass messaging | Behavioral + rate limiting |
| Sextortion | Blackmail with intimate content | Pattern matching |

### Scam Detection

```mermaid
graph TB
    subgraph "Scam Signals"
        CONTENT[Message Content]
        BEHAVIOR[Messaging Behavior]
        NETWORK[Network Patterns]
        URL[URL Analysis]
    end

    subgraph "Detection"
        NLP[NLP Classifier]
        PATTERN[Pattern Matching]
        GRAPH[Graph Analysis]
        URL_CHECK[URL Reputation]
    end

    CONTENT --> NLP
    BEHAVIOR --> PATTERN
    NETWORK --> GRAPH
    URL --> URL_CHECK

    NLP --> SCORE[Scam Score]
    PATTERN --> SCORE
    GRAPH --> SCORE
    URL_CHECK --> SCORE
```

### Scam Pattern Detection

| Pattern | Description | Example |
|---|---|---|
| Rapid escalation | Moving from platform to external channel | "Let's talk on WhatsApp" |
| Financial request | Asking for money or financial info | "I need help with rent" |
| Urgency creation | Time pressure tactics | "This offer expires today" |
| Identity inconsistency | Story changes over time | Different job, location |
| Template matching | Known scam scripts | Nigerian prince, romance scam |

---

## Feature Engineering

### Content Features

| Feature | Description | Computation |
|---|---|---|
| Text length | Character/word count | Simple |
| URL count | Number of links | Regex |
| Caps ratio | Uppercase to lowercase ratio | Simple |
| Special char ratio | Non-alphanumeric characters | Simple |
| Language detection | Detected language | FastText |
| Perplexity | Language model perplexity | GPT-2/LLM |
| Embedding | Semantic representation | BERT |

### Behavioral Features

| Feature | Description | Window |
|---|---|---|
| Post count | Number of posts/messages | 1h, 24h, 7d |
| Unique targets | Distinct users messaged | 24h |
| Response rate | Replies received / messages sent | 7d |
| Report rate | Times reported by others | 30d |
| Account age | Days since registration | N/A |
| Activity pattern | Time-of-day distribution | 30d |

### Network Features

| Feature | Description |
|---|---|
| Shared IP count | Accounts on same IP |
| Shared device count | Accounts on same device |
| Graph centrality | Position in user interaction graph |
| Community membership | Cluster in social graph |
| Mutual connections | Shared connections with target |

### Temporal Features

| Feature | Description |
|---|---|
| Time since last post | Posting frequency |
| Burst detection | Sudden spike in activity |
| Regularity | Consistency of posting intervals |
| Time-of-day | Activity relative to normal patterns |
| Day-of-week | Weekend vs. weekday patterns |

---

## Real-Time vs. Batch Processing

### Real-Time Pipeline

| Component | Latency | Technology |
|---|---|---|
| Feature extraction | 10ms | In-memory computation |
| Rule engine | 5ms | Compiled rules |
| ML inference | 20ms | ONNX Runtime |
| Duplicate check | 10ms | SimHash + Redis |
| Action | 5ms | Synchronous |
| **Total** | **<50ms** | **Inline with request** |

### Batch Pipeline

| Component | Frequency | Technology |
|---|---|---|
| Reputation update | Hourly | Spark |
| Network analysis | Daily | GraphX/Neo4j |
| Model retraining | Daily | PyTorch/TensorFlow |
| Trend analysis | Hourly | Streaming aggregation |
| Historical sweep | Weekly | Spark |

---

## Feedback Loops

### User Reports

```mermaid
graph LR
    USER[User Reports Spam] --> QUEUE[Report Queue]
    QUEUE --> TRIAGE[Triage Engine]
    TRIAGE --> AUTO[Auto-Action]
    TRIAGE --> REVIEW[Human Review]
    AUTO --> LABEL[Label as Spam]
    REVIEW --> LABEL
    LABEL --> RETRAIN[Retrain Model]
    LABEL --> REPUTATION[Update Reputation]
```

### Active Learning

| Strategy | Description |
|---|---|
| Uncertainty sampling | Label items where model is uncertain |
| Diversity sampling | Label diverse set of uncertain items |
| Committee disagreement | Label where multiple models disagree |
| Expected model change | Label items that would most change model |
| Cost-sensitive | Prioritize labeling high-impact items |

### Handling Feedback Bias

| Bias | Description | Mitigation |
|---|---|---|
| Report bias | Users report some spam more than others | Calibrate with random sampling |
| Confirmation bias | Model reinforces its own decisions | Exploration (random overrides) |
| Survivorship bias | Only see spam that wasn't caught | Honeypot accounts, random audit |
| Label delay | Spam labels come late | Proxy labels, fast feedback loops |

---

## Interview Tips

### What Interviewers Look For

| Dimension | Strong Answer Includes |
|---|---|
| Feature engineering | Content, behavioral, network, temporal features |
| Real-time vs. batch | Clear separation of what needs to be real-time |
| Feedback loops | User reports, active learning, handling bias |
| Adversarial robustness | How spammers adapt, how to stay ahead |
| False positive trade-off | Impact of blocking legitimate users |
| Scale | Processing billions of items per day |

### Common Follow-Up Questions

1. **"How do you handle a new spam campaign?"** — Rapid detection through anomaly detection (burst patterns), quick rule deployment, emergency model update, retroactive sweep of recent content.

2. **"What's the cost of a false positive?"** — Depends on context: email false positive = missed important message (high cost), comment false positive = user frustration (medium cost). Design thresholds accordingly.

3. **"How do you detect sophisticated phishing?"** — URL analysis (domain age, SSL cert, visual similarity to legitimate sites), content analysis (urgency, impersonation), sender reputation, sandboxed link following.

4. **"How do you handle adversarial attacks on your model?"** — Ensemble diversity, feature obfuscation, regular model refresh, adversarial training, rule-based fallbacks for known attack patterns.

### Key Metrics

| Metric | Definition | Target |
|---|---|---|
| Spam catch rate | % of spam correctly identified | >99.5% |
| False positive rate | % of legitimate classified as spam | <0.01% |
| Precision | TP / (TP + FP) | >99.9% |
| Recall | TP / (TP + FN) | >99.5% |
| Time to detection | Avg time from spam posted to caught | <1 minute |
| User report rate | Spam reports per 1000 messages | Decreasing trend |
| Appeal success rate | % of appeals that reverse decision | <1% |

---

## Summary

Spam and abuse detection requires: (1) multi-layered feature engineering spanning content, behavioral, network, and temporal signals, (2) real-time classification for inline filtering with batch processing for deeper analysis, (3) feedback loops that incorporate user reports and handle labeling bias, (4) adversarial robustness through diverse models and rapid adaptation, and (5) careful calibration of thresholds based on the cost of false positives in each context. The key insight is that no single feature is sufficient — spammers can fake any individual signal, but behavioral consistency across time and network structure is much harder to maintain.
