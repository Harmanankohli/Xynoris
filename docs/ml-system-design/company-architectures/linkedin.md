---
title: How LinkedIn Does ML
tags:
  - ml-system-design
  - company-architectures
  - linkedin
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# How LinkedIn Does ML

LinkedIn serves 900M+ members with ML-powered feed ranking, people recommendations, job matching, and messaging optimization. Their ML problems are unique: professional graphs, infrequent but high-stakes interactions, and a two-sided job marketplace. The stakes are higher here — bad recommendations affect careers, not just entertainment.

???+ eli5 "🧸 Explain Like I'm 5"
    LinkedIn uses ML to decide: which posts appear in your feed, which people you might know, and which jobs to show you. The unique challenge is that professional interactions are rare and high-stakes — you don't apply to jobs every day, so the model has far less data than a social network. Bad recommendations feel more serious: a missed job opportunity has real career consequences, unlike missing a funny video.

---

## The Professional Network Challenge

LinkedIn's ML problems differ from consumer social networks:

| Dimension | Consumer Social | LinkedIn |
|-----------|----------------|----------|
| Engagement frequency | Daily | Weekly/monthly |
| Content type | Entertainment | Professional |
| Graph structure | Social | Professional |
| Monetization | Ads | Ads + subscriptions + recruiting |
| Stakes | Low | Career decisions |

```mermaid
graph TD
    A[900M+ Members] --> B[Feed Ranking]
    A --> C[People You May Know]
    A --> D[Job Recommendations]
    A --> E[InMail Optimization]
    A --> F[Search]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Feed Ranking

### The Meaningful Engagement Problem

LinkedIn's feed ranking is distinctive because it optimizes for **meaningful social interactions**, not just engagement.

```mermaid
graph TD
    A[Post Created] --> B[Initial Distribution]
    B --> C[Engagement Signals]
    C --> D[Ranking Model]
    D --> E[Expanded Distribution]
    E --> F[More Signals]
    F --> G{Viral?}
    G -->|Yes| E
    G -->|No| H[Steady State]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Ranking Signals

| Signal Category | Examples | Weight |
|-----------------|----------|--------|
| Affinity | Connection strength, profile views, interactions | High |
| Content quality | Creator engagement rate, dwell time, comments | High |
| Recency | Time since posted | Medium |
| Content type | Text, image, video, article, poll | Medium |
| Member preferences | Past engagement patterns | Medium |

### Multi-Objective Optimization

LinkedIn optimizes for multiple objectives simultaneously:

```text
score = w1 * P(like) + w2 * P(comment) + w3 * P(share) + w4 * dwell_time - w5 * P(hide) - w6 * P(report)
```

The key innovation: **negative signals** (hide, report, "not interested") are weighted heavily to prevent low-quality content from spreading.

### Real-Time Personalization

The feed ranking system updates in real-time:
- New posts from connections get immediate distribution
- Engagement within the first hour determines viral potential
- Member activity (scrolling, clicking) updates personalization signals

---

## People You May Know (PYMK)

### The Connection Prediction Problem

PYMK is one of LinkedIn's most important growth features. It predicts **who a member would want to connect with**.

```mermaid
graph TD
    A[Member] --> B[Candidate Generation]
    B --> C[Scoring Model]
    C --> D[Ranking]
    D --> E[PYMK Suggestions]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Candidate Generation

| Source | Method |
|--------|--------|
| 2nd-degree connections | Graph traversal (friends of friends) |
| Same company | Organizational graph |
| Same school | Education graph |
| Similar skills | Skill embeddings |
| Email contacts | Contact import |

### Scoring Features

| Feature Category | Examples |
|------------------|---------|
| Graph distance | Mutual connections count, shortest path |
| Affinity | Shared companies, schools, skills |
| Activity | Profile views, search co-occurrence |
| Demographic | Location, industry, seniority |
| Temporal | Recently joined, recently changed jobs |

### Graph-Based ML

LinkedIn uses **graph neural networks** for connection prediction:

```mermaid
graph LR
    A[Member Node] --> B[GNN Layer 1]
    B --> C[GNN Layer 2]
    C --> D[Member Embedding]
    D --> E[Similarity Score]
    F[Connection Node] --> B

linkStyle default stroke:#888,stroke-width:1.5px;
```

The GNN aggregates information from a member's neighborhood to produce embeddings that capture network position.

---

## Job Recommendations

### Two-Sided Marketplace

Job recommendations are a **two-sided matching problem**:

| Side | Objective |
|------|-----------|
| Job seeker | Find relevant, attainable jobs |
| Recruiter | Find qualified, interested candidates |

```mermaid
graph TD
    A[Job Posting] --> D[Matching Model]
    B[Member Profile] --> D
    D --> E[Candidate-Job Score]
    E --> F[Job Recommendations to Member]
    E --> G[Candidate Recommendations to Recruiter]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Matching Signals

| Signal | Direction | Example |
|--------|-----------|---------|
| Skill match | Both | Member has required skills |
| Experience level | Both | Years of experience alignment |
| Location | Both | Geographic compatibility |
| Seniority | Both | Title level matching |
| Industry | Both | Domain expertise |
| Activity | Member | Recently searched similar jobs |
| Response rate | Member | Historical application response |

### Cold Start for New Postings

New job postings have no interaction data. LinkedIn uses:
- **Content-based features**: Title, description, requirements
- **Company features**: Historical posting performance
- **Skill extraction**: NLP on job descriptions

---

## InMail Optimization

### The InMail Problem

InMail is LinkedIn's direct messaging to non-connections. It is a critical revenue driver for LinkedIn Premium and Recruiter.

```mermaid
graph LR
    A[Recruiter Sends InMail] --> B[ML Pipeline]
    B --> C[Response Probability]
    C --> D[Delivery Optimization]
    D --> E[Candidate Sees InMail]
    E --> F{Response?}

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Response Prediction

The model predicts **P(response | InMail, sender, recipient)**:

| Feature | Signal |
|---------|--------|
| Sender | Title, company, connection degree |
| Recipient | Open to opportunities flag, activity level |
| Message | Length, personalization, tone |
| Context | Job match quality, timing |
| History | Past InMail response rates |

### Personalized Outreach

ML helps recruiters craft better InMails:
- **Subject line suggestions**: Based on what has worked for similar candidates
- **Timing optimization**: When is the recipient most active?
- **Template ranking**: Which templates have highest response rates?

---

## AI at Scale

### Serving 900M+ Members

LinkedIn's infrastructure must handle:

| Challenge | Solution |
|-----------|----------|
| Latency | Model serving < 10ms for feed ranking |
| Scale | Billions of predictions per day |
| Freshness | Real-time feature updates |
| Availability | 99.99% uptime for core features |

### ML Infrastructure

```mermaid
graph TD
    A[Data Sources] --> B[Feature Store]
    B --> C[Training Pipeline]
    C --> D[Model Registry]
    D --> E[Serving Layer]
    E --> F[Online Predictions]
    E --> G[Batch Predictions]
    H[Monitoring] --> E

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Component | Technology |
|-----------|-----------|
| Feature Store | Custom (Feature Store) |
| Training | Spark, PyTorch, TensorFlow |
| Serving | Custom (Pro-ML) |
| Monitoring | Custom (DeText, metrics) |

### Model Types in Production

| Domain | Model Type | Latency |
|--------|-----------|---------|
| Feed ranking | Deep neural network | < 10ms |
| PYMK | Graph neural network | < 50ms |
| Job matching | Gradient boosted trees + DNN | < 100ms |
| Search | Learning-to-rank | < 50ms |
| InMail optimization | Logistic regression + DNN | < 100ms |

### A/B Testing at Scale

LinkedIn runs hundreds of experiments:

| Metric | Usage |
|--------|-------|
| Feed engagement | Likes, comments, shares, dwell time |
| Connection requests sent | PYMK effectiveness |
| Job applications | Job recommendation quality |
| InMail response rate | Messaging optimization |
| Session length | Overall platform engagement |

---

## Content Understanding

### NLP for Professional Content

LinkedIn processes professional content differently:

| Content Type | NLP Application |
|--------------|-----------------|
| Posts | Topic extraction, sentiment, quality scoring |
| Articles | Topic classification, expertise detection |
| Job postings | Skill extraction, requirement parsing |
| Profiles | Skill endorsement, title normalization |

### Skill Extraction

LinkedIn maintains a **skills taxonomy** with 40,000+ skills:

```mermaid
graph TD
    A[Raw Text] --> B[NLP Pipeline]
    B --> C[Skill Extraction]
    C --> D[Skill Taxonomy Matching]
    D --> E[Member Skill Profile]
    D --> F[Job Skill Requirements]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Key Papers and Blog Posts

| Paper / Post | Key Contribution |
|--------------|-----------------|
| "LinkedIn Feed Ranking" (2020) | Multi-objective optimization for meaningful engagement |
| "PYMK: Connection Recommendations" (2016) | Graph-based connection prediction |
| "Job Recommendations at LinkedIn" (2019) | Two-sided marketplace matching |
| "AI at LinkedIn" (2021) | Infrastructure for 900M+ members |
| "DeText: Deep NLP" (2020) | NLP framework for search and recommendations |
| "KDD at LinkedIn" (papers) | Multiple research papers on ML applications |

---

## Interview Takeaways

1. **Meaningful engagement** over raw engagement — LinkedIn explicitly optimizes for positive interactions and penalizes low-quality content
2. **Graph neural networks** are natural for social/professional networks — PYMK leverages network structure
3. **Two-sided job matching** must satisfy both job seekers and recruiters simultaneously
4. **Infrequent interactions** require different modeling than daily-use platforms — signals are sparser
5. **Professional content** requires domain-specific NLP — skills extraction, title normalization, expertise detection

---

## Common Interview Questions

- Design LinkedIn's feed ranking system
- How would you build People You May Know for 900M members?
- Design a job recommendation system for a two-sided marketplace
- How would you optimize InMail response rates?
- Design a content quality scoring system for professional posts

## Knowledge Check

<div class="quiz" data-questions='[{"question": "How does LinkedIn&#39;s feed ranking differ fundamentally from typical social media ranking systems?", "options": ["It uses chronological ordering exclusively", "It optimizes for meaningful social interactions and heavily weights negative signals like hide and report to suppress low-quality content", "It only ranks content from first-degree connections", "It prioritizes sponsored content over organic posts"], "correct": 1, "explanation": "LinkedIn&#39;s ranking formula explicitly includes negative signals (hide, report, not interested) with heavy weights. This prevents low-quality or spammy professional content from gaining traction, which is especially important on a platform where content affects career decisions and professional reputation."}, {"question": "Why are graph neural networks particularly well-suited for LinkedIn&#39;s People You May Know (PYMK) feature?", "options": ["GNNs are faster than traditional ML models for large-scale inference", "GNNs do not require labeled training data", "GNNs aggregate information from a member&#39;s network neighborhood to produce embeddings that capture network position and structural relationships", "GNNs can only be used for professional networks, not social networks"], "correct": 2, "explanation": "PYMK is fundamentally a graph problem — predicting connections based on network structure. GNNs naturally aggregate information from a member&#39;s neighbors (friends of friends, shared connections) to produce embeddings that encode network position. This captures structural patterns like triadic closure (friends of friends are likely to connect) that feature engineering alone would miss."}, {"question": "What makes job recommendations on LinkedIn a two-sided matching problem, and how does this affect model design?", "options": ["Both job seekers and recruiters must be satisfied simultaneously, requiring the model to optimize matching scores in both directions", "It requires two separate models that cannot share features", "Two-sided matching means the model must process twice as much data", "The two sides refer to desktop and mobile experiences"], "correct": 0, "explanation": "Unlike one-way recommendations, job matching must satisfy both the job seeker (find relevant, attainable jobs) and the recruiter (find qualified, interested candidates). The same candidate-job score drives recommendations to both sides, so the model must balance skill match, experience alignment, and mutual interest rather than optimizing for just one party."}, {"question": "Why does LinkedIn need domain-specific NLP for skill extraction rather than using general-purpose NLP models?", "options": ["General NLP models are too slow for LinkedIn&#39;s scale", "Professional content has specialized terminology, title variations, and a skills taxonomy with 40,000+ skills that require domain adaptation", "General NLP models cannot process English text", "LinkedIn&#39;s content is in a proprietary format"], "correct": 1, "explanation": "Professional content uses domain-specific language — job titles vary widely for the same role (e.g., SWE vs. Software Engineer vs. Developer), skills have nuanced relationships (Python is related to but distinct from Django), and LinkedIn maintains a taxonomy of 40,000+ skills. General-purpose NLP models lack this domain knowledge and would produce lower-precision extractions."}, {"question": "What is the latency requirement for LinkedIn&#39;s feed ranking model serving, and why is this constraint significant for architecture decisions?", "options": ["500ms, allowing for complex ensemble models", "1 second, which is standard for web applications", "Under 1ms, requiring only rule-based systems", "Under 10ms, which limits model complexity and requires careful feature precomputation"], "correct": 3, "explanation": "Feed ranking must serve under 10ms for 900M+ members generating billions of predictions daily. This extreme latency constraint forces architectural trade-offs: features must be precomputed and cached, models must be optimized for inference speed (potentially sacrificing some accuracy), and the serving infrastructure must be highly parallelized and geographically distributed."}]'></div>

<div class="flashcard-deck" data-deck-id="linkedin" data-cards='[
  {"front": "How does LinkedIn\'s feed ranking differ fundamentally from typical social media ranking?", "back": "LinkedIn optimizes for meaningful social interactions and heavily weights negative signals like hide and report to suppress low-quality professional content."},
  {"front": "Why are graph neural networks particularly well-suited for LinkedIn\'s People You May Know feature?", "back": "GNNs aggregate information from a member\'s network neighborhood to produce embeddings that capture network position and structural relationships like triadic closure."},
  {"front": "What makes job recommendations on LinkedIn a two-sided matching problem?", "back": "Both job seekers and recruiters must be satisfied simultaneously, requiring the model to optimize matching scores in both directions."},
  {"front": "How does LinkedIn handle cold start for new job postings with no interaction data?", "back": "LinkedIn uses content-based features from the job title and description, company features from historical posting performance, and NLP-based skill extraction."},
  {"front": "What is the key innovation in LinkedIn\'s feed ranking formula?", "back": "Negative signals (hide, report, not interested) are weighted heavily to prevent low-quality content from spreading, alongside positive engagement signals."},
  {"front": "How does LinkedIn optimize InMail response rates for recruiters?", "back": "ML predicts P(response | InMail, sender, recipient) using features like sender title, recipient activity level, message personalization, and timing, then optimizes delivery."},
  {"front": "What makes LinkedIn\'s ML problems different from consumer social networks?", "back": "Professional interactions are infrequent and high-stakes, the graph structure is professional rather than social, and bad recommendations affect careers, not just entertainment."}
]'></div>



