# How LinkedIn Does ML

LinkedIn serves 900M+ members with ML-powered feed ranking, people recommendations, job matching, and messaging optimization. Their scale is unique — professional graphs, infrequent but high-stakes interactions, and a two-sided job marketplace.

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

```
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
