# Job Matching System

## Problem Statement

Design a job recommendation and matching system like LinkedIn or Indeed that connects candidates with suitable job opportunities by understanding both sides of the marketplace.

---

## Why It Matters

| Metric | Impact |
|--------|--------|
| Application rate | Platform engagement, recruiter satisfaction |
| Hire rate | Core business metric for job platforms |
| Time to hire | Employer cost, candidate experience |
| Quality of hire | Long-term retention, performance |
| Fairness | Legal compliance, brand reputation |

---

## System Architecture

```mermaid
flowchart TD
    subgraph Candidate Side
        A[Resume / Profile] --> D[Matching Engine]
        B[Behavioral Signals] --> D
        C[Preferences] --> D
    end

    subgraph Employer Side
        E[Job Posting] --> D
        F[Hiring Criteria] --> D
        G[Historical Hiring Data] --> D
    end

    subgraph Matching Engine
        D --> H[Candidate Understanding]
        D --> I[Job Understanding]
        H --> J[Sematic Matching]
        I --> J
        J --> K[Two-Sided Ranking]
    end

    subgraph Ranking
        K --> L[Candidate-to-Job Ranking]
        K --> M[Job-to-Candidate Ranking]
        L --> N[Final Recommendations]
        M --> N
    end

    subgraph Feedback
        N --> O[Application / Click]
        O --> P[Outcome Tracking]
        P --> Q[Model Retraining]
        Q --> K
    end

    style J fill:#f9f,stroke:#333
    style K fill:#bbf,stroke:#333
```

---

## Two-Sided Matching

Unlike one-sided recommendation, job matching has **two decision-makers**:

```
Candidate applies → Employer reviews → Both must say yes

Relevance = P(candidate applies) × P(employer hires | application)
```

### Asymmetric Objectives

| Side | Goal | Signal |
|------|------|--------|
| Candidate | Find attractive jobs | Click, apply, accept offer |
| Employer | Find qualified candidates | Review, interview, hire |

**Interview tip**: Always discuss both sides. A system that generates applications but no hires is useless.

---

## Resume Understanding

### Parsing and Extraction

| Component | Method |
|-----------|--------|
| Contact info | Rule-based extraction |
| Work experience | NER + structured parsing |
| Education | Entity extraction |
| Skills | Keyword matching + NER |
| Summary | Text classification |

### Skill Extraction

```python
# Multi-level skill representation
skill_embedding = {
    "raw": "PyTorch",           # Exact mention
    "canonical": "deep_learning_framework",  # Normalized
    "category": "machine_learning",          # Skill family
    "embedding": [0.23, -0.45, ...],        # Dense vector
    "proficiency": "advanced",              # Inferred from context
    "recency": 0.8                          # How recently used
}
```

### Career Trajectory Modeling

Sequence of roles encodes career progression:

```
Junior Engineer → Senior Engineer → Staff Engineer → Engineering Manager
```

Model career trajectories to predict:
- Likely next role
- Career direction (IC vs management)
- Skill growth rate

---

## Job Posting Understanding

### Structured Extraction

| Field | Extraction Method |
|-------|-----------------|
| Title | Direct + normalization |
| Required skills | NER + skill taxonomy |
| Experience level | Rule-based + classification |
| Location | Geocoding |
| Salary range | Regex + normalization |
| Company | Entity linking |

### Job Embedding

Combine multiple signals into a dense representation:
- Job title embedding
- Required skills embeddings (averaged)
- Company embedding
- Description embedding (BERT/sentence-transformer)
- Industry/role category

---

## Semantic Matching

### Beyond Keyword Overlap

Traditional approach: match skills directly (Python ↔ Python).

Semantic approach: understand that these are related:
- "PyTorch" ≈ "TensorFlow" (both deep learning frameworks)
- "data scientist" ≈ "machine learning engineer" (overlapping roles)
- "startup experience" ≈ "fast-paced environment" (cultural fit)

### Embedding-Based Matching

```mermaid
flowchart LR
    A[Resume Text] --> B[Encoder]
    C[Job Description] --> D[Encoder]
    B --> E[Candidate Embedding]
    D --> F[Job Embedding]
    E --> G[Cosine Similarity]
    F --> G
    G --> H[Match Score]
```

### Model Architecture

```
Option 1: Dual Encoder
  - Separate encoders for candidate and job
  - Fast inference (precompute embeddings)
  - Good for retrieval

Option 2: Cross-Encoder
  - Concatenate resume + job description
  - Better accuracy
  - Slower (can't precompute)

Best Practice: Dual encoder for retrieval, cross-encoder for re-ranking
```

---

## Ranking Models

### Multi-Stage Pipeline

```mermaid
flowchart LR
    A[All Jobs] --> B[Retrieval: Dual Encoder]
    B --> C[Top 1000]
    C --> D[Re-ranking: Cross-Encoder]
    D --> E[Top 50]
    E --> F[Business Rules]
    F --> G[Top 10]
```

### Features for Ranking

| Category | Features |
|----------|---------|
| Match quality | Skill overlap, experience fit, education match |
| Career trajectory | Role progression, skill growth direction |
| Behavioral | Past clicks, applications, time spent |
| Contextual | Location, salary, remote preference |
| Popularity | Job view count, application rate |
| Freshness | Posting age, last update |

### Learning to Rank

| Approach | Description |
|----------|------------|
| Pointwise | Predict relevance score per pair |
| Pairwise | Predict which of two jobs is more relevant |
| Listwise | Optimize ranking of entire list (LambdaMART, LambdaRank) |

**Interview tip**: Mention LambdaMART — it's the industry standard for learning to rank.

---

## Sequence Modeling for Career Trajectory

### Job Change Prediction

```
Input: Sequence of (role, company, duration, skills) tuples
Output: Next likely role, company, timing

Model: Transformer or LSTM over career sequence
```

### Features

| Feature | Description |
|---------|------------|
| Tenure at current role | Short tenure → likely to move |
| Career velocity | How fast promotions happen |
| Industry transitions | Same vs new industry |
| Company tier changes | Upward vs lateral moves |
| Skill accumulation | Growing or stagnating skill set |

---

## Bias and Fairness

### Sources of Bias

| Source | Example |
|--------|---------|
| Name bias | Discrimination based on name (ethnicity, gender) |
| Gender bias | "nurse" → female, "engineer" → male |
| Age bias | Graduation year → age proxy |
| School bias | Prestigious school → advantage |
| Company bias | Big tech → advantage |

### Mitigation Strategies

| Strategy | Description |
|----------|------------|
| Name anonymization | Remove names from resume during ranking |
| Debiasing embeddings | Neutralize gender/ethnicity in word embeddings |
| Fairness constraints | Equal opportunity across demographic groups |
| Blind screening | Hide demographic indicators |
| Adversarial debiasing | Train model to be invariant to protected attributes |

### Fairness Metrics

```
Demographic Parity: P(recommended | group A) = P(recommended | group B)
Equal Opportunity: P(recommended | qualified, group A) = P(recommended | qualified, group B)
```

**Interview tip**: Always discuss fairness. It's a common follow-up question and shows maturity.

---

## Engagement Metrics

| Metric | Description |
|--------|------------|
| Click-through rate | % recommendations clicked |
| Application rate | % clicked jobs that receive application |
| Response rate | % applications that get employer response |
| Interview rate | % applications that lead to interview |
| Hire rate | % applications that lead to hire |
| Time to hire | Days from application to offer acceptance |

### Funnel Optimization

```
Impression → Click → Application → Review → Interview → Offer → Hire

Each stage has its own conversion model.
Optimize for downstream metrics, not just clicks.
```

---

## Evaluation

### Offline Metrics

| Metric | Description |
|--------|------------|
| NDCG | Ranking quality |
| Precision@K | Relevant results in top K |
| Recall@K | Coverage of relevant results |
| MAP | Mean average precision |

### Online Metrics

| Metric | Description |
|--------|------------|
| Application rate | Primary engagement metric |
| Qualified application rate | Applications meeting basic criteria |
| Employer response rate | Sign of match quality |
| A/B test lift | Improvement over baseline |

---

## Interview Tips

1. **Emphasize two-sided matching** — both candidates and employers must agree
2. **Discuss the full funnel** — from impression to hire
3. **Mention semantic matching** — beyond keyword overlap
4. **Address fairness early** — name bias, gender bias are common concerns
5. **Know the multi-stage pipeline** — retrieval → re-ranking → business rules
6. **Have metrics hierarchy** — clicks < applications < hires
7. **Discuss career trajectory** — sequence modeling for job change prediction
8. **Real examples** — LinkedIn job recommendations, Indeed matching

---

## Common Pitfalls

- Optimizing for clicks instead of hires (misaligned incentives)
- Ignoring the employer side (applications that don't convert)
- Not handling cold-start (new candidates, new companies)
- Name and demographic bias in ranking
- Keyword matching instead of semantic understanding
- Not considering career trajectory (just matching current skills)

---

## Key References

- **LinkedIn Jobs**: "Deep Learning for Job Recommendations" (LinkedIn Engineering)
- **Indeed Matching**: "Matching Resumes to Job Descriptions" (Indeed Engineering)
- **Fairness in ML**: Hardt et al., "Equality of Opportunity in Supervised Learning" (2016)
- **Learning to Rank**: Burges et al., "Learning to Rank using Gradient Descent" (2005)
- **Sentence Embeddings**: Reimers & Gurevych, "Sentence-BERT" (2019)
