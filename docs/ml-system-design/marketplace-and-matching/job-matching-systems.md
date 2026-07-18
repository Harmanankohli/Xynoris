---
title: Job Matching System
tags:
  - ml-system-design
  - marketplace
  - job-matching
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Job Matching System

## Problem Statement

Design a job recommendation and matching system like LinkedIn or Indeed that connects candidates with suitable job opportunities by understanding both sides of the marketplace.

???+ eli5 "🧸 Explain Like I'm 5"
    A job matching system shows you jobs you're likely to get and like, and shows recruiters candidates who are genuinely qualified — without either side having to search manually. It has to model both sides: what makes a candidate qualified for a role, and what makes a job attractive to a candidate. The hard part is that a resume and a job description don't share vocabulary (candidates say "built ML pipelines," job postings say "data engineering experience"), so the system must understand meaning, not just keywords.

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

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Two-Sided Matching

Unlike one-sided recommendation, job matching has **two decision-makers**:

```text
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

```text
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

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Model Architecture

```text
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
    A[All Jobs] --> B["Retrieval: Dual Encoder"]
    B --> C[Top 1000]
    C --> D["Re-ranking: Cross-Encoder"]
    D --> E[Top 50]
    E --> F[Business Rules]
    F --> G[Top 10]

linkStyle default stroke:#888,stroke-width:1.5px;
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

```text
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

```text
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

```text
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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is job matching fundamentally different from one-sided recommendation?", "options": ["Job matching requires faster latency", "Job matching has two decision-makers — both the candidate and employer must say yes, requiring prediction of both sides", "Job matching has more data than other recommendation systems", "Job matching doesn&#39;t need personalization"], "correct": 1, "explanation": "Unlike one-sided recommendation, job matching has asymmetric objectives: candidates want attractive jobs (measured by clicks, applications), employers want qualified candidates (measured by reviews, interviews, hires). Relevance = P(candidate applies) × P(employer hires | application)."}, {"question": "What is the recommended multi-stage pipeline for job matching?", "options": ["Single model scoring all jobs", "Retrieval (dual encoder) → re-ranking (cross-encoder) → business rules", "Keyword matching only", "Random sampling with A/B testing"], "correct": 1, "explanation": "The pipeline uses: (1) dual encoder for fast retrieval of top 1000 candidates from millions of jobs, (2) cross-encoder for accurate re-ranking of top 50, (3) business rules for final top 10. Dual encoders enable precomputed embeddings; cross-encoders see full query-document interaction."}, {"question": "What are the main sources of bias in job matching systems?", "options": ["Only gender bias exists", "Name bias, gender bias, age bias (graduation year proxy), school bias, and company bias", "Bias doesn&#39;t affect job matching systems", "Only explicit discriminatory filters cause bias"], "correct": 1, "explanation": "Bias sources include: name bias (ethnicity/gender inference from names), gender bias (stereotypical associations), age bias (graduation year as proxy), school bias (prestigious school advantage), and company bias (big tech advantage). Mitigation includes name anonymization, debiasing embeddings, and fairness constraints."}, {"question": "Why should job matching optimize for hires rather than just clicks or applications?", "options": ["Hires are easier to measure", "Clicks and applications can be gamed — a system that generates applications but no hires wastes both candidates&#39; and employers&#39; time", "Hires are the only metric that matters", "Clicks are a leading indicator of hires"], "correct": 1, "explanation": "Optimizing for clicks or applications alone creates misaligned incentives — the system might recommend attractive-sounding jobs that don&#39;t match qualifications. Hire rate (applications that lead to hire) measures true match quality and aligns both sides of the marketplace."}, {"question": "What approach handles the semantic gap between \\\"PyTorch\\\" and \\\"TensorFlow\\\" in skill matching?", "options": ["Exact keyword matching only", "Embedding-based semantic matching that understands both are deep learning frameworks, using cosine similarity between skill embeddings", "Ignoring the difference and matching both", "Requiring users to specify all framework variants"], "correct": 1, "explanation": "Semantic matching goes beyond keyword overlap by embedding skills into a dense vector space where \\\"PyTorch\\\" and \\\"TensorFlow\\\" are close together. This captures that both are deep learning frameworks, enabling matches that keyword matching would miss."}]'></div>

<div class="flashcard-deck" data-deck-id="job-matching-systems" data-cards='[{"front": "What is the core problem in job matching systems?", "back": "Match job seekers to relevant job postings. Both sides have rich profiles (skills, experience, preferences for candidates; requirements, location, salary for jobs). The matching must be high precision."}, {"front": "How does the two-tower approach apply to job matching?", "back": "Job seeker tower encodes: skills, experience, education, location, preferences. Job tower encodes: requirements, description, company, location. Dot product gives compatibility score."}, {"front": "What is the challenge of job title normalization?", "back": "The same role has different titles across companies (Software Engineer, SWE, Developer, Programmer). An ML model normalizes titles to a canonical taxonomy using job description features."}, {"front": "How does the system handle the imbalance between active and passive candidates?", "back": "Most job seekers are passive (not actively applying). The system must surface opportunities to passive candidates based on profile relevance and engagement likelihood, not just application behavior."}, {"front": "What fairness concerns apply to job matching algorithms?", "back": "The model must not discriminate by gender, age, ethnicity, or other protected attributes. Blindness to protected features is insufficient if proxies exist (gap in resume, school name, neighborhood). Regular bias audits are required."}, {"front": "How are job matching systems evaluated?", "back": "Application rate (matches that lead to applications), hire rate (applications that lead to hires), time-to-fill, candidate satisfaction, employer satisfaction, and diversity impact metrics."}, {"front": "How does the system handle salary prediction and transparency?", "back": "Salary prediction models estimate fair compensation based on role, experience, location, and company. Salary transparency features help candidates filter opportunities within their expected range."}]'></div>
