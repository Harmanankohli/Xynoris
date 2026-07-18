---
title: Dating and Social Matching System
tags:
  - ml-system-design
  - marketplace
  - matching
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Dating and Social Matching System

## Problem Statement

Design a matching system for a dating app (Tinder, Hinge, Bumble) that learns user preferences from implicit behavior, balances exploration and exploitation, and ensures fairness across the user base.

???+ eli5 "🧸 Explain Like I'm 5"
    A dating app's matching system predicts whether two people will like each other based on photos, profiles, and past swipe behavior — without ever asking users to describe their "type" explicitly. The ML challenge is learning preferences from implicit signals (swipes, messages, response rates) while ensuring that attractive profiles don't monopolize all the attention, leaving less-popular users with no matches and abandoning the app.

---

## Why It Matters

| Metric | Impact |
|--------|--------|
| Match rate | Core engagement driver |
| Conversation rate | Quality of matches |
| Meeting rate | Real-world success |
| Retention | Users return if they get good matches |
| Equity | All users should get matches, not just top % |

---

## System Architecture

```mermaid
flowchart TD
    subgraph User Signals
        A[Swipe Behavior] --> D[Preference Model]
        B[Profile Views] --> D
        C[Messaging Patterns] --> D
        D --> E[User Embedding]
    end

    subgraph Matching Engine
        E --> F[Candidate Retrieval]
        F --> G[Reciprocal Interest Score]
        G --> H[Fairness Adjustment]
        H --> I[Ranking]
        I --> J[Feed Generation]
    end

    subgraph Feedback
        J --> K[User Swipes]
        K --> L[Match / No Match]
        L --> M[Conversation?]
        M --> N[Model Update]
        N --> D
    end

    style G fill:#f9f,stroke:#333
    style H fill:#bbf,stroke:#333

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Preference Learning

### Implicit Signals

Dating apps learn preferences from behavior, not explicit surveys:

| Signal | Meaning | Strength |
|--------|---------|----------|
| Right swipe | Interest | Strong positive |
| Left swipe | Rejection | Strong negative |
| Super-like | Very strong interest | Very strong positive |
| Profile dwell time | Curiosity | Weak positive |
| Message sent | Engagement | Very strong positive |
| Message response | Mutual interest | Very strong positive |
| Conversation length | Match quality | Strong positive |
| Unmatch | Regret | Strong negative |

### Swipe Behavior Modeling

```python
# Logistic regression baseline
P(right_swipe | viewer, profile) = sigmoid(
    w1 * age_diff +
    w2 * distance +
    w3 * photo_quality +
    w4 * shared_interests +
    w5 * education_match +
    ... + bias
)
```

### Deep Preference Model

```text
Input: viewer_features ⊕ profile_features
Model: Multi-layer neural network
Output: P(right swipe)

Advanced: Learn user-specific preference weights
  P(right_swipe | viewer, profile) = f(profile_embedding; viewer_preference_vector)
```

---

## Attractiveness / Desirability Scoring

### The Problem

Not all users are equally popular. A naive system will show popular users to everyone, creating a "rich get richer" dynamic.

### ELO-Like Systems

Borrowed from chess ratings:

```text
If user A swipes right on user B:
  B's rating increases (they're desirable to A)
  A's rating adjusts based on A's selectivity

Update: R_new = R_old + K * (actual - expected)
Where expected = 1 / (1 + 10^((R_B - R_A) / 400))
```

### TrueSkill Variant

Microsoft's TrueSkill adapted for dating:
- Each user has a skill (desirability) distribution: N(μ, σ²)
- Match outcome (mutual right swipe) updates both users' distributions
- Uncertainty decreases with more interactions

### Criticisms

| Issue | Description |
|-------|------------|
| Popularity hoarding | High-rated users get all attention |
| Cold start | New users have no rating |
| Gaming | Users swipe right on everyone to boost rating |
| Diminishing returns | Rating becomes self-fulfilling prophecy |

---

## Reciprocal Interest Prediction

### Key Insight

A match requires **both** users to swipe right. Predict:

```text
P(match) = P(A swipes right on B) × P(B swipes right on A)
```

### Model

```mermaid
flowchart LR
    A[User A Embedding] --> C[Interaction Model]
    B[User B Embedding] --> C
    C --> D["P(A → B)"]
    C --> E["P(B → A)"]
    D --> F["P(reciprocal match)"]
    E --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Why This Matters

- Showing A to B when B won't swipe right on A wastes B's time
- Showing B to A when A won't swipe right on B wastes A's time
- Optimize for mutual interest, not one-sided attraction

---

## Exploration vs Exploitation

### The Dilemma

- **Exploitation**: Show users similar to those they've swiped right on
- **Exploration**: Show diverse users to discover new preferences

### Multi-Armed Bandit Approach

```text
Each user profile is an "arm"
Reward = reciprocal match probability

Strategies:
- ε-greedy: Random exploration with probability ε
- UCB: Upper Confidence Bound (explore uncertain profiles)
- Thompson Sampling: Sample from posterior, show highest sample
```

### Exploration Benefits

| Benefit | Description |
|---------|------------|
| Discover preferences | Users may not know what they want |
| Avoid filter bubbles | Break out of narrow preference patterns |
| Cold-start users | New users need to be shown to establish preferences |
| Serendipity | Unexpected matches can be the best matches |

---

## Fairness in Dating Apps

### The Problem

```text
Without fairness constraints:
- Top 10% of users (by attractiveness) get 80% of likes
- Bottom 50% of users get very few matches
- Platform becomes unusable for most users
```

### Fairness Mechanisms

| Mechanism | Description |
|-----------|------------|
| Visibility equity | Ensure all users are shown to some minimum number of people |
| Popularity damping | Reduce advantage of high-rated users |
| ELO floor | Minimum rating for active users |
| Profile rotation | Guarantee new profiles get initial visibility |
| Match budget | Allocate matches more evenly |

### Egalitarian vs Meritocratic

| Approach | Description | Tradeoff |
|----------|------------|----------|
| Egalitarian | Equal visibility for all | Lower match quality |
| Meritocratic | More visibility for popular users | Inequality |
| Hybrid | Base visibility + quality boost | Balance |

**Interview tip**: Fairness in dating is a nuanced topic. Show you understand the tension between efficiency and equity.

---

## Engagement Metrics

### Funnel Metrics

```text
Profile Shown → Liked → Matched → Messaged → Conversation → Date → Relationship

Conversion rates at each stage measure system quality
```

### Key Metrics

| Metric | Description | Target |
|--------|------------|--------|
| Match rate | % right swipes that result in match | 5-20% |
| Conversation rate | % matches that lead to messages | > 50% |
| Message quality | Length, response rate | Increasing |
| Time to first match | Days until new user gets a match | < 1 day |
| DAU/MAU | Daily/monthly active users ratio | > 30% |
| Messages per match | Engagement depth | > 3 |

### Long-Term Success Metrics

| Metric | Description |
|--------|------------|
| Date rate | % users who go on dates (survey) |
| Relationship rate | % users who find relationships |
| NPS | Net promoter score |
| Retention | 30/60/90 day retention |

---

## Cold Start Problem

### New Users

```text
No swipe history → no preference model
No matches → no engagement signal

Solutions:
1. Onboarding survey (explicit preferences)
2. Show popular profiles initially
3. Use profile features (photos, bio) for initial matching
4. Rapidly learn from first few swipes
```

### New Profiles (Supply Side)

```text
New profile has no desirability score
No one has seen them yet

Solutions:
1. Initial visibility boost (new profile promotion)
2. Use profile quality signals (photo count, bio completeness)
3. Bootstrap with similar existing profiles
```

---

## Feed Generation Algorithm

### Pipeline

```mermaid
flowchart LR
    A[All Candidates] --> B[Hard Filters]
    B --> C[Soft Filters]
    C --> D[Scoring]
    D --> E[Diversity Injection]
    E --> F[Deduplication]
    F --> G[Final Feed]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Hard Filters

- Age range preference
- Distance preference
- Gender preference
- Dealbreakers (smoking, kids, etc.)

### Soft Filters

- Education level
- Interests overlap
- Activity level
- Profile completeness

### Diversity

Ensure feed isn't all the same "type":
- Mix of similar and different profiles
- Vary age, background, interests
- Prevent filter bubbles

---

## Evaluation

### Offline Metrics

| Metric | Description |
|--------|------------|
| AUC-ROC | Predict swipe direction |
| NDCG | Ranking quality |
| Precision@K | Relevant profiles in top K |
| Reciprocal match prediction accuracy | Both-sides accuracy |

### Online Metrics

| Metric | Description |
|--------|------------|
| Match rate | Primary success metric |
| Engagement depth | Messages per match |
| Retention | Users coming back |
| Time to match | Speed of first match |

---

## Real-World Systems

### Tinder

- Elo-like attractiveness scoring (reportedly moved away from pure Elo)
- Geolocation-based matching
- Swipe behavior for preference learning
- Boost features for monetization

### Hinge

- "Most Compatible" feature (ML-predicted best match)
- Detailed preference learning from "likes" with comments
- Focus on relationships, not just matches
- Uses collaborative filtering

### Bumble

- Women message first (design constraint)
- Similar ML pipeline for ranking
- Focus on conversation quality metrics

---

## Interview Tips

1. **Emphasize reciprocal matching** — both sides must agree
2. **Discuss fairness early** — popularity hoarding is a real problem
3. **Mention ELO / TrueSkill** — shows you know the standard approach
4. **Address cold start** — new users are critical to platform growth
5. **Talk about engagement funnel** — matches alone don't matter, conversations do
6. **Exploration vs exploitation** — filter bubbles are bad for dating
7. **Ethical considerations** — manipulative design, addiction, privacy
8. **Have metrics hierarchy** — matches < conversations < dates

---

## Common Pitfalls

- Optimizing for matches instead of conversations/dates
- Ignoring fairness (platform becomes unusable for most users)
- Not handling cold start (new users churn immediately)
- Pure popularity-based systems (self-fulfilling prophecies)
- Ignoring the exploration-exploitation tradeoff
- Not accounting for user intent (casual vs serious)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why must dating apps optimize for reciprocal interest rather than one-sided attraction?", "options": ["One-sided attraction is too computationally expensive", "A match requires both users to swipe right — showing profiles where only one side is interested wastes both users&#39; time", "Reciprocal interest is easier to predict", "Dating apps don&#39;t need to consider both sides"], "correct": 1, "explanation": "Reciprocal interest prediction computes P(match) = P(A swipes right on B) × P(B swipes right on A). Optimizing for mutual interest prevents wasting user time on matches that will never materialize, improving engagement and retention."}, {"question": "What is the primary problem with ELO-like attractiveness scoring systems in dating apps?", "options": ["They are too computationally expensive", "They create a \\\"rich get richer\\\" dynamic where popular users get all attention, making the platform unusable for most users", "They cannot handle new users", "They are inaccurate for all users"], "correct": 1, "explanation": "ELO-like systems concentrate attention on top-rated users, creating inequality where the bottom 50% of users get very few matches. This makes the platform unusable for most users, driving churn. Fairness mechanisms like visibility equity and popularity damping are needed."}, {"question": "What exploration strategy helps prevent filter bubbles in dating apps?", "options": ["Only showing users similar to those they&#39;ve swiped right on", "Reserving 10-20% of feed slots for diverse profiles, using multi-armed bandit approaches (ε-greedy, UCB, Thompson Sampling)", "Removing all personalization", "Showing only popular profiles"], "correct": 1, "explanation": "Exploration prevents filter bubbles by showing diverse profiles. ε-greedy explores randomly with probability ε, UCB explores uncertain profiles, and Thompson Sampling balances exploration and exploitation. This helps users discover preferences they didn&#39;t know they had."}, {"question": "What is the cold start problem for new users in dating apps and how is it solved?", "options": ["New users have too many matches — solved by limiting visibility", "New users have no swipe history or preference model — solved with onboarding surveys, popular profile initial display, profile features, and rapid learning from first swipes", "New users always churn immediately", "Cold start doesn&#39;t affect dating apps"], "correct": 1, "explanation": "Cold start means no preference model and no engagement signals. Solutions include: onboarding survey for explicit preferences, showing popular profiles initially, using profile features (photos, bio) for initial matching, and rapidly learning from the first few swipes to update preferences."}, {"question": "What metric hierarchy should dating apps optimize beyond just match rate?", "options": ["Only DAU/MAU matters", "Matches → conversations → dates — optimizing for matches alone doesn&#39;t capture real-world relationship success", "Only revenue from premium features", "Only time spent on the app"], "correct": 1, "explanation": "The funnel metrics hierarchy matters: matches alone don&#39;t capture quality. Conversation rate (% matches that lead to messages) and date rate (% users who go on dates) are better indicators of platform success. Optimizing only for matches can encourage low-quality connections."}]'></div>

<div class="flashcard-deck" data-deck-id="dating-and-social-matching" data-cards='[{"front": "What is the core ML problem in dating and social matching?", "back": "Recommend compatible users to each other. Unlike product recommendations, here both sides must consent (mutual like). The model must predict reciprocal interest and optimize for successful matches."}, {"front": "How does the two-tower model work for user-user matching?", "back": "Both users are encoded into embedding vectors by the same or reciprocal towers. Compatibility is the dot product or cosine similarity between embeddings. The loss function optimizes for mutual likes."}, {"front": "What is the cold-start challenge for new users on dating platforms?", "back": "New users have no interaction history. Onboarding surveys (preferences, dealbreakers), demographic priors, and content-based features (profile text, photo analysis) bootstrap initial recommendations."}, {"front": "How does the system balance exploration and exploitation in matching?", "back": "Exploitation shows users predicted to be compatible. Exploration shows users with high uncertainty to gather data. Thompson Sampling or epsilon-greedy strategies balance the two."}, {"front": "What fairness considerations apply to dating matching systems?", "back": "The system must ensure all users get fair exposure regardless of demographics. Representation parity (showing diverse profiles), outcome fairness (match rates across groups), and feedback loop monitoring are critical."}, {"front": "How does photo quality affect matching success?", "back": "Photo quality scores (lighting, composition, diversity of photos) influence profile appeal. A photo quality model provides features to the matching model, but must be monitored for bias (skin tone, age, attractiveness)."}, {"front": "How are matching systems evaluated?", "back": "Match rate (mutual likes / total likes), conversation rate (matches that lead to messages), retention (users who return for more matching), and user satisfaction survey scores."}]'></div>
