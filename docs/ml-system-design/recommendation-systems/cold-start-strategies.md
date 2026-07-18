---
title: "Cold-Start Strategies"
tags:
  - ml-system-design
  - recommendation-systems
  - cold-start
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Cold-Start Strategies

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Bandits & Exploration](bandits-and-exploration.md)

## Problem Statement

Design strategies for handling new users and new items in a recommendation system with 300M+ users and 100M+ items. New users arrive with zero interaction history; new items enter the catalog with no engagement signals. The system must provide reasonable recommendations within the first 3-5 interactions for new users and within hours of upload for new items. Failure to handle cold start leads to churn (users leave because recommendations are irrelevant) and creator attrition (creators leave because their content gets no distribution).

## Clarifying Questions to Ask

- **Cold-start definition**: How many interactions until a user is "warm"? Is it 5, 20, or 100? This determines how aggressively we invest in cold-start strategies.
- **Available signals**: What do we know about new users before any interaction? Demographics, device, referral source, location?
- **New item metadata**: Do new items have rich metadata (title, description, images, category) or minimal info (just an ID)?
- **Business priority**: Is creator retention (getting new items distributed) more important than user experience (not showing bad recommendations)?
- **Exploration budget**: How many recommendation slots can we dedicate to exploration vs. exploitation?

## The Cold-Start Spectrum

```mermaid
graph LR
    subgraph User Cold Start
        A[Brand New User<br/>0 interactions] --> B[Early User<br/>1-10 interactions]
        B --> C[Established User<br/>10-100 interactions]
        C --> D[Power User<br/>100+ interactions]
    end

    subgraph Item Cold Start
        E[Brand New Item<br/>0 engagement] --> F[Early Item<br/>1-100 impressions]
        F --> G[Emerging Item<br/>100-1K impressions]
        G --> H[Established Item<br/>1K+ impressions]
    end

    style A fill:#ff6b6b
    style E fill:#ff6b6b
    style B fill:#ffd93d
    style F fill:#ffd93d
    style C fill:#6bcf7f
    style G fill:#6bcf7f
    style D fill:#4ecdc4
    style H fill:#4ecdc4

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Part 1: New User Cold Start

### Onboarding Surveys

The most direct approach: ask users what they like during signup.

| Platform | Survey Design | Signal Quality |
|----------|--------------|----------------|
| Netflix | Pick 3+ titles you've enjoyed | High — explicit preferences |
| Spotify | Select 3+ artists you like | High — seeds music taste |
| TikTok | Choose interest categories | Medium — broad categories |
| YouTube | Subscribe to channels | Medium — creator-level signal |

**Trade-offs**:
- **Signal quality**: Direct preference is the highest-quality signal available.
- **Friction**: Every survey step increases signup drop-off. Netflix limits to 3 selections; TikTok to 5 categories.
- **Diversity bias**: Users select "safe" choices, missing latent interests (a user who selects "action movies" may also love romantic comedies but won't admit it in a survey).

**Production approach**: Keep surveys to 1 screen, 3-5 selections minimum. Use selections to seed the initial embedding, then rapidly refine based on real interactions.

### Demographic and Contextual Signals

When surveys aren't available, infer from observable features:

- **Device**: iOS users vs. Android users show different content preferences.
- **Location**: Country, city, and language determine content availability and cultural preferences.
- **Time of day**: A user arriving at 10pm wants different content than one at 8am.
- **Referral source**: Arrived from a cooking blog? Initial recommendations lean toward cooking content.
- **Account type**: Business accounts on LinkedIn want professional content; personal accounts want social content.

**Limitation**: Demographics are weak signals for individual preferences. Two 25-year-old males in New York may have completely different tastes. Use demographics as a prior, not a prediction.

### Popularity-Based Fallback

The simplest cold-start strategy: recommend globally or regionally popular items.

**Variants**:
- **Global popularity**: Top items across all users. Safe but boring.
- **Category popularity**: Top items in the user's inferred category (from demographics/context).
- **Time-decayed popularity**: Trending items (high recent engagement). Captures viral content.
- **Popularity within segment**: Top items among users with similar demographics.

**When it works**: New users on platforms with strong viral content (TikTok, Twitter). Popular items are popular for a reason — they have broad appeal.

**When it fails**: Niche users with non-mainstream tastes. A jazz enthusiast seeing pop music recommendations will churn.

### Contextual Bandits for Rapid Personalization

After the first few interactions, use a bandit approach to balance exploration and exploitation:

```mermaid
graph TB
    A[New User Arrives] --> B[Demographic Prior<br/>Initial arm probabilities]
    B --> C[Show Recommendation<br/>Thompson Sampling]
    C --> D[Observe Signal<br/>Click / Skip / Watch Time]
    D --> E[Update Posterior<br/>Beta distribution update]
    E --> C

    F[After 10+ interactions] --> G[Switch to Full Model<br/>Personalized embedding]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Thompson Sampling**: Maintain a Beta distribution $\text{Beta}(\alpha_c, \beta_c)$ for each content category $c$. After each interaction:
- If positive (click, watch >30s): $\alpha_c \leftarrow \alpha_c + 1$
- If negative (skip, bounce): $\beta_c \leftarrow \beta_c + 1$

Sample from each Beta distribution and recommend from the category with the highest sample. This naturally explores uncertain categories and exploits known preferences.

???+ eli5 "🧸 Explain Like I'm 5"
    Cold-start learning finds a new user's taste by trying categories and watching the response, with uncertainty driving exploration. You're introducing someone to content categories — comedy, sports, cooking — and don't yet know their taste. Each category is like a coin with unknown fairness: comedy may land heads 70% of the time for them, sports 30%. Thompson Sampling tracks each coin's **Beta(α_c, β_c)** from past clicks (**α_c** counts wins, **β_c** counts skips). Before recommending, you flip each coin once — the one landing highest heads gets picked. A category you're unsure about has a wide, flat distribution that sometimes samples very high, so it gets explored. As data accumulates, the distributions narrow and you naturally lean on known preferences, with no fixed exploration rate to tune.

**UCB (Upper Confidence Bound)**: Choose the category/arm that maximizes $\bar{x}_c + \sqrt{\frac{2 \ln N}{n_c}}$ where $\bar{x}_c$ is the average reward, $N$ is total interactions, and $n_c$ is interactions with category $c$. The exploration bonus $\sqrt{2\ln N / n_c}$ is large for under-explored categories.

### Transition to Personalized Model

The key question: when does a user have enough data for the full collaborative filtering / neural model?

| User Segment | Strategy | Interactions Needed |
|-------------|----------|-------------------|
| 0 interactions | Popularity + demographics | 0 |
| 1-5 interactions | Contextual bandit | 1-5 |
| 5-20 interactions | Content-based + bandit hybrid | 5-20 |
| 20+ interactions | Full personalized model | 20+ |

**Smooth transition**: Don't hard-switch at a threshold. Blend bandit scores with model scores: $\text{score} = \alpha \cdot \text{model score} + (1-\alpha) \cdot \text{bandit score}$ where $\alpha$ increases with interaction count.

## Part 2: New Item Cold Start

### Content Feature Bootstrap

New items have no engagement signals but may have rich metadata:

- **Text**: Title, description, tags → BERT embedding.
- **Visual**: Thumbnails, key frames → CNN/ViT embedding.
- **Audio**: Music, speech → audio model embedding.
- **Category**: Item taxonomy → learned category embedding.
- **Creator**: Creator's historical engagement → creator embedding.

**Bootstrap strategy**: Compute a content-based embedding for the new item, then find its K nearest neighbors in the existing item embedding space. Use the neighbors' engagement patterns as a prior for the new item.

$$\hat{r}_{new} = \frac{\sum_{j \in \text{KNN}} \text{sim}(new, j) \cdot r_j}{\sum_{j \in \text{KNN}} \text{sim}(new, j)}$$

<!-- eli5-skip: explained in prose above -->

This weighted average borrows engagement signals from the most similar known items.

???+ eli5 "🧸 Explain Like I'm 5"
    A new item has no track record, so we borrow the track record of its closest neighbors. A brand-new pizza restaurant opens with no reviews. You can't judge it from zero data, so you look at the five nearest similar restaurants — same neighborhood, similar price, Italian cuisine — and treat their average rating as your starting guess. The formula **r̂_new = Σ sim(new, j) · r_j / Σ sim(new, j)** does exactly this: it takes each neighbor **j**'s rating **r_j**, multiplies by how similar **sim(new, j)** the new place is to it, and averages. Closer neighbors (higher similarity) pull the prediction harder. That way the new item gets a reasonable initial score without waiting for its own reviews to pile up.

### Explore/Exploit for New Items

New items need exposure to collect engagement signals, but too much exposure to poor items degrades user experience.

**Multi-armed bandit formulation**: Each new item is an "arm" with uncertain reward. The system must balance:
- **Exploration**: Show the new item to learn its quality.
- **Exploitation**: Show established items with known high engagement.

**Approaches**:

| Method | How It Works | Pros | Cons |
|--------|-------------|------|------|
| ε-greedy | With probability ε, show a new item | Simple | Blind exploration |
| Thompson Sampling | Sample from posterior over item quality | Principled exploration | Requires Bayesian formulation |
| UCB | Boost items with high uncertainty | Deterministic, debuggable | May over-explore |
| Position-based exploration | Reserve slot 10 for new items | Predictable exposure | Wastes a slot |

**Production approach**: Reserve 5-10% of recommendation slots for new items. Within those slots, use Thompson Sampling to allocate exposure based on uncertainty. Track engagement after each exposure and update the item's posterior.

### Editorial Curation

For high-stakes content (featured products, promoted videos), automated exploration is too slow:

- **Editorial boost**: Human editors select promising new items and give them guaranteed exposure for 24-48 hours.
- **Creator tier system**: Proven creators (high historical engagement) get automatic initial boost for new items.
- **Quality gate**: New items must pass a content quality classifier (spam, policy violation, low quality) before receiving any boost.

## Part 3: Advanced Approaches

### Transfer Learning

Leverage knowledge from existing users/items to bootstrap new ones:

- **Cross-platform transfer**: If the user has history on a related platform (e.g., same company's music app), transfer their embedding.
- **Attribute-based transfer**: New item is in category "electronics" and brand "Apple" — transfer the average embedding of similar Apple electronics items.
- **Meta-learning pre-train**: Train the model to quickly adapt from few examples (see MAML below).

### Meta-Learning (MAML-Style)

Model-Agnostic Meta-Learning (MAML) trains a model that can **fine-tune quickly** from few examples:

**Training procedure**:
1. For each "task" (user or item with limited data), split interactions into support set (few examples) and query set (evaluation).
2. Compute a gradient step on the support set.
3. Evaluate the updated model on the query set.
4. Optimize the *initial* model parameters so that one gradient step on few examples produces good predictions.

**Why MAML for cold start**: Instead of learning a model that works well for established users, learn a model that works well *after 5 interactions*. The meta-learning objective directly optimizes for the cold-start scenario.

**Limitation**: MAML requires second-order gradients (expensive) and careful task construction. In practice, first-order approximations (FOMAML) or Reptile are used.

### Cold Start at Scale

#### Airbnb

Airbnb's cold-start strategy for new listings:

1. **Content features**: Property type, location, price, photos, amenities → content embedding.
2. **Market similarity**: Find similar listings in the same market (city, price range, property type). Use their engagement patterns as a prior.
3. **Host reputation**: Transfer host's historical performance to new listings.
4. **Exploration allocation**: New listings get a "new listing boost" — higher position in search results for the first 2 weeks, with decay.

**Key finding**: Airbnb discovered that photo quality was the single strongest predictor of new listing success. They invested in automated photo quality scoring as a cold-start feature.

#### Spotify

Spotify's cold-start for new songs:

1. **Audio analysis**: CNN on mel-spectrograms → audio embedding. Captures genre, mood, tempo, energy.
2. **NLP on metadata**: Song title, artist name, genre tags → text embedding.
3. **Creator transfer**: New song from a popular artist inherits the artist's audience profile.
4. **Playlist seeding**: New songs are inserted into editorial and algorithmic playlists with controlled exposure.
5. **Rapid feedback loop**: After 1000 streams, engagement signals (skip rate, save rate) dominate the audio/metadata priors.

**Spotify's Discover Weekly**: Combines collaborative filtering (what similar users listen to) with content-based (audio similarity) — the content-based signal is especially important for cold-start songs.

## Part 4: System Design Considerations

### Cold-Start Feature Pipeline

```mermaid
graph TB
    subgraph New Item Pipeline
        A[Item Upload] --> B[Content Understanding<br/>Visual, Audio, Text]
        B --> C[Content Embedding<br/>256-d]
        C --> D[KNN in Existing Embedding Space<br/>Find 50 nearest items]
        D --> E[Predicted Engagement<br/>Weighted avg of neighbors]
        E --> F[Initial Score + Confidence Interval]
        F --> G[Thompson Sampling<br/>Allocate exploration budget]
    end

    subgraph New User Pipeline
        H[User Signup] --> I[Demographic Features<br/>Device, Location, Time]
        I --> J[Onboarding Survey<br/>3-5 selections]
        J --> K[Initial Embedding<br/>From survey selections]
        K --> L[Contextual Bandit<br/>Thompson Sampling]
        L --> M[Recommend + Observe]
        M --> N[Update Posterior]
        N --> O{Enough data?}
        O -->|No| L
        O -->|Yes| P[Full Personalized Model]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Monitoring Cold-Start Quality

| Metric | What It Captures | Target |
|--------|-----------------|--------|
| New user Day-1 retention | Do new users come back? | Within 5% of established users |
| New user engagement gap | How much worse are cold-start recs? | <20% lower CTR than warm users |
| New item exposure distribution | Are new items getting fair exposure? | 5-10% of impressions go to items <7 days old |
| New item quality signal | How quickly do we learn item quality? | Within 1000 impressions |
| Exploration waste rate | How often do we show bad new items? | <5% of exploration slots |

### A/B Testing Cold-Start Strategies

Cold-start strategies are hard to A/B test because:
- The population is small (only new users/items).
- Effects are noisy (high variance in early interactions).
- Long-term effects (retention) take weeks to measure.

**Protocol**:
1. Run experiments for 2-4 weeks minimum (not 1 week like typical A/B tests).
2. Use CUPED or stratification to reduce variance.
3. Segment by user characteristics (demographics, entry point) to detect heterogeneous effects.
4. Guard against novelty effects — new users may engage more initially just because everything is new.

## Common Mistakes

1. **One-size-fits-all cold start**: A popularity-based fallback for all new users ignores available signals (demographics, context, survey). Use the richest signal available at each stage.
2. **Too aggressive exploration**: Showing random items to new users "to learn" is a recipe for churn. Balance exploration with exploitation — a new user who gets 3 bad recommendations in a row will leave.
3. **Ignoring new item quality**: Not all new items deserve exploration budget. Use a content quality gate to filter spam and low-quality content before allocating exposure.
4. **Slow transition to personalized model**: Waiting until a user has 100 interactions before personalizing is too late. Start personalizing within 5-10 interactions.
5. **No creator feedback loop**: Creators of new items need to see that their content gets distributed. If new items get zero exposure, creators leave the platform.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem Definition | New users (0 history) and new items (0 engagement). Churn and creator attrition risks |
| 3–8 min | New User Strategies | Onboarding survey → demographics → popularity → contextual bandits → full model |
| 8–13 min | New Item Strategies | Content features → KNN bootstrap → Thompson Sampling exploration → editorial curation |
| 13–18 min | Advanced Approaches | Transfer learning, meta-learning (MAML), cross-platform signals |
| 18–23 min | Real Systems | Airbnb (listing boost, photo quality), Spotify (audio analysis, playlist seeding) |
| 23–27 min | System Design | Feature pipeline, monitoring metrics, A/B testing protocol for cold start |
| 27–30 min | Trade-offs & Edge Cases | Exploration budget allocation, quality gates, transition thresholds |

## Connections

- **[Multi-Armed Bandits](../../deep-learning/reinforcement-learning/multi-armed-bandits.md)** — Thompson Sampling and UCB used for cold-start exploration are core bandit algorithms.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary advantage of using Thompson Sampling over epsilon-greedy for new user cold-start personalization?", "options": ["Thompson Sampling is faster to compute", "Thompson Sampling naturally explores uncertain categories while exploiting known preferences", "Thompson Sampling requires no prior distribution", "Thompson Sampling always converges in fewer interactions"], "correct": 1, "explanation": "Thompson Sampling maintains a Beta distribution for each content category and samples from it to make decisions. This naturally balances exploration (uncertain categories with wide distributions get sampled sometimes) and exploitation (categories with high reward get sampled more often), without needing a fixed exploration rate like epsilon-greedy."}, {"question": "When transitioning a new user from a bandit-based cold-start strategy to a full personalized model, what is the recommended approach?", "options": ["Hard-switch at exactly 20 interactions", "Blend bandit and model scores with alpha increasing as interaction count grows", "Wait until 100 interactions before switching", "Use only the bandit model permanently for cold-start users"], "correct": 1, "explanation": "A smooth transition using score blending avoids a jarring shift in recommendation quality. The blending weight alpha increases with interaction count, gradually shifting from bandit-dominated (exploration) to model-dominated (personalization) recommendations."}, {"question": "Why is content-based embedding bootstrapping effective for new item cold start?", "options": ["New items always have high engagement signals", "The K nearest neighbors in embedding space provide engagement priors based on similar existing items", "Content features are always perfectly predictive of user preferences", "New items do not need any exploration budget"], "correct": 1, "explanation": "By computing a content-based embedding for a new item and finding its K nearest neighbors in the existing item embedding space, the system can estimate expected engagement patterns from similar items. This provides a reasonable initial score before the item collects its own engagement signals."}, {"question": "What did Airbnb discover was the single strongest predictor of new listing success?", "options": ["Location accuracy", "Price competitiveness", "Photo quality", "Host response time"], "correct": 2, "explanation": "Airbnb found that photo quality was the strongest predictor of new listing success. This led them to invest in automated photo quality scoring as a key cold-start feature, demonstrating that content understanding features can be more important than behavioral signals for new items."}, {"question": "Why are cold-start A/B tests harder to run than typical A/B tests?", "options": ["Cold-start strategies cannot be randomized", "The population is small, effects are noisy, and long-term effects take weeks to measure", "Cold-start experiments violate ethical guidelines", "Cold-start tests require more compute resources"], "correct": 1, "explanation": "Cold-start experiments face three compounding challenges: the population (only new users/items) is small, early interactions have high variance making effects noisy, and the most important metrics like retention take weeks to stabilize. This requires longer experiment durations (2-4 weeks) and variance reduction techniques like CUPED."}]'></div>

<div class="flashcard-deck" data-deck-id="cold-start-strategies" data-cards='[{"front": "What is the primary advantage of Thompson Sampling over epsilon-greedy for cold-start?", "back": "Thompson Sampling naturally balances exploration and exploitation by maintaining posterior distributions. Uncertain categories get explored automatically without requiring a fixed exploration rate."}, {"front": "When transitioning from bandit to personalized model, what is the recommended approach?", "back": "Blend bandit and model scores with alpha increasing as interaction count grows. This smooth transition avoids a jarring shift in recommendation quality at any threshold."}, {"front": "How does content-based embedding bootstrapping work for new items?", "back": "Compute a content embedding for the new item, find K nearest neighbors in existing embedding space, and borrow their engagement signals weighted by similarity as an initial prediction."}, {"front": "What is MAML and why is it useful for cold start?", "back": "Model-Agnostic Meta-Learning trains initial parameters so that one gradient step on few examples produces good predictions. It directly optimizes for the cold-start scenario of limited data."}, {"front": "What exploration strategies exist for new item cold start?", "back": "Epsilon-greedy (simple but blind), Thompson Sampling (principled exploration), UCB (deterministic), and position-based (reserve slots). Production uses 5-10% slots with Thompson Sampling."}, {"front": "How does Airbnb handle cold start for new listings?", "back": "Content features plus market similarity to find engagement priors from similar listings. Host reputation transfers to new listings. New listings get a boost in search results for the first 2 weeks."}, {"front": "Why are cold-start A/B tests harder to run than standard experiments?", "back": "The population is small (only new users/items), effects are noisy with high variance, and long-term retention takes weeks to measure. Minimum 2-4 week experiments with CUPED stratification are needed."}]'></div>

