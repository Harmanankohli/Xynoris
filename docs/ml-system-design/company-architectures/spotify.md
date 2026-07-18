---
title: How Spotify Does ML
tags:
  - ml-system-design
  - company-architectures
  - spotify
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# How Spotify Does ML

Spotify serves 600M+ users with personalized music and podcast recommendations. Their ML systems power Discover Weekly, Daily Mix, Release Radar, and every playlist you see. Their approach stands out because it blends collaborative filtering with deep audio analysis — most recommenders use one or the other, not both.

???+ eli5 "🧸 Explain Like I'm 5"
    Spotify's Discover Weekly knows you'll like a song you've never heard — not just because other people with similar taste liked it, but because Spotify actually analyzes the audio (tempo, key, instruments, energy) and matches it to your listening patterns. Most recommenders only use "people like you also liked X." Spotify adds "this song sounds like things you love." The two signals together make recommendations feel almost eerily personal.

---

## The Recommendation Landscape

Spotify's recommendation challenge is unique:
- **Massive catalog**: 100M+ tracks, 5M+ podcast titles
- **Cold start**: New users, new tracks, new artists
- **Long tail**: Most content has few listens
- **Context sensitivity**: The same user wants different music for running vs. sleeping
- **Multi-format**: Music and podcasts require different signals

```mermaid
graph TD
    A[User] --> B[Music Recs]
    A --> C[Podcast Recs]
    A --> D[Playlist Generation]
    D --> E[Discover Weekly]
    D --> F[Daily Mix]
    D --> G[Release Radar]
    D --> H[On Repeat]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Discover Weekly

Discover Weekly is Spotify's flagship ML product — a personalized playlist of 30 songs, updated every Monday.

### The Three-Pillar Approach

| Pillar | Technique | Signal |
|--------|-----------|--------|
| Collaborative Filtering | Matrix factorization, implicit ALS | What similar users listen to |
| Content Analysis | NLP on web text, audio CNNs | What the track sounds like |
| Natural Language Processing | Topic models on reviews, blogs | What people say about the track |

### Collaborative Filtering

Spotify's core recommendation engine uses **implicit collaborative filtering**:

```mermaid
graph LR
    A[User-Track Matrix] --> B[Matrix Factorization]
    B --> C[User Embeddings]
    B --> D[Track Embeddings]
    C --> E[Dot Product]
    D --> E
    E --> F[Predicted Preference]

linkStyle default stroke:#888,stroke-width:1.5px;
```

The user-track interaction matrix is enormous (600M users x 100M tracks). Spotify uses:
- **Alternating Least Squares (ALS)** for matrix factorization
- **Implicit feedback** (streams, skips, saves) not explicit ratings
- **Negative sampling** to handle the sparse negative signal

### Audio Content Analysis

Spotify runs **convolutional neural networks** directly on audio spectrograms:

| Audio Feature | What It Captures |
|---------------|-----------------|
| Mel spectrograms | Frequency content over time |
| Beat/tempo | Rhythmic structure |
| Key/mode | Musical tonality |
| Timbre | Instrument characteristics |
| Energy | Track intensity |

```mermaid
graph TD
    A[Raw Audio] --> B[Mel Spectrogram]
    B --> C[CNN Encoder]
    C --> D[Track Embedding]
    D --> E[Genre Classification]
    D --> F[Mood Detection]
    D --> G[Similarity Search]

linkStyle default stroke:#888,stroke-width:1.5px;
```

These audio embeddings capture similarities that metadata alone misses — two songs in different genres might have similar emotional qualities.

### NLP Pipeline

Spotify analyzes text about music:
- **Source**: Music blogs, reviews, social media, Wikipedia
- **Technique**: Word2Vec-style embeddings, topic models
- **Output**: Genre tags, mood descriptors, cultural context

---

## Podcast Recommendations

Podcasts are fundamentally different from music:

| Dimension | Music | Podcasts |
|-----------|-------|----------|
| Length | 3-5 min | 20-90 min |
| Consumption | Repeat listens | Usually once |
| Signals | Audio features | Content/transcript |
| Discovery | Similar tracks | Similar topics/hosts |
| Engagement | Skip rate | Completion rate |

### Podcast-Specific Signals

| Signal | Usage |
|--------|-------|
| Episode completion | Quality indicator |
| Topic extraction (NLP on transcripts) | Content-based matching |
| Host network (guest appearances) | Graph-based discovery |
| Listening context (time of day, commute) | Contextual recommendations |

### Cross-Format Recommendations

One of Spotify's hardest problems: recommending podcasts to music listeners.

```mermaid
graph LR
    A[Music Listening History] --> D[Shared Embedding Space]
    B[Podcast Listening History] --> D
    C[User Demographics] --> D
    D --> E[Cross-Format Recommendations]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Audio Analysis Deep Dive

### Genre Classification

Spotify's genre system is not rigid taxonomy — it is **learned from listening patterns**:

```mermaid
graph TD
    A[Track Audio] --> B[Audio Features]
    C[User Listening Patterns] --> D[Collaborative Signals]
    B --> E[Genre Model]
    D --> E
    E --> F[Soft Genre Distribution]

linkStyle default stroke:#888,stroke-width:1.5px;
```

A track can be 60% indie rock, 25% alternative, 15% shoegaze.

### Audio Features Pipeline

| Feature | Extraction Method | Dimensionality |
|---------|-------------------|----------------|
| MFCC | Signal processing | 13-20 |
| Chroma | Pitch class profile | 12 |
| Spectral contrast | Frequency band energy | 7 |
| Tempogram | Rhythmic patterns | Variable |
| Learned embeddings | CNN on spectrograms | 128-512 |

### Real-Time Audio Analysis

For features like **Canvas** (looping visuals) and **storyline** (lyrics sync), Spotify processes audio in near real-time.

---

## Personalized Playlists

### Daily Mix

Daily Mix creates 6+ personalized playlists based on **listening clusters**:

| Mix | Algorithm |
|-----|-----------|
| Mix 1 | Your most-listened cluster |
| Mix 2 | Your second cluster |
| ... | ... |
| Mix N | Least frequent but distinct cluster |

Each mix combines familiar favorites with new discoveries in that cluster.

### Release Radar

Release Radar surfaces new releases from artists you follow and similar artists:

```mermaid
graph TD
    A[New Release] --> B{User Follows Artist?}
    B -->|Yes| C[High Priority]
    B -->|No| D{Similar Artist?}
    D -->|Yes| E[Medium Priority]
    D -->|No| F[Low Priority]
    C --> G[Ranking Model]
    E --> G
    F --> G
    G --> H[Release Radar Playlist]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### On Repeat / Repeat Rewind

These playlists leverage **temporal listening patterns**:
- **On Repeat**: Tracks you have been listening to heavily recently
- **Repeat Rewind**: Tracks you used to listen to heavily

---

## Contextual Recommendations

### Time and Activity

| Context | Signal | Recommendation Style |
|---------|--------|---------------------|
| Morning commute | Time + location | Upbeat, familiar |
| Workout | Accelerometer + playlist history | High energy |
| Focus/study | Time of day + playlist type | Instrumental, low lyrics |
| Party | Multiple listeners (Blend) | Popular, crowd-pleasing |

### Blend: Social Listening

Blend creates shared playlists for groups:

```mermaid
graph LR
    A[User A Embeddings] --> D[Taste Overlap]
    B[User B Embeddings] --> D
    D --> E[Shared Playlist]
    D --> F[Taste Profile Comparison]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## ML Infrastructure

### Feature Store

Spotify's feature store manages features across teams:

| Feature Category | Examples | Update Frequency |
|------------------|----------|------------------|
| User | Listening history, skips, saves | Hourly |
| Track | Audio features, metadata, popularity | Daily |
| Context | Time, device, location | Real-time |
| Social | Playlist follows, shared listening | Daily |

### Embedding Management

Spotify maintains **millions of embeddings**:
- User embeddings (updated daily)
- Track embeddings (updated on upload + periodically)
- Artist embeddings (derived from track embeddings)
- Playlist embeddings (derived from track embeddings)

### A/B Testing

| Metric | Usage |
|--------|-------|
| Stream rate | Did the user play more? |
| Skip rate | Did the user skip recommendations? |
| Discovery rate | Did the user find new artists? |
| Session length | Did the user listen longer? |
| Retention | Did the user come back? |

---

## Key Papers and Blog Posts

| Paper / Post | Key Contribution |
|--------------|-----------------|
| "Music Recommendations at Spotify" (2013) | Early collaborative filtering approach |
| "Deep Content-Based Music Recommendation" (2013) | CNN on audio spectrograms |
| "Collaborative Filtering for Implicit Feedback Datasets" (2008) | Foundational ALS paper used by Spotify |
| "Discover Weekly: How Spotify Finds Your Music" (blog) | Three-pillar approach overview |
| "How Spotify Uses ML to Create Value" (2020) | Business impact of ML at Spotify |
| "Podcast Recommendations at Spotify" (2021) | Cross-format recommendation challenges |

---

## Interview Takeaways

1. **Three-pillar approach**: Combining collaborative filtering, content analysis, and NLP gives robustness that no single approach provides
2. **Audio analysis via CNN** captures similarities that metadata misses — essential for cold-start tracks
3. **Implicit feedback** (streams, skips) is more abundant than explicit ratings but requires careful negative sampling
4. **Context sensitivity** matters: the same user wants different music for different activities
5. **Cross-format recommendations** (music to podcasts) require shared embedding spaces

---

## Common Interview Questions

- Design Discover Weekly for a music streaming service
- How would you handle the cold-start problem for new tracks?
- Design a system that recommends podcasts to music listeners
- How would you build a real-time recommendation system for 600M users?
- Design the Daily Mix playlist generation algorithm

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does Spotify rely on implicit feedback (streams, skips) rather than explicit ratings for collaborative filtering?", "options": ["Explicit ratings are too expensive to store at Spotify’s scale", "Implicit signals are far more abundant and reflect actual listening behavior rather than stated preferences", "Explicit ratings introduce label noise that degrades model accuracy", "Implicit feedback eliminates the need for negative sampling entirely"], "correct": 0, "explanation": "With 600M+ users, explicit ratings are extremely sparse. Streams, skips, saves, and replays happen naturally at massive scale and capture what users actually do, not what they claim to prefer. This abundance makes implicit signals more practical and often more predictive."}, {"question": "What limitation of metadata-based approaches do CNNs trained on audio spectrograms address?", "options": ["They reduce the cost of licensing audio content from record labels", "They capture sonic and emotional similarities between tracks that genre tags and artist metadata miss", "They eliminate the cold-start problem for new users entirely", "They enable Spotify to transcribe lyrics automatically for all tracks"], "correct": 1, "explanation": "Two songs from completely different genres can share similar emotional qualities, tempo, or timbre. CNNs operating on mel spectrograms learn these latent acoustic features directly from raw audio, surfacing similarities that metadata alone cannot encode."}, {"question": "Why is cross-format recommendation (suggesting podcasts to music listeners) particularly challenging for Spotify?", "options": ["Podcasts are longer than music tracks so the model cannot process them", "Music and podcasts have fundamentally different consumption patterns, engagement signals, and discovery mechanisms", "Spotify’s collaborative filtering models only work for audio shorter than 10 minutes", "Podcast metadata is unavailable in Spotify’s feature store"], "correct": 2, "explanation": "Music is short, repeatable, and driven by mood and audio features. Podcasts are long, rarely replayed, and driven by topic and host affinity. Building a shared embedding space that bridges these different signal types requires careful architectural choices."}, {"question": "What is the primary purpose of negative sampling in Spotify’s implicit collaborative filtering?", "options": ["To reduce the dimensionality of the user-track interaction matrix", "To speed up matrix factorization by pruning low-value user-track pairs", "To construct synthetic negative examples because the absence of a stream does not necessarily indicate dislike", "To balance the training dataset so that popular and unpopular tracks have equal weight"], "correct": 2, "explanation": "In implicit feedback, unobserved interactions are ambiguous—a user may never have encountered a track rather than actively disliking it. Negative sampling strategically selects likely-negative examples to train the model without introducing false signal from random unobserved pairs."}, {"question": "How does Spotify’s Daily Mix algorithm organize its personalized playlists?", "options": ["By sorting all tracks a user has played by recency and splitting them into equal chunks", "By clustering a user’s listening history into distinct taste groups, each becoming its own mix", "By assigning each mix to a fixed genre and filling it with the user’s top tracks in that genre", "By interleaving tracks from the user’s top five most-followed playlists"], "correct": 1, "explanation": "Daily Mix identifies natural clusters in a user’s listening behavior (e.g., workout music, ambient focus, indie rock) and creates a separate playlist for each cluster. Each mix pairs familiar favorites with new discoveries in that taste segment, balancing comfort and exploration."}]'></div>

<div class="flashcard-deck" data-deck-id="spotify" data-cards='[
  {"front": "What are the three pillars of Spotify\'s Discover Weekly recommendation approach?", "back": "Collaborative filtering (matrix factorization on implicit feedback), audio content analysis (CNNs on spectrograms), and NLP (topic models on reviews and blogs)."},
  {"front": "Why does Spotify use implicit feedback like streams and skips instead of explicit ratings?", "back": "Implicit signals are far more abundant at 600M+ users and reflect actual listening behavior rather than stated preferences, making them more practical and often more predictive."},
  {"front": "What limitation of metadata-based approaches do CNNs on audio spectrograms address?", "back": "CNNs capture sonic and emotional similarities between tracks that genre tags and artist metadata miss, enabling discovery of tracks with similar feel across different genres."},
  {"front": "Why is cross-format recommendation (music to podcasts) particularly challenging for Spotify?", "back": "Music and podcasts have fundamentally different consumption patterns, engagement signals, and discovery mechanisms — music is short with repeat listens, podcasts are long with single listens."},
  {"front": "How does Spotify handle the cold-start problem for new tracks?", "back": "Audio content analysis via CNNs on spectrograms generates track embeddings from raw audio, enabling similarity-based recommendations even for tracks with no listening history."},
  {"front": "How does Spotify generate Daily Mix playlists?", "back": "Daily Mix creates 6+ personalized playlists based on listening clusters, each combining familiar favorites with new discoveries within that cluster."},
  {"front": "How does Spotify handle context sensitivity in recommendations?", "back": "Spotify uses contextual signals like time of day, device, and activity to adapt recommendations — upbeat for morning commutes, high energy for workouts, instrumental for focus sessions."}
]'></div>



