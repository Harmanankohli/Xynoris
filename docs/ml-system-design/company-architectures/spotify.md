# How Spotify Does ML

Spotify serves 600M+ users with personalized music and podcast recommendations. Their ML systems power Discover Weekly, Daily Mix, Release Radar, and every playlist recommendation. Spotify's approach is distinctive for blending collaborative filtering with deep audio analysis.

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
