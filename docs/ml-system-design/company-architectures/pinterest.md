---
title: How Pinterest Does ML
tags:
  - ml-system-design
  - company-architectures
  - pinterest
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# How Pinterest Does ML

Pinterest is a visual discovery engine with 450M+ monthly active users. ML powers visual search, homefeed ranking, pin recommendations, and advertising. Their distinctive contribution: **visual understanding at scale** — turning images into searchable, recommendable content. That's harder than it sounds, and they've been doing it longer than most.

???+ eli5 "🧸 Explain Like I'm 5"
    Pinterest lets you search by taking a photo — "find me more furniture that looks like this" — and it works because they've built ML to understand images deeply: what color it is, what style, what it's used for. They were doing visual ML at scale before it was fashionable. Their homefeed and recommendations blend visual similarity with your personal taste to surface pins you didn't know you wanted.

---

## The Visual Discovery Problem

Pinterest's challenge is unique: users come to **discover** rather than search. The ML system must understand:
- What is in each image (objects, styles, scenes)
- What the user is interested in (taste, intent, context)
- How to surface visually similar and semantically related content

```mermaid
graph TD
    A[User Saves a Pin] --> B[ML Pipeline]
    C[Pin Image] --> B
    D[Pin Metadata] --> B
    E[Board Context] --> B
    B --> F[Visual Understanding]
    B --> G[Homefeed Ranking]
    B --> H[Visual Search]
    B --> I[Shopping]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Visual Search

### Lens: Camera-Based Search

Pinterest Lens lets users point their camera at an object and find similar pins:

```mermaid
graph TD
    A[Camera Image] --> B[Object Detection]
    B --> C[Visual Embedding]
    C --> D[Similarity Search]
    D --> E[Visual Results]
    D --> F[Shopping Results]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### How Visual Search Works

| Step | Technique | Output |
|------|-----------|--------|
| Object Detection | Faster R-CNN, YOLO | Bounding boxes |
| Feature Extraction | ResNet, EfficientNet | Visual embeddings |
| Embedding Search | Approximate nearest neighbors | Candidate pins |
| Re-ranking | Visual + textual + engagement | Final results |

### Shop the Look

Shop the Look identifies **individual products within an image**:

```mermaid
graph LR
    A[Lifestyle Photo] --> B[Object Detection]
    B --> C[Sofa Detected]
    B --> D[Lamp Detected]
    B --> E[Rug Detected]
    C --> F["Shop Similar: Sofa"]
    D --> G["Shop Similar: Lamp"]
    E --> H["Shop Similar: Rug"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Visual Embedding Architecture

Pinterest uses a **multi-task embedding model**:

| Task | Output |
|------|--------|
| Visual similarity | Embedding for nearest neighbor search |
| Object classification | Category label |
| Style classification | Aesthetic attributes |
| Shopping category | Product taxonomy |

```mermaid
graph TD
    A[Pin Image] --> B[Shared Backbone]
    B --> C[Similarity Head]
    B --> D[Object Head]
    B --> E[Style Head]
    B --> F[Shopping Head]

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Homefeed Ranking

### The Recommendation Problem

The homefeed must balance:
- **Relevance**: Pins related to user interests
- **Freshness**: New content to keep the feed dynamic
- **Diversity**: Avoid filter bubbles
- **Engagement**: Maximize saves and clicks

### Ranking Signals

| Signal Category | Examples | Weight |
|-----------------|----------|--------|
| Affinity | Past saves, clicks, close-ups by topic | High |
| Visual similarity | Embedding distance to saved pins | High |
| Content quality | Pin engagement rate, creator quality | Medium |
| Freshness | Time since pinned | Medium |
| Diversity | Topic coverage in feed | Medium |

### Multi-Stage Ranking

```mermaid
graph TD
    A[User Request] --> B[Candidate Generation]
    B --> C[Lightweight Ranker]
    C --> D[Heavy Ranker]
    D --> E[Diversity Re-ranking]
    E --> F[Homefeed]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Engagement Prediction

Pinterest predicts multiple engagement types:

```text
score = w1 * P(save) + w2 * P(click) + w3 * P(close_up) - w4 * P(hide)
```

**Saves** are the strongest signal — they indicate lasting interest, not just curiosity.

---

## Pin Recommendations

### Content-Based Recommendations

Pinterest uses **visual and textual features** to recommend similar pins:

```mermaid
graph LR
    A[Pin] --> B[Visual Embedding]
    A --> C[Text Embedding]
    B --> D[Combined Embedding]
    C --> D
    D --> E[Similarity Search]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Collaborative Filtering

Pinterest applies collaborative filtering to **save sequences**:

| Approach | Technique | Signal |
|----------|-----------|--------|
| User-based | Similar users' saves | Taste clusters |
| Item-based | Co-saved pins | Item affinity |
| Sequential | Save sequences | Intent modeling |

### Board-Based Recommendations

Pinterest boards are a strong signal for user interests:

| Board Signal | Usage |
|--------------|-------|
| Board topic | Interest categorization |
| Board size | Engagement depth |
| Recent additions | Current interests |
| Board name | Explicit interest declaration |

---

## Advertising ML

### Ad Ranking

Pinterest's ad ranking balances user experience and advertiser value:

```mermaid
graph TD
    A[Ad Request] --> B[Eligibility Filter]
    B --> C[Relevance Score]
    C --> D[eCPM Calculation]
    D --> E[Quality Adjustment]
    E --> F[Final Ad Rank]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### eCPM Optimization

```text
eCPM = P(click) * bid * quality_factor
```

| Factor | Model | Input |
|--------|-------|-------|
| P(click) | Click prediction | User, ad, context |
| Bid | Advertiser set | Auction dynamics |
| Quality | Quality model | Landing page, ad creative |

### Conversion Prediction

| Conversion Type | Signal |
|-----------------|--------|
| Add to cart | Pixel events, catalog match |
| Purchase | Pixel events, offline data |
| Sign-up | Pixel events |
| App install | Attribution data |

### Audience Targeting

Pinterest builds audience segments from:
- **Interest signals**: Saves, searches, board topics
- **Behavioral signals**: Purchase intent, browsing patterns
- **Demographic signals**: Age, gender, location (inferred)
- **Lookalike audiences**: Similar to converters

---

## Shopping ML

### Product Recognition

Pinterest identifies **shoppable products** in lifestyle images:

```mermaid
graph TD
    A[Lifestyle Image] --> B[Object Detection]
    B --> C[Product Region]
    C --> D[Visual Embedding]
    D --> E[Catalog Match]
    E --> F[Product Listing]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Visual Similarity for Shopping

| Step | Technique |
|------|-----------|
| Product extraction | Instance segmentation |
| Feature extraction | Fine-tuned ResNet |
| Catalog matching | Approximate nearest neighbors |
| Price estimation | Regression on visual features |
| Availability check | Real-time inventory integration |

### Catalog Integration

Pinterest integrates with merchant catalogs:
- **Product pins**: Auto-enriched with price, availability, reviews
- **Catalog ingestion**: Millions of products indexed
- **Real-time updates**: Price and availability changes propagated

---

## ML Infrastructure

### Embedding Management

Pinterest manages **billions of embeddings**:

| Embedding Type | Count | Update Frequency |
|----------------|-------|------------------|
| Pin visual | Billions | On upload |
| User taste | 450M+ | Daily |
| Product | Millions | Daily |
| Board | Hundreds of millions | Daily |

### Feature Store

| Feature Category | Freshness | Storage |
|------------------|-----------|---------|
| User | Daily | Redis |
| Pin | On creation | Feature store |
| Real-time | Minutes | Streaming |
| Batch | Daily | Data warehouse |

### Model Serving

| Model | Latency | Throughput |
|-------|---------|------------|
| Visual search | < 100ms | Millions QPS |
| Homefeed ranking | < 50ms | Hundreds of QPS |
| Ad ranking | < 50ms | Hundreds of QPS |
| Object detection | < 200ms | Thousands QPS |

---

## Key Papers and Blog Posts

| Paper / Post | Key Contribution |
|--------------|-----------------|
| "Visual Search at Pinterest" (2015) | Large-scale visual similarity system |
| "Lens: Visual Discovery" (2017) | Camera-based visual search |
| "Homefeed Ranking" (2019) | Multi-objective homefeed optimization |
| "Pinterest's ML Platform" (2020) | Infrastructure for visual ML |
| "Shopping Recommendations" (2021) | Product recognition and matching |
| "Graph Convolutional Networks at Pinterest" (2021) | PinSage for web-scale recommendations |

---

## Interview Takeaways

1. **Visual understanding** is Pinterest's core differentiator — embeddings must capture style, objects, and semantics
2. **Saves are stronger than clicks** — saves indicate lasting interest, making them a better training signal
3. **Visual search** requires combining object detection with embedding search at billions-scale
4. **Shop the Look** demonstrates fine-grained product recognition within complex scenes
5. **Graph-based recommendations** (PinSage) scale collaborative filtering to web-scale graphs

---

## Common Interview Questions

- Design Pinterest's visual search system
- How would you build Shop the Look for lifestyle images?
- Design the homefeed ranking system for a visual platform
- How would you detect shoppable products in user-uploaded images?
- Design a recommendation system that balances relevance and diversity

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are saves considered a stronger training signal than clicks in Pinterest’s recommendation models?", "options": ["Saves are more frequent than clicks across all users", "Saves indicate lasting interest rather than momentary curiosity", "Saves carry higher monetary value for advertisers", "Saves are easier to collect at scale than clicks"], "correct": 0, "explanation": "Saves represent a deliberate action to bookmark content for future reference, signaling genuine and lasting interest. Clicks may reflect fleeting curiosity, so saves produce higher-quality labeled data for engagement prediction models."}, {"question": "In Pinterest’s visual search pipeline, what role does approximate nearest neighbor (ANN) search play?", "options": ["It classifies objects within an image into product categories", "It extracts visual features from raw pixel data using a CNN", "It retrieves candidate pins whose visual embeddings are closest to the query embedding", "It re-ranks search results by combining visual and textual relevance scores"], "correct": 2, "explanation": "After a visual embedding is computed for the query image, ANN search efficiently finds pins in the embedding space that are most similar. This candidate retrieval step operates at billions-scale and must be fast enough for interactive latency."}, {"question": "What is the primary architectural benefit of Pinterest’s multi-task embedding model for visual understanding?", "options": ["It reduces inference latency by running only one model per request", "A shared backbone learns representations that are useful across similarity, classification, and shopping tasks simultaneously", "It eliminates the need for labeled training data by sharing annotations across tasks", "It allows each task head to be retrained independently without affecting others"], "correct": 1, "explanation": "The shared backbone forces the network to learn general-purpose visual features that transfer across all downstream heads. This improves data efficiency and produces richer embeddings than training separate single-task models."}, {"question": "How does Pinterest’s Shop the Look feature differ from basic visual search?", "options": ["It uses a different embedding model optimized only for fashion items", "It identifies and matches individual products within a scene rather than treating the entire image as one query", "It relies exclusively on text metadata rather than visual features", "It requires merchants to manually tag products in uploaded images"], "correct": 1, "explanation": "Shop the Look runs instance segmentation to detect distinct products (sofa, lamp, rug) within a single lifestyle photo, then performs separate visual similarity searches for each detected item. Basic visual search treats the whole image as one query."}, {"question": "Why is PinSage significant for Pinterest’s recommendation system?", "options": ["It is a graph convolutional network that scales collaborative filtering to web-scale bipartite graphs of pins and users", "It is a real-time feature store that serves embeddings with sub-millisecond latency", "It is an A/B testing framework for comparing recommendation strategies", "It is a content moderation model that filters unsafe pins before recommendation"], "correct": 0, "explanation": "PinSage applies graph convolutional operations to Pinterest’s massive user-pin interaction graph, generating embeddings that capture both content and collaborative signals. This enables high-quality recommendations at a scale where traditional matrix factorization would be impractical."}]'></div>

<div class="flashcard-deck" data-deck-id="pinterest" data-cards='[
  {"front": "Why are saves considered a stronger training signal than clicks in Pinterest\'s recommendation models?", "back": "Saves indicate lasting interest rather than momentary curiosity, making them higher-quality labeled data for engagement prediction models."},
  {"front": "What role does approximate nearest neighbor search play in Pinterest\'s visual search pipeline?", "back": "After computing a visual embedding for the query image, ANN efficiently retrieves candidate pins whose embeddings are closest, operating at billions-scale for interactive latency."},
  {"front": "What is the primary architectural benefit of Pinterest\'s multi-task embedding model?", "back": "A shared backbone learns general-purpose visual features useful across similarity, classification, and shopping tasks simultaneously, improving efficiency and transfer learning."},
  {"front": "How does Pinterest\'s Shop the Look feature identify products within lifestyle images?", "back": "It uses object detection and instance segmentation to identify individual products, extracts visual embeddings, then matches against merchant catalogs via approximate nearest neighbor search."},
  {"front": "How does Pinterest balance relevance, freshness, and diversity in homefeed ranking?", "back": "Pinterest uses multi-stage ranking with candidate generation, lightweight ranker, heavy ranker, and diversity re-ranking, optimizing a multi-objective score of saves, clicks, close-ups, and hides."},
  {"front": "What is PinSage and how does Pinterest use it?", "back": "PinSage is a graph convolutional network that scales collaborative filtering to web-scale graphs by aggregating information from a pin\'s neighborhood in the user-pin interaction graph."},
  {"front": "How does Pinterest manage billions of embeddings across different entity types?", "back": "Pinterest maintains pin visual embeddings updated on upload, user taste embeddings updated daily, product embeddings updated daily, and board embeddings updated daily."}
]'></div>



