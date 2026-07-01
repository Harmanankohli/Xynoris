# ML & LLM System Design — Comprehensive Implementation Plan

> **Inspired by:** [Evidently AI — ML and LLM System Design: 800 Case Studies](https://www.evidentlyai.com/ml-system-design)
>
> **Purpose:** The existing plans cover 15 system design case studies (8 traditional ML + 7 GenAI). This plan expands the ML System Design section into a comprehensive, production-focused resource covering 50+ case studies across 12+ domains, drawn from real-world systems at 30+ companies. Every case study emphasizes architecture, evaluation, serving, and the engineering trade-offs that matter in interviews and on the job.
>
> **Estimated new pages:** ~120
> **Dependencies:** Phase 0 and Phase 1 of the initial plan must be complete (repo, templates, nav skeleton). The system design template (`docs/_templates/system-design-template.md`) from Phase 1.3 must exist.

---

## What This Plan Adds

The existing plans cover system design as a small section. This plan makes ML/LLM system design a first-class pillar of the site by adding:

| Area | Current Coverage | What This Plan Adds |
|---|---|---|
| System design framework | 1 page (design-framework.md) | 8 pages: expanded framework covering requirements, metrics, data, features, models, serving, evaluation, and iteration — each as its own page |
| Traditional ML case studies | 8 generic case studies | 25+ detailed case studies organized by domain, modeled after real production systems from named companies |
| GenAI/LLM case studies | 7 case studies | 15+ additional GenAI case studies covering emerging patterns (multi-agent, eval pipelines, fine-tuning platforms, guardrail systems) |
| Cross-cutting infrastructure | 7 pages across data-engineering + mlops | 12 pages covering production infrastructure patterns: feature platforms, experiment platforms, ML platforms, data quality, model management |
| Company deep dives | Company guides focus on interview process | 8 "How Company X Does ML" deep dives focused on architecture and engineering culture |
| Mock interview walkthroughs | Zero coverage | 6 end-to-end timed walkthrough scripts (30-min and 45-min formats) |

---

## Phase SD-0 — Section Restructure & Navigation

> **Goal:** Reorganize `docs/ml-system-design/` from a flat section into a rich, multi-level structure. Create all placeholder files and wire up navigation.

### SD-0.1 — New Directory Structure & Placeholder Files

**Task:** Create the expanded `docs/ml-system-design/` directory structure with all placeholder files. Update `mkdocs.yml` navigation.

**Input:** Current `mkdocs.yml`, this plan.

**Output:** Full directory structure as defined below, with every `.md` file containing `# Title` and a one-line description placeholder.

**New folder structure under `docs/ml-system-design/`:**
```
docs/ml-system-design/
├── index.md                                   # Redesigned section landing page
│
├── framework/                                 # EXPANDED from single design-framework.md
│   ├── index.md                               # Framework overview + flowchart
│   ├── requirements-and-scope.md              # Step 1: Clarifying requirements, constraints, scale
│   ├── metrics-design.md                      # Step 2: Offline, online, business metrics
│   ├── data-strategy.md                       # Step 3: Data sources, labeling, pipelines
│   ├── feature-engineering-at-scale.md        # Step 4: Feature design for production systems
│   ├── model-selection-and-training.md        # Step 5: Model choice, training strategy, baselines
│   ├── serving-and-inference.md               # Step 6: Serving patterns, latency, throughput
│   ├── evaluation-and-experimentation.md      # Step 7: A/B testing, online evaluation, guardrails
│   └── monitoring-and-iteration.md            # Step 8: Drift, feedback loops, retraining
│
├── case-studies/                              # EXISTING (keep as-is from initial plan)
│   ├── recommendation-system.md
│   ├── search-ranking.md
│   ├── fraud-detection.md
│   ├── content-moderation.md
│   ├── ad-click-prediction.md
│   ├── document-intelligence.md
│   ├── chatbot-system.md
│   └── real-time-personalization.md
│
├── recommendation-systems/                    # NEW — deep dive domain
│   ├── index.md
│   ├── collaborative-filtering-at-scale.md    # Netflix, Spotify style
│   ├── content-based-recommendations.md       # YouTube, TikTok content signals
│   ├── two-tower-models.md                    # Google, Meta retrieval models
│   ├── multi-objective-ranking.md             # Balancing engagement, revenue, quality
│   ├── sequential-recommendations.md          # Session-based, next-item prediction
│   ├── cold-start-strategies.md               # New users, new items
│   └── feed-ranking.md                        # Social media feed ranking (Meta, LinkedIn, Twitter/X)
│
├── search-and-ranking/                        # NEW — deep dive domain
│   ├── index.md
│   ├── semantic-search.md                     # Embedding-based search, dense retrieval
│   ├── learning-to-rank.md                    # Pointwise, pairwise, listwise approaches
│   ├── query-understanding.md                 # Intent classification, query expansion, NER
│   ├── hybrid-search.md                       # Combining BM25 + dense retrieval
│   ├── search-relevance-evaluation.md         # NDCG, MRR, human evaluation
│   └── autocomplete-and-suggestions.md        # Query suggestion, typeahead systems
│
├── ads-and-monetization/                      # NEW — deep dive domain
│   ├── index.md
│   ├── click-through-rate-prediction.md       # Feature engineering, deep CTR models (DeepFM, DCN)
│   ├── conversion-prediction.md               # Post-click conversion, attribution
│   ├── bid-optimization.md                    # Real-time bidding, budget pacing
│   ├── ad-auction-design.md                   # GSP, VCG, reserve pricing
│   └── ad-relevance-and-quality.md            # Ad quality scoring, user experience balance
│
├── trust-and-safety/                          # NEW — deep dive domain
│   ├── index.md
│   ├── fraud-detection-deep-dive.md           # Transaction fraud, graph-based approaches
│   ├── account-integrity.md                   # Fake accounts, bots, coordinated behavior
│   ├── content-moderation-at-scale.md         # Multi-modal moderation, policy enforcement
│   ├── spam-and-abuse-detection.md            # Email spam, platform abuse, review fraud
│   └── risk-scoring.md                        # Credit risk, insurance underwriting, trust scores
│
├── nlp-systems/                               # NEW — deep dive domain
│   ├── index.md
│   ├── entity-extraction-at-scale.md          # NER in production, knowledge graph construction
│   ├── sentiment-analysis-systems.md          # Product reviews, social media, customer feedback
│   ├── text-classification-pipelines.md       # Ticket routing, content tagging, intent detection
│   ├── machine-translation.md                 # Neural MT, quality estimation, domain adaptation
│   └── summarization-systems.md               # Extractive vs abstractive, meeting summarization
│
├── computer-vision/                           # NEW — deep dive domain
│   ├── index.md
│   ├── image-classification-at-scale.md       # Product categorization, medical imaging
│   ├── object-detection-systems.md            # Autonomous driving, retail analytics, defect detection
│   ├── image-search-and-similarity.md         # Visual search, reverse image search, near-duplicate detection
│   ├── ocr-and-document-processing.md         # Receipt scanning, ID verification, form processing
│   └── video-analysis-pipelines.md            # Action recognition, video moderation, surveillance
│
├── forecasting-and-planning/                  # NEW — deep dive domain
│   ├── index.md
│   ├── demand-forecasting.md                  # Retail, ride-sharing, food delivery
│   ├── supply-chain-optimization.md           # Inventory management, logistics planning
│   ├── eta-prediction.md                      # Delivery time, ride ETA (Uber, DoorDash)
│   ├── dynamic-pricing.md                     # Surge pricing, airline/hotel pricing, marketplace pricing
│   └── capacity-planning.md                   # Infrastructure, staffing, resource allocation
│
├── marketplace-and-matching/                  # NEW — deep dive domain
│   ├── index.md
│   ├── two-sided-marketplace-matching.md      # Rider-driver (Uber), guest-host (Airbnb)
│   ├── job-matching-systems.md                # LinkedIn, Indeed — candidate-job matching
│   ├── dating-and-social-matching.md          # Compatibility scoring, preference learning
│   └── marketplace-pricing-and-incentives.md  # Dynamic commission, driver incentives, surge
│
├── health-and-science/                        # NEW — deep dive domain
│   ├── index.md
│   ├── clinical-prediction-systems.md         # Patient risk scoring, readmission prediction, clinical NLP
│   ├── drug-discovery-ml.md                   # Molecule generation, property prediction, AlphaFold impact
│   └── medical-imaging-systems.md             # Radiology AI, pathology, FDA-cleared systems
│
├── genai-case-studies/                        # EXISTING (keep from genai-deep-dive-plan)
│   ├── index.md
│   ├── rag-enterprise-search.md
│   ├── llm-gateway.md
│   ├── code-generation-system.md
│   ├── ai-agent-platform.md
│   ├── content-generation-pipeline.md
│   ├── voice-ai-assistant.md
│   └── document-understanding.md
│
├── genai-production-systems/                  # NEW — additional GenAI case studies
│   ├── index.md
│   ├── llm-evaluation-pipeline.md             # Building an eval-driven development workflow
│   ├── fine-tuning-platform.md                # Self-serve fine-tuning infrastructure
│   ├── guardrail-system.md                    # Input/output safety, policy enforcement at scale
│   ├── multi-agent-orchestration-system.md    # Production agent systems with memory, tools, handoffs
│   ├── semantic-data-pipeline.md              # LLM-powered ETL, extraction, classification at scale
│   ├── conversational-ai-platform.md          # Multi-turn dialog, context management, persona
│   ├── ai-powered-search-rewrite.md           # Query rewriting, result summarization with LLMs
│   └── personalized-ai-assistant.md           # User-specific context, preferences, long-term memory
│
├── infrastructure/                            # NEW — cross-cutting production concerns
│   ├── index.md
│   ├── feature-platforms.md                   # Feature store design, computation, serving (Feast, Tecton, Hopsworks)
│   ├── experiment-platforms.md                # A/B testing infrastructure, interleaving, multi-armed bandits
│   ├── ml-platform-design.md                  # Internal ML platforms (Michelangelo, FBLearner, Turing)
│   ├── training-pipelines.md                  # Orchestration (Airflow, Kubeflow, Metaflow), reproducibility
│   ├── model-management.md                    # Registry, versioning, lineage, rollback
│   ├── data-quality-systems.md                # Great Expectations, Evidently, drift detection, schema validation
│   ├── online-offline-consistency.md          # Training-serving skew, feature consistency, replay testing
│   ├── embedding-infrastructure.md            # Embedding computation, storage, indexing, freshness
│   ├── real-time-ml-systems.md                # Stream processing (Kafka, Flink), online learning, feature freshness
│   ├── gpu-infrastructure.md                  # GPU clusters, scheduling, multi-tenancy, cost management
│   ├── privacy-and-compliance.md              # Differential privacy, federated learning, GDPR/CCPA for ML
│   └── edge-and-on-device-ml.md               # Model compression, TFLite, Core ML, on-device inference
│
├── company-architectures/                     # NEW — "How X Does ML"
│   ├── index.md
│   ├── netflix.md                             # Recommendation, personalization, experimentation culture
│   ├── uber.md                                # Michelangelo, real-time ML, marketplace ML
│   ├── airbnb.md                              # Search ranking, pricing, trust & safety
│   ├── spotify.md                             # Music recommendation, podcast recommendation, audio analysis
│   ├── doordash.md                            # ETA, search ranking, fraud, logistics optimization
│   ├── linkedin.md                            # Feed ranking, job recommendations, people you may know
│   ├── pinterest.md                           # Visual search, homefeed ranking, ads
│   └── stripe.md                              # Fraud detection, Radar, ML infrastructure
│
├── mock-interviews/                           # NEW — timed walkthrough scripts
│   ├── index.md
│   ├── 30-min-recommendation.md               # Timed walkthrough: design a recommendation system
│   ├── 30-min-fraud-detection.md              # Timed walkthrough: design a fraud detection system
│   ├── 45-min-search-ranking.md               # Timed walkthrough: design a search ranking system
│   ├── 45-min-rag-system.md                   # Timed walkthrough: design a RAG system
│   ├── 30-min-feed-ranking.md                 # Timed walkthrough: design a social media feed
│   └── 45-min-ai-agent.md                     # Timed walkthrough: design an AI agent platform
│
├── data-engineering/                          # EXISTING (keep from initial plan)
│   ├── data-pipelines.md
│   ├── feature-stores.md
│   └── data-quality.md
│
├── model-serving/                             # EXISTING (keep from initial plan)
│   ├── serving-architectures.md
│   ├── latency-optimization.md
│   ├── ab-testing.md
│   └── model-monitoring.md
│
└── mlops/                                     # EXISTING (keep from initial plan)
    ├── experiment-tracking.md
    ├── ci-cd-for-ml.md
    ├── model-registry.md
    └── observability.md
```

**Acceptance Criteria:**
- `mkdocs serve` shows the full expanded navigation tree
- Every link resolves (no broken nav entries)
- Each placeholder page renders with its title

**Dependencies:** Phase 0 (0.1, 0.3) from initial plan.

---

### SD-0.2 — Section Landing Page Redesign

**Task:** Rewrite `docs/ml-system-design/index.md` as a rich section landing page.

**Output:** `docs/ml-system-design/index.md` with:
- Hero: "ML & LLM System Design: Learn from Real Production Systems"
- Stats: "50+ case studies · 12 domains · 30+ companies · 6 mock interviews"
- Grid of domain cards linking to each subsection
- "How to use this section" guide: framework first → pick a domain → study case studies → practice with mock interviews
- "New to system design?" → pointer to the framework section
- "Prepping for interviews?" → pointer to mock interviews
- Mermaid overview diagram showing the relationship between framework, domains, and infrastructure

**Acceptance Criteria:**
- Page is visually polished and fully responsive
- All links resolve
- Grid layout works on mobile

**Dependencies:** SD-0.1

---

## Phase SD-1 — System Design Framework (Expanded)

> **Goal:** Expand the single `design-framework.md` into 8 standalone pages, each covering one step of the ML system design process in depth. This becomes the "textbook" that all case studies reference.

### SD-1.0 — Framework Index Page

**Task:** Write `docs/ml-system-design/framework/index.md`.

**Output:**
- End-to-end framework overview (the 8-step process)
- Mermaid flowchart: Requirements → Metrics → Data → Features → Model → Serving → Evaluation → Monitoring
- Time allocation guide for 30-min and 45-min interviews
- "When to go deep vs. broad" — framework for deciding which steps deserve the most time for a given problem
- Comparison: traditional ML system design vs. GenAI/LLM system design — which steps change
- Links to all 8 step pages

**Dependencies:** SD-0.1

---

### SD-1.1 — Requirements & Scope

**Task:** Fill in `docs/ml-system-design/framework/requirements-and-scope.md`.

**Content requirements:**
- Why this step matters: misunderstanding the problem = solving the wrong thing for 30 minutes
- Functional requirements: what the system must do (input → output)
- Non-functional requirements: latency, throughput, availability, consistency
- Scale estimation: QPS, data volume, storage, compute — back-of-envelope calculations
- Constraint discovery: online vs. offline, real-time vs. batch, cold start, fairness constraints
- Template: 10 clarifying questions to ask for any ML system design problem
- GenAI variant: additional questions for LLM-based systems (cost per query, hallucination tolerance, context window needs)
- Anti-patterns: jumping to model selection without understanding requirements
- Interview angle: "Walk me through how you'd scope a content moderation system" with a sample candidate response annotated for quality

**Dependencies:** SD-0.1, Phase 1 templates.

---

### SD-1.2 — Metrics Design

**Task:** Fill in `docs/ml-system-design/framework/metrics-design.md`.

**Content requirements:**
- The metrics hierarchy: business metrics → online metrics → offline metrics (and how they connect)
- Business metrics: revenue, engagement, user retention, conversion rate, customer satisfaction
- Online metrics: click-through rate, dwell time, task completion rate, latency percentiles
- Offline metrics: AUC-ROC, NDCG, precision@k, recall, F1 — when to use which
- Guardrail metrics: metrics that must NOT degrade (latency, fairness, user trust)
- Counter metrics: metrics to watch for negative externalities (clickbait optimization → reduced long-term engagement)
- Proxy metrics: approximations for hard-to-measure goals (engagement as proxy for satisfaction)
- GenAI metrics: faithfulness, relevance, toxicity, hallucination rate, latency, cost per query
- Common mistake: optimizing a single metric → Goodhart's Law
- Metrics for different domains: recommendation, search, fraud, ads, NLP — domain-specific guidance
- Interview angle: "Define the metrics for a YouTube recommendation system" with scored sample answer

**Dependencies:** SD-0.1, Phase 1 templates.

---

### SD-1.3 — Data Strategy

**Task:** Fill in `docs/ml-system-design/framework/data-strategy.md`.

**Content requirements:**
- Data sources: user behavior logs, explicit feedback, content metadata, external data, synthetic data
- Data collection: event logging architecture, implicit vs. explicit signals, data schemas
- Data labeling: human annotation, weak supervision (Snorkel), semi-supervised, LLM-as-labeler
- Label quality: inter-annotator agreement, label noise, cleaning strategies
- Data biases: selection bias, position bias, popularity bias, survivorship bias — detection and mitigation
- Data freshness: how stale data affects model quality, near-real-time pipelines vs. daily batch
- Data volume: how much data is "enough" — learning curves, data efficiency
- Privacy considerations: PII handling, anonymization, differential privacy, consent
- GenAI data: prompt-response pairs, RLHF data collection, preference data
- Interview angle: "You're building a spam detection system — walk me through your data strategy"

**Dependencies:** SD-0.1, Phase 1 templates.

---

### SD-1.4 — Feature Engineering at Scale

**Task:** Fill in `docs/ml-system-design/framework/feature-engineering-at-scale.md`.

**Content requirements:**
- Feature taxonomy: user features, item features, context features, interaction features, cross features
- Feature computation: batch features (daily aggregates), near-real-time features (streaming), real-time features (request-time)
- Feature stores: why they exist, architecture (offline store + online store), Feast vs. Tecton vs. custom
- Feature freshness vs. cost trade-off: which features need to be real-time?
- Embedding features: pre-trained embeddings, learned embeddings, embedding tables
- Feature pipelines: transform → validate → store → serve
- Training-serving skew: the #1 production ML bug — causes, detection, prevention
- Feature selection at scale: importance scoring, ablation studies, feature interaction analysis
- GenAI features: prompt construction, context window management, retrieval features for RAG
- Interview angle: "Design the feature set for a ride ETA prediction system"

**Dependencies:** SD-0.1, Phase 1 templates.

---

### SD-1.5 — Model Selection & Training

**Task:** Fill in `docs/ml-system-design/framework/model-selection-and-training.md`.

**Content requirements:**
- Start simple: the progression from rules → linear models → tree ensembles → deep learning → LLMs
- When to use what: decision tree of model selection based on data type, scale, latency, interpretability
- Model architecture by domain: two-tower for retrieval, cross-network for ranking, transformers for NLP, CNNs for vision
- Multi-stage systems: retrieval → pre-ranking → ranking → re-ranking → post-processing
- Training at scale: distributed training, large datasets, long training runs
- Baseline importance: always compare against a simple baseline (popularity, random, heuristic)
- Transfer learning: when to fine-tune vs. train from scratch
- Multi-task learning: shared vs. task-specific layers, when it helps
- GenAI model selection: when to prompt vs. fine-tune vs. pre-train, model routing
- Interview angle: "You have 100M user-item interactions — walk me through your model selection process"

**Dependencies:** SD-0.1, Phase 1 templates.

---

### SD-1.6 — Serving & Inference

**Task:** Fill in `docs/ml-system-design/framework/serving-and-inference.md`.

**Content requirements:**
- Serving patterns: batch prediction, real-time inference, near-real-time (pre-compute + cache)
- When to pre-compute vs. compute on-the-fly — decision framework
- Model serving infrastructure: TF Serving, TorchServe, Triton, custom gRPC services
- Latency optimization: model distillation, quantization, pruning, caching, batching
- Scaling: horizontal scaling, auto-scaling, load balancing, GPU vs. CPU serving
- Multi-model serving: A/B testing, shadow deployment, canary releases, multi-armed bandits
- Feature retrieval at serving time: feature store lookups, caching, precomputation
- Fallback strategies: when the model is down — default predictions, cached results, degraded mode
- GenAI serving: streaming, KV-cache, prompt caching, model routing, token budgeting
- Cost modeling: inference cost per prediction, GPU utilization, cost per user action
- Interview angle: "Your recommendation model has p99 latency of 500ms but the requirement is 100ms — how do you reduce it?"

**Dependencies:** SD-0.1, Phase 1 templates.

---

### SD-1.7 — Evaluation & Experimentation

**Task:** Fill in `docs/ml-system-design/framework/evaluation-and-experimentation.md`.

**Content requirements:**
- Offline evaluation: hold-out set, cross-validation, temporal split (critical for time-series/sequential data)
- Online evaluation: A/B testing, interleaving experiments, multi-armed bandits
- A/B testing fundamentals: hypothesis, sample size, statistical significance, practical significance
- Experiment pitfalls: novelty effects, network effects, long-term vs. short-term impact, p-hacking
- Interleaving: faster signal than A/B for ranking systems, Team-Draft Interleaving
- Ramp-up strategy: 1% → 5% → 25% → 100% with monitoring at each stage
- Guardrail checks during experiments: latency, error rates, safety metrics
- GenAI evaluation: human evaluation, LLM-as-judge, automated metrics (faithfulness, relevance)
- Experiment platforms: how companies build internal experiment platforms (Uber, Netflix, Airbnb)
- Interview angle: "You launched a new ranking model and engagement increased 5% but revenue dropped 2% — what do you do?"

**Dependencies:** SD-0.1, Phase 1 templates.

---

### SD-1.8 — Monitoring & Iteration

**Task:** Fill in `docs/ml-system-design/framework/monitoring-and-iteration.md`.

**Content requirements:**
- Why ML models degrade: data drift, concept drift, feature drift, label drift
- Data drift detection: statistical tests (KS test, PSI), distribution monitoring
- Performance monitoring: tracking offline metrics over time, online metric dashboards
- Alerting: when to alert, threshold-based vs. anomaly-based, pager fatigue
- Feedback loops: explicit (thumbs up/down) and implicit (clicks, skips, dwell time)
- Retraining strategies: scheduled retraining, triggered retraining, online learning
- Model debugging: error analysis, slice-based evaluation, failure mode investigation
- Logging for ML: what to log (predictions, features, labels, latency), log schema design
- GenAI monitoring: hallucination detection in production, prompt injection monitoring, cost tracking
- Continuous improvement: the ML flywheel — monitor → analyze → retrain → deploy → monitor
- Interview angle: "Your fraud detection model's precision dropped from 95% to 85% over two months — how do you diagnose and fix this?"

**Dependencies:** SD-0.1, Phase 1 templates.

---

## Phase SD-2 — Recommendation Systems Domain (7 pages)

> **Goal:** Deep-dive into recommendation systems — the most asked ML system design topic. Model case studies after real production systems at Netflix, Spotify, YouTube, TikTok, Meta, and LinkedIn.

### SD-2.1 — Collaborative Filtering at Scale

**Task:** Fill in `docs/ml-system-design/recommendation-systems/collaborative-filtering-at-scale.md`.

**Content requirements:**
- Problem: "Design a movie/show recommendation system" (Netflix-style)
- Matrix factorization: ALS, SVD++, factorization machines
- Neural collaborative filtering: GMF + MLP fusion
- Scaling: implicit feedback (views, clicks, dwell time) > explicit ratings
- Handling sparsity: 99.9%+ of user-item pairs unobserved
- Real companies: Netflix (two-stage: candidate generation + ranking), Spotify (collaborative + content signals)
- Mermaid architecture diagram
- Trade-offs: exploration vs. exploitation, popularity bias
- Evaluation: offline (recall@k, NDCG) + online (engagement, retention)
- 30-minute walkthrough outline

**Dependencies:** SD-1 (framework pages for reference).

---

### SD-2.2 — Content-Based Recommendations

**Task:** Fill in `docs/ml-system-design/recommendation-systems/content-based-recommendations.md`.

**Content requirements:**
- Problem: "Design a video recommendation system" (YouTube/TikTok-style)
- Content understanding: video embeddings, audio features, text metadata, visual features
- User modeling: watch history embeddings, interest profiles, engagement patterns
- Combining content + collaborative signals
- Short-form video recommendations (TikTok): exploration-heavy, fast feedback loops
- Long-form recommendations (YouTube): session-based, watch-time optimization
- Multi-modal content features: video, audio, thumbnail, title, comments
- Cold start for new content: content-only features when no engagement data exists
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-2.3 — Two-Tower Models

**Task:** Fill in `docs/ml-system-design/recommendation-systems/two-tower-models.md`.

**Content requirements:**
- Architecture: user tower + item tower → dot product → approximate nearest neighbor
- Why two-tower: decouple user and item computation, enable offline item embedding
- Training: in-batch negatives, hard negative mining, temperature-scaled softmax
- Serving: pre-compute item embeddings, ANN index (FAISS, ScaNN), real-time user embedding
- Multi-task two-tower: predict multiple objectives (click, like, share, purchase)
- Google's approach: Deep Retrieval, TDM (Tree-based Deep Model)
- Meta's approach: embedding-based retrieval for Facebook
- Comparison: two-tower vs. cross-network (why retrieval uses two-tower but ranking uses cross-network)
- Mermaid architecture diagram
- Interview angle: "Why can't you use cross-attention in the retrieval stage?"

**Dependencies:** SD-1.

---

### SD-2.4 — Multi-Objective Ranking

**Task:** Fill in `docs/ml-system-design/recommendation-systems/multi-objective-ranking.md`.

**Content requirements:**
- Problem: balancing clicks, likes, shares, comments, purchases, watch time — all at once
- Multi-task learning: shared-bottom, MMoE (Multi-gate Mixture-of-Experts), PLE (Progressive Layered Extraction)
- Scalarization: weighted sum of objectives, Pareto optimization
- Business rules integration: boosting/demoting based on non-ML criteria (diversity, freshness, monetization)
- Calibration: ensuring predicted scores are calibrated across objectives
- Real systems: YouTube multi-objective ranking, LinkedIn feed ranking
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-2.5 — Sequential Recommendations

**Task:** Fill in `docs/ml-system-design/recommendation-systems/sequential-recommendations.md`.

**Content requirements:**
- Problem: "Recommend the next item based on a user's session history"
- Session-based models: GRU4Rec, SASRec (self-attention), BERT4Rec
- Transformer-based sequential models: treating user history as a "sentence"
- Long-term vs. short-term interests: combining user profile with session context
- Real-time feature updates: processing user actions within a session
- E-commerce sessions: product view → add to cart → purchase sequence
- Music/podcast queuing: Spotify's "what to play next"
- Mermaid architecture diagram
- Interview angle: "How would you capture both long-term preferences and in-session intent?"

**Dependencies:** SD-1.

---

### SD-2.6 — Cold Start Strategies

**Task:** Fill in `docs/ml-system-design/recommendation-systems/cold-start-strategies.md`.

**Content requirements:**
- New user cold start: onboarding surveys, demographic-based, popular items, contextual (time, location, device)
- New item cold start: content-based features, explore/exploit strategies, editorial curation
- Bandit approaches: Thompson sampling, Upper Confidence Bound for cold-start exploration
- Transfer learning for cold start: leveraging behavior from other platforms/products
- Meta-learning: learning to quickly adapt to new users (MAML-style)
- Cold start at scale: how Airbnb handles new listings, how Spotify handles new podcasts
- Mermaid diagram showing cold-start decision flow
- Interview angle: "Your e-commerce platform launches in a new country — how do you handle cold start for all users?"

**Dependencies:** SD-1.

---

### SD-2.7 — Feed Ranking

**Task:** Fill in `docs/ml-system-design/recommendation-systems/feed-ranking.md`.

**Content requirements:**
- Problem: "Design the ranking system for a social media feed" (Meta News Feed, LinkedIn, Twitter/X)
- Multi-stage pipeline: candidate sourcing → first-pass ranking → second-pass ranking → blending → insertion (ads, recommendations)
- Candidate sourcing: friend-of-friend content, group content, page content, trending, creators
- Ranking signals: post features, author features, viewer features, context features
- Integrity integration: filtering harmful content before ranking
- Diversity injection: avoiding filter bubbles, content type diversity, author diversity
- Real-time vs. cached ranking: trade-offs at billions of daily feed loads
- Meta's approach: meaningful social interactions, reducing clickbait
- LinkedIn's approach: creator-side optimization, professional relevance
- Mermaid architecture diagram
- Interview angle: "Design a feed ranking system that balances engagement, creator equity, and content diversity"

**Dependencies:** SD-1.

---

### SD-2.8 — Recommendation Systems Index Page

**Task:** Write `docs/ml-system-design/recommendation-systems/index.md`.

**Content:**
- Why recommendations are the most common system design question
- Multi-stage architecture overview (all recommender systems share: retrieval → ranking → re-ranking → post-processing)
- Mermaid diagram of the standard recommender pipeline
- Which case study to start with based on the specific interview question
- Links to all subsection pages

**Dependencies:** SD-2.1–SD-2.7 complete.

---

## Phase SD-3 — Search & Ranking Domain (6 pages)

> **Goal:** Cover search and ranking systems in depth — the second most common ML system design domain.

### SD-3.1 — Semantic Search

**Task:** Fill in `docs/ml-system-design/search-and-ranking/semantic-search.md`.

**Content requirements:**
- Problem: "Design a semantic search system for an e-commerce platform"
- Dense retrieval: bi-encoder models (BERT, sentence transformers), embedding-based search
- Training: contrastive learning, hard negative mining, in-batch negatives
- Indexing: ANN algorithms (HNSW, IVF, PQ), FAISS, ScaNN, vector databases
- Query-document asymmetry: query encoder vs. document encoder
- Scaling: sharding embedding indices, distributed search, caching
- Evaluation: recall@k, MRR, human relevance judgments
- Mermaid architecture diagram
- Interview angle: "Traditional keyword search misses relevant results — design a semantic search system to improve recall"

**Dependencies:** SD-1.

---

### SD-3.2 — Learning to Rank

**Task:** Fill in `docs/ml-system-design/search-and-ranking/learning-to-rank.md`.

**Content requirements:**
- Three approaches: pointwise (classification/regression), pairwise (RankNet, LambdaRank), listwise (ListNet, LambdaMART)
- LambdaMART: the industry workhorse — gradient boosted trees for ranking
- Deep ranking: neural LTR, BERT-based re-rankers, cross-encoders
- Feature engineering for ranking: query features, document features, query-document interaction features
- Position bias: inverse propensity weighting, unbiased LTR
- Click models: cascade model, examination hypothesis, position-based model
- Real companies: how Google, Bing, Airbnb train ranking models
- Mermaid architecture diagram
- Interview angle: "Your search engine gets 1M queries/day — design a learning-to-rank system"

**Dependencies:** SD-1.

---

### SD-3.3 — Query Understanding

**Task:** Fill in `docs/ml-system-design/search-and-ranking/query-understanding.md`.

**Content requirements:**
- Intent classification: navigational, informational, transactional queries
- Query expansion: synonym injection, related terms, acronym expansion
- Query rewriting: spell correction, normalization, LLM-powered rewriting
- Named entity recognition in queries: product names, brands, locations
- Query segmentation: "new york pizza" → "new york" + "pizza"
- Faceted search: extracting structured attributes from unstructured queries
- Personalized query understanding: same query, different intent based on user history
- LLM-powered query understanding: using LLMs for zero-shot intent classification and query expansion
- Mermaid pipeline diagram
- Interview angle: "User searches 'apple' — how do you determine if they want the fruit, the company, or Apple TV?"

**Dependencies:** SD-1.

---

### SD-3.4 — Hybrid Search

**Task:** Fill in `docs/ml-system-design/search-and-ranking/hybrid-search.md`.

**Content requirements:**
- Why hybrid: BM25 (keyword) is great for exact match, dense retrieval is great for semantic similarity — neither alone is sufficient
- Fusion strategies: reciprocal rank fusion (RRF), weighted combination, learned fusion
- Architecture: parallel retrieval (BM25 + dense) → merge → re-rank
- Sparse+dense: SPLADE, ColBERT — models that bridge sparse and dense
- When keyword search wins: rare terms, exact matches, code search
- When semantic search wins: paraphrases, conceptual queries, cross-lingual
- Index management: maintaining both keyword and vector indices
- Mermaid architecture diagram
- Interview angle: "Design a search system for a documentation site — when would keyword search outperform semantic search?"

**Dependencies:** SD-1.

---

### SD-3.5 — Search Relevance Evaluation

**Task:** Fill in `docs/ml-system-design/search-and-ranking/search-relevance-evaluation.md`.

**Content requirements:**
- Offline metrics: NDCG, MAP, MRR, precision@k, recall@k — when to use each
- Graded relevance: binary (relevant/not) vs. graded (perfect, excellent, good, fair, bad)
- Human evaluation: rater guidelines, inter-rater reliability, quality control
- Online metrics: click-through rate, reformulation rate, pogo-sticking, session success rate
- Side-by-side evaluation: showing two result lists, collecting human preferences
- Interleaving experiments: Team-Draft Interleaving for faster online evaluation
- LLM-as-judge for relevance: automated evaluation of search results using LLMs
- Evaluation at scale: sampling strategies, high-traffic vs. tail queries
- Interview angle: "How do you measure whether a search ranking change actually improved the user experience?"

**Dependencies:** SD-1.

---

### SD-3.6 — Autocomplete & Suggestions

**Task:** Fill in `docs/ml-system-design/search-and-ranking/autocomplete-and-suggestions.md`.

**Content requirements:**
- Problem: "Design an autocomplete/typeahead system for a search engine"
- Architecture: trie-based prefix matching → ML-ranked suggestions
- Data: query logs, trending queries, user-specific history
- Ranking suggestions: popularity, personalization, freshness, trending boost
- Latency: must respond in <50ms — caching, pre-computation, serving architecture
- Filtering: removing offensive/sensitive suggestions, zero-result queries
- Personalization: recent queries, user segment, location
- Mobile vs. desktop: different UI constraints, different number of suggestions
- LLM-powered suggestions: using language models for more creative query suggestions
- Mermaid architecture diagram
- Interview angle: "Design an autocomplete system for Google Search — how do you handle 5 billion queries/day?"

**Dependencies:** SD-1.

---

### SD-3.7 — Search & Ranking Index Page

**Task:** Write `docs/ml-system-design/search-and-ranking/index.md`.

**Dependencies:** SD-3.1–SD-3.6 complete.

---

## Phase SD-4 — Ads & Monetization Domain (5 pages)

> **Goal:** Cover computational advertising — a major ML employer and frequent system design topic.

### SD-4.1 — Click-Through Rate Prediction

**Task:** Fill in `docs/ml-system-design/ads-and-monetization/click-through-rate-prediction.md`.

**Content requirements:**
- Problem: "Design a system to predict whether a user will click on an ad"
- Feature engineering: user features, ad features, context features (time, device, page), historical CTR
- Model evolution: logistic regression → gradient boosted trees → deep models (Wide&Deep, DeepFM, DCN)
- Deep CTR models: factorization machines, attention-based models, feature interaction networks
- Calibration: ensuring predicted CTR matches actual CTR — Platt scaling, isotonic regression
- Training: massive scale (billions of examples/day), online learning, negative downsampling
- Serving: <10ms latency, millions of QPS, feature retrieval at serving time
- Real companies: Google (FTRL, Wide&Deep), Meta (DLRM), Alibaba (DIN, DIEN)
- Mermaid architecture diagram
- Interview angle: "You have 10 billion training examples per day — how do you train and update your CTR model?"

**Dependencies:** SD-1.

---

### SD-4.2 — Conversion Prediction

**Task:** Fill in `docs/ml-system-design/ads-and-monetization/conversion-prediction.md`.

**Content requirements:**
- Problem: "Predict whether an ad click will lead to a purchase/signup/install"
- Delayed feedback: conversions can happen hours or days after click — training label design
- Multi-touch attribution: which ad touchpoint gets credit for the conversion?
- Conversion rate prediction: extreme class imbalance (0.1-1% conversion rates)
- Loss functions: calibrated cross-entropy, focal loss for imbalanced data
- Feature engineering: post-click features, session features, advertiser features
- Uplift modeling: measuring incremental effect of showing the ad
- Privacy challenges: cross-site tracking restrictions, privacy sandbox, aggregated reporting
- Mermaid architecture diagram
- Interview angle: "A conversion can happen 7 days after a click — how do you handle this in training?"

**Dependencies:** SD-1.

---

### SD-4.3 — Bid Optimization

**Task:** Fill in `docs/ml-system-design/ads-and-monetization/bid-optimization.md`.

**Content requirements:**
- Problem: "Design an automated bidding system for an ad platform"
- Real-time bidding (RTB): the 100ms bid request-response cycle
- Bid shading: winning at the lowest possible price in first-price auctions
- Budget pacing: spending budget evenly throughout the day/campaign
- Bid strategies: target CPA, target ROAS, maximize conversions
- Reinforcement learning for bidding: modeling bidding as a sequential decision problem
- Competition modeling: estimating other bidders' behavior
- Mermaid architecture diagram
- Interview angle: "An advertiser wants to spend $10K/day — design a system that paces their budget while maximizing conversions"

**Dependencies:** SD-1.

---

### SD-4.4 — Ad Auction Design

**Task:** Fill in `docs/ml-system-design/ads-and-monetization/ad-auction-design.md`.

**Content requirements:**
- Problem: "Design the ad auction mechanism for a search engine or social media platform"
- Generalized Second-Price (GSP) auction: how Google search ads originally worked
- Vickrey-Clarke-Groves (VCG): incentive-compatible auction design
- First-price auctions: the industry shift, bid shading as a response
- Ad rank: bid × quality score — what goes into quality score
- Reserve pricing: minimum bid floors
- Multi-slot auctions: allocating multiple ad positions
- Ads and organic content interleaving: how many ads, where to place them
- Mermaid diagram of auction flow
- Interview angle: "Why did the industry shift from GSP to first-price auctions? What are the implications?"

**Dependencies:** SD-1.

---

### SD-4.5 — Ad Relevance & Quality

**Task:** Fill in `docs/ml-system-design/ads-and-monetization/ad-relevance-and-quality.md`.

**Content requirements:**
- Problem: "Design a system to ensure ads are relevant and high-quality"
- Ad quality scoring: landing page quality, ad creative quality, historical performance
- Ad-query relevance: semantic matching between query and ad text
- User experience balance: ad load, frequency capping, negative feedback signals
- Creative quality: detecting misleading ads, clickbait, policy violations
- Advertiser quality: account reputation, payment history, policy compliance
- ML for policy enforcement: automated ad review, violation detection
- Impact on auction: quality score affects ad rank and cost-per-click
- Mermaid architecture diagram
- Interview angle: "How do you balance ad revenue with user experience?"

**Dependencies:** SD-1.

---

### SD-4.6 — Ads & Monetization Index Page

**Task:** Write `docs/ml-system-design/ads-and-monetization/index.md`.

**Dependencies:** SD-4.1–SD-4.5 complete.

---

## Phase SD-5 — Trust & Safety Domain (5 pages)

> **Goal:** Cover trust, safety, and integrity systems — increasingly important as AI generates more content.

### SD-5.1 — Fraud Detection Deep Dive

**Task:** Fill in `docs/ml-system-design/trust-and-safety/fraud-detection-deep-dive.md`.

**Content requirements:**
- Problem: "Design a real-time fraud detection system for a payments platform" (Stripe, PayPal style)
- Feature engineering: transaction features, user history, device fingerprinting, network features
- Real-time scoring: sub-100ms decision latency, streaming features
- Graph-based fraud: detecting fraud rings using graph neural networks, social network analysis
- Adaptive adversaries: fraudsters adapt to detection — model refresh cadence, adversarial robustness
- Imbalanced data: 99.9%+ legitimate transactions, handling extreme class imbalance
- Rules + ML: combining expert rules with ML models, rule mining from model decisions
- Cost-sensitive learning: different costs for false positives (blocking legitimate users) vs false negatives (missed fraud)
- Mermaid architecture diagram
- Interview angle: "Stripe processes 10M transactions/day — design the ML system to detect fraud in real time"

**Dependencies:** SD-1.

---

### SD-5.2 — Account Integrity

**Task:** Fill in `docs/ml-system-design/trust-and-safety/account-integrity.md`.

**Content requirements:**
- Problem: "Design a system to detect fake accounts, bots, and coordinated inauthentic behavior"
- Bot detection: behavioral signals (typing speed, mouse movements, session patterns), CAPTCHAs
- Fake account detection: registration signals, network analysis, content analysis
- Coordinated behavior: detecting organized campaigns, influence operations
- Account takeover detection: unusual login patterns, device changes, behavioral changes
- Graph-based detection: community detection, anomaly detection in social graphs
- ML + manual review pipeline: automated scoring → human review queue → action
- Adversarial arms race: attackers evolve faster than models — continuous adaptation strategies
- Mermaid architecture diagram
- Interview angle: "Design a system to detect coordinated inauthentic behavior on a social media platform"

**Dependencies:** SD-1.

---

### SD-5.3 — Content Moderation at Scale

**Task:** Fill in `docs/ml-system-design/trust-and-safety/content-moderation-at-scale.md`.

**Content requirements:**
- Problem: "Design a content moderation system for a platform with 1B+ daily posts" (Meta, YouTube style)
- Multi-modal moderation: text, images, video, audio — each with different ML approaches
- Policy enforcement: translating human-language policies into ML objectives
- Severity and urgency: prioritizing high-severity content (CSAM, terrorism, self-harm)
- Proactive vs. reactive: detecting violations before reports vs. responding to user reports
- Multi-language: moderation across 100+ languages, low-resource language challenges
- LLM-powered moderation: using LLMs for nuanced policy interpretation, context-dependent decisions
- Human-in-the-loop: escalation to human reviewers, reviewer well-being, quality assurance
- Appeals and fairness: false positive rates, bias in moderation, appeal workflows
- Scale: processing billions of pieces of content per day, latency requirements
- Mermaid architecture diagram
- Interview angle: "Design a content moderation system that handles text, images, and video across 50 languages"

**Dependencies:** SD-1.

---

### SD-5.4 — Spam & Abuse Detection

**Task:** Fill in `docs/ml-system-design/trust-and-safety/spam-and-abuse-detection.md`.

**Content requirements:**
- Problem: "Design a system to detect and prevent spam and abuse across a platform"
- Email spam: classic features (header analysis, content, sender reputation), modern deep learning approaches
- Review fraud: detecting fake reviews on e-commerce platforms (Amazon, Yelp)
- Comment spam: social media, forums, blog comments
- Messaging abuse: detecting harassment, scams, phishing in messaging platforms
- Feature engineering: content features, behavioral features, network features, temporal features
- Real-time vs. batch: catching spam immediately vs. retrospective cleanup
- Feedback loops: user reports as training signal, active learning
- Mermaid architecture diagram
- Interview angle: "Design a system to detect fake product reviews on an e-commerce platform"

**Dependencies:** SD-1.

---

### SD-5.5 — Risk Scoring

**Task:** Fill in `docs/ml-system-design/trust-and-safety/risk-scoring.md`.

**Content requirements:**
- Problem: "Design a risk scoring system for credit, insurance, or trust assessment"
- Credit risk scoring: FICO-like models, alternative data, regulatory requirements (Fair Lending)
- Insurance underwriting: risk factors, pricing models, adverse selection
- Trust scores: platform trust scores for marketplace participants (Airbnb Superhost, eBay seller ratings)
- Fairness and bias: regulatory requirements, protected attributes, disparate impact analysis
- Explainability: regulatory need for interpretable models (ECOA, GDPR right to explanation)
- Model governance: model validation, challenger models, documentation requirements
- Mermaid architecture diagram
- Interview angle: "Design a credit scoring system — how do you balance predictive power with fairness and regulatory requirements?"

**Dependencies:** SD-1.

---

### SD-5.6 — Trust & Safety Index Page

**Task:** Write `docs/ml-system-design/trust-and-safety/index.md`.

**Dependencies:** SD-5.1–SD-5.5 complete.

---

## Phase SD-6 — NLP Systems Domain (5 pages)

> **Goal:** Cover production NLP systems beyond what LLMs handle natively.

### SD-6.1 — Entity Extraction at Scale

**Task:** Fill in `docs/ml-system-design/nlp-systems/entity-extraction-at-scale.md`.

**Content requirements:**
- Problem: "Design a system to extract structured entities from unstructured text at scale" (knowledge graph construction, product attribute extraction)
- NER approaches: sequence labeling (BiLSTM-CRF), span-based, LLM-based extraction
- Knowledge graph construction: entity extraction → relation extraction → graph population
- Product catalog enrichment: extracting attributes from product titles/descriptions (Amazon, eBay)
- Scale: billions of documents, incremental processing, quality monitoring
- LLM-powered extraction: prompt-based, few-shot, fine-tuned — when each is appropriate
- Evaluation: entity-level F1, slot filling accuracy, human evaluation for novel entities
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-6.2 — Sentiment Analysis Systems

**Task:** Fill in `docs/ml-system-design/nlp-systems/sentiment-analysis-systems.md`.

**Content requirements:**
- Problem: "Design a system to analyze customer sentiment from reviews, support tickets, and social media"
- Aspect-based sentiment: not just "positive/negative" but sentiment per aspect (food quality: positive, service: negative)
- Multi-channel: reviews, social media, support tickets, survey responses — different text styles
- Real-time brand monitoring: streaming sentiment from social media
- Aggregation and trends: sentiment dashboards, alerting on sentiment shifts
- LLM vs. fine-tuned classifier: when to use each for sentiment
- Multi-language sentiment: challenges, cross-lingual transfer
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-6.3 — Text Classification Pipelines

**Task:** Fill in `docs/ml-system-design/nlp-systems/text-classification-pipelines.md`.

**Content requirements:**
- Problem: "Design a system to automatically categorize support tickets/emails/documents"
- Hierarchical classification: top-level category → sub-category → specific issue
- Intent detection: classifying user intent in conversational systems
- Multi-label classification: a document can belong to multiple categories
- Active learning: prioritizing uncertain examples for human labeling
- Label taxonomy design: too many categories → poor accuracy, too few → not useful
- Production considerations: model versioning, handling new categories, drift detection
- LLM-powered classification: zero-shot, few-shot — when does it beat fine-tuned models?
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-6.4 — Machine Translation

**Task:** Fill in `docs/ml-system-design/nlp-systems/machine-translation.md`.

**Content requirements:**
- Problem: "Design a machine translation system for a global platform" (Google Translate, Airbnb listing translation)
- Encoder-decoder architecture: attention-based, transformer-based
- Multilingual models: many-to-many translation with a single model (mBART, NLLB)
- Quality estimation: predicting translation quality without reference translations
- Domain adaptation: fine-tuning for specific domains (legal, medical, e-commerce)
- Low-resource languages: transfer learning, back-translation, data augmentation
- Post-editing: human-in-the-loop for high-stakes translations
- Evaluation: BLEU, COMET, human evaluation, error categorization (MQM)
- LLM vs. dedicated MT: GPT-4 as a translator — when is it competitive?
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-6.5 — Summarization Systems

**Task:** Fill in `docs/ml-system-design/nlp-systems/summarization-systems.md`.

**Content requirements:**
- Problem: "Design a system to summarize meetings/documents/articles"
- Extractive vs. abstractive summarization
- Meeting summarization: ASR → diarization → summarization pipeline
- Document summarization: long documents (exceed context window), hierarchical summarization
- Multi-document summarization: synthesizing information across multiple sources
- Evaluation: ROUGE, BERTScore, faithfulness metrics, human evaluation
- Hallucination in summarization: detecting and preventing fabricated information
- LLM-based summarization: prompt engineering, fine-tuning, map-reduce for long documents
- Real companies: Zoom meeting summaries, Slack channel summaries, email digest
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-6.6 — NLP Systems Index Page

**Task:** Write `docs/ml-system-design/nlp-systems/index.md`.

**Dependencies:** SD-6.1–SD-6.5 complete.

---

## Phase SD-7 — Computer Vision Domain (5 pages)

> **Goal:** Cover production computer vision systems across industries.

### SD-7.1 — Image Classification at Scale

**Task:** Fill in `docs/ml-system-design/computer-vision/image-classification-at-scale.md`.

**Content requirements:**
- Problem: "Design an image classification system for product categorization" (e-commerce) or "Design a medical image classification system" (healthcare)
- Model selection: CNNs (ResNet, EfficientNet) vs. Vision Transformers (ViT, DINOv2)
- Transfer learning: ImageNet pre-training, domain-specific fine-tuning
- Data augmentation: standard augmentations, AutoAugment, CutMix, MixUp
- Multi-label classification: one image, multiple tags
- Scale: classifying millions of images per day, batch vs. real-time
- Active learning: efficient labeling with human-in-the-loop
- Domain-specific: medical imaging (FDA regulations, data privacy), retail (product photography variation)
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-7.2 — Object Detection Systems

**Task:** Fill in `docs/ml-system-design/computer-vision/object-detection-systems.md`.

**Content requirements:**
- Problem: "Design an object detection system for autonomous driving" or "Design a defect detection system for manufacturing"
- Model architectures: YOLO family, DETR (transformer-based), Faster R-CNN
- Real-time detection: latency requirements, edge deployment, model optimization
- 3D object detection: LiDAR + camera fusion, point cloud processing
- Small object detection: multi-scale features, high-resolution processing
- Domain-specific: autonomous driving (safety-critical), retail analytics (people counting), manufacturing (defect detection)
- Evaluation: mAP, precision-recall at different IoU thresholds
- Edge deployment: TensorRT, ONNX Runtime, model pruning/quantization
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-7.3 — Image Search & Similarity

**Task:** Fill in `docs/ml-system-design/computer-vision/image-search-and-similarity.md`.

**Content requirements:**
- Problem: "Design a visual search system" (Google Lens, Pinterest visual search, Amazon "search by image")
- Visual embeddings: CLIP, DINOv2, fine-tuned image encoders
- Near-duplicate detection: perceptual hashing, embedding similarity, use cases (copyright, dedup)
- Product visual search: "find this product from a photo" — cross-domain retrieval
- Similarity learning: contrastive learning, triplet loss, metric learning
- ANN indexing for images: FAISS, ScaNN, Pinecone for visual embeddings
- Serving: embedding computation at query time, cached vs. on-the-fly
- Mermaid architecture diagram
- Interview angle: "Design Google Lens — a user takes a photo and wants to find where to buy the product"

**Dependencies:** SD-1.

---

### SD-7.4 — OCR & Document Processing

**Task:** Fill in `docs/ml-system-design/computer-vision/ocr-and-document-processing.md`.

**Content requirements:**
- Problem: "Design a system to process receipts/invoices/forms and extract structured data"
- OCR pipeline: text detection → text recognition → post-processing
- Modern OCR: PaddleOCR, Tesseract, cloud APIs (Google Vision, AWS Textract)
- Layout analysis: understanding document structure (tables, headers, paragraphs)
- Key-value extraction: form field recognition, template-based vs. template-free
- Table extraction: detecting and parsing tables from documents
- VLM-based approach: using vision-language models to directly understand documents (no OCR step)
- ID verification: extracting data from identity documents, fraud detection
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-7.5 — Video Analysis Pipelines

**Task:** Fill in `docs/ml-system-design/computer-vision/video-analysis-pipelines.md`.

**Content requirements:**
- Problem: "Design a video analysis system for content moderation" or "Design a video analytics system for retail stores"
- Frame sampling: processing every frame vs. key frames vs. adaptive sampling
- Action recognition: temporal modeling, 3D CNNs, video transformers (TimeSFormer, ViViT)
- Video object tracking: multi-object tracking (MOT), re-identification
- Compute optimization: edge processing, selective frame analysis, cascaded classifiers
- Video moderation: detecting policy violations in user-uploaded video content
- Retail analytics: customer tracking, heat maps, queue detection
- Privacy considerations: face blurring, differential privacy, data retention
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-7.6 — Computer Vision Index Page

**Task:** Write `docs/ml-system-design/computer-vision/index.md`.

**Dependencies:** SD-7.1–SD-7.5 complete.

---

## Phase SD-8 — Forecasting & Planning Domain (5 pages)

> **Goal:** Cover time-series and planning systems — critical for logistics, e-commerce, and ride-sharing.

### SD-8.1 — Demand Forecasting

**Task:** Fill in `docs/ml-system-design/forecasting-and-planning/demand-forecasting.md`.

**Content requirements:**
- Problem: "Design a demand forecasting system for a grocery chain / ride-sharing platform / e-commerce marketplace"
- Model types: ARIMA/ETS (classical), gradient boosted trees (LightGBM), deep learning (DeepAR, N-BEATS, Temporal Fusion Transformer)
- Hierarchical forecasting: national → regional → store → SKU level
- Feature engineering: calendar features, weather, promotions, holidays, events
- Intermittent demand: slow-moving items with many zeros (Croston's method)
- Probabilistic forecasting: prediction intervals, quantile regression, conformal prediction
- Real companies: Amazon (supply chain), Uber/Lyft (ride demand), DoorDash (order volume)
- Evaluation: MAPE, SMAPE, RMSE, weighted quantile loss
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-8.2 — Supply Chain Optimization

**Task:** Fill in `docs/ml-system-design/forecasting-and-planning/supply-chain-optimization.md`.

**Content requirements:**
- Problem: "Design an ML system for inventory management and supply chain optimization"
- Inventory optimization: safety stock, reorder point, EOQ with ML-predicted demand
- Warehouse allocation: which products to stock in which warehouse
- Routing optimization: last-mile delivery, vehicle routing problem (VRP)
- Lead time prediction: predicting supplier delivery times
- Multi-echelon inventory: factory → distribution center → store → customer
- Demand sensing: using real-time signals to update forecasts
- ML + operations research: combining ML predictions with optimization solvers
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-8.3 — ETA Prediction

**Task:** Fill in `docs/ml-system-design/forecasting-and-planning/eta-prediction.md`.

**Content requirements:**
- Problem: "Design an ETA prediction system for a ride-sharing / food delivery platform" (Uber, DoorDash)
- Components: route ETA + preparation time (for food) + pickup wait time
- Feature engineering: route features, traffic features (real-time + historical), weather, time-of-day, driver features
- Real-time updates: re-estimating ETA as the trip progresses
- Decomposition: ETA = navigation time + extra time (stops, traffic, delays)
- Graph neural networks: road network as a graph, traffic propagation
- Multi-modal: driving, walking, cycling, public transit
- Evaluation: mean absolute error, percentile errors, user-perceived accuracy
- Uber's approach: DeepETA, transactional features, post-trip learning
- DoorDash's approach: dasher ETA, merchant prep time, multi-leg delivery
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-8.4 — Dynamic Pricing

**Task:** Fill in `docs/ml-system-design/forecasting-and-planning/dynamic-pricing.md`.

**Content requirements:**
- Problem: "Design a dynamic pricing system for a ride-sharing / e-commerce / hospitality platform"
- Surge pricing: supply-demand imbalance → price adjustment (Uber, Lyft)
- Revenue management: airline yield management, hotel pricing — ML approach
- Price elasticity: estimating how demand changes with price, causal inference challenges
- A/B testing prices: ethical considerations, regulatory constraints
- Competitive pricing: monitoring and reacting to competitor prices
- Personalized pricing: legal and ethical considerations, price discrimination
- Reinforcement learning for pricing: modeling as a sequential decision problem
- Mermaid architecture diagram
- Interview angle: "Design a surge pricing system — how do you determine the right multiplier?"

**Dependencies:** SD-1.

---

### SD-8.5 — Capacity Planning

**Task:** Fill in `docs/ml-system-design/forecasting-and-planning/capacity-planning.md`.

**Content requirements:**
- Problem: "Design an ML system for staffing / infrastructure / fleet capacity planning"
- Workforce scheduling: call center staffing, warehouse staffing, driver incentives
- Infrastructure capacity: predicting compute/storage needs, auto-scaling decisions
- Fleet management: vehicle positioning, rebalancing, maintenance scheduling
- Simulation-based planning: Monte Carlo simulation, scenario analysis
- Optimization under uncertainty: robust optimization, stochastic programming
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-8.6 — Forecasting & Planning Index Page

**Task:** Write `docs/ml-system-design/forecasting-and-planning/index.md`.

**Dependencies:** SD-8.1–SD-8.5 complete.

---

## Phase SD-9 — Marketplace & Matching Domain (4 pages)

> **Goal:** Cover two-sided marketplace ML — essential for companies like Uber, Airbnb, LinkedIn, DoorDash.

### SD-9.1 — Two-Sided Marketplace Matching

**Task:** Fill in `docs/ml-system-design/marketplace-and-matching/two-sided-marketplace-matching.md`.

**Content requirements:**
- Problem: "Design the matching system for a ride-sharing platform" (Uber/Lyft driver-rider matching) or "Design the matching system for Airbnb" (guest-listing matching)
- Matching as optimization: bipartite matching, Hungarian algorithm, online matching
- ML components: predicting match quality, ETAs, cancellation probability
- Real-time matching: processing thousands of match requests per second
- Supply-demand balancing: surge pricing, driver repositioning, supply incentives
- Multi-objective: minimize wait time, maximize driver utilization, maximize ride quality
- Network effects: more riders → more drivers → better experience → more riders
- Mermaid architecture diagram
- Interview angle: "Design Uber's driver-rider matching system for a city with 50K drivers and 200K daily rides"

**Dependencies:** SD-1.

---

### SD-9.2 — Job Matching Systems

**Task:** Fill in `docs/ml-system-design/marketplace-and-matching/job-matching-systems.md`.

**Content requirements:**
- Problem: "Design a job recommendation/matching system" (LinkedIn, Indeed)
- Two-sided matching: candidate preferences + employer preferences
- Resume understanding: extracting skills, experience, education from resumes
- Job posting understanding: extracting requirements, seniority, compensation signals
- Semantic matching: matching skills to requirements beyond keyword overlap
- Sequence modeling: career trajectory prediction, job change prediction
- Ranking: relevance, likelihood of application, likelihood of hire
- Bias and fairness: gender bias, age bias, name bias — detection and mitigation
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-9.3 — Dating & Social Matching

**Task:** Fill in `docs/ml-system-design/marketplace-and-matching/dating-and-social-matching.md`.

**Content requirements:**
- Problem: "Design a matching algorithm for a dating app" (Tinder, Hinge, Bumble)
- Preference learning: implicit preferences from swipe behavior
- Attractiveness modeling: desirability scores, reciprocal interest prediction
- Two-sided preferences: both sides must match, unlike one-sided recommendations
- Exploration vs. exploitation: showing diverse profiles vs. high-match-probability profiles
- Fairness: preventing "popularity hoarding," ensuring all users get visibility
- ELO-like systems: rating users, match quality optimization
- Engagement metrics: match rate, conversation rate, meeting rate
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-9.4 — Marketplace Pricing & Incentives

**Task:** Fill in `docs/ml-system-design/marketplace-and-matching/marketplace-pricing-and-incentives.md`.

**Content requirements:**
- Problem: "Design the incentive/pricing system for a two-sided marketplace"
- Dynamic commission: marketplace take rate optimization
- Supply-side incentives: driver bonuses (Uber), host incentives (Airbnb), seller promotions (eBay)
- Demand-side incentives: coupons, promo codes, first-time user offers
- Causal inference for incentives: did the incentive actually change behavior?
- Budget optimization: allocating limited incentive budget for maximum impact
- Churn prediction: identifying users at risk of leaving, targeted retention
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-9.5 — Marketplace & Matching Index Page

**Task:** Write `docs/ml-system-design/marketplace-and-matching/index.md`.

**Dependencies:** SD-9.1–SD-9.4 complete.

---

## Phase SD-10 — Health & Science Domain (3 pages)

> **Goal:** Cover ML in healthcare and scientific applications — a specialized but important domain.

### SD-10.1 — Clinical Prediction Systems

**Task:** Fill in `docs/ml-system-design/health-and-science/clinical-prediction-systems.md`.

**Content requirements:**
- Problem: "Design a patient risk prediction system for a hospital" (sepsis, readmission, deterioration)
- Data: EHR data, clinical notes, lab results, vital signs, medications
- Temporal modeling: patient trajectories, time-series of clinical events
- Clinical NLP: extracting information from clinical notes, medical entity recognition
- Explainability: SHAP, attention visualization — clinicians need to understand predictions
- Regulatory: FDA clearance for clinical decision support, class of device
- Fairness: performance across demographic groups, dataset bias
- Deployment: EHR integration (FHIR), alert fatigue, clinician workflow
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-10.2 — Drug Discovery ML

**Task:** Fill in `docs/ml-system-design/health-and-science/drug-discovery-ml.md`.

**Content requirements:**
- Problem: "Design an ML system to accelerate drug discovery"
- Molecular representation: SMILES, molecular graphs, 3D structures
- Property prediction: predicting drug properties (solubility, toxicity, binding affinity)
- Molecular generation: generating novel molecules with desired properties (VAEs, GANs, diffusion)
- AlphaFold impact: protein structure prediction, protein-ligand docking
- Virtual screening: ranking candidate molecules against a target
- Multi-objective optimization: balancing efficacy, safety, synthesizability
- Data challenges: small datasets, noisy labels, distribution shifts between assays
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-10.3 — Medical Imaging Systems

**Task:** Fill in `docs/ml-system-design/health-and-science/medical-imaging-systems.md`.

**Content requirements:**
- Problem: "Design an ML system for automated radiology/pathology analysis"
- Modalities: X-ray, CT, MRI, histopathology slides — each with different characteristics
- Architectures: pre-trained CNNs, vision transformers, 3D convolutions for volumetric data
- Data challenges: small labeled datasets, annotation cost (requires expert radiologists), class imbalance
- Regulatory pathway: FDA 510(k) clearance, clinical validation, post-market surveillance
- Human-AI collaboration: AI-assisted reading, second reader, triage
- Performance metrics: sensitivity, specificity, AUC-ROC, comparison against expert performance
- Deployment: PACS integration, on-premise vs. cloud, latency requirements
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-10.4 — Health & Science Index Page

**Task:** Write `docs/ml-system-design/health-and-science/index.md`.

**Dependencies:** SD-10.1–SD-10.3 complete.

---

## Phase SD-11 — GenAI Production Systems (8 pages)

> **Goal:** Additional GenAI system design case studies covering patterns not in the existing GenAI deep-dive plan. These focus on the infrastructure and platform side of GenAI.

### SD-11.1 — LLM Evaluation Pipeline

**Task:** Fill in `docs/ml-system-design/genai-production-systems/llm-evaluation-pipeline.md`.

**Content requirements:**
- Problem: "Design an evaluation pipeline for an LLM-powered product"
- Eval-driven development: write evals before changing prompts/models
- Eval types: unit evals (single turn), integration evals (multi-turn), regression evals (before/after)
- Automated evaluation: LLM-as-judge, rubric-based scoring, reference-based metrics
- Human evaluation: side-by-side comparison, Likert scales, annotation platforms
- CI/CD integration: running evals on every PR, blocking deployment on regression
- Eval datasets: golden datasets, synthetic adversarial examples, production sample evaluation
- Cost vs. quality of evaluation: cheap fast evals vs. expensive thorough evals
- Tools: Braintrust, Evalica, custom eval harnesses
- Mermaid architecture diagram
- Interview angle: "How do you ensure that a prompt change doesn't regress quality?"

**Dependencies:** SD-1.

---

### SD-11.2 — Fine-Tuning Platform

**Task:** Fill in `docs/ml-system-design/genai-production-systems/fine-tuning-platform.md`.

**Content requirements:**
- Problem: "Design a self-serve fine-tuning platform for internal teams"
- Data pipeline: data collection → validation → formatting → upload
- Training infrastructure: GPU scheduling, distributed training, hyperparameter search
- Evaluation: automated evaluation during and after training, comparison with base model
- Model registry: versioning fine-tuned models, lineage tracking (base model + data + config)
- Serving: deploying fine-tuned models, A/B testing against base model
- Cost management: GPU cost tracking, training budget limits per team
- Multi-tenancy: data isolation, model isolation, access control
- Mermaid architecture diagram
- Interview angle: "Design a platform that lets product teams fine-tune LLMs without ML expertise"

**Dependencies:** SD-1.

---

### SD-11.3 — Guardrail System

**Task:** Fill in `docs/ml-system-design/genai-production-systems/guardrail-system.md`.

**Content requirements:**
- Problem: "Design a guardrail system for LLM applications"
- Input guardrails: prompt injection detection, PII detection, off-topic detection, jailbreak detection
- Output guardrails: hallucination detection, toxicity filtering, PII leakage prevention, policy compliance
- Architecture: pre-processing → LLM → post-processing, with fail-fast on input
- Latency budget: guardrails add latency — how to minimize impact
- Classifier-based: fast, lightweight classifiers for each guardrail category
- LLM-based: using a smaller LLM to evaluate the larger LLM's output
- Rule-based: regex patterns, blocklists, format validation
- Async vs. sync guardrails: blocking (must pass before showing response) vs. async (flag for review)
- Tools: NeMo Guardrails, Guardrails AI, custom implementations
- Mermaid architecture diagram
- Interview angle: "Design a system to prevent prompt injection attacks across all LLM features at your company"

**Dependencies:** SD-1.

---

### SD-11.4 — Multi-Agent Orchestration System

**Task:** Fill in `docs/ml-system-design/genai-production-systems/multi-agent-orchestration-system.md`.

**Content requirements:**
- Problem: "Design a platform for orchestrating multi-agent AI systems in production"
- Agent patterns: single agent, supervisor-agent, hierarchical agents, parallel agents
- Orchestration: routing tasks to agents, handling agent failures, timeout management
- Memory: short-term (conversation), working (current task state), long-term (persistent facts)
- Tool integration: MCP protocol, API connectors, database access, sandboxed code execution
- Handoffs: agent-to-agent handoffs, context transfer, A2A protocol
- Observability: tracing multi-agent interactions, cost attribution per agent, debugging failures
- Safety: budget limits, human-in-the-loop checkpoints, rollback capabilities
- Scale: concurrent agent sessions, stateful session management, load balancing
- Mermaid architecture diagram
- Interview angle: "Design a customer service platform where AI agents handle inquiries, escalate to specialized agents, and involve humans when needed"

**Dependencies:** SD-1.

---

### SD-11.5 — Semantic Data Pipeline

**Task:** Fill in `docs/ml-system-design/genai-production-systems/semantic-data-pipeline.md`.

**Content requirements:**
- Problem: "Design an LLM-powered data processing pipeline for extracting, classifying, and enriching data at scale"
- Use cases: contract analysis, resume parsing, product attribute extraction, support ticket classification
- Architecture: document intake → chunking → LLM extraction → validation → structured output → storage
- Batch processing: processing millions of documents cost-effectively
- Quality assurance: confidence scores, validation rules, human review for low-confidence extractions
- Schema evolution: handling new fields, changing requirements without reprocessing
- Cost optimization: batching API calls, using smaller models for simple tasks, caching
- Comparison with traditional NLP: when LLM extraction beats rule-based/NER approaches
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-11.6 — Conversational AI Platform

**Task:** Fill in `docs/ml-system-design/genai-production-systems/conversational-ai-platform.md`.

**Content requirements:**
- Problem: "Design a conversational AI platform for customer service"
- Multi-turn dialog: context management, conversation history, topic tracking
- Intent routing: classifying user intent, routing to appropriate handler
- Persona management: consistent tone, brand voice, personality across conversations
- Knowledge grounding: RAG integration for factual responses, knowledge base management
- Function calling: booking, refund, account changes — structured actions within conversation
- Escalation: detecting when to hand off to a human agent, seamless transition
- Multi-channel: web chat, mobile, voice, email — consistent experience across channels
- Evaluation: task completion rate, customer satisfaction, containment rate, average handle time
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-11.7 — AI-Powered Search Rewrite

**Task:** Fill in `docs/ml-system-design/genai-production-systems/ai-powered-search-rewrite.md`.

**Content requirements:**
- Problem: "Design a system that uses LLMs to improve search query understanding and result presentation"
- Query rewriting: expanding queries, fixing typos, interpreting natural language into structured search
- Result summarization: generating a summary answer from top search results (Google AI Overview style)
- Follow-up questions: suggesting related queries based on results
- Integration with existing search: LLM as a layer on top of existing search infrastructure
- Latency: LLM adds latency — when to show LLM-enhanced results vs. traditional results
- Evaluation: search relevance improvement, user engagement with AI-generated summaries
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-11.8 — Personalized AI Assistant

**Task:** Fill in `docs/ml-system-design/genai-production-systems/personalized-ai-assistant.md`.

**Content requirements:**
- Problem: "Design a personalized AI assistant that learns from user behavior and preferences"
- User modeling: explicit preferences, implicit behavior, interaction history
- Long-term memory: storing and retrieving user-specific context across sessions
- Personalized generation: adapting tone, detail level, and content to user preferences
- Privacy: what to remember vs. what to forget, user control over stored data
- Context management: balancing personalization context with task context within token limits
- Multi-device: consistent experience across devices, synced memory
- Evaluation: user satisfaction, personalization accuracy, retention
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-11.9 — GenAI Production Systems Index Page

**Task:** Write `docs/ml-system-design/genai-production-systems/index.md`.

**Dependencies:** SD-11.1–SD-11.8 complete.

---

## Phase SD-12 — Infrastructure Deep Dives (12 pages)

> **Goal:** Cover the cross-cutting ML infrastructure concerns that appear in every system design — the "how do you actually build this in production" layer.

### SD-12.1 — Feature Platforms

**Task:** Fill in `docs/ml-system-design/infrastructure/feature-platforms.md`.

**Content requirements:**
- Why feature platforms exist: solve training-serving skew, enable feature reuse, standardize computation
- Architecture: offline store (data warehouse) + online store (low-latency KV store) + feature computation (batch + streaming)
- Feature computation: batch transforms (Spark), streaming transforms (Flink/Kafka Streams), on-demand transforms
- Feature registry: metadata, lineage, ownership, documentation
- Open-source: Feast, Hopsworks, Feathr
- Managed: Tecton, SageMaker Feature Store, Vertex AI Feature Store
- Company examples: Uber (Palette), Airbnb (Zipline), Spotify (Jukebox)
- Scaling: billions of feature values served at sub-10ms latency
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.2 — Experiment Platforms

**Task:** Fill in `docs/ml-system-design/infrastructure/experiment-platforms.md`.

**Content requirements:**
- Why build an experiment platform: standardize A/B testing, enable safe model rollouts
- Architecture: experiment configuration → traffic splitting → metric collection → analysis
- Randomization: user-level, session-level, request-level — when to use each
- Interaction detection: detecting conflicting experiments running simultaneously
- Sequential testing: stopping experiments early, always-valid p-values
- Multi-armed bandits: Thompson Sampling, UCB for faster convergence
- Company examples: Netflix (ABacus), Uber (XP), LinkedIn (XLNT)
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.3 — ML Platform Design

**Task:** Fill in `docs/ml-system-design/infrastructure/ml-platform-design.md`.

**Content requirements:**
- Why internal ML platforms: standardize the ML lifecycle, enable non-ML-experts to use ML
- Components: feature store + training infra + model registry + serving infra + monitoring + experimentation
- Company platforms: Uber (Michelangelo), Meta (FBLearner Flow), Google (TFX), Netflix (Metaflow), Airbnb (Bighead)
- Platform abstraction levels: low-level (give me GPUs) vs. high-level (train a model with this config)
- Self-serve ML: enabling product teams to train and deploy models without ML team involvement
- GenAI platforms: how platforms are evolving for LLM workloads (prompt management, eval, fine-tuning)
- Build vs. buy: when to build custom vs. use managed services (SageMaker, Vertex AI, Azure ML)
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.4 — Training Pipelines

**Task:** Fill in `docs/ml-system-design/infrastructure/training-pipelines.md`.

**Content requirements:**
- Orchestration: Airflow, Kubeflow Pipelines, Metaflow, Prefect, Dagster — comparison and when to use each
- Pipeline components: data ingestion → preprocessing → feature computation → training → evaluation → registration
- Reproducibility: pinning data versions, code versions, environment versions
- Distributed training orchestration: launching multi-GPU/multi-node training jobs
- Hyperparameter tuning: grid search, random search, Bayesian optimization (Optuna, Ray Tune)
- Pipeline testing: unit tests for transforms, integration tests for end-to-end, data validation
- Scheduling: periodic retraining, event-triggered retraining
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.5 — Model Management

**Task:** Fill in `docs/ml-system-design/infrastructure/model-management.md`.

**Content requirements:**
- Model registry: MLflow, Weights & Biases, SageMaker Model Registry — what to store (weights, metrics, data version, config)
- Model versioning: semantic versioning for models, linking model to training data and code
- Model lineage: tracking data → features → model → deployment chain
- Model approval workflow: automated checks + human approval for production deployment
- Rollback: instant rollback to previous model version, blue-green deployment
- Multi-model management: managing hundreds of models across an organization
- LLM model management: prompt versions, fine-tuned model versions, base model updates
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.6 — Data Quality Systems

**Task:** Fill in `docs/ml-system-design/infrastructure/data-quality-systems.md`.

**Content requirements:**
- Why data quality for ML: garbage in, garbage out — data quality directly impacts model quality
- Schema validation: data types, nullability, ranges, referential integrity
- Statistical monitoring: distribution drift, feature statistics, anomaly detection
- Freshness monitoring: ensuring data pipelines run on time
- Data validation tools: Great Expectations, Evidently, TFX Data Validation, Deequ
- Data quality metrics: completeness, accuracy, consistency, timeliness
- Alerting and remediation: automated alerts, data quality SLAs, circuit breakers
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.7 — Online-Offline Consistency

**Task:** Fill in `docs/ml-system-design/infrastructure/online-offline-consistency.md`.

**Content requirements:**
- The training-serving skew problem: the #1 production ML bug
- Sources of skew: different code paths (Python training vs. Java serving), feature computation differences, data timing differences
- Detection: comparing online predictions with offline re-scoring, statistical comparison of feature distributions
- Prevention strategies: unified feature computation (feature store), replay testing, shared transformation libraries
- Replay testing: re-running the serving pipeline on logged requests and comparing with training pipeline output
- Time travel: serving features "as of" a historical timestamp for training
- GenAI skew: prompt template mismatches, context window differences, model version drift
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.8 — Embedding Infrastructure

**Task:** Fill in `docs/ml-system-design/infrastructure/embedding-infrastructure.md`.

**Content requirements:**
- Why embedding infrastructure is a thing: embeddings power search, recommendations, RAG, dedup, clustering
- Computation: batch embedding (offline), real-time embedding (query-time), incremental updates
- Storage: vector databases (Pinecone, Qdrant, Weaviate, Milvus), pgvector, FAISS
- Indexing: ANN algorithms (HNSW, IVF-PQ), index building, index updates
- Freshness: how stale can embeddings be? Incremental updates vs. full re-embedding
- Multi-modal embeddings: text + image + video in the same embedding space
- Embedding versioning: what happens when the embedding model changes? Re-indexing strategies
- Scale: billions of embeddings, sharding, replication
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.9 — Real-Time ML Systems

**Task:** Fill in `docs/ml-system-design/infrastructure/real-time-ml-systems.md`.

**Content requirements:**
- Why real-time ML: some predictions need features computed from events that happened seconds ago
- Stream processing: Kafka, Flink, Spark Streaming — when to use each
- Real-time feature computation: windowed aggregations, running statistics, session features
- Online learning: updating model weights as new data arrives (not batch retraining)
- Event-driven ML: model predictions triggered by events rather than API calls
- Exactly-once vs. at-least-once: implications for feature computation
- Latency-throughput trade-off: faster features vs. more expensive infrastructure
- Company examples: Uber (real-time pricing), DoorDash (real-time ETA), Twitter (real-time trending)
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.10 — GPU Infrastructure

**Task:** Fill in `docs/ml-system-design/infrastructure/gpu-infrastructure.md`.

**Content requirements:**
- GPU cluster management: SLURM, Kubernetes, Ray — orchestrating GPU workloads
- Multi-tenancy: sharing GPU clusters across teams, fair scheduling, priority queues
- Cost management: spot/preemptible instances, reserved instances, on-demand — cost optimization
- GPU monitoring: utilization tracking, memory profiling, performance debugging
- Hardware selection: A100 vs. H100 vs. H200 vs. B200 — when to upgrade
- Cloud vs. on-prem: total cost of ownership, GPU availability, data sovereignty
- Inference GPU management: right-sizing instances, auto-scaling based on load
- Multi-cloud: distributing GPU workloads across providers for availability
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.11 — Privacy & Compliance

**Task:** Fill in `docs/ml-system-design/infrastructure/privacy-and-compliance.md`.

**Content requirements:**
- GDPR for ML: right to deletion (model unlearning), right to explanation, data processing agreements
- Differential privacy: DP-SGD, privacy budgets, noise mechanisms for training data privacy
- Federated learning: training across distributed data without centralizing (cross-device, cross-silo)
- PII handling: detection, redaction, anonymization, pseudonymization in ML pipelines
- Model auditing: bias audits, fairness testing, compliance documentation
- Data retention: how long to keep training data, model inputs, predictions
- ML-specific regulations: EU AI Act, NIST AI RMF, industry-specific (healthcare, finance)
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.12 — Edge & On-Device ML

**Task:** Fill in `docs/ml-system-design/infrastructure/edge-and-on-device-ml.md`.

**Content requirements:**
- Why edge ML: latency (no network round-trip), privacy (data stays on device), offline capability
- Model compression: quantization (INT8, INT4), pruning, distillation, architecture search
- Deployment formats: TFLite, Core ML, ONNX Runtime, GGUF
- On-device training: federated learning, personalization on device
- Hardware: mobile GPUs/NPUs, edge TPUs, Apple Neural Engine, Qualcomm AI Engine
- Model updates: OTA model delivery, A/B testing on device
- Apple Intelligence: on-device LLMs, Private Cloud Compute architecture
- Power and memory constraints: battery impact, memory limits on mobile devices
- Mermaid architecture diagram

**Dependencies:** SD-1.

---

### SD-12.13 — Infrastructure Index Page

**Task:** Write `docs/ml-system-design/infrastructure/index.md`.

**Dependencies:** SD-12.1–SD-12.12 complete.

---

## Phase SD-13 — Company Architecture Deep Dives (8 pages)

> **Goal:** "How Company X Does ML" — deep dives into the ML architecture and engineering culture at top companies. Unlike the existing company guides (which focus on interview process), these focus on technical architecture.

### SD-13.1 — Netflix

**Task:** Fill in `docs/ml-system-design/company-architectures/netflix.md`.

**Content requirements:**
- Recommendation engine: personalization at every touchpoint (home feed, search, title art, trailers)
- A/B testing culture: everything is an experiment, interleaving for ranking
- Algorithmic title art: personalized thumbnails
- Content analytics: predicting show success, content investment decisions
- ML infrastructure: Metaflow, large-scale feature engineering, real-time personalization
- Key papers and blog posts (with summaries)

**Dependencies:** SD-1.

---

### SD-13.2 — Uber

**Task:** Fill in `docs/ml-system-design/company-architectures/uber.md`.

**Content requirements:**
- Michelangelo: Uber's ML platform — end-to-end lifecycle
- Marketplace ML: dynamic pricing, driver-rider matching, supply forecasting
- ETA prediction: DeepETA, real-time route optimization
- Safety: crash detection, account fraud, driver vetting
- Real-time feature computation: Uber's feature store and streaming infrastructure
- Key papers and blog posts

**Dependencies:** SD-1.

---

### SD-13.3 — Airbnb

**Task:** Fill in `docs/ml-system-design/company-architectures/airbnb.md`.

**Content requirements:**
- Search ranking: listing ranking, personalized search, location relevance
- Pricing: Smart Pricing, dynamic pricing for hosts
- Trust & Safety: fraud detection, risk scoring, identity verification
- Bighead: Airbnb's ML platform
- Experience quality prediction: predicting guest satisfaction
- Key papers and blog posts

**Dependencies:** SD-1.

---

### SD-13.4 — Spotify

**Task:** Fill in `docs/ml-system-design/company-architectures/spotify.md`.

**Content requirements:**
- Discover Weekly: collaborative filtering + content analysis
- Podcast recommendations: from music to spoken word — different signals
- Audio analysis: music genre classification, beat detection, audio features
- Personalized playlists: Daily Mix, Release Radar, On Repeat
- Creator tools: ML for artists and podcast creators
- Key papers and blog posts

**Dependencies:** SD-1.

---

### SD-13.5 — DoorDash

**Task:** Fill in `docs/ml-system-design/company-architectures/doordash.md`.

**Content requirements:**
- ETA prediction: delivery time estimation across multiple legs
- Search ranking: restaurant and menu item ranking
- Fraud detection: payment fraud, promotion abuse, dasher fraud
- Logistics optimization: delivery batching, dasher assignment, route optimization
- Demand forecasting: predicting order volume for staffing and supply
- Key papers and blog posts

**Dependencies:** SD-1.

---

### SD-13.6 — LinkedIn

**Task:** Fill in `docs/ml-system-design/company-architectures/linkedin.md`.

**Content requirements:**
- Feed ranking: professional content ranking, meaningful engagement optimization
- People You May Know: graph-based recommendations, connection prediction
- Job recommendations: two-sided marketplace matching
- InMail optimization: predicting response probability, personalizing outreach
- AI at scale: serving 900M+ members, real-time personalization
- Key papers and blog posts

**Dependencies:** SD-1.

---

### SD-13.7 — Pinterest

**Task:** Fill in `docs/ml-system-design/company-architectures/pinterest.md`.

**Content requirements:**
- Visual search: Shop the Look, Lens visual search
- Homefeed ranking: interest-based feed personalization
- Pin recommendations: content-based + collaborative
- Ads: advertising ML, conversion prediction
- Shopping: product recognition, visual similarity
- Key papers and blog posts

**Dependencies:** SD-1.

---

### SD-13.8 — Stripe

**Task:** Fill in `docs/ml-system-design/company-architectures/stripe.md`.

**Content requirements:**
- Radar: fraud detection ML system
- Adaptive acceptance: optimizing payment acceptance rates
- ML infrastructure: real-time feature computation, model serving at payments scale
- Revenue optimization: intelligent routing, retry logic
- Risk scoring: seller and buyer risk assessment
- Key papers and blog posts

**Dependencies:** SD-1.

---

### SD-13.9 — Company Architectures Index Page

**Task:** Write `docs/ml-system-design/company-architectures/index.md`.

**Content:**
- Why study company architectures: interview prep + real-world engineering understanding
- Comparison table: company × primary ML domains × key innovations
- Links to all company pages

**Dependencies:** SD-13.1–SD-13.8 complete.

---

## Phase SD-14 — Mock Interview Walkthroughs (6 pages)

> **Goal:** Timed, step-by-step walkthrough scripts that simulate a real system design interview. These are the most interview-actionable pages on the site.

### SD-14.1 — 30-Min: Recommendation System

**Task:** Fill in `docs/ml-system-design/mock-interviews/30-min-recommendation.md`.

**Content requirements:**
- Scenario: "Design a movie recommendation system for a streaming platform"
- Minute-by-minute script: 0-3 (clarify), 3-8 (metrics), 8-15 (data + features), 15-22 (model), 22-27 (serving), 27-30 (evaluation)
- Sample candidate response at each step (good vs. average)
- Interviewer follow-up questions with suggested responses
- Common mistakes to avoid
- Scoring rubric: what makes this a "strong hire" vs. "hire" vs. "no hire"

**Dependencies:** SD-2 (recommendation domain).

---

### SD-14.2 — 30-Min: Fraud Detection

**Task:** Fill in `docs/ml-system-design/mock-interviews/30-min-fraud-detection.md`.

**Content:** Same structure as SD-14.1 but for "Design a real-time fraud detection system for a payments platform."

**Dependencies:** SD-5 (trust & safety domain).

---

### SD-14.3 — 45-Min: Search Ranking

**Task:** Fill in `docs/ml-system-design/mock-interviews/45-min-search-ranking.md`.

**Content:** Same structure but 45-minute format for "Design a search ranking system for an e-commerce platform." More depth at each step.

**Dependencies:** SD-3 (search domain).

---

### SD-14.4 — 45-Min: RAG System

**Task:** Fill in `docs/ml-system-design/mock-interviews/45-min-rag-system.md`.

**Content:** "Design a RAG-based knowledge assistant for an enterprise with 10M documents."

**Dependencies:** SD-11 (GenAI production systems).

---

### SD-14.5 — 30-Min: Feed Ranking

**Task:** Fill in `docs/ml-system-design/mock-interviews/30-min-feed-ranking.md`.

**Content:** "Design a social media feed ranking system."

**Dependencies:** SD-2 (recommendation domain).

---

### SD-14.6 — 45-Min: AI Agent Platform

**Task:** Fill in `docs/ml-system-design/mock-interviews/45-min-ai-agent.md`.

**Content:** "Design an AI agent platform for customer service automation."

**Dependencies:** SD-11 (GenAI production systems).

---

### SD-14.7 — Mock Interviews Index Page

**Task:** Write `docs/ml-system-design/mock-interviews/index.md`.

**Content:**
- How to use these walkthroughs: practice with a timer, record yourself, compare against the scripts
- 30-min vs. 45-min format: when companies use which
- General tips for ML system design interviews
- Links to all mock interviews

**Dependencies:** SD-14.1–SD-14.6 complete.

---

## Dependency Graph

```
SD-0 (Section Restructure & Nav)
  ├── SD-0.1 Placeholder files ────── depends on Phase 0 (0.1, 0.3)
  └── SD-0.2 Landing page ─────────── depends on SD-0.1

SD-1 (Framework — 8 pages)
  ├── SD-1.0 Framework index ──────── depends on SD-0.1
  └── SD-1.1–SD-1.8 ───────────────── depends on SD-0.1 + Phase 1 (templates)
                                       Parallelizable with each other

SD-2 (Recommendations — 7+1 pages) ── depends on SD-1
  ├── SD-2.1–SD-2.7 ───────────────── parallelizable
  └── SD-2.8 (Index) ──────────────── depends on SD-2.1–SD-2.7

SD-3 (Search & Ranking — 6+1 pages) ─ depends on SD-1
  ├── SD-3.1–SD-3.6 ───────────────── parallelizable
  └── SD-3.7 (Index) ──────────────── depends on SD-3.1–SD-3.6

SD-4 (Ads — 5+1 pages) ──────────── depends on SD-1
  ├── SD-4.1–SD-4.5 ───────────────── parallelizable
  └── SD-4.6 (Index) ──────────────── depends on SD-4.1–SD-4.5

SD-5 (Trust & Safety — 5+1 pages) ── depends on SD-1
  ├── SD-5.1–SD-5.5 ───────────────── parallelizable
  └── SD-5.6 (Index) ──────────────── depends on SD-5.1–SD-5.5

SD-6 (NLP Systems — 5+1 pages) ───── depends on SD-1
  ├── SD-6.1–SD-6.5 ───────────────── parallelizable
  └── SD-6.6 (Index) ──────────────── depends on SD-6.1–SD-6.5

SD-7 (Computer Vision — 5+1 pages) ─ depends on SD-1
  ├── SD-7.1–SD-7.5 ───────────────── parallelizable
  └── SD-7.6 (Index) ──────────────── depends on SD-7.1–SD-7.5

SD-8 (Forecasting — 5+1 pages) ───── depends on SD-1
  ├── SD-8.1–SD-8.5 ───────────────── parallelizable
  └── SD-8.6 (Index) ──────────────── depends on SD-8.1–SD-8.5

SD-9 (Marketplace — 4+1 pages) ───── depends on SD-1
  ├── SD-9.1–SD-9.4 ───────────────── parallelizable
  └── SD-9.5 (Index) ──────────────── depends on SD-9.1–SD-9.4

SD-10 (Health & Science — 3+1 pages) ── depends on SD-1
  ├── SD-10.1–SD-10.3 ─────────────── parallelizable
  └── SD-10.4 (Index) ─────────────── depends on SD-10.1–SD-10.3

SD-11 (GenAI Production — 8+1 pages) ── depends on SD-1
  ├── SD-11.1–SD-11.8 ─────────────── parallelizable
  └── SD-11.9 (Index) ─────────────── depends on SD-11.1–SD-11.8

SD-12 (Infrastructure — 12+1 pages) ── depends on SD-1
  ├── SD-12.1–SD-12.12 ────────────── parallelizable
  └── SD-12.13 (Index) ────────────── depends on SD-12.1–SD-12.12

SD-13 (Company Architectures — 8+1 pages) ── depends on SD-1
  ├── SD-13.1–SD-13.8 ─────────────── parallelizable
  └── SD-13.9 (Index) ─────────────── depends on SD-13.1–SD-13.8

SD-14 (Mock Interviews — 6+1 pages) ── depends on relevant domain phases
  ├── SD-14.1 (Recs) ──────────────── depends on SD-2
  ├── SD-14.2 (Fraud) ─────────────── depends on SD-5
  ├── SD-14.3 (Search) ────────────── depends on SD-3
  ├── SD-14.4 (RAG) ───────────────── depends on SD-11
  ├── SD-14.5 (Feed) ──────────────── depends on SD-2
  ├── SD-14.6 (Agent) ─────────────── depends on SD-11
  └── SD-14.7 (Index) ─────────────── depends on SD-14.1–SD-14.6

All domain phases (SD-2 through SD-13) are parallelizable with each other.
SD-14 must come after its dependent domain phases.
```

---

## Estimated Scope

| Phase | Sub-phases | New Pages | Parallelizable |
|---|---|---|---|
| SD-0 — Section Restructure | 2 | Config + 1 landing page | No (sequential) |
| SD-1 — Framework (Expanded) | 9 | 9 | Yes (within phase) |
| SD-2 — Recommendation Systems | 8 | 8 | Yes |
| SD-3 — Search & Ranking | 7 | 7 | Yes |
| SD-4 — Ads & Monetization | 6 | 6 | Yes |
| SD-5 — Trust & Safety | 6 | 6 | Yes |
| SD-6 — NLP Systems | 6 | 6 | Yes |
| SD-7 — Computer Vision | 6 | 6 | Yes |
| SD-8 — Forecasting & Planning | 6 | 6 | Yes |
| SD-9 — Marketplace & Matching | 5 | 5 | Yes |
| SD-10 — Health & Science | 4 | 4 | Yes |
| SD-11 — GenAI Production Systems | 9 | 9 | Yes |
| SD-12 — Infrastructure | 13 | 13 | Yes |
| SD-13 — Company Architectures | 9 | 9 | Yes |
| SD-14 — Mock Interviews | 7 | 7 | After domain phases |
| **Total** | **103** | **~102 new pages** | |

Combined with existing system design content (~22 pages from initial + GenAI plans) and other sections (~230 pages), the full site reaches **350+ pages**.

---

## Recommended Implementation Order

For maximum interview prep value, implement in this order:

1. **SD-0 + SD-1 (Foundation + Framework)** — every case study references the framework
2. **SD-2 (Recommendations)** — most common system design question
3. **SD-3 (Search & Ranking)** — second most common
4. **SD-5 (Trust & Safety)** — third most common, relevant to all companies
5. **SD-14 (Mock Interviews)** — immediately actionable for interview prep
6. **SD-4 (Ads)** — critical for Google, Meta, Amazon
7. **SD-12 (Infrastructure)** — cross-cutting, relevant to all senior roles
8. **SD-11 (GenAI Production)** — increasingly common in 2025+ interviews
9. **SD-8 (Forecasting)** — essential for Uber, DoorDash, Airbnb, Amazon
10. **SD-9 (Marketplace)** — essential for two-sided marketplace companies
11. **SD-13 (Company Architectures)** — great for company-specific prep
12. **SD-6 (NLP Systems)** — more specialized, still valuable
13. **SD-7 (Computer Vision)** — more specialized, domain-specific
14. **SD-10 (Health & Science)** — niche, valuable for healthcare/biotech roles

---

## Content Guidelines for Case Studies

Every case study page in this plan should follow the system design template (`docs/_templates/system-design-template.md`) and **additionally** include:

1. **"In the Real World" sidebar** — reference specific company blog posts, papers, or talks where this system is described (following the Evidently AI approach of learning from real production systems)
2. **Scale numbers** — concrete numbers (QPS, data volume, latency requirements, team size) to anchor the design in reality
3. **Trade-off discussions** — at least 2 non-obvious trade-offs with analysis of both sides
4. **"What the Interviewer Is Looking For"** — the hidden evaluation criteria for each case study
5. **"30-Minute Walkthrough Outline"** — time allocation guide specific to this problem

---

## Agent Handoff Checklist

When assigning a sub-phase to a coding agent, provide:

1. This document (for ML system design plan context)
2. The main `initial_plan.md` (for overall project context)
3. The specific sub-phase number and description from this document
4. The system design template (`docs/_templates/system-design-template.md`)
5. The concept template (`docs/_templates/concept-template.md`) — for framework pages
6. The contributing guide (`docs/contributing.md`)
7. The `mkdocs.yml` config file
8. Clear instruction: "Output should be a PR with only the files specified in the sub-phase"
9. Reminder: Include Mermaid architecture diagrams for every case study
10. Reminder: Include "In the Real World" references to actual company blog posts and papers
11. Reminder: Include concrete scale numbers and trade-off discussions
12. Reminder: Include a "30-Minute Walkthrough Outline" for every case study
