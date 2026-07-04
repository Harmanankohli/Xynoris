# Cross-Plan Gaps — Robustness & Completeness Implementation Plan

> **Purpose:** A systematic review of all 9 existing plans revealed cross-cutting gaps — topics referenced but never owned, structural inconsistencies, and "glue" content that transforms 463 standalone pages into a cohesive interview-prep platform. This plan closes those gaps.
>
> **Estimated new pages:** ~35 new pages + ~15 enhancement tasks (no new page, modify existing)
> **Task ID prefix:** `XG` (Cross-plan Gaps)
> **Dependencies:** All prior plans (initial, math-foundations, ml-system-design, genai-deep-dive, dsa-patterns, mcp-a2a, content-gaps, genai-company-guides, bigtech-genai-updates) are complete. This plan only adds or enhances; it does not refactor existing pages except where noted.

---

## Conventions (read before starting any task)

- **Templates:** Use the templates in `_templates/` at the repo root (`concept-template.md`, `question-template.md`, `system-design-template.md`, `company-guide-template.md`). Follow `docs/contributing.md`.
- **Page anatomy (concept pages):** TL;DR → Intuition → Deep dive sections with Mermaid diagrams → Code Implementation (runnable Python) → Interview Angle (5–8 real question phrasings) → Common Mistakes → Connections (cross-links) → Knowledge Check (5-question quiz using the existing quiz widget format from `docs/assets/javascripts/quiz.js`).
- **Math:** MathJax via `pymdownx.arithmatex` — use `$$...$$` / `$...$`. `\boldsymbol` is available.
- **Code blocks:** Every fence must declare a language (the linter enforces this — see `scripts/lint_content.py`).
- **Quality gate for every task:** `mkdocs build --strict` passes with zero warnings, and `python scripts/lint_content.py` passes.
- **Nav:** `mkdocs.yml` has exactly 7 top-level tabs (Home, Foundations, Deep Learning, GenAI, ML System Design, Coding, Interview Prep). Do NOT add new tabs — all new sections nest inside existing tabs.
- **Tags:** Add appropriate `tags:` frontmatter to every new page (see existing pages for the taxonomy).
- **Quizzes:** Every new content page MUST include a 5-question quiz widget at the bottom. Use the existing quiz widget format: `<div class="quiz" data-questions='[JSON]'></div>` with single-quoted HTML attribute. Use typographic apostrophes (`'`, Unicode U+2019) inside JSON strings to avoid breaking the single-quoted attribute wrapper.
- **Cross-links:** Every new page must include a "Connections" section linking to 3–5 related pages on the site. Prefer deep links (to specific sections) over top-level index links.

---

## Gap Summary

| # | Gap | Root Cause | Impact |
|---|---|---|---|
| 1 | No company-specific guided study paths | Study plans are time-based (4/8/12-week) and role-based tracks exist but don't sequence specific pages across sections for a target company | Readers must manually stitch content from 7 tabs for "Meta MLE prep" — the #1 use case |
| 2 | No prerequisite/dependency links between pages | Each plan defines inter-phase dependencies but no plan creates reader-facing prerequisite metadata | Readers land on advanced pages (KV-cache, speculative decoding) without context |
| 3 | Graph Neural Networks not covered | Referenced in company guides (Pinterest, LinkedIn, Uber) and system design (social graphs) but no plan owns a GNN page | Gap for social-network and graph-heavy roles |
| 4 | ML experimentation beyond basic A/B testing | `advanced-experimentation.md` and `ab-testing.md` exist but lack depth on multi-armed bandits, interleaving, variance reduction, guardrail metrics | Every system design answer references A/B testing; interviewers probe depth |
| 5 | Data engineering fundamentals for ML | Feature stores and pipelines exist as system design case studies but no foundational page on Spark/Airflow/data quality/data contracts | MLE roles expect this vocabulary |
| 6 | Classical ML depth (boosting internals) | `gradient-boosting.md` exists (257 lines) but doesn't cover XGBoost/LightGBM/CatBoost internals, hyperparameter tuning | Most-asked ML coding topic at many companies |
| 7 | ML fairness for classical ML | `bias-fairness.md` exists but is GenAI-specific; no coverage of disparate impact, calibration across groups, fairness constraints in classical models | Asked at Meta, Google, LinkedIn policy-sensitive roles |
| 8 | Duplicate/overlapping content lacks canonical ownership | Quantization in 3 plans, federated learning in 2, RAG in 2 — no cross-references | Reader finds conflicting depth, no clear "start here" |
| 9 | No glossary | 463 pages spanning 7 domains with no unified terminology reference | Readers encountering unfamiliar terms must search |
| 10 | No "What's New" changelog | Massive content additions with no reader discovery mechanism | New content gets no visibility |
| 11 | No content freshness metadata | GenAI content dates fast; no "last reviewed" signal | Readers can't judge if content is current |
| 12 | No comparison/decision pages | High-value "X vs Y" content missing (RAG vs fine-tuning, PyTorch vs TF, SQL vs NoSQL for ML) | Top interview questions and high SEO value |
| 13 | No accessibility for interactive widgets | Quiz/flashcard widgets lack ARIA labels, keyboard nav, alt text for Mermaid diagrams | Limits audience, poor UX for keyboard-only users |
| 14 | No performance optimization for 463-page site | MathJax/Mermaid loaded globally, quiz JSON inline in HTML attributes | Slow page loads on quiz-heavy pages |

---

## Phase Dependency Graph

```
XG-0 (Placeholders + Nav + Structural Setup)
 ├── XG-1 (Content Gaps — New Pages)                    ← new concept/topic pages
 ├── XG-2 (Guided Study Paths — Company-Specific)       ← sequenced study paths
 ├── XG-3 (Cross-References & Prerequisites)            ← link existing pages together
 ├── XG-4 (Comparison / Decision Pages)                 ← "X vs Y" content
 ├── XG-5 (Content Deduplication & Canonical Ownership) ← resolve overlapping content
 └── XG-6 (Site Infrastructure & Polish)                ← glossary, changelog, a11y, perf
       └── XG-7 (Final QA & Validation)                 ← requires XG-1..XG-6
```

Phases XG-1 through XG-6 are independent of each other and can be executed by separate agents in parallel once XG-0 lands.

---

## Phase XG-0 — Placeholder Files & Navigation

> **Goal:** Create every new file as a placeholder (title + one-line description + `tags:` frontmatter) and wire up `mkdocs.yml` so parallel content agents never touch the nav again.

### XG-0.1 — Create placeholder files

**Task:** Create all files listed below with valid frontmatter, an H1, and a one-sentence description. No content yet.

```
# New concept pages (XG-1)
docs/deep-learning/architectures/graph-neural-networks.md
docs/ml-fundamentals/supervised-learning/gradient-boosting-internals.md
docs/ml-fundamentals/fairness-and-bias.md
docs/ml-system-design/framework/ml-experimentation-deep-dive.md
docs/ml-system-design/infrastructure/data-engineering-for-ml.md

# Company-specific study paths (XG-2)
docs/study-plans/company-specific/index.md
docs/study-plans/company-specific/meta-mle.md
docs/study-plans/company-specific/google-mle.md
docs/study-plans/company-specific/amazon-mle.md
docs/study-plans/company-specific/apple-mle.md
docs/study-plans/company-specific/microsoft-mle.md
docs/study-plans/company-specific/anthropic.md
docs/study-plans/company-specific/openai.md
docs/study-plans/company-specific/startup-generalist.md

# Comparison / decision pages (XG-4)
docs/genai/comparisons/index.md
docs/genai/comparisons/rag-vs-fine-tuning.md
docs/genai/comparisons/open-vs-closed-models.md
docs/genai/comparisons/agents-vs-pipelines.md
docs/ml-fundamentals/comparisons/index.md
docs/ml-fundamentals/comparisons/boosting-vs-deep-learning.md
docs/ml-fundamentals/comparisons/sql-vs-nosql-for-ml.md
docs/ml-fundamentals/comparisons/batch-vs-online-learning.md
docs/ml-system-design/comparisons/index.md
docs/ml-system-design/comparisons/feature-store-comparison.md
docs/ml-system-design/comparisons/serving-frameworks-comparison.md
docs/ml-system-design/comparisons/vector-db-comparison.md

# Site infrastructure (XG-6)
docs/resources/glossary.md
docs/resources/whats-new.md
```

### XG-0.2 — Update `mkdocs.yml` navigation

**Task:** Add all new files to the `mkdocs.yml` nav in the correct locations:

- Company-specific study paths: under the existing `Interview Prep > Study Plans` section, add a `Company-Specific` subsection after `Role-Based Tracks`.
- New concept pages: nest under their respective existing sections (Deep Learning > Architectures, ML Fundamentals > Supervised Learning, etc.).
- Comparison pages: add as a new subsection within GenAI, ML Fundamentals, and ML System Design tabs respectively.
- Glossary and What's New: under `Interview Prep > Resources`.

**Quality gate:** `mkdocs build --strict` passes with zero warnings.

**Dependencies:** XG-0.1.

---

## Phase XG-1 — Content Gaps: New Topic Pages (5 pages)

> **Goal:** Fill genuine content holes — topics referenced across multiple plans and existing pages but never given their own treatment.

### XG-1.1 — Graph Neural Networks

**Task:** Fill in `docs/deep-learning/architectures/graph-neural-networks.md`.

**Content requirements:**
- Why graphs: social networks, molecular structures, knowledge graphs, citation networks — data that isn't grids or sequences
- Message passing framework: aggregate neighbors → update node → readout. Mermaid diagram of one message-passing step
- GCN (Kipf & Welling): spectral motivation simplified, layer-wise propagation rule with math ($H^{(l+1)} = \sigma(\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}H^{(l)}W^{(l)})$)
- GraphSAGE: inductive learning, neighborhood sampling, aggregator functions (mean, LSTM, pool)
- GAT (Graph Attention Networks): attention coefficients over neighbors, multi-head graph attention
- GIN (Graph Isomorphism Network): maximally expressive GNNs, connection to Weisfeiler-Leman test
- Over-smoothing problem: why deep GNNs fail, mitigation strategies (residual connections, jumping knowledge)
- Heterogeneous graphs: different node/edge types, relational GCNs
- Scalability: mini-batch training on large graphs (ClusterGCN, GraphSAINT), graph partitioning
- Applications in ML interviews: Pinterest (PinSage for pin recommendations), Uber (road network ETA), LinkedIn (People You May Know), drug discovery (molecular property prediction)
- Code: implement a simple 2-layer GCN forward pass in PyTorch (no PyG dependency — raw adjacency matrix multiplication)
- Interview angle: "When would you use a GNN instead of treating graph features as tabular?" "How does PinSage scale to billions of nodes?"
- 5-question quiz

**Dependencies:** XG-0.

---

### XG-1.2 — Gradient Boosting Internals (XGBoost / LightGBM / CatBoost)

**Task:** Fill in `docs/ml-fundamentals/supervised-learning/gradient-boosting-internals.md`.

**Context:** `gradient-boosting.md` (257 lines) covers the general concept. This page goes deeper into the three dominant implementations — what makes each different, how to tune them, and what interviewers actually ask.

**Content requirements:**
- XGBoost internals: regularized objective, exact vs. approximate split finding, weighted quantile sketch, sparsity-aware split, column block structure, cache-aware access
- LightGBM differences: histogram-based splitting, Gradient-based One-Side Sampling (GOSS), Exclusive Feature Bundling (EFB), leaf-wise vs. level-wise growth
- CatBoost differences: ordered boosting (prevents target leakage), symmetric trees, native categorical feature handling (target statistics with random permutations)
- Comparison table: XGBoost vs. LightGBM vs. CatBoost on speed, accuracy, categorical handling, GPU support, memory
- Hyperparameter tuning: the 5 knobs that matter most (`learning_rate`, `max_depth`/`num_leaves`, `min_child_weight`/`min_data_in_leaf`, `subsample`, `reg_lambda`), with intuition for each
- When NOT to use boosting: high-dimensional sparse text, images, sequential data, tiny datasets
- Code: side-by-side training snippet in XGBoost, LightGBM, CatBoost on the same dataset (10 lines each)
- Interview angle: "Why does LightGBM train faster than XGBoost?" "Explain how CatBoost handles categorical features without one-hot encoding" "What's the difference between leaf-wise and level-wise tree growth?"
- Cross-links: `gradient-boosting.md`, `bias-variance-tradeoff.md`, `feature-engineering.md`
- 5-question quiz

**Dependencies:** XG-0.

---

### XG-1.3 — ML Fairness & Bias for Classical ML

**Task:** Fill in `docs/ml-fundamentals/fairness-and-bias.md`.

**Context:** `genai/guardrails-safety/bias-fairness.md` covers LLM-specific bias. This page covers fairness in classical ML systems — the version asked in Meta, Google, LinkedIn, and Stripe MLE interviews.

**Content requirements:**
- Why fairness matters in ML systems: lending, hiring, criminal justice, ads targeting — real-world harms and legal requirements
- Fairness definitions (with math): demographic parity ($P(\hat{Y}=1|A=0) = P(\hat{Y}=1|A=1)$), equalized odds, equal opportunity, calibration across groups, individual fairness
- Impossibility theorem: why you can't satisfy all definitions simultaneously (Chouldechova, Kleinberg et al.)
- Bias sources: training data bias, label bias, representation bias, measurement bias, aggregation bias — with concrete examples for each
- Mitigation approaches: pre-processing (resampling, reweighting), in-processing (constrained optimization, adversarial debiasing), post-processing (threshold adjustment per group)
- Measuring fairness: disparity metrics, slice-based evaluation, intersectional analysis
- Fairness in ranking systems: exposure fairness, position bias, two-sided fairness in marketplaces
- Regulatory context: ECOA, EU AI Act high-risk classification, NYC Local Law 144 (automated hiring)
- Interview angle: "Your fraud model has a 2x higher false positive rate for one demographic group. What do you do?" "How would you audit a hiring model for bias?"
- Cross-links: `bias-fairness.md` (GenAI version), `ab-testing.md`, `evaluation-and-experimentation.md`
- 5-question quiz

**Dependencies:** XG-0.

---

### XG-1.4 — ML Experimentation Deep Dive

**Task:** Fill in `docs/ml-system-design/framework/ml-experimentation-deep-dive.md`.

**Context:** `evaluation-and-experimentation.md` and `advanced-experimentation.md` cover A/B testing fundamentals. This page covers the advanced experimentation techniques that interviewers probe for depth on.

**Content requirements:**
- Multi-armed bandits: epsilon-greedy, UCB, Thompson Sampling — when to use bandits vs. fixed-horizon A/B tests. Math for UCB bound
- Interleaving experiments: Team-Draft Interleaving for ranking systems — why Netflix and Spotify prefer this over A/B tests for ranker evaluation. Mermaid diagram of interleaving flow
- Variance reduction: CUPED (Controlled-experiment Using Pre-Experiment Data), stratified sampling, regression adjustment — how to detect smaller effects with the same sample size
- Guardrail metrics: metrics you must NOT degrade (latency, crash rate, revenue) vs. metrics you're trying to improve. Automatic experiment shutdown on guardrail violation
- Network effects / interference: spillover in social networks, switchback experiments (Uber, Lyft), cluster-randomized trials
- Long-term effects: surrogate metrics, holdout groups, long-running experiments vs. proxy metrics
- Experimentation platforms at scale: how Google (Vizier), Meta (PlanOut), Netflix, Microsoft (ExP) run thousands of concurrent experiments
- Mermaid diagram: end-to-end experiment lifecycle (hypothesis → power analysis → randomization → monitoring → decision)
- Interview angle: "How would you measure the long-term impact of a recommendation change?" "Your A/B test shows a statistically significant improvement in clicks but a drop in session time. What do you do?"
- Cross-links: `evaluation-and-experimentation.md`, `advanced-experimentation.md`, `ab-testing.md`, `hypothesis-testing.md`
- 5-question quiz

**Dependencies:** XG-0.

---

### XG-1.5 — Data Engineering Fundamentals for ML

**Task:** Fill in `docs/ml-system-design/infrastructure/data-engineering-for-ml.md`.

**Content requirements:**
- Why MLEs need data engineering: garbage in → garbage out; 80% of ML effort is data
- Batch processing: Spark fundamentals (RDDs → DataFrames → Spark ML), when to use Spark vs. Pandas, partitioning strategies
- Orchestration: Airflow DAGs for ML pipelines — data ingestion → validation → feature computation → training → evaluation → deployment. Mermaid diagram of a typical ML DAG
- Data quality: Great Expectations, Deequ — schema validation, distribution drift detection, data contracts between teams
- Data versioning: DVC, Delta Lake, LakeFS — why you need reproducible datasets for model reproducibility
- Feature engineering at scale: SQL-based vs. Python-based feature pipelines, backfill strategies, point-in-time correctness (preventing label leakage)
- Data formats: Parquet vs. ORC vs. Avro — columnar vs. row-oriented trade-offs for ML workloads
- Real-time data: Kafka → Flink/Spark Streaming → feature store pattern. When real-time features are worth the complexity
- Data catalog & discovery: how teams find and trust datasets (Amundsen, DataHub)
- Interview angle: "How would you build a feature pipeline that serves both training and serving?" "Your model's accuracy dropped — how do you debug whether it's a data issue?"
- Cross-links: `feature-store-design.md`, `data-pipeline-architecture.md`, `real-time-ml-systems.md`
- 5-question quiz

**Dependencies:** XG-0.

---

## Phase XG-2 — Company-Specific Guided Study Paths (9 pages)

> **Goal:** Create actionable, company-specific study paths that sequence existing pages across all 7 tabs into a coherent prep plan. These are the highest-leverage "glue" pages — they transform the site from a reference into a prep tool.

### XG-2.0 — Company-Specific Study Paths Index

**Task:** Fill in `docs/study-plans/company-specific/index.md`.

**Content requirements:**
- Explain how these differ from the time-based plans: time-based plans (4/8/12-week) cover everything broadly; company-specific plans sequence the *most relevant* content for a specific company's interview loop
- Explain how they differ from company guides: company guides describe the interview process, rounds, and culture; study paths tell you *what to study and in what order*
- Comparison table: company × interview rounds (ML coding, system design, GenAI, behavioral, coding) × typical timeline
- "Which path should I use?" decision tree based on target company and timeline
- Links to all company-specific paths

**Dependencies:** XG-0.

---

### XG-2.1 — Meta MLE Study Path

**Task:** Fill in `docs/study-plans/company-specific/meta-mle.md`.

**Content requirements:**
- Target role: Machine Learning Engineer (E4–E6) at Meta
- Interview loop overview: recruiter screen → ML system design → ML coding → behavioral/leadership → coding (DSA)
- **Week-by-week plan (4 weeks, adjustable to 8):**
  - Week 1 — ML fundamentals & coding: link to specific pages in `ml-fundamentals/` (supervised learning, loss functions, regularization, gradient boosting, evaluation metrics) + `coding/dsa-patterns/` (arrays, trees, graphs — Meta's most common DSA patterns) + `coding/ml-from-scratch/` (logistic regression, decision tree, k-means)
  - Week 2 — Deep learning & GenAI: link to specific pages in `deep-learning/` (backpropagation, CNNs, RNNs, transformers) + `genai/` (RAG, fine-tuning, llm-internals) + `coding/genai-from-scratch/` (attention, BPE tokenizer)
  - Week 3 — System design: link to specific pages in `ml-system-design/framework/` (all 8 framework pages) + Meta-relevant case studies (feed ranking, recommendation, ads, integrity/trust-safety) + `ml-system-design/mock-interviews/` (30-min recommendation, 30-min feed ranking)
  - Week 4 — Behavioral + company-specific: link to `behavioral/` pages + `company-guides/meta.md` + `ml-fundamentals/fairness-and-bias.md` (Meta asks fairness questions frequently) + mock practice schedule
- Each week: estimated hours per day, priority order within the week, "skip if short on time" markers
- "Meta-specific interview tips" section: product sense expected, metrics-driven answers, integrity/responsible AI emphasis
- Cross-links: `company-guides/meta.md`, `role-based-tracks.md`

**Dependencies:** XG-0, relevant company guide pages must exist.

---

### XG-2.2 — Google MLE Study Path

**Task:** Fill in `docs/study-plans/company-specific/google-mle.md`.

**Content requirements:**
- Target role: Machine Learning Engineer (L4–L6) at Google
- Interview loop overview: recruiter → phone screen (coding) → onsite (2× coding, 1× ML design, 1× general design, 1× behavioral/Googleyness)
- **Week-by-week plan (4 weeks):**
  - Week 1 — DSA heavy (Google emphasizes coding more than Meta): `coding/dsa-patterns/` — prioritize binary search, graphs, dynamic programming, trees + `math-foundations/` (probability, linear algebra)
  - Week 2 — ML fundamentals + math depth: `ml-fundamentals/` + `math-foundations/` (estimation theory, information theory, Bayesian inference) + `coding/ml-from-scratch/`
  - Week 3 — System design: `ml-system-design/framework/` + Google-relevant case studies (search ranking, ads, YouTube recommendations, spam/abuse detection) + GenAI system design (LLM gateway, RAG)
  - Week 4 — GenAI + behavioral: `genai/llm-internals/`, `genai/inference-optimization/` + `behavioral/` + `company-guides/google.md`
- Google-specific tips: Googleyness matters, coding bar is high, math depth expected, system design should reference Google-scale (billions of users)
- Cross-links: `company-guides/google.md`, `role-based-tracks.md`

**Dependencies:** XG-0.

---

### XG-2.3 — Amazon MLE Study Path

**Task:** Fill in `docs/study-plans/company-specific/amazon-mle.md`.

**Content requirements:**
- Target role: Applied Scientist / MLE (L5–L6) at Amazon
- Interview loop overview: phone screen → onsite (ML depth, ML breadth/coding, system design, 2× behavioral with leadership principles)
- **Week-by-week plan (4 weeks):**
  - Week 1 — ML depth: `ml-fundamentals/` (all supervised + unsupervised learning pages), `deep-learning/` (focus on NLP for Alexa/search), `coding/ml-from-scratch/`
  - Week 2 — System design + data: `ml-system-design/framework/` + Amazon-relevant case studies (recommendation, search ranking, forecasting/demand, fraud detection) + `data-engineering-for-ml.md`
  - Week 3 — GenAI + coding: `genai/` (RAG, agents — Bedrock focus), `coding/dsa-patterns/` (Amazon asks standard LC mediums), `genai/production-patterns/`
  - Week 4 — Leadership Principles + behavioral: `behavioral/` + `company-guides/amazon.md` + practice LP stories for every principle
- Amazon-specific tips: LP stories dominate (prepare 8–10 stories covering all 16 LPs), "raise the bar" mentality, system design should mention cost optimization
- Cross-links: `company-guides/amazon.md`, `role-based-tracks.md`

**Dependencies:** XG-0.

---

### XG-2.4 — Apple MLE Study Path

**Task:** Fill in `docs/study-plans/company-specific/apple-mle.md`.

**Content requirements:**
- Target role: ML Engineer / Applied ML at Apple (ICT3–ICT5)
- Interview loop: recruiter → phone screen → onsite (coding, ML depth, system design, cross-functional)
- **Week-by-week plan (4 weeks):**
  - Week 1 — ML fundamentals + on-device ML: `ml-fundamentals/`, `ml-system-design/infrastructure/edge-and-on-device-ml.md`, `genai/inference-optimization/quantization.md`
  - Week 2 — Deep learning + privacy: `deep-learning/`, `ml-system-design/infrastructure/privacy-and-compliance.md`, `content-gaps/federated-learning.md`
  - Week 3 — System design: `ml-system-design/framework/` + Apple-relevant (on-device personalization, Siri/search, privacy-preserving ML), `coding/dsa-patterns/`
  - Week 4 — GenAI + behavioral: `genai/llm-internals/`, `genai/multimodal/` + `behavioral/` + `company-guides/apple.md`
- Apple-specific tips: privacy-first thinking expected in every answer, on-device vs. cloud trade-off is a recurring theme, secrecy culture affects interview style
- Cross-links: `company-guides/apple.md`, `role-based-tracks.md`

**Dependencies:** XG-0.

---

### XG-2.5 — Microsoft MLE Study Path

**Task:** Fill in `docs/study-plans/company-specific/microsoft-mle.md`.

**Content requirements:**
- Target role: Applied Scientist / ML Engineer at Microsoft (L61–L64)
- Interview loop: recruiter → phone screen → onsite (coding, ML design, "as appropriate" — behavioral with hiring manager)
- **Week-by-week plan (4 weeks):**
  - Week 1 — DSA + ML fundamentals: `coding/dsa-patterns/` (Microsoft asks standard LC), `ml-fundamentals/`
  - Week 2 — GenAI deep (Azure OpenAI focus): `genai/llm-internals/`, `genai/inference-optimization/`, `genai/production-patterns/`, `genai/agents/`
  - Week 3 — System design: `ml-system-design/framework/` + Microsoft-relevant (search/Bing, ads, content moderation, Copilot architecture), `genai/comparisons/rag-vs-fine-tuning.md`
  - Week 4 — Behavioral + company: `behavioral/` + `company-guides/microsoft.md`
- Microsoft-specific tips: "as appropriate" round is make-or-break (hiring manager decision), Azure/cloud vocabulary helps, GenAI questions increasingly dominate
- Cross-links: `company-guides/microsoft.md`, `role-based-tracks.md`

**Dependencies:** XG-0.

---

### XG-2.6 — Anthropic Study Path

**Task:** Fill in `docs/study-plans/company-specific/anthropic.md`.

**Content requirements:**
- Target roles: Research Engineer, Applied ML Engineer, Product Engineer
- Interview loop: recruiter → take-home project → onsite (technical deep dive on project, ML/AI depth, coding, values alignment)
- **Week-by-week plan (4 weeks):**
  - Week 1 — LLM internals deep: `genai/llm-internals/` (all pages), `genai/pretraining/`, `content-gaps/interpretability/` (mechanistic interpretability — Anthropic's core research area)
  - Week 2 — RLHF/alignment + safety: `nlp/fine-tuning/rlhf-dpo.md`, `content-gaps/reasoning-models/`, `genai/guardrails-safety/` (all pages), `genai/synthetic-data/` (Constitutional AI)
  - Week 3 — Coding + system design: `coding/genai-from-scratch/` (all implementations), `ml-system-design/genai-case-studies/`, `coding/dsa-patterns/` (Anthropic asks some DSA)
  - Week 4 — Take-home prep + values: `career/take-home-assignments.md`, `genai/responsible-ai/`, `behavioral/` + `company-guides/anthropic.md`
- Anthropic-specific tips: safety/alignment reasoning expected in every answer, take-home is critical (allocate full time), interpretability knowledge strongly valued, demonstrate genuine interest in AI safety
- Cross-links: `company-guides/anthropic.md`, `role-based-tracks.md`

**Dependencies:** XG-0.

---

### XG-2.7 — OpenAI Study Path

**Task:** Fill in `docs/study-plans/company-specific/openai.md`.

**Content requirements:**
- Target roles: Research Engineer, Member of Technical Staff, Applied AI Engineer
- Interview loop: recruiter → technical screen → onsite (research depth, coding, system design, culture fit)
- **Week-by-week plan (4 weeks):**
  - Week 1 — LLM internals + pre-training: `genai/llm-internals/`, `genai/pretraining/`, `content-gaps/reasoning-models/` (o-series is OpenAI's focus)
  - Week 2 — RLHF pipeline + inference: `nlp/fine-tuning/rlhf-dpo.md`, `genai/inference-optimization/` (all pages), `content-gaps/speculative-decoding/`
  - Week 3 — System design + coding: `ml-system-design/genai-case-studies/`, `coding/genai-from-scratch/`, `coding/dsa-patterns/` (OpenAI asks harder DSA than most AI labs)
  - Week 4 — Multimodal + behavioral: `genai/multimodal/` (all pages), `behavioral/` + `company-guides/openai.md`
- OpenAI-specific tips: research depth expected even for applied roles, ability to discuss recent papers, scaling laws knowledge valued, fast-paced culture — demonstrate urgency and ambition
- Cross-links: `company-guides/openai.md`, `role-based-tracks.md`

**Dependencies:** XG-0.

---

### XG-2.8 — AI Startup Generalist Study Path

**Task:** Fill in `docs/study-plans/company-specific/startup-generalist.md`.

**Content requirements:**
- Target: ML/AI roles at Series A–C startups, AI-native companies (Cursor, Scale AI, Perplexity, Cohere, etc.)
- Interview style: less structured than big tech, more emphasis on projects/portfolio, take-homes common, "build something" rounds
- **Week-by-week plan (3 weeks — startups move faster):**
  - Week 1 — Breadth (startups want generalists): `ml-fundamentals/` (core pages), `genai/` (RAG, agents, production-patterns), `coding/dsa-patterns/` (LC mediums — startups rarely ask hards)
  - Week 2 — Build & ship: `genai/production-patterns/`, `ml-system-design/framework/` (lighter — focus on practical trade-offs, not FAANG-scale), `career/take-home-assignments.md`, `mcp-a2a/` (agent building is a differentiator)
  - Week 3 — Company-specific depth: pick the most relevant GenAI company guide, review `genai/comparisons/` pages, `behavioral/` (startup-flavored — "tell me about a time you shipped something under uncertainty")
- Startup-specific tips: portfolio/GitHub matters more than pedigree, demonstrate you can ship, show breadth across the stack, cost awareness is critical (startups can't afford GPU waste)
- Cross-links: `role-based-tracks.md`, `career/resume-and-portfolio.md`

**Dependencies:** XG-0.

---

## Phase XG-3 — Cross-References & Prerequisites (Enhancement Tasks, No New Pages)

> **Goal:** Add prerequisite metadata and cross-reference links to existing pages, creating a navigable curriculum from standalone articles. This is an enhancement-only phase — no new pages, only modifications to existing ones.

### XG-3.1 — Define prerequisite admonition pattern

**Task:** Create a reusable MkDocs Material admonition pattern for prerequisites and add it to `docs/contributing.md` as a convention.

**Pattern to add:**

```markdown
!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [Attention Mechanisms](../deep-learning/architectures/attention.md)
    - [Transformer Architecture](../deep-learning/architectures/transformers.md)
```

Use the `admonition` extension (already enabled) with a custom `prerequisite` type. Add CSS for the prerequisite admonition to `docs/assets/stylesheets/custom.css` (or the existing custom stylesheet) — use a distinct icon/color (e.g., blue info style).

Update `docs/contributing.md` to document this pattern under a "Cross-References" section.

**Dependencies:** XG-0.

---

### XG-3.2 — Add prerequisites to GenAI Deep Dive pages

**Task:** Add prerequisite admonitions to all pages in `docs/genai/llm-internals/`, `docs/genai/inference-optimization/`, `docs/genai/pretraining/`, and `docs/genai/multimodal/`.

**Prerequisite mapping (verify each page still exists before editing):**

| Page | Prerequisites |
|---|---|
| `llm-internals/kv-cache.md` | `llm-internals/attention-variants.md`, `deep-learning/architectures/transformers.md` |
| `llm-internals/decoding-strategies.md` | `llm-internals/tokenization-deep-dive.md`, `nlp/language-models.md` |
| `llm-internals/context-windows.md` | `llm-internals/positional-encodings.md`, `llm-internals/kv-cache.md` |
| `llm-internals/mixture-of-experts.md` | `deep-learning/architectures/transformers.md` |
| `inference-optimization/quantization.md` | `llm-internals/kv-cache.md`, `deep-learning/training/regularization.md` |
| `inference-optimization/parallelism.md` | `inference-optimization/gpu-memory.md` |
| `inference-optimization/continuous-batching.md` | `llm-internals/kv-cache.md`, `inference-optimization/serving-frameworks.md` |
| `pretraining/training-infrastructure.md` | `inference-optimization/parallelism.md` |
| `multimodal/vision-language-models.md` | `deep-learning/architectures/transformers.md`, `deep-learning/architectures/cnns.md` |
| `multimodal/diffusion-models.md` | `deep-learning/architectures/vaes.md`, `math-foundations/probability/` |

**Instructions:** For each page, add the prerequisite admonition immediately after the frontmatter and H1, before the TL;DR. Only add prerequisites where the page genuinely requires prior reading — do not add prerequisites to introductory/index pages.

**Dependencies:** XG-3.1.

---

### XG-3.3 — Add prerequisites to ML System Design case studies

**Task:** Add prerequisite admonitions to all case study pages in `docs/ml-system-design/` (sub-directories: `recommendations/`, `search-and-ranking/`, `ads-and-monetization/`, `trust-and-safety/`, `genai-case-studies/`, `infrastructure/`).

**General rule:** Every case study page should list the framework page(s) it depends on as prerequisites:

| Case study domain | Framework prerequisites |
|---|---|
| All case studies | `framework/index.md` (or the specific framework pages: problem-framing, metrics, etc.) |
| GenAI case studies | Additionally: relevant `genai/llm-internals/` or `genai/production-patterns/` pages |
| Infrastructure pages | Additionally: relevant `ml-fundamentals/` pages |

**Instructions:** Read each case study's content and add only the 2–4 most essential prerequisite pages. Do not over-link.

**Dependencies:** XG-3.1.

---

### XG-3.4 — Add prerequisites to advanced coding pages

**Task:** Add prerequisite admonitions to pages in `docs/coding/genai-from-scratch/` and `docs/coding/ml-from-scratch/`.

**General rule:** Each from-scratch implementation should link to the concept page it implements:

| Implementation page | Concept prerequisite |
|---|---|
| `genai-from-scratch/attention-mechanism.md` | `deep-learning/architectures/attention.md` |
| `genai-from-scratch/bpe-tokenizer.md` | `genai/llm-internals/tokenization-deep-dive.md` |
| `genai-from-scratch/kv-cache.md` | `genai/llm-internals/kv-cache.md` |
| `genai-from-scratch/lora-layer.md` | `nlp/fine-tuning/parameter-efficient.md` |
| `ml-from-scratch/logistic-regression.md` | `ml-fundamentals/supervised-learning/logistic-regression.md` |
| (etc. — follow the pattern for all from-scratch pages) |

**Dependencies:** XG-3.1.

---

### XG-3.5 — Add "Where to go next" footers to foundational pages

**Task:** Add a "Where to go next" admonition at the bottom of all pages in `docs/ml-fundamentals/`, `docs/math-foundations/`, and `docs/deep-learning/fundamentals/` that links forward to the pages that build on them.

**Pattern:**

```markdown
!!! tip "Where to go next"
    Now that you understand [topic], explore:

    - [Advanced topic A](link) — builds directly on this
    - [System Design: X](link) — see this concept applied at scale
    - [Implement from Scratch: X](link) — code it yourself
```

**Instructions:** For each foundational page, identify 2–4 pages that build on it (in more advanced sections) and add the footer. This creates "forward links" that complement the "backward links" (prerequisites) from XG-3.2–3.4.

**Dependencies:** XG-3.1.

---

## Phase XG-4 — Comparison / Decision Pages (6 pages)

> **Goal:** Create high-value "X vs Y" pages that answer the most common interview comparison questions. These pages are structured differently from concept pages — they're decision-oriented, not concept-oriented.

### XG-4.1 — RAG vs. Fine-Tuning

**Task:** Fill in `docs/genai/comparisons/rag-vs-fine-tuning.md`.

**Content requirements:**
- One-sentence answer: "RAG for knowledge, fine-tuning for behavior"
- Comparison table: dimension × RAG × fine-tuning × both (cost, latency, freshness, hallucination risk, customization depth, data requirements, time to deploy, maintenance burden)
- Decision flowchart: Mermaid diagram — "Is the knowledge static?" → "Does it need to cite sources?" → etc. → recommendation
- When to combine: RAG + fine-tuned retrieval model, fine-tuned model with RAG fallback
- Cost analysis: concrete numbers (tokens, API calls, GPU hours) for a realistic enterprise scenario
- Emerging alternatives: long-context models (Gemini 1M context), graph RAG, cached fine-tuning
- Interview angle: "Your company wants to build a customer support chatbot that answers questions about your product docs. Would you use RAG or fine-tuning? Walk me through your decision."
- Cross-links: RAG pages in `genai/`, fine-tuning pages in `nlp/fine-tuning/`, `genai/production-patterns/`
- 5-question quiz

**Dependencies:** XG-0.

---

### XG-4.2 — Open-Source vs. Closed-Source Models

**Task:** Fill in `docs/genai/comparisons/open-vs-closed-models.md`.

**Content requirements:**
- The spectrum: fully closed (GPT-4, Claude) → weights-available (Llama, Mistral) → fully open (training data + code + weights)
- Comparison table: dimension × closed API × open-weights self-hosted (cost model, latency control, data privacy, customization, reliability/uptime, compliance, vendor lock-in)
- Decision flowchart: "Does data leave your network?" → "Do you need to fine-tune?" → etc.
- Hybrid architectures: routing between open and closed models based on query complexity/sensitivity
- Cost crossover analysis: at what query volume does self-hosting become cheaper than API calls?
- Licensing: Llama 3 license vs. Apache 2.0 vs. commercial API terms — what matters for production
- Interview angle: "Your startup needs to build an AI feature. You have limited GPU budget. How do you choose between calling Claude/GPT vs. hosting Llama?"
- Cross-links: `genai/inference-optimization/serving-frameworks.md`, `genai/production-patterns/model-routing.md`
- 5-question quiz

**Dependencies:** XG-0.

---

### XG-4.3 — Agents vs. Pipelines

**Task:** Fill in `docs/genai/comparisons/agents-vs-pipelines.md`.

**Content requirements:**
- Definitions: deterministic pipeline (DAG of LLM calls) vs. autonomous agent (LLM decides next action)
- Comparison table: reliability, debuggability, cost predictability, capability ceiling, latency, error handling
- When to use pipelines: high-stakes, regulated, predictable workflows (document processing, structured extraction)
- When to use agents: open-ended tasks, exploration, tool use, multi-step reasoning with unknown steps
- The middle ground: constrained agents (agent with a fixed tool set and guardrails), pipeline with agent fallback
- Reliability engineering: how to make agents more reliable (structured output, retry with reflection, human-in-the-loop checkpoints)
- Interview angle: "You're building an AI system that processes insurance claims. Would you use an agent or a pipeline? What are the trade-offs?"
- Cross-links: `genai/agents/` pages, `mcp-a2a/`, `genai/production-patterns/`
- 5-question quiz

**Dependencies:** XG-0.

---

### XG-4.4 — Boosting vs. Deep Learning

**Task:** Fill in `docs/ml-fundamentals/comparisons/boosting-vs-deep-learning.md`.

**Content requirements:**
- One-sentence answer: "Tabular data → boosting. Images/text/sequences → deep learning. But it's nuanced."
- Comparison table: data type, sample efficiency, interpretability, feature engineering effort, training cost, inference latency, when each wins
- The tabular data debate: why XGBoost/LightGBM still beat neural nets on most tabular benchmarks (cite Grinsztajn et al. 2022, TabPFN)
- When deep learning wins on tabular: very large datasets, multi-modal inputs, when you need end-to-end learning
- Hybrid approaches: neural network embeddings as features for boosting, boosted trees for tabular + neural for unstructured
- Interview angle: "You have 500K rows of structured user data for churn prediction. Would you use XGBoost or a neural network? Why?"
- Cross-links: `gradient-boosting.md`, `gradient-boosting-internals.md`, `deep-learning/fundamentals/`
- 5-question quiz

**Dependencies:** XG-0.

---

### XG-4.5 — Feature Store Comparison

**Task:** Fill in `docs/ml-system-design/comparisons/feature-store-comparison.md`.

**Content requirements:**
- What a feature store solves: training-serving skew, feature reuse, point-in-time correctness
- Comparison table: Feast vs. Tecton vs. Vertex AI Feature Store vs. SageMaker Feature Store vs. Hopsworks (architecture, online/offline support, real-time features, cost model, managed vs. self-hosted, community)
- Decision flowchart: "Do you need real-time features?" → "Cloud-native or vendor-neutral?" → etc.
- Build vs. buy: when a simple Redis + SQL setup is enough vs. when you need a dedicated feature store
- Interview angle: "How would you serve features with consistent logic between training and inference?"
- Cross-links: `feature-store-design.md`, `data-engineering-for-ml.md`
- 5-question quiz

**Dependencies:** XG-0.

---

### XG-4.6 — Vector Database Comparison

**Task:** Fill in `docs/ml-system-design/comparisons/vector-db-comparison.md`.

**Content requirements:**
- What vector databases solve: approximate nearest neighbor search for embeddings at scale
- Comparison table: Pinecone vs. Qdrant vs. Weaviate vs. Milvus vs. pgvector vs. FAISS (managed vs. self-hosted, filtering, hybrid search, scale limits, cost, multi-tenancy, metadata support)
- ANN algorithm comparison: HNSW vs. IVF-PQ vs. ScaNN — trade-offs between recall, latency, memory, and build time
- Decision flowchart: "How many vectors?" → "Do you need filtering?" → "Budget constraint?" → etc.
- When NOT to use a vector DB: small datasets (brute-force is fine under 100K), when you only need keyword search
- Interview angle: "You're building a RAG system with 10M documents. How do you choose your vector store?"
- Cross-links: `embedding-infrastructure.md`, RAG pages, `genai-from-scratch/ann-search.md`
- 5-question quiz

**Dependencies:** XG-0.

---

## Phase XG-5 — Content Deduplication & Canonical Ownership (Enhancement Tasks, No New Pages)

> **Goal:** Resolve overlapping content across plans by establishing canonical pages, adding cross-references, and removing redundancy. This phase modifies existing pages only.

### XG-5.1 — Quantization canonical page & cross-links

**Task:** Establish `docs/genai/inference-optimization/quantization.md` as the canonical quantization deep dive. Modify the other pages that discuss quantization to reference it:

1. Read `docs/genai/inference-optimization/quantization.md` — this should be the comprehensive treatment (GPTQ, AWQ, GGUF, INT8/INT4, calibration).
2. Read `docs/ml-system-design/infrastructure/edge-and-on-device-ml.md` — find the quantization section and replace detailed content with a summary + cross-link: "For a deep dive on quantization techniques, see [Quantization for LLM Inference](../../genai/inference-optimization/quantization.md)."
3. If `docs/deep-learning/` has any quantization content (e.g., in a model compression or distillation page), similarly add a cross-link.
4. Ensure the canonical page links back to edge ML and distillation pages in its "Connections" section.

**Dependencies:** XG-0.

---

### XG-5.2 — Federated learning canonical page & cross-links

**Task:** Establish canonical ownership for federated learning content.

1. Check which page has more comprehensive coverage: `docs/ml-system-design/infrastructure/privacy-and-compliance.md` (federated learning section) vs. any page in `docs/deep-learning/` or content-gaps federated learning page.
2. The more comprehensive page becomes canonical. The other page(s) should summarize in 2–3 sentences and link to the canonical page.
3. Ensure the canonical page's "Connections" section links to privacy-and-compliance, edge-and-on-device-ml, and the Apple company guide.

**Dependencies:** XG-0.

---

### XG-5.3 — RAG content canonical page & cross-links

**Task:** Establish clear navigation between RAG concept pages and RAG system design pages.

1. Read `docs/genai/rag/` (concept-level RAG pages: retrieval-augmented-generation, advanced-rag, evaluation).
2. Read `docs/ml-system-design/genai-case-studies/rag-enterprise-search.md` (system design case study).
3. Read any multimodal RAG page in `docs/genai/multimodal/`.
4. Add a "See also" admonition at the top of each page pointing to the related pages:
   - Concept pages → "For a system design treatment, see [RAG Enterprise Search](link)"
   - System design page → "For conceptual foundations, see [Retrieval-Augmented Generation](link)"
   - Multimodal RAG → links to both standard RAG concept and system design pages
5. Ensure there is no content duplication (e.g., the same chunking strategies explained in both concept and system design pages). If so, pick the better version and cross-link from the other.

**Dependencies:** XG-0.

---

### XG-5.4 — Audit all cross-plan topic overlaps

**Task:** Systematically check for remaining content overlaps and add cross-links.

**Topics to audit (check if covered in multiple pages without cross-references):**

| Topic | Likely locations |
|---|---|
| Knowledge distillation | `content-gaps/knowledge-distillation/`, `genai/inference-optimization/`, system design |
| Model serving / deployment | `ml-system-design/model-serving/`, `genai/inference-optimization/serving-frameworks.md`, `ml-system-design/infrastructure/` |
| Embeddings | `nlp/embeddings/`, `genai/llm-internals/`, `ml-system-design/infrastructure/embedding-infrastructure.md` |
| Transformers | `deep-learning/architectures/transformers.md`, `genai/llm-internals/attention-variants.md` |
| A/B testing | `ml-system-design/model-serving/ab-testing.md`, `ml-system-design/framework/evaluation-and-experimentation.md`, `ml-system-design/framework/advanced-experimentation.md` |

For each: read both pages, add cross-reference links in both directions, and if content is duplicated, shorten the less comprehensive version and point to the canonical one.

**Dependencies:** XG-0.

---

## Phase XG-6 — Site Infrastructure & Polish (4 tasks)

> **Goal:** Add site-wide infrastructure that improves discoverability, trust, and usability — glossary, changelog, accessibility, and content freshness metadata.

### XG-6.1 — Glossary

**Task:** Fill in `docs/resources/glossary.md`.

**Content requirements:**
- Alphabetically sorted glossary of 100–150 key terms used across the site
- Each entry: **term** — 1–2 sentence definition, with a link to the relevant page for deeper reading
- Organize under letter headings (## A, ## B, etc.)
- Cover terms from all 7 domains: ML fundamentals (bias-variance, regularization, cross-validation), deep learning (backpropagation, attention, skip connection), GenAI (RAG, RLHF, KV-cache, tokenization, MoE), system design (feature store, A/B testing, canary deployment), math (eigenvalue, gradient, KL divergence), coding (dynamic programming, BFS/DFS, time complexity), interview prep (STAR method, system design framework)
- Include commonly confused pairs: precision vs. recall, parameters vs. hyperparameters, L1 vs. L2 regularization, batch norm vs. layer norm
- Tags frontmatter: `tags: [reference, glossary]`

**Dependencies:** XG-0.

---

### XG-6.2 — What's New / Changelog

**Task:** Fill in `docs/resources/whats-new.md`.

**Content requirements:**
- Reverse-chronological list of content additions and major updates
- Format per entry:

```markdown
### July 2026

- **New section:** [ML System Design — Company Architectures](link) — 8 deep dives into how Netflix, Uber, Airbnb, Spotify, DoorDash, LinkedIn, Pinterest, and Stripe do ML
- **New section:** [GenAI Comparisons](link) — RAG vs. Fine-Tuning, Open vs. Closed Models, Agents vs. Pipelines
- **Enhanced:** [Company Guides](link) — added GenAI-specific sections to all 8 big tech guides
- **New:** [Glossary](link) — 150 key terms across all domains
```

- Populate initial entries by reviewing git history (`git log --since="2024-01-01" --oneline`) and grouping changes by month
- Add a note at the top: "Subscribe to updates" with a link to the GitHub repo's "Watch → Releases" feature
- Tags frontmatter: `tags: [reference, changelog]`

**Dependencies:** XG-0. Should be done LAST within XG-6 so it can reference all other new content.

---

### XG-6.3 — Accessibility improvements for interactive widgets

**Task:** Improve accessibility of the quiz and flashcard widgets.

**Changes to `docs/assets/javascripts/quiz.js`:**
- Add `role="form"` to the quiz container
- Add `aria-label` to each question: "Question N of M: [question text]"
- Make answer options keyboard-navigable: each option should be a `<button>` or `<input type="radio">` (not just a clickable `<div>`), with proper `<label>` associations
- Add `aria-live="polite"` to the result/feedback area so screen readers announce correct/incorrect feedback
- Ensure focus management: after submitting an answer, move focus to the feedback message
- Add visible focus indicators (`:focus-visible` CSS) to all interactive elements

**Changes to `docs/assets/javascripts/flashcard.js`:**
- Add `role="region"` and `aria-label="Flashcard N of M"` to each card
- Make flip action work with Enter/Space keys (not just click)
- Add `aria-live="polite"` to announce the back of the card when flipped
- Add navigation instructions: "Press Enter or Space to flip. Use arrow keys to navigate between cards."

**Changes to custom CSS (accessibility):**
- Add visible `:focus-visible` outlines to all interactive widget elements
- Ensure color contrast meets WCAG 2.1 AA for quiz feedback (correct/incorrect) in both light and dark themes

**Quality gate:** Manually test with keyboard-only navigation. All quiz and flashcard interactions should be completable without a mouse.

**Dependencies:** XG-0.

---

### XG-6.4 — Content freshness metadata

**Task:** Add a `content.tabs.link` or `last_reviewed` metadata pattern to the site.

**Implementation:**
1. Add a custom MkDocs hook or macro that reads a `last_reviewed` field from page frontmatter and renders it as a small badge at the top of the page (e.g., "Last reviewed: July 2026" in a muted style).
2. Document the convention in `docs/contributing.md`: every content page should include `last_reviewed: YYYY-MM` in its frontmatter.
3. Add `last_reviewed: 2026-07` to all pages created or significantly updated in 2026 (use a script to batch-update frontmatter).
4. Add a warning style for pages where `last_reviewed` is older than 12 months (rendered as "This page may be outdated" admonition — optional, implement only if straightforward with MkDocs hooks).

**Technical approach:** Use the `mkdocs-macros-plugin` (if already installed) or a custom `hooks/` script in `mkdocs.yml` to inject the badge. Check `mkdocs.yml` for existing hooks/macros before deciding.

**Dependencies:** XG-0.

---

## Phase XG-7 — Final QA & Validation

> **Goal:** Validate all changes from XG-1 through XG-6, ensure cross-links resolve, quizzes work, and the site builds cleanly.

### XG-7.1 — Build validation & link checking

**Task:** Run full site validation.

1. `mkdocs build --strict` — must pass with zero warnings
2. `python scripts/lint_content.py` — must pass
3. Check for broken internal links: use `mkdocs build --strict` (it catches broken links) or run a link checker
4. Verify all new pages appear in the nav and render correctly
5. Spot-check 5 quiz widgets on new pages — ensure JSON parses and quiz renders

**Dependencies:** XG-1 through XG-6 complete.

---

### XG-7.2 — Cross-reference integrity audit

**Task:** Verify that all cross-references added in XG-3 and XG-5 resolve to existing pages.

1. Extract all internal markdown links from pages modified in XG-3 and XG-5
2. Verify each target file exists
3. Fix any broken links (likely due to path changes or typos)

**Dependencies:** XG-3, XG-5 complete.

---

### XG-7.3 — Study path link audit

**Task:** Verify that every page referenced in the company-specific study paths (XG-2) exists and has substantive content (not a placeholder).

1. For each study path page, extract all internal links
2. Verify each target exists and has >50 lines of content (not a stub)
3. For any stubs found: either remove the link from the study path or flag it with a "Coming soon" note
4. Verify the study path pages themselves render correctly with proper formatting

**Dependencies:** XG-2 complete.

---

## Dependency Graph

```
XG-0 (Placeholders + Nav)
  ├── XG-1 (New Topic Pages — 5 pages)
  │     ├── XG-1.1 Graph Neural Networks
  │     ├── XG-1.2 Gradient Boosting Internals
  │     ├── XG-1.3 ML Fairness (Classical)
  │     ├── XG-1.4 ML Experimentation Deep Dive
  │     └── XG-1.5 Data Engineering for ML
  │
  ├── XG-2 (Company Study Paths — 9 pages)
  │     ├── XG-2.0 Index
  │     ├── XG-2.1 Meta
  │     ├── XG-2.2 Google
  │     ├── XG-2.3 Amazon
  │     ├── XG-2.4 Apple
  │     ├── XG-2.5 Microsoft
  │     ├── XG-2.6 Anthropic
  │     ├── XG-2.7 OpenAI
  │     └── XG-2.8 Startup Generalist
  │
  ├── XG-3 (Cross-References — enhancements only)
  │     ├── XG-3.1 Define prerequisite pattern
  │     ├── XG-3.2 GenAI prerequisites ──── depends on XG-3.1
  │     ├── XG-3.3 System design prerequisites ── depends on XG-3.1
  │     ├── XG-3.4 Coding prerequisites ──── depends on XG-3.1
  │     └── XG-3.5 "Where to go next" footers ── depends on XG-3.1
  │
  ├── XG-4 (Comparison Pages — 6 pages)
  │     ├── XG-4.1 RAG vs Fine-Tuning
  │     ├── XG-4.2 Open vs Closed Models
  │     ├── XG-4.3 Agents vs Pipelines
  │     ├── XG-4.4 Boosting vs Deep Learning
  │     ├── XG-4.5 Feature Store Comparison
  │     └── XG-4.6 Vector DB Comparison
  │
  ├── XG-5 (Deduplication — enhancements only)
  │     ├── XG-5.1 Quantization canonical
  │     ├── XG-5.2 Federated learning canonical
  │     ├── XG-5.3 RAG cross-links
  │     └── XG-5.4 Full overlap audit
  │
  └── XG-6 (Infrastructure — 4 tasks)
        ├── XG-6.1 Glossary
        ├── XG-6.2 What's New ──── do LAST in XG-6
        ├── XG-6.3 Accessibility
        └── XG-6.4 Content freshness metadata

XG-7 (Final QA) ──── requires XG-1 through XG-6
  ├── XG-7.1 Build validation
  ├── XG-7.2 Cross-reference audit ── depends on XG-3, XG-5
  └── XG-7.3 Study path link audit ── depends on XG-2
```

---

## Estimated Scope

| Phase | Sub-phases | New Pages | Enhancement Tasks | Parallelizable |
|---|---|---|---|---|
| XG-0 — Placeholders & Nav | 2 | ~30 placeholders + nav update | 0 | No (sequential) |
| XG-1 — New Topic Pages | 5 | 5 | 0 | Yes (within phase) |
| XG-2 — Company Study Paths | 9 | 9 | 0 | Yes (within phase) |
| XG-3 — Cross-References | 5 | 0 | 5 (modify ~50–80 existing pages) | Yes (after XG-3.1) |
| XG-4 — Comparison Pages | 6 | 6 | 0 | Yes (within phase) |
| XG-5 — Deduplication | 4 | 0 | 4 (modify ~15–20 existing pages) | Yes (within phase) |
| XG-6 — Infrastructure | 4 | 2 | 2 | Yes (except XG-6.2 last) |
| XG-7 — Final QA | 3 | 0 | 3 | After all phases |
| **Total** | **38** | **~22 new pages** | **~14 enhancement tasks** | |

---

## Recommended Implementation Order

For maximum impact with minimum risk:

1. **XG-0 (Placeholders + Nav)** — unblocks everything
2. **XG-2 (Company Study Paths)** — highest user-facing value; transforms the site from reference to prep tool
3. **XG-4 (Comparison Pages)** — high interview value, standalone, easy to parallelize
4. **XG-1 (New Topic Pages)** — fills genuine content holes
5. **XG-3 (Cross-References)** — makes existing content dramatically more navigable
6. **XG-5 (Deduplication)** — reduces reader confusion on overlapping topics
7. **XG-6 (Infrastructure)** — glossary, changelog, a11y, freshness — polish layer
8. **XG-7 (Final QA)** — validate everything

---

## Agent Handoff Checklist

When assigning a sub-phase to a coding agent, provide:

1. This document (for cross-plan gaps context)
2. The main `initial_plan.md` (for overall project context)
3. The specific sub-phase number and description from this document
4. The relevant template(s) from `docs/_templates/`
5. The contributing guide (`docs/contributing.md`)
6. The `mkdocs.yml` config file
7. Clear instruction: "Output should be a PR with only the files specified in the sub-phase"
8. Reminder: Every content page must include a 5-question quiz widget at the bottom
9. Reminder: Use typographic apostrophes (U+2019 `'`) inside quiz JSON strings, not straight single quotes
10. Reminder: Include cross-links to 3–5 related pages in a "Connections" section
11. Reminder: Run `mkdocs build --strict` and `python scripts/lint_content.py` before submitting
12. For XG-2 (study paths): provide the company guide page and the role-based tracks page as additional context — the study path should not duplicate their content but should reference and build on it
13. For XG-3 (cross-references): provide the list of pages in the target section so the agent can verify link targets exist
