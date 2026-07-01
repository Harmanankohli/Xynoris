# AI/ML/GenAI Interview Prep Platform — Implementation Plan

> **Platform Name (working title):** ML Interview Forge  
> **Stack:** Python · MkDocs Material · GitHub Pages  
> **Hosting:** Static site on GitHub Pages (free, no backend)  
> **Content Format:** Markdown (`.md`) files — no web framework knowledge needed  
> **Target Audience:** Engineers preparing for AI/ML/GenAI roles at FAANG-tier companies

---

## How to Use This Document

This plan is broken into **7 Phases**, each with numbered **sub-phases**. Each sub-phase is a self-contained task that can be handed to a coding agent with the following structure:

- **Task description** — what to build
- **Input** — what files/context the agent needs
- **Output** — what files/artifacts the agent must produce
- **Acceptance criteria** — how to verify the task is done
- **Dependencies** — which sub-phases must be completed first

Phases are sequential, but sub-phases within a phase can often be parallelized.

---

## Tech Stack Summary

| Component | Tool | Purpose |
|---|---|---|
| Static site generator | MkDocs | Converts Markdown → HTML site |
| Theme | Material for MkDocs | Professional UI, search, dark mode, navigation |
| Content format | Markdown (.md) | All content is plain Markdown files |
| Interactive widgets | Embedded HTML/JS in Markdown | Quizzes, flashcards, self-assessment |
| Diagrams | Mermaid.js (built into Material) | Architecture diagrams, flowcharts |
| Math | MathJax / KaTeX (Material plugin) | ML equations and formulas |
| CI/CD | GitHub Actions | Auto-deploy on every push to main |
| Hosting | GitHub Pages | Free static hosting |
| Python plugins | mkdocs-awesome-pages, mkdocs-minify, mkdocs-glightbox | Navigation, performance, image zoom |

---

## Phase 0 — Project Foundation

> **Goal:** A deployed, navigable empty shell with CI/CD. Anyone visiting the URL sees a working site with placeholder content.

### 0.1 — Repository & Environment Setup

**Task:** Initialize the GitHub repository with all tooling configured.

**Input:** None (greenfield).

**Output:**
- GitHub repo `ai-interview-prep` with the following structure:
  ```
  ai-interview-prep/
  ├── docs/
  │   └── index.md                  # Landing page (placeholder)
  ├── mkdocs.yml                    # Main config file
  ├── requirements.txt              # Python dependencies
  ├── .gitignore
  ├── LICENSE                       # MIT
  └── README.md                     # Repo description + local dev instructions
  ```
- `requirements.txt` contents:
  ```
  mkdocs-material>=9.5
  mkdocs-awesome-pages-plugin
  mkdocs-minify-plugin
  mkdocs-glightbox
  pymdown-extensions
  ```
- `mkdocs.yml` configured with:
  - `site_name`, `site_url`, `repo_url`
  - Material theme with palette toggle (dark/light), custom primary/accent colors
  - Search plugin enabled
  - Table of contents with `toc_depth: 3`
  - Code highlighting with copy button enabled
  - MathJax or KaTeX enabled for equations
  - Mermaid diagrams enabled
  - Admonitions enabled (for tips, warnings, info boxes)
  - Navigation tabs enabled
  - `pymdownx` extensions: `arithmatex`, `highlight`, `superfences`, `tabbed`, `details`, `emoji`, `tasklist`

**Acceptance Criteria:**
- `pip install -r requirements.txt && mkdocs serve` runs locally without errors
- Site is visible at `localhost:8000` with the landing page

**Dependencies:** None.

---

### 0.2 — GitHub Actions Auto-Deploy

**Task:** Set up CI/CD so every push to `main` auto-deploys the site.

**Input:** Repository from 0.1.

**Output:**
- `.github/workflows/deploy.yml`:
  ```yaml
  name: Deploy MkDocs
  on:
    push:
      branches: [main]
  permissions:
    contents: write
  jobs:
    deploy:
      runs-on: ubuntu-latest
      steps:
        - uses: actions/checkout@v4
        - uses: actions/setup-python@v5
          with:
            python-version: '3.12'
        - run: pip install -r requirements.txt
        - run: mkdocs gh-deploy --force
  ```
- GitHub Pages enabled on the `gh-pages` branch in repo settings

**Acceptance Criteria:**
- Push to `main` triggers the action
- Site is live at `https://<username>.github.io/ai-interview-prep/`

**Dependencies:** 0.1

---

### 0.3 — Navigation Skeleton & Folder Structure

**Task:** Create the full topic taxonomy as empty placeholder `.md` files and wire up `mkdocs.yml` navigation.

**Input:** The topic taxonomy defined below.

**Output:** Full `docs/` folder structure with placeholder files (each containing `# Title` and a one-line description), and the `nav:` section in `mkdocs.yml` fully populated.

**Folder structure to create:**
```
docs/
├── index.md                                    # Home / landing page
├── how-to-use.md                               # Guide for using the site
├── study-plans/
│   ├── index.md                                # Overview of study plans
│   ├── 4-week-plan.md                          # Intensive 4-week plan
│   ├── 8-week-plan.md                          # Standard 8-week plan
│   └── 12-week-plan.md                         # Relaxed 12-week plan
│
├── ml-fundamentals/
│   ├── index.md                                # Section overview
│   ├── supervised-learning/
│   │   ├── linear-regression.md
│   │   ├── logistic-regression.md
│   │   ├── decision-trees-random-forests.md
│   │   ├── svms.md
│   │   ├── gradient-boosting.md
│   │   └── naive-bayes.md
│   ├── unsupervised-learning/
│   │   ├── clustering.md
│   │   ├── dimensionality-reduction.md
│   │   └── anomaly-detection.md
│   ├── evaluation-metrics/
│   │   ├── classification-metrics.md
│   │   ├── regression-metrics.md
│   │   ├── ranking-metrics.md
│   │   └── calibration.md
│   ├── feature-engineering/
│   │   ├── feature-selection.md
│   │   ├── feature-transformation.md
│   │   ├── handling-missing-data.md
│   │   └── encoding-categorical.md
│   ├── bias-variance-tradeoff.md
│   ├── regularization.md
│   ├── cross-validation.md
│   ├── hyperparameter-tuning.md
│   └── probabilistic-foundations.md
│
├── deep-learning/
│   ├── index.md
│   ├── neural-network-basics/
│   │   ├── perceptrons-mlps.md
│   │   ├── activation-functions.md
│   │   ├── backpropagation.md
│   │   ├── loss-functions.md
│   │   └── weight-initialization.md
│   ├── optimization/
│   │   ├── sgd-variants.md
│   │   ├── adam-and-beyond.md
│   │   ├── learning-rate-schedules.md
│   │   └── batch-normalization.md
│   ├── architectures/
│   │   ├── cnns.md
│   │   ├── rnns-lstms-grus.md
│   │   ├── transformers.md
│   │   ├── attention-mechanisms.md
│   │   ├── graph-neural-networks.md
│   │   └── autoencoders-vaes.md
│   ├── training-practices/
│   │   ├── data-augmentation.md
│   │   ├── dropout-regularization.md
│   │   ├── transfer-learning.md
│   │   ├── mixed-precision.md
│   │   └── distributed-training.md
│   └── debugging-dl-models.md
│
├── nlp/
│   ├── index.md
│   ├── text-preprocessing/
│   │   ├── tokenization.md
│   │   ├── embeddings.md
│   │   └── subword-methods.md
│   ├── classical-nlp/
│   │   ├── tfidf-bow.md
│   │   ├── named-entity-recognition.md
│   │   └── text-classification.md
│   ├── language-models/
│   │   ├── bert-family.md
│   │   ├── gpt-family.md
│   │   ├── t5-encoder-decoder.md
│   │   └── scaling-laws.md
│   ├── fine-tuning/
│   │   ├── full-fine-tuning.md
│   │   ├── lora-peft.md
│   │   ├── instruction-tuning.md
│   │   └── rlhf-dpo.md
│   └── evaluation/
│       ├── perplexity.md
│       ├── bleu-rouge.md
│       └── llm-as-judge.md
│
├── genai/
│   ├── index.md
│   ├── rag/
│   │   ├── rag-fundamentals.md
│   │   ├── chunking-strategies.md
│   │   ├── embedding-models.md
│   │   ├── vector-databases.md
│   │   ├── retrieval-strategies.md
│   │   ├── reranking.md
│   │   └── advanced-rag.md
│   ├── prompt-engineering/
│   │   ├── prompting-techniques.md
│   │   ├── chain-of-thought.md
│   │   ├── few-shot-prompting.md
│   │   └── prompt-security.md
│   ├── agentic-systems/
│   │   ├── tool-use.md
│   │   ├── agent-architectures.md
│   │   ├── multi-agent-orchestration.md
│   │   ├── mcp-a2a-protocols.md
│   │   └── memory-and-state.md
│   ├── guardrails-safety/
│   │   ├── hallucination-detection.md
│   │   ├── content-filtering.md
│   │   └── alignment-techniques.md
│   └── evaluation/
│       ├── llm-evaluation-frameworks.md
│       ├── human-evaluation.md
│       └── benchmarks.md
│
├── ml-system-design/
│   ├── index.md
│   ├── design-framework.md
│   ├── case-studies/
│   │   ├── recommendation-system.md
│   │   ├── search-ranking.md
│   │   ├── fraud-detection.md
│   │   ├── content-moderation.md
│   │   ├── ad-click-prediction.md
│   │   ├── document-intelligence.md
│   │   ├── chatbot-system.md
│   │   └── real-time-personalization.md
│   ├── data-engineering/
│   │   ├── data-pipelines.md
│   │   ├── feature-stores.md
│   │   └── data-quality.md
│   ├── model-serving/
│   │   ├── serving-architectures.md
│   │   ├── latency-optimization.md
│   │   ├── ab-testing.md
│   │   └── model-monitoring.md
│   └── mlops/
│       ├── experiment-tracking.md
│       ├── ci-cd-for-ml.md
│       ├── model-registry.md
│       └── observability.md
│
├── coding/
│   ├── index.md
│   ├── python-for-ml/
│   │   ├── numpy-essentials.md
│   │   ├── pandas-essentials.md
│   │   ├── pytorch-essentials.md
│   │   └── scikit-learn-patterns.md
│   ├── implement-from-scratch/
│   │   ├── linear-regression.md
│   │   ├── logistic-regression.md
│   │   ├── decision-tree.md
│   │   ├── kmeans.md
│   │   ├── neural-network.md
│   │   ├── attention-mechanism.md
│   │   ├── transformer-block.md
│   │   └── training-loop.md
│   ├── dsa-for-ml/
│   │   ├── arrays-strings.md
│   │   ├── trees-graphs.md
│   │   ├── dynamic-programming.md
│   │   ├── sorting-searching.md
│   │   └── common-patterns.md
│   └── sql-for-ml/
│       ├── window-functions.md
│       ├── aggregation-patterns.md
│       └── data-manipulation.md
│
├── behavioral/
│   ├── index.md
│   ├── star-method.md
│   ├── common-questions.md
│   ├── leadership-principles.md
│   ├── ml-specific-behavioral.md
│   └── company-specific/
│       ├── google.md
│       ├── meta.md
│       ├── amazon.md
│       ├── apple.md
│       ├── microsoft.md
│       └── startups.md
│
├── company-guides/
│   ├── index.md
│   ├── google.md
│   ├── meta.md
│   ├── amazon.md
│   ├── apple.md
│   ├── microsoft.md
│   ├── netflix.md
│   ├── openai.md
│   ├── anthropic.md
│   └── deepmind.md
│
├── resources/
│   ├── index.md
│   ├── cheat-sheets.md
│   ├── papers-to-read.md
│   ├── recommended-books.md
│   ├── youtube-channels.md
│   └── practice-platforms.md
│
└── contributing.md                              # How to contribute content
```

**Acceptance Criteria:**
- `mkdocs serve` shows the full navigation tree in the sidebar
- Every link resolves (no broken nav entries)
- Each placeholder page renders with its title

**Dependencies:** 0.1

---

### 0.4 — Landing Page Design

**Task:** Create a polished `docs/index.md` landing page.

**Input:** Site name, topic categories from 0.3.

**Output:** `docs/index.md` with:
- Hero section: title, tagline ("Your structured path to AI/ML/GenAI roles at top tech companies"), brief description
- Grid of topic category cards (using Material's grid feature or a simple Markdown table) linking to each section
- "Quick Start" section pointing to the 4-week study plan
- Stats/scope indicators (e.g., "8 topic areas · 120+ concepts · 200+ interview questions")
- Call-to-action to star the repo and contribute

**Acceptance Criteria:**
- Page looks professional and is fully responsive
- All category card links work

**Dependencies:** 0.3

---

## Phase 1 — Content Templates & Authoring Guidelines

> **Goal:** Standardized templates so every content page has a consistent structure. Future agents only need to fill in templates.

### 1.1 — Concept Page Template

**Task:** Create a reusable Markdown template for concept/topic pages.

**Input:** Material for MkDocs supported Markdown extensions.

**Output:** `docs/_templates/concept-template.md` (and a copy at project root for reference) with the following sections:

```markdown
---
title: [Concept Name]
tags:
  - [category]
  - [difficulty: beginner/intermediate/advanced]
  - [company: google/meta/amazon/...]
---

# [Concept Name]

## TL;DR
<!-- 2-3 sentence executive summary -->

## Intuition
<!-- Plain-English explanation with analogies. No math yet. -->

## How It Works
<!-- Detailed explanation with math where needed. Use $...$ for inline, $$...$$ for block. -->

## Visual Explanation
<!-- Mermaid diagram or image illustrating the concept -->

## Key Equations
<!-- Numbered equations with variable definitions -->

## Code Implementation
<!-- Python code block showing a minimal working example -->

## Interview Angle
<!-- How this topic is actually asked in interviews. Common phrasings. What interviewers look for. -->

## Common Follow-Up Questions
<!-- Bulleted list of follow-ups with brief answers -->

## Common Mistakes & Misconceptions
<!-- What candidates get wrong -->

## Connections
<!-- How this relates to other topics on the site. Internal links. -->

## References
<!-- Papers, blog posts, videos -->
```

**Acceptance Criteria:**
- Template renders correctly with all Material features (admonitions, math, code, mermaid)
- A sample filled-in page using this template looks polished

**Dependencies:** 0.3

---

### 1.2 — Question Page Template

**Task:** Create a template for interview question pages.

**Input:** Material Markdown extensions, details/summary for expandable answers.

**Output:** `docs/_templates/question-template.md`:

```markdown
---
title: [Question Text Short Form]
tags:
  - [topic]
  - [difficulty: easy/medium/hard]
  - [type: conceptual/coding/design/behavioral]
  - [companies: google, meta, ...]
---

# [Full Question Text]

!!! info "Metadata"
    **Difficulty:** ⭐⭐⭐ | **Type:** Conceptual | **Time:** 10 min | **Asked at:** Google, Meta

## Hint
??? tip "Click for hint"
    <!-- Hint text -->

## Solution

### Approach
<!-- Step-by-step reasoning -->

### Answer
<!-- Detailed answer -->

### Code (if applicable)
<!-- Python solution -->

## Scoring Rubric
<!-- What makes a great vs. good vs. poor answer -->

## Follow-Up Questions
<!-- What the interviewer might ask next -->
```

**Acceptance Criteria:**
- Expandable hint section works (click to reveal)
- Metadata renders as a clean info box
- Difficulty stars render correctly

**Dependencies:** 0.3

---

### 1.3 — System Design Case Study Template

**Task:** Create a template for ML system design case studies.

**Output:** `docs/_templates/system-design-template.md`:

```markdown
---
title: "Design a [System Name]"
tags:
  - system-design
  - [difficulty]
  - [companies]
---

# Design a [System Name]

## Problem Statement
<!-- What the interviewer asks, verbatim-style -->

## Clarifying Questions to Ask
<!-- Questions you should ask before designing -->

## High-Level Architecture
<!-- Mermaid diagram of the system -->

## Step 1: Problem Formulation
<!-- ML problem framing, objective function, metrics -->

## Step 2: Data
<!-- Data sources, labeling, feature engineering -->

## Step 3: Model
<!-- Model selection, architecture, training strategy -->

## Step 4: Serving & Inference
<!-- How the model serves in production -->

## Step 5: Evaluation & Iteration
<!-- Online/offline metrics, A/B testing, monitoring -->

## Step 6: Edge Cases & Scale
<!-- Failure modes, scaling considerations -->

## Common Mistakes
<!-- What candidates miss -->

## 30-Minute Walkthrough Outline
<!-- Suggested time allocation for each section -->
```

**Acceptance Criteria:**
- Mermaid diagrams render inline
- Template covers the full ML system design interview framework

**Dependencies:** 0.3

---

### 1.4 — Company Guide Template

**Task:** Create a template for company-specific interview guides.

**Output:** `docs/_templates/company-guide-template.md`:

```markdown
---
title: "[Company] ML Interview Guide"
tags:
  - company-guide
  - [company]
---

# [Company] — ML Interview Guide

## Overview
<!-- Company's ML org, team structure, what they work on -->

## Interview Process
<!-- Number of rounds, types, timeline -->

## Round-by-Round Breakdown
### Phone Screen
### Technical Round 1 — [Topic]
### Technical Round 2 — [Topic]
### System Design Round
### Behavioral / Culture Fit

## What They Value
<!-- Company-specific values and how they map to interview answers -->

## Frequently Asked Questions
<!-- Crowdsourced actual questions -->

## Preparation Checklist
<!-- Actionable checklist specific to this company -->

## Resources
<!-- Company engineering blog, relevant papers, talks -->
```

**Acceptance Criteria:**
- Renders as a clean, scannable guide

**Dependencies:** 0.3

---

### 1.5 — Content Authoring Guide

**Task:** Write `docs/contributing.md` — a guide for humans or AI agents authoring content.

**Output:** A page explaining:
- How to use each template
- Markdown syntax available (admonitions, tabs, code blocks, math, mermaid, details)
- Tagging conventions
- Naming conventions for files
- Quality bar: every concept must have intuition + math + code + interview angle
- How to submit content via PR

**Acceptance Criteria:**
- A new contributor (human or agent) can read this page and produce correctly formatted content

**Dependencies:** 1.1, 1.2, 1.3, 1.4

---

## Phase 2 — Core Content: ML Fundamentals & Deep Learning

> **Goal:** Fully populate the two foundational sections. Each sub-phase covers one subsection and can be assigned to a separate agent.

### 2.1 — Supervised Learning (6 pages)

**Task:** Fill in all pages under `docs/ml-fundamentals/supervised-learning/` using the concept template.

**Input:** Concept template (1.1), contributing guide (1.5).

**Output:** Complete pages for: Linear Regression, Logistic Regression, Decision Trees & Random Forests, SVMs, Gradient Boosting (XGBoost/LightGBM), Naive Bayes.

**Content requirements per page:**
- Intuition with real-world analogy
- Mathematical formulation (loss function, optimization)
- Python implementation (scikit-learn + from-scratch snippet)
- At least 3 interview questions with answers
- Common mistakes section
- Cross-links to related pages

**Acceptance Criteria:**
- All math renders correctly
- All code blocks are syntactically valid Python
- Cross-links resolve to existing pages

**Dependencies:** 1.1, 1.5

---

### 2.2 — Unsupervised Learning (3 pages)

**Task:** Fill in `docs/ml-fundamentals/unsupervised-learning/`.

**Output:** Clustering (K-Means, DBSCAN, Hierarchical), Dimensionality Reduction (PCA, t-SNE, UMAP), Anomaly Detection.

**Same content requirements and acceptance criteria as 2.1.**

**Dependencies:** 1.1, 1.5

---

### 2.3 — Evaluation Metrics (4 pages)

**Task:** Fill in `docs/ml-fundamentals/evaluation-metrics/`.

**Output:** Classification Metrics (precision, recall, F1, AUC-ROC, PR curve), Regression Metrics (MSE, MAE, R², MAPE), Ranking Metrics (NDCG, MAP, MRR), Calibration (reliability diagrams, Brier score).

**Additional requirement:** Include when-to-use decision guidance (e.g., "use AUC-ROC when X, use PR-AUC when Y").

**Dependencies:** 1.1, 1.5

---

### 2.4 — Feature Engineering (4 pages)

**Task:** Fill in `docs/ml-fundamentals/feature-engineering/`.

**Output:** Feature Selection, Feature Transformation, Handling Missing Data, Encoding Categorical Variables.

**Dependencies:** 1.1, 1.5

---

### 2.5 — Standalone ML Fundamentals Pages (5 pages)

**Task:** Fill in the remaining standalone pages in `docs/ml-fundamentals/`.

**Output:** Bias-Variance Tradeoff, Regularization, Cross-Validation, Hyperparameter Tuning, Probabilistic Foundations (Bayes theorem, MLE, MAP, probability distributions).

**Dependencies:** 1.1, 1.5

---

### 2.6 — Neural Network Basics (5 pages)

**Task:** Fill in `docs/deep-learning/neural-network-basics/`.

**Output:** Perceptrons & MLPs, Activation Functions, Backpropagation (with computational graph walkthrough), Loss Functions, Weight Initialization.

**Special requirement:** Backpropagation page must include a step-by-step numerical example.

**Dependencies:** 1.1, 1.5

---

### 2.7 — Optimization (4 pages)

**Task:** Fill in `docs/deep-learning/optimization/`.

**Output:** SGD Variants, Adam & Beyond, Learning Rate Schedules, Batch Normalization.

**Dependencies:** 1.1, 1.5

---

### 2.8 — Deep Learning Architectures (6 pages)

**Task:** Fill in `docs/deep-learning/architectures/`.

**Output:** CNNs, RNNs/LSTMs/GRUs, Transformers, Attention Mechanisms, Graph Neural Networks, Autoencoders & VAEs.

**Special requirements:**
- Transformers page must be comprehensive (this is the most asked topic): positional encoding, multi-head attention, feed-forward layers, decoder masking, with a Mermaid architecture diagram
- Attention page must cover dot-product, additive, multi-head, cross-attention, self-attention with matrix dimension walkthrough

**Dependencies:** 1.1, 1.5

---

### 2.9 — Training Practices & Debugging (6 pages)

**Task:** Fill in `docs/deep-learning/training-practices/` and `debugging-dl-models.md`.

**Output:** Data Augmentation, Dropout & Regularization, Transfer Learning, Mixed Precision, Distributed Training, Debugging Deep Learning Models.

**Dependencies:** 1.1, 1.5

---

## Phase 3 — Core Content: NLP, GenAI & Agentic Systems

> **Goal:** Populate the most in-demand interview topics for 2025+ roles.

### 3.1 — Text Preprocessing & Classical NLP (6 pages)

**Task:** Fill in `docs/nlp/text-preprocessing/` and `docs/nlp/classical-nlp/`.

**Output:** Tokenization, Embeddings (Word2Vec, GloVe, FastText), Subword Methods (BPE, WordPiece, SentencePiece), TF-IDF & BoW, Named Entity Recognition, Text Classification.

**Dependencies:** 1.1, 1.5

---

### 3.2 — Language Models (4 pages)

**Task:** Fill in `docs/nlp/language-models/`.

**Output:** BERT Family (BERT, RoBERTa, DeBERTa, ELECTRA), GPT Family (GPT-1 through GPT-4, architecture evolution), T5 & Encoder-Decoder Models, Scaling Laws (Chinchilla, Kaplan et al.).

**Special requirement:** Each model page must include an architecture diagram and a "what changed from the predecessor" comparison.

**Dependencies:** 1.1, 1.5

---

### 3.3 — Fine-Tuning & Alignment (4 pages)

**Task:** Fill in `docs/nlp/fine-tuning/`.

**Output:** Full Fine-Tuning, LoRA & PEFT Methods, Instruction Tuning, RLHF & DPO.

**Special requirements:**
- LoRA page must include parameter count calculations and practical guidance on rank selection
- RLHF/DPO page must explain the full pipeline: SFT → Reward Model → PPO vs. DPO

**Dependencies:** 1.1, 1.5

---

### 3.4 — NLP Evaluation (3 pages)

**Task:** Fill in `docs/nlp/evaluation/`.

**Output:** Perplexity, BLEU/ROUGE, LLM-as-Judge.

**Dependencies:** 1.1, 1.5

---

### 3.5 — RAG (7 pages)

**Task:** Fill in `docs/genai/rag/`.

**Output:** RAG Fundamentals, Chunking Strategies, Embedding Models, Vector Databases (Pinecone, Weaviate, Qdrant, pgvector comparison), Retrieval Strategies (dense, sparse, hybrid), Reranking, Advanced RAG (query decomposition, HyDE, RAPTOR, multi-hop, graph RAG).

**Special requirement:** Each page must include a "System Design Angle" section explaining how this would come up in an ML system design interview.

**Dependencies:** 1.1, 1.5

---

### 3.6 — Prompt Engineering (4 pages)

**Task:** Fill in `docs/genai/prompt-engineering/`.

**Output:** Prompting Techniques (zero-shot, few-shot, role prompting), Chain of Thought (CoT, Tree of Thought, self-consistency), Few-Shot Prompting (example selection strategies, formatting), Prompt Security (injection, jailbreaks, defensive techniques).

**Dependencies:** 1.1, 1.5

---

### 3.7 — Agentic Systems (5 pages)

**Task:** Fill in `docs/genai/agentic-systems/`.

**Output:** Tool Use (function calling, structured outputs), Agent Architectures (ReAct, Plan-and-Execute, Supervisor, Deep Agent), Multi-Agent Orchestration (LangGraph patterns, crew patterns), MCP & A2A Protocols, Memory & State Management.

**Special requirement:** Include architecture diagrams (Mermaid) for each agent pattern.

**Dependencies:** 1.1, 1.5

---

### 3.8 — Guardrails, Safety & GenAI Evaluation (6 pages)

**Task:** Fill in `docs/genai/guardrails-safety/` and `docs/genai/evaluation/`.

**Output:** Hallucination Detection, Content Filtering, Alignment Techniques, LLM Evaluation Frameworks, Human Evaluation, Benchmarks (MMLU, HumanEval, GPQA, etc.).

**Dependencies:** 1.1, 1.5

---

## Phase 4 — System Design & Coding Sections

> **Goal:** The two most differentiated sections for senior roles.

### 4.1 — ML System Design Framework (1 page)

**Task:** Create the master framework page `docs/ml-system-design/design-framework.md`.

**Output:** A comprehensive, step-by-step guide for approaching any ML system design interview:
1. Clarify requirements & constraints
2. Define metrics (offline + online + business)
3. Data: sources, labeling, pipelines
4. Feature engineering
5. Model selection & architecture
6. Training strategy
7. Serving & inference
8. Evaluation & iteration
9. Failure modes & monitoring

Include a Mermaid flowchart of the framework and a time-allocation guide for 45-minute interviews.

**Dependencies:** 1.3, 1.5

---

### 4.2 — System Design Case Studies (8 pages)

**Task:** Fill in all `docs/ml-system-design/case-studies/` pages using the system design template.

**Output:** Complete case studies for: Recommendation System, Search Ranking, Fraud Detection, Content Moderation, Ad Click Prediction, Document Intelligence, Chatbot System, Real-Time Personalization.

**Each must include:**
- A full Mermaid architecture diagram
- Specific model choices with justification
- Scale numbers (QPS, data volume, latency requirements)
- Trade-off discussions
- A 30-minute walkthrough outline

**Dependencies:** 1.3, 4.1

---

### 4.3 — Data Engineering & MLOps (7 pages)

**Task:** Fill in `docs/ml-system-design/data-engineering/` and `docs/ml-system-design/mlops/`.

**Output:** Data Pipelines, Feature Stores, Data Quality, Experiment Tracking, CI/CD for ML, Model Registry, Observability.

**Dependencies:** 1.1, 1.5

---

### 4.4 — Model Serving (4 pages)

**Task:** Fill in `docs/ml-system-design/model-serving/`.

**Output:** Serving Architectures (batch vs. real-time, model servers, serverless), Latency Optimization (quantization, distillation, caching, batching), A/B Testing, Model Monitoring (drift detection, data quality monitoring, alerting).

**Dependencies:** 1.1, 1.5

---

### 4.5 — Python for ML Coding (4 pages)

**Task:** Fill in `docs/coding/python-for-ml/`.

**Output:** NumPy Essentials, Pandas Essentials, PyTorch Essentials, Scikit-Learn Patterns.

**Format:** Cheat-sheet style — function signatures, common patterns, gotchas, with interview-relevant examples.

**Dependencies:** 1.1, 1.5

---

### 4.6 — Implement from Scratch (8 pages)

**Task:** Fill in `docs/coding/implement-from-scratch/`.

**Output:** From-scratch Python implementations of: Linear Regression, Logistic Regression, Decision Tree, K-Means, Neural Network (forward + backprop), Attention Mechanism, Transformer Block, Training Loop (with gradient accumulation, mixed precision).

**Each page must include:**
- Clean, commented Python code (no external ML libraries)
- Step-by-step explanation of what each code block does
- Complexity analysis
- "What the interviewer is testing" section
- Common bugs candidates introduce and how to avoid them

**Dependencies:** 1.1, 1.5

---

### 4.7 — DSA for ML (5 pages)

**Task:** Fill in `docs/coding/dsa-for-ml/`.

**Output:** Arrays & Strings, Trees & Graphs, Dynamic Programming, Sorting & Searching, Common Patterns. Focus on problems that appear in ML interviews specifically (not generic LeetCode).

**Dependencies:** 1.1, 1.5

---

### 4.8 — SQL for ML (3 pages)

**Task:** Fill in `docs/coding/sql-for-ml/`.

**Output:** Window Functions, Aggregation Patterns, Data Manipulation. Include problems typical of ML data science rounds.

**Dependencies:** 1.1, 1.5

---

## Phase 5 — Behavioral, Company Guides & Study Plans

> **Goal:** Complete the non-technical sections.

### 5.1 — Behavioral Section (5 pages)

**Task:** Fill in `docs/behavioral/` (excluding company-specific subfolder).

**Output:** STAR Method, Common Questions (with sample answers), Leadership Principles (mapped to Amazon LPs and Google's Googleyness), ML-Specific Behavioral (explaining failed projects, disagreements on model choices, ethical dilemmas).

**Dependencies:** 1.1, 1.5

---

### 5.2 — Company-Specific Behavioral (6 pages)

**Task:** Fill in `docs/behavioral/company-specific/`.

**Output:** Google, Meta, Amazon, Apple, Microsoft, Startups. Each with company-specific behavioral expectations and sample question-answer pairs.

**Dependencies:** 1.4, 5.1

---

### 5.3 — Company Interview Guides (9 pages)

**Task:** Fill in all `docs/company-guides/` pages using the company guide template.

**Output:** Google, Meta, Amazon, Apple, Microsoft, Netflix, OpenAI, Anthropic, DeepMind.

**Content requirements:**
- Interview process and timeline (research current 2025 process)
- Round-by-round breakdown
- Team-specific differences where known
- Preparation checklist

**Dependencies:** 1.4, 1.5

---

### 5.4 — Study Plans (3 pages)

**Task:** Fill in `docs/study-plans/`.

**Output:** 4-week, 8-week, and 12-week study plans.

**Each plan must:**
- Be day-by-day (or week-by-week for 12-week)
- Link to specific pages on the site for each study session
- Include practice problem assignments
- Have a balanced mix of theory, coding, system design, and behavioral prep
- Include self-assessment checkpoints

**Dependencies:** Must be done AFTER Phase 2-4 content is complete (so links are valid).

---

### 5.5 — Resources Section (5 pages)

**Task:** Fill in `docs/resources/`.

**Output:** Cheat Sheets (one-page summaries of key topics), Papers to Read (annotated list of must-read ML/AI papers), Recommended Books, YouTube Channels, Practice Platforms.

**Dependencies:** 1.5

---

## Phase 6 — Interactive Features & Polish

> **Goal:** Add interactive elements that differentiate this site from a blog or textbook.

### 6.1 — Self-Assessment Quizzes (Embedded HTML/JS)

**Task:** Create a reusable quiz widget that can be embedded in any Markdown page.

**Input:** Material for MkDocs supports raw HTML in Markdown.

**Output:**
- A standalone `docs/assets/javascripts/quiz.js` file
- A `docs/assets/stylesheets/quiz.css` file
- A snippet template for embedding quizzes in Markdown:
  ```html
  <div class="quiz" data-questions='[
    {
      "question": "Which metric is best for imbalanced classification?",
      "options": ["Accuracy", "F1 Score", "PR-AUC", "MSE"],
      "correct": 2,
      "explanation": "PR-AUC is preferred for imbalanced datasets because..."
    }
  ]'></div>
  <script src="../assets/javascripts/quiz.js"></script>
  ```
- Quiz features: multiple choice, show/hide explanation, score tracking (local only, using `localStorage`), progress indicator
- Register these files in `mkdocs.yml` under `extra_css` and `extra_javascript`

**Acceptance Criteria:**
- Quiz renders inline within a Markdown page
- Selecting an answer shows correct/incorrect with explanation
- Score persists within a session

**Dependencies:** 0.1

---

### 6.2 — Add Quizzes to All Concept Pages

**Task:** Add a 5-question quiz at the bottom of every concept page created in Phases 2-4.

**Input:** All completed concept pages, quiz widget from 6.1.

**Output:** Updated `.md` files with quiz sections appended.

**Acceptance Criteria:**
- Every concept page has a working quiz
- Questions are relevant to the page content
- Explanations are accurate

**Dependencies:** 6.1, Phases 2-4

---

### 6.3 — Flashcard Widget

**Task:** Create an interactive flashcard widget for key terms and definitions.

**Output:**
- `docs/assets/javascripts/flashcard.js`
- `docs/assets/stylesheets/flashcard.css`
- Embeddable snippet for Markdown pages
- Features: flip animation, "Know it" / "Review again" buttons, shuffle, progress indicator

**Acceptance Criteria:**
- Flashcards flip on click/tap
- Mobile-friendly

**Dependencies:** 0.1

---

### 6.4 — Topic Progress Tracker

**Task:** Create a client-side progress tracker.

**Output:**
- JavaScript that adds a "Mark as complete" checkbox to every topic page
- Progress stored in `localStorage`
- A dashboard page (`docs/progress.md`) that reads `localStorage` and shows overall completion percentage by section
- Visual progress bars per category

**Acceptance Criteria:**
- Checkboxes persist across page loads
- Dashboard accurately reflects completion state
- Works without any backend

**Dependencies:** 0.1, 0.3

---

### 6.5 — Search Optimization & Tags Page

**Task:** Optimize the built-in search and create a tags-based navigation page.

**Output:**
- Ensure all pages have proper `tags:` in frontmatter
- Create `docs/tags.md` — a page that lists all tags and links to pages with each tag
- Configure Material's tags plugin in `mkdocs.yml`
- Add search boost weights for high-priority pages

**Acceptance Criteria:**
- Searching for "transformer" surfaces all relevant pages
- Tags page renders a clickable tag cloud

**Dependencies:** Phases 2-5 (needs content with tags)

---

### 6.6 — Mobile & Accessibility Polish

**Task:** Audit and fix mobile responsiveness and accessibility.

**Output:**
- Test all pages on mobile viewport (360px width)
- Fix any overflowing code blocks, tables, or diagrams
- Ensure all images have alt text
- Ensure color contrast meets WCAG AA
- Add `aria-labels` to interactive widgets
- Test keyboard navigation for quizzes and flashcards

**Acceptance Criteria:**
- Lighthouse accessibility score ≥ 90
- All interactive widgets are keyboard-navigable

**Dependencies:** 6.1, 6.3, 6.4

---

### 6.7 — Custom 404 Page & SEO

**Task:** Add a custom 404 page and SEO metadata.

**Output:**
- Custom `docs/404.md` with helpful navigation links
- Add `meta` tags in `mkdocs.yml` for social sharing (Open Graph, Twitter Card)
- Add `sitemap.xml` generation (built into Material)
- Add canonical URLs

**Acceptance Criteria:**
- Navigating to a non-existent page shows the custom 404
- Sharing a link on social media shows a proper preview card

**Dependencies:** 0.1

---

## Phase 7 — Community & Maintenance

> **Goal:** Make the project sustainable and community-driven.

### 7.1 — Contribution Infrastructure

**Task:** Set up everything needed for community contributions.

**Output:**
- `CONTRIBUTING.md` at repo root (detailed PR process)
- Issue templates (`.github/ISSUE_TEMPLATE/`):
  - `content-request.md` — request a new topic
  - `bug-report.md` — report broken content
  - `question-submission.md` — submit an interview question
- PR template (`.github/PULL_REQUEST_TEMPLATE.md`)
- `CODE_OF_CONDUCT.md`
- Branch protection rules documented in README

**Dependencies:** 0.1

---

### 7.2 — Content Quality Linting

**Task:** Create automated checks for content quality.

**Output:**
- A GitHub Action that runs on PRs and checks:
  - All Markdown files have required frontmatter fields (title, tags)
  - All internal links resolve (no broken links)
  - Code blocks have language tags
  - No pages are empty (> 100 words of content)
- Use `mkdocs build --strict` to catch warnings
- Add a Python script (`scripts/lint_content.py`) for the checks

**Acceptance Criteria:**
- A PR with a broken internal link fails the check
- A PR with missing frontmatter fails the check

**Dependencies:** 0.2, 1.1

---

### 7.3 — Analytics (Privacy-Friendly)

**Task:** Add privacy-respecting analytics.

**Output:**
- Integrate Plausible Analytics or GoatCounter (both cookie-free, GDPR-compliant)
- Add the tracking script in `mkdocs.yml` under `extra` → `analytics`
- No personally identifiable data collected

**Acceptance Criteria:**
- Page views and popular pages are tracked
- No cookies set

**Dependencies:** 0.1

---

### 7.4 — Versioning & Changelog

**Task:** Set up content versioning.

**Output:**
- Mike (MkDocs versioning plugin) configured for major content milestones
- `CHANGELOG.md` at repo root
- Version selector dropdown on the site

**Dependencies:** 0.1, Phase 2+

---

## Summary: Dependency Graph

```
Phase 0 (Foundation)
  ├── 0.1 Repo Setup
  ├── 0.2 CI/CD ──────────────── depends on 0.1
  ├── 0.3 Nav Skeleton ───────── depends on 0.1
  └── 0.4 Landing Page ───────── depends on 0.3

Phase 1 (Templates)
  ├── 1.1 Concept Template ───── depends on 0.3
  ├── 1.2 Question Template ──── depends on 0.3
  ├── 1.3 System Design Tpl ──── depends on 0.3
  ├── 1.4 Company Guide Tpl ──── depends on 0.3
  └── 1.5 Authoring Guide ────── depends on 1.1-1.4

Phase 2 (ML & DL Content) ────── depends on 1.5
  ├── 2.1-2.5 (ML Fundamentals) — parallelizable
  └── 2.6-2.9 (Deep Learning)  — parallelizable

Phase 3 (NLP & GenAI Content) ── depends on 1.5
  ├── 3.1-3.4 (NLP) ——————————— parallelizable
  └── 3.5-3.8 (GenAI) ————————— parallelizable

Phase 4 (System Design & Coding) depends on 1.3, 1.5
  ├── 4.1 Framework
  ├── 4.2 Case Studies ————————— depends on 4.1
  └── 4.3-4.8 ——————————————————— parallelizable

Phase 5 (Behavioral & Guides) ── depends on 1.4, 1.5
  ├── 5.1-5.3 ——————————————————— parallelizable
  ├── 5.4 Study Plans ————————— depends on Phases 2-4
  └── 5.5 Resources ——————————— parallelizable

Phase 6 (Interactive Features)
  ├── 6.1 Quiz Widget ————————— depends on 0.1
  ├── 6.2 Add Quizzes ————————— depends on 6.1 + Phases 2-4
  ├── 6.3 Flashcards —————————— depends on 0.1
  ├── 6.4 Progress Tracker ———— depends on 0.3
  ├── 6.5 Tags & Search ———————depends on Phases 2-5
  ├── 6.6 Mobile/A11y ————————— depends on 6.1, 6.3, 6.4
  └── 6.7 404 & SEO ——————————— depends on 0.1

Phase 7 (Community)
  ├── 7.1 Contribution infra ——— depends on 0.1
  ├── 7.2 Content linting ————— depends on 0.2, 1.1
  ├── 7.3 Analytics ——————————— depends on 0.1
  └── 7.4 Versioning —————————— depends on Phase 2+
```

## Estimated Scope

| Phase | Sub-phases | Estimated pages | Parallelizable |
|---|---|---|---|
| 0 — Foundation | 4 | 1 content page | No (sequential) |
| 1 — Templates | 5 | 5 templates | Partially |
| 2 — ML & DL | 9 | ~37 pages | Yes (within phase) |
| 3 — NLP & GenAI | 8 | ~39 pages | Yes (within phase) |
| 4 — System Design & Coding | 8 | ~31 pages | Mostly yes |
| 5 — Behavioral & Guides | 5 | ~28 pages | Mostly yes |
| 6 — Interactive | 7 | 3 widgets + polish | Partially |
| 7 — Community | 4 | Config/infra only | Yes |
| **Total** | **50** | **~140+ pages** | |

---

## Agent Handoff Checklist

When assigning a sub-phase to a coding agent, provide:

1. ✅ This document (for overall context)
2. ✅ The specific sub-phase number and description
3. ✅ The relevant template file (from Phase 1)
4. ✅ The `mkdocs.yml` config file (for reference)
5. ✅ The contributing guide (Phase 1.5)
6. ✅ Access to the repo (or a fork)
7. ✅ Clear instruction: "Output should be a PR with only the files specified in the sub-phase"