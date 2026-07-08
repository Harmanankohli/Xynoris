# Changelog

All notable changes to Xynoris will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.1.0] - 2026-07-08

### Added

- **ELI5 Math Explainers**: ~650 display equations across 214 pages now have collapsible "Explain Like I'm 5" blocks with zero-math-notation kid-friendly explanations. Includes custom admonition styling, linter enforcement (`--eli5` flag promoted to default), contributing guidelines, and exemplar pages.
- Linter bug fix: ELI5 skip comments after multi-line equations now correctly associated with their equation (was using closing `$$` line instead of opening line)

## [1.0.0] - 2026-07-01

### Added

**Content (342 pages, ~91,000 lines)**

- Math Foundations: 15 pages covering linear algebra, calculus, probability & statistics, information theory
- ML Fundamentals: 22 pages covering supervised learning, unsupervised learning, evaluation metrics, feature engineering, core concepts
- Deep Learning: 21 pages covering neural network basics, optimization, architectures (CNNs, RNNs, Transformers, GNNs, VAEs), training practices
- NLP: 17 pages covering text preprocessing, classical NLP, language models (BERT, GPT, T5), fine-tuning (LoRA, RLHF/DPO), evaluation
- GenAI: 54 pages covering LLM internals (KV-cache, decoding, MoE, RoPE, attention variants), inference optimization (quantization, parallelism, batching), pre-training, multimodal AI, RAG, prompt engineering, agentic systems, production patterns, synthetic data, guardrails & safety
- ML System Design: 120+ pages covering 8-step framework, 12 domain deep-dives (recommendations, search, ads, trust & safety, NLP, vision, forecasting, marketplace, health), 8 GenAI case studies, 9 GenAI production systems, 13 infrastructure pages, 8 company architectures, 6 mock interviews
- Coding: 27 pages covering Python for ML, implement-from-scratch (8 algorithms), GenAI from-scratch (7 implementations), DSA for ML, SQL for ML
- Behavioral: 11 pages covering STAR method, common questions, leadership principles, ML-specific behavioral, company-specific guides
- Company Guides: 9 pages covering Google, Meta, Amazon, Apple, Microsoft, Netflix, OpenAI, Anthropic, DeepMind
- Resources: 5 pages covering cheat sheets, papers, books, YouTube channels, practice platforms
- Study Plans: 3 plans (4-week, 8-week, 12-week)

**Interactive Features**

- Quiz widget with 299 pages having 5-question interactive quizzes (~1,500 total questions)
- Flashcard widget for key terms
- Progress tracker with localStorage persistence
- Custom 404 page

**Infrastructure**

- MkDocs Material theme with dark/light mode toggle
- GitHub Actions CI/CD (deploy + lint)
- Content quality linting script
- MathJax for LaTeX equations
- Mermaid diagram support
- Tags plugin with tag-based navigation
- Social cards for OG meta tags
- Google Analytics integration (placeholder)
- Issue templates (content request, bug report, question submission)
- PR template, CONTRIBUTING.md, CODE_OF_CONDUCT.md
