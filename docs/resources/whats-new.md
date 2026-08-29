---
title: "What's New"
tags:
  - reference
  - changelog
  - "difficulty: beginner"
last_reviewed: 2026-08
---

## Timeline

```mermaid
timeline
    title What's New
    August 2026 : Zero-to-Frontier track : Research practice : Autograd lab : Engineering foundations
    July 2026 : RAG & Agentic pages : Advanced topics : Company guides : DSA Patterns
    June 2026 : Phase 9 content : Interview prep : Pillar pages
    May 2026 : GenAI expansion : System design : Coding
    April 2026 : Math foundations : ML fundamentals
```

# What's New

Reverse-chronological list of content additions and major updates to Xynoris.

???+ eli5 "🧸 Explain Like I'm 5"
    This changelog tracks what's been added or improved on the site, newest first. If you last visited a few weeks ago and want to know what's new without reading every page, this is the fastest way to catch up. New content is typically added in batches aligned with emerging interview trends and reader feedback.

!!! tip "Stay Updated"
    Subscribe to updates by [watching the GitHub repo](https://github.com/HarmananKohli/Xynoris) → Watch → Releases.

```mermaid
timeline
    title Content Release Timeline
    May 2026 : Initial Launch
    June 2026 : ML System Design, GenAI, DSA Patterns
    July 2026 : RAG, Agentic Systems, Advanced Topics
    August 2026 : Builder curriculum and research practice
```

## August 2026

### From Coverage to Mastery

- **New:** [Zero-to-Frontier Builder Track](../study-plans/zero-to-frontier.md) — an artifact-gated curriculum from beginner Python through autodiff, a miniature language model, reliable training, paper reproduction, systems optimization, and original research
- **New section:** [Research Practice](../research-practice/index.md) — claim-driven paper reading, controlled and reproducible experiments, and a complete research project blueprint
- **New build:** [Autograd Engine from Scratch](../coding/implement-from-scratch/autograd-engine.md) — reverse-mode differentiation with shared-node tests, finite differences, PyTorch parity, and an MLP extension
- **New foundation:** [Engineering Foundations for ML](../coding/python-for-ml/engineering-foundations.md) — shell, environments, Git, testing, debugging, profiling, and a first reproducible command-line project
- **Improved:** Reorganized GenAI-from-scratch content into a core language-model ladder plus inference, post-training, retrieval, generative-model, and interoperability specializations
- **Improved:** Homepage, site guide, README, study-plan index, coding index, paper list, resources, and navigation now support long-term builders and researchers alongside interview preparation

## July 2026

### New Content

- **13 RAG & Agentic Systems pages**: Added advanced RAG variants (agentic/adaptive RAG, corrective/self-RAG, conversational/memory-augmented RAG, domain-specific RAG, cache-augmented generation, streaming/real-time RAG, federated/privacy-preserving RAG, RAG evaluation & diagnostics) and agentic design patterns (reflection & self-critique, human-in-the-loop, deterministic workflows, agent safety guardrails), plus a capstone on agentic RAG production patterns
- **39 advanced topic pages**: Added pages across 10 phases covering reasoning models, reinforcement learning, causal inference, state-space models, model compression, data-centric AI, and more
- **53 pillar-level content pages**: Filled all remaining content gaps (CG-0 through CG-8) across math, ML, deep learning, GenAI, system design, and coding sections
- **GenAI company guides**: Added GenAI-specific interview sections to all 8 big tech company guides (Google, Meta, Amazon, Apple, Microsoft, Netflix, TikTok, NVIDIA)
- **12 new GenAI company guides**: Added guides for Mistral, Perplexity, Cursor, Scale AI, Cohere, Hugging Face, ElevenLabs, Character.AI, Inference Providers, Sierra, Frontier Stealth Labs, and media GenAI companies
- **MCP & A2A standards**: Added 6 new pages covering Model Context Protocol and Agent-to-Agent protocol with system design case studies and coding exercises
- **DSA Patterns rewrite**: Replaced DSA for ML section with comprehensive DSA Patterns covering 150 problems across 18 patterns (arrays, two pointers, sliding window, trees, graphs, DP, greedy, etc.)

### Site Improvements

- **Tags page**: Added interactive tag cloud with 537 tags, clickable filtering, and page counts
- **Progress tracker**: Expanded from 132 to 491 topics across 11 categories (added math foundations, company guides, career, mock interviews)
- **Glossary**: Expanded from ~100 to 153 terms covering GenAI, ML system design, coding, and math
- **Quiz fixes**: Fixed 15 broken quiz JSON widgets and resolved quiz showing answers immediately
- **Math rendering**: Fixed broken math equation rendering across 21 files (\boldsymbol, MathJax extensions)
- **Mermaid diagrams**: Fixed 265+ broken node labels across 73 files
- **Cross-plan polish**: Added prerequisite admonitions across 80+ pages, last-reviewed metadata on all pages, improved accessibility for quiz/flashcard widgets, and completed cross-linking between all plan areas
- **ELI5 Math Explainers**: Every display equation (~650 across 214 pages) now has a collapsible "Explain Like I'm 5" block with kid-friendly explanations. Includes custom admonition styling, linter enforcement, and contributing guidelines.

## June 2026

### ML System Design (101 New Pages)

- **New section:** [ML System Design](../ml-system-design/index.md) — 101 pages across 14 domains including recommendations, search, ads, trust & safety, NLP, computer vision, forecasting, marketplace, health & science
- **New:** [Company Architectures](../ml-system-design/company-architectures/index.md) — deep dives into how Netflix, Uber, Airbnb, Spotify, DoorDash, LinkedIn, Pinterest, and Stripe do ML
- **New:** [Mock Interviews](../ml-system-design/mock-interviews/index.md) — structured practice sessions

### GenAI Deep Dive (57 New Pages)

- **New section:** [GenAI](../genai/index.md) — 57 pages across 9 sections: LLM internals, inference optimization, pre-training, reasoning, post-training, multimodal, RAG, prompt engineering, agentic systems, production patterns, synthetic data, guardrails & safety, evaluation

### DSA Patterns

- **New:** [DSA Patterns](../coding/dsa-patterns/index.md) — comprehensive section with 150 problems across 18 patterns

### Infrastructure

- **Renamed:** Project from "ML Interview Forge" to "EpochZero", later to "Xynoris"
- **Fixed:** Quiz widgets, diagram zoom, dark mode, MathJax rendering, Mermaid labels
- **Improved:** Navigation (16 tabs → 7), search, code copy, accessibility

## May 2026

### Initial Launch

- **New:** Complete ML fundamentals section with supervised/unsupervised learning, evaluation metrics, feature engineering
- **New:** Deep learning section covering neural network basics, optimization, architectures, training practices
- **New:** NLP section with text preprocessing, classical NLP, language models, fine-tuning, evaluation
- **New:** Math foundations covering linear algebra, calculus, probability, information theory
- **New:** Coding section with Python for ML, implement-from-scratch, GenAI-from-scratch
- **New:** Interview prep with behavioral, company guides, career resources
- **New:** Study plans (4-week, 8-week, 12-week, role-based tracks)

<div class="flashcard-deck" data-deck-id="whats-new" data-cards='[{"front": "How many new pages were added for RAG and Agentic Systems in July 2026?", "back": "13 pages covering advanced RAG variants (agentic, self-RAG, conversational, domain-specific, streaming, federated), agentic design patterns, and a capstone on agentic RAG production."}, {"front": "What major content additions were made in June 2026?", "back": "ML System Design section (101 pages across 14 domains), GenAI deep dive (57 pages across 9 sections), and DSA Patterns (150 problems across 18 patterns)."}, {"front": "What site improvements were made in July 2026?", "back": "Interactive tags page with 537 tags, progress tracker expanded to 491 topics, glossary to 153 terms, quiz fixes, math rendering fixes, Mermaid diagram fixes, ELI5 math explainers for 650+ equations."}, {"front": "What GenAI company guides were added recently?", "back": "12 new guides for Mistral, Perplexity, Cursor, Scale AI, Cohere, Hugging Face, ElevenLabs, Character.AI, Inference Providers, Sierra, Frontier Stealth Labs, and media GenAI companies."}, {"front": "What new standards were covered?", "back": "MCP (Model Context Protocol) and A2A (Agent-to-Agent) protocol with system design case studies and coding exercises."}, {"front": "What was the original project name and when was it renamed?", "back": "Originally ML Interview Forge, then EpochZero, later renamed to Xynoris in June 2026."}]'></div>
