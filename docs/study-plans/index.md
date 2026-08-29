---
title: "Study Plans"
tags:
  - study-plans
  - "difficulty: beginner"
last_reviewed: 2026-08
---
# Study Plans

Choose between a long-term builder/research curriculum and time-bounded interview schedules. The builder track advances through projects and mastery gates; the 4-, 8-, and 12-week plans balance theory, coding, system design, GenAI, and behavioral preparation for hiring loops.

```mermaid
graph TD
    Assess[Self-Assessment] --> Build[Zero-to-Frontier Builder]
    Assess --> 4wk[4-Week Intensive]
    Assess --> 8wk[8-Week Standard]
    Assess --> 12wk[12-Week Relaxed]
    4wk --> Role[Role-Based Tracks]
    8wk --> Role
    12wk --> Role
    Role --> Company[Company-Specific Paths]
    Build --> Research[Reproduction and Original Research]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Which Plan Is Right for You?

If your goal is durable skill rather than an upcoming interview, use the [Zero-to-Frontier Builder Track](zero-to-frontier.md). It runs from beginner engineering foundations through autodiff, a small language model, trustworthy training, paper reproduction, systems optimization, and original research. Its pace is flexible because you advance only when an artifact passes its gate.

| | [4-Week Intensive](4-week-plan.md) | [8-Week Standard](8-week-plan.md) | [12-Week Relaxed](12-week-plan.md) |
|---|---|---|---|
| **Pace** | ~5-6 hours/day | ~3-4 hours/day | ~2-3 hours/day |
| **Best for** | Interviews in < 1 month | Interviews in 1-2 months | Interviews in 2-3 months |
| **Structure** | Day-by-day | Week-by-week with daily breakdown | Week-by-week |
| **ML Fundamentals** | 1 week | 2 weeks | 3 weeks |
| **Deep Learning** | 4 days | 1.5 weeks | 2 weeks |
| **NLP & GenAI** | 5 days | 2 weeks | 3 weeks |
| **System Design** | 4 days | 1.5 weeks | 2 weeks |
| **Coding** | 3 days | 1 week | 1.5 weeks |
| **Behavioral** | 2 days | 3 days (spread across weeks) | 1 week (spread across weeks) |
| **Mock Interviews** | 1 day | 2 sessions | 3 sessions |
| **Practice Problems** | ~60 | ~100 | ~130 |
| **Papers to Read** | 5 essential | 10 key papers | 15+ papers |

## Decision Rules

- Choose **4 weeks** only if you already have solid ML fundamentals and need interview-mode sharpening.
- Choose **8 weeks** if you can study consistently and want enough time for spaced repetition and mocks.
- Choose **12 weeks** if math, deep learning, or GenAI fundamentals are still shaky.
- Choose **Zero-to-Frontier** if you are optimizing for first-principles skill, a project portfolio, research engineering, or a longer horizon without an immediate loop.
- Use **role-based tracks** when your target role is clear but company timing is not.
- Use **company-specific paths** after you know the loop format and want targeted final-mile prep.

## How to Use These Plans

1. **Assess your starting point.** Use self-assessment questions to identify gaps before choosing a pace.
2. **Follow the schedule, but adapt.** Test out of strong areas and reinvest the time in weak rounds.
3. **Keep all interview surfaces alive.** Coding, ML theory, system design, GenAI, and behavioral prep should appear every week.
4. **Track progress honestly.** Mark a topic complete only when you can answer without notes.
5. **Practice out loud.** System design and behavioral answers must be spoken, not just understood.

## Plan Overview

### [Zero-to-Frontier Builder Track](zero-to-frontier.md)

A build-first path from reproducible Python projects through an autograd engine, classical ML, a miniature language model, training systems, paper reproduction, measured optimization, and original scoped research.

**Time commitment:** Flexible; designed for 10-20 focused hours/week with artifact-based gates

[Start the Builder Track :material-arrow-right:](zero-to-frontier.md){ .md-button .md-button--primary }

### [4-Week Intensive Plan](4-week-plan.md)

A high-intensity, day-by-day schedule for candidates with interviews coming up soon. Assumes some prior ML background. Covers the essentials with maximum efficiency.

**Time commitment:** 5-6 hours/day, 7 days/week

[Start the 4-Week Plan :material-arrow-right:](4-week-plan.md){ .md-button .md-button--primary }

### [8-Week Standard Plan](8-week-plan.md)

The recommended plan for most candidates. Week-by-week structure with daily breakdowns, enough space for deeper study, and enough repetition for concepts to survive interview pressure.

**Time commitment:** 3-4 hours/day, 6 days/week (1 rest day)

[Start the 8-Week Plan :material-arrow-right:](8-week-plan.md){ .md-button .md-button--primary }

### [12-Week Relaxed Plan](12-week-plan.md)

For candidates who want to build from fundamentals or have limited daily study time. Week-by-week pace with extra time for reading papers, building projects, and reinforcing concepts.

**Time commitment:** 2-3 hours/day, 5-6 days/week

[Start the 12-Week Plan :material-arrow-right:](12-week-plan.md){ .md-button .md-button--primary }

## Core Topics Covered (Interview Plans)

Every plan covers these areas — the difference is depth and pacing:

- **ML Fundamentals** — Linear/logistic regression, decision trees, SVMs, ensemble methods, evaluation metrics, feature engineering, regularization, cross-validation
- **Deep Learning** — Neural network basics, backpropagation, CNNs, RNNs, transformers, attention, optimization, training practices
- **NLP & GenAI** — Tokenization, embeddings, BERT/GPT/T5, fine-tuning (LoRA, RLHF), RAG pipelines, prompt engineering, agentic systems, safety/guardrails
- **ML System Design** — Recommendation systems, search ranking, fraud detection, model serving, feature stores, monitoring, A/B testing
- **Coding** — Python/NumPy/Pandas/PyTorch, implement algorithms from scratch, DSA patterns, SQL
- **Behavioral** — STAR method, leadership principles, ML-specific scenarios, company-specific prep

## Supplementary Resources

- [Practice Platforms](../resources/practice-platforms.md) — LeetCode, HackerRank, ML-specific coding challenges
- [Papers to Read](../resources/papers-to-read.md) — Curated list organized by topic and importance
- [Research Practice](../research-practice/index.md) — Paper reading, controlled experiments, reproduction, and research projects
- [Cheat Sheets](../resources/cheat-sheets.md) — Quick-reference summaries for last-minute review
- [Company Guides](../company-guides/index.md) — Company-specific interview formats and focus areas

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the recommended approach to structuring an ML interview study plan?", "options": ["Study topics randomly as they come up", "Follow a structured progression: assess gaps, prioritize based on interview timeline and role requirements, allocate time realistically (consistent daily hours beat cramming), and iterate based on practice interview performance", "Study everything in alphabetical order", "Only study the night before interviews"], "correct": 1, "explanation": "Effective study plans follow a structured approach: (1) assess your current gaps (self-evaluate or do a diagnostic mock interview), (2) prioritize topics based on interview timeline (fundamentals first if 2+ months out, targeted prep if 2 weeks out) and role requirements (systems for MLE, theory for Research Scientist), (3) allocate time realistically (2 hours/day for 8 weeks beats 8 hours/day for 2 weeks due to spaced repetition and avoiding burnout), and (4) iterate based on feedback from practice interviews (if you struggled with system design, increase that allocation). Random studying or cramming leads to shallow knowledge that crumbles under interview pressure."}]'></div>
