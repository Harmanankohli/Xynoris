---
title: "Study Plans"
tags:
  - study-plans
  - "difficulty: beginner"
last_reviewed: 2026-07
---
# Study Plans

Structured preparation schedules for ML/AI/GenAI interviews at top tech companies. Each plan covers the same core material — theory, coding, system design, and behavioral prep — but at different intensities.

```mermaid
flowchart LR
    ROOT["Study Plans"]

    subgraph SG0["4-Week Intensive"]
        N0_0["Fast Pace"]
        N0_1["Prior ML Required"]
        N0_2["Day-by-Day"]
    end

    subgraph SG1["8-Week Standard"]
        N1_0["Balanced Pace"]
        N1_1["Most Candidates"]
        N1_2["Weekly Structure"]
    end

    subgraph SG2["12-Week Relaxed"]
        N2_0["Deep Learning"]
        N2_1["Paper Reading"]
        N2_2["Projects"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2

linkStyle default stroke:#888,stroke-width:1.5px;
```

```mermaid
graph TD
    Assess[Self-Assessment] --> 4wk[4-Week Intensive]
    Assess --> 8wk[8-Week Standard]
    Assess --> 12wk[12-Week Relaxed]
    4wk --> Role[Role-Based Tracks]
    8wk --> Role
    12wk --> Role
    Role --> Company[Company-Specific Paths]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Which Plan Is Right for You?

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

## How to Use These Plans

1. **Assess your starting point.** Take the self-assessment at the beginning of each plan to identify gaps.
2. **Follow the schedule, but adapt.** If you already know a topic well, skim it and spend the saved time on weaker areas.
3. **Don't skip behavioral prep.** It matters at every company and is often the differentiator at the final round.
4. **Track your progress.** Each plan includes self-assessment checkpoints — use them honestly.
5. **Practice out loud.** For system design and behavioral questions, rehearse explaining your answers verbally.

## Plan Overview

### [4-Week Intensive Plan](4-week-plan.md)

A high-intensity, day-by-day schedule for candidates with interviews coming up soon. Assumes some prior ML background. Covers the essentials with maximum efficiency.

**Time commitment:** 5-6 hours/day, 7 days/week

[Start the 4-Week Plan :material-arrow-right:](4-week-plan.md){ .md-button .md-button--primary }

### [8-Week Standard Plan](8-week-plan.md)

The recommended plan for most candidates. Week-by-week structure with daily breakdowns. Allows time for deeper study, more practice problems, and spaced repetition.

**Time commitment:** 3-4 hours/day, 6 days/week (1 rest day)

[Start the 8-Week Plan :material-arrow-right:](8-week-plan.md){ .md-button .md-button--primary }

### [12-Week Relaxed Plan](12-week-plan.md)

For candidates who want to build from fundamentals or have limited daily study time. Week-by-week pace with extra time for reading papers, building projects, and reinforcing concepts.

**Time commitment:** 2-3 hours/day, 5-6 days/week

[Start the 12-Week Plan :material-arrow-right:](12-week-plan.md){ .md-button .md-button--primary }

## Core Topics Covered (All Plans)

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
- [Cheat Sheets](../resources/cheat-sheets.md) — Quick-reference summaries for last-minute review
- [Company Guides](../company-guides/index.md) — Company-specific interview formats and focus areas

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the recommended approach to structuring an ML interview study plan?", "options": ["Study topics randomly as they come up", "Follow a structured progression: assess gaps, prioritize based on interview timeline and role requirements, allocate time realistically (consistent daily hours beat cramming), and iterate based on practice interview performance", "Study everything in alphabetical order", "Only study the night before interviews"], "correct": 1, "explanation": "Effective study plans follow a structured approach: (1) assess your current gaps (self-evaluate or do a diagnostic mock interview), (2) prioritize topics based on interview timeline (fundamentals first if 2+ months out, targeted prep if 2 weeks out) and role requirements (systems for MLE, theory for Research Scientist), (3) allocate time realistically (2 hours/day for 8 weeks beats 8 hours/day for 2 weeks due to spaced repetition and avoiding burnout), and (4) iterate based on feedback from practice interviews (if you struggled with system design, increase that allocation). Random studying or cramming leads to shallow knowledge that crumbles under interview pressure."}]'></div>
