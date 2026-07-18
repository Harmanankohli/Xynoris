---
title: "Company-Specific Study Paths"
tags:
  - study-plans
  - company-specific
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# Company-Specific Study Paths

## Company Focus Map

```mermaid
flowchart TB
    subgraph MAANG["Product ML"]
        Meta["Meta<br/>ML System Design"]
        Apple["Apple<br/>Product Sense"]
        Amazon["Amazon<br/>System Design"]
        Netflix["Netflix<br/>ML Engineering"]
    end
    subgraph Research["Research Labs"]
        Google["Google<br/>Coding + System Design"]
        OpenAI["OpenAI<br/>Research Depth"]
        Anthropic["Anthropic<br/>Safety + RL"]
    end
    subgraph Startup["Startup / AI"]
        StartupRole["Startup AI<br/>Practical GenAI"]
        AIEng["AI Engineer<br/>RAG + Agents"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## TL;DR

These study paths sequence the most relevant Xynoris content for a specific company's interview loop. Unlike time-based plans (4/8/12-week) that cover everything broadly, company-specific paths focus on what *that company* actually asks. Unlike company guides (which describe the interview process), these paths tell you **what to study and in what order**.

```mermaid
graph TD
    Gen[General ML Prep] --> FT[Foundational Topics]
    FT --> Big[Big Tech Paths]
    FT --> Lab[Research Lab Paths]
    FT --> Start[Startup Paths]
    Big --> Meta[Meta MLE]
    Big --> Google[Google MLE]
    Big --> Amazon[Amazon MLE]
    Big --> Apple[Apple MLE]
    Big --> MS[Microsoft MLE]
    Lab --> OpenAI[OpenAI]
    Lab --> Anth[Anthropic]
    Start --> SG[Startup Generalist]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## How These Differ from Other Plans

| | Time-Based Plans | Role-Based Tracks | Company-Specific Paths |
|---|---|---|---|
| **Organizes by** | Time available | Job role | Target company |
| **Scope** | Broad coverage | Role-tailored | Company-tailored |
| **Sequences** | Week by week | Topic by topic | Interview round by round |
| **Best for** | "I have 8 weeks" | "I'm targeting MLE" | "I'm interviewing at Meta" |

## Company × Interview Rounds

| Company | ML Coding | System Design | GenAI | Behavioral | DSA Coding |
|---------|-----------|---------------|-------|------------|------------|
| Meta | Medium | High (product sense) | Medium | High (leadership) | Medium |
| Google | Medium | High (Google-scale) | Medium | Medium (Googleyness) | High |
| Amazon | High | High (cost-aware) | Medium | Very High (LPs) | Medium |
| Apple | Medium | High (on-device) | Low | Medium | Medium |
| Microsoft | Medium | Medium | High (Azure/OpenAI) | Medium ("as appropriate") | Medium |
| Anthropic | High | Medium | Very High | High (values) | Low |
| OpenAI | High | Medium | Very High | Medium | High |
| Startups | Medium | Medium | High | Low (portfolio) | Low |

## Which Path Should I Use?

```mermaid
graph TD
    A[Which company?] --> B{Big Tech?}
    B -->|Yes| C{Which company?}
    B -->|AI Lab?| D{Which lab?}
    B -->|Startup?| E[Startup Generalist]
    C -->|Meta| F[Meta MLE]
    C -->|Google| G[Google MLE]
    C -->|Amazon| H[Amazon MLE]
    C -->|Apple| I[Apple MLE]
    C -->|Microsoft| J[Microsoft MLE]
    D -->|Anthropic| K[Anthropic]
    D -->|OpenAI| L[OpenAI]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Available Paths

- [Meta MLE](meta-mle.md) — E4–E6, product sense, metrics-driven, integrity emphasis
- [Google MLE](google-mle.md) — L4–L6, coding-heavy, math depth, Googleyness
- [Amazon MLE](amazon-mle.md) — L5–L6, LP stories, cost optimization, breadth
- [Apple MLE](apple-mle.md) — ICT3–ICT5, privacy-first, on-device ML, cross-functional
- [Microsoft MLE](microsoft-mle.md) — L61–L64, GenAI/Azure focus, "as appropriate" round
- [Anthropic](anthropic.md) — Research/Applied Engineer, safety, interpretability, take-home
- [OpenAI](openai.md) — Research/MTS, scaling laws, reasoning, research depth
- [Startup Generalist](startup-generalist.md) — Series A–C, breadth, shipping speed, portfolio

## How to Use These Paths

1. **Pick your target company** (or narrow to2–3 if undecided)
2. **Read the company guide first** — understand the interview process, rounds, and culture
3. **Follow the week-by-week plan** — each week links to specific Xynoris pages
4. **Adjust the timeline** — if you have more or fewer weeks, scale accordingly
5. **Use the "skip if short on time" markers** — prioritize high-impact content
6. **Practice mocks** — each path recommends specific mock interview pages

## Connections

- **Related:** [Company Guides](../../company-guides/index.md) — interview process and culture for each company
- **Related:** [Role-Based Tracks](../role-based-tracks.md) — paths organized by job role
- **Related:** [4-Week Plan](../4-week-plan.md) — time-based study plan
- **Related:** [8-Week Plan](../8-week-plan.md) — time-based study plan

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "How do company-specific study paths differ from time-based plans?",
    "options": [
      "They cover more topics",
      "They sequence content by the target company&#39;s interview rounds and priorities",
      "They are shorter",
      "They focus only on coding"
    ],
    "correct": 1,
    "explanation": "Company-specific paths are tailored to what a specific company actually asks in interviews, sequencing content by interview round rather than by week or topic."
  },
  {
    "question": "Which company places the highest emphasis on leadership principles in their interview?",
    "options": [
      "Google",
      "Meta",
      "Amazon",
      "Apple"
    ],
    "correct": 2,
    "explanation": "Amazon is known for their16 Leadership Principles, which dominate the behavioral rounds. Candidates should prepare8-10 stories covering all LPs."
  },
  {
    "question": "What should you read before starting a company-specific study path?",
    "options": [
      "The glossary",
      "The company guide for that company",
      "All comparison pages",
      "The DSA patterns section"
    ],
    "correct": 1,
    "explanation": "The company guide describes the interview process, rounds, and culture. Understanding this first helps you prioritize the right content in the study path."
  },
  {
    "question": "Which AI lab places the highest emphasis on safety and alignment knowledge in interviews?",
    "options": [
      "OpenAI",
      "Google DeepMind",
      "Anthropic",
      "Meta AI"
    ],
    "correct": 2,
    "explanation": "Anthropic&#39;s core mission is AI safety. Safety/alignment reasoning is expected in every answer, and interpretability knowledge is strongly valued."
  },
  {
    "question": "What is the recommended study plan length for startup interviews?",
    "options": [
      "4 weeks",
      "8 weeks",
      "3 weeks",
      "12 weeks"
    ],
    "correct": 2,
    "explanation": "Startup paths use a 3-week plan because startups move faster and prioritize breadth and shipping ability over deep specialization."
  }
]'></div>
