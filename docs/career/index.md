---
title: "Career Endgame"
tags:
  - career
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Career Endgame

Getting an ML job at a top company is a multi-stage process. You need to pass the resume screen, survive the technical interviews, and negotiate an offer that reflects your market value. This section covers the three critical stages between "I want an ML job" and "I have an offer."

---

## The Pipeline

```mermaid
flowchart LR
    A["Resume &\nPortfolio"] --> B["Phone\nScreen"]
    B --> C["Technical\nInterviews"]
    C --> D["Take-Home\nAssignment"]
    C --> E["Offer\nNegotiation"]
    D --> E

    style A fill:#4A90D9,color:#fff
    style B fill:#50B86C,color:#fff
    style C fill:#E8A838,color:#fff
    style D fill:#D9534F,color:#fff
    style E fill:#6A1B9A,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

Not every company uses every stage, but this covers the common path. The sections below cover each stage in depth.

---

## Stage 1: Resume & Portfolio

Your resume is the gatekeeper. A weak resume means you never get to demonstrate your skills in an interview. The ML resume has specific conventions that differ from general software engineering resumes.

**Key principles:**

- Lead with impact, not responsibilities. "Reduced inference latency by 40% through model quantization" beats "Worked on model optimization."
- Be honest about model scale. Do not claim you "built" a model if you fine-tuned a pre-trained one. Interviewers will probe.
- Your portfolio signal hierarchy: deployed project > open-source contribution > Kaggle > course certificates.

**Go deeper:** [Resume & Portfolio](resume-and-portfolio.md)

---

## Stage 2: Take-Home Assignments

Many companies — especially startups and mid-size companies — use take-home assignments as part of the interview process. The grading criteria are often different from what candidates expect.

**What graders actually score:**

1. Problem framing and understanding
2. Evaluation rigor (metrics, error analysis, edge cases)
3. Code quality and documentation
4. Model choice and approach (distant fourth)

The README is often more important than the model. A clear explanation of your approach, tradeoffs, and next steps signals senior-level thinking.

**Go deeper:** [Take-Home Assignments](take-home-assignments.md)

---

## Stage 3: Offer Negotiation

ML compensation has a specific structure that differs from general software engineering. Understanding the components — base salary, bonus, RSUs, refreshers, sign-on bonuses — and how they vary across companies is critical for effective negotiation.

**Key concepts:**

- Total compensation is what matters, not base salary alone.
- Competing offers are the single most powerful negotiation lever.
- Startup equity requires understanding 409A valuations, dilution, and liquidation preferences.
- Negotiation is expected — accepting the first offer without negotiation leaves money on the table.

**Go deeper:** [Offer Negotiation](offer-negotiation.md)

---

## Timeline: Typical Hiring Process

| Week | Activity |
|------|----------|
| 1–2 | Submit applications, get referrals, recruiter outreach |
| 2–3 | Recruiter screens, initial conversations |
| 3–4 | Technical phone screens |
| 4–6 | Onsite interviews (may be multiple companies in parallel) |
| 6–8 | Take-home assignments (if applicable) |
| 7–10 | Offers, negotiation, decision |

**Total**: 6–10 weeks from first application to signed offer. Running 3–5 processes in parallel is common and recommended — competing offers strengthen your negotiating position.

---

```mermaid
flowchart LR
    ROOT["Career Endgame"]

    subgraph SG0["Resume & Portfolio"]
        N0_0["Impact Bullets"]
        N0_1["Project Selection"]
    end

    subgraph SG1["Take-Home Assignments"]
        N1_0["Problem Framing"]
        N1_1["Code Quality"]
        N1_2["Documentation"]
    end

    subgraph SG2["Offer Negotiation"]
        N2_0["Base Salary"]
        N2_1["RSUs"]
        N2_2["Competing Offers"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Common Mistakes

- **Applying to one company at a time.** Run multiple processes in parallel. It takes the same effort per application but gives you leverage.
- **Neglecting the resume.** Spending 100 hours on LeetCode and 1 hour on your resume is a bad tradeoff. The resume gets you the interview; the interview gets you the offer.
- **Accepting the first offer.** Almost every company expects negotiation. Not negotiating signals that you do not know your market value.
- **Ignoring the take-home.** Candidates often spend 8 hours on a take-home and 10 minutes on the README. Flip that ratio — the README is the deliverable.
- **Not preparing for behavioral rounds.** Technical skills get you through the door. Behavioral skills determine your level and compensation.

## Connections

<div class="topic-nav" data-graph='{"current":{"id":"career","label":"Career","url":"./"},"next":[{"id":"resume","label":"Resume &amp; Portfolio","url":"resume-and-portfolio.md","desc":"ML resume writing and portfolio building"},{"id":"take-home","label":"Take-Home Assignments","url":"take-home-assignments.md","desc":"Grading, time-boxing, worked examples"},{"id":"negotiation","label":"Offer Negotiation","url":"offer-negotiation.md","desc":"ML comp structure and negotiation"},{"id":"role-tracks","label":"Role-Based Tracks","url":"../study-plans/role-based-tracks.md","desc":"Different roles, different pipelines"}]}'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the career section emphasize non-technical skills alongside ML fundamentals?", "options": ["Non-technical skills are easier to teach", "Because landing and succeeding in ML roles requires negotiation skills, communication ability, resume crafting, and take-home execution - technical depth alone is not sufficient for career success", "Technical skills do not matter", "Companies do not evaluate non-technical skills"], "correct": 1, "explanation": "Technical depth is necessary but not sufficient for ML career success. You need: (1) resume and portfolio skills to get interviews (many strong candidates are filtered out due to poor resumes), (2) interview execution skills to convert technical knowledge into offers (knowing concepts vs. explaining them clearly under time pressure), (3) negotiation skills to maximize compensation (poor negotiation can cost $100K+ over 4 years), and (4) take-home execution to demonstrate autonomous work quality. The career section addresses the full lifecycle from resume to offer to success in the role."}]'></div>
