---
title: "Mock Interview Walkthroughs"
tags:
  - ml-system-design
  - mock-interviews
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Mock Interview Walkthroughs

Timed, step-by-step scripts simulating real ML system design interviews — 30-minute and 45-minute formats. Practice with a timer, record yourself, and compare against the scripts to identify gaps.

---

## How to Use These Walkthroughs

### Practice Protocol

```text
Step 1: Pick a scenario (start with 30-min if new to system design)
Step 2: Set a timer for the exact duration
Step 3: Talk out loud — record yourself (audio or video)
Step 4: Walk through the script section by section, pausing the timer between sections
Step 5: Compare your response against the "Good" and "Average" examples
Step 6: Note where you diverged — those are your improvement areas
Step 7: Re-practice the same scenario after 1 week
```

### What to Look For When Reviewing Your Recording

| Dimension | Strong Signal | Weak Signal |
|-----------|--------------|-------------|
| **Clarification** | Asks 4-6 targeted questions before designing | Jumps straight to architecture |
| **Structure** | Follows a clear framework (metrics → data → model → serving → eval) | Rambling, no clear progression |
| **Depth** | Discusses tradeoffs, alternatives, and justifications | States solutions without reasoning |
| **Breadth** | Covers the full stack (data, model, serving, monitoring) | Only discusses the model |
| **Production awareness** | Mentions latency, caching, fallback, monitoring | Only discusses offline ML |
| **Communication** | Concise, uses diagrams/tables, checks in with interviewer | Monologuing, unclear structure |

### Timing Discipline

The biggest mistake in system design interviews is **running out of time**. Practice with a real timer. If you're still on metrics at minute 12 in a 30-minute interview, you need to move faster.

**Rule of thumb**: Spend proportionally more time on the areas the interviewer engages with. If they ask deep follow-ups on model architecture, spend more time there. If they say "okay, move on," accelerate.

---

## 30-Minute vs 45-Minute Format

### When Companies Use Which

| Format | Typical Companies | Typical Level | Depth Expected |
|--------|-------------------|---------------|----------------|
| **30-minute** | Meta, Amazon, startups | Mid-level (L4/E4) | Breadth over depth — cover all phases, hit the key decisions |
| **45-minute** | Google, Netflix, senior roles | Senior (L5/E5+) | Depth in 2-3 areas — interviewer will probe deeply on your choices |

### How Depth Changes

| Phase | 30-Min (Expected Depth) | 45-Min (Expected Depth) |
|-------|------------------------|------------------------|
| **Clarification** | 3-4 key questions | 5-7 questions, explore edge cases |
| **Metrics** | Define offline + online metrics | Full metric hierarchy with tradeoffs and guardrails |
| **Data** | List data sources and key features | Feature engineering strategy, freshness, feature store design |
| **Model** | Propose architecture with justification | Discuss alternatives, training details, loss functions, multi-stage design |
| **Serving** | High-level architecture + latency budget | Detailed pipeline, caching layers, fallback, graceful degradation |
| **Evaluation** | A/B testing + monitoring | Offline eval, online eval, monitoring, feedback loops, continuous improvement |

### Time Allocation Rules

**30-minute format** (every minute counts):
- Minutes 0-3: Clarification (don't skip, but be fast)
- Minutes 3-8: Metrics (define and move on)
- Minutes 8-15: Data & Features (the foundation)
- Minutes 15-22: Model Architecture (the core)
- Minutes 22-27: Serving & Infrastructure (production reality)
- Minutes 27-30: Evaluation & Monitoring (close strong)

**45-minute format** (more room to breathe):
- Minutes 0-5: Clarification (explore edge cases)
- Minutes 5-10: Metrics (decompose and discuss tradeoffs)
- Minutes 10-18: Data (sources, labeling, feature engineering)
- Minutes 18-25: Features (detailed feature design)
- Minutes 25-33: Model (architecture, training, alternatives)
- Minutes 33-40: Serving (detailed pipeline, caching, failure modes)
- Minutes 40-45: Evaluation & Monitoring (comprehensive plan)

---

## General Tips for ML System Design Interviews

### The Framework (8 Steps)

Every ML system design problem follows the same structure. Internalize this framework so you can apply it to any problem:

```mermaid
flowchart LR
    A["1. Clarify\nRequirements"] --> B["2. Define\nMetrics"]
    B --> C["3. Design\nData Strategy"]
    C --> D["4. Engineer\nFeatures"]
    D --> E["5. Select\nModel"]
    E --> F["6. Design\nServing"]
    F --> G["7. Plan\nEvaluation"]
    G --> H["8. Monitor\n& Iterate"]

    style A fill:#4A90D9,color:#fff
    style B fill:#50B86C,color:#fff
    style C fill:#E8A838,color:#fff
    style D fill:#D9534F,color:#fff
    style E fill:#9B59B6,color:#fff
    style F fill:#1ABC9C,color:#fff
    style G fill:#E67E22,color:#fff
    style H fill:#34495E,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Top 10 Interview Tips

1. **Clarify before designing**: Spend 2-3 minutes asking questions. This shows maturity and prevents building the wrong system.

2. **Start with metrics, not models**: Metrics define success. If you don't know what you're optimizing for, you can't choose the right model.

3. **Think in stages**: Most production systems use multi-stage pipelines (candidate gen → ranking → re-ranking). Don't propose a single model that does everything.

4. **Discuss tradeoffs**: Every design decision has tradeoffs. Mention alternatives and explain why you chose your approach.

5. **Break down latency**: Don't just say "it should be fast." Break down the latency budget into components (feature fetch, model inference, post-processing).

6. **Plan for failure**: What happens when the model service goes down? What about feature store failures? Graceful degradation is table stakes.

7. **Mention monitoring**: Models degrade silently. Discuss what you'd monitor (feature drift, model staleness, business metrics) and when you'd alert.

8. **Don't forget data quality**: Garbage in, garbage out. Discuss how you'd handle missing features, label noise, and data drift.

9. **Be honest about gaps**: If you don't know something, say so. "I'd need to research the best approach for X" is better than guessing wrong.

10. **Practice out loud**: System design interviews are verbal. Practice explaining your design out loud, not just in your head. Record yourself and listen back.

### Common Pitfalls to Avoid

| Pitfall | Why It's Bad | What to Do Instead |
|---------|-------------|-------------------|
| Jumping to a specific model | Shows you don't understand the problem | Clarify requirements first |
| Only discussing the model | Ignores 80% of the system | Cover data, serving, monitoring |
| Proposing deep learning for everything | Not always the best choice | Justify your model choice |
| Ignoring latency | Real systems have latency budgets | Break down the latency pipeline |
| No evaluation plan | How do you know it works? | Discuss offline + online evaluation |
| No monitoring | Models degrade silently | Discuss drift detection and alerting |
| Monologuing for 10 minutes | Interviewers want a conversation | Check in, ask if they want more depth |
| Running out of time | You miss critical phases | Practice with a timer |

---

## Mock Interview Index

### 30-Minute Walkthroughs

| # | Scenario | Key Concepts | Difficulty |
|---|----------|-------------|------------|
| 1 | [Movie Recommendation System](30-min-recommendation.md) | Two-tower models, candidate generation + ranking, collaborative filtering, feature stores | Medium |
| 2 | [Real-Time Fraud Detection](30-min-fraud-detection.md) | Imbalanced classification, real-time features, rules + ML ensemble, adversarial monitoring | Medium |
| 3 | [Social Media Feed Ranking](30-min-feed-ranking.md) | Multi-objective ranking, content diversity, creator ecosystem, well-being guardrails | Medium-Hard |

### 45-Minute Walkthroughs

| # | Scenario | Key Concepts | Difficulty |
|---|----------|-------------|------------|
| 4 | [E-Commerce Search Ranking](45-min-search-ranking.md) | Multi-stage retrieval, learning-to-rank, query understanding, position bias | Hard |
| 5 | [RAG Knowledge Assistant](45-min-rag-system.md) | Hybrid retrieval, chunking strategies, hallucination mitigation, access control | Hard |
| 6 | [AI Agent Platform](45-min-ai-agent.md) | Tool use, multi-turn reasoning, guardrails, escalation, continuous improvement | Hard |

---

## Suggested Practice Order

```mermaid
flowchart TB
    A["Start Here"] --> B["30-Min\nRecommendation"]
    B --> C["30-Min\nFraud Detection"]
    C --> D["30-Min\nFeed Ranking"]
    D --> E["45-Min\nSearch Ranking"]
    E --> F["45-Min\nRAG System"]
    F --> G["45-Min\nAI Agent"]

    B -->|"Core concepts"| C
    C -->|"Imbalanced data, real-time"| D
    D -->|"Multi-stage pipelines"| E
    E -->|"Retrieval + generation"| F
    F -->|"Agent architecture"| G

    style A fill:#95a5a6,color:#fff
    style B fill:#3498db,color:#fff
    style C fill:#3498db,color:#fff
    style D fill:#3498db,color:#fff
    style E fill:#e74c3c,color:#fff
    style F fill:#e74c3c,color:#fff
    style G fill:#e74c3c,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Why this order**:
- **Recommendation** is the most common interview topic — start here
- **Fraud Detection** introduces imbalanced data and real-time serving
- **Feed Ranking** combines recommendations with multi-objective optimization
- **Search Ranking** is the most technically deep traditional ML topic
- **RAG System** introduces GenAI patterns (retrieval + generation)
- **AI Agent** is the most complex — combines RAG, tool use, and multi-turn reasoning

---

## Additional Resources

- **[System Design Framework](../framework/index.md)** — The 8-step framework with deep dives on each step
- **[Recommendation Systems](../recommendation-systems/index.md)** — Deep dives on collaborative filtering, two-tower models, feed ranking
- **[Search & Ranking](../search-and-ranking/index.md)** — Deep dives on learning-to-rank, query understanding, hybrid search
- **[Trust & Safety](../trust-and-safety/index.md)** — Deep dives on fraud detection, spam detection, content moderation
- **[GenAI Production Systems](../genai-production-systems/index.md)** — Deep dives on RAG, guardrails, LLM evaluation, fine-tuning
- **[Company Architectures](../company-architectures/index.md)** — How Netflix, Uber, Airbnb, Spotify, and others design ML systems

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the main value of mock interview walkthroughs compared to reading case studies?", "options": ["They are shorter", "Mock interviews provide timed scripts showing exactly what to say and when, helping you practice the pacing, transitions, and depth calibration required in real interviews", "They cover different topics", "They are easier to memorize"], "correct": 1, "explanation": "Mock interviews provide timed walkthroughs (30-min or 45-min formats) with exact scripts showing what to say, when to pause for questions, how to transition between sections, and how to calibrate depth based on time remaining. Reading case studies teaches concepts; practicing with timed mocks teaches interview execution - how fast to speak, when to ask clarifying questions, how to handle interruptions, and how to close strong. This execution skill is what separates candidates who know the content from those who ace the interview."}]'></div>
