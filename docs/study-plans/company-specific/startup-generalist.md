---
title: "AI Startup Generalist Study Path"
tags:
  - study-plans
  - company-specific
  - startups
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# AI Startup Generalist Study Path

=== "Interview Process"
    ## TL;DR
    
    A 3-week guided study plan for ML/AI roles at Series A–C startups and AI-native companies (Cursor, Scale AI, Perplexity, Cohere, etc.). Startups want **generalists who can ship** — breadth matters more than depth, portfolio/GitHub matters more than pedigree, and "build something" rounds are common. Cost awareness is critical (startups can't afford GPU waste).
    
    ???+ eli5 "🧸 Explain Like I'm 5"
        Startup ML interviews care less about acing algorithmic puzzles and more about whether you can build and ship real things quickly. A strong GitHub portfolio with working projects often matters as much as interview performance. "Build something" take-home rounds are common — they want to see your judgment under realistic conditions. Cost-consciousness is a filter: a candidate who proposes a $50K/month GPU setup for a startup that can't afford it signals a mismatch.

```mermaid
graph TD
    ML[ML Fundamentals<br/>Week 1] --> Prod[Production Patterns<br/>Week 2]
    Gen[GenAI Breadth<br/>Week 1] --> Prod
    Code[Coding<br/>Week 1] --> Agents[Agent Building<br/>Week 2]
    Prod --> Co[Company-Specific<br/>Week 3]
    Agents --> Co
    Co --> Beh[Behavioral<br/>Week 3]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "What to Study"
    ## Interview Style
    
    | Aspect | Big Tech | Startups |
    |--------|----------|----------|
    | Structure | Standardized rounds | Less structured, varies by company |
    | Coding | LeetCode mediums/hards | Practical coding, take-homes, "build something" |
    | System Design | FAANG-scale frameworks | Practical trade-offs, cost-aware |
    | Behavioral | STAR stories, LPs | "Tell me about a time you shipped under uncertainty" |
    | Differentiator | Depth in one area | Breadth across the stack |
    | Portfolio | Nice to have | Critical differentiator |
    
    ## Week 1 — Breadth (Startups Want Generalists)
    
    **Goal:** Cover the essential ML and GenAI breadth.
    
    ### ML Fundamentals (2 hours/day)
    
    1. [Supervised Learning](../../ml-fundamentals/index.md) — core concepts
    2. [Linear Regression](../../ml-fundamentals/supervised-learning/linear-regression.md)
    3. [Logistic Regression](../../ml-fundamentals/supervised-learning/logistic-regression.md)
    4. [Gradient Boosting](../../ml-fundamentals/supervised-learning/gradient-boosting.md)
    5. [Evaluation Metrics](../../ml-fundamentals/evaluation-metrics/classification-metrics.md)
    6. [Bias-Variance Tradeoff](../../ml-fundamentals/bias-variance-tradeoff.md)
    
    ### GenAI (2 hours/day)
    
    1. [RAG Fundamentals](../../genai/rag/rag-fundamentals.md)
    2. [Chunking Strategies](../../genai/rag/chunking-strategies.md)
    3. [Agent Architectures](../../genai/agentic-systems/agent-architectures.md)
    4. [Production Patterns](../../genai/production-patterns/index.md)
    5. [Structured Output](../../genai/production-patterns/structured-output.md)
    
    ### DSA Coding (2 hours/day)
    
    Startups rarely ask hard problems — focus on mediums:
    
    1. [Arrays & Hashing](../../coding/dsa-patterns/arrays-and-hashing/index.md)
    2. [Two Pointers](../../coding/dsa-patterns/two-pointers/index.md)
    3. [Sliding Window](../../coding/dsa-patterns/sliding-window/index.md)
    4. [Trees](../../coding/dsa-patterns/trees/index.md)
    5. [Graphs](../../coding/dsa-patterns/graphs/index.md)
    
    ## Week 2 — Build & Ship
    
    **Goal:** Practical skills — building and deploying systems.
    
    ### Production Patterns (2 hours/day)
    
    1. [Streaming Architecture](../../genai/production-patterns/streaming-architecture.md)
    2. [LLM Observability](../../genai/production-patterns/llm-observability.md)
    3. [Model Routing](../../genai/production-patterns/model-routing.md)
    4. [Caching Strategies](../../genai/production-patterns/caching-strategies.md)
    
    ### System Design (2 hours/day)
    
    Focus on practical trade-offs, not FAANG-scale:
    
    1. [Design Framework](../../ml-system-design/design-framework.md)
    2. [RAG Enterprise Search](../../ml-system-design/genai-case-studies/rag-enterprise-search.md)
    3. [LLM Gateway](../../ml-system-design/genai-case-studies/llm-gateway.md)
    4. [Code Generation System](../../ml-system-design/genai-case-studies/code-generation-system.md)
    
    ### Agent Building (1 hour/day)
    
    1. [MCP Deep Dive](../../genai/agentic-systems/mcp-deep-dive.md)
    2. [MCP Server (from scratch)](../../coding/genai-from-scratch/mcp-server.md)
    3. [A2A Server (from scratch)](../../coding/genai-from-scratch/a2a-server.md)
    
    ### Career Prep (1 hour/day)
    
    1. [Take-Home Assignments](../../career/take-home-assignments.md)
    2. [Resume and Portfolio](../../career/resume-and-portfolio.md)
    
    ## Week 3 — Company-Specific Depth
    
    **Goal:** Tailor to your target companies.
    
    ### GenAI Comparisons (1 hour/day)
    
    1. [RAG vs. Fine-Tuning](../../genai/comparisons/rag-vs-fine-tuning.md)
    2. [Open vs. Closed Models](../../genai/comparisons/open-vs-closed-models.md)
    3. [Agents vs. Pipelines](../../genai/comparisons/agents-vs-pipelines.md)
    
    ### Company-Specific (2 hours/day)
    
    Pick the most relevant company guide:
    
    1. [Perplexity](../../company-guides/perplexity.md)
    2. [Cursor](../../company-guides/cursor.md)
    3. [Scale AI](../../company-guides/scale-ai.md)
    4. [Cohere](../../company-guides/cohere.md)
    5. [AI Startups](../../company-guides/ai-startups.md)
    
    ### Behavioral (2 hours/day)
    
    1. [STAR Method](../../behavioral/star-method.md)
    2. [Common Questions](../../behavioral/common-questions.md)
    3. Practice startup-flavored stories: "Tell me about a time you shipped something under uncertainty"
    
    ### Portfolio Polish (1 hour/day)
    
    - Review and clean up GitHub projects
    - Ensure2–3 projects demonstrate end-to-end ML/GenAI skills
    - Prepare to discuss trade-offs and decisions in each project
    
    !!! tip "Startup-Specific Interview Tips"
        - **Portfolio/GitHub matters more than pedigree.** Show you can build things.
        - **Demonstrate you can ship.** Talk about projects you've shipped, not just studied.
        - **Show breadth across the stack.** Data → model → serving → monitoring.
        - **Cost awareness is critical.** Startups can't afford GPU waste — be ready to discuss cost optimization.

=== "Tips & Culture"
    ## Connections
    
    - **Related:** [Role-Based Tracks](../role-based-tracks.md)
    - **Related:** [AI Startups Guide](../../company-guides/ai-startups.md)
    - **Related:** [Resume and Portfolio](../../career/resume-and-portfolio.md)
    
    ## Knowledge Check
    
    <div class="quiz" data-questions='[
      {
        "question": "What do startups value most in ML/AI candidates?",
        "options": [
          "Deep specialization in one area",
          "Breadth across the stack and ability to ship quickly",
          "Only DSA skills",
          "Only system design knowledge"
        ],
        "correct": 1,
        "explanation": "Startups want generalists who can work across the full stack (data → model → serving) and ship products quickly, not specialists who only do one thing."
      },
      {
        "question": "Why is the study plan3 weeks instead of4?",
        "options": [
          "There is less content to cover",
          "Startups move faster — shorter prep cycles match their hiring pace",
          "3 weeks is the maximum anyone should study",
          "Startup interviews are easier"
        ],
        "correct": 1,
        "explanation": "Startups hire faster than big tech. A3-week plan matches the faster hiring cycle and focuses on breadth over depth."
      },
      {
        "question": "What is the most important differentiator for startup interviews?",
        "options": [
          "LeetCode ranking",
          "Portfolio/GitHub projects demonstrating end-to-end ML/GenAI skills",
          "University pedigree",
          "Years of experience"
        ],
        "correct": 1,
        "explanation": "Startups care about what you can build. A strong portfolio showing end-to-end projects (data → model → deployment) is more valuable than credentials."
      },
      {
        "question": "What DSA level should you prepare for startup coding interviews?",
        "options": [
          "Only hard LeetCode problems",
          "Medium LeetCode — startups rarely ask hards",
          "No coding questions",
          "Only easy problems"
        ],
        "correct": 1,
        "explanation": "Startup coding interviews typically focus on medium-difficulty problems. They care more about practical coding ability and problem-solving than algorithmic tricks."
      },
      {
        "question": "Why is cost awareness particularly important for startup interviews?",
        "options": [
          "Startups don&#39;t use GPUs",
          "Startups have limited budgets and can&#39;t afford GPU waste — cost optimization is critical",
          "Cost is not relevant to startups",
          "Only big tech cares about cost"
        ],
        "correct": 1,
        "explanation": "Startups operate with tight budgets. Demonstrating awareness of GPU costs, model efficiency, and cost-effective serving solutions shows you understand startup constraints."
      }
    ]'></div>

## Interview Style

| Aspect | Big Tech | Startups |
|--------|----------|----------|
| Structure | Standardized rounds | Less structured, varies by company |
| Coding | LeetCode mediums/hards | Practical coding, take-homes, "build something" |
| System Design | FAANG-scale frameworks | Practical trade-offs, cost-aware |
| Behavioral | STAR stories, LPs | "Tell me about a time you shipped under uncertainty" |
| Differentiator | Depth in one area | Breadth across the stack |
| Portfolio | Nice to have | Critical differentiator |

```mermaid
timeline
    title Startup 3-Week Plan
    Week 1 : Breadth & GenAI
    Week 2 : Build & Ship
    Week 3 : Company-Specific Depth
```

## Week 1 — Breadth (Startups Want Generalists)

**Goal:** Cover the essential ML and GenAI breadth.

### ML Fundamentals (2 hours/day)

1. [Supervised Learning](../../ml-fundamentals/index.md) — core concepts
2. [Linear Regression](../../ml-fundamentals/supervised-learning/linear-regression.md)
3. [Logistic Regression](../../ml-fundamentals/supervised-learning/logistic-regression.md)
4. [Gradient Boosting](../../ml-fundamentals/supervised-learning/gradient-boosting.md)
5. [Evaluation Metrics](../../ml-fundamentals/evaluation-metrics/classification-metrics.md)
6. [Bias-Variance Tradeoff](../../ml-fundamentals/bias-variance-tradeoff.md)

### GenAI (2 hours/day)

1. [RAG Fundamentals](../../genai/rag/rag-fundamentals.md)
2. [Chunking Strategies](../../genai/rag/chunking-strategies.md)
3. [Agent Architectures](../../genai/agentic-systems/agent-architectures.md)
4. [Production Patterns](../../genai/production-patterns/index.md)
5. [Structured Output](../../genai/production-patterns/structured-output.md)

### DSA Coding (2 hours/day)

Startups rarely ask hard problems — focus on mediums:

1. [Arrays & Hashing](../../coding/dsa-patterns/arrays-and-hashing/index.md)
2. [Two Pointers](../../coding/dsa-patterns/two-pointers/index.md)
3. [Sliding Window](../../coding/dsa-patterns/sliding-window/index.md)
4. [Trees](../../coding/dsa-patterns/trees/index.md)
5. [Graphs](../../coding/dsa-patterns/graphs/index.md)

## Week 2 — Build & Ship

**Goal:** Practical skills — building and deploying systems.

### Production Patterns (2 hours/day)

1. [Streaming Architecture](../../genai/production-patterns/streaming-architecture.md)
2. [LLM Observability](../../genai/production-patterns/llm-observability.md)
3. [Model Routing](../../genai/production-patterns/model-routing.md)
4. [Caching Strategies](../../genai/production-patterns/caching-strategies.md)

### System Design (2 hours/day)

Focus on practical trade-offs, not FAANG-scale:

1. [Design Framework](../../ml-system-design/design-framework.md)
2. [RAG Enterprise Search](../../ml-system-design/genai-case-studies/rag-enterprise-search.md)
3. [LLM Gateway](../../ml-system-design/genai-case-studies/llm-gateway.md)
4. [Code Generation System](../../ml-system-design/genai-case-studies/code-generation-system.md)

### Agent Building (1 hour/day)

1. [MCP Deep Dive](../../genai/agentic-systems/mcp-deep-dive.md)
2. [MCP Server (from scratch)](../../coding/genai-from-scratch/mcp-server.md)
3. [A2A Server (from scratch)](../../coding/genai-from-scratch/a2a-server.md)

### Career Prep (1 hour/day)

1. [Take-Home Assignments](../../career/take-home-assignments.md)
2. [Resume and Portfolio](../../career/resume-and-portfolio.md)

## Week 3 — Company-Specific Depth

**Goal:** Tailor to your target companies.

### GenAI Comparisons (1 hour/day)

1. [RAG vs. Fine-Tuning](../../genai/comparisons/rag-vs-fine-tuning.md)
2. [Open vs. Closed Models](../../genai/comparisons/open-vs-closed-models.md)
3. [Agents vs. Pipelines](../../genai/comparisons/agents-vs-pipelines.md)

### Company-Specific (2 hours/day)

Pick the most relevant company guide:

1. [Perplexity](../../company-guides/perplexity.md)
2. [Cursor](../../company-guides/cursor.md)
3. [Scale AI](../../company-guides/scale-ai.md)
4. [Cohere](../../company-guides/cohere.md)
5. [AI Startups](../../company-guides/ai-startups.md)

### Behavioral (2 hours/day)

1. [STAR Method](../../behavioral/star-method.md)
2. [Common Questions](../../behavioral/common-questions.md)
3. Practice startup-flavored stories: "Tell me about a time you shipped something under uncertainty"

### Portfolio Polish (1 hour/day)

- Review and clean up GitHub projects
- Ensure2–3 projects demonstrate end-to-end ML/GenAI skills
- Prepare to discuss trade-offs and decisions in each project

!!! tip "Startup-Specific Interview Tips"
    - **Portfolio/GitHub matters more than pedigree.** Show you can build things.
    - **Demonstrate you can ship.** Talk about projects you've shipped, not just studied.
    - **Show breadth across the stack.** Data → model → serving → monitoring.
    - **Cost awareness is critical.** Startups can't afford GPU waste — be ready to discuss cost optimization.

## Connections

- **Related:** [Role-Based Tracks](../role-based-tracks.md)
- **Related:** [AI Startups Guide](../../company-guides/ai-startups.md)
- **Related:** [Resume and Portfolio](../../career/resume-and-portfolio.md)

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What do startups value most in ML/AI candidates?",
    "options": [
      "Deep specialization in one area",
      "Breadth across the stack and ability to ship quickly",
      "Only DSA skills",
      "Only system design knowledge"
    ],
    "correct": 1,
    "explanation": "Startups want generalists who can work across the full stack (data → model → serving) and ship products quickly, not specialists who only do one thing."
  },
  {
    "question": "Why is the study plan3 weeks instead of4?",
    "options": [
      "There is less content to cover",
      "Startups move faster — shorter prep cycles match their hiring pace",
      "3 weeks is the maximum anyone should study",
      "Startup interviews are easier"
    ],
    "correct": 1,
    "explanation": "Startups hire faster than big tech. A3-week plan matches the faster hiring cycle and focuses on breadth over depth."
  },
  {
    "question": "What is the most important differentiator for startup interviews?",
    "options": [
      "LeetCode ranking",
      "Portfolio/GitHub projects demonstrating end-to-end ML/GenAI skills",
      "University pedigree",
      "Years of experience"
    ],
    "correct": 1,
    "explanation": "Startups care about what you can build. A strong portfolio showing end-to-end projects (data → model → deployment) is more valuable than credentials."
  },
  {
    "question": "What DSA level should you prepare for startup coding interviews?",
    "options": [
      "Only hard LeetCode problems",
      "Medium LeetCode — startups rarely ask hards",
      "No coding questions",
      "Only easy problems"
    ],
    "correct": 1,
    "explanation": "Startup coding interviews typically focus on medium-difficulty problems. They care more about practical coding ability and problem-solving than algorithmic tricks."
  },
  {
    "question": "Why is cost awareness particularly important for startup interviews?",
    "options": [
      "Startups don&#39;t use GPUs",
      "Startups have limited budgets and can&#39;t afford GPU waste — cost optimization is critical",
      "Cost is not relevant to startups",
      "Only big tech cares about cost"
    ],
    "correct": 1,
    "explanation": "Startups operate with tight budgets. Demonstrating awareness of GPU costs, model efficiency, and cost-effective serving solutions shows you understand startup constraints."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="startup-generalist" data-cards='[{"front": "What distinguishes startup ML interviews from big tech?", "back": "Broader scope, less rigid format, more focus on versatility and ownership. Startups want generalists who can handle the full ML lifecycle."}, {"front": "What is the typical interview format at ML startups?", "back": "2-4 rounds: coding, ML generalist discussion, system design, and founder/CEO chat for culture fit. Process is usually faster."}, {"front": "What should you emphasize in startup ML interviews?", "back": "Full-stack ML skills: data collection, model development, deployment, monitoring, and iteration. End-to-end ownership is highly valued."}, {"front": "Why are startups interested in cost-awareness?", "back": "Startups operate with tight budgets. Demonstrating awareness of GPU costs, model efficiency, and cost-effective serving solutions shows understanding of startup constraints."}, {"front": "What behavioral questions are common at startups?", "back": "Questions about your favorite ML project, why ML, what you would build with unlimited resources, and how you handle ambiguity with limited direction."}, {"front": "How does startup generalist prep differ from big tech prep?", "back": "Focus on breadth across the ML stack rather than depth in specific areas. End-to-end project experience is more valuable than deep theory knowledge."}]'></div>
