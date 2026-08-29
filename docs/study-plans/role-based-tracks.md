---
title: "Role-Based Study Tracks"
tags:
  - study-plans
  - career-tracks
  - "difficulty: intermediate"
last_reviewed: 2026-08
---

# Role-Based Study Tracks

Different ML roles have fundamentally different interview loops. A Research Engineer at a frontier lab faces a completely different bar than an AI Engineer at a startup. This page defines four common ML career tracks, maps each to its interview shape, and gives you a section-by-section priority guide over the entire Xynoris curriculum.

Use this to focus your preparation — do not try to study everything equally. The goal is to be excellent at what your target role tests, and competent at the rest.

    ???+ eli5 "🧸 Explain Like I'm 5"
        Different ML roles test very different things: a Research Engineer at a frontier lab needs deep math and ability to discuss papers; an ML Engineer at a product company needs system design and feature engineering; an AI Engineer at a startup needs to ship fast with broad GenAI knowledge. This page maps each role to its interview shape so you can focus your limited study time on the areas that actually matter for your target job.

```mermaid
graph TD
    ML[ML Fundamentals] --> Core[Cross-Track Foundations]
    Code[Coding & DSA] --> Core
    SD[System Design Basics] --> Core
    Beh[Behavioral] --> Core
    Core --> MLE[ML Engineer]
    Core --> AS[Applied Scientist]
    Core --> RE[Research Engineer]
    Core --> AIE[AI Engineer]
    MLE --> SysDeep[System Design Deep]
    AS --> Math[Math & Causal Inf.]
    RE --> Research[ML Research Depth]
    AIE --> GenAI[GenAI & Agents]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "By Track"
    ## Track Overview
    
    | Track | Typical Title | Primary Employers | Interview Weight |
    |-------|---------------|-------------------|-----------------|
    | ML Engineer (Product ML) | ML Engineer, Software Engineer (ML) | FAANG, large tech | System design, coding, ML fundamentals |
    | Applied Scientist / DS-ML | Applied Scientist, Data Scientist (ML) | Amazon, Microsoft, research orgs | Math, experimentation, product sense, causal inference |
    | Research Engineer | Research Engineer, Scientist | Frontier labs (OpenAI, Anthropic, DeepMind, xAI) | ML research depth, from-scratch coding, reasoning/RL |
    | AI Engineer | AI Engineer, Full-Stack AI | Startups, GenAI companies | Agents, RAG, evals, production patterns, practical coding |
    
    ---
    
    ## Track 1: ML Engineer (Product ML)
    
    ### Role Definition
    
    ML Engineers build and deploy ML systems that serve real users. You own the full lifecycle: data pipelines, feature engineering, model training, serving infrastructure, monitoring, and iteration. The role is engineering-first with ML depth — you need to understand algorithms well enough to make the right tradeoffs, but the job is building systems, not publishing papers.
    
    **Typical interview loop**: Coding (2 rounds) + ML system design (1–2 rounds) + ML fundamentals (1 round) + behavioral.
    
    ### Section-by-Section Priority Map
    
    | Section | Priority | Focus Areas |
    |---------|----------|-------------|
    | **Coding / DSA** | **Must-do** | Arrays, trees, graphs, DP, binary search — complete 150+ problems |
    | **ML Fundamentals** | **Must-do** | Bias-variance, regularization, cross-validation, evaluation metrics, feature engineering |
    | **Deep Learning** | **Should-do** | Transformers, training practices, optimization, modern vision backbones — focus on practical knowledge |
    | **ML System Design** | **Must-do** | Recommendation systems, search ranking, fraud detection, ads — practice 10+ case studies |
    | **GenAI / LLM** | **Should-do** | RAG, prompt engineering, context engineering, LLM serving, production patterns, MCP/A2A agent protocols, agentic systems, [LLM Security](../genai/security/index.md), [AI Engineering](../genai/ai-engineering/index.md) — growing importance |
    | **Data-Centric AI** | **Should-do** | [Data Quality](../ml-fundamentals/data-centric-ai/data-quality-methodology.md), [Error Taxonomy](../ml-fundamentals/data-centric-ai/error-taxonomy-debugging.md) — practical data improvement |
    | **Model Compression** | **Nice-to-have** | [Quantization Pipeline](../deep-learning/model-compression/quantization-pipeline.md), [Edge Deployment](../deep-learning/model-compression/edge-deployment.md) — for edge/mobile roles |
    | **Math Foundations** | **Should-do** | Probability, linear algebra basics, gradient computation — focus on what comes up in interviews |
    | **Behavioral** | **Must-do** | 5+ STAR stories covering ownership, impact, collaboration |
    | **NLP** | **Skip** (unless NLP role) | Focus on fundamentals only if the role is NLP-specific |
    | **Coding from Scratch** | **Should-do** | Implement linear regression, logistic regression, neural net, k-means |
    | **Career** | **Must-do** | Resume, portfolio, offer negotiation |
    
    ### Study Plan Pointers
    
    - **4-week plan**: Follow weeks 1–3 (ML fundamentals + coding), skip deep NLP/GenAI unless your role requires it. Spend week 4 on system design case studies.
    - **8-week plan**: Follow fully, but compress the GenAI section and expand system design practice. Add [MCP/A2A Protocols](../genai/agentic-systems/mcp-a2a-protocols.md) and [Coding Agents](../genai/agentic-systems/coding-agents.md) to your agentic systems study.
    - **12-week plan**: Ideal timeline — follow fully with extra system design practice in weeks 8–10.
    
    ---
    
    ## Track 2: Applied Scientist / DS-ML
    
    ### Role Definition
    
    Applied Scientists sit at the intersection of research and engineering. The role emphasizes rigorous experimentation, statistical methodology, and causal reasoning over pure software engineering. Amazon's Applied Scientist role is the archetype — you design experiments, run A/B tests, build models, and communicate results to stakeholders. The coding bar is lower than ML Engineer, but the math and experimentation bar is higher.
    
    **Typical interview loop**: Coding (1–2 rounds) + ML fundamentals + statistics/experimentation (1–2 rounds) + system design (1 round) + behavioral (often leadership principles at Amazon).
    
    ### Section-by-Section Priority Map
    
    | Section | Priority | Focus Areas |
    |---------|----------|-------------|
    | **Math Foundations** | **Must-do** | Probability, hypothesis testing, estimation theory, Bayesian inference, linear algebra |
    | **ML Fundamentals** | **Must-do** | All supervised/unsupervised methods, evaluation metrics, causal inference, feature engineering, [Data-Centric AI](../ml-fundamentals/data-centric-ai/index.md) |
    | **Coding / DSA** | **Should-do** | Medium LeetCode — focus on arrays, strings, hash maps, basic DP. 100+ problems sufficient |
    | **ML System Design** | **Should-do** | Recommendation systems, A/B testing infrastructure, experimentation platforms |
    | **Deep Learning** | **Should-do** | Transformers, transfer learning, meta-learning, multi-task learning — practical knowledge, not research depth |
    | **GenAI / LLM** | **Should-do** | RAG basics, LLM evaluation, prompt engineering — growing in importance |
    | **Behavioral** | **Must-do** | STAR stories emphasizing data-driven decisions, experimentation, stakeholder communication |
    | **Causal Inference** | **Must-do** | Causal inference fundamentals, uplift modeling — this is a differentiator for this track |
    | **Career** | **Must-do** | Resume, portfolio, offer negotiation |
    
    ### Study Plan Pointers
    
    - **4-week plan**: Week 1 (ML fundamentals), Week 2 (math deep dive — probability, hypothesis testing, estimation), Week 3 (coding + system design), Week 4 (behavioral + review).
    - **8-week plan**: Follow fully, but spend extra time on math foundations and causal inference. Compress GenAI/LLM.
    - **12-week plan**: Ideal — follow fully with dedicated time for causal inference and experimentation design.
    
    ---
    
    ## Track 3: Research Engineer (Frontier Lab)
    
    ### Role Definition
    
    Research Engineers at frontier labs (OpenAI, Anthropic, DeepMind, xAI, Google DeepMind) build the systems that train and serve frontier models. The role requires deep understanding of ML research — you should be able to read papers, implement novel architectures, debug training runs, and reason about scaling laws. The coding bar is high (hard LeetCode + from-scratch ML implementation), and the ML depth bar is the highest of any track.
    
    **Typical interview loop**: Coding (2 rounds) + ML research depth (1–2 rounds) + system design (1 round) + alignment/safety (1 round, at safety-focused labs) + behavioral.

    For long-term capability rather than only interview coverage, pair this track with the [Zero-to-Frontier Builder Track](zero-to-frontier.md) and [Research Practice](../research-practice/index.md). The evidence that matters is a record of tested implementations, controlled experiments, reproductions, and clear technical writing—not a topic checklist.
    
    ### Section-by-Section Priority Map
    
    | Section | Priority | Focus Areas |
    |---------|----------|-------------|
    | **Coding / DSA** | **Must-do** | Hard LeetCode — 200+ problems. Graphs, DP, advanced data structures |
    | **Coding from Scratch** | **Must-do** | Implement attention, transformer block, training loop, LoRA, BPE tokenizer, DPO loss, reward model |
    | **Deep Learning** | **Must-do** | All architectures, training practices, optimization, RL completeness ([RL Fundamentals](../deep-learning/reinforcement-learning/rl-fundamentals.md), [Policy Gradient Methods](../deep-learning/reinforcement-learning/policy-gradient-methods.md), [PPO](../deep-learning/reinforcement-learning/ppo.md)) — deep understanding required |
    | **GenAI / LLM** | **Must-do** | LLM internals (KV cache, MoE, positional encodings, state space models, diffusion language models, hybrid architectures), reasoning (latent reasoning, agentic RL), post-training, pre-training, [Alignment](../genai/alignment/index.md) (including [Deceptive Alignment](../genai/alignment/deceptive-alignment.md), [Frontier Safety Frameworks](../genai/alignment/frontier-safety-frameworks.md)), [Model Compression](../deep-learning/model-compression/index.md) |
    | **ML Fundamentals** | **Should-do** | Core concepts, evaluation metrics, uncertainty quantification, probabilistic foundations |
    | **Math Foundations** | **Must-do** | Linear algebra, calculus, probability — derivations and proofs expected |
    | **ML System Design** | **Should-do** | Distributed training systems, inference serving at scale, RLHF infrastructure |
    | **Behavioral** | **Should-do** | Research narrative, why you want to push the frontier, safety orientation |
    | **Career** | **Must-do** | Resume emphasizing research contributions, paper reading, offer negotiation |
    
    ### Study Plan Pointers
    
    - **4-week plan**: This track is hard to prepare for in 4 weeks unless you already have strong foundations. Focus on coding (hard problems), LLM internals, and from-scratch implementations.
    - **8-week plan**: Weeks 1–2 (ML fundamentals + math), Weeks 3–4 (deep learning + GenAI deep dive), Weeks 5–6 (coding + from-scratch), Weeks 7–8 (system design + behavioral).
    - **12-week plan**: Ideal — follow fully, spending extra time on GenAI internals, reasoning/RL, and from-scratch coding.
    
    ---
    
    ## Track 4: AI Engineer (GenAI Product)
    
    ### Role Definition
    
    AI Engineers build products powered by LLMs and GenAI. The role is full-stack: you design RAG pipelines, build agent systems, implement evaluation frameworks, integrate with LLM APIs, and ship user-facing features. The coding bar is practical (not algorithm-heavy), and the ML depth bar is moderate — you need to understand LLMs well enough to use them effectively, but you do not need to train them from scratch.
    
    **Typical interview loop**: Coding (1 round) + practical project/take-home + system design (1 round) + product sense (1 round) + behavioral.
    
    ### Section-by-Section Priority Map
    
    | Section | Priority | Focus Areas |
    |---------|----------|-------------|
    | **GenAI / LLM** | **Must-do** | RAG, agents (including [Plan-and-Execute](../genai/agentic-systems/plan-and-execute.md), [Agent Failure Modes](../genai/agentic-systems/agent-failure-modes.md)), prompt engineering, context engineering, production patterns, evals, LLM serving ([vLLM Internals](../genai/inference-optimization/vllm-internals.md), [SGLang Internals](../genai/inference-optimization/sglang-internals.md)), [AI Engineering](../genai/ai-engineering/index.md), [LLM Security](../genai/security/index.md), [Structured Grounding](../genai/structured-grounding/index.md) |
    | **Data-Centric AI** | **Must-do** | [Data Quality](../ml-fundamentals/data-centric-ai/data-quality-methodology.md), [Data Flywheel](../ml-fundamentals/data-centric-ai/data-flywheel-design.md), [Error Taxonomy](../ml-fundamentals/data-centric-ai/error-taxonomy-debugging.md) |
    | **Coding / DSA** | **Should-do** | Medium LeetCode — focus on practical patterns. 80+ problems sufficient |
    | **ML System Design** | **Must-do** | GenAI case studies: RAG search, code generation, AI agent, LLM gateway, deep research system |
    | **ML Fundamentals** | **Should-do** | Core concepts, evaluation metrics — practical understanding |
    | **Deep Learning** | **Should-do** | Transformer basics, fine-tuning concepts — no need for research depth |
    | **Math Foundations** | **Skip** (refresh basics) | Probability and linear algebra basics sufficient |
    | **Behavioral** | **Must-do** | Stories about shipping products, working with ambiguity, full-stack ownership |
    | **Career** | **Must-do** | Resume, portfolio (deployed projects matter most), take-home skills, offer negotiation |
    
    ### Study Plan Pointers
    
    - **4-week plan**: Week 1 (RAG, agents, prompt engineering), Week 2 (LLM serving, production patterns, evals), Week 3 (coding + system design), Week 4 (behavioral + portfolio review).
    - **8-week plan**: Follow fully, but compress math and expand GenAI/production patterns.
    - **12-week plan**: Follow fully — the extra time lets you build portfolio projects that demonstrate end-to-end AI engineering.
    
    ---
    
    ## Choosing Your Track
    
    Ask yourself these questions:
    
    1. **Do you want to train models or build products with models?** Training → Research Engineer or ML Engineer. Products → AI Engineer or ML Engineer.
    2. **How much do you enjoy coding interviews?** If you love algorithmic problem-solving, any track works. If you prefer practical coding, lean toward AI Engineer.
    3. **Do you want to publish papers?** If yes, Research Engineer or Applied Scientist. If no, ML Engineer or AI Engineer.
    4. **What is your risk tolerance?** FAANG → ML Engineer or Applied Scientist. Frontier lab → Research Engineer. Startup → AI Engineer.
    5. **What is your math comfort level?** High → Applied Scientist or Research Engineer. Moderate → ML Engineer or AI Engineer.
    
    ---
    
    ## Cross-Track Skills
    
    Regardless of track, every ML candidate should be competent in:
    
    - **Basic coding**: Medium LeetCode problems, clean code, common patterns
    - **ML fundamentals**: Bias-variance, regularization, evaluation metrics, cross-validation
    - **Behavioral interviewing**: 5+ STAR stories, company-specific preparation
    - **Resume and portfolio**: Impact bullets, honest representation of your work
    - **System design basics**: Understanding the 9-step framework, can sketch a recommendation system
    
    These cross-track skills form the foundation. Your track-specific preparation builds on top of them.
    
    ## Research Frontiers by Track (2025-2026)
    
    The research frontiers covered in this site are relevant across all tracks, but different tracks should prioritize different topics:
    
    | Track | Priority Frontiers | Why |
    |-------|-------------------|-----|
    | **Research Engineer** | TTT, Flow Matching, AI for Science, Reward Modeling, Latent Reasoning, Agentic RL, Diffusion Language Models, Hybrid Architectures | These are the active research areas at frontier labs — expect interview questions |
    | **ML Engineer (Infrastructure focus)** | Long Context Engineering, Inference Hardware, KV Cache Optimization | Serving optimization and hardware decisions are core infrastructure skills |
    | **AI Engineer** | Long Context Engineering, Prefix Caching, Model Routing, Small Language Models, Dynamic Evaluation | Practical production skills for GenAI products — cost optimization and fair evaluation |
    | **Multimodal Specialist** | Native Multimodal, Flow Matching, Any-to-Any Generation | The multimodal paradigm shift from modular to native architectures |
    | **Applied Scientist** | Continual Learning, AI for Science, Benchmark Contamination | Research methodology depth — understanding evaluation rigor and scientific ML |
    
    **Key resources for all tracks:**
    - [Research Frontiers Deep Dive Mock Interview](../interview-prep/mock-interviews/research-frontiers-deep-dive.md) — Practice the full 60-minute research-focused interview
    - [Long Context System Design](../ml-system-design/genai-case-studies/long-context-system.md) — System design case study for million-token inference
    - [Multimodal Pipeline Design](../ml-system-design/genai-case-studies/multimodal-pipeline.md) — System design case study for native multimodal serving
    - [Scientific ML Platform Design](../ml-system-design/genai-case-studies/scientific-ml-platform.md) — System design case study for AI-driven drug discovery
    
    ## Connections
    
    - **[4-Week Plan](4-week-plan.md)**: Use the pointers above to customize the plan for your track.
    - **[8-Week Plan](8-week-plan.md)**: The most balanced plan — adjust emphasis per track.
    - **[12-Week Plan](12-week-plan.md)**: Ideal for all tracks — gives enough time for deep preparation.
    - **[ML System Design Framework](../ml-system-design/design-framework.md)**: Essential for ML Engineer and AI Engineer tracks.
    - **[Resume & Portfolio](../career/resume-and-portfolio.md)**: Critical for all tracks.
    
    ## Knowledge Check
    
    <div class="quiz" data-questions='[{"question": "Why are role-based study tracks more effective than generic ML interview prep?", "options": ["They are shorter", "Different roles emphasize different skills - an MLE focuses on systems and production, while a research scientist focuses on algorithms and theory - and role-based tracks optimize your study time for what interviewers will actually test", "All ML roles are identical", "Generic prep is always better"], "correct": 1, "explanation": "Role-based tracks are effective because interview expectations differ dramatically by role: (1) ML Engineer interviews emphasize systems design, production ML, distributed training, serving infrastructure - topics that Research Scientist interviews barely touch, (2) Research Scientist interviews go deep on algorithms, math, paper implementations, novel approaches - while MLE interviews stay surface-level on theory, and (3) Applied Scientist (industry research) sits between, needing both. Studying everything equally wastes time on low-signal topics for your target role. Role-based tracks let you spend 80% of time on the 20% of topics that matter most for your interviews."}, {"question": "How should you adjust your study plan if you are interviewing for multiple role types (e.g., both MLE and Research Scientist)?", "options": ["Pick one role and ignore the other", "Focus on the foundational overlap (ML fundamentals, algorithms, statistics) first, then add role-specific depth (systems for MLE, theory for Research Scientist) based on your interview schedule", "Study everything equally regardless of role", "Role does not matter for study planning"], "correct": 1, "explanation": "When interviewing for multiple roles: (1) start with foundational topics that all roles test (supervised learning, evaluation metrics, common algorithms, basic statistics) - this is your 60% core, (2) identify the overlap between your target roles (both MLE and Research Scientist need deep learning fundamentals), (3) then add role-specific modules based on interview schedules (if your Google MLE interview is in 2 weeks, prioritize systems design; if Meta Research Scientist is in 4 weeks, add theory depth later). The key is sequencing - foundation first, then specialization based on timing."}]'></div>

## Track Overview

```mermaid
flowchart LR
    ROOT["ML Role Tracks"]

    subgraph SG0["ML Engineer"]
        N0_0["Product ML"]
        N0_1["FAANG & Big Tech"]
        N0_2["System Design"]
        N0_3["Coding"]
        N0_4["ML Fundamentals"]
    end

    subgraph SG1["Applied Scientist"]
        N1_0["DS-ML"]
        N1_1["Amazon, Microsoft"]
        N1_2["Math"]
        N1_3["Experimentation"]
        N1_4["Causal Inference"]
    end

    subgraph SG2["Research Engineer"]
        N2_0["Frontier Labs"]
        N2_1["OpenAI, Anthropic"]
        N2_2["ML Research Depth"]
        N2_3["Reasoning"]
        N2_4["From-scratch Coding"]
    end

    subgraph SG3["AI Engineer"]
        N3_0["Startups, GenAI"]
        N3_1["Agents"]
        N3_2["RAG"]
        N3_3["Evals"]
        N3_4["Production Patterns"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Track Overview

| Track | Typical Title | Primary Employers | Interview Weight |
|-------|---------------|-------------------|-----------------|
| ML Engineer (Product ML) | ML Engineer, Software Engineer (ML) | FAANG, large tech | System design, coding, ML fundamentals |
| Applied Scientist / DS-ML | Applied Scientist, Data Scientist (ML) | Amazon, Microsoft, research orgs | Math, experimentation, product sense, causal inference |
| Research Engineer | Research Engineer, Scientist | Frontier labs (OpenAI, Anthropic, DeepMind, xAI) | ML research depth, from-scratch coding, reasoning/RL |
| AI Engineer | AI Engineer, Full-Stack AI | Startups, GenAI companies | Agents, RAG, evals, production patterns, practical coding |

```mermaid
timeline
    title Interview Process by Track
    ML Engineer : System Design, Coding, ML Fundamentals
    Applied Scientist : Math, Experimentation, Causal Inference
    Research Engineer : ML Research, From-Scratch Coding
    AI Engineer : Agents, RAG, Production Patterns
```

---

## Track 1: ML Engineer (Product ML)

### Role Definition

ML Engineers build and deploy ML systems that serve real users. You own the full lifecycle: data pipelines, feature engineering, model training, serving infrastructure, monitoring, and iteration. The role is engineering-first with ML depth — you need to understand algorithms well enough to make the right tradeoffs, but the job is building systems, not publishing papers.

**Typical interview loop**: Coding (2 rounds) + ML system design (1–2 rounds) + ML fundamentals (1 round) + behavioral.

### Section-by-Section Priority Map

| Section | Priority | Focus Areas |
|---------|----------|-------------|
| **Coding / DSA** | **Must-do** | Arrays, trees, graphs, DP, binary search — complete 150+ problems |
| **ML Fundamentals** | **Must-do** | Bias-variance, regularization, cross-validation, evaluation metrics, feature engineering |
| **Deep Learning** | **Should-do** | Transformers, training practices, optimization, modern vision backbones — focus on practical knowledge |
| **ML System Design** | **Must-do** | Recommendation systems, search ranking, fraud detection, ads — practice 10+ case studies |
| **GenAI / LLM** | **Should-do** | RAG, prompt engineering, context engineering, LLM serving, production patterns, MCP/A2A agent protocols, agentic systems, [LLM Security](../genai/security/index.md), [AI Engineering](../genai/ai-engineering/index.md) — growing importance |
| **Data-Centric AI** | **Should-do** | [Data Quality](../ml-fundamentals/data-centric-ai/data-quality-methodology.md), [Error Taxonomy](../ml-fundamentals/data-centric-ai/error-taxonomy-debugging.md) — practical data improvement |
| **Model Compression** | **Nice-to-have** | [Quantization Pipeline](../deep-learning/model-compression/quantization-pipeline.md), [Edge Deployment](../deep-learning/model-compression/edge-deployment.md) — for edge/mobile roles |
| **Math Foundations** | **Should-do** | Probability, linear algebra basics, gradient computation — focus on what comes up in interviews |
| **Behavioral** | **Must-do** | 5+ STAR stories covering ownership, impact, collaboration |
| **NLP** | **Skip** (unless NLP role) | Focus on fundamentals only if the role is NLP-specific |
| **Coding from Scratch** | **Should-do** | Implement linear regression, logistic regression, neural net, k-means |
| **Career** | **Must-do** | Resume, portfolio, offer negotiation |

### Study Plan Pointers

- **4-week plan**: Follow weeks 1–3 (ML fundamentals + coding), skip deep NLP/GenAI unless your role requires it. Spend week 4 on system design case studies.
- **8-week plan**: Follow fully, but compress the GenAI section and expand system design practice. Add [MCP/A2A Protocols](../genai/agentic-systems/mcp-a2a-protocols.md) and [Coding Agents](../genai/agentic-systems/coding-agents.md) to your agentic systems study.
- **12-week plan**: Ideal timeline — follow fully with extra system design practice in weeks 8–10.

---

## Track 2: Applied Scientist / DS-ML

### Role Definition

Applied Scientists sit at the intersection of research and engineering. The role emphasizes rigorous experimentation, statistical methodology, and causal reasoning over pure software engineering. Amazon's Applied Scientist role is the archetype — you design experiments, run A/B tests, build models, and communicate results to stakeholders. The coding bar is lower than ML Engineer, but the math and experimentation bar is higher.

**Typical interview loop**: Coding (1–2 rounds) + ML fundamentals + statistics/experimentation (1–2 rounds) + system design (1 round) + behavioral (often leadership principles at Amazon).

### Section-by-Section Priority Map

| Section | Priority | Focus Areas |
|---------|----------|-------------|
| **Math Foundations** | **Must-do** | Probability, hypothesis testing, estimation theory, Bayesian inference, linear algebra |
| **ML Fundamentals** | **Must-do** | All supervised/unsupervised methods, evaluation metrics, causal inference, feature engineering, [Data-Centric AI](../ml-fundamentals/data-centric-ai/index.md) |
| **Coding / DSA** | **Should-do** | Medium LeetCode — focus on arrays, strings, hash maps, basic DP. 100+ problems sufficient |
| **ML System Design** | **Should-do** | Recommendation systems, A/B testing infrastructure, experimentation platforms |
| **Deep Learning** | **Should-do** | Transformers, transfer learning, meta-learning, multi-task learning — practical knowledge, not research depth |
| **GenAI / LLM** | **Should-do** | RAG basics, LLM evaluation, prompt engineering — growing in importance |
| **Behavioral** | **Must-do** | STAR stories emphasizing data-driven decisions, experimentation, stakeholder communication |
| **Causal Inference** | **Must-do** | Causal inference fundamentals, uplift modeling — this is a differentiator for this track |
| **Career** | **Must-do** | Resume, portfolio, offer negotiation |

### Study Plan Pointers

- **4-week plan**: Week 1 (ML fundamentals), Week 2 (math deep dive — probability, hypothesis testing, estimation), Week 3 (coding + system design), Week 4 (behavioral + review).
- **8-week plan**: Follow fully, but spend extra time on math foundations and causal inference. Compress GenAI/LLM.
- **12-week plan**: Ideal — follow fully with dedicated time for causal inference and experimentation design.

---

## Track 3: Research Engineer (Frontier Lab)

### Role Definition

Research Engineers at frontier labs (OpenAI, Anthropic, DeepMind, xAI, Google DeepMind) build the systems that train and serve frontier models. The role requires deep understanding of ML research — you should be able to read papers, implement novel architectures, debug training runs, and reason about scaling laws. The coding bar is high (hard LeetCode + from-scratch ML implementation), and the ML depth bar is the highest of any track.

**Typical interview loop**: Coding (2 rounds) + ML research depth (1–2 rounds) + system design (1 round) + alignment/safety (1 round, at safety-focused labs) + behavioral.

### Section-by-Section Priority Map

| Section | Priority | Focus Areas |
|---------|----------|-------------|
| **Coding / DSA** | **Must-do** | Hard LeetCode — 200+ problems. Graphs, DP, advanced data structures |
| **Coding from Scratch** | **Must-do** | Implement attention, transformer block, training loop, LoRA, BPE tokenizer, DPO loss |
| **Deep Learning** | **Must-do** | All architectures, training practices, optimization, RL completeness ([RL Fundamentals](../deep-learning/reinforcement-learning/rl-fundamentals.md), [Policy Gradient Methods](../deep-learning/reinforcement-learning/policy-gradient-methods.md), [PPO](../deep-learning/reinforcement-learning/ppo.md)) — deep understanding required |
| **GenAI / LLM** | **Must-do** | LLM internals (KV cache, MoE, positional encodings, state space models, diffusion language models, hybrid architectures), reasoning (latent reasoning, agentic RL), post-training, pre-training, [Alignment](../genai/alignment/index.md) (including [Deceptive Alignment](../genai/alignment/deceptive-alignment.md), [Frontier Safety Frameworks](../genai/alignment/frontier-safety-frameworks.md)), [Model Compression](../deep-learning/model-compression/index.md) |
| **ML Fundamentals** | **Should-do** | Core concepts, evaluation metrics, uncertainty quantification, probabilistic foundations |
| **Math Foundations** | **Must-do** | Linear algebra, calculus, probability — derivations and proofs expected |
| **ML System Design** | **Should-do** | Distributed training systems, inference serving at scale, RLHF infrastructure |
| **Behavioral** | **Should-do** | Research narrative, why you want to push the frontier, safety orientation |
| **Career** | **Must-do** | Resume emphasizing research contributions, paper reading, offer negotiation |

### Study Plan Pointers

- **4-week plan**: This track is hard to prepare for in 4 weeks unless you already have strong foundations. Focus on coding (hard problems), LLM internals, and from-scratch implementations.
- **8-week plan**: Weeks 1–2 (ML fundamentals + math), Weeks 3–4 (deep learning + GenAI deep dive), Weeks 5–6 (coding + from-scratch), Weeks 7–8 (system design + behavioral).
- **12-week plan**: Ideal — follow fully, spending extra time on GenAI internals, reasoning/RL, and from-scratch coding.

---

## Track 4: AI Engineer (GenAI Product)

### Role Definition

AI Engineers build products powered by LLMs and GenAI. The role is full-stack: you design RAG pipelines, build agent systems, implement evaluation frameworks, integrate with LLM APIs, and ship user-facing features. The coding bar is practical (not algorithm-heavy), and the ML depth bar is moderate — you need to understand LLMs well enough to use them effectively, but you do not need to train them from scratch.

**Typical interview loop**: Coding (1 round) + practical project/take-home + system design (1 round) + product sense (1 round) + behavioral.

### Section-by-Section Priority Map

| Section | Priority | Focus Areas |
|---------|----------|-------------|
| **GenAI / LLM** | **Must-do** | RAG, agents (including [Plan-and-Execute](../genai/agentic-systems/plan-and-execute.md), [Agent Failure Modes](../genai/agentic-systems/agent-failure-modes.md)), prompt engineering, context engineering, production patterns, evals, LLM serving ([vLLM Internals](../genai/inference-optimization/vllm-internals.md), [SGLang Internals](../genai/inference-optimization/sglang-internals.md)), [AI Engineering](../genai/ai-engineering/index.md), [LLM Security](../genai/security/index.md), [Structured Grounding](../genai/structured-grounding/index.md) |
| **Data-Centric AI** | **Must-do** | [Data Quality](../ml-fundamentals/data-centric-ai/data-quality-methodology.md), [Data Flywheel](../ml-fundamentals/data-centric-ai/data-flywheel-design.md), [Error Taxonomy](../ml-fundamentals/data-centric-ai/error-taxonomy-debugging.md) |
| **Coding / DSA** | **Should-do** | Medium LeetCode — focus on practical patterns. 80+ problems sufficient |
| **ML System Design** | **Must-do** | GenAI case studies: RAG search, code generation, AI agent, LLM gateway, deep research system |
| **ML Fundamentals** | **Should-do** | Core concepts, evaluation metrics — practical understanding |
| **Deep Learning** | **Should-do** | Transformer basics, fine-tuning concepts — no need for research depth |
| **Math Foundations** | **Skip** (refresh basics) | Probability and linear algebra basics sufficient |
| **Behavioral** | **Must-do** | Stories about shipping products, working with ambiguity, full-stack ownership |
| **Career** | **Must-do** | Resume, portfolio (deployed projects matter most), take-home skills, offer negotiation |

### Study Plan Pointers

- **4-week plan**: Week 1 (RAG, agents, prompt engineering), Week 2 (LLM serving, production patterns, evals), Week 3 (coding + system design), Week 4 (behavioral + portfolio review).
- **8-week plan**: Follow fully, but compress math and expand GenAI/production patterns.
- **12-week plan**: Follow fully — the extra time lets you build portfolio projects that demonstrate end-to-end AI engineering.

---

## Choosing Your Track

Ask yourself these questions:

1. **Do you want to train models or build products with models?** Training → Research Engineer or ML Engineer. Products → AI Engineer or ML Engineer.
2. **How much do you enjoy coding interviews?** If you love algorithmic problem-solving, any track works. If you prefer practical coding, lean toward AI Engineer.
3. **Do you want to publish papers?** If yes, Research Engineer or Applied Scientist. If no, ML Engineer or AI Engineer.
4. **What is your risk tolerance?** FAANG → ML Engineer or Applied Scientist. Frontier lab → Research Engineer. Startup → AI Engineer.
5. **What is your math comfort level?** High → Applied Scientist or Research Engineer. Moderate → ML Engineer or AI Engineer.

---

## Cross-Track Skills

Regardless of track, every ML candidate should be competent in:

- **Basic coding**: Medium LeetCode problems, clean code, common patterns
- **ML fundamentals**: Bias-variance, regularization, evaluation metrics, cross-validation
- **Behavioral interviewing**: 5+ STAR stories, company-specific preparation
- **Resume and portfolio**: Impact bullets, honest representation of your work
- **System design basics**: Understanding the 9-step framework, can sketch a recommendation system

These cross-track skills form the foundation. Your track-specific preparation builds on top of them.

## Research Frontiers by Track (2025-2026)

The research frontiers covered in this site are relevant across all tracks, but different tracks should prioritize different topics:

| Track | Priority Frontiers | Why |
|-------|-------------------|-----|
| **Research Engineer** | TTT, Flow Matching, AI for Science, Reward Modeling, Latent Reasoning, Agentic RL, Diffusion Language Models, Hybrid Architectures | These are the active research areas at frontier labs — expect interview questions |
| **ML Engineer (Infrastructure focus)** | Long Context Engineering, Inference Hardware, KV Cache Optimization | Serving optimization and hardware decisions are core infrastructure skills |
| **AI Engineer** | Long Context Engineering, Prefix Caching, Model Routing, Small Language Models, Dynamic Evaluation | Practical production skills for GenAI products — cost optimization and fair evaluation |
| **Multimodal Specialist** | Native Multimodal, Flow Matching, Any-to-Any Generation | The multimodal paradigm shift from modular to native architectures |
| **Applied Scientist** | Continual Learning, AI for Science, Benchmark Contamination | Research methodology depth — understanding evaluation rigor and scientific ML |

**Key resources for all tracks:**
- [Research Frontiers Deep Dive Mock Interview](../interview-prep/mock-interviews/research-frontiers-deep-dive.md) — Practice the full 60-minute research-focused interview
- [Long Context System Design](../ml-system-design/genai-case-studies/long-context-system.md) — System design case study for million-token inference
- [Multimodal Pipeline Design](../ml-system-design/genai-case-studies/multimodal-pipeline.md) — System design case study for native multimodal serving
- [Scientific ML Platform Design](../ml-system-design/genai-case-studies/scientific-ml-platform.md) — System design case study for AI-driven drug discovery

## Connections

- **[4-Week Plan](4-week-plan.md)**: Use the pointers above to customize the plan for your track.
- **[8-Week Plan](8-week-plan.md)**: The most balanced plan — adjust emphasis per track.
- **[12-Week Plan](12-week-plan.md)**: Ideal for all tracks — gives enough time for deep preparation.
- **[ML System Design Framework](../ml-system-design/design-framework.md)**: Essential for ML Engineer and AI Engineer tracks.
- **[Resume & Portfolio](../career/resume-and-portfolio.md)**: Critical for all tracks.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are role-based study tracks more effective than generic ML interview prep?", "options": ["They are shorter", "Different roles emphasize different skills - an MLE focuses on systems and production, while a research scientist focuses on algorithms and theory - and role-based tracks optimize your study time for what interviewers will actually test", "All ML roles are identical", "Generic prep is always better"], "correct": 1, "explanation": "Role-based tracks are effective because interview expectations differ dramatically by role: (1) ML Engineer interviews emphasize systems design, production ML, distributed training, serving infrastructure - topics that Research Scientist interviews barely touch, (2) Research Scientist interviews go deep on algorithms, math, paper implementations, novel approaches - while MLE interviews stay surface-level on theory, and (3) Applied Scientist (industry research) sits between, needing both. Studying everything equally wastes time on low-signal topics for your target role. Role-based tracks let you spend 80% of time on the 20% of topics that matter most for your interviews."}, {"question": "How should you adjust your study plan if you are interviewing for multiple role types (e.g., both MLE and Research Scientist)?", "options": ["Pick one role and ignore the other", "Focus on the foundational overlap (ML fundamentals, algorithms, statistics) first, then add role-specific depth (systems for MLE, theory for Research Scientist) based on your interview schedule", "Study everything equally regardless of role", "Role does not matter for study planning"], "correct": 1, "explanation": "When interviewing for multiple roles: (1) start with foundational topics that all roles test (supervised learning, evaluation metrics, common algorithms, basic statistics) - this is your 60% core, (2) identify the overlap between your target roles (both MLE and Research Scientist need deep learning fundamentals), (3) then add role-specific modules based on interview schedules (if your Google MLE interview is in 2 weeks, prioritize systems design; if Meta Research Scientist is in 4 weeks, add theory depth later). The key is sequencing - foundation first, then specialization based on timing."}]'></div>

<div class="flashcard-deck" data-deck-id="role-based-tracks" data-cards='[{"front": "Why are role-based study tracks more effective than generic prep?", "back": "Different roles emphasize different skills - MLE focuses on systems and production, Research Scientist on algorithms and theory. Role-based tracks optimize study for what interviewers test."}, {"front": "How should you adjust if interviewing for multiple role types?", "back": "Start with foundational overlap (ML fundamentals, algorithms, statistics), then add role-specific depth based on interview schedule."}, {"front": "What do MLE interviews emphasize vs Research Scientist?", "back": "MLE: systems design, production ML, distributed training, serving infrastructure. Research Scientist: algorithms, math, paper implementations, novel approaches."}, {"front": "What is the role of Applied Scientist?", "back": "Sits between MLE and Research Scientist - needs both depth in algorithms and production awareness. Study 80% of high-signal topics for your target role."}, {"front": "How should you sequence study topics for multiple roles?", "back": "Foundation first (60% core for all roles), then identify overlap, then add role-specific modules based on interview schedules."}, {"front": "What is the 80/20 principle for role-based study?", "back": "Spend 80% of time on the 20% of topics that matter most for your specific target role. Studying everything equally wastes time on low-signal topics."}]'></div>

<div class="topic-nav" data-graph='{"current":{"id":"role-based-tracks","label":"Role-Based Study Tracks","url":"./"},"related":[{"id":"4-week-plan","label":"4-Week Plan","url":"4-week-plan.md","desc":"Intensive schedule — overlay your track on this"},{"id":"8-week-plan","label":"8-Week Plan","url":"8-week-plan.md","desc":"Standard schedule — recommended for most tracks"},{"id":"12-week-plan","label":"12-Week Plan","url":"12-week-plan.md","desc":"Relaxed schedule with paper reading and projects"},{"id":"ml-system-design","label":"ML System Design","url":"../ml-system-design/design-framework.md","desc":"Critical for MLE and AI Engineer tracks"},{"id":"genai","label":"GenAI Section","url":"../genai/index.md","desc":"Essential for AI Engineer and Research tracks"},{"id":"company-guides","label":"Company Guides","url":"../company-guides/index.md","desc":"Per-company interview format and focus areas"}]}'></div>
