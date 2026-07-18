---
title: Meta ML Interview Guide
tags:
  - company-guides
  - meta
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Meta ML Interview Guide

Meta (formerly Facebook) is a leader in applied ML, powering the News Feed ranking, ads targeting, content moderation, Instagram recommendations, and Reality Labs' AR/VR systems. The company values rapid iteration, empirical rigor, and engineers who can move from research to production quickly. Their coding bar is high, but the ML system design round is where candidates truly separate themselves.

???+ eli5 "🧸 Explain Like I'm 5"
    Meta needs ML engineers who can ship fast: run an experiment Monday, measure results Friday, and push the winning change to two billion users the next week. Their design round is the main filter — they want to see you think through a full recommendation or ranking system, not just write clean code. Speed and scale are the themes throughout.

```mermaid
flowchart LR
  A[Application] --> B[Recruiter Screen]
  B --> C[Technical Phone]
  C --> D[Onsite]
  D --> E[Team Matching]
  E --> F[Offer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "Phone Screen"
    ## Interview Process
    
    | Stage | Format | Duration | Focus |
    |-------|--------|----------|-------|
    | Recruiter Screen | Phone | 30 min | Background, role alignment |
    | Technical Phone Screen | Video + Coderpad | 45 min | Coding problem (1–2 questions) |
    | Onsite (Virtual) | 4–5 interviews | 45 min each | Coding, ML system design, ML theory, behavioral |
    | Team Matching | Conversations | 1–2 weeks | Finding the right team and role level |
    
    Meta's process is faster than Google's — there is no separate hiring committee. The interviewing team makes the hiring decision, which speeds up turnaround to 1–2 weeks after onsite.
    
    ### Technical Phone Screen
    
    A 45-minute coding interview with one or two problems of medium difficulty. The interviewer expects clean code, good communication, and complexity analysis. Some screens include a brief ML concept question at the end.

=== "Onsite Technical"
    ### Coding Rounds (2 rounds)
    
    Meta's coding rounds are similar to other FAANG companies but often lean toward practical problems: string manipulation, hash maps, trees, and BFS/DFS. Problems are typically medium-hard on LeetCode. You should aim for optimal solutions and be prepared for follow-ups that increase complexity. Meta interviewers value concise, readable code.
    
    ### ML Theory / Applied ML Round
    
    This round goes deeper into ML fundamentals than Meta's coding rounds. Expect questions on deep learning architectures (CNNs, RNNs, Transformers), loss functions, optimization, handling class imbalance, feature selection, and practical trade-offs. You may be asked to implement a loss function, explain attention mechanisms, or debug a failing model.
    
    ## Key GenAI Technical Topics
    
    ### Open-Weight LLMs & LLaMA Ecosystem
    
    Open vs closed-source tradeoffs are Meta's distinctive angle. Expect questions on LLaMA architecture, fine-tuning with QLoRA and LoRA, and deployment of self-hosted models. Self-hosted inference can be 5–8x cheaper than API pricing at high volumes — a key cost argument for open-weight models.
    
    See also: [Post-Training](../genai/post-training/index.md), [Inference Cost Optimization](../genai/inference-optimization/cost-optimization.md)
    
    ### RAG & Agentic Workflows
    
    RAG pipeline design, tool use and function calling, multi-agent orchestration, and Meta's PyTorch-native agent frameworks are all fair game. System design questions increasingly require candidates to reason about retrieval quality, chunk sizing, and agent coordination patterns.
    
    See also: [RAG Fundamentals](../genai/rag/rag-fundamentals.md), [Agent Architectures](../genai/agentic-systems/agent-architectures.md)
    
    ### Alignment & Post-Training
    
    RLHF, DPO, and ORPO (a 2026 trend that eliminates the separate reference model) are core topics. Instruction tuning and safety for consumer-facing AI matter at Meta's scale. Be ready to compare these methods and discuss when each is appropriate.
    
    See also: [Preference Optimization Advanced](../genai/post-training/preference-optimization-advanced.md)
    
    ### Distributed Training & Serving
    
    FSDP (Fully Sharded Data Parallelism), PyTorch 2.0 compile mode, serving LLaMA at Meta AI scale, and cost-per-token optimization. PyTorch is Meta's framework — deep familiarity here signals strong cultural fit.
    
    See also: [Model Parallelism](../genai/inference-optimization/model-parallelism.md)
    
    ## Preparation Checklist
    
    - [ ] Complete 120+ LeetCode problems with focus on medium/hard array, string, and graph problems
    - [ ] Practice 6+ ML system design problems (recommendations, ranking, ads, content moderation)
    - [ ] Review deep learning fundamentals: CNNs, RNNs, Transformers, attention mechanisms
    - [ ] Study Meta's published ML papers (DLRM, PyTorch, DINO, LLaMA)
    - [ ] Prepare 4–5 behavioral stories emphasizing speed, impact, and ownership
    - [ ] Understand A/B testing methodology and online evaluation metrics
    - [ ] Practice implementing common loss functions and training loops from scratch
    - [ ] Do 3+ mock system design interviews with ML focus
    - [ ] Study transformer architecture and attention mechanisms in depth
    - [ ] Review fine-tuning methods: LoRA, QLoRA, RLHF vs DPO vs ORPO
    - [ ] Understand open-weight vs closed-source model tradeoffs (data privacy, cost, customization)
    - [ ] Practice RAG and agentic system design problems
    - [ ] Study FSDP and distributed training with PyTorch 2.0
    
    ## Resources
    
    - [Meta Engineering Blog](https://engineering.fb.com/)
    - [PyTorch Documentation](https://pytorch.org/docs/stable/)
    - [LeetCode Meta-tagged problems](https://leetcode.com/company/facebook/)
    - [Recommendation Systems Course (Google)](https://developers.google.com/machine-learning/recommendation)
    - [System Design for ML by Chip Huyen](https://huyenchip.com/machine-learning-systems-design/toc.html)
    - [LLaMA Technical Reports (Meta AI)](https://ai.meta.com/research/)
    - [Meta AI Blog](https://ai.meta.com/blog/)
    - [PyTorch FSDP Documentation](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html)

=== "System Design"
    ### ML System Design Round
    
    This is the most important round for ML roles at Meta. You will design end-to-end ML systems such as "Design the News Feed ranking system" or "Build a content recommendation engine for Instagram Explore." The interviewer expects you to cover problem framing, feature engineering, model selection, training data, offline/online evaluation metrics, A/B testing, and iteration strategy. Meta cares deeply about how you connect ML models to business impact.
    
    With the rise of GenAI, candidates now also face prompts like "Design a conversational AI agent for Meta's enterprise knowledge base" and "Design a content moderation pipeline using LLMs for Instagram." The round still tests end-to-end thinking, but you must now discuss RAG pipelines, LLM orchestration, token cost management, and agentic tool use alongside traditional ML system design.

=== "Behavioral"
    ### Behavioral Round ("Jedi" Round)
    
    Meta's behavioral round is internally called the "Jedi" interview. It assesses your ability to work in a fast-paced environment, handle disagreements, drive impact, and demonstrate ownership. Meta values "Move Fast" culture — prepare stories that show you shipping quickly, learning from failures, and iterating based on data.
    
    ### GenAI / LLM-Specific Roles
    
    The same fast loop applies, but Meta AI and LLaMA teams ask different question topics. ML System Design now includes prompts like "Design a conversational AI agent for Meta's enterprise knowledge base" and "Design a content moderation pipeline using LLMs for Instagram." ML Theory adds LLM depth: transformer internals, fine-tuning (LoRA/QLoRA), RLHF vs DPO, and open-source vs closed-source tradeoffs — a distinctly Meta angle, since they champion open-weight models. Candidates report being asked about open-source vs closed-source tradeoffs across three dimensions: data privacy, cost at scale, and customization.
    
    ## What They Value
    
    - **Speed of execution**: Meta prioritizes candidates who can ship ML solutions quickly and iterate based on empirical results.
    - **Impact orientation**: Every ML project should tie back to a measurable product metric. Candidates who think in terms of business impact do well.
    - **Practical ML depth**: Understanding when to use a simple logistic regression vs. a deep neural network is valued over theoretical elegance.
    - **End-to-end ownership**: Meta prefers ML engineers who can handle the full pipeline — data collection, feature engineering, model training, deployment, and monitoring.
    
    ## Frequently Asked Questions
    
    **What level of coding skill does Meta expect?**
    Meta's coding bar is high. Even for ML roles, you need to solve medium-hard LeetCode problems efficiently. Dedicate at least 40% of your prep time to coding.
    
    **Does Meta prefer PyTorch or TensorFlow?**
    Meta develops PyTorch internally, so familiarity with PyTorch is a plus, but the coding interviews are language and framework agnostic.
    
    **How important is the ML system design round?**
    It is the single most important round for ML candidates at Meta. A strong performance here can compensate for a weaker coding round, but not the reverse.
    
    **What is the typical offer timeline?**
    Meta is relatively fast — expect a decision within 1–2 weeks of your onsite, with team matching happening in parallel.
    
    **What is the difference between ML Engineer and Research Scientist at Meta?**
    ML Engineers focus on production ML systems and infrastructure. Research Scientists focus on advancing the state of the art and publishing papers. The interview process differs slightly — Research Scientist roles have a research presentation round.
    
    ## Knowledge Check
    
    <div class="quiz" data-questions='[{"question": "What is Meta&#39;s behavioral interview round internally called?", "options": ["The Leadership Round", "The Jedi Interview", "The Culture Fit Assessment", "The Ownership Round"], "correct": 1, "explanation": "Meta&#39;s behavioral round is internally called the \"Jedi\" interview. It assesses your ability to work in a fast-paced environment, handle disagreements, drive impact, and demonstrate ownership."}, {"question": "Why is Meta&#39;s hiring process faster than Google&#39;s?", "options": ["Meta has fewer interview stages", "There is no separate hiring committee — the interviewing team makes the hiring decision", "Meta uses AI to make hiring decisions", "Candidates skip the phone screen"], "correct": 1, "explanation": "Meta&#39;s process is faster because there is no separate hiring committee. The interviewing team makes the hiring decision directly, which speeds up turnaround to 1–2 weeks after onsite, compared to Google&#39;s committee review."}, {"question": "Which round is considered the single most important round for ML candidates at Meta?", "options": ["The coding round", "The ML system design round", "The behavioral Jedi round", "The recruiter screen"], "correct": 1, "explanation": "The ML system design round is the single most important round for ML candidates at Meta. A strong performance here can compensate for a weaker coding round, but not the reverse."}, {"question": "What ML framework does Meta develop internally?", "options": ["TensorFlow", "PyTorch", "JAX", "Caffe"], "correct": 1, "explanation": "Meta develops PyTorch internally, so familiarity with PyTorch is a plus. However, the coding interviews themselves are language and framework agnostic."}, {"question": "What cultural value does Meta prioritize most in candidates?", "options": ["Careful deliberation before any action", "Speed of execution — shipping ML solutions quickly and iterating based on empirical results", "Extensive documentation before coding", "Working in isolation to maximize individual output"], "correct": 1, "explanation": "Meta prioritizes speed of execution — candidates who can ship ML solutions quickly and iterate based on empirical results. This aligns with Meta&#39;s \"Move Fast\" culture and emphasis on learning from failures."}, {"question": "What are the three dimensions on which open-source and closed-source LLMs are typically compared?", "options": ["Speed, accuracy, and cost", "Data privacy, cost at scale, and customization flexibility", "Model size, training data, and inference latency", "Licensing, documentation, and community size"], "correct": 1, "explanation": "In Meta and similar interviews, candidates report being asked about open-source vs closed-source tradeoffs across three key dimensions: data privacy (self-hosted models keep data in-house), cost at scale (self-hosted can be 5-8x cheaper than API pricing at high volumes), and customization (open weights allow full fine-tuning and modification)."}, {"question": "What is the key innovation of ORPO compared to RLHF and DPO for preference optimization?", "options": ["ORPO uses a larger reward model than RLHF", "ORPO eliminates the need for a separate reference model by integrating preference optimization directly into the supervised fine-tuning step", "ORPO only works for code generation tasks", "ORPO requires more computational resources than RLHF"], "correct": 1, "explanation": "ORPO (Odds Ratio Preference Optimization) is a 2026 trend that eliminates the separate reference model required by both RLHF and DPO. It integrates preference optimization directly into the supervised fine-tuning loss, simplifying the training pipeline while maintaining alignment quality."}]'></div>

### Technical Phone Screen

A 45-minute coding interview with one or two problems of medium difficulty. The interviewer expects clean code, good communication, and complexity analysis. Some screens include a brief ML concept question at the end.

### Coding Rounds (2 rounds)

Meta's coding rounds are similar to other FAANG companies but often lean toward practical problems: string manipulation, hash maps, trees, and BFS/DFS. Problems are typically medium-hard on LeetCode. You should aim for optimal solutions and be prepared for follow-ups that increase complexity. Meta interviewers value concise, readable code.

### ML System Design Round

This is the most important round for ML roles at Meta. You will design end-to-end ML systems such as "Design the News Feed ranking system" or "Build a content recommendation engine for Instagram Explore." The interviewer expects you to cover problem framing, feature engineering, model selection, training data, offline/online evaluation metrics, A/B testing, and iteration strategy. Meta cares deeply about how you connect ML models to business impact.

With the rise of GenAI, candidates now also face prompts like "Design a conversational AI agent for Meta's enterprise knowledge base" and "Design a content moderation pipeline using LLMs for Instagram." The round still tests end-to-end thinking, but you must now discuss RAG pipelines, LLM orchestration, token cost management, and agentic tool use alongside traditional ML system design.

### ML Theory / Applied ML Round

This round goes deeper into ML fundamentals than Meta's coding rounds. Expect questions on deep learning architectures (CNNs, RNNs, Transformers), loss functions, optimization, handling class imbalance, feature selection, and practical trade-offs. You may be asked to implement a loss function, explain attention mechanisms, or debug a failing model.

### Behavioral Round ("Jedi" Round)

Meta's behavioral round is internally called the "Jedi" interview. It assesses your ability to work in a fast-paced environment, handle disagreements, drive impact, and demonstrate ownership. Meta values "Move Fast" culture — prepare stories that show you shipping quickly, learning from failures, and iterating based on data.

### GenAI / LLM-Specific Roles

The same fast loop applies, but Meta AI and LLaMA teams ask different question topics. ML System Design now includes prompts like "Design a conversational AI agent for Meta's enterprise knowledge base" and "Design a content moderation pipeline using LLMs for Instagram." ML Theory adds LLM depth: transformer internals, fine-tuning (LoRA/QLoRA), RLHF vs DPO, and open-source vs closed-source tradeoffs — a distinctly Meta angle, since they champion open-weight models. Candidates report being asked about open-source vs closed-source tradeoffs across three dimensions: data privacy, cost at scale, and customization.

## What They Value

- **Speed of execution**: Meta prioritizes candidates who can ship ML solutions quickly and iterate based on empirical results.
- **Impact orientation**: Every ML project should tie back to a measurable product metric. Candidates who think in terms of business impact do well.
- **Practical ML depth**: Understanding when to use a simple logistic regression vs. a deep neural network is valued over theoretical elegance.
- **End-to-end ownership**: Meta prefers ML engineers who can handle the full pipeline — data collection, feature engineering, model training, deployment, and monitoring.

## Key GenAI Technical Topics

### Open-Weight LLMs & LLaMA Ecosystem

Open vs closed-source tradeoffs are Meta's distinctive angle. Expect questions on LLaMA architecture, fine-tuning with QLoRA and LoRA, and deployment of self-hosted models. Self-hosted inference can be 5–8x cheaper than API pricing at high volumes — a key cost argument for open-weight models.

See also: [Post-Training](../genai/post-training/index.md), [Inference Cost Optimization](../genai/inference-optimization/cost-optimization.md)

### RAG & Agentic Workflows

RAG pipeline design, tool use and function calling, multi-agent orchestration, and Meta's PyTorch-native agent frameworks are all fair game. System design questions increasingly require candidates to reason about retrieval quality, chunk sizing, and agent coordination patterns.

See also: [RAG Fundamentals](../genai/rag/rag-fundamentals.md), [Agent Architectures](../genai/agentic-systems/agent-architectures.md)

### Alignment & Post-Training

RLHF, DPO, and ORPO (a 2026 trend that eliminates the separate reference model) are core topics. Instruction tuning and safety for consumer-facing AI matter at Meta's scale. Be ready to compare these methods and discuss when each is appropriate.

See also: [Preference Optimization Advanced](../genai/post-training/preference-optimization-advanced.md)

### Distributed Training & Serving

FSDP (Fully Sharded Data Parallelism), PyTorch 2.0 compile mode, serving LLaMA at Meta AI scale, and cost-per-token optimization. PyTorch is Meta's framework — deep familiarity here signals strong cultural fit.

See also: [Model Parallelism](../genai/inference-optimization/model-parallelism.md)

## Frequently Asked Questions

**What level of coding skill does Meta expect?**
Meta's coding bar is high. Even for ML roles, you need to solve medium-hard LeetCode problems efficiently. Dedicate at least 40% of your prep time to coding.

**Does Meta prefer PyTorch or TensorFlow?**
Meta develops PyTorch internally, so familiarity with PyTorch is a plus, but the coding interviews are language and framework agnostic.

**How important is the ML system design round?**
It is the single most important round for ML candidates at Meta. A strong performance here can compensate for a weaker coding round, but not the reverse.

**What is the typical offer timeline?**
Meta is relatively fast — expect a decision within 1–2 weeks of your onsite, with team matching happening in parallel.

**What is the difference between ML Engineer and Research Scientist at Meta?**
ML Engineers focus on production ML systems and infrastructure. Research Scientists focus on advancing the state of the art and publishing papers. The interview process differs slightly — Research Scientist roles have a research presentation round.

## Preparation Checklist

- [ ] Complete 120+ LeetCode problems with focus on medium/hard array, string, and graph problems
- [ ] Practice 6+ ML system design problems (recommendations, ranking, ads, content moderation)
- [ ] Review deep learning fundamentals: CNNs, RNNs, Transformers, attention mechanisms
- [ ] Study Meta's published ML papers (DLRM, PyTorch, DINO, LLaMA)
- [ ] Prepare 4–5 behavioral stories emphasizing speed, impact, and ownership
- [ ] Understand A/B testing methodology and online evaluation metrics
- [ ] Practice implementing common loss functions and training loops from scratch
- [ ] Do 3+ mock system design interviews with ML focus
- [ ] Study transformer architecture and attention mechanisms in depth
- [ ] Review fine-tuning methods: LoRA, QLoRA, RLHF vs DPO vs ORPO
- [ ] Understand open-weight vs closed-source model tradeoffs (data privacy, cost, customization)
- [ ] Practice RAG and agentic system design problems
- [ ] Study FSDP and distributed training with PyTorch 2.0

## Resources

- [Meta Engineering Blog](https://engineering.fb.com/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [LeetCode Meta-tagged problems](https://leetcode.com/company/facebook/)
- [Recommendation Systems Course (Google)](https://developers.google.com/machine-learning/recommendation)
- [System Design for ML by Chip Huyen](https://huyenchip.com/machine-learning-systems-design/toc.html)
- [LLaMA Technical Reports (Meta AI)](https://ai.meta.com/research/)
- [Meta AI Blog](https://ai.meta.com/blog/)
- [PyTorch FSDP Documentation](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is Meta&#39;s behavioral interview round internally called?", "options": ["The Leadership Round", "The Jedi Interview", "The Culture Fit Assessment", "The Ownership Round"], "correct": 1, "explanation": "Meta&#39;s behavioral round is internally called the \"Jedi\" interview. It assesses your ability to work in a fast-paced environment, handle disagreements, drive impact, and demonstrate ownership."}, {"question": "Why is Meta&#39;s hiring process faster than Google&#39;s?", "options": ["Meta has fewer interview stages", "There is no separate hiring committee — the interviewing team makes the hiring decision", "Meta uses AI to make hiring decisions", "Candidates skip the phone screen"], "correct": 1, "explanation": "Meta&#39;s process is faster because there is no separate hiring committee. The interviewing team makes the hiring decision directly, which speeds up turnaround to 1–2 weeks after onsite, compared to Google&#39;s committee review."}, {"question": "Which round is considered the single most important round for ML candidates at Meta?", "options": ["The coding round", "The ML system design round", "The behavioral Jedi round", "The recruiter screen"], "correct": 1, "explanation": "The ML system design round is the single most important round for ML candidates at Meta. A strong performance here can compensate for a weaker coding round, but not the reverse."}, {"question": "What ML framework does Meta develop internally?", "options": ["TensorFlow", "PyTorch", "JAX", "Caffe"], "correct": 1, "explanation": "Meta develops PyTorch internally, so familiarity with PyTorch is a plus. However, the coding interviews themselves are language and framework agnostic."}, {"question": "What cultural value does Meta prioritize most in candidates?", "options": ["Careful deliberation before any action", "Speed of execution — shipping ML solutions quickly and iterating based on empirical results", "Extensive documentation before coding", "Working in isolation to maximize individual output"], "correct": 1, "explanation": "Meta prioritizes speed of execution — candidates who can ship ML solutions quickly and iterate based on empirical results. This aligns with Meta&#39;s \"Move Fast\" culture and emphasis on learning from failures."}, {"question": "What are the three dimensions on which open-source and closed-source LLMs are typically compared?", "options": ["Speed, accuracy, and cost", "Data privacy, cost at scale, and customization flexibility", "Model size, training data, and inference latency", "Licensing, documentation, and community size"], "correct": 1, "explanation": "In Meta and similar interviews, candidates report being asked about open-source vs closed-source tradeoffs across three key dimensions: data privacy (self-hosted models keep data in-house), cost at scale (self-hosted can be 5-8x cheaper than API pricing at high volumes), and customization (open weights allow full fine-tuning and modification)."}, {"question": "What is the key innovation of ORPO compared to RLHF and DPO for preference optimization?", "options": ["ORPO uses a larger reward model than RLHF", "ORPO eliminates the need for a separate reference model by integrating preference optimization directly into the supervised fine-tuning step", "ORPO only works for code generation tasks", "ORPO requires more computational resources than RLHF"], "correct": 1, "explanation": "ORPO (Odds Ratio Preference Optimization) is a 2026 trend that eliminates the separate reference model required by both RLHF and DPO. It integrates preference optimization directly into the supervised fine-tuning loss, simplifying the training pipeline while maintaining alignment quality."}]'></div>

<div class="flashcard-deck" data-deck-id="meta-company-guide" data-cards='[
  {"front": "What is Meta's behavioral round internally called?", "back": "The Jedi interview. It assesses your ability to work in a fast-paced environment, handle disagreements, drive impact, and demonstrate ownership."},
  {"front": "Why is Meta's hiring process faster than Google's?", "back": "There is no separate hiring committee. The interviewing team makes the hiring decision directly, speeding turnaround to 1-2 weeks after onsite."},
  {"front": "Which round is most important for ML candidates at Meta?", "back": "The ML system design round. A strong performance here can compensate for a weaker coding round, but not the reverse."},
  {"front": "What ML framework does Meta develop internally?", "back": "PyTorch. Familiarity with PyTorch is a plus for cultural fit, though coding interviews are language agnostic."},
  {"front": "What cultural value does Meta prioritize most?", "back": "Speed of execution — shipping ML solutions quickly and iterating based on empirical results. Meta values rapid iteration over perfect design docs."},
  {"front": "What are Meta's distinctive GenAI topics?", "back": "Open-weight vs closed-source tradeoffs (LLaMA ecosystem), RAG and agentic workflows, RLHF/DPO/ORPO, FSDP and PyTorch 2.0 distributed training."},
  {"front": "What is the difference between ML Engineer and Research Scientist at Meta?", "back": "ML Engineers focus on production ML systems. Research Scientists focus on advancing the state of the art and publishing papers."}
]'></div>
