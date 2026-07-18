---
title: Amazon ML Interview Guide
tags:
  - company-guides
  - amazon
  - "difficulty: intermediate"
last_reviewed: 2026-07
---



# Amazon ML Interview Guide

Amazon is the largest employer of ML practitioners in the world, with ML embedded in product recommendations, Alexa, AWS AI services, supply chain optimization, and fraud detection. Their interview process stands apart. Leadership Principles carry as much weight as technical skills.

???+ eli5 "🧸 Explain Like I'm 5"
    Amazon interviews are like two exams in one: a technical test (coding + ML) and a values test (Leadership Principles). Imagine a job where your boss cares as much about "did you own the problem?" as "did you solve it correctly?" — that's Amazon. Every behavioral question is really asking: "Does this person act like an owner, or do they wait to be told what to do?"

```mermaid
flowchart LR
  A[Application] --> B[Online Assessment]
  B --> C[Technical Phone]
  C --> D[Onsite]
  D --> E[Offer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "Phone Screen"
    ## Interview Process
    
    | Stage | Format | Duration | Focus |
    |-------|--------|----------|-------|
    | Online Assessment | HackerRank | 70–90 min | Coding (2 problems) + work style survey |
    | Technical Phone Screen | Video | 45–60 min | Coding + ML fundamentals |
    | Onsite (Virtual or In-Person) | 4–5 interviews | 55 min each | Coding, ML design, behavioral (Leadership Principles) |
    
    Amazon's process starts with an online assessment for most candidates, followed by a phone screen and then a loop of 4–5 onsite interviews. Every interview includes behavioral questions anchored to Amazon's 16 Leadership Principles.
    
    ### Online Assessment
    
    The OA consists of two coding problems (medium difficulty) and a work-style survey that evaluates alignment with Amazon's Leadership Principles. The coding problems typically involve arrays, strings, hash maps, or basic graph traversal. The survey asks you to rate how you would respond in various workplace scenarios.
    
    ### Technical Phone Screen
    
    A 45–60 minute interview with one coding problem and a few ML concept questions. The coding problem is usually medium difficulty. The ML questions test basic understanding — explain precision vs. recall, describe how a random forest works, or discuss how you would handle missing data.

=== "Onsite Technical"
    ### Coding Round (1–2 rounds)
    
    Amazon's coding interviews focus on practical problem-solving rather than obscure algorithms. Common topics include hash maps, trees, strings, sorting, and BFS/DFS. Problems tend to be more applied than Google's — you might be asked to process log files, implement a cache, or build a rate limiter. Optimal solutions matter, but Amazon also values clean, maintainable code.
    
    ## Key GenAI Technical Topics
    
    ### RAG on AWS
    
    Amazon's enterprise RAG systems rely on Bedrock Knowledge Bases with OpenSearch vector indexes. Key considerations include chunking strategy selection for diverse document types (PDFs, HTML, structured tables), embedding refresh strategies to handle daily policy updates, and latency optimization for real-time retrieval. At Amazon's scale, stale data after policy updates is a critical failure mode — the vector index must stay synchronized with source documents.
    
    - [RAG Fundamentals](../genai/rag/rag-fundamentals.md)
    - [Vector Databases](../genai/rag/vector-databases.md)
    
    ### Agentic AI & Bedrock AgentCore
    
    Amazon is investing heavily in agentic AI through Bedrock AgentCore, which orchestrates multi-step workflows with tool schemas, guardrails, and compliance hooks. Key topics include agent orchestration patterns, PII redaction pipelines, audit logging, multi-agent coordination, and observability signals for detecting when agents deviate from expected behavior. Rollback mechanisms are essential — agents must be recoverable when they produce incorrect outputs.
    
    - [Agent Architectures](../genai/agentic-systems/agent-architectures.md)
    - [Tool Use](../genai/agentic-systems/tool-use.md)
    
    ### LLM Evaluation & Safety
    
    Deploying GenAI at Amazon's scale requires rigorous evaluation beyond accuracy metrics. Hallucination detection is critical for customer-facing systems. Bedrock Guardrails provides configurable safeguards including content filtering, PII redaction, and topic restrictions. Model evaluation frameworks should cover both offline metrics and online A/B testing of GenAI features to measure real customer impact.
    
    - [Hallucination Detection](../genai/guardrails-safety/hallucination-detection.md)
    - [LLM Evaluation Frameworks](../genai/evaluation/llm-evaluation-frameworks.md)
    
    ## Preparation Checklist
    
    - [ ] Complete 100+ LeetCode problems (focus on medium difficulty, practical problems)
    - [ ] Prepare 2 STAR stories for each of Amazon's 16 Leadership Principles
    - [ ] Practice 4+ ML system design problems with customer-impact framing
    - [ ] Review ML fundamentals: classification metrics, ensemble methods, feature engineering
    - [ ] Study Amazon's ML services (SageMaker, Rekognition, Comprehend)
    - [ ] Practice explaining technical decisions in terms of customer value
    - [ ] Prepare to discuss trade-offs between model accuracy and latency
    - [ ] Do 2+ mock behavioral interviews focusing on deep follow-up questions
    - [ ] Study RAG architecture on AWS: Bedrock Knowledge Bases, OpenSearch, chunking strategies
    - [ ] Review agentic AI patterns: Bedrock AgentCore, tool schemas, guardrails, multi-agent workflows
    - [ ] Understand LLM evaluation: hallucination detection, Bedrock Guardrails, A/B testing GenAI features
    - [ ] Practice GenAI system design with AWS constraints (latency, compliance, cost)
    
    ## Resources
    
    - [Amazon Leadership Principles](https://www.amazon.jobs/en/principles)
    - [LeetCode Amazon-tagged problems](https://leetcode.com/company/amazon/)
    - [AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/)
    - [Designing Data-Intensive Applications by Martin Kleppmann](https://dataintensive.net/)
    - [Amazon Science Publications](https://www.amazon.science/publications)
    - [AWS Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
    - [Amazon Bedrock AgentCore](https://aws.amazon.com/bedrock/agentcore/)
    - [Amazon Science GenAI Publications](https://www.amazon.science/publications?q=generative+ai)

=== "System Design"
    ### ML System Design Round
    
    Similar to other companies but with an Amazon flavor. You might design a product recommendation system, a demand forecasting model, or a fraud detection pipeline. Amazon interviewers expect you to tie your ML design back to customer impact and business metrics. Discuss trade-offs between model complexity and latency, especially for real-time systems.
    
    For GenAI roles, expect prompts like: "Design a Bedrock Knowledge Bases-based RAG assistant for Amazon Seller Support that answers policy questions from 5 million PDFs in S3 with p95 latency under 2 seconds. Specify chunking, embedding refresh strategy, OpenSearch vector index design, and how you prevent outdated answers after daily policy updates." and "Design an agentic RAG workflow using Bedrock AgentCore for Amazon customer service — must meet compliance requirements (PII redaction, audit logs) while limiting hallucinations."

=== "Behavioral"
    ### Behavioral Round (2–3 rounds)
    
    This is where Amazon stands apart. At least two of your five interviews will focus heavily on Leadership Principles. You must prepare stories for each of the 16 principles using the STAR format. Common principles tested include Customer Obsession, Ownership, Bias for Action, Dive Deep, Deliver Results, and Earn Trust. Interviewers will probe deeply — expect follow-up questions like "What specifically did you do?" and "What was the outcome?"
    
    ### GenAI / LLM-Specific Roles
    
    For GenAI-focused positions, the behavioral loop follows the same LP-heavy structure but incorporates GenAI system design questions that emphasize AWS constraints and customer impact. The ML System Design round shifts toward RAG architectures, agentic workflows, and LLM evaluation — all evaluated through the lens of Amazon's 6-pager culture where design docs get read silently then grilled line by line. Leadership Principles remain dominant: "Customer Obsession" now includes ensuring AI agents actually help users rather than hallucinate; "Dive Deep" requires explaining RAG architecture, chunking strategies, and vector index design in detail.
    
    ## What They Value
    
    - **Customer obsession**: Every technical decision should connect back to the end customer. Frame your ML solutions in terms of customer impact.
    - **Ownership and bias for action**: Amazon values people who take initiative without waiting for permission. Show examples where you drove a project end-to-end.
    - **Dive deep**: Amazon leaders go deep into details. Be prepared to explain the technical specifics of your past projects, not just the high-level architecture.
    - **Frugality**: Do more with less. Candidates who can build effective ML systems with constrained resources stand out.
    
    ## Frequently Asked Questions
    
    **How important are Leadership Principles?**
    They are equally weighted with technical performance. A candidate with strong technical skills but weak LP stories will not receive an offer. Prepare at least 2 stories per principle.
    
    **What level of coding difficulty should I expect?**
    Medium LeetCode problems, with a focus on practical applications rather than competitive programming tricks. Arrays, hash maps, and trees are the most common topics.
    
    **Does Amazon value ML research or applied ML more?**
    Applied ML is the primary focus for most roles. Amazon wants people who can ship ML systems that serve customers, not just publish papers.
    
    **What is the bar raiser?**
    Amazon assigns one interviewer as a "bar raiser" — someone outside the hiring team whose job is to ensure the candidate raises the average talent bar. This person has veto power.
    
    **How long does the process take?**
    Typically 3–6 weeks. Amazon moves faster than Google but slower than Meta.
    
    ## Knowledge Check
    
    <div class="quiz" data-questions='[{"question": "What is the role of the \"bar raiser\" in Amazon&#39;s interview process?", "options": ["They conduct the recruiter screen", "They are an interviewer from outside the hiring team with veto power to ensure the candidate raises the talent bar", "They make the final salary offer", "They manage the onboarding process after hiring"], "correct": 1, "explanation": "The bar raiser is a specially trained interviewer from outside the hiring team whose job is to ensure the candidate raises the average talent bar. They have veto power over the hiring decision, adding an extra layer of quality control."}, {"question": "How are Amazon&#39;s Leadership Principles weighted in the interview evaluation?", "options": ["They are a minor consideration compared to technical skills", "They are equally weighted with technical performance", "They only matter for management roles", "They are evaluated only during the recruiter screen"], "correct": 1, "explanation": "Leadership Principles are equally weighted with technical performance at Amazon. A candidate with strong technical skills but weak LP stories will not receive an offer, making behavioral preparation critical."}, {"question": "What type of ML does Amazon primarily value for most roles?", "options": ["Theoretical ML research focused on publishing papers", "Applied ML that ships systems serving customers", "Pure mathematics and statistical theory", "Hardware design for ML accelerators"], "correct": 1, "explanation": "Amazon primarily values applied ML for most roles. They want people who can ship ML systems that serve customers, not just publish papers. This reflects Amazon&#39;s customer-obsessed culture."}, {"question": "What coding difficulty level should candidates expect at Amazon?", "options": ["Easy LeetCode problems only", "Hard competitive programming problems", "Medium LeetCode problems with a focus on practical applications", "No coding questions, only ML theory"], "correct": 2, "explanation": "Amazon&#39;s coding interviews focus on medium-difficulty LeetCode problems with emphasis on practical applications like processing log files, implementing caches, or building rate limiters, rather than competitive programming tricks."}, {"question": "How many STAR stories should you prepare for each of Amazon&#39;s Leadership Principles?", "options": ["One story per principle is sufficient", "At least 2 stories per principle", "Only for the top 5 most important principles", "Stories are optional if your technical skills are strong"], "correct": 1, "explanation": "Amazon recommends preparing at least 2 STAR stories for each of the 16 Leadership Principles. Interviewers probe deeply with follow-up questions, so having multiple stories ensures you can provide specific examples under pressure."},{"question": "What is the role of Bedrock Guardrails in an Amazon GenAI system?", "options": ["To optimize model inference latency", "To implement content filtering, PII redaction, and hallucination detection for LLM inputs and outputs", "To manage model training pipelines", "To provide vector search capabilities"], "correct": 1, "explanation": "Bedrock Guardrails provides configurable safeguards for GenAI applications including content filtering, PII redaction, hallucination detection, and topic restrictions. It is a key component for deploying responsible AI on AWS."},{"question": "Why is an embedding refresh strategy important in a RAG system that handles frequently updated documents?", "options": ["Embeddings degrade over time and need to be recalculated for accuracy", "When source documents change daily, stale embeddings lead to outdated or incorrect retrieval results &#8212; a refresh strategy keeps the vector index synchronized", "Embedding models need to be retrained periodically", "It is only important for compliance, not accuracy"], "correct": 1, "explanation": "In enterprise RAG systems like Amazon Seller Support, policies update daily. If the vector index contains stale embeddings, the system may retrieve outdated policy information, leading to incorrect answers. An embedding refresh strategy ensures the index reflects the latest document state."}]'></div>



### Technical Phone Screen

A 45–60 minute interview with one coding problem and a few ML concept questions. The coding problem is usually medium difficulty. The ML questions test basic understanding — explain precision vs. recall, describe how a random forest works, or discuss how you would handle missing data.

### Coding Round (1–2 rounds)

Amazon's coding interviews focus on practical problem-solving rather than obscure algorithms. Common topics include hash maps, trees, strings, sorting, and BFS/DFS. Problems tend to be more applied than Google's — you might be asked to process log files, implement a cache, or build a rate limiter. Optimal solutions matter, but Amazon also values clean, maintainable code.

### ML System Design Round

Similar to other companies but with an Amazon flavor. You might design a product recommendation system, a demand forecasting model, or a fraud detection pipeline. Amazon interviewers expect you to tie your ML design back to customer impact and business metrics. Discuss trade-offs between model complexity and latency, especially for real-time systems.

For GenAI roles, expect prompts like: "Design a Bedrock Knowledge Bases-based RAG assistant for Amazon Seller Support that answers policy questions from 5 million PDFs in S3 with p95 latency under 2 seconds. Specify chunking, embedding refresh strategy, OpenSearch vector index design, and how you prevent outdated answers after daily policy updates." and "Design an agentic RAG workflow using Bedrock AgentCore for Amazon customer service — must meet compliance requirements (PII redaction, audit logs) while limiting hallucinations."

### Behavioral Round (2–3 rounds)

This is where Amazon stands apart. At least two of your five interviews will focus heavily on Leadership Principles. You must prepare stories for each of the 16 principles using the STAR format. Common principles tested include Customer Obsession, Ownership, Bias for Action, Dive Deep, Deliver Results, and Earn Trust. Interviewers will probe deeply — expect follow-up questions like "What specifically did you do?" and "What was the outcome?"

### GenAI / LLM-Specific Roles

For GenAI-focused positions, the behavioral loop follows the same LP-heavy structure but incorporates GenAI system design questions that emphasize AWS constraints and customer impact. The ML System Design round shifts toward RAG architectures, agentic workflows, and LLM evaluation — all evaluated through the lens of Amazon's 6-pager culture where design docs get read silently then grilled line by line. Leadership Principles remain dominant: "Customer Obsession" now includes ensuring AI agents actually help users rather than hallucinate; "Dive Deep" requires explaining RAG architecture, chunking strategies, and vector index design in detail.

## What They Value

- **Customer obsession**: Every technical decision should connect back to the end customer. Frame your ML solutions in terms of customer impact.
- **Ownership and bias for action**: Amazon values people who take initiative without waiting for permission. Show examples where you drove a project end-to-end.
- **Dive deep**: Amazon leaders go deep into details. Be prepared to explain the technical specifics of your past projects, not just the high-level architecture.
- **Frugality**: Do more with less. Candidates who can build effective ML systems with constrained resources stand out.

## Key GenAI Technical Topics

### RAG on AWS

Amazon's enterprise RAG systems rely on Bedrock Knowledge Bases with OpenSearch vector indexes. Key considerations include chunking strategy selection for diverse document types (PDFs, HTML, structured tables), embedding refresh strategies to handle daily policy updates, and latency optimization for real-time retrieval. At Amazon's scale, stale data after policy updates is a critical failure mode — the vector index must stay synchronized with source documents.

- [RAG Fundamentals](../genai/rag/rag-fundamentals.md)
- [Vector Databases](../genai/rag/vector-databases.md)

### Agentic AI & Bedrock AgentCore

Amazon is investing heavily in agentic AI through Bedrock AgentCore, which orchestrates multi-step workflows with tool schemas, guardrails, and compliance hooks. Key topics include agent orchestration patterns, PII redaction pipelines, audit logging, multi-agent coordination, and observability signals for detecting when agents deviate from expected behavior. Rollback mechanisms are essential — agents must be recoverable when they produce incorrect outputs.

- [Agent Architectures](../genai/agentic-systems/agent-architectures.md)
- [Tool Use](../genai/agentic-systems/tool-use.md)

### LLM Evaluation & Safety

Deploying GenAI at Amazon's scale requires rigorous evaluation beyond accuracy metrics. Hallucination detection is critical for customer-facing systems. Bedrock Guardrails provides configurable safeguards including content filtering, PII redaction, and topic restrictions. Model evaluation frameworks should cover both offline metrics and online A/B testing of GenAI features to measure real customer impact.

- [Hallucination Detection](../genai/guardrails-safety/hallucination-detection.md)
- [LLM Evaluation Frameworks](../genai/evaluation/llm-evaluation-frameworks.md)

## Frequently Asked Questions

**How important are Leadership Principles?**
They are equally weighted with technical performance. A candidate with strong technical skills but weak LP stories will not receive an offer. Prepare at least 2 stories per principle.

**What level of coding difficulty should I expect?**
Medium LeetCode problems, with a focus on practical applications rather than competitive programming tricks. Arrays, hash maps, and trees are the most common topics.

**Does Amazon value ML research or applied ML more?**
Applied ML is the primary focus for most roles. Amazon wants people who can ship ML systems that serve customers, not just publish papers.

**What is the bar raiser?**
Amazon assigns one interviewer as a "bar raiser" — someone outside the hiring team whose job is to ensure the candidate raises the average talent bar. This person has veto power.

**How long does the process take?**
Typically 3–6 weeks. Amazon moves faster than Google but slower than Meta.

## Preparation Checklist

- [ ] Complete 100+ LeetCode problems (focus on medium difficulty, practical problems)
- [ ] Prepare 2 STAR stories for each of Amazon's 16 Leadership Principles
- [ ] Practice 4+ ML system design problems with customer-impact framing
- [ ] Review ML fundamentals: classification metrics, ensemble methods, feature engineering
- [ ] Study Amazon's ML services (SageMaker, Rekognition, Comprehend)
- [ ] Practice explaining technical decisions in terms of customer value
- [ ] Prepare to discuss trade-offs between model accuracy and latency
- [ ] Do 2+ mock behavioral interviews focusing on deep follow-up questions
- [ ] Study RAG architecture on AWS: Bedrock Knowledge Bases, OpenSearch, chunking strategies
- [ ] Review agentic AI patterns: Bedrock AgentCore, tool schemas, guardrails, multi-agent workflows
- [ ] Understand LLM evaluation: hallucination detection, Bedrock Guardrails, A/B testing GenAI features
- [ ] Practice GenAI system design with AWS constraints (latency, compliance, cost)

## Resources

- [Amazon Leadership Principles](https://www.amazon.jobs/en/principles)
- [LeetCode Amazon-tagged problems](https://leetcode.com/company/amazon/)
- [AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/)
- [Designing Data-Intensive Applications by Martin Kleppmann](https://dataintensive.net/)
- [Amazon Science Publications](https://www.amazon.science/publications)
- [AWS Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [Amazon Bedrock AgentCore](https://aws.amazon.com/bedrock/agentcore/)
- [Amazon Science GenAI Publications](https://www.amazon.science/publications?q=generative+ai)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the role of the \"bar raiser\" in Amazon&#39;s interview process?", "options": ["They conduct the recruiter screen", "They are an interviewer from outside the hiring team with veto power to ensure the candidate raises the talent bar", "They make the final salary offer", "They manage the onboarding process after hiring"], "correct": 1, "explanation": "The bar raiser is a specially trained interviewer from outside the hiring team whose job is to ensure the candidate raises the average talent bar. They have veto power over the hiring decision, adding an extra layer of quality control."}, {"question": "How are Amazon&#39;s Leadership Principles weighted in the interview evaluation?", "options": ["They are a minor consideration compared to technical skills", "They are equally weighted with technical performance", "They only matter for management roles", "They are evaluated only during the recruiter screen"], "correct": 1, "explanation": "Leadership Principles are equally weighted with technical performance at Amazon. A candidate with strong technical skills but weak LP stories will not receive an offer, making behavioral preparation critical."}, {"question": "What type of ML does Amazon primarily value for most roles?", "options": ["Theoretical ML research focused on publishing papers", "Applied ML that ships systems serving customers", "Pure mathematics and statistical theory", "Hardware design for ML accelerators"], "correct": 1, "explanation": "Amazon primarily values applied ML for most roles. They want people who can ship ML systems that serve customers, not just publish papers. This reflects Amazon&#39;s customer-obsessed culture."}, {"question": "What coding difficulty level should candidates expect at Amazon?", "options": ["Easy LeetCode problems only", "Hard competitive programming problems", "Medium LeetCode problems with a focus on practical applications", "No coding questions, only ML theory"], "correct": 2, "explanation": "Amazon&#39;s coding interviews focus on medium-difficulty LeetCode problems with emphasis on practical applications like processing log files, implementing caches, or building rate limiters, rather than competitive programming tricks."}, {"question": "How many STAR stories should you prepare for each of Amazon&#39;s Leadership Principles?", "options": ["One story per principle is sufficient", "At least 2 stories per principle", "Only for the top 5 most important principles", "Stories are optional if your technical skills are strong"], "correct": 1, "explanation": "Amazon recommends preparing at least 2 STAR stories for each of the 16 Leadership Principles. Interviewers probe deeply with follow-up questions, so having multiple stories ensures you can provide specific examples under pressure."},{"question": "What is the role of Bedrock Guardrails in an Amazon GenAI system?", "options": ["To optimize model inference latency", "To implement content filtering, PII redaction, and hallucination detection for LLM inputs and outputs", "To manage model training pipelines", "To provide vector search capabilities"], "correct": 1, "explanation": "Bedrock Guardrails provides configurable safeguards for GenAI applications including content filtering, PII redaction, hallucination detection, and topic restrictions. It is a key component for deploying responsible AI on AWS."},{"question": "Why is an embedding refresh strategy important in a RAG system that handles frequently updated documents?", "options": ["Embeddings degrade over time and need to be recalculated for accuracy", "When source documents change daily, stale embeddings lead to outdated or incorrect retrieval results &#8212; a refresh strategy keeps the vector index synchronized", "Embedding models need to be retrained periodically", "It is only important for compliance, not accuracy"], "correct": 1, "explanation": "In enterprise RAG systems like Amazon Seller Support, policies update daily. If the vector index contains stale embeddings, the system may retrieve outdated policy information, leading to incorrect answers. An embedding refresh strategy ensures the index reflects the latest document state."}]'></div>

<div class="flashcard-deck" data-deck-id="amazon-company-guide" data-cards='[
  {"front": "What is the role of the bar raiser in Amazon's interview process?", "back": "An interviewer from outside the hiring team with veto power to ensure the candidate raises the average talent bar."},
  {"front": "How are Amazon's Leadership Principles weighted in evaluations?", "back": "Equally weighted with technical performance. A candidate with strong technical skills but weak LP stories will not receive an offer."},
  {"front": "What type of ML does Amazon primarily value for most roles?", "back": "Applied ML that ships systems serving customers, not publishing papers. Amazon wants people who build ML products for customers."},
  {"front": "What coding difficulty should candidates expect at Amazon?", "back": "Medium LeetCode problems with a focus on practical applications like hash maps, trees, and strings. Arrays and BFS/DFS are common."},
  {"front": "What is Amazon's approach to GenAI system design?", "back": "RAG on AWS (Bedrock Knowledge Bases, OpenSearch), agentic AI (Bedrock AgentCore), LLM evaluation, hallucination detection, and Bedrock Guardrails."},
  {"front": "How does Amazon's 6-pager culture affect ML design interviews?", "back": "Design docs get read silently then grilled line by line. Expect deep probing on RAG architecture, chunking strategies, and vector index design."},
  {"front": "How long does Amazon's interview process typically take?", "back": "3-6 weeks. Amazon moves faster than Google but slower than Meta."}
]'></div>
