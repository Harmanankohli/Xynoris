---
title: "GenAI Comparisons"
tags:
  - genai
  - comparisons
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# GenAI Comparisons

## TL;DR

GenAI is full of false dichotomies. These comparison pages don't explain concepts — they help you **decide**: RAG vs. fine-tuning, open vs. closed models, agents vs. pipelines. Each includes a decision flowchart, cost crossover analysis, and interview-ready answers.

## Available Comparisons

- [RAG vs. Fine-Tuning](rag-vs-fine-tuning.md) — When to retrieve external knowledge vs. when to modify the model's behavior. The most common GenAI architecture decision.
- [Open vs. Closed Models](open-vs-closed-models.md) — When to use API providers (GPT-4, Claude) vs. self-hosted open-weight models (Llama, Mistral). Includes cost crossover analysis.
- [Agents vs. Pipelines](agents-vs-pipelines.md) — When to build deterministic workflows vs. autonomous LLM-driven systems. Reliability vs. flexibility trade-offs.
- [Autoregressive vs. Diffusion LMs](autoregressive-vs-diffusion-lms.md) — Comparing autoregressive (GPT-style) and diffusion-based (MDM, D3PM) language model architectures.
- [Prompt vs. Context Engineering](prompt-vs-context-engineering.md) — When to engineer prompts vs. when to engineer the context window and retrieval strategy.

## How to Use These Pages

Each comparison page follows the same structure:

1. **One-sentence answer** — the quick decision
2. **Decision flowchart** — visual guide for choosing
3. **Comparison table** — side-by-side on key dimensions
4. **When to use each** — concrete scenarios
5. **Cost analysis** — real numbers for planning
6. **Interview angle** — how to answer in interviews

These pages are high-value for interviews because comparison questions test judgment, not just knowledge.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Which GenAI comparison is most commonly asked in architecture interviews?", "options": ["Agents vs. Pipelines", "RAG vs. Fine-Tuning", "Open vs. Closed Models", "Prompt vs. Context Engineering"], "correct": 1, "explanation": "RAG vs. Fine-Tuning is the most common GenAI architecture decision and the most frequently asked comparison question in interviews. It represents the fundamental choice between retrieval-based augmentation and model behavior modification."}, {"question": "What is the primary trade-off in the Agents vs. Pipelines decision?", "options": ["Cost vs. speed", "Reliability vs. flexibility", "Accuracy vs. latency", "Open-source vs. proprietary"], "correct": 1, "explanation": "The core trade-off in Agents vs. Pipelines is reliability (deterministic workflows with predictable behavior) vs. flexibility (autonomous LLM-driven systems that can adapt to unexpected situations). Pipelines are more reliable but less flexible; agents are more flexible but less reliable."}, {"question": "Why are comparison pages particularly valuable for technical interviews?", "options": ["They provide memorizable facts", "They test judgment and decision-making, not just knowledge recall", "They are shorter and easier to read", "They contain more code examples"], "correct": 1, "explanation": "Comparison pages test judgment and decision-making ability rather than pure knowledge recall. Interview questions like \"When would you use RAG vs. fine-tuning?\" require understanding trade-offs, cost implications, and contextual decision-making — higher-order thinking that distinguishes experienced practitioners from those who have only read documentation."}]'></div>
