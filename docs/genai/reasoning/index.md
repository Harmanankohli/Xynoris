---
title: "Reasoning & Test-Time Compute"
tags:
  - genai
  - reasoning
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Reasoning & Test-Time Compute

## TL;DR

Reasoning models (OpenAI o-series, DeepSeek-R1, Gemini with thinking, Claude with extended thinking) achieve higher accuracy by **spending more compute at inference time** rather than adding more parameters. Instead of producing an answer in one forward pass, they generate long chains of intermediate reasoning — essentially "thinking out loud" — before arriving at a final answer. This shifts the scaling law from **train-time compute** (bigger models, more training data) to **test-time compute** (more inference tokens, smarter search). The result: a 7B model that "thinks hard" can match a 70B model that answers immediately on tasks like math, code, and logic.

## Intuition

Consider two students taking an exam. Student A (a large dense model) is extremely knowledgeable but writes down the first answer that comes to mind. Student B (a reasoning model) is less knowledgeable but works through each problem step-by-step, checking their work and backtracking when something doesn't add up. On easy questions, Student A is faster and equally accurate. On hard questions — multi-step math, complex logic, code debugging — Student B's systematic approach wins despite having less raw knowledge.

The insight is that **reasoning is a form of computation**. A single forward pass through a Transformer is a fixed-depth computation — it can only do "thinking" proportional to the number of layers. By generating intermediate tokens, the model effectively creates a variable-depth computation: each reasoning step is an additional "layer" of processing. More tokens = more computation = better answers, up to a point.

!!! tip "Key Insight"
    The fundamental trade-off: **train-time compute** (bigger model, more FLOPs during pre-training) vs **test-time compute** (more inference tokens per query). A 7B model with 10× inference tokens can match a 70B model with 1× inference tokens on reasoning tasks — at a fraction of the total training cost.

## The Reasoning Model Landscape

### Who's Who

| Model / Family | Organization | Key Technique | Year |
|---------------|-------------|---------------|------|
| o1, o3, o4-mini | OpenAI | RL-trained reasoning (CoT + search) | 2024–2025 |
| DeepSeek-R1 | DeepSeek | GRPO on verifiable rewards | 2025 |
| Gemini 2.5 with thinking | Google | Extended thinking tokens | 2025 |
| Claude with extended thinking | Anthropic | Budget-forced reasoning | 2025 |
| QwQ / Qwen with thinking | Alibaba | RL + distillation | 2025 |

### What Makes a "Reasoning Model"

A reasoning model is any model that has been trained (or prompted) to generate **intermediate reasoning steps** before producing a final answer. The key properties:

1. **Long chain-of-thought**: The model generates hundreds to thousands of tokens of reasoning before answering.
2. **Self-verification**: The model checks its own work, catches errors, and backtracks.
3. **Inference-time scaling**: Accuracy improves as you allow more reasoning tokens (up to a ceiling).
4. **Trained, not just prompted**: Unlike few-shot CoT prompting, reasoning models are specifically trained (via RL or distillation) to reason effectively.

### Train-Time vs Test-Time Compute

```mermaid
graph LR
    A[Fixed Budget] --> B{How to spend it?}
    B --> C[Train-Time Compute]
    B --> D[Test-Time Compute]
    C --> C1[Bigger model]
    C --> C2[More training data]
    C --> C3[More training steps]
    D --> D1[Longer chain-of-thought]
    D --> D2[Search / best-of-N]
    D --> D3[Verifier-guided refinement]
    C1 --> E[Higher accuracy]
    C2 --> E
    C3 --> E
    D1 --> E
    D2 --> E
    D3 --> E

linkStyle default stroke:#888,stroke-width:1.5px;
```

The scaling laws perspective: Chinchilla scaling laws tell us how to optimally split compute between model size and data. Reasoning models add a **third axis** — inference compute. The optimal split depends on the task:

- **Easy tasks** (simple QA, formatting): Train a small model, use minimal inference tokens.
- **Hard tasks** (math olympiad, code generation): Train a medium model, use lots of inference tokens.
- **Very hard tasks** (research, novel proofs): You may hit the reasoning ceiling — more tokens don't help because the model lacks the knowledge.

## Section Map

This section covers the theory and practice of reasoning models:

1. **[Test-Time Compute](test-time-compute.md)** — The inference-time scaling toolkit: chain-of-thought, self-consistency, best-of-N, tree search, verifiers, and budget forcing. How to trade latency for accuracy.

2. **[Reasoning RL](reasoning-rl.md)** — How reasoning models are trained: RLVR, GRPO, reward design, emergent behaviors, and the R1/o-series recipe.

3. **[Reasoning Distillation](reasoning-distillation.md)** — Compressing reasoning ability into smaller models via SFT on teacher traces. The R1-distill approach.

4. **[Agentic Reasoning](agentic-rl.md)** — Using RL to train agents for tool use, code execution, and multi-step planning in open-ended environments.

5. **[Latent Reasoning](latent-reasoning.md)** — Reasoning in continuous latent space without generating intermediate tokens, enabling faster and more efficient inference.

## Who Asks This

- **ML Engineers**: "How do I add reasoning to my production model?" — needs to understand test-time compute trade-offs and distillation.
- **Research Scientists**: "What's the training recipe for R1?" — needs GRPO, reward design, and curriculum details.
- **System Designers**: "How do I serve a reasoning model cost-effectively?" — needs latency/cost analysis and budget forcing.
- **Interview Candidates**: Expect questions on RLVR vs RLHF, GRPO vs PPO, verifier types, and test-time scaling laws.

## The Big Picture

```mermaid
graph TD
    A[Pre-trained LLM] --> B{Reasoning Training}
    B --> C[RL on Verifiable Rewards]
    B --> D[Distillation from Teacher]
    C --> C1[DeepSeek-R1 recipe]
    C --> C2[o-series recipe]
    D --> D1["R1-distill: SFT on teacher CoT"]
    C1 --> E[Reasoning Model]
    D1 --> E
    E --> F{Inference Strategy}
    F --> G["Direct: long CoT"]
    F --> H[Self-consistency voting]
    F --> I[Best-of-N + verifier]
    F --> J[Tree search / MCTS]
    G --> K[Answer]
    H --> K
    I --> K
    J --> K

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Connections

- **→ [Test-Time Compute](test-time-compute.md)**: The "how" — specific techniques for spending inference compute wisely.
- **→ [Reasoning RL](reasoning-rl.md)**: The "training recipe" — how to build reasoning models from scratch.
- **→ [Reasoning Distillation](reasoning-distillation.md)**: The "compression" — how to get reasoning into smaller models.
- **→ [Agentic Reasoning](agentic-rl.md)**: RL for agentic behavior — tool use, code execution, multi-step planning.
- **→ [Latent Reasoning](latent-reasoning.md)**: Reasoning without intermediate tokens — faster and more efficient.
- **→ [RLHF & Alignment](../post-training/preference-optimization-advanced.md)**: Reasoning RL builds on the same RL infrastructure used for alignment.
- **→ [Prompt Engineering](../prompt-engineering/prompting-techniques.md)**: Chain-of-thought prompting is the zero-training baseline for reasoning.

## Quick Navigation

!!! tip "Where to Start"
    **New to reasoning models?** Begin with [Test-Time Compute](test-time-compute.md) to understand the techniques, then [Reasoning RL](reasoning-rl.md) to learn training recipes.
    
    **Want to add reasoning to production?** Focus on [Test-Time Compute](test-time-compute.md) for inference strategies and [Reasoning Distillation](reasoning-distillation.md) for smaller models.
    
    **Interested in agents?** Jump to [Agentic RL](agentic-rl.md) for tool use and planning, then explore [Latent Reasoning](latent-reasoning.md) for efficiency.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental trade-off between train-time and test-time compute?", "options": ["Latency vs. throughput", "Model size and training cost vs. inference tokens per query", "Accuracy vs. cost", "Open-source vs. proprietary models"], "correct": 1, "explanation": "The core trade-off is between train-time compute (bigger model, more training FLOPs) and test-time compute (more inference tokens per query). A 7B model with 10× inference tokens can match a 70B model with 1× inference tokens on reasoning tasks — at a fraction of the training cost. This is the key insight behind reasoning models."}, {"question": "What distinguishes a reasoning model from a standard LLM with chain-of-thought prompting?", "options": ["Reasoning models are always larger", "Reasoning models are specifically trained via RL or distillation to generate effective reasoning steps, not just prompted to do so", "Reasoning models use different tokenizers", "Reasoning models can only solve math problems"], "correct": 1, "explanation": "Unlike few-shot CoT prompting, reasoning models are specifically trained (via RL with verifiable rewards like GRPO, or via distillation from teacher traces) to reason effectively. This training produces emergent behaviors like self-verification, backtracking, and strategic exploration that prompting alone cannot reliably induce."}, {"question": "According to the inference-time scaling principle, how does accuracy improve in reasoning models?", "options": ["By increasing model parameters", "By using higher temperature sampling", "By allowing more reasoning tokens (up to a ceiling) during inference", "By fine-tuning on more training data"], "correct": 2, "explanation": "Reasoning models exhibit inference-time scaling: accuracy improves as you allow more reasoning tokens during inference, up to a task-specific ceiling. This creates a variable-depth computation where each reasoning token is effectively an additional layer of processing. More tokens = more computation = better answers, until the model hits the limits of its knowledge or reasoning capability."}]'></div>
