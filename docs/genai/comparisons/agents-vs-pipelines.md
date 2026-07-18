---
title: "Agents vs. Pipelines"
tags:
  - genai
  - comparisons
  - agents
  - "difficulty: intermediate"
  - "company: meta"
  - "company: google"
last_reviewed: 2026-07
---

# Agents vs. Pipelines

## TL;DR

**Pipelines** are deterministic DAGs of LLM calls — predictable, debuggable, and cost-controllable. **Agents** are autonomous LLM-driven systems that decide their next action — flexible, powerful, but harder to debug and control. Use pipelines for high-stakes, regulated, predictable workflows. Use agents for open-ended tasks, exploration, and multi-step reasoning with unknown steps. The middle ground: **constrained agents** with fixed tool sets and guardrails.

???+ eli5 "🧸 Explain Like I'm 5"
    A pipeline is like a factory assembly line — step A always leads to step B, it's predictable, and easy to check. An agent is like a smart employee — it decides what to do next, can handle surprises, but sometimes goes off in unexpected directions. Pipelines are better when the task is known and mistakes are costly. Agents are better when the task is unpredictable and flexibility matters more than predictability.

=== "Pipelines"

    **Reliability:** High — deterministic, predictable
    **Debuggability:** Easy — trace each step
    **Cost predictability:** Fixed — known steps
    **Capability ceiling:** Limited to defined steps
    **Latency:** Predictable and consistent
    **Error handling:** Explicit — each step has fallbacks

    **Use when:**
    - Document processing: extract → classify → summarize → format
    - Structured extraction: pull specific fields from unstructured text
    - Content moderation: score → flag → escalate → log
    - Data transformation: parse → validate → transform → load
    - Regulated workflows: every step must be auditable

    ```mermaid
    graph LR
        A[Extract fields] --> B[Classify intent]
        B --> C[Generate response]
        C --> D[Format output]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "Agents"

    **Reliability:** Lower — non-deterministic
    **Debuggability:** Hard — LLM reasoning is opaque
    **Cost predictability:** Variable — depends on reasoning path
    **Capability ceiling:** High — can use any tool
    **Latency:** Variable — may loop
    **Error handling:** Implicit — LLM decides recovery

<div class="comparison-table" data-rows='[
  {"Dimension":"Reliability","Pipeline":"High (deterministic)","Agent":"Lower (non-deterministic)"},
  {"Dimension":"Debuggability","Pipeline":"Easy (trace each step)","Agent":"Hard (LLM reasoning is opaque)"},
  {"Dimension":"Cost predictability","Pipeline":"Fixed (known steps)","Agent":"Variable (depends on reasoning)"},
  {"Dimension":"Capability ceiling","Pipeline":"Limited to defined steps","Agent":"High (can use any tool)"},
  {"Dimension":"Latency","Pipeline":"Predictable","Agent":"Variable (may loop)"},
  {"Dimension":"Error handling","Pipeline":"Explicit (each step has fallbacks)","Agent":"Implicit (LLM decides)"},
  {"Dimension":"Best for","Pipeline":"Structured, regulated workflows","Agent":"Open-ended, exploratory tasks"}
]'></div>

    ```mermaid
    graph TD
        A[User query] --> B[LLM decides next action]
        B -->|Search| C[Web search]
        B -->|Calculate| D[Python executor]
        C --> B
        D --> B
        B -->|Done| F[Final answer]

linkStyle default stroke:#888,stroke-width:1.5px;
```

=== "When to Choose"

    **The middle ground: Constrained Agents**

    Fixed tool set + structured output + guardrails = production-ready agents:

    ```python
    class ConstrainedAgent:
        def __init__(self):
            self.tools = [search, calculate, lookup]
            self.max_steps = 5
            self.output_schema = ResponseSchema

        def run(self, query):
            for step in range(self.max_steps):
                action = self.llm.decide(query, self.tools)
                if action.type == "final_answer":
                    return self.output_schema.parse(action.output)
                result = self.execute(action)
                query = self.update_context(query, result)
    ```

    **Reliability engineering for agents:**
    - Structured output: typed responses (JSON schema)
    - Retry with reflection: reflect on error and retry
    - Human-in-the-loop: approval checkpoints for critical actions
    - Step limits: prevent infinite loops
    - Tool restrictions: only safe, reversible tools
    - Observability: log every action and reasoning step

```mermaid
quadrantChart
    title Agents vs Pipelines: Flexibility vs Reliability
    x-axis "Low Reliability" --> "High Reliability"
    y-axis "Low Flexibility" --> "High Flexibility"
    quadrant-1 "Agents (High flexibility, Low reliability)"
    quadrant-2 "Constrained Agents (Best of both)"
    quadrant-3 "Pipelines (Low flexibility, High reliability)"
    quadrant-4 "Neither (Low flexibility, Low reliability)"
    "Pure Pipeline": [0.9, 0.1]
    "Pure Agent": [0.2, 0.9]
    "Constrained Agent": [0.7, 0.7]
```

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Using agents for everything. Agents add non-determinism and cost — use pipelines when the workflow is predictable.
    - **Mistake:** No step limits on agents. Without max_steps, agents can loop indefinitely, burning tokens.
    - **Mistake:** Not logging agent actions. Every tool call and reasoning step should be logged for debugging.
    - **Mistake:** Skipping structured output. Agents returning free-text are harder to parse and validate downstream.
    - **Mistake:** Confusing "agent" with "better." An agent that picks the wrong tool is worse than a pipeline that always picks the right one.

## Interview Angle

!!! info "What Interviewers Want to Hear"
    - Clear mental model: pipelines for predictability, agents for flexibility
    - Trade-off analysis: reliability vs. capability
    - Practical experience: you've built one or both
    - Reliability engineering: how to make agents production-ready
    - The middle ground: constrained agents as a practical solution

**Common question phrasings:**

- "You're building an AI system that processes insurance claims. Would you use an agent or a pipeline?"
- "How would you make an agent more reliable for production use?"
- "When would you choose a deterministic pipeline over an autonomous agent?"
- "How do you prevent agents from going off-track?"

## Connections

- **Related:** [Agent Architectures](../agentic-systems/agent-architectures.md) — how agents work
- **Related:** [Tool Use](../agentic-systems/tool-use.md) — agent tool integration
- **Related:** [Structured Output](../production-patterns/structured-output.md) — constraining agent output
- **Related:** [Production Patterns](../production-patterns/index.md) — production considerations
- **Related:** [Deterministic Workflows](../agentic-systems/deterministic-workflows.md) — state machines, DAG pipelines, and prompt chaining as the controlled middle ground
- **Next:** [Boosting vs. Deep Learning](../../ml-fundamentals/comparisons/boosting-vs-deep-learning.md) — ML model selection

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "When should you use a pipeline instead of an agent?",
    "options": [
      "When you need maximum flexibility",
      "When the workflow is structured, regulated, and predictable",
      "When you want the LLM to decide the next step",
      "When you have unlimited budget"
    ],
    "correct": 1,
    "explanation": "Pipelines are deterministic and auditable — ideal for structured workflows where every step must be predictable and debuggable."
  },
  {
    "question": "What is a constrained agent?",
    "options": [
      "An agent with no tools",
      "An agent with a fixed tool set, step limits, and structured output",
      "A pipeline with LLM calls",
      "An agent that cannot make decisions"
    ],
    "correct": 1,
    "explanation": "Constrained agents balance flexibility and reliability: they can decide actions but within a fixed tool set, with step limits and structured output requirements."
  },
  {
    "question": "What is the main risk of autonomous agents in production?",
    "options": [
      "They are too slow",
      "Non-deterministic behavior makes debugging and cost control difficult",
      "They cannot use tools",
      "They are too expensive"
    ],
    "correct": 1,
    "explanation": "Agents are non-deterministic — the LLM decides what to do, making behavior unpredictable, debugging hard, and costs variable."
  },
  {
    "question": "Which reliability technique prevents agents from running indefinitely?",
    "options": [
      "Better prompts",
      "Step limits (max_steps) and structured output schemas",
      "Faster GPUs",
      "More training data"
    ],
    "correct": 1,
    "explanation": "Step limits prevent infinite loops, and structured output ensures the agent returns a valid response within a bounded number of steps."
  },
  {
    "question": "An insurance company needs to process claims with full audit trails. What do you recommend?",
    "options": [
      "Fully autonomous agent",
      "Deterministic pipeline with explicit logging at each step",
      "No LLM — use rule-based system only",
      "Agent with no constraints"
    ],
    "correct": 1,
    "explanation": "Insurance claims processing requires auditability and predictability. A deterministic pipeline with explicit logging ensures every step is traceable and compliant."
  }
]'></div>
<div class="flashcard-deck" data-deck-id="agents-vs-pipelines" data-cards='[{"front": "What is the main difference between a pipeline and an agent?", "back": "A pipeline is a deterministic DAG of LLM calls with predictable flow. An agent is an autonomous LLM-driven system that decides its next action at runtime, making it flexible but harder to debug."}, {"front": "When should you use a pipeline instead of an agent?", "back": "Use pipelines for high-stakes, regulated, predictable workflows where every step must be auditable. Use agents for open-ended tasks, exploration, and multi-step reasoning with unknown steps."}, {"front": "What is a constrained agent and why is it useful?", "back": "A constrained agent has a fixed tool set, step limits, and structured output. It balances flexibility and reliability, making it a practical middle ground for production."}, {"front": "What happens if an agent has no step limits?", "back": "Without max_steps, agents can loop indefinitely, burning tokens and increasing costs unpredictably. Step limits are essential reliability engineering."}, {"front": "Why is structured output important for agents?", "back": "Agents returning free-text are harder to parse and validate downstream. Structured output (JSON schema) forces typed responses that downstream systems can reliably process."}, {"front": "Name three reliability engineering techniques for production agents.", "back": "Structured output, retry with reflection, human-in-the-loop checkpoints, step limits, tool restrictions, and observability with logging of every action and reasoning step."}, {"front": "What is the common mistake of confusing 'agent' with 'better'?", "back": "An agent that picks the wrong tool is worse than a pipeline that always picks the right one. Agents add non-determinism and cost \u2014 use pipelines when the workflow is predictable."}]'></div>

