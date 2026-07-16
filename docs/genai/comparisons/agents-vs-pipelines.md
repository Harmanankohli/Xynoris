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

## Definitions

**Deterministic Pipeline:** A fixed sequence of LLM calls and transformations, defined as a DAG. Each step's output feeds the next. The flow is predetermined — the LLM doesn't choose what to do next.

```mermaid
graph LR
    A[Extract fields] --> B[Classify intent]
    B --> C[Generate response]
    C --> D[Format output]
```

**Autonomous Agent:** An LLM that decides which actions to take, which tools to use, and when to stop. The flow is determined at runtime by the LLM's reasoning.

```mermaid
graph TD
    A[User query] --> B[LLM decides next action]
    B -->|Search| C[Web search]
    B -->|Calculate| D[Python executor]
    B -->|Ask| E[Clarification]
    C --> B
    D --> B
    E --> B
    B -->|Done| F[Final answer]
```

## Comparison Table

<div class="comparison-table" data-rows='[
  {"Dimension":"Reliability","Pipeline":"High (deterministic)","Agent":"Lower (non-deterministic)"},
  {"Dimension":"Debuggability","Pipeline":"Easy (trace each step)","Agent":"Hard (LLM reasoning is opaque)"},
  {"Dimension":"Cost predictability","Pipeline":"Fixed (known steps)","Agent":"Variable (depends on reasoning)"},
  {"Dimension":"Capability ceiling","Pipeline":"Limited to defined steps","Agent":"High (can use any tool)"},
  {"Dimension":"Latency","Pipeline":"Predictable","Agent":"Variable (may loop)"},
  {"Dimension":"Error handling","Pipeline":"Explicit (each step has fallbacks)","Agent":"Implicit (LLM decides)"},
  {"Dimension":"Best for","Pipeline":"Structured, regulated workflows","Agent":"Open-ended, exploratory tasks"}
]'></div>

## When to Use Pipelines

- **Document processing:** Extract → classify → summarize → format
- **Structured extraction:** Pull specific fields from unstructured text
- **Content moderation:** Score → flag → escalate → log
- **Data transformation:** Parse → validate → transform → load
- **Regulated workflows:** Where every step must be auditable

## When to Use Agents

- **Research tasks:** "Find me information about X and synthesize it"
- **Debugging:** "Why is this code failing?" → read files, run tests, search docs
- **Multi-step planning:** "Plan a trip to Japan" → search flights, hotels, activities
- **Tool use:** Interacting with APIs, databases, code execution
- **Exploration:** When the steps aren't known in advance

## The Middle Ground: Constrained Agents

```python
# Constrained agent: fixed tool set, structured output, guardrails
class ConstrainedAgent:
    def __init__(self):
        self.tools = [search, calculate, lookup]  # Fixed tool set
        self.max_steps = 5  # Prevent infinite loops
        self.output_schema = ResponseSchema  # Structured output

    def run(self, query: str) -> Response:
        for step in range(self.max_steps):
            action = self.llm.decide(query, self.tools)
            if action.type == "final_answer":
                return self.output_schema.parse(action.output)
            result = self.execute(action)
            query = self.update_context(query, result)
        return self.output_schema.parse(self.force_answer())
```

## Reliability Engineering for Agents

- **Structured output:** Force the agent to return typed responses (JSON schema)
- **Retry with reflection:** If the agent fails, let it reflect on the error and retry
- **Human-in-the-loop:** Add checkpoints where humans approve critical actions
- **Step limits:** Prevent infinite loops with max step counts
- **Tool restrictions:** Only allow safe, reversible tools
- **Observability:** Log every action, tool call, and reasoning step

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

