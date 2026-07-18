---
title: "Context Engineering"
tags:
  - genai
  - context-engineering
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Context Engineering

## TL;DR

Context engineering has replaced prompt engineering as the skill that distinguishes junior from senior agent builders. Prompts get the message right; context engineering gets the entire input — system prompt, tools, retrieved documents, conversation history, and memory — right within a fixed token budget. Agents fail on state management far more often than phrasing. A well-crafted prompt in a rotting, oversize context still produces garbage output.

## Intuition

Think of a control room with a fixed-size status board. Prompt engineering is how you phrase the announcement to the crew. Context engineering is everything else: what gauges are visible, what readings are pinned to the board vs. stored in binders, what the crew's standing orders say, which tools hang on the wall, and what gets removed when the board fills up. A perfectly worded instruction is useless if the board shows last quarter's numbers, the tool rack is empty, and the crew's orders conflict with the current mission.

Context engineering asks: *What does the model see on every call, and is it what it needs to succeed?*

## How This Section Fits

```mermaid
graph TD
    subgraph "Prompt Engineering"
        PE["Phrasing, examples, role assignment<br/>'What does the message say?'"]
    end
    subgraph "Context Engineering"
        CE["Budgets, rot detection, compaction, harness<br/>'What does the model see?'"]
    end
    subgraph "RAG"
        RAG["Retrieval from external knowledge<br/>'What facts are available?'"]
    end
    subgraph "Memory & State"
        MEM["Episodic, semantic, procedural storage<br/>'What has happened before?'"]
    end

    PE -->|"narrows to"| CE
    RAG -->|"feeds into"| CE
    MEM -->|"feeds into"| CE
    CE -->|"produces"| INPUT["Assembled Context Window"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

- **[Prompt Engineering](../prompt-engineering/prompting-techniques.md)** handles what the message says. Context engineering handles the budget the message competes in, the state it carries, and the decay it suffers.
- **[RAG](../rag/rag-fundamentals.md)** is one source of context content. Context engineering decides how much to retrieve, when, and whether it displaces history.
- **[Memory & State](../agentic-systems/memory-and-state.md)** and **[Memory Architectures](../agentic-systems/memory-architectures.md)** define *what* can be remembered. Context engineering defines *what fits in the window this turn*.

## Pages in This Section

| Page | What It Covers |
|------|----------------|
| [Context Budgeting](context-budgeting.md) | Token allocation per component, marginal value, compression, just-in-time retrieval |
| [Context Rot](context-rot.md) | Long-context degradation, position bias, failure taxonomy, detection |
| [Compaction and Memory](compaction-and-memory.md) | Summarization vs. verbatim preservation, structured scratchpads, session writes |
| [Agent Harness Engineering](agent-harness-engineering.md) | System-prompt architecture, tool quality, sub-agent isolation, context tracing |

## Interview Angle

Interviewers test context engineering through debugging scenarios, not definitions. Expect a trajectory like: "Here's an agent that fails after turn 15 — debug it" or "Your context window is 32K tokens and tool definitions take 20K — where do you cut?"

**Common question phrasings:**

- "Your agent quality degrades after 10 turns. Walk me through your debugging process."
- "You have 32K tokens per turn. Allocate the budget: instructions, tools, history, retrieval."
- "When would you preload a document vs. retrieve it on demand?"
- "Design the context management for a 200-turn coding agent."
- "What's the difference between a bad prompt and bad context management?"
- "Your agent keeps using the wrong tool. Is it a prompt problem or a context problem?"
- "Why does needle-in-a-haystack not measure real agent performance?"
- "How do you trace what the model actually saw when it made a bad decision?"

## Common Mistakes

- **Confusing prompt engineering with context engineering.** A perfect prompt in a context full of stale history and irrelevant tools still fails. They operate at different levels.
- **Ignoring the fixed budget.** Every component competes for tokens. Adding more retrieval means less history unless you consciously manage the trade-off.
- **No observability.** Most teams cannot answer "what was in the context when the agent failed." Without tracing, context engineering is guesswork.
- **Treating context as static.** Context degrades across turns. What worked at turn 1 rots by turn 20. Compaction and refresh are continuous operations, not one-time setup.

## Code: Minimal Context Assembler

A context engineer's core artifact is the assembler — code that builds the model's input from components within a budget. Here's a minimal version:

```python
from dataclasses import dataclass

@dataclass
class ContextBudget:
    max_tokens: int
    instructions_pct: float = 0.10
    tools_pct: float = 0.20
    retrieval_pct: float = 0.30
    history_pct: float = 0.35
    examples_pct: float = 0.05

    def allocate(self):
        return {k: int(self.max_tokens * v)
                for k, v in self.__dict__.items()
                if k.endswith('_pct')}

class ContextAssembler:
    def __init__(self, budget: ContextBudget):
        self.budget = budget

    def build(self, instructions, tools, retrieval, history, examples):
        allocation = self.budget.allocate()
        parts = {
            'instructions': instructions,
            'tools': tools,
            'retrieval': retrieval,
            'history': history,
            'examples': examples
        }
        assembled = {}
        overflow = {}
        for name, content in parts.items():
            limit = allocation.get(name + '_tokens', allocation.get(name + '_pct'))
            if len(content) <= limit:
                assembled[name] = content
            else:
                assembled[name] = content[:limit]
                overflow[name] = len(content) - limit
        return assembled, overflow
```

This assembler is the dividing line between prompt engineering and context engineering: prompts stop at the message, context engineering builds the assembler.

## Connections

- **[Prompt Engineering vs. Context Engineering](../comparisons/prompt-vs-context-engineering.md)**: The dedicated comparison page. Scope, failure modes, and skills tested.
- **[Prompting Techniques](../prompt-engineering/prompting-techniques.md)**: Prompt-level strategies that operate inside the context budget.
- **[RAG Fundamentals](../rag/rag-fundamentals.md)**: The retrieval component that context budgeting allocates tokens to.
- **[Memory Architectures](../agentic-systems/memory-architectures.md)**: What compaction writes to and reads from.
- **[Context Windows](../llm-internals/context-windows.md)**: The hardware limit that context engineering works within.

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What is the primary reason agents fail in production according to context engineering?",
    "options": [
      "Poorly worded prompts",
      "State management failures rather than phrasing problems",
      "Insufficient model capability",
      "Lack of fine-tuning"
    ],
    "correct": 1,
    "explanation": "Context engineering argues that most agent failures come from state management — stale history, irrelevant tools, budget overflows — not from how the prompt is phrased."
  },
  {
    "question": "How does context engineering relate to prompt engineering?",
    "options": [
      "They are the same discipline with different names",
      "Prompt engineering handles message content; context engineering handles the entire input stream and budget",
      "Context engineering replaces prompt engineering entirely",
      "Prompt engineering is a subset of fine-tuning"
    ],
    "correct": 1,
    "explanation": "Prompt engineering focuses on what the message says. Context engineering manages the entire input — system prompt, tools, retrieved docs, history, memory — within a token budget."
  },
  {
    "question": "What does context budgeting primarily manage?",
    "options": [
      "Which model to use for each task",
      "Token allocation across instructions, examples, retrieval, history, and tool schemas",
      "The number of turns in a conversation",
      "The temperature setting for generation"
    ],
    "correct": 1,
    "explanation": "Context budgeting tracks where tokens go across all components and manages trade-offs between them within the fixed window."
  },
  {
    "question": "Why is needle-in-a-haystack insufficient for measuring real agent performance?",
    "options": [
      "It tests retrieval but not the multi-turn degradation agents actually face",
      "It is too expensive to run at scale",
      "It only works with short contexts",
      "It measures latency rather than accuracy"
    ],
    "correct": 0,
    "explanation": "Needle-in-a-haystack tests single-turn retrieval from long contexts. Real agents degrade over many turns due to accumulated irrelevant history, tool bloat, and positioning effects."
  },
  {
    "question": "What does context rot refer to?",
    "options": [
      "The model forgetting its own training data",
      "Degradation of context quality over multi-turn interactions due to irrelevant history, position bias, and contradictory content",
      "Hardware failure in GPU memory",
      "The process of encrypting stored contexts"
    ],
    "correct": 1,
    "explanation": "Context rot describes how context quality decays across turns — old information becomes stale, irrelevant history accumulates, and contradictory content confuses the model."
  }
]'></div>
