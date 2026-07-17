---
title: "Agent Harness Engineering"
tags:
  - genai
  - context-engineering
  - agent-harness
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Agent Harness Engineering

## TL;DR

The harness — the code that constructs and manages the LLM's input — is the product. System prompt architecture, tool definition quality, response format enforcement, and sub-agent context isolation are engineering decisions that determine agent reliability more than model choice or fine-tuning. A well-engineered harness treats the system prompt as layered architecture (base rules, session context, turn-level instructions), tool descriptions as a discovery problem, and sub-agent boundaries as security contracts.

???+ eli5 "🧸 Explain Like I'm 5"
    The harness is the scaffolding around the AI model — the code that decides what instructions to give it, what tools to offer, and what format to expect back. Think of it as the cockpit that the AI pilot works in: a well-designed cockpit puts the most important information front and center. Most agent failures aren't the model's fault — they're the harness's fault: bad tool descriptions, instructions that contradict each other, or no way to handle errors.

## Intuition

The harness is the cockpit of an aircraft. The pilot (LLM) has a standard set of instruments and controls, but how they're arranged, labeled, and prioritized determines whether the pilot flies effectively or crashes. A badly designed cockpit buries the altimeter behind less critical gauges and labels the eject button "emergency exit." A good cockpit respects priority, groups related controls, and makes critical information impossible to miss.

The harness is that cockpit. You design what the model sees, in what order, with what labels, and under what constraints. It is the single highest-leverage engineering investment you can make in agent reliability.

=== "System Prompt Architecture"

    **Layered system prompt** — three tiers with clear priority

    A flat system prompt is the most common failure mode. Layered architecture solves this:

    - **Layer 1 (Base Constitution):** Identity, safety rules, output conventions — 500-1K tokens, changes rarely
    - **Layer 2 (Session Context):** User preferences, project context, tool registry — per-session
    - **Layer 3 (Turn-Level):** Current task — most dynamic, overrides Layer 2 only
    - **Priority:** Layer 1 > Layer 2 > Layer 3

    ```python
    class LayeredSystemPrompt:
        def assemble(self):
            return "\n\n".join([
                "## Constitution — Always applies", self.layers[1],
                "## Session Context — Current state", self.layers[2],
                "## Current Task — Overrides Layer 2 only", self.layers[3],
            ])
    ```

=== "Tool Definition Quality"

    **Principles for discoverable, usable tool definitions** (200-500 tokens each, 50 tools = 10K-25K tokens)

    - **Name for discoverability:** `get_user` > `retrieve_user_data`
    - **Describe what it does, not what it is:** "When would I call this?"
    - **Parameter descriptions prevent errors:** Most common failure is wrong value type/format
    - **Error messages are context too:** Design responses for self-correction

    **Skills: Procedural Knowledge Loaded on Demand** — reusable bundles loaded only when needed

    ```python
    class SkillRegistry:
        def load(self, skill_names):
            # Load only requested skills' instructions + tools
            ...
    ```

=== "Sub-Agent Context Isolation"

    **Principle of least privilege** applied to LLM contexts

    - **Always:** Task instructions + task-specific data
    - **Sometimes:** System-level constraints (safety rules, output format)
    - **Never:** Full conversation history, tool list, or memory

    Prevents confusion, data leakage, and instruction injection from parent context.

=== "When to Choose"

    **Context Observability** — Trace every call in production. You cannot fix what you cannot see.

    **Per component:** Token count + % of budget, source (system prompt, tool registry, retrieval, history), age in turns, truncation status.

    | Scenario | Recommended |
    |----------|------------|
    | Single-purpose agent | Flat system prompt + basic tools |
    | Multi-task agent | Layered prompt + skills |
    | Sensitive data handling | Sub-agent isolation |
    | Production debugging | Context tracing |
    | 50+ tools | Skill-based progressive disclosure |

!!! example "Real-world example: OpenClaw"
    [OpenClaw](https://ppaolo.substack.com/p/openclaw-system-architecture-overview) is a self-hosted personal AI assistant reachable through Telegram, WhatsApp, and other messaging channels. Its harness exemplifies the patterns from this page: the system prompt is assembled dynamically from a base config (Layer 1), per-channel session state (Layer 2), and per-turn instructions (Layer 3). Skills — translation, summarization, web search — load on demand from a registry, keeping the context window proportional to the current task. Sub-agents for sandboxed code execution receive only task context, not the full conversation history. See [Personal AI Assistant](../../ml-system-design/genai-case-studies/personal-ai-assistant.md) for the full architecture walkthrough.

## Interview Angle

Harness engineering questions test architectural judgment — how to structure a complex system prompt, when to use sub-agents, and how to make tool definitions that models actually use. The best answers show concrete naming and structuring decisions.

**Common question phrasings:**

- "Design the harness for a customer support agent with 200 tools."
- "Sub-agent vs. one big context — when and why?"
- "Your agent uses the wrong tool 30% of the time. Is it the tool definition or the system prompt?"
- "How do you structure a system prompt for an agent that handles billing AND technical support?"
- "Design a skills system for an agent with 50 capabilities."
- "Your sub-agent produces output inconsistent with the parent's instructions. What went wrong?"
- "How do you trace what the model saw when it made a bad tool call?"
- "What information crosses the boundary between a parent agent and a sub-agent?"

## Common Mistakes

- **Flat system prompts.** A single blob combines safety rules, session context, and task instructions. Contradictions emerge, priority is ambiguous, and every instruction has equal weight.
- **Verbose tool definitions.** 200-word descriptions with implementation details. The model doesn't need to know the database schema — it needs to know when to call the tool and what it returns.
- **No skill isolation.** Loading all 50 tool definitions for a "reset password" request. Skills should limit the context to only the tools the current task needs.
- **Leaking parent context to sub-agents.** The sub-agent inherits irrelevant history, becomes confused, or acts on data it shouldn't have access to.
- **No context tracing.** "The agent made a bad decision — we don't know what it saw." Without tracing, harness engineering is guessing.

## Connections

- **[Context Budgeting](context-budgeting.md)**: Tool-schema slimming and progressive disclosure as budgeting strategies.
- **[Context Rot](context-rot.md)**: How poorly designed harnesses accelerate context degradation.
- **[Compaction and Memory](compaction-and-memory.md)**: Memory writes happen through harness-defined tools.
- **[Prompt Engineering vs. Context Engineering](../comparisons/prompt-vs-context-engineering.md)**: The boundary between single-message prompt design and full-system harness design.
- **[Multi-Agent Orchestration](../agentic-systems/multi-agent-orchestration.md)**: Sub-agent communication patterns and context isolation boundaries.
- **[LLM Observability](../production-patterns/llm-observability.md)**: Tracing and monitoring harness performance.
- **[Tool Use](../agentic-systems/tool-use.md)**: The mechanics of tool calling that harness design supports.

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "What is the recommended structure for system prompts?",
    "options": [
      "A single flat text block for simplicity",
      "Three layers: base constitution (stable rules), session context (per-user), turn-level instructions (per-request)",
      "Put everything in Layer 2 to keep it dynamic",
      "Split into two files: one for safety, one for everything else"
    ],
    "correct": 1,
    "explanation": "Layered architecture prevents contradictions and establishes priority. Layer 1 (base) > Layer 2 (session) > Layer 3 (turn). Each layer has a different change frequency."
  },
  {
    "question": "What is the most effective strategy for reducing tool-definition token bloat?",
    "options": [
      "Remove all tool descriptions and rely on names only",
      "Progressive disclosure through skills \u2014 load only the tools needed for the current task phase",
      "Use one combined tool with a generic name",
      "List all tools in a single text paragraph"
    ],
    "correct": 1,
    "explanation": "Progressive disclosure loads only relevant tools per task phase. Removing descriptions breaks usability; generic names hurt discoverability."
  },
  {
    "question": "What should a sub-agent inherit from its parent?",
    "options": [
      "The full parent conversation history and tool list",
      "Only task instructions and task-specific data, plus system-level constraints",
      "The parent\u2019s entire memory store",
      "Nothing \u2014 sub-agents always start from a blank context"
    ],
    "correct": 1,
    "explanation": "Sub-agents should receive only what they need: task instructions, task data, and system-level constraints. Full history and irrelevant tools cause confusion and present security risks."
  },
  {
    "question": "What is the most important characteristic of a good tool description?",
    "options": [
      "It describes the implementation in detail",
      "It answers \u201cWhen would I call this?\u201d and \u201cWhat happens when I call it?\u201d",
      "It is as short as possible (under 20 characters)",
      "It lists every possible error code"
    ],
    "correct": 1,
    "explanation": "Tool descriptions should guide the model\u2019s decision to call the tool. Implementation details are noise; the model needs to know the tool\u2019s purpose and effect."
  },
  {
    "question": "What is the first step when debugging a failed agent decision?",
    "options": [
      "Rewrite the system prompt",
      "Replay the context trace to see exactly what the model saw",
      "Switch to a different model",
      "Add more retrieved documents"
    ],
    "correct": 1,
    "explanation": "Context tracing records every component of the assembled input. Without it, debugging is guessing. The first step is always to inspect what the model actually received."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="agent-harness-engineering" data-cards='[{"front": "What is the recommended system prompt structure?", "back": "Three layers: Layer 1 (Base Constitution), Layer 2 (Session Context), Layer 3 (Turn-Level Instructions). Layer 1 overrides 2 overrides 3."}, {"front": "How to reduce tool-definition token bloat?", "back": "Progressive disclosure through skills: load only tools needed for the current task phase."}, {"front": "What should a sub-agent inherit from parent?", "back": "Only task instructions, task data, and system constraints. Never full history, tool list, or memory."}, {"front": "What makes a good tool description?", "back": "It answers when to call the tool and what happens when you call it. Implementation details are noise."}, {"front": "First step debugging a failed agent decision?", "back": "Replay the context trace to see exactly what the model saw."}, {"front": "What is least-privilege context?", "back": "Give each sub-agent only necessary context. Full parent history causes confusion and security risks."}]'></div>

