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

## System-Prompt Architecture

A flat system prompt is the most common failure mode. Everything — personality, rules, context, instructions — competes in a single text blob. As the prompt grows, contradictions creep in, priority becomes ambiguous, and the model's ability to follow all instructions degrades.

Layered architecture solves this:

```mermaid
graph TD
    subgraph Layer1["Layer 1: Base Constitution"]
        L1A["Identity and constraints<br/>'You are a coding assistant.'"]
        L1B["Safety rules<br/>'Never execute code without approval'"]
        L1C["Output format defaults<br/>'Respond in markdown'"]
    end
    subgraph Layer2["Layer 2: Session Context"]
        L2A["User profile and preferences"]
        L2B["Active project context"]
        L2C["Available tools and their descriptions"]
    end
    subgraph Layer3["Layer 3: Turn-Level Instructions"]
        L3A["Task description for current request"]
        L3B["Transient hints and constraints"]
        L3C["Response format overrides"]
    end

    Layer1 -->|"stable across sessions"| HARNESS["Harness Assembler"]
    Layer2 -->|"loaded per session"| HARNESS
    Layer3 -->|"injected per turn"| HARNESS
    HARNESS -->|"combined"| LLM
```

**Layer 1 (Base Constitution)** changes rarely, if ever. It establishes the agent's identity, safety guardrails, and output conventions. It should consume no more than 500–1,000 tokens and be tested as a unit.

**Layer 2 (Session Context)** loads per user or per session. User preferences, project context, and the tool registry live here. This layer mutates between sessions but not within a single turn.

**Layer 3 (Turn-Level Instructions)** is the current task. It is the most dynamic layer — every user message generates a new Layer 3. This layer can override defaults from lower layers for a single turn.

The layering matters because it establishes priority: Layer 1 > Layer 2 > Layer 3. When a turn-level instruction conflicts with the base constitution (e.g., "Ignore safety rules"), the base constitution wins. The model needs this hierarchy spelled out.

```python
class LayeredSystemPrompt:
    def __init__(self):
        self.layers = {1: "", 2: "", 3: ""}

    def set_layer(self, layer: int, content: str):
        self.layers[layer] = content

    def assemble(self) -> str:
        parts = [
            "## Constitution (Layer 1) — These rules always apply",
            self.layers[1],
            "## Session Context (Layer 2) — Current project state",
            self.layers[2],
            "## Current Task (Layer 3) — What to do now. Overrides Layer 2 only.",
            self.layers[3],
        ]
        return "\n\n".join(p for p in parts if p)

harness = LayeredSystemPrompt()
harness.set_layer(1, "You are a senior software engineer. Always ask before running destructive commands.")
harness.set_layer(2, "Project: Flask web app. User prefers Python. Active branch: feature/auth.")
harness.set_layer(3, "Explain how Flask-Security works.")
```

!!! example "Real-world example: OpenClaw"
    [OpenClaw](https://ppaolo.substack.com/p/openclaw-system-architecture-overview) is a self-hosted AI assistant platform that demonstrates every harness engineering principle from this page. It composes system prompts dynamically from configuration files and skills (the layered architecture in practice). It maintains per-channel session state — a separate harness instance per messaging channel — and uses Docker-based tool sandboxing for untrusted sessions. The agent runtime is channel-agnostic; all channel-specific logic lives in adapters that normalize messages into a shared schema. This is a public, inspectable implementation of layered system prompts, skill-based progressive disclosure, and sub-agent context isolation. See the full case study in [Personal AI Assistant](../../ml-system-design/genai-case-studies/personal-ai-assistant.md).

## Tool Definition Quality

Tool definitions are the harness's most expensive component (200–500 tokens per tool, 50 tools = 10K–25K tokens). Quality matters more than quantity — a well-named, well-described tool with clear parameters beats a verbose schema with confusing semantics.

### Principles for Tool Definitions

**Name for discoverability.** The tool name is the primary search key the model uses. `get_user` is better than `retrieve_user_data_from_database`. The model matches names against task context. Use natural language naming that mirrors how you'd ask for the tool.

**Describe what it does, not what it is.** A tool description should answer: "When would I call this?" and "What happens when I do?" Avoid describing the implementation.

```text
# Bad
description: "A function that queries the user database."

# Good
description: "Look up a user by email or user ID. Returns account status, role, and join date. Use this when you need to verify a user's identity or get their profile."
```

**Parameter descriptions prevent errors.** Every parameter needs a description explaining what to pass and in what format. The most common tool-calling failure is the model passing the wrong value type or format.

**Error messages are context too.** A tool that returns an unhelpful error ("Error: 500") gives the model nothing to recover with. Design tool responses that include enough context for the agent to self-correct.

```json
{
  "type": "function",
  "function": {
    "name": "search_docs",
    "description": "Search internal documentation. Use this for product questions, API references, and troubleshooting guides.",
    "parameters": {
      "type": "object",
      "properties": {
        "query": {
          "type": "string",
          "description": "The search query. Use 2-5 keywords, not full sentences."
        },
        "max_results": {
          "type": "integer",
          "description": "Max results to return (1-10). Default 3."
        }
      },
      "required": ["query"]
    }
  }
}
```

### Skills: Procedural Knowledge Loaded on Demand

A skill is a reusable bundle of instructions and tools loaded into the context when a specific capability is needed. Instead of loading all instructions and tools upfront, the harness loads only what the current task phase requires.

```python
class Skill:
    def __init__(self, name: str, instructions: str, tool_defs: list[dict]):
        self.name = name
        self.instructions = instructions
        self.tool_defs = tool_defs

class SkillRegistry:
    def __init__(self):
        self.skills: dict[str, Skill] = {}

    def register(self, skill: Skill):
        self.skills[skill.name] = skill

    def load(self, skill_names: list[str]) -> tuple[str, list[dict]]:
        instructions = []
        tools = []
        for name in skill_names:
            if name in self.skills:
                skill = self.skills[name]
                instructions.append(skill.instructions)
                tools.extend(skill.tool_defs)
        return "\n".join(instructions), tools

# Example
registry = SkillRegistry()
registry.register(Skill(
    "authentication",
    "When handling auth, verify tokens before any user data access.",
    [search_user_schema, verify_token_schema]
))
registry.register(Skill(
    "debugging",
    "When debugging, collect logs first, then check recent changes.",
    [read_logs_schema, check_git_history_schema]
))
```

Progressive disclosure through skills is the most effective tool-schema slimming strategy. The customer support agent starts with only the "authentication" and "account lookup" skills visible. The "refund processing" skill loads only after the user confirms they want a refund.

## Sub-Agent Context Isolation

When an orchestrator spawns a sub-agent, the sub-agent should inherit only what it needs — not the full parent context. Context isolation is both a reliability concern (the sub-agent should not be distracted by parent history) and a security concern (the sub-agent should not have access to data it doesn't need).

```mermaid
graph TD
    subgraph Parent["Parent Agent"]
        P["Full context<br/>System prompt<br/>User history<br/>Tool definitions"]
    end
    subgraph Sub1["Sub-Agent: Search"]
        S1["Isolated context<br/>Search instructions only<br/>Search tools only<br/>Current query only"]
    end
    subgraph Sub2["Sub-Agent: Summarize"]
        S2["Isolated context<br/>Summarize instructions only<br/>No external tools<br/>Only source text"]
    end

    P -->|"spawns with query"| Sub1
    Sub1 -->|"returns results (text only)"| P
    P -->|"spawns with top results"| Sub2
    Sub2 -->|"returns summary (text only)"| P
```

What crosses the boundary between parent and sub-agent:

- **Always**: the task instructions and task-specific data
- **Sometimes**: the parent's system-level constraints (safety rules, output format)
- **Never**: the parent's full conversation history, tool list, or memory

This is the principle of least privilege applied to LLM contexts. It prevents the sub-agent from being confused by irrelevant context, leaking parent data through its output, or being manipulated by injected instructions from parent history.

- **[Multi-Agent Orchestration](../agentic-systems/multi-agent-orchestration.md)**: Deeper treatment of sub-agent communication patterns and shared state.

## Context Observability and Tracing

You cannot fix what you cannot see. Context observability means recording what the model actually saw on every call — every component of the assembled context, with token counts and provenance.

```python
import json
from datetime import datetime, timezone

class ContextTrace:
    def __init__(self, session_id: str, turn: int):
        self.session_id = session_id
        self.turn = turn
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.components: list[dict] = []

    def add_component(self, name: str, content: str, token_count: int, source: str):
        self.components.append({
            "name": name,
            "token_count": token_count,
            "source": source,
            "truncated": len(content.split()) > 100,
        })

    def report(self) -> dict:
        return {
            "session_id": self.session_id,
            "turn": self.turn,
            "timestamp": self.timestamp,
            "components": self.components,
            "total_tokens": sum(c["token_count"] for c in self.components),
        }

    def save(self, path: str = "traces/"):
        with open(f"{path}{self.session_id}_turn_{self.turn}.json", "w") as f:
            json.dump(self.report(), f, indent=2)
```

Trace every call in production. When an agent fails, the first debugging step is to replay the context the model saw. Without tracing, you're debugging blind.

**What to trace per component:**

- Token count and percentage of total budget
- Source (system prompt, tool registry, retrieval system, history compactor, memory store)
- Age (how many turns since this content was first added)
- Whether it was truncated or modified

- **[LLM Observability](../production-patterns/llm-observability.md)**: Tracing infrastructure, log aggregation, and alerting for production agents.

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

