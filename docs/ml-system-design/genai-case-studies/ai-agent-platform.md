---
title: "Design an AI Agent Platform"
tags:
  - genai
  - ai-agents
  - tool-use
  - orchestration
  - memory
  - mcp
last_reviewed: 2026-07
---

# Design an AI Agent Platform

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Agent Architectures](../../genai/agentic-systems/agent-architectures.md)
    - [Tool Use](../../genai/agentic-systems/tool-use.md)

???+ eli5 "🧸 Explain Like I'm 5"
    An AI agent platform is like an operating system for AI workers: it gives each agent tools to call (search, write to a database, send an email), a memory to remember what happened earlier, and a way to spawn sub-agents for different tasks. The engineering challenge is that agents run loops of arbitrary length — you can't know in advance how many steps they'll take — so the platform must enforce time limits, cost budgets, and human approval checkpoints before any agent does something irreversible.

## Problem Statement

> **Interviewer prompt:** Design a platform for building and running AI agents that can use tools, maintain memory across conversations, and coordinate with other agents. The platform must support multi-step reasoning (tool calling loops), a registry of tools with permissions, short-term and long-term memory, multi-agent orchestration patterns, and guardrails including budget caps and human-in-the-loop approval for high-risk actions.

## Clarifying Questions to Ask

- **Agent complexity**: Are agents single-turn (one tool call per request) or multi-step (planning → acting → observing loops)?
- **Tool ecosystem**: Are tools predefined (internal APIs, databases) or can third parties register custom tools?
- **Multi-agent**: Do agents collaborate on the same task (parallel), hand off to each other (sequential), or both?
- **Human oversight**: Which actions require human approval? All write actions, or only high-impact ones (financial, external comms)?
- **Latency vs. correctness**: Is it acceptable for an agent to take 30 seconds if it produces a correct multi-step answer?

## High-Level Architecture

```mermaid
graph TD
    A[User Request] --> B[Agent Orchestrator]
    B --> C[Supervisor Agent]
    C --> D[Worker Agent 1<br/>Research]
    C --> E[Worker Agent 2<br/>Code]
    C --> F[Worker Agent 3<br/>Comms]

    D --> G[Tool Registry]
    E --> G
    F --> G

    G --> H[Tool Executor<br/>Sandboxed]
    H --> I[External APIs]
    H --> J[Databases]
    H --> K[Code Sandbox]

    L[Memory Store]
    L --> M[Conversation Memory<br/>Redis]
    L --> N[Long-Term Memory<br/>Vector DB]
    L --> O[Working Memory<br/>In-process]

    D --> L
    E --> L
    F --> L

    P[Guardrails Engine]
    P --> Q[Budget Tracker]
    P --> R[Permission Checker]
    P --> S[HITL Gate]
    P --> T[Content Filter]

    B --> P

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is an **agent execution framework** built on top of LLMs with structured tool use:

1. **Planning**: The LLM decomposes a user request into a sequence of tool calls, handling branching and error recovery.
2. **Tool calling**: The LLM generates structured function calls (JSON), the platform executes them, and returns observations.
3. **Memory management**: Short-term (conversation), working (task-scoped scratchpad), and long-term (persisted knowledge) memory systems.
4. **Multi-agent orchestration**: Supervisor patterns (delegate subtasks), handoff patterns (transfer context), and parallel patterns (independent work).

### Agent Execution Loop

```text
while not done and steps < max_steps:
    1. Assemble context: system prompt + memory + conversation + observations
    2. Call LLM: generate next action (tool call or final answer)
    3. Parse action: extract tool name, arguments, confidence
    4. Check guardrails: permissions, budget, HITL approval
    5. Execute tool: run in sandbox, capture result or error
    6. Store observation: add tool result to working memory
    7. Evaluate: did the agent produce a final answer or request another tool?
```

### Evaluation Metrics

| Metric | Target |
|--------|--------|
| Task completion rate | >85% for well-defined tasks |
| Average steps to completion | <6 |
| Tool call accuracy (correct tool + args) | >95% |
| Guardrail violation rate | <0.1% |
| Cost per task | <$0.10 avg |
| HITL intervention rate | <5% of tasks |
| End-to-end latency (p50) | <10s |
| End-to-end latency (p95) | <30s |

## Step 2: Data

### Tool Registry Schema

```json
{
  "tool_id": "search_web",
  "name": "Web Search",
  "description": "Search the web for current information",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "description": "Search query"},
      "num_results": {"type": "integer", "default": 5}
    },
    "required": ["query"]
  },
  "permissions": ["read:web"],
  "cost_per_call": 0.001,
  "timeout_ms": 10000,
  "sandbox": false,
  "risk_level": "low"
}
```

### Tool Categories

| Category | Examples | Risk Level | Approval |
|----------|----------|------------|----------|
| Read-only | Search, database query, file read | Low | Auto |
| Internal write | Create ticket, update CRM | Medium | Configurable |
| External action | Send email, post message, make payment | High | HITL required |
| Code execution | Run Python, shell commands | High | Sandboxed + HITL |

### Memory Data Model

**Conversation memory** (Redis):
```json
{
  "session_id": "sess-abc123",
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "...", "tool_calls": [...]},
    {"role": "tool", "tool_call_id": "tc-1", "content": "..."}
  ],
  "ttl": "24h"
}
```

**Long-term memory** (Vector DB):
```json
{
  "memory_id": "mem-xyz",
  "user_id": "u-123",
  "content": "User prefers concise answers with bullet points",
  "type": "preference",
  "embedding": [0.012, -0.034, ...],
  "created_at": "2025-10-01T12:00:00Z",
  "access_count": 47
}
```

## Step 3: Model

### Agent LLM

- **Primary model**: GPT-4o or Claude 3.5 Sonnet for planning and tool calling. High function-calling accuracy.
- **Fallback model**: Llama-3-70B or Mixtral-8x7B for cost-sensitive tasks. Fine-tuned for function calling.
- **Routing**: Simple tasks (single tool call) → smaller model. Complex tasks (multi-step, multi-agent) → primary model.

### Tool Calling Protocol

The LLM outputs structured JSON for tool calls:

```json
{
  "thinking": "I need to search for the user's recent orders first.",
  "tool_calls": [
    {
      "id": "tc-001",
      "name": "query_database",
      "arguments": {
        "query": "SELECT * FROM orders WHERE user_id = 'u-123' ORDER BY created_at DESC LIMIT 5"
      }
    }
  ]
}
```

The platform executes the tool and returns the observation:

```json
{
  "tool_call_id": "tc-001",
  "result": [
    {"order_id": "ORD-456", "status": "shipped", "total": 89.99},
    {"order_id": "ORD-789", "status": "processing", "total": 42.50}
  ],
  "latency_ms": 45,
  "cost_usd": 0.0001
}
```

### Multi-Agent Patterns

**Supervisor** (orchestrator delegates subtasks):
```text
Supervisor: "Break down: research competitors and draft a report"
  → Worker 1: research competitors (tools: web_search, read_file)
  → Worker 2: draft report (tools: write_file)
  → Supervisor: review and merge results
```

**Handoff** (transfer control between agents):
```text
Triage Agent: "This is a billing question"
  → Hand off to Billing Agent with conversation context
  → Billing Agent: resolve using billing tools
```

**Parallel** (independent work):
```text
Supervisor: "Summarize these 5 documents"
  → 5 Workers in parallel, each summarizing one document
  → Supervisor: merge summaries
```

### Supervisor Agent

- Uses a planning prompt to decompose tasks and assign to workers.
- Maintains a task graph (DAG) with dependencies.
- Monitors worker progress and handles failures (retry, skip, or escalate).

## Step 4: Serving & Inference

### Execution Flow

```text
User request arrives (1,000 concurrent agent sessions)
  → Session manager (load/create session): ~5ms
  → Supervisor agent (plan task): ~2s (LLM call)
  → Dispatch to worker agents (parallel where possible)
  → Worker agent execution loop:
      → Assemble context: ~10ms
      → LLM call (plan next step): ~1s
      → Guardrail check: ~5ms
      → Tool execution: 100ms–10s (varies by tool)
      → Store observation: ~5ms
      → Repeat until done or max steps (10)
  → Supervisor review: ~2s
  → Final response to user
  → Total: 10–30s for multi-step tasks
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Concurrent agent sessions | 1,000 |
| Average steps per task | 4–6 |
| Average tool calls per task | 5–8 |
| LLM calls per task | 6–10 |
| Average task latency | 15s |
| Average cost per task | $0.05–$0.15 |
| Max steps per agent | 10 |
| Max concurrent tools per agent | 3 |
| Memory entries per user | ~500 (long-term) |

### Infrastructure

- **Agent runtime**: Kubernetes with async workers. Each agent session is a stateful coroutine.
- **Tool execution**: Sandboxed containers (gVisor) for code execution. API gateway for external tools.
- **LLM serving**: API calls to OpenAI/Anthropic with retry + circuit breaker. Self-hosted fallback via vLLM.
- **State store**: Redis for session state + conversation memory. Qdrant for long-term vector memory.

!!! warning "Agent Loop Safety"
    Without a max-step limit, an agent can loop indefinitely (calling the same tool with slightly different arguments). Always enforce `max_steps`, `max_tool_calls`, and a wall-clock timeout per agent session.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Tool calling accuracy**: 2K test tasks with expected tool call sequences. Measure exact match and partial match (correct tool, wrong args).
- **Task completion**: 500 end-to-end tasks with ground truth answers. Measure success rate by task complexity (1-step, 3-step, 5+ step).
- **Planning quality**: 200 complex tasks evaluated by humans — is the plan efficient? Are there unnecessary steps?

### Online Metrics

- **Task completion rate**: % of user requests fully resolved without human intervention.
- **Step efficiency**: Average steps to completion. Lower is better — indicates good planning.
- **Tool error rate**: % of tool calls that fail. High error rate suggests poor tool descriptions or argument generation.
- **Cost per task**: Track by task type. Flag tasks exceeding $1 threshold.

### Continuous Improvement

- **Tool description tuning**: If a tool is frequently called with wrong arguments, improve its description and examples in the registry.
- **Plan optimization**: Analyze successful task traces. Extract common patterns and inject them as few-shot examples.
- **Agent fine-tuning**: Fine-tune smaller models on successful (task, tool_calls, result) traces for cost reduction.

## Step 6: Edge Cases & Scale

### Error Recovery

- **Tool failure**: Agent retries once with modified arguments. If still fails, inform the user and suggest alternatives.
- **LLM refusal**: If the LLM refuses to call a required tool, rephrase the instruction or switch to a more capable model.
- **Timeout**: If a tool call exceeds its timeout, cancel and return a partial result or error to the agent.

### Budget Management

- **Per-task budget**: Default $0.50 per task. Configurable per user/team.
- **Per-session budget**: $5.00 per conversation session.
- **Tracking**: Sum LLM token costs + tool invocation costs in real-time. Abort if budget exceeded.
- **Alerting**: Notify users at 80% budget consumption. Require explicit approval to continue.

### Human-in-the-Loop

- **Trigger conditions**: Any tool with `risk_level: "high"`, or when agent confidence < 0.7, or when explicitly configured per tool.
- **Approval flow**: Pause agent execution. Send approval request to user with action details. Resume or abort based on response.
- **Timeout**: If HITL approval not received in 5 minutes, abort the action and inform the user.

### Security & Sandboxing

- **Code execution**: Run in gVisor-sandboxed containers with no network access by default. Whitelist specific domains if needed.
- **Tool permissions**: Each agent has a permission set. Agents cannot call tools outside their granted permissions.
- **Input sanitization**: Validate all tool arguments against the tool's JSON schema before execution. Reject malformed inputs.
- **Prompt injection defense**: System prompts include tool-use instructions that are not overridable by user input. Delimiter tokens separate system/user/tool content.

### MCP & A2A Protocols

- **MCP (Model Context Protocol)**: Standardized tool registration and invocation. Tools are exposed as MCP servers; agents are MCP clients.
- **A2A (Agent-to-Agent)**: Agents can discover and communicate with other agents via a standardized message protocol. Enables multi-organization agent collaboration.

## Common Mistakes

1. **No max-step limit**: Agents will loop indefinitely without a hard cap. Always enforce `max_steps` and wall-clock timeouts.
2. **Overly permissive tools**: Giving agents access to "write anything" without guardrails leads to destructive actions. Use least-privilege permissions.
3. **Poor tool descriptions**: If tool descriptions are vague, the LLM will call the wrong tool or pass wrong arguments. Invest in clear, example-rich descriptions.
4. **Ignoring cost**: Each LLM call in the agent loop costs money. Without budget caps, a single runaway task can cost $10+. Set per-task and per-session limits.
5. **No HITL for high-risk actions**: Sending emails, making payments, or modifying databases without human approval is a recipe for disaster. Gate high-risk actions.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | Multi-step agents, tool registry, memory, multi-agent, guardrails |
| 3–7 min | Agent Execution Loop | Plan → act → observe loop, max steps, error recovery |
| 7–11 min | Tool Registry | Schema, permissions, risk levels, sandboxed execution |
| 11–15 min | Memory System | Conversation, working, long-term (vector). Retrieval and relevance |
| 15–19 min | Multi-Agent Orchestration | Supervisor, handoff, parallel patterns. Task DAG |
| 19–23 min | Guardrails | Budget caps, HITL approval, permission enforcement, sandboxing |
| 23–27 min | Serving & Scale | 1000 concurrent sessions, async workers, cost per task |
| 27–30 min | Evaluation | Task completion rate, tool accuracy, plan efficiency, MCP/A2A |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why must an AI agent platform enforce a max-step limit on agent execution loops?", "options": ["To reduce LLM API costs only", "To ensure agents always produce answers in a single step", "Without a hard cap, an agent can loop indefinitely calling the same tool with slightly different arguments", "Max-step limits are required by LLM providers as part of their terms of service"], "correct": 2, "explanation": "Without a max-step limit, an agent can enter an infinite loop — repeatedly calling tools with slightly different arguments without ever reaching a final answer. The platform must enforce max_steps, max_tool_calls, and wall-clock timeouts per agent session to prevent runaway execution and cost overruns."}, {"question": "What is the key difference between the Supervisor and Handoff multi-agent patterns?", "options": ["Supervisor delegates subtasks to workers and merges results; Handoff transfers control and context from one agent to another", "Supervisor patterns are always faster than Handoff patterns", "Handoff patterns require human approval while Supervisor patterns are fully automated", "There is no practical difference — both patterns work identically"], "correct": 0, "explanation": "In the Supervisor pattern, an orchestrator agent decomposes a task, delegates subtasks to specialized worker agents, and merges their results. In the Handoff pattern, one agent transfers control and conversation context to another agent better suited for the task, such as a triage agent handing off to a billing specialist."}, {"question": "Why should code execution tools in an agent platform run in sandboxed containers like gVisor?", "options": ["Sandboxing improves execution speed by 10x", "To prevent agents from executing arbitrary code that could compromise the host system or access unauthorized resources", "Sandboxed containers are required for all API calls by cloud providers", "Sandboxing eliminates the need for any permission checks on tool calls"], "correct": 1, "explanation": "Code execution is a high-risk tool category. Sandboxed containers (gVisor) isolate the execution environment with no network access by default, preventing agents from running malicious code that could compromise the host, exfiltrate data, or access unauthorized resources. Specific domains can be whitelisted as needed."}, {"question": "How should the platform handle human-in-the-loop approval when no response is received within the timeout window?", "options": ["Automatically approve the action to avoid blocking the agent", "Execute the action with reduced permissions as a compromise", "Abort the action and inform the user that it was not completed due to lack of approval", "Retry the approval request indefinitely until a human responds"], "correct": 2, "explanation": "If HITL approval is not received within the timeout (typically 5 minutes), the platform should abort the pending action and inform the user. Auto-approving would defeat the purpose of human oversight for high-risk actions, and indefinite retry would leave the agent session in a blocked state."}, {"question": "What is the purpose of the MCP (Model Context Protocol) in an AI agent platform?", "options": ["It encrypts all LLM API communications for security", "It manages memory persistence across agent sessions", "It handles budget tracking and cost allocation per agent task", "It provides standardized tool registration and invocation so agents can discover and use tools from any MCP-compatible server"], "correct": 3, "explanation": "MCP (Model Context Protocol) standardizes how tools are registered and invoked. Tools are exposed as MCP servers and agents act as MCP clients. This enables interoperability — agents can discover and use tools from any MCP-compatible provider without custom integration for each tool."}]'></div>

<div class="flashcard-deck" data-deck-id="ai-agent-platform" data-cards='[{"front": "Why must an AI agent platform enforce a max-step limit?", "back": "Without a hard cap, an agent can loop indefinitely calling the same tool with slightly different arguments, leading to runaway execution and cost overruns. The platform must enforce max_steps, max_tool_calls, and wall-clock timeouts."}, {"front": "What is the difference between the Supervisor and Handoff multi-agent patterns?", "back": "In Supervisor pattern, an orchestrator delegates subtasks to workers and merges their results. In Handoff pattern, one agent transfers control and conversation context to another agent better suited for the task."}, {"front": "Why should code execution tools run in sandboxed containers like gVisor?", "back": "To prevent agents from executing arbitrary code that could compromise the host system or access unauthorized resources. The sandbox provides network isolation and resource constraints."}, {"front": "What are the three types of memory in an AI agent platform?", "back": "Short-term (conversation memory in Redis with TTL), long-term (persisted knowledge in vector DB), and working memory (task-scoped scratchpad in-process)."}, {"front": "What is the purpose of the Tool Registry?", "back": "It stores tool schemas with descriptions, parameters, permissions, cost per call, timeout, risk level, and sandbox requirements for governance and discovery."}, {"front": "How does the system handle budget management for agent tasks?", "back": "Per-task default budget of $0.50 and per-session budget of $5.00. LLM token costs and tool invocation costs are summed in real-time. Abort if budget exceeded; alert at 80% consumption."}, {"front": "What is the difference between MCP and A2A protocols?", "back": "MCP (Model Context Protocol) standardizes tool registration and invocation; tools are MCP servers and agents are clients. A2A enables agent-to-agent discovery and communication across organizations."}]'></div>

